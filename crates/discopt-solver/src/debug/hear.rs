//! From what a [`Listener`](discopt_core::debug::Listener) is told to [`Event`]s, and from
//! these to the [`Record`] and the trace.

use super::event::{Cut, Event, Form, Gap, Lp, Mark, Node, Part, Row, Term, ROWS, TRACE};
use super::record::Record;
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::clock::Instant;
use discopt_core::debug::{self as core, column_names, At, Column, Fate, Look, Step};
use discopt_core::expr::{BinOp, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, UnOp, VarType};
use discopt_core::presolve::fbbt::{forward_propagate, Interval};
use discopt_core::text::{self, expression};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::rc::Rc;

/// Terms of a node that are written down.
const GAPS: usize = 5;
/// Parts of the objective that are written down.
const PARTS: usize = 100;
/// Boxes that are at hand.
const NEAR: usize = 64;
/// Columns above which boxes and points are only looked at during a pause.
const WIDE: usize = 20_000;
/// Nodes of the expressions of a model above which its rows are checked at few nodes.
const LONG: usize = 20_000;
/// Characters of a formula.
const TEXT: usize = 400;

type Domain = Rc<(Vec<f64>, Vec<f64>)>;

/// The node in hand, with what has been seen of it.
#[derive(Clone, Debug)]
pub(crate) struct Hand {
    pub(crate) node: core::Node,
    pub(crate) domain: Option<Domain>,
    pub(crate) point: Option<Vec<f64>>,
    pub(crate) gaps: Vec<Gap>,
    pub(crate) fractional: Option<usize>,
    pub(crate) breaks: Option<usize>,
}

/// A search that runs.
struct Running {
    model: Rc<ModelRepr>,
    n: usize,
    integers: Vec<usize>,
    /// The boxes of the last nodes.
    near: VecDeque<(u64, Domain)>,
    hand: Option<Hand>,
    told_parts: bool,
}

/// Takes in all that is told of a solve.
pub(crate) struct Hear {
    pub(crate) record: Record,
    /// `None` where no solve runs.
    begun: Option<Instant>,
    /// The time of the solve at the step that is looked at. The clock of a solve goes on
    /// until the end of a pause and only then leaves it out, so what is said in one has to
    /// take the time from here.
    still: Option<f64>,
    trace: Option<BufWriter<File>>,
    /// Why the trace is not whole.
    pub(crate) torn: Option<String>,
    running: Vec<Running>,
    /// The nodes since the trace was last written out.
    unwritten: usize,
}

pub(crate) fn column(c: Column, n: usize) -> Option<usize> {
    match c {
        Column::Var(j) => Some(j),
        Column::Own(k) => Some(n + k),
        Column::Unknown => None,
    }
}

fn cut(s: &core::Split, n: usize) -> Cut {
    Cut {
        column: column(s.col, n),
        upper: s.upper,
        at: s.at,
    }
}

pub(crate) fn finite(v: f64) -> Option<f64> {
    (v.is_finite() && v.abs() < 1e20).then_some(v)
}

/// The columns of `x` that are not 0.
fn sparse(x: &[f64]) -> Vec<(usize, f64)> {
    let all = x.iter().copied().enumerate();
    all.filter(|e| e.1 != 0.0).collect()
}

/// What a trace says of a model.
pub(crate) fn form(model: &ModelRepr) -> Form {
    let ends = |f: fn(&discopt_core::expr::VarInfo) -> &Vec<f64>| -> Vec<Option<f64>> {
        let all = model.variables.iter().flat_map(f);
        all.map(|&v| finite(v)).collect()
    };
    let mut integers = Vec::new();
    for v in &model.variables {
        if v.var_type != VarType::Continuous {
            integers.extend(v.offset..v.offset + v.size);
        }
    }
    let objective = text::objective(model, TEXT / 4);
    let (sense, objective) = objective
        .split_once(' ')
        .expect("the sense, then a formula");
    let rows = model.constraints.iter().take(ROWS).enumerate();
    Form {
        sense: sense.into(),
        objective: text::cut(objective, TEXT),
        names: column_names(model),
        integers,
        low: ends(|v| &v.lb),
        high: ends(|v| &v.ub),
        rows: rows
            .map(|(k, row)| Row {
                name: row.name.clone().unwrap_or(format!("c{k}")),
                text: text::cut(&text::constraint(model, row, TEXT / 4), TEXT),
            })
            .collect(),
        n_rows: model.constraints.len(),
    }
}

/// The terms of a sum, with their factors: `2 x - (y + 3)` is `2 x`, `-1 y` and `-1 3`.
///
/// With a list of its own and not one call a node: a sum can be as deep as it is long.
fn summands(arena: &ExprArena, root: ExprId) -> Vec<(f64, ExprId)> {
    let number = |id| match arena.get(id) {
        ExprNode::Constant(v) => Some(*v),
        _ => None,
    };
    let mut out = Vec::new();
    let mut left_over = vec![(1.0, root)];
    while let Some((by, id)) = left_over.pop() {
        match arena.get(id) {
            ExprNode::BinaryOp {
                op: op @ (BinOp::Add | BinOp::Sub),
                left,
                right,
            } => {
                let sign = if *op == BinOp::Add { 1.0 } else { -1.0 };
                left_over.extend([(sign * by, *right), (by, *left)]);
                continue;
            }
            ExprNode::BinaryOp {
                op: BinOp::Mul,
                left,
                right,
            } => {
                let factor = [(*left, *right), (*right, *left)]
                    .into_iter()
                    .find_map(|(a, b)| Some((number(a)? * by, b)));
                if let Some(term) = factor {
                    left_over.push(term);
                    continue;
                }
            }
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => {
                left_over.push((-by, *operand));
                continue;
            }
            ExprNode::SumOver { terms } => {
                left_over.extend(terms.iter().rev().map(|&t| (by, t)));
                continue;
            }
            _ => {}
        }
        out.push((by, id));
    }
    out
}

/// The `t` of `t log(t)`, which intervals alone leave without a lower end where `t` can be 0.
fn entropy(arena: &ExprArena, id: ExprId) -> Option<ExprId> {
    let ExprNode::BinaryOp {
        op: BinOp::Mul,
        left,
        right,
    } = arena.get(id)
    else {
        return None;
    };
    let same = |a: ExprId, b: ExprId| {
        a == b
            || matches!((arena.get(a), arena.get(b)),
                (ExprNode::Variable { index: x, .. }, ExprNode::Variable { index: y, .. })
                    if x == y)
    };
    [(*left, *right), (*right, *left)]
        .into_iter()
        .find_map(|(t, log)| match arena.get(log) {
            ExprNode::FunctionCall {
                func: MathFunc::Log,
                args,
            } if args.len() == 1 && same(args[0], t) => Some(t),
            _ => None,
        })
}

/// The range of `t log(t)`, which is least at `1/e` and 0 at 0.
fn t_log_t(t: &Interval) -> Interval {
    let at = |t: f64| if t > 0.0 { t * t.ln() } else { 0.0 };
    let (lo, hi) = (at(t.lo.max(0.0)), at(t.hi.max(0.0)));
    let least = (-1.0f64).exp();
    let low = match t.lo <= least && least <= t.hi {
        true => -least,
        false => lo.min(hi),
    };
    Interval::new(low, lo.max(hi))
}

/// The parts of the objective over the box `lo..hi`, those without an end on the side of
/// the bound first.
fn parts(model: &ModelRepr, lo: &[f64], hi: &[f64]) -> Vec<Part> {
    if model.variables.iter().any(|v| v.size != 1) {
        return Vec::new();
    }
    let ends: Vec<Interval> = (lo.iter().zip(hi))
        .take(model.n_vars)
        .map(|(&l, &h)| Interval::new(l, h))
        .collect();
    let terms = summands(&model.arena, model.objective);
    if terms.len() > 20 * PARTS {
        return Vec::new();
    }
    let up = matches!(
        model.objective_sense,
        discopt_core::expr::ObjectiveSense::Minimize
    );
    let mut out: Vec<(bool, Part)> = (terms.iter())
        .filter(|(by, id)| *by != 0.0 && !matches!(model.arena.get(*id), ExprNode::Constant(_)))
        .map(|&(by, id)| {
            let all = forward_propagate(&model.arena, id, &ends);
            let whole = all.get(id.0).copied().unwrap_or(Interval::entire());
            let whole = match entropy(&model.arena, id).and_then(|x| all.get(x.0)) {
                Some(x) => whole.intersect(&t_log_t(x)),
                None => whole,
            };
            let (a, b) = (by * whole.lo, by * whole.hi);
            let (low, high) = (finite(a.min(b)), finite(a.max(b)));
            let term = expression(&model.arena, id, TEXT / 8);
            let whole = text::Text::sum([(by, term)], 0.0);
            let open = if up { low } else { high };
            let part = Part {
                text: text::cut(&whole.to_string(), TEXT / 2),
                low,
                high,
                reads: reads(model, id),
            };
            (open.is_some(), part)
        })
        .collect();
    out.sort_by_key(|p| p.0);
    out.into_iter().take(PARTS).map(|p| p.1).collect()
}

/// The variables of an expression.
pub(crate) fn reads(model: &ModelRepr, id: ExprId) -> Vec<usize> {
    let arena = &model.arena;
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut todo = vec![id];
    while let Some(id) = todo.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let ExprNode::Variable { index, .. } = arena.get(id) {
            let v = &model.variables[*index];
            out.extend(v.offset..v.offset + v.size);
        }
        let below = discopt_core::bnb::point_check::operands(arena.get(id));
        todo.extend(below.into_iter().flatten());
    }
    out.sort_unstable();
    out
}

impl Hear {
    /// Before the first solve.
    pub(crate) fn empty() -> Hear {
        Hear::of(Record::default())
    }

    /// Of a solve that is over.
    pub(crate) fn of(record: Record) -> Hear {
        Hear {
            record,
            begun: None,
            still: None,
            trace: None,
            torn: None,
            running: Vec::new(),
            unwritten: 0,
        }
    }

    pub(crate) fn new(
        solver: &str,
        model: &ModelRepr,
        file: Option<String>,
        settings: Vec<(String, String)>,
        trace: Option<File>,
    ) -> Hear {
        let mut out = Hear {
            begun: Some(Instant::now()),
            trace: trace.map(BufWriter::new),
            ..Hear::empty()
        };
        out.take(Event::Solve {
            trace: TRACE.into(),
            solver: solver.into(),
            file,
            settings,
            form: form(model),
        });
        out
    }

    /// Seconds of the solve.
    pub(crate) fn t(&self) -> f64 {
        match self.begun {
            Some(begun) => self.still.unwrap_or_else(|| begun.elapsed().as_secs_f64()),
            None => self.record.t,
        }
    }

    /// Let [`t`](Self::t) stand still, or go on.
    pub(crate) fn hold(&mut self, still: bool) {
        self.still = None;
        self.still = still.then(|| self.t());
    }

    /// Take in `event`, and write it.
    pub(crate) fn take(&mut self, event: Event) {
        if let Some(to) = &mut self.trace {
            // A reader of a running solve sees each part and point, and most nodes.
            let node = matches!(event, Event::Node { .. } | Event::Drop { .. });
            self.unwritten += 1;
            let flush = !node || self.unwritten >= 100;
            let written = writeln!(to, "{}", event.line());
            let written = written.and_then(|()| if flush { to.flush() } else { Ok(()) });
            if flush {
                self.unwritten = 0;
            }
            if let Err(e) = written {
                self.torn = Some(e.to_string());
                self.trace = None;
            }
        }
        self.record.take(&event);
    }

    /// The model of the search that runs.
    pub(crate) fn model(&self) -> Option<&Rc<ModelRepr>> {
        self.running.last().map(|r| &r.model)
    }

    pub(crate) fn hand(&self) -> Option<&Hand> {
        self.running.last()?.hand.as_ref()
    }

    pub(crate) fn looks(&self) -> bool {
        self.running.last().is_none_or(|r| r.n <= WIDE)
    }

    pub(crate) fn begins(&mut self, search: &core::Search<'_>) {
        let own = form(search.model);
        self.running.push(Running {
            model: Rc::new(search.model.clone()),
            n: search.model.n_vars,
            integers: own.integers.clone(),
            near: VecDeque::new(),
            hand: None,
            told_parts: false,
        });
        let event = Event::Search {
            t: self.t(),
            method: search.method.into(),
            path: search.path.iter().map(|p| p.to_string()).collect(),
            form: own,
        };
        self.take(event);
    }

    pub(crate) fn columns(&mut self, own: Vec<core::Own>) {
        let n = self.running.last().map_or(0, |r| r.n);
        let terms = (own.into_iter())
            .map(|o| Term {
                text: o.text,
                reads: o.reads.iter().map(|&c| column(c, n)).collect(),
            })
            .collect();
        let event = Event::Terms { t: self.t(), terms };
        self.take(event);
    }

    fn mark(&self, step: &Step<'_>) -> Mark {
        Mark {
            t: self.t(),
            nodes: step.nodes,
            open: step.open,
            bound: step.bound.and_then(finite),
            best: step.best.and_then(finite),
        }
    }

    pub(crate) fn drops(&mut self, node: &core::Node) {
        let n = self.running.last().map_or(0, |r| r.n);
        let event = Event::Drop {
            t: self.t(),
            parent: node.parent,
            split: node.split.as_ref().map(|s| cut(s, n)),
            bound: node.bound,
        };
        self.take(event);
    }

    pub(crate) fn step(&mut self, step: &Step<'_>) {
        let at = self.mark(step);
        if let Some(node) = &step.node {
            self.see(node, step.at, step.look);
        }
        match step.at {
            At::IterStart => {
                if let Some(r) = self.running.last_mut() {
                    r.hand = None;
                }
            }
            At::AfterSelect | At::BeforeImport => {}
            At::AfterProcess => {
                if let Some(node) = self.done() {
                    self.take(Event::Node { at, node });
                }
            }
            At::IncumbentFound => {
                let x = step.found.map(sparse).unwrap_or_default();
                self.take(Event::Point { at, x });
            }
            At::Terminated => {
                let status = step.ended.unwrap_or("over").into();
                self.take(Event::End { at, status });
                self.running.pop();
            }
        }
    }

    /// Look at the node in hand.
    fn see(&mut self, node: &core::Node, at: At, look: &dyn Look) {
        let Some(r) = self.running.last_mut() else {
            return;
        };
        let wide = r.n > WIDE;
        let hand = r.hand.get_or_insert_with(|| Hand {
            node: *node,
            domain: None,
            point: None,
            gaps: Vec::new(),
            fractional: None,
            breaks: None,
        });
        if hand.node.id != node.id {
            (hand.domain, hand.point) = (None, None);
            (hand.gaps, hand.fractional, hand.breaks) = (Vec::new(), None, None);
        }
        hand.node = *node;
        if wide {
            return;
        }
        if let Some(d) = look.domain() {
            hand.domain = Some(Rc::new(d));
        }
        if at == At::BeforeImport {
            if let Some(x) = look.point() {
                let whole = |&&j: &&usize| (x[j] - x[j].round()).abs() > 1e-6;
                hand.fractional = Some(r.integers.iter().filter(whole).count());
                let often = r.model.arena.len() <= LONG || node.id.is_power_of_two();
                if hand.fractional == Some(0) && often && x.iter().all(|v| v.is_finite()) {
                    if let Ok(mut check) = PointCheck::new(&r.model) {
                        let rows = 0..r.model.constraints.len();
                        hand.breaks = rows.into_iter().find(|&i| check.row(i, &x).is_err());
                    }
                }
                hand.point = Some(x);
            }
            let n = r.n;
            let gap = |m: &core::Miss| Gap {
                column: n + m.own,
                at: Vec::new(),
                value: m.value,
                truth: m.truth,
            };
            hand.gaps = look.misses().iter().map(gap).collect();
            hand.gaps.sort_by(|a, b| b.size().total_cmp(&a.size()));
            let terms = self.record.search().map_or(&[][..], |s| &s.terms);
            for g in hand.gaps.iter_mut().take(GAPS) {
                let reads = terms.get(g.column - n).map_or(&[][..], |t| &t.reads);
                let value = |c: &Option<usize>| finite(*hand.point.as_ref()?.get((*c)?)?);
                g.at = reads.iter().map(value).collect();
            }
        }
        if !r.told_parts && at == At::AfterSelect {
            r.told_parts = true;
            let found = hand.domain.as_ref().map(|d| parts(&r.model, &d.0, &d.1));
            if let Some(parts) = found.filter(|p| !p.is_empty()) {
                self.take(Event::Objective { parts });
            }
        }
    }

    /// The node in hand is done with: what a trace says of it.
    fn done(&mut self) -> Option<Node> {
        let r = self.running.last_mut()?;
        let hand = r.hand.as_ref()?;
        let node = &hand.node;
        let moved = hand.domain.clone().map(|d| {
            let search = self.record.search();
            let up = node.parent.and_then(|p| {
                let near = r.near.iter().find(|e| e.0 == p).map(|e| e.1.clone());
                near.or_else(|| Some(Rc::new(search?.domain(p)?)))
            });
            let up = up.or_else(|| {
                // The box of the model, and no bounds for the terms.
                let s = search?;
                let open = |v: &[Option<f64>], none: f64| -> Vec<f64> {
                    let known = v.iter().map(|v| v.unwrap_or(none));
                    let all = known.chain(std::iter::repeat(none));
                    all.take(d.0.len()).collect()
                };
                Some(Rc::new((
                    open(&s.form.low, f64::NEG_INFINITY),
                    open(&s.form.high, f64::INFINITY),
                )))
            });
            let mut out = Vec::new();
            if let Some(up) = up {
                for j in 0..d.0.len().min(up.0.len()) {
                    if d.0[j] != up.0[j] || d.1[j] != up.1[j] {
                        // NaN is a column that presolve took out.
                        if !d.0[j].is_nan() {
                            out.push((j, finite(d.0[j]), finite(d.1[j])));
                        }
                    }
                }
            }
            r.near.push_back((node.id, d));
            if r.near.len() > NEAR {
                r.near.pop_front();
            }
            out
        });
        let n = r.n;
        Some(Node {
            node: node.id,
            parent: node.parent,
            depth: node.depth,
            split: node.split.as_ref().map(|s| cut(s, n)),
            bound: node.bound.and_then(finite),
            lp: node.relaxed.map(|l| Lp {
                status: l.status.into(),
                bound: l.bound.and_then(finite),
                value: l.value.and_then(finite),
                iterations: l.iterations,
            }),
            fate: node.fate.map_or("open", Fate::name).into(),
            branch: match node.fate {
                Some(Fate::Branched(c, v)) => Some((column(c, n), v)),
                _ => None,
            },
            moved: moved.unwrap_or_default(),
            gaps: (hand.gaps.iter())
                .filter(|g| g.size() > 1e-9)
                .take(GAPS)
                .cloned()
                .collect(),
            fractional: hand.fractional,
            breaks: hand.breaks,
        })
    }

    /// The solve is over.
    pub(crate) fn finish(&mut self, event: Event) {
        self.take(event);
        self.begun = None;
        if let Some(mut to) = self.trace.take() {
            if let Err(e) = to.flush() {
                self.torn = Some(e.to_string());
            }
        }
    }
}
