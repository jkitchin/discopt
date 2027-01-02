//! A caller's word on the points of a solve: the `incumbent_callback` and the
//! `lazy_constraints` of Python (#2610).
//!
//! The caller is asked about every point of the model that is better than those before it, and
//! may keep it, refuse it, or write rows that it breaks and every solution of the problem keeps.
//!
//! The search begins as it is without a caller, who only sees the points that it finds: one who
//! keeps them all pays for nothing else. Rows are added to the model, and it begins anew from
//! the best point that was kept. A refusal without a row is another matter. The search may have
//! left out other points because the refused one was as good, so from then on it is one that
//! leaves out none ([`crate::every_point`]) and asks before a point counts. A linear model with a
//! caller who writes rows is searched that way from the start: there the rows go into the tree.

use crate::cuts;
use crate::falls;
use crate::nodes::{watch, Now};
use crate::separate::breaks;
use crate::{
    linear, BuildRefusal, NodeDone, ObjectiveSense, RefusalKind, Solution, SolveOptions,
    SolveStatus,
};
use discopt_core::bnb::in_tree_presolve::one_per_scalar;
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{PointJudge, PointVerdict};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::stands_as_it_is;
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprId, ExprNode, ModelRepr, VarType,
};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Where a solve stands when it asks about a point. Values and bounds are those of the model,
/// also for a maximum.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SoFar {
    /// Nodes so far, of all the searches of the solve.
    pub nodes: usize,
    /// The best bound proved so far.
    pub bound: Option<f64>,
    /// The value of the best point that was kept.
    pub best: Option<f64>,
    /// The value of the point it asks about.
    pub value: Option<f64>,
}

/// `lower <= terms x <= upper`.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// Columns, which must be among those of the model, and coefficients.
    pub terms: Vec<(usize, f64)>,
    /// `-inf` for none.
    pub lower: f64,
    /// `inf` for none.
    pub upper: f64,
}

/// What a caller says of a point.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// It is one of the problem.
    Keep,
    /// It is none.
    Refuse,
    /// It is none, but what the caller says against it does not hold there, as with rows that
    /// the point keeps. The answer is then proven no further than the value of the point.
    Doubt,
    /// Rows that every solution keeps. The point is none if it breaks one of them.
    Rows(Vec<Row>),
}

/// Asked about a point, one value per scalar variable.
pub type Judge = Box<dyn FnMut(&SoFar, &[f64]) -> Verdict + Send>;

/// Told of a node.
pub type OnNode = Box<dyn FnMut(&NodeDone) + Send>;

/// The caller of [`solve_judged`].
pub struct Caller {
    /// Asked about each point that would be the best one.
    pub judge: Judge,
    /// Whether it may answer with rows.
    pub writes_rows: bool,
    /// Told of the nodes, as by [`crate::watch_nodes`]. Its best value is of a point that was kept.
    pub on_node: Option<OnNode>,
}

/// The answer of [`solve_judged`].
#[derive(Debug)]
pub struct JudgedAnswer {
    /// Its point was kept, and no solution that would be is better than its bound.
    pub solution: Solution,
    /// Points that were refused, with rows or without.
    pub refused: usize,
    /// Whether the search ended by itself although the gap is open: the caller refused a point
    /// of a model with continuous variables, and the others with its integers were not searched,
    /// or answered with [`Verdict::Doubt`].
    pub left_out: bool,
}

struct State {
    caller: Caller,
    n: usize,
    sign: f64,
    so_far: SoFar,
    kept: Option<Vec<f64>>,
    /// What was said of a point, by its bits.
    said: HashMap<Vec<u64>, bool>,
    /// Rows that were written since the model was last changed, and all of them.
    new: Vec<Row>,
    known: HashSet<Vec<u64>>,
    refused: usize,
    /// The least value, as of a minimum, of a point that was refused in [`Verdict::Doubt`].
    doubted: Option<f64>,
    /// A refusal that no new row explains.
    bare: bool,
    /// The search takes rows without an end.
    in_tree: bool,
    /// Who writes rows for the nodes: the solutions they are checked against are those that are
    /// kept here.
    cuts: Option<Arc<cuts::Shared>>,
}

type Shared = Arc<Mutex<State>>;

fn lock(state: &Shared) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

impl State {
    /// Ask about `x`, of the value `value`; `checked` if it is a point of the model as given.
    fn ask(&mut self, x: &[f64], value: Option<f64>, checked: bool) -> PointVerdict {
        self.so_far.value = value;
        let worth = value.map_or(f64::NEG_INFINITY, |v| self.sign * v);
        // One zero, or a point is asked about twice.
        let x: Vec<f64> = x[..self.n].iter().map(|v| v + 0.0).collect();
        let x = &x[..];
        let value = value.filter(|_| checked);
        let key: Vec<u64> = x.iter().map(|v| v.to_bits()).collect();
        match self.said.get(&key) {
            Some(true) => return self.keep(x, value),
            Some(false) => {
                self.bare = true;
                return PointVerdict::Refuse;
            }
            None => {}
        }
        let said = (self.caller.judge)(&self.so_far, x);
        if said == Verdict::Doubt {
            self.doubted = Some(self.doubted.map_or(worth, |v| v.min(worth)));
        }
        let rows = match said {
            Verdict::Keep => Vec::new(),
            Verdict::Rows(rows) => {
                let at = |r: &Row| r.terms.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
                let mut rows = rows;
                if !rows.iter().any(|r| breaks(r.lower, at(r), r.upper)) {
                    rows.clear();
                }
                rows
            }
            Verdict::Refuse | Verdict::Doubt => {
                self.refused += 1;
                self.bare = true;
                self.said.insert(key, false);
                return PointVerdict::Refuse;
            }
        };
        if rows.is_empty() {
            self.said.insert(key, true);
            return self.keep(x, value);
        }
        self.refused += 1;
        let mut cuts = Vec::new();
        let mut any = false;
        for row in rows {
            for (sign, side) in [(1.0, row.lower), (-1.0, row.upper)] {
                if side.is_finite() {
                    let terms = row.terms.iter().map(|&(j, a)| (j, sign * a)).collect();
                    cuts.push((terms, sign * side));
                }
            }
            let bits = |v: f64| v.to_bits();
            let ends = [bits(row.lower), bits(row.upper)];
            let terms = row.terms.iter().flat_map(|&(j, a)| [j as u64, bits(a)]);
            if self.known.insert(ends.into_iter().chain(terms).collect()) {
                self.new.push(row);
                any = true;
            }
        }
        if !any && !self.in_tree {
            // The model has these rows and lets the point pass.
            self.bare = true;
            self.said.insert(key, false);
            return PointVerdict::Refuse;
        }
        PointVerdict::Breaks(cuts)
    }

    /// `x` is a solution, and of the value `value`.
    fn keep(&mut self, x: &[f64], value: Option<f64>) -> PointVerdict {
        let ahead = |v: f64| (self.so_far.best).is_none_or(|b| self.sign * v < self.sign * b);
        if value.is_some_and(ahead) {
            self.so_far.best = value;
            self.kept = Some(x.to_vec());
            if let Some(cuts) = &self.cuts {
                cuts.accept(x);
            }
        }
        PointVerdict::Keep
    }

    /// What is left of the bound `b` with the points that were refused in doubt.
    fn beside_doubts(&self, b: Option<f64>) -> Option<f64> {
        let Some(v) = self.doubted else { return b };
        b.map(|b| self.sign * v.min(self.sign * b))
            .filter(|b| b.is_finite())
    }

    /// The higher one of two bounds of a minimum, the lower one of a maximum.
    fn tighter(&self, a: Option<f64>, b: Option<f64>) -> Option<f64> {
        match (a, b) {
            (Some(a), Some(b)) => Some(self.sign * (self.sign * a).max(self.sign * b)),
            (a, b) => a.or(b),
        }
    }
}

/// Solve `model` by `by` for the solutions that `caller` keeps.
///
/// `None` if `by` gives none for the model as it is. `by` gets options without a
/// [`SolveOptions::first_point`], which is of the first point that is kept. While someone writes
/// rows for the nodes ([`crate::cut_at_nodes`]) `by` is not asked: a row may take a point that
/// `caller` would refuse, and `by` may have left out others that are as good as that one.
pub fn solve_judged(
    model: &ModelRepr,
    opts: &SolveOptions,
    caller: Caller,
    by: impl Fn(&ModelRepr, &SolveOptions) -> Result<Option<Solution>, BuildRefusal>,
) -> Result<Option<JudgedAnswer>, BuildRefusal> {
    let began = Instant::now();
    let expanded = one_per_scalar(model).transpose().map_err(|detail| {
        let kind = RefusalKind::Array;
        BuildRefusal { kind, detail }
    })?;
    let given = expanded.as_ref().unwrap_or(model);
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let refusal = |kind| move |detail| BuildRefusal { kind, detail };
    let mut check = PointCheck::new(given)
        .map_err(refusal(RefusalKind::Function))?
        .switched(opts.switched);
    // The rows go into the tree of a linear model.
    let in_tree = caller.writes_rows && linear::is_linear(given);
    let whole = given
        .variables
        .iter()
        .all(|v| v.var_type != VarType::Continuous);
    let first = opts.first_point.clone();
    let cuts = cuts::judged();
    let state: Shared = Arc::new(Mutex::new(State {
        caller,
        n: given.n_vars,
        sign,
        so_far: SoFar::default(),
        kept: None,
        said: HashMap::new(),
        new: Vec::new(),
        known: HashSet::new(),
        refused: 0,
        doubted: None,
        bare: false,
        in_tree,
        cuts: cuts.clone(),
    }));
    let ask = |x: &[f64], value: f64| {
        let kept = matches!(lock(&state).ask(x, Some(value), true), PointVerdict::Keep);
        if let (true, Some(first)) = (kept, &first) {
            first.note();
        }
        kept
    };

    // A complete start is a point like any other.
    let mut start = opts.start.clone();
    if let Some(p) = start.as_deref().and_then(|x| check.check(x).ok()) {
        if !ask(&p.x, p.objective) {
            start = None;
        }
    }

    let watching = {
        let (state, first) = (Arc::clone(&state), first.clone());
        let unstarted = SolveOptions {
            start: None,
            ..opts.clone()
        };
        watch(given, &unstarted, move |now| {
            let state = &mut *lock(&state);
            match now {
                Now::Node(done) => {
                    let best = state.so_far.best;
                    let done = NodeDone {
                        best,
                        bound: state.beside_doubts(done.bound),
                        ..(*done).clone()
                    };
                    (state.so_far.nodes, state.so_far.bound) = (done.nodes, done.bound);
                    if let Some(f) = &mut state.caller.on_node {
                        f(&done);
                    }
                    true
                }
                Now::Point(p, nodes, bound) => {
                    state.so_far.nodes = state.so_far.nodes.max(*nodes);
                    let bound = state.tighter(state.so_far.bound, *bound);
                    state.so_far.bound = state.beside_doubts(bound);
                    let kept =
                        matches!(state.ask(&p.x, Some(p.objective), true), PointVerdict::Keep);
                    match (kept, &first) {
                        (true, Some(first)) => first.note(),
                        (true, None) => {}
                        (false, _) => clock::stop(),
                    }
                    kept
                }
            }
        })
    };

    // What the searches ask that leave out no point.
    let judge = {
        let state = Arc::clone(&state);
        PointJudge::new(whole, move |x, value| {
            let state = &mut *lock(&state);
            let said = state.ask(x, value, false);
            if matches!(said, PointVerdict::Breaks(_)) && !state.in_tree {
                clock::stop();
            }
            said
        })
    };

    let mut current = given.clone();
    // Rows of a caller at the nodes hold for what he keeps, and take a point that he would
    // refuse without a word: from the start no point may be left out for that one.
    let mut asks_first = in_tree || cuts.is_some();
    let (mut nodes, mut bound) = (0, None);
    let mut last: Option<Solution> = None;
    let mut over;
    loop {
        let (rows, kept) = {
            let state = &mut *lock(&state);
            state.bare = false;
            (std::mem::take(&mut state.new), state.kept.clone())
        };
        if !in_tree {
            rows.iter().for_each(|row| write(&mut current, row));
        }
        let own = SolveOptions {
            time_limit: opts.time_limit.map(|t| t.saturating_sub(began.elapsed())),
            max_nodes: opts.max_nodes.saturating_sub(nodes),
            start: kept.or_else(|| start.clone()),
            judge: asks_first.then(|| judge.clone()),
            first_point: None,
            memory: None,
            ..opts.clone()
        };
        let found = {
            let _form = stands_as_it_is(&current, given);
            let _stoppable = clock::stoppable();
            let _asking = falls::asks_on_the_way();
            match asks_first {
                true => crate::solve(&current, &own).map(Some),
                false => by(&current, &own),
            }
        };
        let mut found = match (found, &last) {
            (Ok(Some(found)), _) => found,
            (Ok(None), None) => return Ok(None),
            (Err(why), None) => return Err(why),
            // The model with the rows is not one of `by`, or too much for it: what is known stays.
            (Ok(None) | Err(_), Some(_)) => {
                over = false;
                break;
            }
        };
        nodes += found.nodes;
        if matches!(
            found.status,
            SolveStatus::Unbounded | SolveStatus::InfeasibleOrUnbounded
        ) {
            // Nobody was asked about the points on the way there.
            (found.status, found.bound) = (SolveStatus::Unresolved, None);
        }
        if let Some(p) = found.x.as_deref().and_then(|x| check.check(x).ok()) {
            ask(&p.x, p.objective);
        }
        let state = lock(&state);
        bound = state.tighter(bound, found.bound);
        let anew = !state.new.is_empty() && !in_tree;
        let next = anew || (state.bare && !asks_first);
        over = !next;
        asks_first |= state.bare;
        last = Some(found);
        let raised = (opts.interrupt.as_ref()).is_some_and(|f| f.load(Ordering::Relaxed))
            || cuts.as_ref().is_some_and(|c| c.is_over());
        let late = opts.time_limit.is_some_and(|t| began.elapsed() >= t);
        if over || raised || late || nodes >= opts.max_nodes {
            break;
        }
    }
    drop(watching);
    let state = &mut *lock(&state);
    let mut answer = last.expect("a search has ended");
    let raised = (opts.interrupt.as_ref()).is_some_and(|f| f.load(Ordering::Relaxed));
    let late = opts.time_limit.is_some_and(|t| began.elapsed() >= t);
    let doubted = state.doubted.is_some();
    let empty = over && !doubted && answer.status == SolveStatus::Infeasible;
    let ended = over && (doubted || answer.status == SolveStatus::Unresolved);
    if doubted && answer.status == SolveStatus::Infeasible && over {
        bound = Some(sign * f64::INFINITY); // of the points that nobody doubts
    }
    let bound = state.beside_doubts(bound);
    answer.nodes = nodes;
    (answer.x, answer.objective) = (state.kept.take(), state.so_far.best);
    answer.solutions = state.said.values().filter(|kept| **kept).count();
    // Within the tolerances of the check a point can pass a bound.
    let value = answer.objective.map(|v| sign * v);
    answer.bound = bound.map(|b| sign * value.map_or(sign * b, |v| v.min(sign * b)));
    let closed = |b: f64| value.is_some_and(|v| linear::gap_closed(v, sign * b, opts));
    answer.status = match answer.status {
        _ if answer.bound.is_some_and(closed) => SolveStatus::Optimal,
        _ if empty && answer.x.is_none() => SolveStatus::Infeasible,
        _ if raised => SolveStatus::Interrupted,
        _ if late => SolveStatus::TimeLimit,
        _ if nodes >= opts.max_nodes => SolveStatus::NodeLimit,
        SolveStatus::TimeLimit => SolveStatus::TimeLimit,
        _ => SolveStatus::Unresolved,
    };
    if answer.status == SolveStatus::Infeasible {
        answer.bound = None;
    }
    let left_out = ended && state.refused > 0 && answer.status == SolveStatus::Unresolved;
    Ok(Some(JudgedAnswer {
        solution: answer,
        refused: state.refused,
        left_out,
    }))
}

/// Add `row` to `model`, which has a scalar per variable.
pub(crate) fn write(model: &mut ModelRepr, row: &Row) {
    let body = sum_of(model, &row.terms, 0.0);
    let sides = [
        (ConstraintSense::Ge, row.lower),
        (ConstraintSense::Le, row.upper),
    ];
    for (sense, rhs) in sides {
        if rhs.is_finite() {
            model.constraints.push(ConstraintRepr {
                body,
                sense,
                rhs,
                name: None,
            });
        }
    }
}

/// `off` and the sum of `terms`, in the arena of `model`, which has a scalar per variable.
pub(crate) fn sum_of(model: &mut ModelRepr, of: &[(usize, f64)], off: f64) -> ExprId {
    let mut terms = Vec::new();
    for &(j, a) in of {
        let v = &model.variables[j];
        let x = model.arena.add(ExprNode::Variable {
            name: v.name.clone(),
            index: j,
            size: 1,
            shape: v.shape.clone(),
        });
        let a = model.arena.add(ExprNode::Constant(a));
        terms.push(model.arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: a,
            right: x,
        }));
    }
    if off != 0.0 {
        terms.push(model.arena.add(ExprNode::Constant(off)));
    }
    match terms[..] {
        [] => model.arena.add(ExprNode::Constant(0.0)),
        [one] => one,
        _ => model.arena.add(ExprNode::SumOver { terms }),
    }
}
