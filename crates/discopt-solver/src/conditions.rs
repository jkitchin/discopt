//! The conditions of a `.nl` file as the constraints of [`crate::logic`], and the models
//! whose logic cannot be written as rows.
//!
//! A strict inequality has no form of its own in a solver with tolerances. Over integers it
//! is moved to the next one. Otherwise the conditions are written twice: with the limits of
//! the strict ones in them, which keeps each point of the file, and with these held by a
//! margin, which keeps only points of the file. The first gives the bound. Its point is the
//! answer where the second keeps it, and if not, the second is solved for one.

use crate::blocks::{columns, terms};
use crate::cases::{with_names, Refusal, Search};
use crate::disjunct::{Parts, Writing};
use crate::formula::{truth, Node, ANY};
use crate::linear::gap_closed;
use crate::logic::{fixed, name_rows, off, Group, Logic, LogicRow, Lowered, INF};
use crate::model::{scaled, sum_of};
use crate::separate::CUT_TOL;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_build::BuildRefusal;
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintRepr, ConstraintSense, ExprId, ExprNode, ModelRepr, VarType};
use discopt_core::nl_conditions::{is_integral, NlCompare, NlCondition};
use discopt_core::nl_parser::ParsedNl;
use discopt_core::presolve::fbbt::{forward_propagate_into, FwdScratch, Interval};
use std::collections::BTreeMap;

/// How far from its limit a strict inequality is held, relative to the limit and the largest
/// term. More than what
/// a point may miss a row by.
const MARGIN: f64 = 2e-6;
/// Most parts that the conditions of a file may have when those they share are written out.
const MAX_PARTS: usize = 1_000_000;
/// Room around the bounds of an added column, relative.
const ROOM: f64 = 1e-6;

/// The conditions of a file as constraints.
pub(crate) struct Written {
    /// The model of the file, with bounds for its added columns.
    pub(crate) model: ModelRepr,
    pub(crate) parts: Vec<Part>,
}

/// One condition.
pub(crate) struct Part {
    pub(crate) name: String,
    /// Each point of the file keeps these.
    pub(crate) closed: Conditions,
    /// Where it has strict inequalities, a form that only points of the file keep.
    pub(crate) tight: Option<Conditions>,
}

#[derive(Default)]
pub(crate) struct Conditions {
    pub(crate) rows: Vec<LogicRow>,
    pub(crate) logic: Vec<Logic>,
}

#[derive(Clone, Debug)]
enum Tree {
    True,
    False,
    Row(LogicRow),
    /// The 0/1 column has the value.
    Is(usize, bool),
    All(Vec<Tree>),
    Any(Vec<Tree>),
}

/// `All` or `Any` of `parts`.
fn list(parts: Vec<Tree>, all: bool) -> Tree {
    let mut flat = Vec::with_capacity(parts.len());
    let mut known: BTreeMap<usize, bool> = BTreeMap::new();
    let mut stack: Vec<Tree> = parts.into_iter().rev().collect();
    let (nothing, settled) = match all {
        true => (Tree::True, Tree::False),
        false => (Tree::False, Tree::True),
    };
    while let Some(part) = stack.pop() {
        match part {
            Tree::True if all => {}
            Tree::False if !all => {}
            Tree::True | Tree::False => return settled,
            Tree::All(inner) if all => stack.extend(inner.into_iter().rev()),
            Tree::Any(inner) if !all => stack.extend(inner.into_iter().rev()),
            Tree::Is(z, value) => match known.insert(z, value) {
                None => flat.push(Tree::Is(z, value)),
                Some(before) if before == value => {}
                Some(_) => return settled,
            },
            other => flat.push(other),
        }
    }
    match flat.len() {
        0 => nothing,
        1 => flat.pop().expect("one"),
        _ if all => Tree::All(flat),
        _ => Tree::Any(flat),
    }
}

/// The parts of an `All`, or the one.
fn each(tree: Tree) -> Vec<Tree> {
    match tree {
        Tree::All(parts) => parts,
        one => vec![one],
    }
}

/// `tree` as a formula, if it is over 0/1 columns only.
fn formula(tree: &Tree) -> Option<Node<usize>> {
    let count = |parts: &[Tree], least: usize| {
        let of = parts.iter().map(formula).collect::<Option<Vec<_>>>()?;
        Some(Node::Count {
            least,
            most: ANY,
            of,
        })
    };
    match tree {
        Tree::Is(z, true) => Some(Node::Is(*z)),
        Tree::Is(z, false) => Some(Node::Not(Box::new(Node::Is(*z)))),
        Tree::All(parts) => count(parts, parts.len()),
        Tree::Any(parts) => count(parts, 1),
        _ => None,
    }
}

/// Write the conditions of `nl`. `Err` says why not.
pub(crate) fn write(nl: &ParsedNl) -> Result<Written, String> {
    let mut reader = Reader {
        conditions: &nl.conditions,
        model: nl.model.clone(),
        own: nl.own_vars,
        parts: 0,
        strict: false,
        box_: Vec::new(),
        scratch: FwdScratch::new(),
    };
    let mut trees = Vec::with_capacity(nl.hold.len());
    for &k in &nl.hold {
        reader.strict = false;
        let closed = reader.tree(k, true, false)?;
        let tight = match reader.strict {
            true => Some(reader.tree(k, true, true)?),
            false => None,
        };
        trees.push((format!("condition {k}"), closed, tight));
    }
    reader.bound(trees.iter().map(|t| &t.1));
    let part = |(name, closed, tight): (String, Tree, Option<Tree>)| {
        let of = |tree| {
            let mut out = Conditions::default();
            out.add(tree, &name);
            out
        };
        Part {
            closed: of(closed),
            tight: tight.map(of),
            name,
        }
    };
    Ok(Written {
        parts: trees.into_iter().map(part).collect(),
        model: reader.model,
    })
}

struct Reader<'a> {
    conditions: &'a [NlCondition],
    model: ModelRepr,
    own: usize,
    parts: usize,
    /// Whether there was a strict inequality.
    strict: bool,
    box_: Vec<Interval>,
    scratch: FwdScratch,
}

impl Reader<'_> {
    /// Condition `k`, or its opposite where `value` is false.
    fn tree(&mut self, k: usize, value: bool, tight: bool) -> Result<Tree, String> {
        self.parts += 1;
        if self.parts > MAX_PARTS {
            return Err(format!(
                "the conditions of the file have more than {MAX_PARTS} parts"
            ));
        }
        let conditions = self.conditions;
        Ok(match &conditions[k] {
            NlCondition::Const(c) if *c == value => Tree::True,
            NlCondition::Const(_) => Tree::False,
            NlCondition::Not(inner) => self.tree(*inner, !value, tight)?,
            NlCondition::All(inner) | NlCondition::Any(inner) => {
                let all = matches!(conditions[k], NlCondition::All(_));
                let parts = (inner.iter())
                    .map(|&i| self.tree(i, value, tight))
                    .collect::<Result<_, _>>()?;
                list(parts, all == value)
            }
            NlCondition::Compare {
                op,
                left,
                right,
                defs,
            } => {
                let mut parts = (defs.iter())
                    .map(|&d| self.tree(d, true, tight))
                    .collect::<Result<Vec<_>, _>>()?;
                let op = if value { *op } else { opposite(*op) };
                parts.push(self.compare(op, *left, *right, tight));
                list(parts, true)
            }
        })
    }

    fn compare(&mut self, op: NlCompare, left: ExprId, right: ExprId, tight: bool) -> Tree {
        let arena = &self.model.arena;
        let of_left = terms(arena, left);
        let of_right = terms(arena, right).into_iter().map(|(s, id)| (-s, id));
        let (mut linear, mut rest) = (Vec::<(usize, f64)>::new(), Vec::new());
        let (mut at, mut side) = (BTreeMap::new(), 0.0);
        for (s, id) in of_left.into_iter().chain(of_right) {
            match arena.get(id) {
                ExprNode::Constant(v) => side -= s * v,
                ExprNode::Variable { index, size: 1, .. } => {
                    let k = *at.entry(*index).or_insert(linear.len());
                    match linear.get_mut(k) {
                        Some(term) => term.1 += s,
                        None => linear.push((*index, s)),
                    }
                }
                _ => rest.push((s, id)),
            }
        }
        linear.retain(|t| t.1 != 0.0);
        let variables = &self.model.variables;
        let whole = |j: usize| variables[j].var_type != VarType::Continuous;
        if rest.is_empty() {
            if linear.is_empty() {
                return match op.holds(0.0, side) {
                    true => Tree::True,
                    false => Tree::False,
                };
            }
            if let [(z, a)] = linear[..] {
                let v = &variables[z];
                let switch = v.var_type == VarType::Binary
                    || v.var_type == VarType::Integer && v.lb[0] >= 0.0 && v.ub[0] <= 1.0;
                if switch {
                    return match (op.holds(0.0, side), op.holds(a, side)) {
                        (true, true) => Tree::True,
                        (false, false) => Tree::False,
                        (_, at_one) => Tree::Is(z, at_one),
                    };
                }
            }
        }
        let small = |a: f64| a.fract() == 0.0 && a.abs() < 1e9;
        let integral = side.abs() < 1e15
            && linear.iter().all(|&(j, a)| whole(j) && small(a))
            && (rest.iter()).all(|&(s, id)| small(s) && is_integral(arena, id, &whole));
        // What the linear part can be, by the declared bounds.
        let range = rest.is_empty().then(|| {
            let end = |up: bool| -> f64 {
                let of = |&(j, a): &(usize, f64)| {
                    let v = &variables[j];
                    a * wide(if (a > 0.0) == up { v.ub[0] } else { v.lb[0] })
                };
                linear.iter().map(of).sum()
            };
            (end(false), end(true))
        });
        let rest = (!rest.is_empty()).then(|| {
            let arena = &mut self.model.arena;
            let scaled = rest.into_iter().map(|(s, id)| scaled(arena, s, id));
            let scaled = scaled.collect();
            sum_of(arena, scaled)
        });
        let row = |lower: f64, upper: f64| {
            if let Some((lo, hi)) = range {
                if lo >= lower && hi <= upper {
                    return Tree::True;
                }
                let past = |by: f64, side: f64| by > ROOM * side.abs().max(1.0);
                if past(lo - upper, upper) || past(lower - hi, lower) {
                    return Tree::False;
                }
            }
            Tree::Row(LogicRow {
                terms: linear.clone(),
                rest,
                lower,
                upper,
            })
        };
        let open = f64::INFINITY;
        let strict = matches!(op, NlCompare::Lt | NlCompare::Gt | NlCompare::Ne);
        // The nearest values on either side that are not `side`.
        let (below, above) = match (integral, tight) {
            (true, _) => (side.ceil() - 1.0, side.floor() + 1.0),
            (_, true) => {
                let most = |j: usize| variables[j].lb[0].abs().max(variables[j].ub[0].abs());
                let margin = MARGIN * side.abs().max(size(&linear, most));
                (side - margin, side + margin)
            }
            _ => (side, side),
        };
        self.strict |= strict && !integral;
        match op {
            NlCompare::Le => row(-open, side),
            NlCompare::Ge => row(side, open),
            NlCompare::Eq if integral && side.fract() != 0.0 => Tree::False,
            NlCompare::Eq => row(side, side),
            NlCompare::Lt => row(-open, below),
            NlCompare::Gt => row(above, open),
            NlCompare::Ne if integral && side.fract() != 0.0 => Tree::True,
            NlCompare::Ne if !integral && !tight => Tree::True,
            NlCompare::Ne => list(vec![row(-open, below), row(above, open)], false),
        }
    }

    /// Give the added columns the bounds that what they stand for has.
    fn bound<'t>(&mut self, trees: impl Iterator<Item = &'t Tree>) {
        if self.model.variables.len() == self.own {
            return;
        }
        let ends = |v: &discopt_core::expr::VarInfo| Interval::new(wide(v.lb[0]), wide(v.ub[0]));
        self.box_ = self.model.variables.iter().map(ends).collect();
        let mut maybe = Box_::new();
        for tree in trees {
            let mut found = Found::default();
            self.refine(tree, &mut found);
            for (j, range) in found.sure {
                if j >= self.own {
                    self.box_[j] = range;
                }
            }
            for (j, range) in found.maybe {
                widen(&mut maybe, j, range);
            }
        }
        for j in self.own..self.box_.len() {
            let v = &mut self.model.variables[j];
            if v.var_type == VarType::Binary {
                continue;
            }
            let mut range = self.box_[j];
            if let (true, Some(r)) = (range.lo == -INF && range.hi == INF, maybe.get(&j)) {
                range = *r;
            }
            let room = |b: f64| ROOM * b.abs().max(1.0);
            let (mut lo, mut hi) = (range.lo - room(range.lo), range.hi + room(range.hi));
            if v.var_type == VarType::Integer {
                (lo, hi) = (lo.ceil(), hi.floor());
            }
            if lo <= hi {
                v.lb[0] = if lo > -1e15 { lo } else { f64::NEG_INFINITY };
                v.ub[0] = if hi < 1e15 { hi } else { f64::INFINITY };
            }
        }
    }

    /// Put what follows from `tree` in `found`. False where nothing keeps it.
    fn refine(&mut self, tree: &Tree, found: &mut Found) -> bool {
        match tree {
            Tree::True | Tree::Is(..) => true,
            Tree::False => false,
            Tree::Row(row) => self.refine_row(row, &mut found.sure),
            Tree::All(parts) => {
                // Once more, as a part may follow from a later one.
                (0..2).all(|_| parts.iter().all(|p| self.refine(p, found)))
            }
            Tree::Any(parts) => {
                let mut cases = Vec::new();
                for part in parts {
                    let mut case = Found {
                        sure: found.sure.clone(),
                        maybe: Box_::new(),
                    };
                    if self.refine(part, &mut case) {
                        cases.push(case);
                    }
                }
                let Some(first) = cases.first() else {
                    return false;
                };
                // In each case there is a range: one of them is the column's.
                let sure: Vec<usize> = (first.sure.keys().copied())
                    .filter(|j| cases.iter().all(|c| c.sure.contains_key(j)))
                    .collect();
                for &j in &sure {
                    let mut hull = Box_::new();
                    for case in &cases {
                        widen(&mut hull, j, case.sure[&j]);
                    }
                    found.sure.insert(j, hull[&j]);
                }
                // In some only: where there is none, nothing reads the column and it may
                // have any value.
                for case in cases {
                    for (j, range) in case.sure.into_iter().chain(case.maybe) {
                        if j >= self.own && !found.sure.contains_key(&j) {
                            widen(&mut found.maybe, j, range);
                        }
                    }
                }
                true
            }
        }
    }

    fn refine_row(&mut self, row: &LogicRow, sure: &mut Box_) -> bool {
        fn now(j: usize, sure: &Box_, base: &[Interval]) -> Interval {
            sure.get(&j).copied().unwrap_or(base[j])
        }
        let mut ranges: Vec<(f64, f64)> = Vec::with_capacity(row.terms.len() + 1);
        for &(j, a) in &row.terms {
            let b = now(j, sure, &self.box_);
            ranges.push(if a > 0.0 {
                (a * wide(b.lo), a * wide(b.hi))
            } else {
                (a * wide(b.hi), a * wide(b.lo))
            });
        }
        if let Some(rest) = row.rest {
            let inside = columns(&self.model.arena, rest).unwrap_or_default();
            for &j in inside.iter().filter(|&&j| j >= self.own) {
                let range = now(j, sure, &self.box_);
                sure.insert(j, range);
            }
            let before: Vec<(usize, Interval)> = sure.keys().map(|&j| (j, self.box_[j])).collect();
            for (&j, &range) in sure.iter() {
                self.box_[j] = range;
            }
            let arena = &self.model.arena;
            let of = forward_propagate_into(arena, rest, &self.box_, &mut self.scratch)[rest.0];
            for (j, range) in before {
                self.box_[j] = range;
            }
            let nowhere = of.lo.is_nan() || of.hi.is_nan() || of.lo > of.hi;
            ranges.push(match nowhere {
                true => (f64::NEG_INFINITY, f64::INFINITY),
                false => (wide(of.lo), wide(of.hi)),
            });
        }
        // The others' ends are summed anew for each: no difference of large sums. A long
        // row says little about one of its columns.
        let few = ranges.len() <= 64;
        for (k, &(j, a)) in row.terms.iter().enumerate() {
            let old = now(j, sure, &self.box_);
            let mut new = (wide(old.lo), wide(old.hi));
            if few {
                let (mut lo, mut hi) = (0.0, 0.0);
                for (_, r) in ranges.iter().enumerate().filter(|(i, _)| *i != k) {
                    (lo, hi) = (lo + r.0, hi + r.1);
                }
                let (from, to) = ((row.lower - hi) / a, (row.upper - lo) / a);
                let (from, to) = if a > 0.0 { (from, to) } else { (to, from) };
                let room = |b: f64| 1e-9 * (b.abs().max(1.0) + (lo.abs().min(hi.abs()) / a.abs()));
                // A NaN from an open end leaves the old one.
                new = (new.0.max(from - room(from)), new.1.min(to + room(to)));
            }
            if new.0 > new.1 {
                return false;
            }
            sure.insert(j, Interval::new(new.0.max(-INF), new.1.min(INF)));
        }
        true
    }
}

type Box_ = BTreeMap<usize, Interval>;

/// The ranges that follow from a condition.
#[derive(Default)]
struct Found {
    sure: Box_,
    /// Of added columns, where something reads them.
    maybe: Box_,
}

fn widen(into: &mut Box_, j: usize, range: Interval) {
    let hull = into.entry(j).or_insert(range);
    *hull = Interval::new(hull.lo.min(range.lo), hull.hi.max(range.hi));
}

/// A bound of 1e20 or more is none.
fn wide(b: f64) -> f64 {
    match b.abs() >= INF {
        true => b.signum() * f64::INFINITY,
        false => b,
    }
}

fn opposite(op: NlCompare) -> NlCompare {
    match op {
        NlCompare::Lt => NlCompare::Ge,
        NlCompare::Le => NlCompare::Gt,
        NlCompare::Eq => NlCompare::Ne,
        NlCompare::Ge => NlCompare::Lt,
        NlCompare::Gt => NlCompare::Le,
        NlCompare::Ne => NlCompare::Eq,
    }
}

impl Conditions {
    /// The constraints that say `tree`.
    fn add(&mut self, tree: Tree, name: &str) {
        let name = || name.to_string();
        match tree {
            Tree::True => {}
            // No point has `0 = 1`.
            Tree::False => self.rows.push(LogicRow {
                terms: Vec::new(),
                rest: None,
                lower: 1.0,
                upper: 1.0,
            }),
            Tree::Row(row) => self.rows.push(row),
            Tree::Is(z, value) => self.rows.push(fixed(z, f64::from(u8::from(value)))),
            Tree::All(parts) => parts.into_iter().for_each(|p| self.add(p, &name())),
            tree @ Tree::Any(_) => {
                if let Some(node) = formula(&tree) {
                    return self.logic.push(Logic::Formula { name: name(), node });
                }
                let Tree::Any(mut parts) = tree else {
                    unreachable!("matched")
                };
                // `z and A, or not z and B` is `z => A` and `not z => B`.
                if let [a, b] = &parts[..] {
                    if let Some((z, value)) = switch_between(a, b) {
                        let b = parts.pop().expect("two");
                        let a = parts.pop().expect("two");
                        for (case, value) in [(a, value), (b, !value)] {
                            for part in each(case) {
                                self.add(list(vec![Tree::Is(z, !value), part], false), &name());
                            }
                        }
                        return;
                    }
                    let lone = parts.iter().position(|p| matches!(p, Tree::Is(..)));
                    if let Some(k) = lone {
                        let Tree::Is(z, value) = parts.remove(k) else {
                            unreachable!("found")
                        };
                        let other = parts.pop().expect("two");
                        if let Tree::Row(row) = other {
                            return self.logic.push(Logic::Indicator {
                                name: name(),
                                switch: z,
                                when: !value,
                                row,
                            });
                        }
                        for part in each(other) {
                            self.add(list(vec![Tree::Is(z, value), part], false), &name());
                        }
                        return;
                    }
                }
                self.logic.push(either(parts, name()));
            }
        }
    }

    /// Whether `x` keeps them.
    pub(crate) fn hold(&self, model: &ModelRepr, x: &[f64]) -> bool {
        let row = |r: &LogicRow| keeps(r, model, x);
        self.rows.iter().all(row) && self.logic.iter().all(|l| holds(l, model, x))
    }

    /// `model` with the rows that these have at `x`, if it keeps them.
    pub(crate) fn applied(&self, model: &ModelRepr, x: &[f64]) -> Option<ModelRepr> {
        if !self.hold(model, x) {
            return None;
        }
        let mut there = model.clone();
        add_rows(&mut there, self.rows.clone(), "a row");
        for item in &self.logic {
            add_rows(&mut there, applied(item, model, x), "a condition");
        }
        Some(there)
    }

    /// `x` as a point of `model` with these, if it is one.
    pub(crate) fn check(&self, model: &ModelRepr, x: &[f64]) -> Option<CheckedPoint> {
        let point = PointCheck::new(&self.applied(model, x)?)
            .ok()?
            .check(x)
            .ok()?;
        // The check rounds what is integer.
        self.hold(model, &point.x).then_some(point)
    }

    /// Add a row to `model` for each of these that says which it is and keeps every point, so
    /// that a [`Shape`](discopt_core::bnb::search_memory::Shape) tells models by them.
    pub(crate) fn mark(&self, model: &mut ModelRepr) {
        let rows = self.rows.iter().map(|row| {
            let mut m = Mark::of(model, 0);
            m.row(row);
            m.end()
        });
        let mut bodies: Vec<ExprId> = rows.collect();
        for item in &self.logic {
            bodies.push(mark(item, model));
        }
        let free = |body| ConstraintRepr {
            body,
            sense: ConstraintSense::Le,
            rhs: f64::INFINITY,
            name: None,
        };
        model.constraints.extend(bodies.into_iter().map(free));
    }
}

/// A list of numbers and expressions as one sum. Its value means nothing. Each list begins
/// with its kind and each of no fixed length with that, so that no two conditions have the
/// same one.
struct Mark<'a> {
    model: &'a mut ModelRepr,
    terms: Vec<ExprId>,
}

impl<'a> Mark<'a> {
    fn of(model: &'a mut ModelRepr, kind: usize) -> Self {
        let mut mark = Mark {
            model,
            terms: Vec::new(),
        };
        mark.count(kind);
        mark
    }

    fn number(&mut self, v: f64) {
        self.terms.push(self.model.arena.add(ExprNode::Constant(v)));
    }

    fn count(&mut self, n: usize) {
        self.number(n as f64);
    }

    /// A number that can be missing.
    fn maybe(&mut self, v: Option<usize>) {
        self.count(v.map_or(0, |v| v + 1));
    }

    fn column(&mut self, index: usize) {
        let node = ExprNode::Variable {
            name: self.model.variables[index].name.clone(),
            index,
            size: 1,
            shape: vec![],
        };
        self.terms.push(self.model.arena.add(node));
    }

    fn row(&mut self, row: &LogicRow) {
        for side in [row.lower, row.upper] {
            // An infinite one would leave no value to the sum.
            self.count(usize::from(side.is_finite()));
            self.number(if side.is_finite() { side } else { 0.0 });
        }
        self.count(row.terms.len());
        for &(j, a) in &row.terms {
            self.number(a);
            self.column(j);
        }
        self.count(usize::from(row.rest.is_some()));
        self.terms.extend(row.rest);
    }

    fn formula(&mut self, node: &Node<usize>) {
        match node {
            Node::Is(z) => {
                self.count(0);
                self.column(*z);
            }
            Node::Not(inner) => {
                self.count(1);
                self.formula(inner);
            }
            Node::Count { least, most, of } => {
                self.count(2);
                self.count(*least);
                self.maybe((*most != ANY).then_some(*most));
                self.count(of.len());
                of.iter().for_each(|part| self.formula(part));
            }
            Node::Same(a, b) => {
                self.count(3);
                self.formula(a);
                self.formula(b);
            }
        }
    }

    fn end(self) -> ExprId {
        let terms = self.terms;
        self.model.arena.add(ExprNode::SumOver { terms })
    }
}

/// What `item` says, as a [`Mark`]. Its name and the way it is written are not in it.
fn mark(item: &Logic, model: &mut ModelRepr) -> ExprId {
    match item {
        Logic::Indicator {
            switch, when, row, ..
        } => {
            let mut m = Mark::of(model, 1);
            m.column(*switch);
            m.count(usize::from(*when));
            m.row(row);
            m.end()
        }
        Logic::Either {
            alternatives,
            groups,
            names,
            ..
        } => {
            let mut m = Mark::of(model, 2);
            m.count(alternatives.len());
            for (rows, name) in alternatives.iter().zip(names) {
                m.count(usize::from(name.is_some()));
                name.iter().for_each(|&z| m.column(z));
                m.count(rows.len());
                rows.iter().for_each(|row| m.row(row));
            }
            m.count(groups.len());
            for group in groups {
                m.maybe(group.under);
                m.count(group.members.len());
                group.members.iter().for_each(|&k| m.count(k));
            }
            m.end()
        }
        Logic::Formula { node, .. } => {
            let mut m = Mark::of(model, 3);
            m.formula(node);
            m.end()
        }
        Logic::Sos { most, members, .. } => {
            let mut m = Mark::of(model, 4);
            m.count(*most);
            m.count(members.len());
            members.iter().for_each(|&j| m.column(j));
            m.end()
        }
    }
}

/// The alternatives chosen at `x`: in each group that applies the one whose name is 1, or
/// without a name the first whose rows hold. `None` where a group has none.
fn chosen(
    alternatives: &[Vec<LogicRow>],
    groups: &[Group],
    names: &[Option<usize>],
    model: &ModelRepr,
    x: &[f64],
) -> Option<Vec<usize>> {
    let named = |k: usize| {
        name_rows(groups, names, k)
            .iter()
            .all(|&(z, v)| (x[z] > 0.5) == (v > 0.5))
    };
    // From the innermost groups out.
    let mut fine: Vec<bool> = (alternatives.iter().enumerate())
        .map(|(k, rows)| named(k) && rows.iter().all(|r| keeps(r, model, x)))
        .collect();
    for group in groups.iter().rev() {
        let any = group.members.iter().any(|&k| fine[k]);
        match group.under {
            Some(k) => fine[k] &= any,
            None if !any => return None,
            None => {}
        }
    }
    let mut out = Vec::new();
    for group in groups {
        if group.under.is_none_or(|k| out.contains(&k)) {
            out.extend(group.members.iter().copied().find(|&k| fine[k]));
        }
    }
    Some(out)
}

/// The rows that `item`, which `x` keeps, has there.
fn applied(item: &Logic, model: &ModelRepr, x: &[f64]) -> Vec<LogicRow> {
    match item {
        Logic::Indicator {
            switch, when, row, ..
        } => {
            let on = (x[*switch] > 0.5) == *when;
            on.then(|| row.clone()).into_iter().collect()
        }
        Logic::Either {
            alternatives,
            groups,
            names,
            ..
        } => {
            let chosen = chosen(alternatives, groups, names, model, x).unwrap_or_default();
            let rows = |&k: &usize| {
                let named = name_rows(groups, names, k).into_iter();
                let named = named.map(|(z, v)| fixed(z, v));
                alternatives[k].iter().cloned().chain(named)
            };
            chosen.iter().flat_map(rows).collect()
        }
        Logic::Formula { .. } => Vec::new(),
        Logic::Sos { most, members, .. } => {
            let first = members.iter().position(|&j| x[j].abs() > CUT_TOL);
            let first = first.unwrap_or(0);
            let out = |(k, &j): (usize, &usize)| {
                (!(first..first + most).contains(&k)).then(|| fixed(j, 0.0))
            };
            members.iter().enumerate().filter_map(out).collect()
        }
    }
}

/// The largest of 1 and of `terms` with its column at `at`, but no more than 100.
fn size(terms: &[(usize, f64)], at: impl Fn(usize) -> f64) -> f64 {
    let each = terms.iter().map(|&(j, a)| (a * at(j)).abs());
    each.fold(1.0, f64::max).min(100.0)
}

/// Whether `x` keeps `row`, up to less than the margin of a strict inequality.
fn keeps(row: &LogicRow, model: &ModelRepr, x: &[f64]) -> bool {
    off(&model.arena, row, x) <= CUT_TOL * size(&row.terms, |j| x[j])
}

/// A 0/1 column that is one value in all of `a` and the other in all of `b`.
fn switch_between(a: &Tree, b: &Tree) -> Option<(usize, bool)> {
    let switches = |t: &Tree| -> Vec<(usize, bool)> {
        let parts = match t {
            Tree::All(parts) => &parts[..],
            one => std::slice::from_ref(one),
        };
        let is = |p: &Tree| match p {
            Tree::Is(z, value) => Some((*z, *value)),
            _ => None,
        };
        parts.iter().filter_map(is).collect()
    };
    let of_b = switches(b);
    (switches(a).into_iter()).find(|&(z, value)| of_b.contains(&(z, !value)))
}

fn either(parts: Vec<Tree>, name: String) -> Logic {
    let (mut alternatives, mut groups) = (Vec::new(), Vec::new());
    let mut open = std::collections::VecDeque::from([(None, parts)]);
    while let Some((under, parts)) = open.pop_front() {
        let mut members = Vec::with_capacity(parts.len());
        for part in parts {
            let k = alternatives.len();
            let mut rows = Vec::new();
            for part in each(part) {
                match part {
                    Tree::Row(row) => rows.push(row),
                    Tree::Is(z, value) => rows.push(fixed(z, f64::from(u8::from(value)))),
                    Tree::Any(parts) => open.push_back((Some(k), parts)),
                    _ => unreachable!("a list has no constants and no list of its own kind"),
                }
            }
            alternatives.push(rows);
            members.push(k);
        }
        groups.push(Group { under, members });
    }
    of_cases(name, alternatives, groups)
}

fn of_cases(name: String, alternatives: Vec<Vec<LogicRow>>, groups: Vec<Group>) -> Logic {
    Logic::Either {
        name,
        names: vec![None; alternatives.len()],
        alternatives,
        groups,
        how: Writing::BigM,
        parts: Parts::Most(usize::MAX),
    }
}

/// Whether `x` keeps `item`.
fn holds(item: &Logic, model: &ModelRepr, x: &[f64]) -> bool {
    let row = |r: &LogicRow| keeps(r, model, x);
    match item {
        Logic::Indicator {
            switch,
            when,
            row: r,
            ..
        } => (x[*switch] > 0.5) != *when || row(r),
        Logic::Formula { node, .. } => {
            let known: Vec<Option<bool>> = x.iter().map(|&v| Some(v > 0.5)).collect();
            truth(node, &known) == Some(true)
        }
        Logic::Either {
            alternatives,
            groups,
            names,
            ..
        } => chosen(alternatives, groups, names, model, x).is_some(),
        Logic::Sos { most, members, .. } => {
            let on: Vec<usize> = (0..members.len())
                .filter(|&k| x[members[k]].abs() > CUT_TOL)
                .collect();
            match (on.first(), on.last()) {
                (Some(a), Some(b)) => b - a < *most,
                _ => true,
            }
        }
    }
}

/// What of `logic` has no finite bound, as choices between cases, which need none, and the rest.
pub(crate) fn as_cases(
    base: &ModelRepr,
    logic: Vec<Logic>,
    deadline: Option<Instant>,
) -> (Vec<Logic>, Vec<Logic>) {
    let fits = Lowered::fits(base, &logic, deadline);
    let change = |item: Logic| {
        let (name, cases) = match item {
            Logic::Indicator {
                name,
                switch,
                when,
                row,
            } => {
                let is = |value: bool| fixed(switch, f64::from(u8::from(value)));
                (name, vec![vec![is(!when)], vec![is(when), row]])
            }
            Logic::Sos {
                name,
                most,
                members,
            } => {
                let zero = |from: usize| {
                    let inside = move |k: usize| (from..from + most).contains(&k);
                    (members.iter().enumerate())
                        .filter(move |(k, _)| !inside(*k))
                        .map(|(_, &j)| fixed(j, 0.0))
                        .collect()
                };
                let cases = (0..=members.len().saturating_sub(most)).map(zero).collect();
                (name, cases)
            }
            other => return other,
        };
        let members = (0..cases.len()).collect();
        let whole = Group {
            under: None,
            members,
        };
        of_cases(name, cases, vec![whole])
    };
    let (mut open, mut rest) = (Vec::new(), Vec::new());
    for (item, fits) in logic.into_iter().zip(fits) {
        match fits {
            true => rest.push(item),
            false => open.push(change(item)),
        }
    }

    (open, rest)
}

/// Solve `base` with `logic`, for which there are not the bounds to write it as rows.
fn solve_cases(
    base: &ModelRepr,
    logic: Vec<Logic>,
    opts: &SolveOptions,
) -> Result<Solution, Refusal> {
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    let (open, rest) = as_cases(base, logic, deadline);
    let base = with_names(base.clone(), &open);
    let left = deadline.map(|d| d.saturating_duration_since(Instant::now()));
    let opts = SolveOptions {
        time_limit: left,
        // That is for the answer as a whole: there are many parts, and each is solved once.
        memory: None,
        ..opts.clone()
    };
    let mut search = Search::new(&base, open, None, &opts);
    search.others.extend(rest);

    search.run()
}

/// Add `rows` to `model`.
pub(crate) fn add_rows(model: &mut ModelRepr, rows: Vec<LogicRow>, name: &str) {
    for row in rows {
        let arena = &mut model.arena;
        let mut terms = Vec::with_capacity(row.terms.len() + 1);
        for (index, a) in row.terms {
            let x = arena.add(ExprNode::Variable {
                name: model.variables[index].name.clone(),
                index,
                size: 1,
                shape: vec![],
            });
            terms.push(scaled(arena, a, x));
        }
        terms.extend(row.rest);
        let body = sum_of(arena, terms);
        let mut add = |sense, rhs| {
            model.constraints.push(ConstraintRepr {
                body,
                sense,
                rhs,
                name: Some(name.to_string()),
            })
        };
        if row.lower == row.upper {
            add(ConstraintSense::Eq, row.lower);
            continue;
        }
        if row.lower > -INF {
            add(ConstraintSense::Ge, row.lower);
        }
        if row.upper < INF {
            add(ConstraintSense::Le, row.upper);
        }
    }
}

/// Solve `base` with `logic`, as rows where it has the bounds for that, and with `tight`, the
/// form of the strict inequalities that only points of the file keep. `by` solves a model
/// without logic.
pub(crate) fn solve_with(
    base: &ModelRepr,
    logic: &[Logic],
    tight: Conditions,
    opts: &SolveOptions,
    by: &dyn Fn(&ModelRepr, &SolveOptions) -> Result<Solution, BuildRefusal>,
) -> Result<Solution, Refusal> {
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    let left = || deadline.map(|d| d.saturating_duration_since(Instant::now()));
    let one = |base: &ModelRepr, logic: Vec<Logic>, opts: &SolveOptions| {
        if logic.is_empty() {
            return by(base, opts).map_err(Refusal::Model);
        }
        let until = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
        let Ok(lowered) = Lowered::new(base.clone(), logic.clone(), until) else {
            return solve_cases(base, logic, opts);
        };
        let inner = SolveOptions {
            start: opts.start.clone().map(|s| lowered.extend(s)),
            time_limit: until.map(|d| d.saturating_duration_since(Instant::now())),
            ..opts.clone()
        };
        let found = by(lowered.model(), &inner).map_err(Refusal::Model)?;
        Ok(lowered.judge(found, opts, until))
    };
    if tight.rows.is_empty() && tight.logic.is_empty() {
        return one(base, logic.to_vec(), opts);
    }
    // The rest of the time is for a point, if this one is at the limit of an inequality.
    let first = one(
        base,
        logic.to_vec(),
        &SolveOptions {
            time_limit: opts.time_limit.map(|t| t.mul_f64(0.75)),
            ..opts.clone()
        },
    )?;
    let fine = |x: &Vec<f64>| tight.hold(base, x);
    if first.status == SolveStatus::Infeasible || first.x.as_ref().is_some_and(fine) {
        return Ok(first);
    }
    let Conditions { rows, logic: more } = tight;
    let mut model = base.clone();
    let kept = rows.clone();
    add_rows(&mut model, rows, "strict");
    let near = |mut x: Vec<f64>| {
        x.truncate(base.n_vars);
        x
    };
    let opts = SolveOptions {
        start: first.x.clone().map(near).or_else(|| opts.start.clone()),
        time_limit: left(),
        ..opts.clone()
    };
    let mut second = one(&model, [logic, &more[..]].concat(), &opts)?;
    // The tolerance of a row with large terms can be more than the margin.
    let tight = Conditions {
        rows: kept,
        logic: more,
    };
    if !second.x.as_ref().is_some_and(|x| tight.hold(base, x)) {
        (second.x, second.objective) = (None, None);
    }
    let status = joint(
        (first.status, first.bound),
        (second.status, second.objective),
        &opts,
    );
    Ok(Solution {
        status,
        bound: match status {
            SolveStatus::Unbounded => second.bound,
            _ => first.bound,
        },
        nodes: first.nodes + second.nodes,
        rejected_points: first.rejected_points + second.rejected_points,
        local_calls: first.local_calls + second.local_calls,
        local_improvements: first.local_improvements + second.local_improvements,
        local_iterations: first.local_iterations + second.local_iterations,
        root_bound: first.root_bound,
        root_at: first.root_at,
        infeasible_how: None,
        bound_contradicted: first.bound_contradicted || second.bound_contradicted,
        warning: first.warning.or(second.warning),
        ..second
    })
}

/// The status where `first` is of the model whose strict inequalities have their limits in
/// them, with its bound, and `second` of the one that keeps off them, with its objective.
fn joint(
    (first, bound): (SolveStatus, Option<f64>),
    (second, objective): (SolveStatus, Option<f64>),
    opts: &SolveOptions,
) -> SolveStatus {
    // All of the second's points are of the file.
    if second == SolveStatus::Unbounded {
        return SolveStatus::Unbounded;
    }
    if let (Some(v), Some(b)) = (objective, bound) {
        if gap_closed(v, b, opts) {
            return SolveStatus::Optimal;
        }
    }
    // What a search that came to its end says is of its own model only.
    let limit = |s: &SolveStatus| {
        use SolveStatus::{Interrupted, NodeLimit, TimeLimit};
        matches!(s, Interrupted | NodeLimit | TimeLimit)
    };
    let stopped = [second, first].into_iter().find(limit);
    stopped.unwrap_or(SolveStatus::Unresolved)
}
