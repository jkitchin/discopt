//! Indicator, SOS and either-or constraints as ordinary rows, and back.
//!
//! Lowering only ever uses a bound it can derive: the activity of a row over the
//! variables' bounds, tightened by the model's ordinary constraints. A nonlinear row is
//! in the lowered model whether it holds or not, so it is only taken where it has a value
//! at every point of those bounds. In exact
//! arithmetic the lowered model has the same solutions. In floating point a row that
//! carries a large bound tolerates more than the condition it stands for, so every
//! point is judged again on the condition itself ([`Lowered::settle`]).

use crate::disjunct::{self, Either, Parts, Writing};
use crate::formula::{self, Node};
use crate::linear::gap_closed;
use crate::model::{add_column, push_sides, scaled, sum_of, VarData};
use crate::solve;
use discopt_core::bnb::convex_solve::is_convex;
use discopt_core::bnb::elementary::Elementary;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::clock::Instant;
use discopt_core::expr::{
    BinOp, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, ObjectiveSense, VarType,
};
use discopt_core::presolve::fbbt::{fbbt_until, forward_propagate, Interval};
use std::time::Duration;

/// Propagation behind the bounds, as at the root of the search.
pub(crate) const SWEEPS: usize = 20;
pub(crate) const SWEEP_TOL: f64 = 1e-8;
/// Outward room, relative, for the rounding in a bound that was computed.
pub(crate) const ROOM: f64 = 1e-9;
/// Time to settle the best point when the solve has used its own up: this, or a tenth of
/// the time limit if that is less.
const SETTLE_MIN: Duration = Duration::from_secs(1);
/// The solver's infinity.
pub(crate) const INF: f64 = 1e20;

/// `lower <= terms + rest <= upper`, over the model's columns and arena.
#[derive(Clone, Debug)]
pub(crate) struct LogicRow {
    pub(crate) terms: Vec<(usize, f64)>,
    pub(crate) rest: Option<ExprId>,
    pub(crate) lower: f64,
    pub(crate) upper: f64,
}

/// Alternatives one of which holds: always, or where the alternative `under` is chosen.
#[derive(Clone, Debug)]
pub(crate) struct Group {
    pub(crate) under: Option<usize>,
    pub(crate) members: Vec<usize>,
}

/// A constraint that is not a row, over the model's columns.
#[derive(Clone, Debug)]
pub(crate) enum Logic {
    /// `switch == when` implies the row.
    Indicator {
        name: String,
        switch: usize,
        when: bool,
        row: LogicRow,
    },
    /// All rows of at least one of the alternatives of the first group, and for each group
    /// under a chosen alternative the same.
    Either {
        name: String,
        alternatives: Vec<Vec<LogicRow>>,
        groups: Vec<Group>,
        how: Writing,
        /// The column of the name of each alternative that has one. With a name among them
        /// one alternative of a group is chosen, and it is the one whose name is 1.
        names: Vec<Option<usize>>,
        parts: Parts,
    },
    /// The formula is true.
    Formula { name: String, node: Node<usize> },
    /// At most `most` (1 or 2) neighbours among `members` are not zero.
    Sos {
        name: String,
        most: usize,
        members: Vec<usize>,
    },
}

/// The row `column = value`.
pub(crate) fn fixed(column: usize, value: f64) -> LogicRow {
    LogicRow {
        terms: vec![(column, 1.0)],
        rest: None,
        lower: value,
        upper: value,
    }
}

/// By how much `x` misses `row`, relative to its sides.
pub(crate) fn off(arena: &ExprArena, row: &LogicRow, x: &[f64]) -> f64 {
    let linear: f64 = row.terms.iter().map(|&(j, a)| a * x[j]).sum();
    let v = linear + row.rest.map_or(0.0, |r| arena.evaluate(r, x));
    if v.is_nan() {
        return f64::INFINITY;
    }
    let by = |by: f64, side: f64| match side.is_finite() {
        true => by / side.abs().max(1.0),
        false => 0.0,
    };
    by(row.lower - v, row.lower)
        .max(by(v - row.upper, row.upper))
        .max(0.0)
}

/// The names and the value each has where alternative `k` is the chosen one of its group:
/// 1 for its own, 0 for those beside it and for all under these.
pub(crate) fn name_rows(groups: &[Group], names: &[Option<usize>], k: usize) -> Vec<(usize, f64)> {
    let mut out: Vec<_> = names[k].map(|z| (z, 1.0)).into_iter().collect();
    let own = groups.iter().find(|g| g.members.contains(&k));
    let own = own.expect("every alternative is in a group");
    let mut off: Vec<usize> = own.members.iter().copied().filter(|&j| j != k).collect();
    while let Some(j) = off.pop() {
        out.extend(names[j].map(|z| (z, 0.0)));
        let under = groups.iter().filter(|g| g.under == Some(j));
        off.extend(under.flat_map(|g| &g.members));
    }
    out
}

/// A model without [`Logic`], and the way back from its points.
pub(crate) struct Lowered {
    /// The caller's variables and ordinary constraints.
    base: ModelRepr,
    logic: Vec<Logic>,
    /// `base` with the logic as rows and extra binaries; `None` when there is none.
    full: Option<ModelRepr>,
    /// For each of `logic`, its extra binaries: one per alternative, or its name, and none for
    /// weights; per member of an
    /// SOS1 (`None` for a member that is its own); per pair of neighbours of an SOS2.
    pub(crate) switches: Vec<Vec<Option<usize>>>,
}

/// Appends rows and binaries to a model.
pub(crate) struct Writer {
    pub(crate) model: ModelRepr,
    node: Vec<ExprId>,
}

impl Writer {
    pub(crate) fn new(mut model: ModelRepr) -> Self {
        let arena = &mut model.arena;
        let node = (model.variables.iter().enumerate())
            .map(|(index, v)| {
                arena.add(ExprNode::Variable {
                    name: v.name.clone(),
                    index,
                    size: 1,
                    shape: vec![],
                })
            })
            .collect();
        Writer { model, node }
    }

    pub(crate) fn row(&mut self, terms: &[(usize, f64)], lower: f64, upper: f64, name: &str) {
        self.whole_row(terms, None, lower, upper, name);
    }

    pub(crate) fn whole_row(
        &mut self,
        terms: &[(usize, f64)],
        rest: Option<ExprId>,
        lower: f64,
        upper: f64,
        name: &str,
    ) {
        let arena = &mut self.model.arena;
        let mut parts: Vec<ExprId> = terms
            .iter()
            .map(|&(j, a)| scaled(arena, a, self.node[j]))
            .chain(rest)
            .collect();
        if parts.is_empty() {
            parts.push(arena.add(ExprNode::Constant(0.0)));
        }
        let body = sum_of(arena, parts);
        push_sides(&mut self.model.constraints, body, lower, upper, name);
    }

    /// `terms + rest` as an expression.
    pub(crate) fn whole(&mut self, terms: &[(usize, f64)], rest: Option<ExprId>) -> ExprId {
        let mut parts = Vec::new();
        if !terms.is_empty() || rest.is_none() {
            parts.push(self.sum(terms, 0.0));
        }
        parts.extend(rest);
        sum_of(&mut self.model.arena, parts)
    }

    /// `terms + constant` as an expression.
    pub(crate) fn sum(&mut self, terms: &[(usize, f64)], constant: f64) -> ExprId {
        let arena = &mut self.model.arena;
        let mut parts: Vec<ExprId> = terms
            .iter()
            .map(|&(j, a)| scaled(arena, a, self.node[j]))
            .collect();
        if constant != 0.0 || parts.is_empty() {
            parts.push(arena.add(ExprNode::Constant(constant)));
        }
        sum_of(arena, parts)
    }

    /// A binary at `least` or more.
    pub(crate) fn binary(&mut self, name: String, least: f64) -> usize {
        self.column(&name, VarType::Binary, least, 1.0)
    }

    pub(crate) fn column(&mut self, name: &str, kind: VarType, lower: f64, upper: f64) -> usize {
        let v = VarData { kind, lower, upper };
        let name = name.to_string();
        let id = add_column(&mut self.model.arena, &mut self.model.variables, name, v);
        self.node.push(id);
        self.model.n_vars += 1;
        self.model.n_vars - 1
    }
}

/// The largest value of `terms` over the box, rounded up; infinite if there is none.
pub(crate) fn largest(terms: &[(usize, f64)], bounds: &[(f64, f64)]) -> f64 {
    let (mut sum, mut size) = (0.0, 0.0);
    for &(j, a) in terms {
        let v = a * if a > 0.0 { bounds[j].1 } else { bounds[j].0 };
        sum += v;
        size += v.abs();
    }
    if size.is_finite() {
        sum + ROOM * size
    } else {
        f64::INFINITY
    }
}

impl Lowered {
    /// Lower `logic` onto `base`. `Err` names what has no finite bound.
    pub(crate) fn new(
        base: ModelRepr,
        logic: Vec<Logic>,
        deadline: Option<Instant>,
    ) -> Result<Self, String> {
        if logic.is_empty() {
            return Ok(Lowered {
                base,
                logic,
                full: None,
                switches: Vec::new(),
            });
        }
        let bounds = implied_bounds(&base, deadline);
        // Perspectives stay if they leave the model convex.
        let first = Self::written(&base, &logic, &bounds, true, deadline);
        let (full, switches) = match first {
            Ok((full, switches, curved)) if !curved || is_convex(&full, deadline) => {
                (full, switches)
            }
            _ => {
                let (full, switches, _) = Self::written(&base, &logic, &bounds, false, deadline)?;
                (full, switches)
            }
        };
        Ok(Lowered {
            base,
            logic,
            full: Some(full),
            switches,
        })
    }

    /// Which of `logic` have the finite bounds to be written as rows.
    pub(crate) fn fits(base: &ModelRepr, logic: &[Logic], deadline: Option<Instant>) -> Vec<bool> {
        let bounds = implied_bounds(base, deadline);
        let mut fits = vec![true; logic.len()];
        // Halved until the ones that do not are found.
        let mut open: Vec<_> = std::iter::once(0..logic.len()).collect();
        while let Some(part) = open.pop() {
            let items = &logic[part.clone()];
            if items.is_empty() || Self::written(base, items, &bounds, false, deadline).is_ok() {
                continue;
            }
            if items.len() == 1 {
                fits[part.start] = false;
                continue;
            }
            let middle = part.start + items.len() / 2;
            open.extend([part.start..middle, middle..part.end]);
        }
        fits
    }

    /// `base` with the rows of `logic`, their extra binaries, and whether there is a
    /// perspective among them, as there may be if `perspective`.
    #[allow(clippy::type_complexity)]
    fn written(
        base: &ModelRepr,
        logic: &[Logic],
        bounds: &[(f64, f64)],
        perspective: bool,
        deadline: Option<Instant>,
    ) -> Result<(ModelRepr, Vec<Vec<Option<usize>>>, bool), String> {
        let (mut switches, mut curved) = (Vec::new(), false);
        let mut w = Writer::new(base.clone());
        for item in logic {
            match item {
                Logic::Indicator {
                    name,
                    switch,
                    when,
                    row,
                } => {
                    write_switched(&mut w, bounds, name, *switch, *when, row)?;
                    switches.push(Vec::new());
                }
                Logic::Either {
                    name,
                    alternatives,
                    groups,
                    how,
                    names,
                    parts,
                } => {
                    let either = Either {
                        name,
                        alternatives,
                        groups,
                        names,
                        parts,
                        how: *how,
                    };
                    let (columns, more) =
                        disjunct::write(&mut w, base, bounds, &either, perspective, deadline)?;
                    curved |= more;
                    switches.push(columns);
                }
                Logic::Formula { name, node } => {
                    formula::write(&mut w, node, true, name);
                    switches.push(Vec::new());
                }
                Logic::Sos {
                    name,
                    most,
                    members,
                } => switches.push(write_sos(&mut w, base, bounds, name, *most, members)?),
            }
        }
        Ok((w.model, switches, curved))
    }

    /// `full`, another way to write `base`: the first columns are `base`'s.
    pub(crate) fn rewritten(base: ModelRepr, full: ModelRepr) -> Self {
        Lowered {
            base,
            logic: Vec::new(),
            full: Some(full),
            switches: Vec::new(),
        }
    }

    /// The model as the caller has it.
    pub(crate) fn base(&self) -> &ModelRepr {
        &self.base
    }

    /// The model [`Self::new`] was given.
    pub(crate) fn into_base(self) -> ModelRepr {
        self.base
    }

    /// The model to solve.
    pub(crate) fn model(&self) -> &ModelRepr {
        self.full.as_ref().unwrap_or(&self.base)
    }

    /// `start` with the values of the extra binaries that it settles.
    pub(crate) fn extend(&self, start: Vec<f64>) -> Vec<f64> {
        let mut out = start.clone();
        out.resize(self.model().n_vars, f64::NAN);
        for (item, columns) in self.logic.iter().zip(&self.switches) {
            // A start says nothing about which alternative it means.
            let Logic::Sos { most, members, .. } = item else {
                continue;
            };
            if members.iter().any(|&j| start[j].is_nan()) {
                continue;
            }
            let at = window(&start, members, *most);
            for (k, column) in columns.iter().enumerate() {
                if let Some(j) = *column {
                    out[j] = if k == at { 1.0 } else { 0.0 };
                }
            }
        }
        out
    }

    /// The point of the caller's model that `x`, a point of [`Self::model`], stands
    /// for: one that keeps every constraint, indicators and SOS included, within the
    /// tolerances of an ordinary constraint. If `x` itself is not one, the model is
    /// solved again with `x`'s integers and choices fixed; `None` if that fails too.
    pub(crate) fn settle(&self, full: &[f64], opts: &SolveOptions) -> Option<CheckedPoint> {
        let x = &full[..self.base.n_vars];
        let judge = |model: &ModelRepr, x: &[f64]| {
            let mut x = x.to_vec();
            for (v, x) in model.variables.iter().zip(&mut x) {
                if v.lb[0] == 0.0 && v.ub[0] == 0.0 {
                    *x = 0.0;
                }
            }
            PointCheck::new(model).ok()?.check(&x).ok()
        };
        let mut model = if self.logic.is_empty() {
            if let Some(p) = judge(&self.base, x) {
                return Some(p);
            }
            self.base.clone()
        } else {
            let model = self.chosen(full)?;
            if let Some(p) = judge(&model, x) {
                return Some(p);
            }
            model
        };
        let mut fixed = false;
        for (v, &x) in model.variables.iter_mut().zip(x) {
            if v.var_type != VarType::Continuous && v.lb[0] != v.ub[0] {
                (v.lb[0], v.ub[0]) = (x.round(), x.round());
                fixed = true;
            }
        }
        if !fixed && self.logic.is_empty() {
            return None; // the same model again, and with it the same point, without end
        }
        let repaired = solve(&model, opts).ok()?.x?;
        judge(&model, &repaired)
    }

    /// The answer about the caller's model that `found`, one about [`Self::model`],
    /// gives: a point of the lowered model may miss an indicator or SOS constraint by
    /// more than its own tolerance allows.
    pub(crate) fn judge(
        &self,
        mut found: Solution,
        opts: &SolveOptions,
        deadline: Option<Instant>,
    ) -> Solution {
        let extra = opts
            .time_limit
            .map_or(SETTLE_MIN, |t| SETTLE_MIN.min(t / 10));
        // `extra` is a share (role 2): under `determine` the settling ends on its own caps, or
        // at the caller's deadline. After an interrupt it stays as short as it is.
        let left = match found.status {
            SolveStatus::Interrupted => Some(extra),
            _ => deadline.map(|d| {
                let left = d.saturating_duration_since(Instant::now()).max(extra);
                discopt_core::clock::budget(left)
            }),
        };
        let settling = SolveOptions {
            start: None,
            interrupt: None,
            log: None,
            time_limit: left,
            // What is kept is about the model that is solved, not about this one.
            memory: None,
            ..opts.clone()
        };
        let point = found.x.take().and_then(|x| self.settle(&x, &settling));
        let sign = match self.base.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let proved = match (&point, found.bound, found.status) {
            (Some(p), Some(b), SolveStatus::Optimal) => {
                sign * p.objective <= sign * b || gap_closed(p.objective, b, opts)
            }
            (None, _, SolveStatus::Unbounded) | (_, _, SolveStatus::Optimal) => false,
            _ => true,
        };
        if !proved {
            found.status = SolveStatus::Unresolved;
        }
        if let Some(p) = &point {
            // A point may pass the bound by its tolerances: the bound then reads as the
            // point's value.
            let own_side = |b: f64| sign * (sign * b).min(sign * p.objective);
            found.bound = found.bound.map(own_side);
        }
        found.objective = point.as_ref().map(|p| p.objective);
        found.x = point.map(|p| p.x);
        found
    }

    /// `base` with the rows `x`, a point of [`Self::model`], switches on, and the
    /// variables its SOS choices leave out fixed at 0, as the names of alternatives are at
    /// their values. `None` when such a variable cannot have that value, no alternative is
    /// chosen, or a formula is not true.
    pub(crate) fn chosen(&self, x: &[f64]) -> Option<ModelRepr> {
        let mut w = Writer::new(self.base.clone());
        for (item, columns) in self.logic.iter().zip(&self.switches) {
            match item {
                Logic::Indicator {
                    name,
                    switch,
                    when,
                    row,
                } => {
                    if (x[*switch].round() == 1.0) == *when {
                        w.whole_row(&row.terms, row.rest, row.lower, row.upper, name);
                    }
                }
                Logic::Either {
                    name,
                    alternatives,
                    groups,
                    names,
                    ..
                } => {
                    // Without columns it is the nearest one.
                    let mut far = vec![0f64; alternatives.len()];
                    if columns.iter().all(Option::is_none) {
                        for (k, rows) in alternatives.iter().enumerate().rev() {
                            let names = name_rows(groups, names, k).into_iter();
                            let names = names.map(|(z, v)| (x[z] - v).abs());
                            let rows = rows.iter().map(|r| off(&self.base.arena, r, x));
                            let inner = groups.iter().filter(|g| g.under == Some(k));
                            let least = |g: &Group| {
                                let all = g.members.iter().map(|&j| far[j]);
                                all.fold(f64::INFINITY, f64::min)
                            };
                            let inner = inner.map(least);
                            far[k] = rows.chain(names).chain(inner).fold(0.0, f64::max);
                        }
                    }
                    let pick = |group: &Group| {
                        let mut all = group.members.iter().copied();
                        if columns.iter().any(Option::is_some) {
                            return all.find(|&k| columns[k].is_some_and(|j| x[j].round() == 1.0));
                        }
                        all.min_by(|&a, &b| far[a].total_cmp(&far[b]))
                    };
                    // A group comes after the one it is under.
                    let mut chosen = vec![false; alternatives.len()];
                    for group in groups {
                        if group.under.is_none_or(|k| chosen[k]) {
                            let k = pick(group)?;
                            chosen[k] = true;
                            for row in &alternatives[k] {
                                w.whole_row(&row.terms, row.rest, row.lower, row.upper, name);
                            }
                            for (z, value) in name_rows(groups, names, k) {
                                let v = &mut w.model.variables[z];
                                if v.lb[0] > value || v.ub[0] < value {
                                    return None;
                                }
                                (v.lb[0], v.ub[0]) = (value, value);
                            }
                        }
                    }
                }
                Logic::Formula { node, .. } => {
                    let known: Vec<_> = x.iter().map(|v| Some(v.round() == 1.0)).collect();
                    if formula::truth(node, &known) != Some(true) {
                        return None;
                    }
                }
                Logic::Sos { most, members, .. } => {
                    let at = window(x, members, *most);
                    for (k, &j) in members.iter().enumerate() {
                        if k < at || k >= at + most {
                            let v = &mut w.model.variables[j];
                            if v.lb[0] > 0.0 || v.ub[0] < 0.0 {
                                return None;
                            }
                            (v.lb[0], v.ub[0]) = (0.0, 0.0);
                        }
                    }
                }
            }
        }
        Some(w.model)
    }
}

/// `row` where `switch` is `when`, with a bound of its body in the other case.
pub(crate) fn write_switched(
    w: &mut Writer,
    bounds: &[(f64, f64)],
    name: &str,
    switch: usize,
    when: bool,
    row: &LogicRow,
) -> Result<(), String> {
    let unbounded = || Err(format!("the row of {name}"));
    let mut rest = Interval::new(0.0, 0.0);
    if let Some(id) = row.rest {
        let arena = &w.model.arena;
        let mut at: Vec<Interval> = bounds.iter().map(|b| Interval::new(b.0, b.1)).collect();
        at.resize(w.model.n_vars, Interval::new(0.0, 1.0));
        let ranges = forward_propagate(arena, id, &at);
        if !has_values(arena, id, &ranges) {
            return unbounded();
        }
        rest = ranges[id.0];
    }
    for (sign, side) in [(1.0, row.upper), (-1.0, -row.lower)] {
        if side == f64::INFINITY {
            continue;
        }
        let terms: Vec<_> = row.terms.iter().map(|&(j, a)| (j, sign * a)).collect();
        let far = if sign > 0.0 { rest.hi } else { -rest.lo };
        let most = largest(&terms, bounds) + far + ROOM * far.abs();
        if most <= side {
            continue; // it holds whatever the switch is
        }
        if most.is_nan() || most >= INF {
            return unbounded();
        }
        // `body <= side` at `when`, `body <= most` otherwise.
        let m = most - side;
        let (a, rhs) = if when { (m, most) } else { (-m, side) };
        let mut terms = row.terms.clone();
        match terms.iter_mut().find(|t| t.0 == switch) {
            Some(t) => t.1 += sign * a,
            None => terms.push((switch, sign * a)),
        }
        let (lower, upper) = match sign > 0.0 {
            true => (f64::NEG_INFINITY, rhs),
            false => (-rhs, f64::INFINITY),
        };
        w.whole_row(&terms, row.rest, lower, upper, name);
    }
    Ok(())
}

/// Whether every operation below `id` has a value wherever its operands are in their
/// `ranges`. What is not known to have one counts as not having it.
pub(crate) fn has_values(arena: &ExprArena, id: ExprId, ranges: &[Interval]) -> bool {
    let mut stack = vec![id];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0) {
            continue;
        }
        let of = |id: ExprId| ranges[id.0];
        let fine = match arena.get(id) {
            ExprNode::Constant(v) => v.is_finite(),
            ExprNode::Variable { .. } => true,
            ExprNode::UnaryOp { operand, .. } => {
                stack.push(*operand);
                true
            }
            ExprNode::SumOver { terms } => {
                stack.extend(terms);
                true
            }
            ExprNode::BinaryOp { op, left, right } => {
                stack.extend([*left, *right]);
                let (a, b) = (of(*left), of(*right));
                match op {
                    BinOp::Add | BinOp::Sub | BinOp::Mul => true,
                    BinOp::Div => b.lo > 0.0 || b.hi < 0.0,
                    BinOp::Pow if b.lo == b.hi && b.lo.fract() == 0.0 => {
                        b.lo >= 0.0 || a.lo > 0.0 || a.hi < 0.0
                    }
                    BinOp::Pow => a.lo > 0.0,
                }
            }
            ExprNode::FunctionCall { func, args } => {
                stack.extend(args);
                match func {
                    MathFunc::Exp
                    | MathFunc::Sin
                    | MathFunc::Cos
                    | MathFunc::Tanh
                    | MathFunc::Erf
                    | MathFunc::NormCdf
                    | MathFunc::LogNormCdf
                    | MathFunc::SignedPower(_)
                    | MathFunc::Abs
                    | MathFunc::Atan2
                    | MathFunc::Min
                    | MathFunc::Max => true,
                    MathFunc::Log | MathFunc::Log2 | MathFunc::Log10 => of(args[0]).lo > 0.0,
                    MathFunc::Sqrt | MathFunc::Entropy => of(args[0]).lo >= 0.0,
                    MathFunc::Centropy => of(args[0]).lo >= 0.0 && of(args[1]).lo > 0.0,
                    _ => Elementary::of(*func).is_some_and(|e| {
                        let (lo, hi) = e.domain();
                        let t = of(args[0]);
                        t.lo > lo && t.hi < hi
                    }),
                }
            }
            _ => false,
        };
        if !fine {
            return false;
        }
    }
    true
}

/// Where the run of `most` members starts that leaves the least outside it.
fn window(x: &[f64], members: &[usize], most: usize) -> usize {
    let outside = |at: usize| {
        (members.iter().enumerate())
            .filter(|(k, _)| *k < at || *k >= at + most)
            .fold(0.0f64, |m, (_, &j)| m.max(x[j].abs()))
    };
    (0..=members.len() - most)
        .min_by(|&a, &b| outside(a).total_cmp(&outside(b)))
        .expect("an SOS constraint has more members than it allows")
}

/// Bounds every feasible point of `base` keeps.
pub(crate) fn implied_bounds(base: &ModelRepr, deadline: Option<Instant>) -> Vec<(f64, f64)> {
    let declared: Vec<(f64, f64)> = (base.variables.iter())
        .map(|v| match v.var_type {
            VarType::Binary => (v.lb[0].max(0.0), v.ub[0].min(1.0)),
            _ => (v.lb[0], v.ub[0]),
        })
        .collect();
    let tight = fbbt_until(base, SWEEPS, SWEEP_TOL, deadline);
    let both: Vec<(f64, f64)> = (declared.iter().zip(&tight))
        .map(|(&(l, u), t)| {
            let room = |v: f64| ROOM * v.abs().max(1.0);
            (l.max(t.lo - room(t.lo)), u.min(t.hi + room(t.hi)))
        })
        .collect();
    // An empty box means no feasible point, which is for the search to prove.
    match both.iter().all(|(l, u)| l <= u) {
        true => both,
        false => declared,
    }
}

/// Write "at most `most` neighbours of `members` are not zero" and return the extra
/// binaries.
fn write_sos(
    w: &mut Writer,
    base: &ModelRepr,
    bounds: &[(f64, f64)],
    name: &str,
    most: usize,
    members: &[usize],
) -> Result<Vec<Option<usize>>, String> {
    // A member the declared bounds keep off zero is always one of the nonzero ones.
    let off_zero = |j: usize| base.variables[j].lb[0] > 0.0 || base.variables[j].ub[0] < 0.0;
    let columns: Vec<Option<usize>> = if most == 1 {
        (members.iter())
            .enumerate()
            .map(|(k, &j)| {
                let own = base.variables[j].var_type == VarType::Binary;
                let least = if off_zero(j) { 1.0 } else { 0.0 };
                (!own).then(|| w.binary(format!("{name}, member {k}"), least))
            })
            .collect()
    } else {
        (1..members.len())
            .map(|k| Some(w.binary(format!("{name}, pair {k}"), 0.0)))
            .collect()
    };
    let column = |k: usize| columns[k].unwrap_or_else(|| members[k]);
    let all: Vec<(usize, f64)> = (0..columns.len()).map(|k| (column(k), 1.0)).collect();
    w.row(
        &all,
        if most == 1 { f64::NEG_INFINITY } else { 1.0 },
        1.0,
        name,
    );

    for (k, &j) in members.iter().enumerate() {
        // The binaries that allow member `k` to be nonzero.
        let allow: Vec<usize> = if most == 1 {
            columns[k].into_iter().collect()
        } else {
            let first = k.saturating_sub(1);
            (first..=k.min(columns.len() - 1)).map(column).collect()
        };
        if allow.is_empty() {
            continue; // a binary member is its own switch
        }
        if off_zero(j) {
            let row: Vec<_> = allow.iter().map(|&s| (s, 1.0)).collect();
            w.row(&row, 1.0, f64::INFINITY, name);
            continue;
        }
        let (l, u) = (bounds[j].0.min(0.0), bounds[j].1.max(0.0));
        if l <= -INF || u >= INF {
            return Err(format!("member {k} of {name}"));
        }
        let link = |end: f64| {
            let mut row = vec![(j, 1.0)];
            row.extend(allow.iter().filter(|_| end != 0.0).map(|&s| (s, -end)));
            row
        };
        w.row(&link(u), f64::NEG_INFINITY, 0.0, name);
        w.row(&link(l), 0.0, f64::INFINITY, name);
    }
    Ok(columns)
}

#[cfg(test)]
mod tests {
    use crate::{Constr, Model, ObjectiveSense, SolveStatus, Var, VarType};

    const INF: f64 = f64::INFINITY;

    /// `z = 0 -> x <= 0` with `x` up to 1e6, and `x + y = 5`.
    fn wide(nonlinear: bool) -> (Model, [Var; 3], Constr) {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, 0.0, 1e6).unwrap();
        let y = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
        let z = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
        m.add_constraint(5.0, x + y, 5.0).unwrap();
        let c = m.add_indicator(z, false, -INF, x, 0.0).unwrap();
        let mut cost = y + 100.0 * z;
        if nonlinear {
            cost += y.pow(2.0);
        }
        m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
        (m, [x, y, z], c)
    }

    /// A switch of 5e-6 passes for 0 and buys `x = 5` on the lowered row.
    #[test]
    fn a_nearly_closed_switch_buys_nothing() {
        for nonlinear in [false, true] {
            let (m, [x, y, z], _) = wide(nonlinear);
            let s = m.solve().unwrap();
            assert_eq!(s.status, SolveStatus::Optimal);
            assert_eq!(s.value(z), Ok(0.0));
            assert!(s.value(x).unwrap() <= 1e-6, "{s:?}");
            assert!((s.value(y).unwrap() - 5.0).abs() <= 1e-6);
        }
    }

    #[test]
    fn a_point_that_breaks_a_condition_is_repaired_or_dropped() {
        use super::*;
        use discopt_core::presolve::extract_linear_rows;
        let mut w = Writer::new(ModelRepr {
            arena: Default::default(),
            objective: ExprId(0),
            objective_sense: discopt_core::expr::ObjectiveSense::Minimize,
            constraints: vec![],
            variables: vec![],
            n_vars: 0,
        });
        w.model.objective = w.model.arena.add(ExprNode::Constant(0.0));
        let z = w.binary("z".into(), 0.0);
        for name in ["x", "y"] {
            let j = w.binary(name.into(), 0.0);
            w.model.variables[j].var_type = VarType::Continuous;
            w.model.variables[j].ub[0] = 8.0;
        }
        w.row(&[(1, 1.0), (2, 1.0)], 5.0, 5.0, "x + y = 5");
        let logic = vec![
            Logic::Indicator {
                name: "i".into(),
                switch: z,
                when: true,
                row: LogicRow {
                    terms: vec![(1, 1.0)],
                    rest: None,
                    lower: 2.0,
                    upper: 3.0,
                },
            },
            Logic::Sos {
                name: "s".into(),
                most: 1,
                members: vec![0, 2],
            },
        ];
        let lowered = Lowered::new(w.model, logic, None).unwrap();
        // One equation as given; two sides; at most one, and one side of `y` that is
        // not trivial.
        assert!(extract_linear_rows(lowered.model()).len() >= 5);
        let opts = SolveOptions::default();
        // Kept: z = 0 asks nothing of x.
        let p = lowered.settle(&[0.0, 1.0, 4.0], &opts).unwrap();
        assert_eq!(p.x, [0.0, 1.0, 4.0]);
        // z = 1 asks for y = 0, so x = 5, which the indicator forbids.
        assert!(lowered.settle(&[1.0, 5.0, 0.0], &opts).is_none());
        // y is too small to count and x can make up for it.
        let p = lowered.settle(&[0.0, 4.99, 0.01], &opts).unwrap();
        assert_eq!(p.x[1] + p.x[2], 5.0);
    }
}
