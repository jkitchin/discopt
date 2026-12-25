//! Indicator and SOS constraints as linear rows, and back.
//!
//! Lowering only ever uses a bound it can derive: the activity of a row over the
//! variables' bounds, tightened by the model's ordinary constraints. In exact
//! arithmetic the lowered model has the same solutions. In floating point a row that
//! carries a large bound tolerates more than the condition it stands for, so every
//! point is judged again on the condition itself ([`Lowered::settle`]).

use crate::linear::gap_closed;
use crate::model::{add_column, push_sides, scaled, sum_of, VarData};
use crate::solve;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::expr::{ExprId, ExprNode, ModelRepr, ObjectiveSense, VarType};
use discopt_core::presolve::fbbt::fbbt_until;
use std::time::{Duration, Instant};

/// Propagation behind the bounds, as at the root of the search.
const SWEEPS: usize = 20;
const SWEEP_TOL: f64 = 1e-8;
/// Outward room, relative, for the rounding in a bound that was computed.
const ROOM: f64 = 1e-9;
/// Time to settle the best point when the solve has used its own up: this, or a tenth of
/// the time limit if that is less.
const SETTLE_MIN: Duration = Duration::from_secs(1);
/// The solver's infinity.
const INF: f64 = 1e20;

/// A constraint that is not a row, over the model's columns.
#[derive(Clone, Debug)]
pub(crate) enum Logic {
    /// `switch == when` implies `lower <= terms <= upper`.
    Indicator {
        name: String,
        switch: usize,
        when: bool,
        terms: Vec<(usize, f64)>,
        lower: f64,
        upper: f64,
    },
    /// At most `most` (1 or 2) neighbours among `members` are not zero.
    Sos {
        name: String,
        most: usize,
        members: Vec<usize>,
    },
}

/// A model without [`Logic`], and the way back from its points.
pub(crate) struct Lowered {
    /// The caller's variables and ordinary constraints.
    base: ModelRepr,
    logic: Vec<Logic>,
    /// `base` with the logic as rows and extra binaries; `None` when there is none.
    full: Option<ModelRepr>,
    /// For each SOS constraint, the column of its first extra binary per member (SOS1,
    /// `None` for a member that is its own) or per pair of neighbours (SOS2).
    switches: Vec<Vec<Option<usize>>>,
}

/// Appends rows and binaries to a model.
struct Writer {
    model: ModelRepr,
    node: Vec<ExprId>,
}

impl Writer {
    fn new(mut model: ModelRepr) -> Self {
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

    fn row(&mut self, terms: &[(usize, f64)], lower: f64, upper: f64, name: &str) {
        let arena = &mut self.model.arena;
        let mut parts: Vec<ExprId> = terms
            .iter()
            .map(|&(j, a)| scaled(arena, a, self.node[j]))
            .collect();
        if parts.is_empty() {
            parts.push(arena.add(ExprNode::Constant(0.0)));
        }
        let body = sum_of(arena, parts);
        push_sides(&mut self.model.constraints, body, lower, upper, name);
    }

    /// A binary at `least` or more.
    fn binary(&mut self, name: String, least: f64) -> usize {
        let v = VarData {
            kind: VarType::Binary,
            lower: least,
            upper: 1.0,
        };
        let id = add_column(&mut self.model.arena, &mut self.model.variables, name, v);
        self.node.push(id);
        self.model.n_vars += 1;
        self.model.n_vars - 1
    }
}

/// The largest value of `terms` over the box, rounded up; infinite if there is none.
fn largest(terms: &[(usize, f64)], bounds: &[(f64, f64)]) -> f64 {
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
        let mut switches = Vec::new();
        if logic.is_empty() {
            return Ok(Lowered {
                base,
                logic,
                full: None,
                switches,
            });
        }
        let bounds = implied_bounds(&base, deadline);
        let mut w = Writer::new(base.clone());
        for item in &logic {
            match item {
                Logic::Indicator {
                    name,
                    switch,
                    when,
                    terms,
                    lower,
                    upper,
                } => {
                    let negated: Vec<_> = terms.iter().map(|&(j, a)| (j, -a)).collect();
                    for (terms, side) in [(terms, *upper), (&negated, -lower)] {
                        if side == f64::INFINITY {
                            continue;
                        }
                        let most = largest(terms, &bounds);
                        if most <= side {
                            continue; // it holds whatever the switch is
                        }
                        if most >= INF {
                            return Err(format!("the row of {name}"));
                        }
                        // `terms <= side` at `when`, `terms <= most` otherwise.
                        let m = most - side;
                        let (a, rhs) = if *when { (m, most) } else { (-m, side) };
                        let mut row = terms.clone();
                        match row.iter_mut().find(|t| t.0 == *switch) {
                            Some(t) => t.1 += a,
                            None => row.push((*switch, a)),
                        }
                        w.row(&row, f64::NEG_INFINITY, rhs, name);
                    }
                }
                Logic::Sos {
                    name,
                    most,
                    members,
                } => switches.push(write_sos(&mut w, &base, &bounds, name, *most, members)?),
            }
        }
        Ok(Lowered {
            base,
            logic,
            full: Some(w.model),
            switches,
        })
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
        let sets = self.logic.iter().filter_map(|l| match l {
            Logic::Sos { most, members, .. } => Some((*most, members)),
            Logic::Indicator { .. } => None,
        });
        for ((most, members), columns) in sets.zip(&self.switches) {
            if members.iter().any(|&j| start[j].is_nan()) {
                continue;
            }
            let at = window(&start, members, most);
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
    pub(crate) fn settle(&self, x: &[f64], opts: &SolveOptions) -> Option<CheckedPoint> {
        let x = &x[..self.base.n_vars];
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
            let model = self.chosen(x)?;
            if let Some(p) = judge(&model, x) {
                return Some(p);
            }
            model
        };
        for (v, &x) in model.variables.iter_mut().zip(x) {
            if v.var_type != VarType::Continuous {
                (v.lb[0], v.ub[0]) = (x.round(), x.round());
            }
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
        let left = match found.status {
            SolveStatus::Interrupted => Some(extra),
            _ => deadline.map(|d| d.saturating_duration_since(Instant::now()).max(extra)),
        };
        let settling = SolveOptions {
            start: None,
            interrupt: None,
            log: None,
            time_limit: left,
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

    /// `base` with the rows `x` switches on, and the variables its SOS choices leave
    /// out fixed at 0. `None` when such a variable cannot be 0.
    fn chosen(&self, x: &[f64]) -> Option<ModelRepr> {
        let mut w = Writer::new(self.base.clone());
        for item in &self.logic {
            match item {
                Logic::Indicator {
                    name,
                    switch,
                    when,
                    terms,
                    lower,
                    upper,
                } => {
                    if (x[*switch].round() == 1.0) == *when {
                        w.row(terms, *lower, *upper, name);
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
fn implied_bounds(base: &ModelRepr, deadline: Option<Instant>) -> Vec<(f64, f64)> {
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
                terms: vec![(1, 1.0)],
                lower: 2.0,
                upper: 3.0,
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
