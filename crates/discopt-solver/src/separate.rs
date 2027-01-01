//! Constraints written while the tree is searched: [`Model::solve_separated`].
//!
//! A linear model stays one tree. [`Hooks`] hands the engine's points to the caller's
//! [`Separator`] and the rows back, and the engine takes no point the separator breaks.
//! What the engine cannot do that way (a nonlinear model or row, or one with a coefficient
//! that has to be rounded, as `1e16 x + x`) is done in rounds, as
//! [`Model::solve_with`] does. Either way the last point is asked about once more, as
//! the caller sees it.

use crate::cases::Way;
use crate::model::evaluate;
use crate::{linear, unstarted, Expr, Model, ModelError, Outcome, SolveStatus, Var};
use discopt_core::bnb::milp_driver::{
    MilpLazyHook, MilpLazyVerdict, MilpNodeHook, MilpNodeVerdict,
};
use discopt_core::clock::Instant;
use discopt_core::expr::VarType;
use discopt_core::lp::gomory::GomoryCut;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// A row counts as cutting a point off when it misses by more than this, relative to its
/// side: the tolerance a point is accepted with.
pub(crate) const CUT_TOL: f64 = 1e-6;

/// Constraints `(lower, body, upper)`.
pub type Rows = Vec<(f64, Expr, f64)>;

/// Constraints of a model that are only written where they are needed.
pub trait Separator: Sync {
    /// Constraints of the problem that `x` breaks, or none if it keeps them all. `x` keeps
    /// the model, integers included.
    fn separate(&self, x: &Point) -> Rows;

    /// Constraints that cut `x` off, a point of the relaxation whose integers are not
    /// integer. Every solution of the problem has to keep them, wherever in the tree `x`
    /// is from. This is an offer to close the gap faster and is not always asked for.
    fn cut(&self, x: &Point) -> Rows {
        let _ = x;
        Rows::new()
    }
}

/// A point of a search that is going on.
pub struct Point<'a> {
    model: u64,
    /// By column.
    x: &'a [f64],
    /// The column of each variable slot, `usize::MAX` where there is none.
    column: &'a [usize],
}

impl<'a> Point<'a> {
    pub(crate) fn new(model: u64, x: &'a [f64], column: &'a [usize]) -> Self {
        Point { model, x, column }
    }

    /// The value of `v`.
    pub fn value(&self, v: Var) -> Result<f64, ModelError> {
        if v.model != self.model {
            return Err(ModelError::ForeignHandle);
        }
        let column = self.column.get(v.slot).ok_or(ModelError::ForeignHandle)?;
        self.x
            .get(*column)
            .copied()
            .ok_or(ModelError::DeletedHandle)
    }

    /// The value of `e`, NaN if a function or a quotient in it has none here. A row with such
    /// a body is broken, which `v > upper` does not say of NaN.
    pub fn evaluate(&self, e: &Expr) -> Result<f64, ModelError> {
        evaluate(e, |v| self.value(v))
    }
}

/// Whether `lower <= v <= upper` misses by more than [`CUT_TOL`], or `v` is no finite number.
pub(crate) fn breaks(lower: f64, v: f64, upper: f64) -> bool {
    let off = |by: f64, side: f64| by > CUT_TOL * side.abs().max(1.0);
    !v.is_finite() || off(lower - v, lower) || off(v - upper, upper)
}

/// The caller's [`Separator`] as the engine asks it.
pub(crate) struct Hooks<'a> {
    model: &'a Model,
    of: &'a dyn Separator,
    column: &'a [usize],
    integer: Vec<usize>,
    said: Mutex<Said>,
}

#[derive(Default)]
struct Said {
    rows: Rows,
    /// Why the engine was told to stop: an error, or a row that is not linear.
    stopped: Option<Option<ModelError>>,
}

impl Hooks<'_> {
    fn said(&self) -> std::sync::MutexGuard<'_, Said> {
        self.said.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn point<'b>(&'b self, x: &'b [f64]) -> Point<'b> {
        Point {
            model: self.model.id,
            x,
            column: self.column,
        }
    }

    /// `rows` as the engine writes them, none if none of them cuts `x` off; `None` to stop.
    fn cuts(&self, x: &[f64], rows: Rows) -> Option<Vec<GomoryCut>> {
        let (mut out, mut any) = (Vec::new(), false);
        let stop = |why| {
            self.said().stopped = Some(why);
            None
        };
        for (lower, body, upper) in &rows {
            let read = (self.point(x).evaluate(body))
                .and_then(|v| Ok((v, self.model.checked_body(*lower, body, *upper)?)));
            let (v, body) = match read {
                Ok(read) => read,
                Err(why) => return stop(Some(why)),
            };
            if self.model.no_row(&body).is_some() {
                return stop(None);
            }
            any |= breaks(*lower, v, *upper);
            for (sign, side) in [(1.0, *lower), (-1.0, *upper)] {
                if side.is_finite() {
                    let mut coeffs = vec![0.0; x.len()];
                    for &(slot, a) in &body.terms {
                        coeffs[self.column[slot]] += sign * a;
                    }
                    let rhs = sign * (side - body.constant);
                    out.push(GomoryCut { coeffs, rhs });
                }
            }
        }
        if !any {
            return Some(Vec::new());
        }
        self.said().rows.extend(rows);
        Some(out)
    }
}

impl MilpLazyHook for Hooks<'_> {
    fn separate(&self, x: &[f64]) -> MilpLazyVerdict {
        let mut x = x.to_vec();
        for &j in &self.integer {
            x[j] = x[j].round();
        }
        match self.cuts(&x, self.of.separate(&self.point(&x))) {
            None => MilpLazyVerdict::Failed,
            Some(cuts) if cuts.is_empty() => MilpLazyVerdict::Accept,
            Some(cuts) => MilpLazyVerdict::Reject(cuts),
        }
    }
}

impl MilpNodeHook for Hooks<'_> {
    fn separate_node(&self, x: &[f64]) -> MilpNodeVerdict {
        match self.cuts(x, self.of.cut(&self.point(x))) {
            None => MilpNodeVerdict::Failed,
            Some(cuts) if cuts.is_empty() => MilpNodeVerdict::None,
            Some(cuts) => MilpNodeVerdict::Cuts(cuts),
        }
    }
}

impl Model {
    /// Solve the model together with constraints that `separator` writes where they are
    /// needed. This is [`solve_with`](Self::solve_with) inside the search: a linear model
    /// whose rows stay linear is one tree, and [`Separator::cut`] is also asked at points
    /// of the relaxation. Any other model is solved in rounds, and gets no such cuts; so is
    /// one with conditions that have no finite bounds.
    ///
    /// The constraints that were needed stay in the model. A point that breaks one when a
    /// limit is reached is not reported.
    pub fn solve_separated(&mut self, separator: &dyn Separator) -> Result<Outcome, ModelError> {
        let begun = Instant::now();
        let (mut said, mut linear) = (Said::default(), true);
        let tree = self.solve_placed(Way::Rows, |model, opts, places| {
            let kinds = model.variables.iter().map(|v| v.var_type);
            let integer = (kinds.enumerate()).filter(|k| k.1 != VarType::Continuous);
            let hooks = Hooks {
                model: self,
                of: separator,
                column: &places.column,
                integer: integer.map(|k| k.0).collect(),
                said: Mutex::default(),
            };
            let found = linear::solve_separated(model, opts, &hooks);
            let inner = hooks.said.into_inner();
            said = inner.unwrap_or_else(PoisonError::into_inner);
            linear = found.is_some();
            Ok(found.transpose()?.unwrap_or_else(|| unstarted(model, opts)))
        });
        let tree = match tree {
            // Conditions that are no rows are no tree of the MILP engine either.
            Err(ModelError::NoFiniteBound(_)) => return self.solve_with(|s| ask(separator, s)),
            tree => tree?,
        };
        if let Some(Some(why)) = said.stopped {
            return Err(why);
        }
        for (lower, body, upper) in said.rows {
            self.add_constraint(lower, body, upper)?;
        }
        // The answer of a tree, which only a linear model has.
        let ended = linear
            && !matches!(
                tree.status,
                SolveStatus::Unresolved
                    | SolveStatus::Unbounded
                    | SolveStatus::InfeasibleOrUnbounded
            );
        if ended && !(tree.values.is_some() && self.adds(ask(separator, &tree), &tree)?) {
            let edits = self.edits;
            return Ok(Outcome { edits, ..tree });
        }
        // What is left, in rounds.
        let limits = (self.options.time_limit, self.options.max_nodes);
        let left = |t: Duration| t.saturating_sub(begun.elapsed());
        self.options.time_limit = limits.0.map(left);
        self.options.max_nodes = limits.1.saturating_sub(tree.nodes);
        let rest = self.solve_with(|s| ask(separator, s));
        (self.options.time_limit, self.options.max_nodes) = limits;
        let mut rest = rest?;
        rest.nodes += tree.nodes;
        rest.time = begun.elapsed();
        Ok(rest)
    }

    /// Add `rows` to the model; whether the point of `at` breaks one.
    pub(crate) fn adds(&mut self, rows: Rows, at: &Outcome) -> Result<bool, ModelError> {
        let mut broken = false;
        for (lower, body, upper) in rows {
            broken |= breaks(lower, at.evaluate(&body)?, upper);
            self.add_constraint(lower, body, upper)?;
        }
        Ok(broken)
    }
}

/// What `separator` says about the point of `at`.
fn ask(separator: &dyn Separator, at: &Outcome) -> Rows {
    let values = at.values.as_deref().unwrap_or_default();
    let there = |(slot, v): (usize, &Option<f64>)| v.map_or(usize::MAX, |_| slot);
    separator.separate(&Point {
        model: at.model,
        x: &values.iter().map(|v| v.unwrap_or(0.0)).collect::<Vec<_>>(),
        column: &values.iter().enumerate().map(there).collect::<Vec<_>>(),
    })
}
