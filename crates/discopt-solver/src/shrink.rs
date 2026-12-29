//! A nonlinear model solved as a smaller one (#2953).
//!
//! [`shrink_model`] propagates the box, drops rows it implies, merges parallel rows, probes
//! integers and substitutes, each step for the next, until nothing changes. It takes
//! `gastrans582_cold17` of MINLPLib from 2186 columns and 3732 rows to 682 and 1557, where
//! the search finds a point in seconds; on the model as it is written it finds none.
//!
//! What is proved of the smaller model holds for the given one: a step keeps the feasible set
//! or makes it larger by less than a row's tolerance, and a substituted column has the value
//! that its row gives it. That is so up to rounding, since a factor that two columns share is
//! added up in floating point. A model where this can matter ([`exact_sums`]) is not taken,
//! the two objectives have to agree at a point of the box, and every point is judged on the
//! given model.
//!
//! `Model.solve()` of the Python package has the same step before this crate is asked
//! (`modeling/_presolve_apply.py`), with the same limits.
//!
//! [`exact_sums`]: crate::exact_sums::exact_sums

use discopt_core::clock::Instant;
use discopt_core::expr::ModelRepr;
use discopt_core::presolve::{postsolve_chain, shrink_model, ShrinkOptions, SubstitutionStats};

/// The part of the time that the steps may take.
pub(crate) const SHARE: f64 = 0.1;
/// The least part of the columns that has to go. The rule was measured with this limit, and
/// with one column of 14 gone `kall_congruentcircles_c51` went from 20,000 nodes to 514,000
/// (`docs/dev/performance-plan.md`, section 236.3).
const LEAST: f64 = 0.1;
/// Most that the two objectives may differ by at one point, relative above 1.
pub(crate) const SAME: f64 = 1e-6;

/// A model with fewer columns and rows.
pub(crate) struct Small {
    pub(crate) model: ModelRepr,
    /// The variables before each step, and those of `model`.
    tables: Vec<ModelRepr>,
    steps: Vec<SubstitutionStats>,
}

impl Small {
    /// `model` made smaller by `deadline`; `None` where that takes too few columns away, or
    /// all of them, or finds the model infeasible, which is for the search to prove.
    pub(crate) fn of(model: &ModelRepr, deadline: Option<Instant>) -> Option<Small> {
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let limits = ShrinkOptions {
            deadline,
            ..ShrinkOptions::default()
        };
        let (mut tables, steps, found) = shrink_model(model, limits);
        let last = tables.pop()?;
        let gone = model.n_vars - last.n_vars;
        if found.infeasible || last.n_vars == 0 || (gone as f64) < LEAST * model.n_vars as f64 {
            return None;
        }
        tables.push(ModelRepr {
            variables: last.variables.clone(),
            n_vars: last.n_vars,
            ..tables.last()?.clone()
        });
        let small = Small {
            model: last,
            tables,
            steps,
        };
        small.same_value(model).then_some(small)
    }

    /// The point of the whole model.
    pub(crate) fn whole(&self, x: &[f64]) -> Option<Vec<f64>> {
        postsolve_chain(&self.tables, &self.steps, x).ok()
    }

    /// What is left of a point of the whole model.
    pub(crate) fn part(&self, x: &[f64]) -> Vec<f64> {
        let mut x = x.to_vec();
        for step in &self.steps {
            let left = (step.block_map.iter().enumerate()).filter(|(_, to)| to.is_some());
            // Those that are left keep their order.
            x = left
                .map(|(j, _)| x.get(j).copied().unwrap_or(f64::NAN))
                .collect();
        }
        x
    }

    /// Whether both models have the same objective at a point of the box. The steps are
    /// affine, so they then have it everywhere.
    fn same_value(&self, model: &ModelRepr) -> bool {
        let x: Vec<f64> = (self.model.variables.iter())
            .map(|v| inside(v.lb[0], v.ub[0]))
            .collect();
        let Some(whole) = self.whole(&x) else {
            return false;
        };
        let (a, b) = (
            self.model.evaluate_objective(&x),
            model.evaluate_objective(&whole),
        );
        self.model.objective_sense == model.objective_sense && same(a, b)
    }
}

/// Whether two values of one objective are the same but for rounding.
pub(crate) fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= SAME * a.abs().max(b.abs()).max(1.0)
}

/// A number in `lo..hi` that is no end of it, and not 0 if that can be.
fn inside(lo: f64, hi: f64) -> f64 {
    let open = |v: f64| v.abs() >= 1e20; // the LP layer's infinity
    match (open(lo), open(hi)) {
        (false, false) => lo + 0.37 * (hi - lo),
        (false, true) => lo + 1.0,
        (true, false) => hi - 1.0,
        (true, true) => 0.5,
    }
}
