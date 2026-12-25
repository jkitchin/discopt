//! Outer approximation over several trees (#2610): the models it takes and what it asks of
//! its options. The rounds are in [`discopt_core::bnb::outer_approx`].

use crate::{convex_only, linear, unstarted, Model, ModelError, Outcome};
use discopt_core::bnb::outer_approx::OaOptions;
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions};
use discopt_core::clock;
use discopt_core::expr::ModelRepr;
use std::time::Instant;

impl Model {
    /// Solve a convex model by outer approximation over several trees: a MILP over linear
    /// cuts and the NLP with the integers of its solution fixed, in turn. [`OaOptions`] has
    /// the variants. The answer means what that of [`solve`](Self::solve) means.
    ///
    /// `solve` refines a single tree instead; try that first. Here every tree is searched to
    /// the end before the next cuts. A linear model is one MILP. A model not proven convex, as it stands or as the
    /// crate can rewrite it, is refused ([`RefusalKind::NotConvex`]).
    ///
    /// ```
    /// use discopt_solver::{Model, OaOptions, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, 0.0, 4.0)?;
    /// let n = m.add_var(VarType::Integer, 0.0, 5.0)?;
    /// m.add_constraint(f64::NEG_INFINITY, x.pow(2.0) + n.pow(2.0), 10.0)?;
    /// m.set_objective(ObjectiveSense::Maximize, x + 2.0 * n)?;
    /// let s = m.solve_outer_approximation(&OaOptions::default())?;
    /// assert_eq!(s.value(n)?, 3.0); // with x = 1
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn solve_outer_approximation(&self, how: &OaOptions) -> Result<Outcome, ModelError> {
        let bad = |name: &str, value: String, why: &str| ModelError::BadOption {
            name: name.into(),
            value,
            why: why.into(),
        };
        if !(how.level > 0.0 && how.level < 1.0) {
            let why = "it lies between 0 and 1";
            return Err(bad("level", how.level.to_string(), why));
        }
        if !(how.master_gap >= 0.0 && how.master_gap.is_finite()) {
            let why = "it is a number not below 0";
            return Err(bad("master_gap", how.master_gap.to_string(), why));
        }
        if how.points == 0 {
            return Err(bad("points", "0".into(), "at least one point is used"));
        }
        self.solve_by(|model, opts| solve(model, opts, how))
    }
}

fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    how: &OaOptions,
) -> Result<Solution, BuildRefusal> {
    let deadline = opts.time_limit.map(|t| Instant::now() + t);
    if linear::is_linear(model) {
        return crate::solve(model, opts);
    }
    if let Some(found) = convex_only(model, opts, None, Some(how))? {
        return Ok(found);
    }
    let _watching = clock::watch(opts.interrupt.clone());
    if clock::over(deadline) {
        return Ok(unstarted(model, opts)); // before the proof was done
    }
    Err(BuildRefusal {
        kind: RefusalKind::NotConvex,
        detail: "outer approximation takes models proven convex only".into(),
    })
}
