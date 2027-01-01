use crate::iis;
use crate::result::collect;
use crate::solve::{Clock, Engine};
use crate::translate::Problem;
use crate::{Discopt, DiscoptOptions};
use oximo_core::{ModelCore, ModelId};
use oximo_solver::{
    Iis, InfeasibilityDiagnosis, ModelRequirements, RequirementDiagnostic, Solver, SolverError,
    SolverProfile, SolverResult,
};
use std::borrow::Cow;

/// A [`Discopt`] that keeps the solver's model between solves.
///
/// Every solve reads the oximo model again, compares it with the one before, and changes only
/// what differs: bounds, types, sides, single constraints of any kind and the objective. After
/// a solve of a linear or convex model the solver also goes on from what the last search found,
/// which `param("keep_search", 0.0)` turns off. The answer is that of a new solve either way.
///
/// It starts from the last solution. The initial values of the variables are for the first solve,
/// and for the next one after any of them is changed.
///
/// It starts over for another model, for one that got smaller, for other
/// [`params`](DiscoptOptions::params) and after an error. An error of
/// [`validate_model`](Solver::validate_model) changes nothing.
#[derive(Default)]
pub struct DiscoptPersistent {
    engine: Engine,
    of: Option<ModelId>,
}

impl std::fmt::Debug for DiscoptPersistent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscoptPersistent")
            .field("resident", &self.engine.has_model())
            .field("builds", &self.engine.builds)
            .field("reuses", &self.engine.reuses)
            .finish()
    }
}

impl DiscoptPersistent {
    /// One with no model yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget the model. The counts stay.
    pub fn reset(&mut self) {
        self.engine.reset();
        self.of = None;
    }

    /// How often a model was built from nothing.
    pub fn build_count(&self) -> u64 {
        self.engine.builds
    }

    /// How often a solve went on with the model of the one before.
    pub fn reuse_count(&self) -> u64 {
        self.engine.reuses
    }
}

impl Solver for DiscoptPersistent {
    type Options = DiscoptOptions;

    fn name(&self) -> &str {
        Discopt::NAME
    }

    fn profile(&self, _: &DiscoptOptions) -> Cow<'_, SolverProfile> {
        Cow::Borrowed(Discopt::static_profile())
    }

    fn validate_requirements(
        &self,
        model: &ModelCore,
        opts: &DiscoptOptions,
        requirements: &ModelRequirements,
    ) -> Vec<RequirementDiagnostic> {
        Discopt.validate_requirements(model, opts, requirements)
    }

    fn solve_core(
        &mut self,
        model: &ModelCore,
        opts: &DiscoptOptions,
    ) -> Result<SolverResult, SolverError> {
        let clock = Clock::new(opts);
        let result = SolverResult::for_model(model);
        let problem = Problem::of(model)?;
        if self.of != Some(model.id()) {
            self.reset();
        }
        self.of = Some(model.id());
        let count = opts.solutions.unwrap_or(1);
        let outcomes = self.engine.solve(problem, opts, clock, count)?;
        let collected = collect(model, &mut self.engine, outcomes, result, opts, clock);
        if collected.is_err() {
            self.reset();
        }
        collected
    }
}

impl InfeasibilityDiagnosis for DiscoptPersistent {
    /// That of [`Discopt`]. The model kept for solves stays as it is.
    fn compute_iis(
        &mut self,
        model: &ModelCore,
        opts: &DiscoptOptions,
    ) -> Result<Iis, SolverError> {
        iis::compute(model, opts)
    }
}

impl oximo_core::target::SolverHandle for DiscoptPersistent {
    type Base = Discopt;
}
