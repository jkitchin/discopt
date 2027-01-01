#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod expression;
mod iis;
mod options;
mod persistent;
mod result;
mod solve;
mod translate;

/// The solver itself, for what oximo has no words for.
pub use discopt_solver as native;
pub use options::DiscoptOptions;
pub use persistent::DiscoptPersistent;

use discopt_solver::{Constr, Var};
use oximo_core::ModelCore;
use oximo_solver::prepare::LoweringContext;
use oximo_solver::{
    CompatibilityReport, Iis, InfeasibilityDiagnosis, ModelRequirements, PersistentSolver,
    RequirementDiagnostic, Solver, SolverError, SolverProfile, SolverResult,
};
use std::borrow::Cow;
use std::fmt::Display;

oximo_solver::profile! {
    /// discopt's global solver.
    ///
    /// [`solve`](Solver::solve) builds a new model each time;
    /// [`persistent`](PersistentSolver::persistent) gives a solver that keeps it.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Discopt;

    name = "discopt";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarNonlinear in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    SingleVariable in [Integer, Binary, SemiContinuous, SemiInteger] => native;
    Indicator in [IndicatorSet] => native;
    VariableVector in [Sos1, Sos2] => native;
    operators = all except [
        Unary(Floor), Unary(Ceil), Unary(Trunc), Unary(Round), Unary(Fract), Binary(Rem),
    ];
}

impl Discopt {
    /// The solver.
    pub fn new() -> Self {
        Self
    }

    /// The solver's own model of `model`, to use what [`native::Model`] can do and oximo cannot
    /// ask for: complementarity, decompositions, the debugger, sensitivities and more.
    ///
    /// # Errors
    /// For a model with something that the solver has no words for.
    pub fn translate(&self, model: &ModelCore) -> Result<Translation, SolverError> {
        let made = translate::Resident::new(&translate::Problem::of(model)?, false)?;
        Ok(Translation {
            model: made.native,
            variables: made.vars,
            constraints: made.rows,
            cones: made.cones,
            ordered_sets: made.sets,
            indicators: made.indicators,
        })
    }
}

/// A model of [`native`] and its parts by the index of what they are in oximo. A constraint
/// that is not active or holds nothing is `None`.
#[derive(Debug)]
pub struct Translation {
    /// The model, with default options.
    pub model: native::Model,
    /// By [`VarId`](oximo_core::VarId).
    pub variables: Vec<Var>,
    /// By [`ConstraintId`](oximo_core::ConstraintId).
    pub constraints: Vec<Option<Constr>>,
    /// By [`SocConstraintId`](oximo_core::SocConstraintId).
    pub cones: Vec<Option<Constr>>,
    /// By [`SosConstraintId`](oximo_core::SosConstraintId).
    pub ordered_sets: Vec<Option<Constr>>,
    /// By [`IndicatorConstraintId`](oximo_core::IndicatorConstraintId).
    pub indicators: Vec<Option<Constr>>,
}

impl Solver for Discopt {
    type Options = DiscoptOptions;

    fn name(&self) -> &str {
        Self::NAME
    }

    fn profile(&self, _: &DiscoptOptions) -> Cow<'_, SolverProfile> {
        Cow::Borrowed(Self::static_profile())
    }

    fn validate_requirements(
        &self,
        model: &ModelCore,
        _: &DiscoptOptions,
        _: &ModelRequirements,
    ) -> Vec<RequirementDiagnostic> {
        let read = LoweringContext::new(model)
            .map_err(|why| why.to_string())
            .and_then(|context| translate::Problem::read(&context));
        let why = match read {
            Ok(problem) => problem.refusal(),
            Err(why) => Some(why),
        };
        why.map(diagnostic).into_iter().collect()
    }

    fn solve_core(
        &mut self,
        model: &ModelCore,
        opts: &DiscoptOptions,
    ) -> Result<SolverResult, SolverError> {
        self.persistent().solve_core(model, opts)
    }
}

impl PersistentSolver for Discopt {
    type Handle = DiscoptPersistent;

    fn persistent(&self) -> DiscoptPersistent {
        DiscoptPersistent::new()
    }
}

impl InfeasibilityDiagnosis for Discopt {
    /// Leaves out one part after the other, with a solve for each: active constraints of every
    /// kind, then the variables' bounds. Integrality, the bounds 0 and 1 of a binary variable
    /// and the gap of a semi-variable always hold and are not listed. What keeps an `atan2` or a
    /// variable exponent in the part of its domain that can be solved counts as needed.
    ///
    /// The time limit is for all solves together. One of them gets at most 10 s, or 20 times
    /// what the first took.
    ///
    /// # Errors
    /// If the model is not proven infeasible, and if a limit left open whether some member is
    /// needed; the message then lists what is left.
    fn compute_iis(
        &mut self,
        model: &ModelCore,
        opts: &DiscoptOptions,
    ) -> Result<Iis, SolverError> {
        iis::compute(model, opts)
    }
}

fn backend(why: impl Display) -> SolverError {
    SolverError::Backend(format!("discopt: {why}"))
}

fn diagnostic(why: String) -> RequirementDiagnostic {
    RequirementDiagnostic::adapter("discopt translation", why)
}

/// The refusal of a model that the profile lets through.
fn rejection(why: String) -> SolverError {
    SolverError::IncompatibleModel(Box::new(CompatibilityReport {
        solver: Discopt::NAME.into(),
        errors: vec![diagnostic(why)],
        ..CompatibilityReport::default()
    }))
}
