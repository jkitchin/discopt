//! Solve a nonconvex MINLP to a global certificate with no Python (#2610).
//!
//! The search, the relaxation and the check of every point live in
//! [`discopt_core::bnb::spatial_solve`]. This crate adds what they lack, a local NLP
//! solver ([`PounceLocal`]), and ties the two together in [`solve`]. [`Model`] is the
//! way to build a model in a program.
#![deny(missing_docs)]

mod linear;
mod logic;
mod model;
mod pounce_local;

pub use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
pub use discopt_core::bnb::spatial_solve::{Log, Solution, SolveOptions, SolveStatus};
pub use discopt_core::expr::{ObjectiveSense, VarType};
pub use model::{Constr, Expr, Model, ModelError, Outcome, Var};
pub use pounce_local::PounceLocal;

use discopt_core::bnb::spatial_solve::solve_spatial_with;
use discopt_core::expr::ModelRepr;

/// Solve `model` to global optimality, or refuse it by name. A linear model goes to the
/// MILP engine; for any other, POUNCE finds the spatial search its feasible points.
pub fn solve(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    if let Some(answer) = linear::solve_linear(model, opts) {
        return answer;
    }
    let mut local = PounceLocal::new(model).map_err(|detail| BuildRefusal {
        kind: RefusalKind::Function,
        detail,
    })?;
    solve_spatial_with(model, opts, Some(&mut local))
}
