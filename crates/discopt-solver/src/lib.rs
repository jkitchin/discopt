//! Solve a nonconvex MINLP to a global certificate with no Python (#2610).
//!
//! The search, the relaxation and the check of every point live in
//! [`discopt_core::bnb::spatial_solve`]. This crate adds what they lack, a local NLP
//! solver ([`PounceLocal`]), and ties the two together in [`solve`].
#![deny(missing_docs)]

mod pounce_local;

pub use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
pub use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
pub use pounce_local::PounceLocal;

use discopt_core::bnb::spatial_solve::solve_spatial_with;
use discopt_core::expr::ModelRepr;

/// Solve `model` to global optimality, with POUNCE finding feasible points, or refuse
/// it by name.
pub fn solve(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    let mut local = PounceLocal::new(model).map_err(|detail| BuildRefusal {
        kind: RefusalKind::Function,
        detail,
    })?;
    solve_spatial_with(model, opts, Some(&mut local))
}
