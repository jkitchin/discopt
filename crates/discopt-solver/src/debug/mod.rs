//! An interactive debugger for a solve, after that of POUNCE for its iterations: it pauses
//! at a node, shows what the search has, says what holds it back
//! (`diagnose`), draws it, and goes on.
//!
//! One command engine serves a person at a terminal, a program that speaks newline-delimited
//! JSON (`discopt-dbg/1`), a script, and a trace of a solve that is long over. All of them
//! see the same solve: a debugger only listens ([`discopt_core::debug`]), and the time that
//! a pause takes is not the solver's.
//!
//! ```no_run
//! use discopt_solver::debug::{solve, Debug};
//! use discopt_solver::ModelFile;
//!
//! let mut file = ModelFile::read("model.nl")?;
//! let how = Debug::at_the_terminal();
//! let outcome = solve(&mut file.model, Some("model.nl"), &[], how)?;
//! println!("{:?}", outcome.status);
//! # Ok::<(), discopt_solver::ModelError>(())
//! ```

pub(crate) mod commands;
pub(crate) mod diagnose;
pub(crate) mod editor;
pub(crate) mod event;
pub(crate) mod front;
pub(crate) mod hear;
pub(crate) mod help;
pub mod paint;
pub(crate) mod record;
pub(crate) mod run;
pub(crate) mod session;
pub(crate) mod steer;
pub(crate) mod view;
pub(crate) mod viz;

pub use front::{Guide, Lines, Screen, Stand, Talk};
pub use run::{replay, solve, Debug, Ended, Report, Run};

/// Parts of a solve that only look for something another search can use. The debugger
/// records their searches and does not pause in them.
pub(crate) const HELPERS: [&str; 3] = [crate::A_POINT, crate::FIRST_POINT, crate::NO_END];

/// What a change of the search may bring. Said wherever steering is turned on.
pub const STEERING: &str = "steering changes the search. It can take longer, end at a limit \
     without a proof of optimality, and give another tree than a plain solve, so the run does \
     not show what a plain solve does.";

/// Why `inject` and `hint` are refused.
pub(crate) const READ_ONLY: &str = "this session only looks. A person can start one that \
     may change the search with --allow-steer, or allow_steer=True in Python";

/// A number for a person: at most six digits.
pub(crate) fn num(v: f64) -> String {
    discopt_core::text::number(v)
}

/// [`num`], or `none`.
pub(crate) fn some(v: Option<f64>) -> String {
    v.map_or("none".into(), num)
}

/// `n things`.
pub(crate) fn count(n: usize, one: &str) -> String {
    match n {
        1 => format!("1 {one}"),
        n if one.ends_with('y') => format!("{n} {}ies", &one[..one.len() - 1]),
        n => format!("{n} {one}s"),
    }
}

pub(crate) use record::gap as record_gap;
pub(crate) use session::percent;

#[cfg(test)]
mod tests;
