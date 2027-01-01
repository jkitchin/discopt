//! discopt-core: Core MINLP solver engine
//!
//! This crate provides the Branch-and-Bound engine, expression IR,
//! and preprocessing for the discopt MINLP solver.

#![deny(missing_docs)]

pub mod bnb;
pub mod caller_cuts;
pub mod clock;
pub mod debug;
pub mod decomp;
pub mod exact_rows;
pub mod expand;
pub mod expr;
pub mod highs_config;
pub mod kkt_work;
pub mod knapsack_cuts;
#[cfg(unix)]
pub mod large_alloc;
pub mod lot_sizing;
pub mod lp;
pub mod lp_file;
pub mod mps;
pub mod nl_conditions;
pub mod nl_parser;
pub mod nl_writer;
pub mod normal;
pub mod numeric;
pub mod operator;
pub mod parallel;
pub mod presolve;
pub mod profile;
pub mod routing;
pub mod routing_ng;
pub mod sat;
pub mod signed_power;
pub mod tally;
pub mod tape_plan;
pub mod term_classifier;
pub mod text;
pub mod work;

/// Returns the version string.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert_eq!(version(), "0.2.0");
    }
}
