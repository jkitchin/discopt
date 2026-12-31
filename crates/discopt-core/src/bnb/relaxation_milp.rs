//! The relaxation with its integers, solved as a MILP beside the spatial tree (#2894, #2953).
//!
//! The tree's bound is the least of its open nodes, and each node is one linear program. Where
//! the integers make the gap and not the products (scheduling of crude oil, blending), the
//! MILP engine's cuts, presolve and heuristics close in seconds what the tree does not in
//! hours. The relaxation over the root's box holds every point of the model there, so a bound
//! on its optimum is one on the model's, and the integers of its points are good ones for a
//! local solve.
//!
//! After `solvers/piecewise_milp.py`, without its pieces.

use crate::bnb::convex_solve::milp_options;
use crate::bnb::milp_driver::{solve_milp_hooked, MilpStatus, MilpStop};
use crate::bnb::spatial_kernel::{assemble_node_lp, SpatialKernelSpec};
use crate::bnb::spatial_solve::SolveOptions;
use crate::clock::Instant;
use crate::lp::simplex::SimplexOptions;

/// The points of the MILP that are kept.
const POINTS: usize = 6;
/// Cuts at the root, and rounds of them, as a linear model has.
const ROOT_CUTS: (usize, usize) = (1500, 150);
/// The time for them: a share of the whole, and the most.
const CUT_SHARE: f64 = 0.5;
const CUT_MAX: f64 = 10.0;

/// What the MILP says of the model.
pub(super) struct Found {
    /// No point in the box is better than both this and the cutoff.
    pub(super) bound: Option<f64>,
    /// Points of the relaxation over all of its columns, the best one first.
    pub(super) points: Vec<Vec<f64>>,
    pub(super) nodes: usize,
    /// Whether more time would tell no more.
    pub(super) ended: bool,
}

/// Solve the relaxation of `spec` over its box with the integers for `time` seconds. Only
/// points below `cutoff` matter.
pub(super) fn solve(
    spec: &SpatialKernelSpec,
    opts: &SolveOptions,
    cutoff: Option<f64>,
    until: Instant,
) -> Found {
    let lp = assemble_node_lp(spec, &spec.global_lo, &spec.global_hi);
    let mut cost = vec![0.0; lp.n_total];
    cost[..spec.n_cols].copy_from_slice(&spec.c);
    let time = until.saturating_duration_since(Instant::now());
    let time = time.as_secs_f64();
    let limits = SolveOptions {
        max_nodes: usize::MAX,
        ..opts.clone()
    };
    let mut options = milp_options(spec.n_cols, &limits, Some(time), None, Vec::new());
    options.relaxable_rows = None;
    options.integer_cols = (0..spec.n_cols).filter(|&j| spec.integrality[j]).collect();
    options.incumbent_pool = POINTS;
    options.objective_cutoff = cutoff;
    (options.root_cuts, options.cut_rounds) = ROOT_CUTS;
    let cut_time = (CUT_SHARE * time).clamp(0.5, CUT_MAX);
    options.root_cut_time_s = Some(cut_time);
    options.root_cut_noinc_time_s = Some((0.5 * cut_time).max(0.5));
    options.simplex = SimplexOptions::default();
    let (l, u, b) = (&lp.l, &lp.u, &lp.b);
    let r = solve_milp_hooked(lp.sp, lp.m, lp.n_total, &cost, l, u, b, 0.0, &options, None)
        .tallied(&options);
    let bound = match r.status {
        _ if r.decert.is_some() => None,
        // No point is below the cutoff: a search without a point of its own prunes at the
        // cutoff and not a gap before it, so this is no looser than the cutoff (to 1e-9).
        // Without a cutoff it says that the model has no point, which is for the tree to
        // prove: its infeasible programs are checked with a margin for rounded rows.
        MilpStatus::Infeasible => cutoff,
        _ => Some(r.bound).filter(|b| b.is_finite()),
    };
    Found {
        bound,
        points: r.incumbent_pool.into_iter().rev().map(|p| p.0).collect(),
        nodes: r.nodes,
        ended: r.stop != MilpStop::Time,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::spatial_build::build_spatial_spec;
    use crate::bnb::spatial_solve::root_box;
    use crate::nl_parser::parse_nl_file;
    use std::time::Duration;

    /// The bound is on the right side of the listed optimum, whatever the cutoff.
    #[test]
    fn the_bound_is_below_the_optimum() {
        let listed = [
            ("ex1222", 1.0765430830),
            ("ex1224", -0.9434704991),
            ("ex1225", 31.0),
            ("ex1226", -17.0),
            ("gkocis", -1.9230987360),
            ("nvs08", 23.4497273500),
            ("st_e13", 2.0),
            ("st_e29", -0.9434704991),
            ("st_e36", -246.0),
        ];
        let (mut bounds, mut closed) = (0, 0);
        for (name, optimum) in listed {
            let dir = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../python/tests/data/minlplib_nl"
            );
            let m = parse_nl_file(&format!("{dir}/{name}.nl")).unwrap();
            let (lo, hi) = root_box(&m, None).unwrap();
            let build = build_spatial_spec(&m, &lo, &hi, None).unwrap();
            // The spec minimizes, without the constant.
            let value = build.sense_sign * optimum - build.offset;
            let room = 1e-4 * f64::max(1.0, optimum.abs());
            for cutoff in [
                None,
                Some(value + 1.0),
                Some(value + room),
                // Closer than the gap that the MILP may leave.
                Some(value + 0.5 * room),
                Some(value + 0.05 * room),
                Some(value - 1.0),
            ] {
                let until = Instant::now() + Duration::from_secs(20);
                let found = solve(&build.spec, &SolveOptions::default(), cutoff, until);
                assert!(found.ended, "{name} {cutoff:?}");
                let Some(bound) = found.bound else { continue };
                bounds += 1;
                let least = cutoff.map_or(bound, |c| bound.min(c));
                assert!(
                    least <= value + 1e-3 * room,
                    "{name} {cutoff:?}: {bound} over {value}"
                );
                closed += usize::from(cutoff.is_some_and(|c| bound >= c));
            }
        }
        assert!(
            bounds >= 30 && closed >= 5,
            "{bounds} bounds, {closed} at the cutoff"
        );
    }
}
