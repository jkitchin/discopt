//! Solve a nonconvex MINLP to a global certificate with no Python (#2610).
//!
//! [`solve_spatial`] is the whole chain: tighten the declared box (FBBT), build the
//! kernel's input ([`build_spatial_spec`]), search it
//! ([`solve_spatial_tree_with_hooks`]) and judge every point the search wants to
//! adopt on the model itself ([`PointCheck`]). It covers what the builder covers
//! (products and integer powers) and refuses the rest by name.
//!
//! What it does not have, compared with `Model.solve()`: no local NLP solver, so
//! feasible points come only from the search's own LPs, and none of the Python
//! reformulations. A run may therefore end with a valid bound and no point.
//!
//! What a status promises. `Optimal`: `x` passes the check and no feasible point is
//! better than `bound`, which is within the gap of `objective`. `Infeasible`: the
//! search proved every region empty. Every other status still reports a valid
//! `bound`, and an `x` that passed the check if there is one.

use crate::bnb::point_check::{declared_bounds, CheckedPoint, PointCheck};
use crate::bnb::spatial_build::{build_spatial_spec, BuildRefusal, RefusalKind};
use crate::bnb::spatial_kernel::{attach_form_row_ranges, SpatialKernelSpec};
use crate::bnb::spatial_tree::{
    solve_spatial_tree_with_hooks, IncumbentPrice, SpatialTreeConfig, TreeStatus,
};
use crate::expr::ModelRepr;
use crate::lp::simplex::dual::{kernel_dse_exact_start, kernel_perturb_first_default};
use crate::lp::simplex::SimplexOptions;
use crate::presolve::fbbt::fbbt_until;
use std::time::{Duration, Instant};

/// FBBT sweeps and convergence tolerance for the root box.
const FBBT_SWEEPS: usize = 20;
const FBBT_TOL: f64 = 1e-8;
/// A box FBBT leaves crossed by no more than this (relative) is rounding, not a
/// proof that the model is infeasible.
const CROSSED_TOL: f64 = 1e-6;
/// Memory the open nodes may hold (`DISCOPT_FRONTIER_MEMORY_MB`'s default).
const FRONTIER_BYTES: usize = 2048 << 20;

/// Limits and tolerances of [`solve_spatial`].
#[derive(Clone, Copy, Debug)]
pub struct SolveOptions {
    /// Wall-clock limit for the whole call.
    pub time_limit: Option<Duration>,
    /// Relative optimality gap.
    pub rel_gap: f64,
    /// Absolute optimality gap; closing either one is enough.
    pub abs_gap: f64,
    /// Node limit.
    pub max_nodes: usize,
}

impl Default for SolveOptions {
    fn default() -> Self {
        SolveOptions {
            time_limit: None,
            rel_gap: 1e-4,
            abs_gap: 1e-6,
            max_nodes: usize::MAX,
        }
    }
}

/// How a solve ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveStatus {
    /// `x` is feasible and within the gap of the global optimum.
    Optimal,
    /// The model has no feasible point.
    Infeasible,
    /// The time limit came first.
    TimeLimit,
    /// The node or open-node limit came first.
    NodeLimit,
    /// The search ran out of regions it could split without closing the gap.
    Unresolved,
}

impl SolveStatus {
    /// A stable identifier for reports.
    pub fn name(self) -> &'static str {
        match self {
            SolveStatus::Optimal => "optimal",
            SolveStatus::Infeasible => "infeasible",
            SolveStatus::TimeLimit => "time_limit",
            SolveStatus::NodeLimit => "node_limit",
            SolveStatus::Unresolved => "unresolved",
        }
    }
}

/// The answer of [`solve_spatial`], in the model's own objective.
#[derive(Clone, Debug)]
pub struct Solution {
    /// How the solve ended.
    pub status: SolveStatus,
    /// The best point found, integers rounded; it passed [`PointCheck`].
    pub x: Option<Vec<f64>>,
    /// The model's objective at `x`.
    pub objective: Option<f64>,
    /// No feasible point is better than this. `None` when nothing is known.
    pub bound: Option<f64>,
    /// Nodes processed.
    pub nodes: usize,
    /// Points the search offered that fail the model's own constraints.
    pub rejected_points: usize,
}

/// The search options `Model.solve()` ships, less those that need a Python callback.
pub fn default_tree_config(spec: &SpatialKernelSpec) -> SpatialTreeConfig {
    let n_terms = spec.terms.len() + spec.uni_terms.len();
    let per_node = 9 * spec.n_cols + 3 * (spec.fixed_rows.len() + 4 * n_terms) + 256;
    SpatialTreeConfig {
        max_open_nodes: (FRONTIER_BYTES / per_node).max(1000),
        pseudocost_branching: true,
        pseudocost_reliability: 1,
        warm_start_children: true,
        cut_rounds_root: 30,
        cut_rounds_node: 3,
        cut_split_forms: true,
        uni_cut_rounds_root: 30,
        uni_cut_rounds_node: 3,
        int_fix_probe: true,
        spatial_score: true,
        spatial_pscost_weight: 0.9,
        spatial_midpull: 0.75,
        undecided_unpropagated_retry: true,
        node_lp_slack_retry: true,
        held_width_share: true,
        blf_width_share: true,
        form_row_range: true,
        dual_proof_propagation: true,
        ..SpatialTreeConfig::default()
    }
}

/// The declared box tightened by FBBT, or `None` when it proves the model
/// infeasible.
fn root_box(model: &ModelRepr, deadline: Option<Instant>) -> Option<(Vec<f64>, Vec<f64>)> {
    let tight = fbbt_until(model, FBBT_SWEEPS, FBBT_TOL, deadline);
    let (mut lo, mut hi) = (vec![0.0; model.n_vars], vec![0.0; model.n_vars]);
    for (v, t) in model.variables.iter().zip(&tight) {
        for k in 0..v.size {
            let (l, u) = declared_bounds(v, k);
            let (l, u) = (l.max(t.lo), u.min(t.hi));
            if l > u + CROSSED_TOL * l.abs().max(u.abs()).max(1.0) {
                return None;
            }
            (lo[v.offset + k], hi[v.offset + k]) = (l.min(u), l.max(u));
        }
    }
    Some((lo, hi))
}

/// Solve `model` to global optimality, or refuse it by name.
pub fn solve_spatial(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    let deadline = opts.time_limit.map(|t| Instant::now() + t);
    let mut check = PointCheck::new(model).map_err(|detail| BuildRefusal {
        kind: RefusalKind::Function,
        detail,
    })?;
    let Some((lo, hi)) = root_box(model, deadline) else {
        return Ok(Solution {
            status: SolveStatus::Infeasible,
            x: None,
            objective: None,
            bound: None,
            nodes: 0,
            rejected_points: 0,
        });
    };
    let mut build = build_spatial_spec(model, &lo, &hi, deadline)?;
    let (sign, offset) = (build.sense_sign, build.offset);
    let config = SpatialTreeConfig {
        deadline,
        max_nodes: opts.max_nodes,
        gap_tol: f64::INFINITY,
        rel_gap_tol: opts.rel_gap,
        abs_gap_tol: opts.abs_gap,
        obj_offset: offset,
        ..default_tree_config(&build.spec)
    };
    if config.form_row_range {
        attach_form_row_ranges(&mut build.spec);
    }
    let lp = SimplexOptions {
        warm_flip_boxed: true,
        dual_perturb_first: kernel_perturb_first_default(),
        dual_dse_exact_start: kernel_dse_exact_start(),
        ..SimplexOptions::default()
    };

    // The search adopts a point only at the value the model gives it, and only if
    // the model accepts it. The best such point is kept here, integers rounded.
    let mut best: Option<CheckedPoint> = None;
    let mut rejected_points = 0;
    let mut price = |x: &[f64], _lp: f64| match check.check(x) {
        Ok(p) => {
            let value = sign * p.objective - offset;
            if best
                .as_ref()
                .is_none_or(|b| sign * p.objective < sign * b.objective)
            {
                best = Some(p);
            }
            IncumbentPrice::Value(value)
        }
        Err(_) => {
            rejected_points += 1;
            IncumbentPrice::Reject
        }
    };
    let r = solve_spatial_tree_with_hooks(&build.spec, &config, &lp, None, Some(&mut price));

    let status = match r.status {
        TreeStatus::Optimal => SolveStatus::Optimal,
        TreeStatus::Infeasible => SolveStatus::Infeasible,
        TreeStatus::TimeLimit => SolveStatus::TimeLimit,
        TreeStatus::NodeLimit => SolveStatus::NodeLimit,
        TreeStatus::Exhausted | TreeStatus::Declined => SolveStatus::Unresolved,
    };
    let objective = best.as_ref().map(|p| p.objective);
    // The tree's bound is on its own side of its incumbent; the point's objective
    // can sit inside the gap below it, never the other way round for a reader.
    let bound = r.bound.is_finite().then(|| {
        let b = r.bound + offset;
        sign * objective.map_or(b, |o| b.min(sign * o))
    });
    Ok(Solution {
        status,
        x: best.map(|p| p.x),
        objective,
        bound,
        nodes: r.node_count,
        rejected_points,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nl_parser::parse_nl_file;

    fn load(name: &str) -> ModelRepr {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        parse_nl_file(&format!("{dir}/{name}.nl")).unwrap()
    }

    fn solve(m: &ModelRepr) -> Solution {
        let opts = SolveOptions {
            max_nodes: 200_000,
            ..SolveOptions::default()
        };
        solve_spatial(m, &opts).unwrap()
    }

    /// `minlplib.solu` optima.
    #[test]
    fn known_optima_are_certified() {
        for (name, optimum) in [("nvs13", -585.2), ("st_e13", 2.0), ("dispatch", 3155.28793)] {
            let m = load(name);
            let s = solve(&m);
            let tol = 2e-4 * f64::max(1.0, f64::abs(optimum));
            assert_eq!(s.status, SolveStatus::Optimal, "{name}");
            assert!(
                (s.objective.unwrap() - optimum).abs() <= tol,
                "{name} {s:?}"
            );
            assert!(s.bound.unwrap() <= s.objective.unwrap());
            let x = s.x.unwrap();
            assert_eq!(PointCheck::new(&m).unwrap().check(&x).unwrap().x, x);
        }
    }

    #[test]
    fn a_maximisation_reports_its_own_sign() {
        let mut m = load("nvs13");
        // max -f has the optimum of min f, negated, and an upper bound.
        m.objective = m.arena.add(crate::expr::ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: m.objective,
        });
        m.objective_sense = crate::expr::ObjectiveSense::Maximize;
        let s = solve(&m);
        assert_eq!(s.status, SolveStatus::Optimal);
        assert!((s.objective.unwrap() - 585.2).abs() <= 0.12);
        assert!(s.bound.unwrap() >= s.objective.unwrap());
    }

    #[test]
    fn an_empty_model_is_infeasible_and_a_node_limit_is_not_a_proof() {
        let m = load("nvs13");
        let opts = SolveOptions {
            max_nodes: 1,
            ..SolveOptions::default()
        };
        let s = solve_spatial(&m, &opts).unwrap();
        assert_eq!(s.status, SolveStatus::NodeLimit);
        assert!(s.bound.unwrap() <= -585.2);
        // The optimum is -585.2, so asking for -600 leaves nothing.
        let mut m = m;
        m.constraints.push(crate::expr::ConstraintRepr {
            body: m.objective,
            sense: crate::expr::ConstraintSense::Le,
            rhs: -600.0,
            name: None,
        });
        let s = solve(&m);
        assert_eq!(s.status, SolveStatus::Infeasible);
        assert!(s.x.is_none());
    }
}
