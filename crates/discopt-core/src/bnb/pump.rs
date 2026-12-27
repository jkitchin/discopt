//! The feasibility pump on the relaxation of the spatial search (#2610; Fischetti, Glover
//! and Lodi 2005).
//!
//! Two points take turns: the integers of one are whole, the other is the point of the
//! relaxation nearest to them, by the sum of the distances, which is a linear program. Where
//! that point has whole integers too, `judge` gets it. Nothing here is a proof.
//!
//! After `_relax/lp_feasibility_pump.py`, whose loop is a derived work of SCIP's
//! `src/scip/heur_feaspump.c` (SCIP Optimization Suite 10.0.2, Copyright (c) 2002-2026 Zuse
//! Institute Berlin, Apache License 2.0; see `THIRD_PARTY_NOTICES.md`): what is done about a
//! cycle, the end after many rounds without progress, and most of the constants. No code was
//! copied. As in Python, the objective has no part in the distance, and a point that `judge`
//! refuses starts the pump again from other integers. Unlike both, it runs where the first
//! relaxation has whole integers already: that relaxation is not the model.

use super::spatial_kernel::{assemble_node_lp, SpatialKernelSpec};
use crate::clock::Instant;
use crate::lp::simplex::primal::{solve_lp_cols, solve_lp_cols_warm};
use crate::lp::simplex::{LpStatus, SimplexOptions};
use std::collections::BTreeSet;

/// Most linear programs, and rounds without fewer broken integers before the end.
const ROUNDS: usize = 1000;
const STALL: usize = 100;
/// How many of the last whole points a new one is compared with, and rounds between two
/// changes at random.
const CYCLE: usize = 3;
const PERTURB: usize = 100;
/// Least number of integers that a cycle or a new start changes; three times as many at most.
const FLIPS: usize = 10;
/// An integer nearer to a whole number than this has that value.
const WHOLE: f64 = 1e-6;

/// The least and the greatest whole number of a side, which rounding may have moved.
pub(super) fn whole_ends(lo: f64, hi: f64) -> (f64, f64) {
    ((lo - WHOLE).ceil(), (hi + WHOLE).floor())
}

/// Pump until `judge` returns `Some` for a point of the relaxation whose `integers` are whole.
pub(super) fn pump<T>(
    spec: &SpatialKernelSpec,
    integers: &[usize],
    unit: &mut dyn FnMut() -> f64,
    until: Instant,
    judge: &mut dyn FnMut(&[f64]) -> Option<T>,
) -> Option<T> {
    let lp = assemble_node_lp(spec, &spec.global_lo, &spec.global_hi);
    let options = SimplexOptions {
        deadline: Some(until),
        ..SimplexOptions::default()
    };
    let mut cost = spec.c.clone();
    cost.resize(lp.n_total, 0.0);
    let solve = |c: &[f64], basis: Option<&crate::lp::basis::Basis>| {
        let (m, n) = (lp.m, lp.n_total);
        let (a, l, u, b) = (lp.sp.clone(), &lp.l, &lp.u, &lp.b);
        let r = match basis {
            Some(basis) => solve_lp_cols_warm(a, m, n, c, l, u, b, basis, &options),
            None => solve_lp_cols(a, m, n, c, l, u, b, &options),
        };
        (r.status == LpStatus::Optimal).then_some((r.x, r.basis))
    };
    // Without an end for the objective any point of the relaxation will do.
    let first = solve(&cost, None).or_else(|| solve(&vec![0.0; lp.n_total], None));
    let (mut x, mut basis) = first?;
    let ends: Vec<(f64, f64)> = (integers.iter())
        .map(|&j| whole_ends(lp.l[j], lp.u[j]))
        .collect();
    if ends.iter().any(|e| e.0 > e.1) {
        return None;
    }
    let mut last: Vec<Vec<f64>> = Vec::new();
    let mut tried = BTreeSet::new();
    let (mut fewest, mut stalled) = (usize::MAX, 0);
    for round in 1..=ROUNDS {
        if crate::clock::past(until) {
            return None;
        }
        let at: Vec<f64> = integers.iter().map(|&j| x[j]).collect();
        let mut to: Vec<f64> = (at.iter().zip(&ends))
            .map(|(&v, &(l, u))| {
                let half = (v - v.floor() - 0.5).abs() < 1e-9;
                let up = !half || unit() > 0.5;
                (if up { (v + 0.5).floor() } else { v.floor() }).clamp(l, u)
            })
            .collect();
        let off: Vec<f64> = at.iter().zip(&to).map(|(v, t)| (v - t).abs()).collect();
        let mut broken: Vec<usize> = (0..off.len()).filter(|&k| off[k] > WHOLE).collect();
        // A random number of `most` things.
        let mut some = |least: usize, most: usize| {
            least
                + (unit() * (most - least + 1) as f64)
                    .floor()
                    .min((most - least) as f64) as usize
        };
        if broken.is_empty() {
            (fewest, stalled) = (usize::MAX, 0);
            if tried.insert(to.iter().map(|v| v.to_bits()).collect::<Vec<u64>>()) {
                let mut whole = x[..spec.n_orig].to_vec();
                integers.iter().zip(&to).for_each(|(&j, t)| whole[j] = *t);
                if let Some(found) = judge(&whole) {
                    return Some(found);
                }
            }
            let mut open: Vec<usize> = (0..to.len()).filter(|&k| ends[k].0 < ends[k].1).collect();
            // Not always all of them, which would repeat itself where they are few.
            let most = open.len().min(3 * FLIPS);
            for _ in 0..some(open.len().div_ceil(2).min(FLIPS), most) {
                let k = open.swap_remove(some(0, open.len() - 1));
                let (l, u) = ends[k];
                let up = to[k] <= l || (to[k] < u && some(0, 1) == 1);
                to[k] += if up { 1.0 } else { -1.0 };
            }
        } else {
            if broken.len() < fewest {
                (fewest, stalled) = (broken.len(), 0);
            } else {
                stalled += 1;
                if stalled >= STALL {
                    return None;
                }
            }
            let near = |k: usize| off[k].min(1.0 - off[k]);
            let seen = last.iter().position(|t| *t == to);
            let mut flip = |k: usize| {
                to[k] = if to[k] > at[k] {
                    at[k].floor()
                } else {
                    at[k].ceil()
                };
            };
            if round % PERTURB == 0 || seen.is_some_and(|k| k > 0) {
                for &k in &broken {
                    if near(k) + (unit() - 0.3).max(0.0) > 0.5 {
                        flip(k);
                    }
                }
            } else if seen == Some(0) {
                let most = broken.len().min(3 * FLIPS);
                let count = some((broken.len() / 2 + 1).min(FLIPS).min(most), most);
                broken.sort_by(|&a, &b| near(b).total_cmp(&near(a)));
                broken[..count].iter().for_each(|&k| flip(k));
            }
        }
        for (t, &(l, u)) in to.iter_mut().zip(&ends) {
            *t = t.clamp(l, u);
        }
        // The distance is linear where the value is an end; inside, on the side `x` is on.
        cost.fill(0.0);
        for (k, &j) in integers.iter().enumerate() {
            cost[j] = match (to[k] <= ends[k].0, to[k] >= ends[k].1) {
                (true, true) => 0.0,
                (true, _) => 1.0,
                (_, true) => -1.0,
                _ if at[k] > to[k] => 1.0,
                _ if at[k] < to[k] => -1.0,
                _ => 0.0,
            };
        }
        last.insert(0, to);
        last.truncate(CYCLE);
        (x, basis) = solve(&cost, Some(&basis)).or_else(|| solve(&cost, None))?;
    }
    None
}
