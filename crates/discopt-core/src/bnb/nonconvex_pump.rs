//! The feasibility pump for nonconvex models (#2914; D'Ambrosio, Frangioni, Liberti and
//! Lodi 2010, algorithm 1), after `_relax/nonconvex_pump.py`.
//!
//! Two projections take turns until they meet: the point of the relaxation whose integers
//! are whole and nearest to the last point of the rows, a MILP, and the point of the rows
//! nearest to those integers, an NLP. [`pump`](super::pump::pump) projects on the
//! relaxation without integrality instead, which is faster and finds fewer points where the
//! linear rows alone already tie the integers to each other.
//!
//! Each point of the MILP goes to `judge`, which solves for the rest with its integers
//! fixed. A choice of the binaries that comes back, or brings the points no nearer, is left
//! out of the later MILPs by a row, and some of the integers change at random. Nothing here
//! is a proof.

use super::convex_solve::milp_options;
use super::milp_driver::{solve_milp_hooked, MilpStatus};
use super::pump::whole_ends;
use super::spatial_kernel::{assemble_node_lp, SpatialKernelSpec};
use super::spatial_solve::SolveOptions;
use crate::lp::simplex::sparse::SparseCols;
use std::collections::HashSet;
use std::time::Instant;

/// The infinity of the LP.
const INF: f64 = 1e20;
/// Most pairs of projections.
const ROUNDS: usize = 50;
/// Nodes and gap of a MILP: a near point is wanted, not a proof that it is the nearest.
const NODES: usize = 500;
const GAP: f64 = 0.05;
const POINTS: usize = 3;
const ROOT_CUTS: (usize, usize) = (16, 1);
/// An integer this near to a whole number has that value.
const WHOLE: f64 = 1e-5;
/// Least number of binaries a cycle changes, and how many more it may.
const FLIPS: (usize, usize) = (5, 11);

/// One row `terms <= side` that is added to the relaxation.
struct Row {
    terms: Vec<(usize, f64)>,
    side: f64,
}

/// The integers of the model, their ends, and the choices left out.
struct Integers<'a> {
    at: &'a [usize],
    ends: Vec<(f64, f64)>,
    left_out: Vec<Row>,
    known: HashSet<Vec<bool>>,
}

impl Integers<'_> {
    fn binary(&self, k: usize) -> bool {
        self.ends[k].1 - self.ends[k].0 <= 1.0
    }

    /// The whole numbers nearest to those of `x`.
    fn round(&self, x: &[f64]) -> Vec<f64> {
        (self.at.iter().zip(&self.ends))
            .map(|(&j, &(l, u))| x[j].round().clamp(l, u))
            .collect()
    }

    /// Leave the choice of the binaries out of the later MILPs. Without a binary there is
    /// none, and the random changes alone lead on.
    fn leave_out(&mut self, to: &[f64]) {
        let binaries: Vec<usize> = (0..to.len()).filter(|&k| self.binary(k)).collect();
        let upper = |k: &usize| to[*k] > self.ends[*k].0;
        if binaries.is_empty() || !self.known.insert(binaries.iter().map(upper).collect()) {
            return;
        }
        // The distance of the binaries to the choice is at least 1.
        let (mut terms, mut side) = (Vec::new(), -1.0);
        for k in &binaries {
            let sign = if upper(k) { 1.0 } else { -1.0 };
            terms.push((self.at[*k], sign));
            side += sign * to[*k];
        }
        self.left_out.push(Row { terms, side });
    }

    /// Change the binaries farthest from `x`, and every other integer by one.
    fn shake(&self, to: &mut [f64], x: &[f64], unit: &mut dyn FnMut() -> f64) {
        let mut far: Vec<usize> = (0..to.len()).filter(|&k| self.binary(k)).collect();
        let off = |k: usize| (x[self.at[k]] - to[k]).abs();
        far.sort_by(|&a, &b| off(b).total_cmp(&off(a)));
        far.truncate(FLIPS.0 + (unit() * FLIPS.1 as f64) as usize);
        for k in 0..to.len() {
            let (l, u) = self.ends[k];
            if !self.binary(k) {
                to[k] = (to[k] + if unit() < 0.5 { -1.0 } else { 1.0 }).clamp(l, u);
            } else if far.contains(&k) {
                to[k] = l + u - to[k];
            }
        }
    }
}

/// Pump from `x` until `judge` returns `Some` for a point of the relaxation whose
/// `integers` are whole. `nearest` gives the point of the model's rows nearest to such a
/// point in its integers, `None` where it has none.
pub(super) fn nonconvex_pump<T>(
    spec: &SpatialKernelSpec,
    integers: &[usize],
    x: &[f64],
    unit: &mut dyn FnMut() -> f64,
    until: Instant,
    nearest: &mut dyn FnMut(&[f64]) -> Option<Vec<f64>>,
    judge: &mut dyn FnMut(&[f64]) -> Option<T>,
) -> Option<T> {
    let ends: Vec<(f64, f64)> = (integers.iter())
        .map(|&j| whole_ends(spec.global_lo[j], spec.global_hi[j]))
        .collect();
    if integers.is_empty() || ends.iter().any(|e| e.0 > e.1) {
        return None;
    }
    let mut own = Integers {
        at: integers,
        ends,
        left_out: Vec::new(),
        known: HashSet::new(),
    };
    let mut x = x.to_vec();
    let mut seen: HashSet<Vec<i64>> = HashSet::new();
    let mut failed: HashSet<Vec<i64>> = HashSet::new();
    let key = |to: &[f64]| -> Vec<i64> { to.iter().map(|v| *v as i64).collect() };
    let whole = |base: &[f64], to: &[f64]| {
        let mut y = base[..spec.n_orig].to_vec();
        integers.iter().zip(to).for_each(|(&j, v)| y[j] = *v);
        y
    };
    let mut last = f64::INFINITY;
    for _ in 0..ROUNDS {
        if crate::clock::past(until) {
            return None;
        }
        let to = own.round(&x);
        if (integers.iter().zip(&to)).all(|(&j, v)| (x[j] - v).abs() <= WHOLE) {
            // They have met. The point is one of the rows only if the local solver
            // converged.
            if failed.insert(key(&to)) {
                if let Some(found) = judge(&whole(&x, &to)) {
                    return Some(found);
                }
            }
            own.leave_out(&to);
            last = f64::INFINITY;
        }
        let y = project(spec, &own, &x, until)?;
        let mut to = own.round(&y);
        let mut again = !seen.insert(key(&to));
        if again {
            own.leave_out(&to);
            own.shake(&mut to, &x, unit);
            seen.insert(key(&to));
        }
        let y = whole(&y, &to);
        if crate::clock::past(until) {
            return None;
        }
        if failed.insert(key(&to)) {
            if let Some(found) = judge(&y) {
                return Some(found);
            }
        }
        if crate::clock::past(until) {
            return None;
        }
        let Some(near) = nearest(&y).filter(|z| z.iter().all(|v| v.is_finite())) else {
            if !again {
                own.leave_out(&to);
            }
            (x, last) = (y, f64::INFINITY);
            continue;
        };
        x = near;
        let gap = (integers.iter().zip(&to)).map(|(&j, v)| (x[j] - v).powi(2));
        let gap = gap.sum::<f64>().sqrt();
        if !again && gap >= last - 1e-9 * last.max(1.0) {
            again = true;
            own.leave_out(&to);
        }
        last = if again { f64::INFINITY } else { gap };
    }
    None
}

/// The first projection alone: a point of the relaxation whose `integers` are whole and near
/// to those of `x`. For a search that has a point already and wants another (#2925).
pub(super) fn nearest_whole(
    spec: &SpatialKernelSpec,
    integers: &[usize],
    x: &[f64],
    until: Instant,
) -> Option<Vec<f64>> {
    let ends: Vec<(f64, f64)> = (integers.iter())
        .map(|&j| whole_ends(spec.global_lo[j], spec.global_hi[j]))
        .collect();
    if ends.iter().any(|e| e.0 > e.1) {
        return None;
    }
    let own = Integers {
        at: integers,
        ends,
        left_out: Vec::new(),
        known: HashSet::new(),
    };
    let mut y = project(spec, &own, x, until)?;
    y.truncate(spec.n_orig);
    integers.iter().for_each(|&j| y[j] = y[j].round());
    Some(y)
}

/// The point of the relaxation with whole integers nearest to `x`, by the sum of the
/// distances, or one that is near.
fn project(
    spec: &SpatialKernelSpec,
    own: &Integers<'_>,
    x: &[f64],
    until: Instant,
) -> Option<Vec<f64>> {
    let lp = assemble_node_lp(spec, &spec.global_lo, &spec.global_hi);
    let n_cols = lp.n_total - lp.m;
    // The distance is linear for a binary; another integer has a column for it.
    let mut cost = vec![0.0; n_cols];
    let mut rows = Vec::new();
    for (k, &j) in own.at.iter().enumerate() {
        if own.binary(k) {
            cost[j] = 1.0 - 2.0 * (x[j] - own.ends[k].0);
            continue;
        }
        let d = cost.len();
        cost.push(1.0);
        for sign in [1.0, -1.0] {
            rows.push(Row {
                terms: vec![(j, sign), (d, -1.0)],
                side: sign * x[j],
            });
        }
    }
    let n_struct = cost.len();
    let rows: Vec<&Row> = rows.iter().chain(&own.left_out).collect();
    let mut more: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_struct];
    for (i, row) in rows.iter().enumerate() {
        for &(j, a) in &row.terms {
            more[j].push((lp.m + i, a));
        }
    }
    // The columns of the relaxation, the distances, its slacks, those of the new rows.
    let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
    let mut close = |old: Option<usize>, new: &[(usize, f64)]| {
        if let Some(j) = old {
            let (rows, vals) = lp.sp.col(j);
            idx.extend_from_slice(rows);
            val.extend_from_slice(vals);
        }
        for &(i, a) in new {
            idx.push(i);
            val.push(a);
        }
        ptr.push(idx.len());
    };
    for (j, new) in more.iter().enumerate() {
        close((j < n_cols).then_some(j), new);
    }
    (n_cols..lp.n_total).for_each(|j| close(Some(j), &[]));
    (0..rows.len()).for_each(|i| close(None, &[(lp.m + i, 1.0)]));
    let (m, n) = (lp.m + rows.len(), ptr.len() - 1);
    let sides = |of: &[f64], new: f64| -> Vec<f64> {
        let mut v = of[..n_cols].to_vec();
        v.resize(n_struct, new);
        v.extend_from_slice(&of[n_cols..]);
        v.resize(n, new);
        v
    };
    let (mut l, mut u) = (sides(&lp.l, 0.0), sides(&lp.u, INF));
    for (&j, ends) in own.at.iter().zip(&own.ends) {
        (l[j], u[j]) = (ends.0.max(-INF), ends.1.min(INF));
    }
    let b: Vec<f64> = (lp.b.iter().copied())
        .chain(rows.iter().map(|r| r.side))
        .collect();
    cost.resize(n, 0.0);
    let limits = SolveOptions {
        max_nodes: NODES,
        ..SolveOptions::default()
    };
    let time = until.saturating_duration_since(Instant::now());
    let mut options = milp_options(
        n_struct,
        &limits,
        Some(time.as_secs_f64()),
        None,
        vec![false; m],
    );
    options.integer_cols = own.at.to_vec();
    options.gap_tol = GAP;
    // A few points, the last of them near: cuts at the root would only delay the first.
    options.max_improving_sols = POINTS;
    (options.root_cuts, options.cut_rounds) = ROOT_CUTS;
    (options.cut_select, options.cmir_cuts) = (false, false);
    options.caller_rechecks_points = true;
    let matrix = SparseCols::from_csc(ptr, idx, val);
    let found = solve_milp_hooked(matrix, m, n, &cost, &l, &u, &b, 0.0, &options, None);
    if found.status == MilpStatus::Infeasible || !found.obj.is_finite() {
        return None;
    }
    (found.x.len() >= n_cols && found.x.iter().all(|v| v.is_finite())).then_some(found.x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::spatial_build::build_spatial_spec;
    use crate::expr::ModelRepr;
    use crate::nl_parser::parse_nl_file;
    use std::time::Duration;

    fn load(name: &str) -> ModelRepr {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        parse_nl_file(&format!("{dir}/{name}.nl")).unwrap()
    }

    /// `m` in its box, its integers, and the middle of the box.
    fn setting(m: &ModelRepr) -> (SpatialKernelSpec, Vec<usize>, Vec<f64>) {
        let (lo, hi) = crate::bnb::spatial_solve::root_box(m, None).unwrap();
        let spec = build_spatial_spec(m, &lo, &hi, None).unwrap().spec;
        let whole = |j: &usize| m.variables[*j].var_type != crate::expr::VarType::Continuous;
        let integers = (0..m.n_vars).filter(whole).collect();
        let x = (lo.iter().zip(&hi)).map(|(l, h)| 0.5 * (l.max(-10.0) + h.min(10.0)));
        (spec, integers, x.collect())
    }

    /// Every point that `judge` gets is one of the relaxation with whole integers, no
    /// choice comes twice, and with all refused the pump goes on to others until it has
    /// had them all.
    #[test]
    fn each_choice_is_judged_once() {
        for (name, most) in [("nvs01", 100), ("gkocis", 8), ("ex1224", 100)] {
            let m = load(name);
            let (spec, integers, x) = setting(&m);
            let mut seen = HashSet::new();
            let mut unit = || 0.3;
            let until = Instant::now() + Duration::from_secs(60);
            let mut judge = |y: &[f64]| {
                assert_eq!(y.len(), m.n_vars);
                let choice: Vec<i64> = integers.iter().map(|&j| y[j] as i64).collect();
                assert!(integers.iter().all(|&j| y[j].fract() == 0.0));
                assert!(seen.insert(choice), "{name}: a choice twice");
                None::<()>
            };
            let end = nonconvex_pump(
                &spec,
                &integers,
                &x,
                &mut unit,
                until,
                &mut |_| None,
                &mut judge,
            );
            assert!(end.is_none());
            assert!(
                !seen.is_empty() && seen.len() <= most,
                "{name} {}",
                seen.len()
            );
        }
    }

    /// It ends at the first point `judge` takes, and where the time is up.
    #[test]
    fn it_ends_at_a_point_and_in_time() {
        let m = load("gkocis");
        let (spec, integers, x) = setting(&m);
        let run = |until: Instant| {
            let mut calls = 0;
            let mut judge = |y: &[f64]| {
                calls += 1;
                Some(y.to_vec())
            };
            let (mut unit, mut none) = (|| 0.3, |_: &[f64]| None);
            let y = nonconvex_pump(
                &spec, &integers, &x, &mut unit, until, &mut none, &mut judge,
            );
            (y.is_some(), calls)
        };
        assert_eq!(run(Instant::now() + Duration::from_secs(60)), (true, 1));
        assert_eq!(run(Instant::now()), (false, 0));
    }

    /// The projection is the nearest whole point of the relaxation, but for the gap.
    #[test]
    fn the_projection_is_near() {
        let m = load("gkocis");
        let (spec, integers, x) = setting(&m);
        let ends = |j: &usize| whole_ends(spec.global_lo[*j], spec.global_hi[*j]);
        let own = Integers {
            at: &integers,
            ends: integers.iter().map(ends).collect(),
            left_out: Vec::new(),
            known: HashSet::new(),
        };
        let far = |y: &[f64]| integers.iter().map(|&j| (x[j] - y[j]).abs()).sum::<f64>();
        let until = Instant::now() + Duration::from_secs(60);
        let y = project(&spec, &own, &x, until).unwrap();
        // The middle of the box of the binaries is as far from each of their values.
        assert!((far(&y) - 0.5 * integers.len() as f64).abs() < 1e-6);
        let z = project(&spec, &own, &y, until).unwrap();
        assert!(integers.iter().all(|&j| (y[j] - z[j]).abs() < 1e-6));
    }
}
