//! Cuts of rows whose columns have large bounds or big-M variable bounds, checked in exact
//! arithmetic at small integer points. The generator shifts every column by a bound, so with
//! HiGHS's `f64` right-hand sides a bound of `1e9` moves a cut by `1e-7` and more
//! ([`super::cdouble::ROUNDING_DROPPED`]). Each run is made twice, first with HiGHS's arithmetic,
//! which must cut points off (or the test measures nothing, CLAUDE.md §6).
//!
//! And cuts of rows over columns without bounds, at points as far out as 1e15 along a direction
//! on which two coefficients balance but for their rounding (#3054).

use super::cdouble::CDouble;
use super::core::{CutGenCore, CutGenParams};
use super::domain::NoOpenNodes;
use super::random::HighsRandom;
use super::separators::{CutGenerator, CutSink, LpAggregator, PathSeparator, SepContext};
use super::transformed_lp::{TlContext, TlSetup, TransformedLp, VarBound, VbEntry, HIGHS_DROPS};
use crate::lp::basis::Basis;
use crate::lp::simplex::primal::solve_lp_cols_scaled;
use crate::lp::simplex::{LpStatus, SimplexOptions, SparseCols};

pub(crate) struct Lp {
    pub lb: Vec<f64>,
    pub ub: Vec<f64>,
    pub is_int: Vec<bool>,
    pub rows: Vec<(Vec<i32>, Vec<f64>)>,
    pub lo: Vec<f64>,
    pub up: Vec<f64>,
    x: Vec<f64>,
    act: Vec<f64>,
}

impl TlContext for Lp {
    fn num_cols(&self) -> usize {
        self.lb.len()
    }
    fn num_rows(&self) -> usize {
        self.rows.len()
    }
    fn feastol(&self) -> f64 {
        1e-6
    }
    fn small_matrix_value(&self) -> f64 {
        1e-9
    }
    fn col_lower(&self, c: i32) -> f64 {
        self.lb[c as usize]
    }
    fn col_upper(&self, c: i32) -> f64 {
        self.ub[c as usize]
    }
    fn slack_lower(&self, r: i32) -> f64 {
        self.lo[r as usize]
    }
    fn slack_upper(&self, r: i32) -> f64 {
        self.up[r as usize]
    }
    fn is_col_integral(&self, c: i32) -> bool {
        let c = c as usize;
        match c.checked_sub(self.lb.len()) {
            None => self.is_int[c],
            Some(r) => {
                let (ri, rv) = &self.rows[r];
                ri.iter()
                    .zip(rv)
                    .all(|(&j, v)| self.is_int[j as usize] && *v == v.round())
            }
        }
    }
    fn row(&self, r: i32) -> (&[i32], &[f64]) {
        let (i, v) = &self.rows[r as usize];
        (i, v)
    }
}

impl SepContext for Lp {
    fn epsilon(&self) -> f64 {
        1e-9
    }
    fn col_value(&self) -> &[f64] {
        &self.x
    }
    fn row_value(&self) -> &[f64] {
        &self.act
    }
    fn row_dual(&self) -> &[f64] {
        &[]
    }
    fn row_lower(&self, r: i32) -> f64 {
        self.lo[r as usize]
    }
    fn row_upper(&self, r: i32) -> f64 {
        self.up[r as usize]
    }
    fn col_matrix(&self) -> (&[i32], &[i32], &[f64]) {
        (&[], &[], &[])
    }
    fn continuous_cols(&self) -> &[i32] {
        &[]
    }
    fn num_integral_cols(&self) -> usize {
        self.is_int.iter().filter(|i| **i).count()
    }
    fn max_abs_row_val(&self, _: i32) -> f64 {
        1.0
    }
}

/// The cuts, and for each cut of a proof that proof's coefficients and side.
#[derive(Default)]
struct Cuts(Vec<(Vec<i32>, Vec<f64>, f64)>, Vec<(Vec<f64>, f64)>);

impl CutSink for Cuts {
    fn add_cut(&mut self, inds: &[i32], vals: &[f64], rhs: f64, _: bool) -> i32 {
        self.0.push((inds.to_vec(), vals.to_vec(), rhs));
        self.0.len() as i32
    }
    fn num_cuts(&self) -> i64 {
        self.0.len() as i64
    }
    fn num_available_cuts(&self) -> i64 {
        self.0.len() as i64
    }
}

pub(crate) struct Rng(pub u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 20
    }
    /// An integer in `lo..=hi`.
    pub fn int(&mut self, lo: i64, hi: i64) -> f64 {
        (lo + (self.next() % (hi - lo + 1) as u64) as i64) as f64
    }
    pub fn one_in(&mut self, n: u64) -> bool {
        self.next().is_multiple_of(n)
    }
}

/// `sum v x - rhs`, exactly (integers and doubles, summed in twice the precision).
pub(crate) fn excess(inds: &[i32], vals: &[f64], x: &[f64], rhs: f64) -> f64 {
    let mut s = CDouble::new(-rhs);
    for (&j, &v) in inds.iter().zip(vals) {
        s += CDouble::new(v) * x[j as usize];
    }
    s.to_f64()
}

/// Which part of the generator makes the cuts.
#[derive(Clone, Copy, Debug)]
enum Maker {
    /// `generate_cut` on aggregated rows, as the tableau and path separators call it.
    Rows,
    /// The path separator's mixing cut over two to four aggregated rows.
    Mixing,
    /// `generate_conflict_core` on a dual proof, as the conflict analysis calls it.
    Proof,
}

/// Rows with coefficients of a model's size over columns with bounds of either size, around
/// a small integer point, which is the second value. The third is the coefficient `M` of a
/// variable bound `x0 <= M x1` on some.
fn random_lp(r: &mut Rng) -> (Lp, Vec<f64>, Option<f64>) {
    let n = 3 + (r.next() % 4) as usize;
    let big_m = r.one_in(3).then(|| r.int(1, 40) * 2.5e7);
    let mut p: Vec<f64> = (0..n).map(|_| r.int(0, 6)).collect();
    let (mut lb, mut ub, mut is_int) = (vec![0.0; n], vec![0.0; n], vec![true; n]);
    for j in 0..n {
        let far = |r: &mut Rng| r.int(1_000_000, 4_000_000_000);
        lb[j] = if r.one_in(4) { -far(r) } else { 0.0 };
        ub[j] = match r.next() % 4 {
            0 => p[j] + r.int(0, 3),
            1 if lb[j] == 0.0 => f64::INFINITY,
            _ => far(r),
        };
        is_int[j] = !r.one_in(5);
    }
    if let Some(m) = big_m {
        (lb[0], ub[0], is_int[0]) = (0.0, m, false);
        (lb[1], ub[1], is_int[1]) = (0.0, 1.0, true);
        p[1] = 1.0;
    }
    let m = 2 + (r.next() % 2) as usize;
    let mut rows = Vec::new();
    for i in 0..m {
        let mut row: (Vec<i32>, Vec<f64>) = (Vec::new(), Vec::new());
        // The last row has the coefficients of a cut, the others those of a model.
        let elevenths = i + 1 == m && r.one_in(2);
        for j in 0..n {
            let a = r.int(-13, 17);
            if a != 0.0 && !r.one_in(4) {
                row.0.push(j as i32);
                row.1.push(if elevenths { a / 11.0 } else { a });
            }
        }
        rows.push(row);
    }
    let (lo, up): (Vec<f64>, Vec<f64>) = rows
        .iter()
        .map(|(ri, rv)| {
            let a = excess(ri, rv, &p, 0.0);
            match r.next() % 3 {
                0 => (a, a),
                1 => (a - 1.0, a + r.int(1_000, 2_000_000_000)),
                _ => (a - r.int(1_000, 2_000_000_000), a + 1.0),
            }
        })
        .unzip();
    let x: Vec<f64> = (0..n)
        .map(|j| (p[j] + r.int(-9, 9) / 7.0).clamp(lb[j], ub[j]))
        .collect();
    let act = rows
        .iter()
        .map(|(ri, rv)| excess(ri, rv, &x, 0.0))
        .collect();
    let lp = Lp {
        lb,
        ub,
        is_int,
        rows,
        lo,
        up,
        x,
        act,
    };
    (lp, p, big_m)
}

/// Some cuts of `lp`, whose point `p` is feasible.
fn cuts_of(maker: Maker, lp: &Lp, big_m: Option<f64>, p: &[f64], r: &mut Rng) -> Cuts {
    let n = lp.num_cols();
    let vubs = |c: i32| match big_m {
        Some(coef) if c == 0 => vec![VbEntry {
            col: 1,
            vb: VarBound {
                coef,
                constant: 0.0,
            },
            nodes_down: 0,
            nodes_up: 0,
        }],
        _ => Vec::new(),
    };
    let none = |_: i32| Vec::new();
    let cols = |int: bool| -> Vec<i32> {
        (0..n as i32)
            .filter(|&j| lp.is_int[j as usize] == int)
            .collect()
    };
    let setup = TlSetup {
        col_value: &lp.x,
        col_dual: &vec![0.0; n],
        row_value: &lp.act,
        continuous_cols: &cols(false),
        integral_cols: &cols(true),
        vubs: &vubs,
        vlbs: &none,
    };
    let mut tl = TransformedLp::new(lp, &setup);
    let mut agg = LpAggregator::new(lp);
    let mut gen = CutGenerator::new(lp, r.next() as i64);
    let mut cuts = Cuts::default();
    let mut row = |r: &mut Rng, negate: bool| {
        for i in 0..lp.num_rows() {
            let w = r.int(-12, 12) / r.int(1, 27);
            if w != 0.0 {
                agg.add_row(lp, i as i32, w);
            }
        }
        let row = agg.current_aggregation(lp, negate);
        agg.clear();
        row
    };
    for _ in 0..12 {
        match maker {
            Maker::Rows => {
                let negate = r.one_in(2);
                let (inds, vals, rhs) = row(r, negate);
                gen.generate_cut(lp, &mut tl, &mut cuts, inds, vals, rhs, false);
            }
            Maker::Mixing => {
                let mut len = 2 + (r.next() % 3) as usize;
                let mut path: Vec<_> = (0..len).map(|_| row(r, true)).collect();
                PathSeparator::new(0)
                    .path_mixing_cut(lp, &mut tl, &mut cuts, &mut gen, &mut path, &mut len);
            }
            Maker::Proof => {
                // A proof row is over the columns only; its side is the least that `p` meets.
                let inds: Vec<i32> = (0..n as i32).collect();
                let den = r.int(1, 27);
                let vals: Vec<f64> = (0..n).map(|_| r.int(-40, 40) / den).collect();
                if vals.contains(&0.0) {
                    continue;
                }
                let rhs = excess(&inds, &vals, p, 0.0).next_up();
                let local: Vec<(f64, f64)> = (0..n)
                    .map(|j| {
                        let a = (p[j] + r.int(-3, 3)).clamp(lp.lb[j], lp.ub[j]);
                        (a, (a + r.int(0, 4)).min(lp.ub[j]))
                    })
                    .collect();
                let (llb, lub): (Vec<f64>, Vec<f64>) = local.into_iter().unzip();
                let prm = CutGenParams {
                    feastol: 1e-6,
                    epsilon: 1e-9,
                    num_cols: n,
                };
                let mut core = CutGenCore::new(prm, HighsRandom::new(r.next() as u32));
                let Some(cut) = core.generate_conflict_core(
                    &inds,
                    &vals,
                    rhs,
                    &lp.lb,
                    &lp.ub,
                    &llb,
                    &lub,
                    &lp.is_int,
                    &NoOpenNodes,
                ) else {
                    continue;
                };
                let (lb, ub) = (|c: i32| lp.lb[c as usize], |c: i32| lp.ub[c as usize]);
                let int = |c: i32| lp.is_int[c as usize];
                if let Some(c) = core.postprocess_cut(cut, &lb, &ub, &int) {
                    cuts.add_cut(&c.inds, &c.vals, c.rhs.to_f64(), false);
                    // Only points of this very row are points of the cut.
                    cuts.1.push((vals, rhs));
                }
            }
        }
    }
    cuts
}

/// The largest excess of any cut at any point checked, the cuts and the points checked.
fn worst(maker: Maker, seeds: std::ops::Range<u64>, highs: bool) -> (f64, usize, usize, String) {
    HIGHS_DROPS.with(|c| c.set(highs));
    let (mut most, mut cuts_made, mut checked, mut what) = (0.0f64, 0usize, 0usize, String::new());
    for seed in seeds {
        let r = &mut Rng(0x9e37_79b9 ^ (seed.wrapping_mul(0x5851_f42d_4c95_7f2d)));
        let (lp, p, big_m) = random_lp(r);
        let n = p.len();
        let cuts = cuts_of(maker, &lp, big_m, &p, r);
        cuts_made += cuts.0.len();
        if cuts.0.is_empty() {
            continue;
        }
        let all: Vec<i32> = (0..n as i32).collect();
        for k in 0..200 {
            let y: Vec<f64> = (0..n)
                .map(|j| if k == 0 { p[j] } else { p[j] + r.int(-2, 2) })
                .collect();
            let inside = (0..n).all(|j| lp.lb[j] <= y[j] && y[j] <= lp.ub[j])
                && (matches!(maker, Maker::Proof)
                    || big_m.is_none_or(|m| y[0] <= m * y[1])
                        && lp.rows.iter().enumerate().all(|(i, (ri, rv))| {
                            let a = excess(ri, rv, &y, 0.0);
                            lp.lo[i] <= a && a <= lp.up[i]
                        }));
            if !inside {
                continue;
            }
            for (c, (ci, cv, crhs)) in cuts.0.iter().enumerate() {
                if let Some((vals, rhs)) = cuts.1.get(c) {
                    if excess(&all, vals, &y, *rhs) > 0.0 {
                        continue;
                    }
                }
                checked += 1;
                let e = excess(ci, cv, &y, *crhs);
                if e > most {
                    most = e;
                    what = format!("seed {seed}: {ci:?} {cv:?} <= {crhs:?} at {y:?}");
                }
            }
        }
    }
    HIGHS_DROPS.with(|c| c.set(false));
    (most, cuts_made, checked, what)
}

/// Rows in tenths, sevenths or thirds over columns with one bound at most, mostly integer, and two
/// integer points that keep them all: a small one and one that is far out where the first two
/// columns of the first row balance as written, and not as stored.
pub(crate) fn open_lp(r: &mut Rng) -> (Lp, Vec<f64>, Vec<f64>) {
    let n = 3 + (r.next() % 3) as usize;
    let p: Vec<f64> = (0..n).map(|_| r.int(-5, 5)).collect();
    let den = [10.0, 7.0, 3.0][(r.next() % 3) as usize];
    let m = 1 + (r.next() % 3) as usize;
    let parts: Vec<Vec<f64>> = (0..m)
        .map(|_| (0..n).map(|_| r.int(-13, 17)).collect())
        .collect();
    let far = 10f64.powi(12 + (r.next() % 4) as i32);
    let mut d = vec![0.0; n];
    (d[0], d[1]) = (parts[0][1], -parts[0][0]);
    let y: Vec<f64> = (0..n).map(|j| p[j] + far * d[j]).collect();
    let (mut lb, mut ub) = (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n]);
    for j in 0..n {
        let near = r.int(0, 2);
        match (d[j], r.next() % 8) {
            (_, 0) => {} // no bounds
            (d, _) if d > 0.0 => lb[j] = p[j] - near,
            (d, _) if d < 0.0 => ub[j] = p[j] + near,
            (_, 1..=3) => (lb[j], ub[j]) = (p[j] - near, p[j] + 2.0),
            (_, 4..=5) => lb[j] = p[j] - near,
            _ => ub[j] = p[j] + near,
        }
    }
    let rows: Vec<(Vec<i32>, Vec<f64>)> = (parts.iter())
        .map(|a| {
            let kept = (0..n).filter(|&j| a[j] != 0.0);
            kept.map(|j| (j as i32, a[j] / den)).unzip()
        })
        .collect();
    let (lo, up): (Vec<f64>, Vec<f64>) = (rows.iter())
        .map(|(ri, rv)| {
            let (a, b) = (excess(ri, rv, &p, 0.0), excess(ri, rv, &y, 0.0));
            match r.one_in(2) {
                true => (a.min(b).next_down(), f64::INFINITY),
                false => (f64::NEG_INFINITY, a.max(b).next_up()),
            }
        })
        .unzip();
    let x: Vec<f64> = (0..n)
        .map(|j| (p[j] + r.int(-9, 9) / 7.0).clamp(lb[j], ub[j]))
        .collect();
    let act = (rows.iter())
        .map(|(ri, rv)| excess(ri, rv, &x, 0.0))
        .collect();
    let is_int = (0..n).map(|j| j < 2 || !r.one_in(4)).collect();
    let lp = Lp {
        lb,
        ub,
        is_int,
        rows,
        lo,
        up,
        x,
        act,
    };
    (lp, p, y)
}

/// An [`open_lp`] in the standard form `A (x, s) = b` of the in-house separators, one slack a row,
/// with the vertex of a bounded objective.
pub(crate) struct Far {
    pub sp: SparseCols,
    pub m: usize,
    pub ns: usize,
    pub n: usize,
    pub b: Vec<f64>,
    pub l: Vec<f64>,
    pub u: Vec<f64>,
    pub is_int: Vec<bool>,
    pub x: Vec<f64>,
    pub basis: Basis,
    pub rows: Vec<Vec<(usize, f64)>>,
    points: [Vec<f64>; 2],
}

impl Far {
    /// The first of these seeds on that have a fractional vertex.
    pub fn some(seeds: std::ops::Range<u64>) -> impl Iterator<Item = Far> {
        seeds.filter_map(|seed| {
            let r = &mut Rng(0x1234_5677 ^ (seed.wrapping_mul(0x5851_f42d_4c95_7f2d)));
            let (lp, p, y) = open_lp(r);
            let (m, ns) = (lp.rows.len(), p.len());
            let n = ns + m;
            let (mut l, mut u) = (lp.lb.clone(), lp.ub.clone());
            let (mut a, mut b, mut c) = (vec![0.0; m * n], vec![0.0; m], vec![0.0; n]);
            for (i, (ri, rv)) in lp.rows.iter().enumerate() {
                let up = lp.up[i].is_finite();
                b[i] = if up { lp.up[i] } else { lp.lo[i] };
                l.push(if up { 0.0 } else { f64::NEG_INFINITY });
                u.push(if up { f64::INFINITY } else { 0.0 });
                let w = r.int(1, 9) * if up { -1.0 } else { 1.0 };
                for (&j, &v) in ri.iter().zip(rv) {
                    a[i * n + j as usize] = v;
                    c[j as usize] += w * v;
                }
                a[i * n + ns + i] = 1.0;
            }
            let sp = SparseCols::from_dense(&a, m, n);
            let sol =
                solve_lp_cols_scaled(sp.clone(), m, n, &c, &l, &u, &b, &SimplexOptions::default());
            let mut is_int = lp.is_int.clone();
            is_int.resize(n, false);
            let whole = (0..ns).all(|j| !is_int[j] || (sol.x[j] - sol.x[j].round()).abs() < 1e-6);
            (sol.status == LpStatus::Optimal && !whole).then(|| Far {
                sp,
                m,
                ns,
                n,
                b,
                l,
                u,
                is_int,
                x: sol.x,
                basis: sol.basis,
                rows: (lp.rows.iter())
                    .map(|(i, v)| {
                        i.iter()
                            .map(|&j| j as usize)
                            .zip(v.iter().copied())
                            .collect()
                    })
                    .collect(),
                points: [p, y],
            })
        })
    }

    /// How far the cut `coeffs (x, s) >= rhs`, over the structurals alone or not, is from
    /// holding at the two points.
    pub fn misses(&self, coeffs: &[f64], rhs: f64) -> f64 {
        let at = |x: &Vec<f64>| {
            let mut short = CDouble::new(rhs);
            for (&c, &v) in coeffs.iter().zip(x) {
                short -= CDouble::prod(c, v);
            }
            for (i, &d) in coeffs.iter().enumerate().skip(self.ns) {
                let mut s = CDouble::new(self.b[i - self.ns]);
                for &(j, v) in &self.rows[i - self.ns] {
                    s -= CDouble::prod(v, x[j]);
                }
                short -= s * d;
            }
            short.to_f64()
        };
        at(&self.points[0]).max(at(&self.points[1]))
    }
}

/// The largest excess of a cut of [`open_lp`] at its two points, and the number of cuts.
fn worst_far(maker: Maker, highs: bool) -> (f64, usize, String) {
    HIGHS_DROPS.with(|c| c.set(highs));
    let (mut most, mut made, mut what) = (0.0f64, 0usize, String::new());
    for seed in 0..6_000u64 {
        let r = &mut Rng(0x1234_5677 ^ (seed.wrapping_mul(0x5851_f42d_4c95_7f2d)));
        let (lp, p, y) = open_lp(r);
        let cuts = cuts_of(maker, &lp, None, &p, r);
        made += cuts.0.len();
        for (ci, cv, rhs) in &cuts.0 {
            for at in [&p, &y] {
                let e = excess(ci, cv, at, *rhs);
                if e > most {
                    most = e;
                    what = format!("seed {seed}: {ci:?} {cv:?} <= {rhs:?} at {at:?}");
                }
            }
        }
    }
    HIGHS_DROPS.with(|c| c.set(false));
    (most, made, what)
}

/// `1 / 3` is stored `1.9e-17` short, so a coefficient that is rounded to the nearest number is
/// wrong by any amount you like where its column has no end.
#[test]
fn cuts_on_columns_without_bounds_keep_points_far_out() {
    for maker in [Maker::Rows, Maker::Mixing] {
        let (highs, ..) = worst_far(maker, true);
        assert!(
            highs > 1e-2,
            "probe: {maker:?} cuts a point off by {highs:e}"
        );
        let (most, made, what) = worst_far(maker, false);
        eprintln!("{maker:?}: HiGHS {highs:e}, here {most:e}; {made} cuts");
        assert!(made > 300, "{maker:?}: {made}");
        assert!(
            most <= 1e-9,
            "{maker:?}: a cut is {most:e} too strong: {what}"
        );
    }
}

fn check(maker: Maker) {
    let (highs, ..) = worst(maker, 0..4_000, true);
    assert!(
        highs > 1e-7,
        "probe: HiGHS's arithmetic must cut a point off, not by {highs:e}"
    );
    let (most, cuts, checked, what) = worst(maker, 0..4_000, false);
    eprintln!("{maker:?}: HiGHS {highs:e}, here {most:e}; {cuts} cuts, {checked} checks");
    assert!(cuts > 500 && checked > 5_000, "{cuts} {checked}");
    assert!(most <= 1e-9, "a cut is {most:e} too strong: {what}");
}

#[test]
fn cuts_of_rows_with_large_bounds_keep_small_points() {
    check(Maker::Rows);
}

#[test]
fn mixing_cuts_with_large_bounds_keep_small_points() {
    check(Maker::Mixing);
}

#[test]
fn conflict_cuts_with_large_bounds_keep_small_points() {
    check(Maker::Proof);
}
