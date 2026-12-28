//! Provenance: a Rust translation of HiGHS source (https://github.com/ERGO-Code/HiGHS,
//! Copyright (c) HiGHS, MIT License), modified for discopt. See `THIRD_PARTY_NOTICES.md`
//! at the repository root for the license text, and `mod.rs` for why HiGHS is ported
//! rather than linked.
//!
//! Variable-bound discovery, ported from HiGHS: the variable-upper/lower-bound
//! halves of `HighsCliqueTable::extractCliques` (model rows, run once at setup with
//! `transformRows`) and `HighsCliqueTable::extractCliquesFromCut` (each pool cut of
//! length <= 100), stored with `HighsImplications::addVUB`/`addVLB` semantics (MIR
//! strengthening for integer columns, keep the tighter bound per (column, binary),
//! the `5e6 + 10 n` cap).
//!
//! A variable bound `x <= coef * y + constant` (VUB) or `x >= coef * y + constant`
//! (VLB), `y` binary, is derived from one valid row by fixing `y` to either value and
//! bounding the rest of the row by the global box, so it is valid for every point
//! of the box satisfying that row. `HighsTransformedLp` substitutes a column by such
//! a bound when that tightens the base inequality; `untransform` substitutes it
//! back, so cut validity rests on the variable bound's validity alone.
//!
//! Not faithful in one respect, recorded: HiGHS keeps each column's bounds in a
//! hash tree whose iteration order is not reproduced here (insertion order is), so
//! `getBestVub`/`getBestVlb` can break exact ties differently.

use super::cdouble::{CDouble, ROUNDING_DROPPED};
use super::domain::{is_noise_coef, OpenNodeCounts};
use super::stdalgo::partition;
use super::transformed_lp::{highs_drops, VarBound, VbEntry};

const INF: f64 = f64::INFINITY;
const K_HIGHS_TINY: f64 = 1e-14;

/// Per column, its VUBs and VLBs in insertion order.
#[derive(Clone)]
pub struct VarBoundStore {
    vubs: Vec<Vec<(i32, VarBound)>>,
    vlbs: Vec<Vec<(i32, VarBound)>>,
    num: i64,
    max: i64,
    feastol: f64,
}

/// The global box and integrality the discovery reads.
pub struct Domain<'a> {
    /// Column lower bounds.
    pub lb: &'a [f64],
    /// Column upper bounds.
    pub ub: &'a [f64],
    /// Column integrality.
    pub is_int: &'a [bool],
}

impl Domain<'_> {
    fn is_binary(&self, c: usize) -> bool {
        self.is_int[c] && self.lb[c] == 0.0 && self.ub[c] == 1.0
    }
    fn is_fixed(&self, c: usize) -> bool {
        self.lb[c] == self.ub[c]
    }
}

/// `HighsImplications::strengthenVarBound`.
pub(crate) fn strengthen(vb: &mut VarBound, multiplier: f64) {
    if vb.coef.abs() == INF || vb.constant.abs() == INF {
        return;
    }
    const F0MIN: f64 = 0.005;
    const F0MAX: f64 = 0.995;
    let downrhs = (multiplier * vb.constant).floor();
    let f0 = multiplier * vb.constant - downrhs;
    if !(F0MIN..=F0MAX).contains(&f0) {
        return;
    }
    let downaj = (-multiplier * vb.coef + K_HIGHS_TINY).floor();
    let fj = -multiplier * vb.coef - downaj;
    vb.constant = multiplier * downrhs;
    vb.coef = -multiplier * (downaj + (fj - f0).max(0.0) / (1.0 - f0));
}

/// `coef * y + constant` as `f64`s, rounded so that it still bounds the column at `y = 0` and
/// at `y = 1`: up for a VUB (`upper`), down for a VLB, and nearest, as HiGHS does, where that
/// is off by no more than [`ROUNDING_DROPPED`]. `x <= (3.3 - 1e9) y + 1e9` is `x <= 3.3` at
/// `y = 1`, and the coefficient's nearest `f64` can miss that by `6e-8`.
fn outward(coef: CDouble, constant: CDouble, upper: bool) -> (f64, f64) {
    let (mut c0, mut c1) = (constant.to_f64(), coef.to_f64());
    if highs_drops() {
        return (c1, c0);
    }
    let short = |exact: CDouble, have: CDouble| {
        let d = (exact - have).to_f64();
        (if upper { d } else { -d }) > ROUNDING_DROPPED
    };
    let step = |v: f64| if upper { v.next_up() } else { v.next_down() };
    if short(constant, CDouble::new(c0)) {
        c0 = step(c0);
    }
    if short(coef + constant, CDouble::new(c0) + c1) {
        c1 = step(c1);
    }
    (c1, c0)
}

/// `a / v`, with HiGHS's rounding of `a` only for the replays.
fn quotient(a: CDouble, v: f64) -> CDouble {
    if highs_drops() {
        CDouble::new(a.to_f64() / v)
    } else {
        a / v
    }
}

impl VarBoundStore {
    /// An empty store for `ncols` columns (`maxVarBounds = 5e6 + 10 ncols`).
    pub fn new(ncols: usize, feastol: f64) -> Self {
        VarBoundStore {
            vubs: vec![Vec::new(); ncols],
            vlbs: vec![Vec::new(); ncols],
            num: 0,
            max: 5_000_000 + 10 * ncols as i64,
            feastol,
        }
    }
    /// Stored bounds.
    pub fn len(&self) -> i64 {
        self.num
    }
    /// Whether no bound is stored.
    pub fn is_empty(&self) -> bool {
        self.num == 0
    }
    fn too_many(&self) -> bool {
        self.num >= self.max
    }
    /// A column's VUBs as `getBestVub` reads them (node counts 0 at the root).
    pub fn vubs(&self, col: i32) -> Vec<VbEntry> {
        self.vubs[col as usize]
            .iter()
            .map(|&(c, vb)| VbEntry {
                col: c,
                vb,
                nodes_down: 0,
                nodes_up: 0,
            })
            .collect()
    }
    /// [`Self::vubs`] with each binary's open-node counts (`numNodesDown/Up`, which
    /// `getBestVub` reads at the call); `None` is an empty node queue.
    pub fn vubs_in(&self, col: i32, open: Option<&dyn OpenNodeCounts>) -> Vec<VbEntry> {
        with_counts(self.vubs(col), open)
    }
    /// [`Self::vlbs`] with each binary's open-node counts (`getBestVlb`).
    pub fn vlbs_in(&self, col: i32, open: Option<&dyn OpenNodeCounts>) -> Vec<VbEntry> {
        with_counts(self.vlbs(col), open)
    }
    /// A column's VLBs.
    pub fn vlbs(&self, col: i32) -> Vec<VbEntry> {
        self.vlbs[col as usize]
            .iter()
            .map(|&(c, vb)| VbEntry {
                col: c,
                vb,
                nodes_down: 0,
                nodes_up: 0,
            })
            .collect()
    }

    /// `addVUB(col, vubcol, coef, constant)`.
    pub fn add_vub(&mut self, d: &Domain, col: usize, vubcol: i32, coef: f64, constant: f64) {
        if self.too_many() || (coef.abs() == INF && constant.abs() == INF) {
            return;
        }
        let mut vb = VarBound { coef, constant };
        if d.is_int[col] {
            strengthen(&mut vb, 1.0);
            if vb.coef == 0.0 {
                return;
            }
        }
        let min_bound = vb.min_value();
        if min_bound >= d.ub[col] - self.feastol {
            return;
        }
        let list = &mut self.vubs[col];
        match list.iter_mut().find(|(c, _)| *c == vubcol) {
            Some((_, cur)) => {
                if min_bound < cur.min_value() - self.feastol {
                    *cur = vb;
                }
            }
            None => {
                list.push((vubcol, vb));
                self.num += 1;
            }
        }
    }

    /// `addVLB(col, vlbcol, coef, constant)`.
    pub fn add_vlb(&mut self, d: &Domain, col: usize, vlbcol: i32, coef: f64, constant: f64) {
        if self.too_many() || (coef.abs() == INF && constant.abs() == INF) {
            return;
        }
        let mut vb = VarBound { coef, constant };
        if d.is_int[col] {
            strengthen(&mut vb, -1.0);
            if vb.coef == 0.0 {
                return;
            }
        }
        let max_bound = vb.max_value();
        if max_bound <= d.lb[col] + self.feastol {
            return;
        }
        let list = &mut self.vlbs[col];
        match list.iter_mut().find(|(c, _)| *c == vlbcol) {
            Some((_, cur)) => {
                if max_bound > cur.max_value() + self.feastol {
                    *cur = vb;
                }
            }
            None => {
                list.push((vlbcol, vb));
                self.num += 1;
            }
        }
    }

    /// The variable-bound half of `HighsCliqueTable::extractCliques` on one row
    /// `sum vals x <= rhs` already complemented to positive coefficients
    /// (`complementation[k] = -1` where `x` was replaced by `ub - x`, `+1` where
    /// shifted by `lb`), `rhs` adjusted accordingly.
    pub(crate) fn extract_from_complemented(
        &mut self,
        d: &Domain,
        inds: &[i32],
        vals: &[f64],
        complementation: &[i8],
        rhs: CDouble,
    ) {
        let feastol = self.feastol;
        let mut perm: Vec<usize> = (0..inds.len()).collect();
        let nbin = partition(&mut perm, |&p| d.is_binary(inds[p] as usize));
        let ntotal = perm.len();
        if nbin >= ntotal {
            return;
        }
        for i in 0..nbin {
            let bincol = inds[perm[i]];
            let impliedub = rhs - vals[perm[i]];
            if self.too_many() {
                break;
            }
            for j in nbin..ntotal {
                let col = inds[perm[j]] as usize;
                // Not through a noise coefficient (`is_noise_coef`): dividing the
                // round-off of `impliedub` by it implies a bound arbitrarily far inside
                // the true one (#2362 sweep).
                if d.is_fixed(col) || is_noise_coef(vals[perm[j]]) {
                    continue;
                }
                let colub = CDouble::new(d.ub[col]) - d.lb[col];
                let mut implcolub = impliedub / vals[perm[j]];
                if d.is_int[col] {
                    implcolub = CDouble::new((implcolub.to_f64() + feastol).floor());
                }
                if implcolub < colub - feastol {
                    let (coef, mut constant) = if complementation[perm[i]] == -1 {
                        (colub - implcolub, implcolub)
                    } else {
                        (implcolub - colub, colub)
                    };
                    if complementation[perm[j]] == -1 {
                        constant -= d.ub[col];
                        let (coef, constant) = outward(-coef, -constant, false);
                        self.add_vlb(d, col, bincol, coef, constant);
                    } else {
                        constant += d.lb[col];
                        let (coef, constant) = outward(coef, constant, true);
                        self.add_vub(d, col, bincol, coef, constant);
                    }
                }
            }
        }
    }

    /// `extractCliques(mipsolver, transformRows = true)`'s per-row `checkRow` for
    /// a model row `lo <= sum vals x <= up` (both directions).
    pub fn extract_from_model_row(
        &mut self,
        d: &Domain,
        inds: &[i32],
        vals: &[f64],
        lo: f64,
        up: f64,
        epsilon: f64,
    ) {
        for (bound, direction) in [(up, 1.0f64), (lo, -1.0f64)] {
            if direction * bound == INF {
                continue;
            }
            let mut rhs = CDouble::new(direction * bound);
            let (mut ci, mut cv, mut cc) = (Vec::new(), Vec::new(), Vec::new());
            let mut freevar = false;
            let mut nbin = 0usize;
            for (&col, &v0) in inds.iter().zip(vals) {
                let c = col as usize;
                let val = direction * v0;
                if val.abs() < epsilon {
                    continue;
                }
                if d.is_binary(c) {
                    nbin += 1;
                }
                if val < 0.0 {
                    if d.ub[c] == INF {
                        freevar = true;
                        break;
                    }
                    cv.push(-val);
                    ci.push(col);
                    cc.push(-1i8);
                    rhs -= CDouble::prod(val, d.ub[c]);
                } else {
                    if d.lb[c] == -INF {
                        freevar = true;
                        break;
                    }
                    cv.push(val);
                    ci.push(col);
                    cc.push(1i8);
                    rhs -= CDouble::prod(val, d.lb[c]);
                }
            }
            if !freevar && nbin != 0 {
                self.extract_from_complemented(d, &ci, &cv, &cc, rhs);
            }
        }
    }

    /// The variable-bound half of `extractCliquesFromCut` for a cut `sum vals x <= rhs`.
    pub fn extract_from_cut(&mut self, d: &Domain, inds: &[i32], vals: &[f64], rhs: f64) {
        let feastol = self.feastol;
        let mut minact = CDouble::new(0.0);
        let mut nbin = 0usize;
        for (&col, &v) in inds.iter().zip(vals) {
            let c = col as usize;
            if d.is_binary(c) {
                nbin += 1;
            }
            if v > 0.0 {
                if d.lb[c] == -INF {
                    return;
                }
                minact += CDouble::prod(v, d.lb[c]);
            } else {
                if d.ub[c] == INF {
                    return;
                }
                minact += CDouble::prod(v, d.ub[c]);
            }
        }
        if rhs - minact < 0.0 {
            minact = CDouble::new(rhs);
        }
        if nbin <= 1 {
            return;
        }
        let len = inds.len();
        let mut perm: Vec<usize> = (0..len).collect();
        let nbin = partition(&mut perm, |&p| d.is_binary(inds[p] as usize));
        if nbin >= len {
            return;
        }
        for i in 0..nbin {
            let bincol = inds[perm[i]];
            let implied_activity = CDouble::new(rhs) - minact - vals[perm[i]].abs();
            for j in nbin..len {
                let col = inds[perm[j]] as usize;
                let vj = vals[perm[j]];
                // As in `extract_from_complemented`: no vbound through a noise
                // coefficient (#2362 sweep).
                if d.is_fixed(col) || is_noise_coef(vj) {
                    continue;
                }
                if vj > 0.0 {
                    let own = CDouble::prod(vj, d.lb[col]);
                    let mut implcolub = quotient(implied_activity + own, vj);
                    if d.is_int[col] {
                        implcolub = CDouble::new((implcolub.to_f64() + feastol).floor());
                    }
                    if implcolub < d.ub[col] - feastol {
                        let (at0, at1) = if vals[perm[i]] < 0.0 {
                            (implcolub, CDouble::new(d.ub[col]))
                        } else {
                            if d.ub[col] == INF {
                                continue;
                            }
                            (CDouble::new(d.ub[col]), implcolub)
                        };
                        let (coef, constant) = outward(at1 - at0, at0, true);
                        self.add_vub(d, col, bincol, coef, constant);
                    }
                } else {
                    let own = CDouble::prod(vj, d.ub[col]);
                    let mut implcollb = quotient(implied_activity + own, vj);
                    if d.is_int[col] {
                        implcollb = CDouble::new((implcollb.to_f64() - feastol).ceil());
                    }
                    if implcollb > d.lb[col] + feastol {
                        let (at0, at1) = if vals[perm[i]] < 0.0 {
                            (implcollb, CDouble::new(d.lb[col]))
                        } else {
                            if d.lb[col] == -INF {
                                continue;
                            }
                            (CDouble::new(d.lb[col]), implcollb)
                        };
                        let (coef, constant) = outward(at1 - at0, at0, false);
                        self.add_vlb(d, col, bincol, coef, constant);
                    }
                }
            }
        }
    }
}

/// Fill each entry's `nodes_down`/`nodes_up` from the node queue.
fn with_counts(mut v: Vec<VbEntry>, open: Option<&dyn OpenNodeCounts>) -> Vec<VbEntry> {
    if let Some(q) = open {
        for e in &mut v {
            e.nodes_down = q.num_nodes_down(e.col as usize);
            e.nodes_up = q.num_nodes_up(e.col as usize);
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #2362 sweep. `y + a x <= 1 - 1e-12` (y binary, x in [0, 10]) is satisfied within
    /// tolerance by y = 1 and any x; the `-1e-12` is presolve round-off. Through a noise
    /// `a` the extractor divided it by `a` and recorded `y = 1 => x <= -1e5`, a vbound
    /// that cuts off every such point. A real coefficient (the control) still derives one.
    #[test]
    fn no_variable_bound_through_a_noise_coefficient() {
        // A second binary (y1, coefficient 1) because the cut extractor needs two.
        let lb = [0.0, 0.0, 0.0];
        let ub = [1.0, 1.0, 10.0];
        let is_int = [true, true, false];
        let d = Domain {
            lb: &lb,
            ub: &ub,
            is_int: &is_int,
        };
        let inds = [0i32, 1, 2];
        let mut checked = 0;
        for (a, want) in [
            (1e-17, false),
            (-5.55e-17, false),
            (1e-10, false),
            (1e-3, true),
        ] {
            for cut in [false, true] {
                let mut store = VarBoundStore::new(3, 1e-6);
                let up = if a > 0.0 {
                    1.0 - 1e-12
                } else {
                    1.0 - 1e-12 + 10.0 * a
                };
                let up = if want { 0.5 } else { up };
                if cut {
                    store.extract_from_cut(&d, &inds, &[1.0, 1.0, a], up);
                } else {
                    store.extract_from_model_row(&d, &inds, &[1.0, 1.0, a], -INF, up, 1e-9);
                }
                assert_eq!(
                    store.len() > 0,
                    want,
                    "a={a} cut={cut}: {} vbounds",
                    store.len()
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 8);
    }

    /// The furthest any variable bound of random rows `a0 y0 + a1 y1 + a x <= up` lies inside
    /// the row's own bound on `x`, with `y0` at 0 or 1, `y1` where it helps most and `x` in a
    /// box with ends up to 4e9; and the bounds checked.
    fn furthest_inside(highs: bool) -> (f64, usize) {
        super::super::transformed_lp::HIGHS_DROPS.with(|c| c.set(highs));
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut int = |lo: i64, hi: i64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (lo + (state % (hi - lo + 1) as u64) as i64) as f64
        };
        let (mut worst, mut checked) = (0.0f64, 0usize);
        for k in 0..20_000 {
            let far = int(1_000_000, 4_000_000_000);
            let (lb, ub) = if k % 2 == 0 { (0.0, far) } else { (-far, 40.0) };
            let (lb, ub) = ([0.0, 0.0, lb], [1.0, 1.0, ub]);
            let is_int = [true, true, false];
            let d = Domain {
                lb: &lb,
                ub: &ub,
                is_int: &is_int,
            };
            let mut nz = |hi: i64| int(1, hi) * if int(0, 1) == 0.0 { 1.0 } else { -1.0 };
            let a = nz(40) / 7.0;
            // The first makes `x`'s large end the row's own at one value of `y0`.
            let a0 = if k % 3 == 0 { nz(9) } else { nz(40) * 2.5e7 };
            let vals = [a0, nz(9) / 3.0, a];
            let up = int(-90, 90) / 7.0 + if k % 5 == 0 { a * far } else { 0.0 };
            let mut store = VarBoundStore::new(3, 1e-6);
            if k % 4 < 2 {
                store.extract_from_cut(&d, &[0, 1, 2], &vals, up);
            } else {
                store.extract_from_model_row(&d, &[0, 1, 2], &vals, -INF, up, 1e-9);
            }
            for e in store.vubs(2).into_iter().chain(store.vlbs(2)) {
                for y in [0.0, 1.0] {
                    let side = CDouble::new(up)
                        - vals[e.col as usize] * y
                        - vals[1 - e.col as usize].min(0.0);
                    let row = side / a;
                    let bound = CDouble::new(e.vb.coef) * y + e.vb.constant;
                    let inside = if a > 0.0 {
                        (if row > ub[2] {
                            CDouble::new(ub[2])
                        } else {
                            row
                        }) - bound
                    } else {
                        bound
                            - if row < lb[2] {
                                CDouble::new(lb[2])
                            } else {
                                row
                            }
                    };
                    worst = worst.max(inside.to_f64());
                    checked += 1;
                }
            }
        }
        super::super::transformed_lp::HIGHS_DROPS.with(|c| c.set(false));
        (worst, checked)
    }

    /// `x <= (3.3 - 1e9) y + 1e9`: the rounding of the large end stays at `y = 1`, where `x`
    /// is small.
    #[test]
    fn a_large_end_does_not_round_a_variable_bound_inward() {
        let ((highs, _), (ours, checked)) = (furthest_inside(true), furthest_inside(false));
        eprintln!("HiGHS {highs:e}, here {ours:e} over {checked} checks");
        assert!(checked > 5_000, "{checked}");
        assert!(
            highs > 1e-8,
            "probe: HiGHS's arithmetic is off by {highs:e} only"
        );
        assert!(ours <= 1e-9, "a variable bound is {ours:e} inside its row");
    }

    /// Every derived bound must hold at every integer point of a small box that
    /// satisfies the source row (CLAUDE.md §5 feasible-point sampling, exhaustive).
    #[test]
    fn derived_variable_bounds_hold_at_every_feasible_point() {
        // x0 binary, x1 integer in [0, 7], x2 continuous in [0, 5] (sampled on a grid).
        let lb = [0.0, 0.0, 0.0];
        let ub = [1.0, 7.0, 5.0];
        let is_int = [true, true, false];
        let d = Domain {
            lb: &lb,
            ub: &ub,
            is_int: &is_int,
        };
        let rows: Vec<(Vec<f64>, f64, f64)> = vec![
            (vec![4.0, 1.0, 0.0], -INF, 7.0),  // x1 <= 7 - 4 y
            (vec![-3.0, 1.0, 1.0], -INF, 2.5), // x1 + x2 <= 2.5 + 3 y
            (vec![2.0, -1.0, 0.0], -INF, 0.0), // x1 >= 2 y
            (vec![5.0, 0.0, 1.0], 1.0, 6.0),   // 1 <= 5 y + x2 <= 6
        ];
        let mut store = VarBoundStore::new(3, 1e-6);
        let inds = [0i32, 1, 2];
        for (vals, lo, up) in &rows {
            store.extract_from_model_row(&d, &inds, vals, *lo, *up, 1e-9);
            store.extract_from_cut(&d, &inds, vals, *up);
        }
        assert!(store.len() >= 4, "derived only {}", store.len());
        let mut checks = 0usize;
        for y in [0.0, 1.0] {
            for x1 in 0..=7 {
                for k in 0..=50 {
                    let x = [y, x1 as f64, 0.1 * k as f64];
                    let feasible = rows.iter().all(|(v, lo, up)| {
                        let a: f64 = v.iter().zip(&x).map(|(p, q)| p * q).sum();
                        a >= lo - 1e-9 && a <= up + 1e-9
                    });
                    if !feasible {
                        continue;
                    }
                    for col in 1..3 {
                        for e in store.vubs(col) {
                            checks += 1;
                            let bound = e.vb.coef * x[e.col as usize] + e.vb.constant;
                            assert!(
                                x[col as usize] <= bound + 1e-9,
                                "VUB x{col} <= {:?} cut off {x:?}",
                                e.vb
                            );
                        }
                        for e in store.vlbs(col) {
                            checks += 1;
                            let bound = e.vb.coef * x[e.col as usize] + e.vb.constant;
                            assert!(
                                x[col as usize] >= bound - 1e-9,
                                "VLB x{col} >= {:?} cut off {x:?}",
                                e.vb
                            );
                        }
                    }
                }
            }
        }
        assert!(checks > 100, "only {checks} checks");
    }
}
