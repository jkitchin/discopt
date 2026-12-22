//! Single-row complemented MIR, the per-row step of the NLP-BB root-cut stage's c-MIR
//! separator (`python/discopt/_relax/cmir_cuts.py`, `_cmir_row`), in Rust (#2303).
//!
//! # Why this exists
//!
//! The Python separator evaluates every row the stage hands it, every round: the root
//! LP's rows, every cut added so far, and up to 29 aggregations. Profiled on #2303's GDP
//! (102 rounds on the in-house root LP), `_cmir_row` was ~85% of the stage, with
//! ~20,000 row evaluations of which ~0.3% yield a cut; numpy's per-call overhead on
//! these short rows dominated (a vectorised numpy rewrite was bit-identical but only
//! 1.19x faster). This is that function, translated operation for operation so that it
//! returns the **same bits** as the Python reference, which `cmir_cuts.py` keeps as
//! `_cmir_row` and the parity test checks it against.
//!
//! This is not [`super::cmir`], the aggregated c-MIR with variable-bound substitution
//! that the MILP driver separates on standard form (#2107).
//!
//! # Matching numpy bit for bit
//!
//! Elementwise IEEE operations (`+ - * /`, `floor`, round-half-even) are exact, so they
//! match by construction. Every `np.sum` in the reference is numpy's pairwise sum,
//! reproduced by [`numpy_pairwise_sum`]. The violation `gamma · y*` is also a pairwise
//! sum here, and the reference computes it as `np.sum(gamma * ystar)` for that reason:
//! `gamma @ ystar` went through BLAS `ddot`, whose summation order depends on the
//! OpenBLAS kernel. Python's `min`/`max` on floats and `math.floor`'s exceptions are
//! reproduced where they matter (see the comments at each).

/// numpy's pairwise summation of a contiguous float64 array (`np.sum`, `ndarray.sum`),
/// as in `numpy/_core/src/umath/loops_utils.h.src`: a plain loop below 8 elements, eight
/// interleaved accumulators up to 128, and a split at a multiple of 8 beyond.
///
/// The reduction starts from add's identity `+0.0`, as `np.sum` does, so a sum whose
/// terms are all `-0.0` is `+0.0` (`np.sum(np.full(10, -0.0))` is `0.0`). Adding `+0.0`
/// changes no other value, bit for bit.
pub fn numpy_pairwise_sum(a: &[f64]) -> f64 {
    0.0 + pairwise(a)
}

/// The pairwise kernel itself (`pairwise_sum_DOUBLE`), without the reduction's identity.
fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

/// `_SNAP`: a value within this of an integer is snapped to it.
pub const SNAP: f64 = 1e-9;
/// `_F0_LO`: smallest fractional part of the scaled rhs that is separated.
pub const F0_LO: f64 = 1e-4;
/// `_F0_HI`: largest fractional part of the scaled rhs that is separated.
pub const F0_HI: f64 = 1.0 - 1e-4;
/// `_VIOL`: least violation (in the complemented space) of a returned cut.
pub const VIOL: f64 = 1e-5;
/// `_NEGLIGIBLE`: rounding below this is left uncharged.
const NEGLIGIBLE: f64 = super::roundoff::NEGLIGIBLE;
/// `_MAX_COEF`: a scaling whose cut has a larger coefficient is skipped.
pub const MAX_COEF: f64 = 1e7;

/// The exception Python's `math.floor` raises on a non-finite float, which the reference
/// propagates out of `separate_cmir`: `OverflowError` for an infinity, `ValueError` for
/// NaN (and for `np.max` of an empty array, the zero-column row).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmirRowError {
    /// Python's `OverflowError`: an infinity reached `math.floor`.
    Overflow,
    /// Python's `ValueError`: NaN reached `math.floor`, or `np.max` of an empty row.
    Value,
}

/// A violated c-MIR cut `coeffs · x <= rhs` and its violation in the complemented space.
#[derive(Debug, Clone, PartialEq)]
pub struct CmirRowCut {
    /// Cut coefficients over the row's columns.
    pub coeffs: Vec<f64>,
    /// Right-hand side, including the reference's `1e-7 * (1 + |coeffs|_1)` margin.
    pub rhs: f64,
    /// Violation at `xstar` in the complemented space (selects among scalings).
    pub viol: f64,
}

/// `_snap`: `np.where(|v - rint(v)| <= SNAP, rint(v), v)`. NaN and infinities stay as
/// they are (`|v - rint(v)|` is NaN there), as in numpy.
#[inline]
fn snap(v: f64) -> f64 {
    let r = v.round_ties_even();
    if (v - r).abs() <= SNAP {
        r
    } else {
        v
    }
}

/// Python's `math.floor`, which raises where Rust's `floor` returns the non-finite input.
#[inline]
fn py_floor(v: f64) -> Result<f64, CmirRowError> {
    if v.is_nan() {
        Err(CmirRowError::Value)
    } else if v.is_infinite() {
        Err(CmirRowError::Overflow)
    } else {
        Ok(v.floor())
    }
}

/// `np.max(np.abs(g))`: NaN propagates (and then fails every comparison); an empty
/// array raises.
fn np_max_abs(g: &[f64]) -> Result<f64, CmirRowError> {
    if g.is_empty() {
        return Err(CmirRowError::Value);
    }
    let mut m = f64::NEG_INFINITY;
    for &v in g {
        let a = v.abs();
        if a.is_nan() {
            return Ok(f64::NAN);
        }
        if a > m {
            m = a;
        }
    }
    Ok(m)
}

/// Complemented MIR on one row `a · x <= b` at `xstar`: the operation-for-operation
/// translation of `cmir_cuts._cmir_row` (read its docstring for the method and its
/// soundness conditions, #2262). `lb`/`ub` may be infinite; the integer columns' bounds
/// must already be integral (`separate_cmir` rounds them). Returns `Ok(None)` when the
/// row yields no cut violated by more than [`VIOL`], and `Err` where the reference
/// raises.
pub fn cmir_row(
    a_in: &[f64],
    b: f64,
    xstar: &[f64],
    lb: &[f64],
    ub: &[f64],
    is_int: &[bool],
) -> Result<Option<CmirRowCut>, CmirRowError> {
    let n = a_in.len();
    debug_assert!(xstar.len() == n && lb.len() == n && ub.len() == n && is_int.len() == n);
    let mut b = b;
    let has_lb: Vec<bool> = lb.iter().map(|v| v.is_finite()).collect();
    let has_ub: Vec<bool> = ub.iter().map(|v| v.is_finite()).collect();
    // Snapping has a finite charge only on a column bounded on both sides.
    let boxed: Vec<bool> = (0..n).map(|j| has_lb[j] && has_ub[j]).collect();
    let snap_col = |j: usize, v: f64| if boxed[j] { snap(v) } else { v };
    let a: Vec<f64> = (0..n).map(|j| snap_col(j, a_in[j])).collect();
    let nz: Vec<bool> = a.iter().map(|&v| v.abs() > 0.0).collect();
    if (0..n).any(|j| nz[j] && !has_lb[j] && !has_ub[j]) {
        return Ok(None);
    }
    let comp: Vec<bool> = (0..n)
        .map(|j| {
            let c = if has_lb[j] && has_ub[j] {
                xstar[j] > 0.5 * (lb[j] + ub[j])
            } else {
                has_ub[j] && !has_lb[j]
            };
            c && nz[j]
        })
        .collect();
    let lbz: Vec<f64> = (0..n)
        .map(|j| if has_lb[j] { lb[j] } else { 0.0 })
        .collect();
    let ubz: Vec<f64> = (0..n)
        .map(|j| if has_ub[j] { ub[j] } else { 0.0 })
        .collect();
    let atil: Vec<f64> = (0..n).map(|j| if comp[j] { -a[j] } else { a[j] }).collect();
    let shift: Vec<f64> = (0..n)
        .map(|j| {
            if comp[j] {
                a[j] * ubz[j]
            } else if nz[j] {
                a[j] * lbz[j]
            } else {
                0.0
            }
        })
        .collect();
    // Rounding and snapping, charged to the right-hand side (see the reference).
    let reach: Vec<f64> = (0..n).map(|j| lbz[j].abs().max(ubz[j].abs())).collect();
    let snapped: Vec<f64> = (0..n).map(|j| (a[j] - a_in[j]).abs()).collect();
    let n_ops = (nz.iter().filter(|&&z| z).count() + 2) as f64;
    let dot_abs = |v: &[f64]| {
        let t: Vec<f64> = v.iter().zip(&reach).map(|(x, r)| x.abs() * r).collect();
        numpy_pairwise_sum(&t)
    };
    let slip = dot_abs(&snapped) + 4.0 * f64::EPSILON * n_ops * (b.abs() + dot_abs(&a));
    if slip > NEGLIGIBLE {
        b += slip;
    }
    let width: Vec<f64> = (0..n)
        .map(|j| if boxed[j] { ubz[j] - lbz[j] } else { 0.0 })
        .collect();
    let btil = b - numpy_pairwise_sum(&shift);
    let ystar: Vec<f64> = (0..n)
        .map(|j| {
            if comp[j] {
                ubz[j] - xstar[j]
            } else if nz[j] {
                xstar[j] - lbz[j]
            } else {
                0.0
            }
        })
        .collect();

    // `[1.0] + sorted({|atil_j| : is_int_j and |atil_j| > SNAP})`: a set, so equal
    // values once; 1.0 can appear twice (the leading 1.0 and the set's), as in Python.
    let mut set: Vec<f64> = (0..n)
        .filter(|&j| is_int[j] && atil[j].abs() > SNAP)
        .map(|j| atil[j].abs())
        .collect();
    set.sort_by(|x, y| x.partial_cmp(y).expect("no NaN passes `> SNAP`"));
    set.dedup();
    let mut deltas = Vec::with_capacity(set.len() + 1);
    deltas.push(1.0);
    deltas.extend(set);

    let mut gamma = vec![0.0f64; n];
    let mut prod = vec![0.0f64; n];
    let mut best: Option<(Vec<f64>, f64, f64)> = None;
    for &d in &deltas {
        if d < SNAP {
            continue;
        }
        let mut br = btil / d;
        for j in 0..n {
            let ratio = atil[j] / d;
            let up = snap_col(j, ratio) - ratio;
            prod[j] = if up > 0.0 { up * width[j] } else { 0.0 };
        }
        let lift = numpy_pairwise_sum(&prod);
        if lift > NEGLIGIBLE {
            br += lift;
        }
        let f0 = br - py_floor(br)?;
        if !(F0_LO..=F0_HI).contains(&f0) {
            continue;
        }
        for j in 0..n {
            let ar = snap_col(j, atil[j] / d);
            gamma[j] = if is_int[j] {
                let fl = py_floor(ar)?;
                let fj = ar - fl;
                let t = (fj - f0) / (1.0 - f0);
                // Python `max(0.0, t)`: 0.0 unless `t > 0.0` (so NaN gives 0.0).
                fl + if t > 0.0 { t } else { 0.0 }
            } else {
                // Python `min(ar, 0.0)`: `ar` unless `0.0 < ar` (so NaN stays NaN).
                (if 0.0 < ar { 0.0 } else { ar }) / (1.0 - f0)
            };
        }
        let rhs = br.floor(); // `br` is finite here: `py_floor(br)` succeeded
        if np_max_abs(&gamma)? > MAX_COEF {
            continue;
        }
        for j in 0..n {
            prod[j] = gamma[j] * ystar[j];
        }
        let viol = numpy_pairwise_sum(&prod) - rhs;
        if viol > VIOL && best.as_ref().is_none_or(|bst| viol > bst.2) {
            best = Some((gamma.clone(), rhs, viol));
        }
    }
    let Some((mut g, rhs, viol)) = best else {
        return Ok(None);
    };
    // Un-complement back to x; a zero-coefficient column contributes nothing.
    for j in 0..n {
        if !nz[j] {
            g[j] = 0.0;
        }
    }
    let cx: Vec<f64> = (0..n).map(|j| if comp[j] { -g[j] } else { g[j] }).collect();
    let cterms: Vec<f64> = (0..n)
        .map(|j| {
            if comp[j] {
                g[j] * ubz[j]
            } else if nz[j] {
                -g[j] * lbz[j]
            } else {
                0.0
            }
        })
        .collect();
    let crhs = rhs - numpy_pairwise_sum(&cterms);
    let abs_cx: Vec<f64> = cx.iter().map(|v| v.abs()).collect();
    let margin = 1e-7 * (1.0 + numpy_pairwise_sum(&abs_cx));
    Ok(Some(CmirRowCut {
        coeffs: cx,
        rhs: crhs + margin,
        viol,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_sum_small_and_blocked() {
        assert_eq!(numpy_pairwise_sum(&[]), 0.0);
        assert_eq!(numpy_pairwise_sum(&[1.0, 2.0, 3.0]), 6.0);
        // Order matters at 129+ elements: 1e16 + 1.0 repeated is not associative, and
        // the split must be at 64 (a multiple of 8 not above n/2).
        let mut v = vec![1.0; 129];
        v[0] = 1e16;
        let s = numpy_pairwise_sum(&v);
        let left = numpy_pairwise_sum(&v[..64]);
        let right = numpy_pairwise_sum(&v[64..]);
        assert_eq!(s, left + right);
    }

    #[test]
    fn an_all_negative_zero_sum_is_positive_zero_as_in_numpy() {
        // np.sum starts from +0.0: np.sum(np.full(n, -0.0)) is 0.0 for every n. Before the
        // fix the kernel's own accumulators returned -0.0 for n >= 8.
        for n in [1, 7, 8, 9, 64, 128, 129, 300] {
            let s = numpy_pairwise_sum(&vec![-0.0; n]);
            assert_eq!(s.to_bits(), 0.0f64.to_bits(), "n = {n}");
        }
        // A non-zero sum is unchanged by the +0.0 start.
        let a: Vec<f64> = (0..200).map(|i| -(i as f64) * 0.1).collect();
        assert_eq!(numpy_pairwise_sum(&a).to_bits(), pairwise(&a).to_bits());
    }

    #[test]
    fn single_integer_row_gives_the_mir_cut() {
        // x <= 0.5 with x integer in [0, 1], x* = 0.5: the MIR cut is x <= 0
        // (plus the reference's 1e-7 * (1 + |cx|) safety margin).
        let cut = cmir_row(&[1.0], 0.5, &[0.5], &[0.0], &[1.0], &[true])
            .unwrap()
            .expect("violated");
        assert_eq!(cut.coeffs, vec![1.0]);
        assert_eq!(cut.rhs, 0.0 + 1e-7 * 2.0);
        assert_eq!(cut.viol, 0.5);
    }

    #[test]
    fn unbounded_column_declines_and_non_finite_raises() {
        let inf = f64::INFINITY;
        assert_eq!(
            cmir_row(&[1.0], 0.5, &[0.5], &[-inf], &[inf], &[true]),
            Ok(None)
        );
        assert_eq!(
            cmir_row(&[1.0], inf, &[0.5], &[0.0], &[1.0], &[true]),
            Err(CmirRowError::Overflow)
        );
        assert_eq!(
            cmir_row(&[1.0], f64::NAN, &[0.5], &[0.0], &[1.0], &[true]),
            Err(CmirRowError::Value)
        );
    }
}
