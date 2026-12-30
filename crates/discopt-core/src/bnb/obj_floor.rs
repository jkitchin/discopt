//! Rigorous separable polynomial floor on the objective over a node box (#1869 (c)),
//! ported from the Python tree's `discopt/_relax/separable_poly_bound.py`.
//!
//! An open box defeats both the McCormick relaxation and plain interval arithmetic
//! on a polynomial whose terms change sign: `x^6/6 - 1.05 x^4` over `[P, inf)` is
//! `inf - inf`. The node LP over such a box is `Unbounded`, so the kernel branches
//! the node with no bound of its own, and the open child of every split stays open:
//! on `ex4_1_5` and `ex8_1_4` the kernel ran 1.4M nodes in 27 s with no bound while
//! the Python tree, which has this floor, certified both in under 300 nodes.
//!
//! The bound. The minimize-equivalent objective is `d + sum_i p_i(x_i) + sum c_ij
//! x_i x_j`; each cross term is split by `c x_i x_j >= -(|c|/2)(x_i^2 + x_j^2)`
//! (AM-GM) in Python, leaving a sum of univariate polynomials `q_i`. The floor is
//! `d + sum_i min_{x_i in [l_i, u_i]} q_i(x_i)`. Each univariate minimum is rigorous
//! with no root finding: every critical point of `q` lies inside the Cauchy radius
//! `R` of `q'`, so outside `[-R, R]` `q` is monotone and its minimum over `[l, u]` is
//! at a finite endpoint or inside `[l, u] ∩ [-R, R]`, where a best-first interval
//! bisection with outward rounding gives a guaranteed lower bound. An unbounded side
//! along which `q -> -inf` gives `-inf` (no floor).
//!
//! Soundness in kernel units: the lifted objective satisfies `c·x + off = g(x)` at
//! the lifted image of every feasible point, so `g >= L` on the box gives
//! `c·x >= L - off`, rounded down.

use crate::presolve::directed::{add_down, add_up, mul_down, mul_up, next_up, sub_down, sub_up};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Interval branch-and-bound budget per univariate minimum (leaves popped).
const UNIVARIATE_BB_STEPS: usize = 64;
/// Stop refining once the best leaf is this narrow relative to its magnitude.
const UNIVARIATE_BB_REL_WIDTH: f64 = 1e-9;
/// The Rust LP layer's infinity sentinel.
const LP_INF: f64 = 1e20;

/// `DISCOPT_BOX_FLOOR`: the tree of [`solve_spatial_tree`] begins with [`linear_floor`] as its
/// bound, so a point of that value ends the search before any LP. Default ON; `0` opts out, for
/// a comparison (performance-plan section 296).
///
/// [`solve_spatial_tree`]: crate::bnb::spatial_tree::solve_spatial_tree
fn box_floor_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_BOX_FLOOR") {
        Err(_) => true,
        Ok(v) => super::spatial_build::not_zero("DISCOPT_BOX_FLOOR", &v),
    })
}

/// What the box alone says of the objective: [`linear_floor`], or nothing with
/// `DISCOPT_BOX_FLOOR=0`.
pub(crate) fn box_floor(c: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
    match box_floor_enabled() {
        true => linear_floor(c, lo, hi),
        false => f64::NEG_INFINITY,
    }
}

/// The least value of `c·x` over the box, rounded down; `-inf` when a side it needs is open.
/// Zero for a constant objective, whose `c` is zero.
fn linear_floor(c: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
    let mut total = 0.0f64;
    for (j, &c) in c.iter().enumerate() {
        let least = match c {
            0.0 => continue,
            c if c > 0.0 && lo[j] > -LP_INF => mul_down(c, lo[j]),
            c if c < 0.0 && hi[j] < LP_INF => mul_down(c, hi[j]),
            _ => return f64::NEG_INFINITY,
        };
        total = add_down(total, least);
    }
    // NaN and the overflow to either side say nothing.
    match total.is_finite() {
        true => total,
        false => f64::NEG_INFINITY,
    }
}

/// The separable minorant `d + sum_i q_i(x_{col_i})` of the minimize-equivalent
/// objective, and the constant `off` the kernel's internal objective omits.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjFloor {
    /// Constant `d` of the minorant.
    pub constant: f64,
    /// The relaxation's objective offset: kernel internal = objective - `offset`.
    pub offset: f64,
    /// `(column, coefficients of q in increasing powers)`.
    pub terms: Vec<(usize, Vec<f64>)>,
    /// The terms that are no polynomial, as lifted columns with the range of their factor:
    /// each counts with the least of its column's box, which the node keeps.
    pub columns: Vec<(usize, Iv)>,
}

/// Lower and upper end of an interval.
type Iv = (f64, f64);

fn imul(a: Iv, b: Iv) -> Iv {
    let pairs = [(a.0, b.0), (a.0, b.1), (a.1, b.0), (a.1, b.1)];
    if pairs.iter().any(|&(x, y)| (x * y).is_nan()) {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    let lo = pairs
        .iter()
        .map(|&(x, y)| mul_down(x, y))
        .fold(f64::INFINITY, f64::min);
    let hi = pairs
        .iter()
        .map(|&(x, y)| mul_up(x, y))
        .fold(f64::NEG_INFINITY, f64::max);
    clamp_ends((lo, hi))
}

fn iadd(a: Iv, b: Iv) -> Iv {
    if (a.0 + b.0).is_nan() || (a.1 + b.1).is_nan() {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    clamp_ends((add_down(a.0, b.0), add_up(a.1, b.1)))
}

/// An overflowed end is clamped where it is produced: a lower end of `+inf` means
/// the exact value is at least `f64::MAX`, so `f64::MAX` is a valid (lower) lower
/// end, and every later directed operation on it rounds correctly. Left at `+inf`,
/// a later `add_down(+inf, c)` stays `+inf` even for `c < -2^970`, where the exact
/// sum is below `f64::MAX`, and `ObjFloor::bound` would then claim a bound the
/// arithmetic does not back. The upper end is clamped symmetrically.
fn clamp_ends(v: Iv) -> Iv {
    (v.0.min(f64::MAX), v.1.max(-f64::MAX))
}

/// Interval enclosure of `sum_k coeffs[k] x^k` (Horner, outward rounded).
fn horner(coeffs: &[f64], x: Iv) -> Iv {
    let last = coeffs[coeffs.len() - 1];
    let mut acc = (last, last);
    for &c in coeffs[..coeffs.len() - 1].iter().rev() {
        acc = iadd(imul(acc, x), (c, c));
    }
    acc
}

fn deriv(coeffs: &[f64]) -> Vec<f64> {
    let d: Vec<f64> = (1..coeffs.len()).map(|k| k as f64 * coeffs[k]).collect();
    if d.is_empty() {
        vec![0.0]
    } else {
        d
    }
}

/// Lower end of an enclosure of `q` on `[a, b]`: the better of the natural Horner
/// form and the mean-value form `q(m) + q'([a,b])([a,b] - m)`.
fn enclose(coeffs: &[f64], dcoeffs: &[f64], a: f64, b: f64) -> f64 {
    let nat = horner(coeffs, (a, b)).0;
    let m = 0.5 * (a + b);
    let qm = horner(coeffs, (m, m));
    let dq = horner(dcoeffs, (a, b));
    let mv = iadd(qm, imul(dq, (sub_down(a, m), sub_up(b, m)))).0;
    nat.max(mv)
}

#[derive(PartialEq)]
struct Leaf(f64, f64, f64);
impl Eq for Leaf {}
impl PartialOrd for Leaf {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Leaf {
    // Min-heap on the leaf lower bound (BinaryHeap is a max-heap). NaN never
    // reaches here: `enclose` returns -inf for an undefined product.
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0)
    }
}

/// Guaranteed lower bound on `q` over a FINITE `[a, b]`: best-first bisection; the
/// answer is the smallest leaf lower bound when the budget runs out.
fn interval_bb(coeffs: &[f64], dcoeffs: &[f64], a: f64, b: f64) -> f64 {
    let mut heap = BinaryHeap::new();
    heap.push(Leaf(enclose(coeffs, dcoeffs, a, b), a, b));
    for _ in 0..UNIVARIATE_BB_STEPS {
        let Leaf(lbv, x0, x1) = heap.pop().expect("heap is never empty here");
        if x1 - x0 <= UNIVARIATE_BB_REL_WIDTH * (1.0 + x0.abs() + x1.abs()) {
            heap.push(Leaf(lbv, x0, x1));
            break;
        }
        let mid = 0.5 * (x0 + x1);
        heap.push(Leaf(enclose(coeffs, dcoeffs, x0, mid), x0, mid));
        heap.push(Leaf(enclose(coeffs, dcoeffs, mid, x1), mid, x1));
    }
    heap.peek().expect("heap is never empty here").0
}

/// Rigorous lower bound on `q(x) = sum_k coeffs[k] x^k` over `[lb, ub]`.
pub fn univariate_min(coeffs: &[f64], lb: f64, ub: f64) -> f64 {
    let mut n = coeffs.len();
    while n > 1 && coeffs[n - 1] == 0.0 {
        n -= 1;
    }
    let coeffs = &coeffs[..n];
    let deg = n - 1;
    if deg == 0 {
        return coeffs[0];
    }
    let lead = coeffs[deg];
    // Asymptotics: an unbounded side along which q decreases without bound.
    if ub == f64::INFINITY && lead < 0.0 {
        return f64::NEG_INFINITY;
    }
    let odd = deg % 2 == 1;
    if lb == f64::NEG_INFINITY && ((odd && lead > 0.0) || (!odd && lead < 0.0)) {
        return f64::NEG_INFINITY;
    }
    let dcoeffs = deriv(coeffs);
    // Cauchy radius of q' (degree deg-1): every real critical point lies inside it.
    let dlead = dcoeffs[dcoeffs.len() - 1];
    let radius = if dcoeffs.len() == 1 || dlead == 0.0 {
        0.0
    } else {
        let m = dcoeffs[..dcoeffs.len() - 1]
            .iter()
            .map(|c| (c / dlead).abs())
            .fold(0.0f64, f64::max);
        next_up(1.0 + m)
    };
    let mut best = f64::INFINITY;
    let mut any = false;
    for e in [lb, ub] {
        if e.is_finite() {
            best = best.min(horner(coeffs, (e, e)).0);
            any = true;
        }
    }
    let (lo, hi) = (lb.max(-radius), ub.min(radius));
    if lo <= hi {
        best = best.min(interval_bb(coeffs, &dcoeffs, lo, hi));
        any = true;
    }
    if !any || best.is_nan() {
        return f64::NEG_INFINITY;
    }
    best
}

impl ObjFloor {
    /// Decode the flat layout `[d, off, n_terms, (col, len, c_0..c_{len-1})*]`.
    pub fn decode(flat: &[f64], n_orig: usize) -> Result<ObjFloor, String> {
        let bad = |m: &str| Err(format!("obj_floor: {m}"));
        if flat.len() < 3 {
            return bad("needs at least [d, off, n_terms]");
        }
        let (constant, offset) = (flat[0], flat[1]);
        if !constant.is_finite() || !offset.is_finite() {
            return bad("non-finite constant or offset");
        }
        let n_terms = flat[2];
        if n_terms < 0.0 || n_terms.fract() != 0.0 {
            return bad("n_terms is not a non-negative integer");
        }
        let mut terms = Vec::with_capacity(n_terms as usize);
        let mut k = 3usize;
        for _ in 0..n_terms as usize {
            if k + 2 > flat.len() {
                return bad("truncated term header");
            }
            let (col, len) = (flat[k], flat[k + 1]);
            if col < 0.0 || col.fract() != 0.0 || (col as usize) >= n_orig {
                return bad("term column is not an original column");
            }
            if len < 1.0 || len.fract() != 0.0 || k + 2 + len as usize > flat.len() {
                return bad("bad coefficient count");
            }
            let cs = flat[k + 2..k + 2 + len as usize].to_vec();
            if cs.iter().any(|c| !c.is_finite()) {
                return bad("non-finite coefficient");
            }
            terms.push((col as usize, cs));
            k += 2 + len as usize;
        }
        if k != flat.len() {
            return bad("trailing data");
        }
        Ok(ObjFloor {
            constant,
            offset,
            terms,
            columns: Vec::new(),
        })
    }

    /// Rigorous lower bound on the kernel's internal objective over the box, or
    /// `-inf` when the minorant is unbounded below there.
    pub fn bound(&self, lo: &[f64], hi: &[f64]) -> f64 {
        // The LP layer's infinity is the sentinel 1e20 (CLAUDE.md): a side at
        // or past it is open, never a finite endpoint the tail can hide behind.
        let side = |col: usize| {
            let l = if lo[col] <= -LP_INF {
                f64::NEG_INFINITY
            } else {
                lo[col]
            };
            let h = if hi[col] >= LP_INF {
                f64::INFINITY
            } else {
                hi[col]
            };
            (l, h)
        };
        let mut total = self.constant;
        // First, as they cost less: one without a lower end leaves no floor.
        for &(col, c) in &self.columns {
            let least = imul(c, side(col)).0;
            if least == f64::NEG_INFINITY {
                return least;
            }
            total = add_down(total, least).min(f64::MAX);
        }
        for (col, cs) in &self.terms {
            let (l, h) = side(*col);
            let m = univariate_min(cs, l, h);
            if m.is_nan() || m == f64::NEG_INFINITY {
                return f64::NEG_INFINITY;
            }
            // `+inf` is an outward-rounded lower end that overflowed: the term's
            // minimum over the box exceeds the largest double, so `f64::MAX` is a
            // valid lower bound for it. Reading it as `-inf` (the old `!is_finite`
            // test) threw away the bound exactly where it is decisive: bound
            // propagation leaves far-out nodes with a side like `y >= 1.3e172`, where
            // `3 y^2` overflows, and those nodes then kept their parent's bound and
            // were re-split forever (MINLPLib ex8_1_4 under a sign-symmetry break:
            // 1.2M nodes at the root bound in 20 s, against 83 nodes to `optimal`).
            total = add_down(total, m.min(f64::MAX)).min(f64::MAX);
        }
        let v = sub_down(total, self.offset);
        if v.is_nan() {
            f64::NEG_INFINITY
        } else {
            v.min(f64::MAX)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const INF: f64 = f64::INFINITY;

    /// ex4_1_5 after the AM-GM split: x: 2x^2 - 1.05x^4 + x^6/6 - x^2/2, y: y^2 - y^2/2.
    fn ex4_1_5() -> ObjFloor {
        ObjFloor {
            constant: 0.0,
            offset: 0.0,
            terms: vec![
                (0, vec![0.0, 0.0, 1.5, 0.0, -1.05, 0.0, 1.0 / 6.0]),
                (1, vec![0.0, 0.0, 0.5]),
            ],
            columns: vec![],
        }
    }

    #[test]
    fn a_linear_floor_needs_only_the_sides_it_uses() {
        let (lo, hi) = ([-1.0, 2.0, -LP_INF], [3.0, LP_INF, 0.0]);
        assert_eq!(linear_floor(&[0.0; 3], &lo, &hi), 0.0);
        assert_eq!(linear_floor(&[2.0, 3.0, -1.0], &lo, &hi), 4.0);
        assert_eq!(linear_floor(&[-2.0, 3.0, 0.0], &lo, &hi), 0.0);
        for open in [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [f64::NAN, 0.0, 0.0]] {
            assert_eq!(linear_floor(&open, &lo, &hi), -INF);
        }
        // 3 * 0.1 lies above its double, whose neighbour below is the floor.
        let v = linear_floor(&[0.1, 0.1, 0.1], &[0.1, 0.1, 0.1], &[1.0; 3]);
        assert!(v <= 0.03 && v > 0.03 - 1e-16, "{v:e}");
        assert_eq!(linear_floor(&[1e300], &[-1e10], &[0.0]), -INF);
    }

    #[test]
    fn floor_matches_python_on_open_boxes() {
        // Python separable_poly_lower_bound on the same boxes: -0.49514880,
        // 10499266.67, 1249.50485 (6 s.f. agreement suffices; both are rigorous).
        let f = ex4_1_5();
        let a = f.bound(&[-5.0, -INF], &[INF, 5.0]);
        assert!(a <= 0.0 && (a + 0.4951488).abs() < 1e-5, "{a}");
        let b = f.bound(&[20.0, -INF], &[INF, 5.0]);
        assert!((b - 10499266.666).abs() < 1.0, "{b}");
        let c = f.bound(&[-5.0, -INF], &[INF, -50.0]);
        assert!((c - 1249.5048).abs() < 1e-2, "{c}");
    }

    /// An overflowed intermediate must not survive as `+inf` past a large negative
    /// coefficient: `-1.7e308 + x^2` at `x >= 1.4e154` is exactly below
    /// `f64::MAX` for `x` near the lower end (`x^2 = 1.96e308 > MAX` overflows, the
    /// sum is about `2.6e307`), so the floor must not be `f64::MAX`.
    #[test]
    fn overflow_then_large_negative_coefficient_is_not_max() {
        let f = ObjFloor {
            constant: 0.0,
            offset: 0.0,
            terms: vec![(0, vec![-1.7e308, 0.0, 1.0])],
            columns: vec![],
        };
        let b = f.bound(&[1.4e154], &[1e20]);
        assert!(b < f64::MAX, "{b}");
        // The exact minimum is 1.4e154^2 - 1.7e308, about 2.6e307.
        assert!(b <= 2.7e307, "{b}");
        let (lo, _) = horner(&[-1.7e308, 0.0, 1.0], (1.4e154, 1.4e154));
        assert!(lo.is_finite() && lo < f64::MAX, "{lo}");
    }

    /// A term whose minimum over the box overflows is a huge bound, not no bound:
    /// `3 y^2` on `[1.3e172, open)` is above every double, so the floor is
    /// `f64::MAX`; it was `-inf`, which kept such nodes alive forever.
    #[test]
    fn overflowing_term_is_a_huge_bound_not_none() {
        let f = ex4_1_5();
        let b = f.bound(&[-1.0, 1.3e172], &[1.0, 1e20]);
        assert_eq!(b, f64::MAX, "{b}");
        // A term that is unbounded BELOW still voids the floor.
        let g = ObjFloor {
            constant: 0.0,
            offset: 0.0,
            terms: vec![(0, vec![0.0, 0.0, -1.0])],
            columns: vec![],
        };
        assert_eq!(g.bound(&[1.3e172], &[1e20]), f64::NEG_INFINITY);
        // A finite box still gives the ordinary bound.
        assert!(f.bound(&[-1.0, -1.0], &[1.0, 1.0]).is_finite());
    }

    #[test]
    fn floor_is_below_sampled_values() {
        let f = ex4_1_5();
        let (lo, hi) = ([-3.0, -2.0], [4.0, 3.0]);
        let lb = f.bound(&lo, &hi);
        let mut n = 0;
        for i in 0..=70 {
            for j in 0..=50 {
                let x = lo[0] + (hi[0] - lo[0]) * i as f64 / 70.0;
                let y = lo[1] + (hi[1] - lo[1]) * j as f64 / 50.0;
                let v = 2.0 * x * x - 1.05 * x.powi(4) + x.powi(6) / 6.0 - x * y + y * y;
                assert!(lb <= v + 1e-12, "floor {lb} above f({x},{y}) = {v}");
                n += 1;
            }
        }
        assert_eq!(n, 71 * 51);
    }

    #[test]
    fn sentinel_bound_is_read_as_open() {
        // -x^3 on [0, 1e20]: the sentinel is an open side, so there is no floor.
        let f = ObjFloor {
            constant: 0.0,
            offset: 0.0,
            terms: vec![(0, vec![0.0, 0.0, 0.0, -1.0])],
            columns: vec![],
        };
        assert_eq!(f.bound(&[0.0], &[1e20]), f64::NEG_INFINITY);
    }

    #[test]
    fn decreasing_open_side_gives_no_floor() {
        // -x^3 on [0, inf) and x^3 on (-inf, 0]: unbounded below.
        assert_eq!(
            univariate_min(&[0.0, 0.0, 0.0, -1.0], 0.0, INF),
            f64::NEG_INFINITY
        );
        assert_eq!(
            univariate_min(&[0.0, 0.0, 0.0, 1.0], -INF, 0.0),
            f64::NEG_INFINITY
        );
        // x^3 on [2, inf): monotone increasing, min at the finite end.
        assert_eq!(univariate_min(&[0.0, 0.0, 0.0, 1.0], 2.0, INF), 8.0);
    }

    #[test]
    fn offset_is_subtracted_and_decode_round_trips() {
        let flat = [1.0, 3.0, 1.0, 0.0, 3.0, 0.0, 0.0, 1.0];
        let f = ObjFloor::decode(&flat, 1).unwrap();
        assert_eq!(f.terms, vec![(0, vec![0.0, 0.0, 1.0])]);
        assert_eq!(f.bound(&[-INF], &[INF]), -2.0); // 1 + min x^2 - 3
        assert!(ObjFloor::decode(&flat, 0).is_err()); // column out of range
        assert!(ObjFloor::decode(&flat[..7], 1).is_err()); // truncated
    }
}
