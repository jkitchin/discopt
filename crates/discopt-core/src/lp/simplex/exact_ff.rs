//! #2720: a fraction-free form of the exact Farkas check's sparse elimination
//! ([`super::farkas_exact`]'s `solve_rect_q`), giving the same solution without a gcd
//! on every rational operation.
//!
//! **The cost it removes.** The exact check solves `A_{R,S}ᵀ dy = rhs` over
//! [`BigRational`], and every rational add or multiply reduces its result by a gcd,
//! which `num-integer` computes by Stein's algorithm: 3.2 us for two 224-bit integers,
//! 0.85 us even at 64 bits, against 0.16 us for a 224-bit multiply and exact division
//! (measured, Linux). On the captured MIPcc27 `misc05inf` IIS probe (301 x 136, 65 free
//! columns per probe; `python/tests/data/iis_2225/misc05inf_exact_farkas_probe.npz`,
//! Linux, `5830123`) the exact check was 6.4 s of an 8.2 s search, 3.8 s of it in this
//! elimination, and a `py-spy --native` sample put about 55% of the run in `num_bigint`
//! gcd, shift and subtract.
//!
//! **What this does.** The unknowns become `z = Q x`, `Q` the least common multiple of
//! the right-hand sides' denominators, and each equation is multiplied by the power of
//! two that makes its coefficients integers, so the system is all integers. Eliminating
//! unknown `v` from equation `r` with pivot equation `k` is `N_r <- p N_r - c N_k`
//! (`p = N_k[v]`, `c = N_r[v]`): integer multiplies and subtractions. The row is then
//! divided by its content (the gcd of its entries), found with word-sized arithmetic
//! whenever the smallest entry's odd part fits a word ([`content`]). Back-substitution
//! is over [`BigRational`], one operation per stored entry of the triangular system.
//!
//! **Why it returns the same solution.** Each row is the reference's rational row times
//! a nonzero scalar `d` (kept with it), so the two have the same nonzero pattern (an
//! entry is zero exactly when its rational value is), the same "fewest nonzeros, then
//! lowest index" pivot sequence and the same `0 = c != 0` inconsistencies.
//! Back-substitution divides the scalar out, so every unknown gets the same exact value
//! and the never pivoted ones stay 0.
//!
//! **The work caps.** The reference refuses a system once its bit-operation estimate
//! passes `MAX_WORK` (one solve) or `MAX_TOTAL_WORK` (one certificate), counted from the
//! bit lengths of its *reduced* rationals, which this form never builds. It charges an
//! upper bound on each of those terms instead (a reference entry is `N / d`, whose
//! reduced form has at most `bits(N) + bits(d)` bits), so while the bound stays under
//! the cap the reference's count did too, and the outcomes agree. Once the bound passes
//! a cap the answer is [`FfSolve::OverCap`] and the caller redoes the whole certificate
//! the reference way. The bound is never charged to [`crate::work`]: the caller takes
//! this route only when no work sink is installed, where [`crate::work::add`] is a
//! no-op.
//!
//! **Measured alternative, rejected: Bareiss.** Exact division by the previous pivot
//! (with rows that skip a step kept lazily scaled) needs no gcd at all, but its entries
//! are minors, which carry every common factor a content division strips: on the same
//! probe its largest pivot per solve had a median of ~2,000 bits, and the probe's exact
//! solves took 1.2 s against 1.0 s for this form (two runs each).

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet};

use super::sparse::SparseCols;

/// The outcome of [`solve_rect_ff`].
#[derive(Debug)]
pub(super) enum FfSolve {
    /// The reference's solution, value for value.
    Solved(BTreeMap<usize, BigRational>),
    /// An equation reduced to `0 = c != 0`: the reference returns `None` too.
    Inconsistent,
    /// The work bound passed a cap; the reference may or may not have refused.
    OverCap,
    /// The check's deadline passed (`farkas_exact::deadline_passed`).
    Expired,
}

/// One equation of the scaled system, `Σ a[t].1 z_{a[t].0} = r` (sorted by unknown, no
/// zeros), equal to the reference's rational row times `d` (`d != 0`).
#[derive(Default)]
struct Eq {
    a: Vec<(usize, BigInt)>,
    r: BigInt,
    d: BigInt,
}

/// A finite nonzero float as `(odd mantissa, exponent)`, exactly.
fn split(v: f64) -> (BigInt, i64) {
    let raw = v.to_bits();
    let exp = ((raw >> 52) & 0x7ff) as i64;
    let frac = raw & ((1u64 << 52) - 1);
    let (mut mant, mut e) = if exp == 0 {
        (frac, -1074)
    } else {
        (frac | (1u64 << 52), exp - 1075)
    };
    let tz = mant.trailing_zeros();
    mant >>= tz;
    e += i64::from(tz);
    let m = BigInt::from(mant);
    (if raw >> 63 == 1 { -m } else { m }, e)
}

/// Column `j`'s entries as `(unknown, odd mantissa, exponent)`, read the way the
/// reference reads them (a later duplicate row index overwrites an earlier one, zeros
/// are skipped).
fn parts(cols: &SparseCols, j: usize) -> Vec<(usize, BigInt, i64)> {
    let (rows, vals) = cols.col(j);
    let mut m: BTreeMap<usize, f64> = BTreeMap::new();
    for (k, &i) in rows.iter().enumerate() {
        if vals[k] != 0.0 {
            m.insert(i, vals[k]);
        }
    }
    m.into_iter()
        .map(|(i, v)| {
            let (mm, e) = split(v);
            (i, mm, e)
        })
        .collect()
}

/// The power of two `2^s_r` that makes every coefficient of an equation an integer.
///
/// Measured alternative, rejected (on the Bareiss prototype, see the module docs):
/// scaling unknowns instead (`2^u_i` per row of `A`) when that totals fewer powers. On
/// the `misc05inf` probe its seven `0.8 = m 2^-52` entries sit on one unknown, so that
/// total is ~52 bits against ~7 x 52, yet the basis solves took 1.97 s against 1.03 s
/// (two interleaved runs each): that unknown is in most bases and its factor entered
/// every later pivot, while the seven equations holding `0.8` are rarely basic. With
/// content division a row's common power of two is stripped anyway.
fn eq_shift(row: &[(usize, BigInt, i64)]) -> u64 {
    row.iter()
        .map(|t| t.2.min(0).unsigned_abs())
        .max()
        .unwrap_or(0)
}

/// `gcd(a, b)` of machine words (binary).
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let k = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << k;
        }
    }
}

/// `|v| mod w`, by Horner over the 64-bit digits (no allocation).
fn mod_word(v: &BigInt, w: u64) -> u64 {
    v.magnitude().iter_u64_digits().rev().fold(0u64, |r, d| {
        (((u128::from(r)) << 64 | u128::from(d)) % u128::from(w)) as u64
    })
}

/// The gcd of the nonzero `vals` (at least one), positive.
///
/// `num-integer`'s gcd is Stein's algorithm, which walks every bit of the larger
/// operand even when the other is small: 0.85 us for two 64-bit integers and 3.2 us at
/// 224 bits (measured, Linux). Here the power of two is the least trailing-zero count,
/// and the odd part starts from the shortest value's: when that fits a word (the usual
/// case: a primitive row's content is small), every other value is reduced modulo it
/// by one word-sized division and the gcd is taken on words. Otherwise each value is
/// reduced modulo the running gcd before Stein's algorithm sees it.
fn content<'a>(vals: impl Iterator<Item = &'a BigInt> + Clone) -> BigInt {
    let tz = vals
        .clone()
        .filter_map(|v| v.trailing_zeros())
        .min()
        .unwrap_or(0);
    let start = vals
        .clone()
        .filter(|v| !v.is_zero())
        .min_by_key(|v| v.bits())
        .expect("a nonzero value");
    let mut g: BigUint = start.magnitude() >> tz;
    g >>= g.trailing_zeros().unwrap_or(0);
    if let Some(mut w) = g.to_u64() {
        // `w` is odd: the power of two of each value does not change gcd(w, v).
        for v in vals {
            if w == 1 {
                break;
            }
            if v.is_zero() {
                continue;
            }
            w = gcd_u64(w, mod_word(v, w));
        }
        return BigInt::from(w) << tz;
    }
    for v in vals {
        if g.is_one() {
            break;
        }
        if v.is_zero() {
            continue;
        }
        let r = v.magnitude() % &g;
        g = g.gcd(&r);
    }
    BigInt::from(g) << tz
}

/// Divide the equation by the gcd of all its integers (it stays the same equation).
fn normalize(eq: &mut Eq) {
    let g = content(
        eq.a.iter()
            .map(|t| &t.1)
            .chain(std::iter::once(&eq.r))
            .chain(std::iter::once(&eq.d)),
    );
    if g.is_one() {
        return;
    }
    for (_, v) in &mut eq.a {
        *v /= &g;
    }
    eq.r /= &g;
    eq.d /= &g;
}

/// `x - y·q` for a rational `x` kept unreduced as `(num, den)`, `y` an integer.
fn sub_mul(num: &mut BigInt, den: &mut BigInt, y: &BigInt, q: &BigRational) {
    if q.denom() == &*den {
        *num -= y * q.numer();
    } else {
        *num = &*num * q.denom() - y * q.numer() * &*den;
        *den *= q.denom();
    }
}

/// [`super::farkas_exact`]'s `solve_rect_q`, fraction-free (see the module docs).
/// `spent` carries an upper bound on the reference's running total.
pub(super) fn solve_rect_ff(
    cols: &SparseCols,
    cols_s: &[usize],
    rhs: &[BigRational],
    spent: &mut u64,
    max_work: u64,
    max_total_work: u64,
) -> FfSolve {
    let _t = crate::profile::Timer::new(crate::profile::Phase::FarkasExactSolve);
    // `Q`: the least common multiple of the right-hand sides' denominators (a
    // corrected ray's reduced costs share most of theirs, so this is mostly a
    // divisibility test). The unknowns become `z = Q x`, so every right-hand side is an
    // integer without scaling its equation by its own denominator.
    let mut q = BigInt::one();
    for v in rhs {
        let d = v.denom();
        if !v.is_zero() && !d.is_one() && !q.is_multiple_of(d) {
            q = q.lcm(d);
        }
    }
    let qbits = q.bits();
    // Each equation times `2^s_r`: integer coefficients `N_ri = a_ri 2^s_r`, right-hand
    // side `2^s_r Q rhs_r`, `d = 2^s_r`.
    let mut eqs: Vec<Eq> = cols_s
        .iter()
        .zip(rhs)
        .map(|(&j, v)| {
            let row = parts(cols, j);
            let s = eq_shift(&row);
            let a = row
                .into_iter()
                .map(|(i, mm, e)| (i, mm << (e + s as i64) as u64))
                .collect();
            let r = if v.is_zero() {
                BigInt::zero()
            } else {
                (v.numer() * (&q / v.denom())) << s
            };
            Eq {
                a,
                r,
                d: BigInt::one() << s,
            }
        })
        .collect();
    let mut work = 0u64;
    let mut pivots: Vec<(usize, usize)> = Vec::new();
    let mut done = vec![false; eqs.len()];
    // The reference picks the unfinished equation with the fewest nonzeros (lowest
    // index on a tie) and scans every equation for the pivot unknown. The same
    // choices, indexed: `queue` ordered by `(nonzeros, index)`, and `occ[i]` the
    // equations that may hold unknown `i` (a superset, checked on use).
    let mut queue: BTreeSet<(usize, usize)> = eqs
        .iter()
        .enumerate()
        .map(|(k, e)| (e.a.len(), k))
        .collect();
    let n_unk = eqs
        .iter()
        .filter_map(|e| e.a.last().map(|t| t.0 + 1))
        .max()
        .unwrap_or(0);
    let mut occ: Vec<Vec<usize>> = vec![Vec::new(); n_unk];
    for (k, e) in eqs.iter().enumerate() {
        for (i, _) in &e.a {
            occ[*i].push(k);
        }
    }
    while let Some((_, k)) = queue.pop_first() {
        if super::farkas_exact::deadline_passed() {
            return FfSolve::Expired;
        }
        done[k] = true;
        if eqs[k].a.is_empty() {
            if !eqs[k].r.is_zero() {
                return FfSolve::Inconsistent;
            }
            continue;
        }
        let prow = std::mem::take(&mut eqs[k]);
        let (var, p) = (prow.a[0].0, &prow.a[0].1);
        // The reference's pivot row is N_k / d_k, its right-hand side r_k / (d_k Q):
        // bound the bits of each reduced entry, and so the reference's `row_bits`.
        let dk = prow.d.bits();
        let row_ub = prow.a.iter().map(|(_, v)| v.bits() + dk).max().unwrap_or(1)
            + prow.r.bits()
            + dk
            + qbits;
        let len = prow.a.len() as u64;
        let mut targets = std::mem::take(&mut occ[var]);
        targets.sort_unstable();
        targets.dedup();
        for r in targets {
            if r == k || done[r] {
                continue;
            }
            let eq = &mut eqs[r];
            let Ok(pos) = eq.a.binary_search_by_key(&var, |e| e.0) else {
                continue;
            };
            if super::farkas_exact::deadline_passed() {
                return FfSolve::Expired;
            }
            let before = eq.a.len();
            let (_, c) = eq.a.remove(pos);
            // The reference's `f = (c / d_r) / (p / d_k)`.
            let f_ub = c.bits() + dk + eq.d.bits() + p.bits();
            let step = (len + 1) * (f_ub + row_ub);
            work = work.saturating_add(step);
            *spent = spent.saturating_add(step);
            if work > max_work || *spent > max_total_work {
                return FfSolve::OverCap;
            }
            for (i, _) in &prow.a[1..] {
                occ[*i].push(r);
            }
            // eq <- p eq - c prow (without `var`), d <- p d.
            let old = std::mem::take(&mut eq.a);
            let mut out = Vec::with_capacity(old.len() + prow.a.len());
            let (mut x, mut y) = (old.into_iter().peekable(), prow.a[1..].iter().peekable());
            loop {
                let (i, nv) = match (x.peek(), y.peek()) {
                    (None, None) => break,
                    (Some(a), Some(b)) if a.0 == b.0 => {
                        let (i, v) = x.next().unwrap();
                        let (_, w) = y.next().unwrap();
                        (i, v * p - &c * w)
                    }
                    (Some(a), Some(b)) if a.0 < b.0 => {
                        let (i, v) = x.next().unwrap();
                        (i, v * p)
                    }
                    (Some(_), None) => {
                        let (i, v) = x.next().unwrap();
                        (i, v * p)
                    }
                    _ => {
                        let (i, w) = y.next().unwrap();
                        (*i, -(&c * w))
                    }
                };
                if !nv.is_zero() {
                    out.push((i, nv));
                }
            }
            eq.a = out;
            eq.r = &eq.r * p - &c * &prow.r;
            eq.d *= p;
            normalize(eq);
            queue.remove(&(before, r));
            queue.insert((eq.a.len(), r));
        }
        eqs[k] = prow;
        pivots.push((k, var));
    }
    // Back-substitute in reverse pivot order; unknowns never pivoted stay 0. Each pivot
    // row is the reference's rational row times a nonzero scale, which divides out; the
    // right-hand side over `Q` gives `x`, not `z = Q x`.
    let _tb = crate::profile::Timer::new(crate::profile::Phase::FarkasFfBacksub);
    let mut sol: BTreeMap<usize, BigRational> = BTreeMap::new();
    for &(k, var) in pivots.iter().rev() {
        if super::farkas_exact::deadline_passed() {
            return FfSolve::Expired;
        }
        let eq = &eqs[k];
        let (mut num, mut den) = (eq.r.clone(), q.clone());
        let mut p: Option<&BigInt> = None;
        for (col, v) in &eq.a {
            if *col == var {
                p = Some(v);
            } else if let Some(x) = sol.get(col) {
                sub_mul(&mut num, &mut den, v, x);
            }
        }
        let p = p.expect("pivot entry");
        sol.insert(var, BigRational::new(num, den * p));
    }
    FfSolve::Solved(sol)
}
