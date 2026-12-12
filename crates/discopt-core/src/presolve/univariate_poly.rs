//! Exact propagation through a row that is a polynomial in one variable (#2492).
//!
//! FBBT walks the expression DAG term by term, so a variable that occurs in
//! several monomials of one row is propagated once per occurrence: the
//! dependency problem. On a row such as
//!
//! ```text
//! y = 0.093 x - 7.2e-6 x^2 + 1.9e-10 x^3 - 364.2,    y in [0, 87.7],  x in [6324, 15810]
//! ```
//!
//! (the head-loss curves of MINLPLib `gams02`) FBBT encloses the cubic by the sum
//! of the three monomials' ranges, which is so wide that neither `x` nor `y`
//! moves. The exact image of the cubic over the box is `[-15.5, 62.1]` and the
//! exact preimage of `[0, 87.7]` is `x >= 7012.9`. That one bound, carried
//! through the linear rows of the same network, fixes 61 of its 96 binaries and
//! lifts the root LP bound from 574 to 1.5e7 (the best known dual bound is
//! 8.7e7).
//!
//! The rule: a row whose body expands (via [`try_polynomial_budgeted`]) to
//! `P(x) + R(y)`, where `x` occurs in at least two monomials, every monomial
//! containing `x` contains only `x`, and `x` occurs nowhere in `R`. Then
//! `P(x) in T := out - R(box)`, and
//!
//! * `x` is shaved to the hull of `{x in [a, b] : P(x) in T}` by a left-first
//!   (resp. right-first) bisection that discards a piece only when an
//!   outward-rounded enclosure of `P` over it misses `T`;
//! * each `R` monomial `c * y` in a single variable that `R` holds once gets
//!   `c y in out - P([a, b]) - (R - c y)(box)`, with `P([a, b])` enclosed on a
//!   subdivision.
//!
//! **Soundness.** Every discarded piece is proven by an enclosure computed with
//! the directed rounding of [`super::directed`] (the Horner form and the
//! mean-value form are both enclosures, so their intersection is), so the new
//! bound never removes a point that satisfies the row. The bisection is capped
//! by an operation count, not a clock (#912); a capped search returns the left
//! end of the first undecided piece, which is merely looser. `T` is widened by
//! [`FEAS_TOL`] relative to its magnitude, so a point within the feasibility
//! tolerance of the row is not cut either.
//!
//! Gated by `DISCOPT_FBBT_UNIPOLY`: default ON since its CLAUDE.md section 5
//! panel (2026-12-12, performance-plan section 153); `=0` turns it off. The row
//! list is built once per FBBT call (once per index for the worklist engines).

use super::directed::{add_up, div_down, div_up, mul_down, mul_up, sub_down, sub_up};
use super::fbbt::{interval_add, interval_mul, interval_sub, Interval, FEAS_TOL};
use super::polynomial::{try_polynomial_budgeted, PolyBudget};
use crate::expr::{ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr};

/// `DISCOPT_FBBT_UNIPOLY`: run [`UniPolyRows`] inside FBBT. Default ON (graduated
/// on its section 5 panel, #2492); `0`/`false`/`off`/`no` turn it off.
pub fn fbbt_unipoly_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = UNIPOLY_FORCE.with(|c| c.get()) {
        return on;
    }
    match std::env::var("DISCOPT_FBBT_UNIPOLY") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no" | ""
        ),
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only override: unit tests share one process, so they must not set
    /// the environment variable.
    pub(crate) static UNIPOLY_FORCE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Largest degree in `x` the rule handles.
const MAX_DEGREE: usize = 8;
/// Expansion budget per row (operation counts, #1686).
const POLY_BUDGET: PolyBudget = PolyBudget {
    linear: 20_000,
    expansion: 2_000,
};
/// Enclosure evaluations per shaved side.
const SHAVE_EVALS: usize = 400;
/// Pieces used to enclose the image `P([a, b])`.
const IMAGE_PIECES: usize = 64;
/// Bounds at or beyond this magnitude are treated as infinite (the LP layer's
/// `1e20` sentinel included).
const BIG: f64 = 1e19;

/// One monomial of the remainder `R`: `coeff * prod var^exp`.
#[derive(Debug, Clone)]
struct RestTerm {
    coeff: f64,
    factors: Vec<(usize, u32)>,
}

/// A row `P(x) + R + constant (sense) rhs` with `P` univariate in `x`.
#[derive(Debug, Clone)]
pub struct UniPolyRow {
    /// Constraint index.
    pub ci: usize,
    /// The variable block (scalar) of `x`.
    pub x: usize,
    /// `coeffs[k]` multiplies `x^k`; `coeffs[0] == 0` (the constant is separate).
    coeffs: Vec<f64>,
    constant: f64,
    rest: Vec<RestTerm>,
}

/// The rows of a model the rule applies to.
#[derive(Debug, Clone, Default)]
pub struct UniPolyRows {
    /// One entry per (row, x) pair.
    pub rows: Vec<UniPolyRow>,
}

fn scalar_var(arena: &ExprArena, leaf: ExprId) -> Option<usize> {
    match arena.get(leaf) {
        ExprNode::Variable { index, size, .. } if *size == 1 => Some(*index),
        _ => None,
    }
}

/// The variables a subtree mentions, as far as [`may_be_nonlinear_polynomial`]
/// needs them: none, exactly one scalar variable, or anything else.
#[derive(Clone, Copy, PartialEq)]
enum VarSig {
    None,
    One(usize),
    Many,
}

fn join(a: VarSig, b: VarSig) -> VarSig {
    match (a, b) {
        (VarSig::None, s) | (s, VarSig::None) => s,
        (VarSig::One(u), VarSig::One(v)) if u == v => VarSig::One(u),
        _ => VarSig::Many,
    }
}

/// Whether `root` holds a nonlinear node in a single variable: an integer power
/// of degree >= 2, or a product of two factors, whose operands mention one and
/// the same scalar variable and nothing else. A univariate `P` of degree >= 2
/// needs an `x^k` monomial, which only such a node produces (short of a
/// cross-term cancelling between two multivariate nodes, which this forgoes: a
/// missed tightening, never a wrong one). Linear in the tree, it runs before the
/// expansion. Measured on MINLPLib: the previous filter (any integer power >= 2
/// or any repeated node) let saa_2's 2000 product rows through to expansion,
/// all of which failed, at 0.90 s of a 1.12 s `fbbt_box`; johnall 190 rows,
/// 0.11 s; telecomsp_pacbell 882 rows expanded, none qualifying, 0.13 s.
fn may_be_nonlinear_polynomial(arena: &ExprArena, root: ExprId) -> bool {
    use crate::expr::BinOp;
    let mut sig: std::collections::HashMap<usize, VarSig> = std::collections::HashMap::new();
    // Iterative post-order: a node is finished once its operands are.
    let mut stack = vec![(root, false)];
    while let Some((id, expanded)) = stack.pop() {
        if sig.contains_key(&id.0) {
            continue;
        }
        let node = arena.get(id);
        let operands: Vec<ExprId> = match node {
            ExprNode::BinaryOp { left, right, .. } => vec![*left, *right],
            ExprNode::UnaryOp { operand, .. } => vec![*operand],
            _ => vec![],
        };
        if !expanded && operands.iter().any(|o| !sig.contains_key(&o.0)) {
            stack.push((id, true));
            for o in operands {
                if !sig.contains_key(&o.0) {
                    stack.push((o, false));
                }
            }
            continue;
        }
        let s = match node {
            ExprNode::Constant(_) | ExprNode::ConstantArray(..) | ExprNode::Parameter { .. } => {
                VarSig::None
            }
            ExprNode::Variable { index, size, .. } if *size == 1 => VarSig::One(*index),
            ExprNode::BinaryOp { op, left, right } => {
                let (l, r) = (sig[&left.0], sig[&right.0]);
                let single = |v: VarSig| matches!(v, VarSig::One(_));
                match op {
                    BinOp::Pow => {
                        if let ExprNode::Constant(e) = arena.get(*right) {
                            if *e >= 2.0 && e.fract() == 0.0 && single(l) {
                                return true;
                            }
                        }
                    }
                    BinOp::Mul if single(l) && l == r => return true,
                    _ => {}
                }
                join(l, r)
            }
            ExprNode::UnaryOp { operand, .. } => sig[&operand.0],
            _ => VarSig::Many,
        };
        sig.insert(id.0, s);
    }
    false
}

impl UniPolyRows {
    /// Find the rows of `model` the rule applies to.
    pub fn detect(model: &ModelRepr) -> UniPolyRows {
        let arena = &model.arena;
        let mut rows = Vec::new();
        for (ci, c) in model.constraints.iter().enumerate() {
            if !may_be_nonlinear_polynomial(arena, c.body) {
                continue;
            }
            let poly = match try_polynomial_budgeted(arena, c.body, POLY_BUDGET).0 {
                Ok(p) => p,
                Err(_) => continue,
            };
            // Monomials as (coeff, [(var, exp)]); give up on any non-scalar leaf.
            let mut monos: Vec<(f64, Vec<(usize, u32)>)> = Vec::with_capacity(poly.monomials.len());
            let mut ok = true;
            for m in &poly.monomials {
                let mut f = Vec::with_capacity(m.factors.len());
                for &(leaf, e) in &m.factors {
                    match scalar_var(arena, leaf) {
                        Some(v) => f.push((v, e)),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
                if m.coeff != 0.0 {
                    monos.push((m.coeff, f));
                }
            }
            if !ok || !poly.constant.is_finite() || monos.iter().any(|(c, _)| !c.is_finite()) {
                continue;
            }
            // Candidate x: occurs in >= 2 monomials, all of them pure in x.
            let mut count: std::collections::HashMap<usize, (usize, bool)> =
                std::collections::HashMap::new();
            for (_, f) in &monos {
                let pure = f.len() == 1;
                for &(v, _) in f {
                    let e = count.entry(v).or_insert((0, true));
                    e.0 += 1;
                    e.1 &= pure;
                }
            }
            let mut cands: Vec<usize> = count
                .iter()
                .filter(|(_, &(n, pure))| n >= 2 && pure)
                .map(|(&v, _)| v)
                .collect();
            cands.sort_unstable();
            for x in cands {
                let mut coeffs = vec![0.0; MAX_DEGREE + 1];
                let mut rest = Vec::new();
                let mut fits = true;
                for (cf, f) in &monos {
                    if f.len() == 1 && f[0].0 == x {
                        let k = f[0].1 as usize;
                        if k > MAX_DEGREE {
                            fits = false;
                            break;
                        }
                        coeffs[k] += cf;
                    } else {
                        rest.push(RestTerm {
                            coeff: *cf,
                            factors: f.clone(),
                        });
                    }
                }
                if !fits {
                    continue;
                }
                while coeffs.len() > 1 && *coeffs.last().unwrap() == 0.0 {
                    coeffs.pop();
                }
                if coeffs.len() < 2 {
                    continue;
                }
                rows.push(UniPolyRow {
                    ci,
                    x,
                    coeffs,
                    constant: poly.constant,
                    rest,
                });
            }
        }
        UniPolyRows { rows }
    }

    /// [`UniPolyRows::detect`] when `DISCOPT_FBBT_UNIPOLY` is on, else empty.
    pub fn detect_if_enabled(model: &ModelRepr) -> UniPolyRows {
        if fbbt_unipoly_enabled() {
            UniPolyRows::detect(model)
        } else {
            UniPolyRows::default()
        }
    }

    /// Propagate the rows of constraint `ci` once (the rows are sorted by
    /// constraint). Same return convention as [`UniPolyRows::propagate`].
    pub fn propagate_constraint(
        &self,
        model: &ModelRepr,
        ci: usize,
        var_bounds: &mut [Interval],
    ) -> bool {
        self.propagate_constraint_memo(model, ci, var_bounds, &mut UniPolyMemo::default())
    }

    /// [`UniPolyRows::propagate_constraint`] through `memo` (see
    /// [`UniPolyRows::step`]), for a worklist engine that pops a row whenever a
    /// neighbour moves.
    pub fn propagate_constraint_memo(
        &self,
        model: &ModelRepr,
        ci: usize,
        var_bounds: &mut [Interval],
        memo: &mut UniPolyMemo,
    ) -> bool {
        let start = self.rows.partition_point(|r| r.ci < ci);
        for k in start..self.rows.len() {
            if self.rows[k].ci != ci {
                break;
            }
            if !self.step(model, k, var_bounds, memo) {
                return false;
            }
        }
        true
    }

    /// Propagate row `k` through `memo`. `propagate_row` reads only the bounds
    /// of the row's own variables, so it is a function of their snapshot: when
    /// the snapshot equals the one the row last ran on, its stored result is
    /// written back instead of recomputed (an exact replay), and when it equals
    /// the result itself the row is skipped (re-running could only tighten
    /// further; skipping forgoes that, which is sound).
    fn step(
        &self,
        model: &ModelRepr,
        k: usize,
        var_bounds: &mut [Interval],
        memo: &mut UniPolyMemo,
    ) -> bool {
        if memo.last.len() != self.rows.len() {
            memo.last = vec![None; self.rows.len()];
        }
        let row = &self.rows[k];
        let now = snapshot(row, var_bounds);
        if let Some((input, output)) = memo.last[k].as_ref() {
            if *output == now {
                return true;
            }
            if *input == now {
                for (v, &(lo, hi)) in row_vars(row).zip(output.iter()) {
                    var_bounds[v] = Interval::new(lo, hi);
                }
                return true;
            }
        }
        let c = &model.constraints[row.ci];
        if memo.image.len() != self.rows.len() {
            memo.image = vec![None; self.rows.len()];
        }
        if !propagate_row(row, c.sense, c.rhs, var_bounds, &mut memo.image[k]) {
            return false;
        }
        memo.last[k] = Some((now, snapshot(row, var_bounds)));
        true
    }

    /// Propagate every row once. Returns `false` when a row is proven
    /// infeasible over `var_bounds` (the caller empties the box), `true`
    /// otherwise. Bounds only ever tighten.
    pub fn propagate(&self, model: &ModelRepr, var_bounds: &mut [Interval]) -> bool {
        self.propagate_memo(model, var_bounds, &mut UniPolyMemo::default())
    }

    /// [`UniPolyRows::propagate`], skipping a row whose variables hold exactly
    /// the bounds its previous propagation in `memo` left them at. A sweep-based
    /// FBBT calls this once per sweep; without the memo every row was re-shaved
    /// every sweep, which doubled probing time on MINLPLib gams02. Skipping is
    /// sound: it only forgoes a tightening.
    pub fn propagate_memo(
        &self,
        model: &ModelRepr,
        var_bounds: &mut [Interval],
        memo: &mut UniPolyMemo,
    ) -> bool {
        (0..self.rows.len()).all(|k| self.step(model, k, var_bounds, memo))
    }
}

/// State of [`UniPolyRows::propagate_memo`] and
/// [`UniPolyRows::propagate_constraint_memo`]: per row, the bounds of its
/// variables before and after its last propagation, and its last image of `P`.
#[derive(Debug, Clone, Default)]
pub struct UniPolyMemo {
    #[allow(clippy::type_complexity)]
    last: Vec<Option<(Vec<(f64, f64)>, Vec<(f64, f64)>)>>,
    /// Per row, the `x` bounds its image was last enclosed over, and the image.
    image: Vec<Option<(Interval, Interval)>>,
}

/// Every variable `row` reads, in a fixed order (repeats allowed).
fn row_vars(row: &UniPolyRow) -> impl Iterator<Item = usize> + '_ {
    std::iter::once(row.x).chain(
        row.rest
            .iter()
            .flat_map(|t| t.factors.iter().map(|&(v, _)| v)),
    )
}

/// The bounds of [`row_vars`], in that order.
fn snapshot(row: &UniPolyRow, vb: &[Interval]) -> Vec<(f64, f64)> {
    row_vars(row).map(|v| (vb[v].lo, vb[v].hi)).collect()
}

fn finite(iv: &Interval) -> bool {
    iv.lo > -BIG && iv.hi < BIG
}

fn term_interval(t: &RestTerm, vb: &[Interval]) -> Interval {
    let mut acc = Interval::point(t.coeff);
    for &(v, e) in &t.factors {
        for _ in 0..e {
            acc = interval_mul(&acc, &vb[v]);
        }
    }
    acc
}

/// Horner enclosure of `sum coeffs[k] X^k` over the interval `x`.
fn horner(coeffs: &[Interval], x: &Interval) -> Interval {
    let mut acc = coeffs[coeffs.len() - 1];
    for k in (0..coeffs.len() - 1).rev() {
        acc = interval_add(&interval_mul(&acc, x), &coeffs[k]);
    }
    acc
}

/// Enclosure of `P` over `[l, r]`: Horner form intersected with the mean-value
/// form `P(m) + P'([l, r]) ([l, r] - m)`. Both are enclosures, so is the meet.
fn enclose(p: &[Interval], dp: &[Interval], l: f64, r: f64) -> Interval {
    let x = Interval::new(l, r);
    let nat = horner(p, &x);
    if dp.is_empty() {
        return nat;
    }
    let m = 0.5 * l + 0.5 * r;
    let pm = horner(p, &Interval::point(m));
    let d = horner(dp, &x);
    let dx = Interval::new(sub_down(l, m), sub_up(r, m));
    let mv = interval_add(&pm, &interval_mul(&d, &dx));
    let lo = nat.lo.max(mv.lo);
    let hi = nat.hi.min(mv.hi);
    if lo > hi {
        // Both enclose the same nonempty range; a crossing is rounding noise.
        return Interval::new(nat.lo.min(mv.lo), nat.hi.max(mv.hi));
    }
    Interval::new(lo, hi)
}

fn misses(f: &Interval, t: &Interval) -> bool {
    f.hi < t.lo || f.lo > t.hi
}

/// Left end of the first piece of `[a, b]` (scanning from the left when
/// `from_left`, else the right end of the last piece scanning from the right)
/// whose enclosure meets `t`; `None` when every piece misses `t`.
fn shave(
    p: &[Interval],
    dp: &[Interval],
    t: &Interval,
    a: f64,
    b: f64,
    from_left: bool,
) -> Option<f64> {
    // The end itself may satisfy the row: the bound cannot move, and descending
    // to it costs ~40 enclosures per side per call.
    let end = if from_left { a } else { b };
    if !misses(&enclose(p, dp, end, end), t) {
        return Some(end);
    }
    let wtol = 1e-9 * a.abs().max(b.abs()).max(1.0);
    let mut stack = vec![(a, b)];
    let mut evals = 0usize;
    while let Some((l, r)) = stack.pop() {
        evals += 1;
        if misses(&enclose(p, dp, l, r), t) {
            continue;
        }
        if r - l <= wtol || evals >= SHAVE_EVALS {
            return Some(if from_left { l } else { r });
        }
        let m = 0.5 * l + 0.5 * r;
        if !(m > l && m < r) {
            return Some(if from_left { l } else { r });
        }
        if from_left {
            stack.push((m, r));
            stack.push((l, m));
        } else {
            stack.push((l, m));
            stack.push((m, r));
        }
    }
    None
}

/// Enclosure of `P`'s image over `[a, b]`. A piece on which `P'` has one sign
/// is monotone, so its image is the hull of its endpoint values (2 point
/// enclosures, exact up to rounding); only a piece whose `P'` enclosure holds 0
/// is split, at most [`IMAGE_PIECES`] times in all, after which such a piece is
/// enclosed whole. A
/// degree-`d` polynomial turns at most `d - 1` times, so on a wide range this
/// is both tighter and cheaper than [`IMAGE_PIECES`] uniform pieces. Measured
/// on MINLPLib arki0003 (360 degree-5 rows over x in [0, 1375]): 64 of ~66
/// enclosures per propagation were the uniform image.
fn poly_image(p: &[Interval], dp: &[Interval], a: f64, b: f64) -> Interval {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut add = |e: Interval| {
        lo = lo.min(e.lo);
        hi = hi.max(e.hi);
    };
    if dp.is_empty() {
        add(enclose(p, dp, a, b));
        return Interval::new(lo, hi);
    }
    let mut stack = vec![(a, b)];
    let mut splits = 0usize;
    while let Some((l, r)) = stack.pop() {
        let d = horner(dp, &Interval::new(l, r));
        if d.lo >= 0.0 || d.hi <= 0.0 {
            add(enclose(p, dp, l, l));
            add(enclose(p, dp, r, r));
            continue;
        }
        let m = 0.5 * l + 0.5 * r;
        // Budget spent, or the piece cannot be split further: enclose it whole.
        if splits >= IMAGE_PIECES || !(m > l && m < r) {
            add(enclose(p, dp, l, r));
            continue;
        }
        splits += 1;
        stack.push((m, r));
        stack.push((l, m));
    }
    Interval::new(lo, hi)
}

fn propagate_row(
    row: &UniPolyRow,
    sense: ConstraintSense,
    rhs: f64,
    vb: &mut [Interval],
    image_cache: &mut Option<(Interval, Interval)>,
) -> bool {
    let xb = vb[row.x];
    if !finite(&xb) || xb.lo > xb.hi {
        return true;
    }
    // out = rhs interval minus the constant; R over the box.
    let out = match sense {
        ConstraintSense::Le => Interval::new(f64::NEG_INFINITY, rhs),
        ConstraintSense::Ge => Interval::new(rhs, f64::INFINITY),
        ConstraintSense::Eq => Interval::point(rhs),
    };
    let out = interval_sub(&out, &Interval::point(row.constant));
    let terms: Vec<Interval> = row.rest.iter().map(|t| term_interval(t, vb)).collect();
    let mut r_all = Interval::point(0.0);
    for t in &terms {
        r_all = interval_add(&r_all, t);
    }
    let p: Vec<Interval> = row.coeffs.iter().map(|&c| Interval::point(c)).collect();
    let dp: Vec<Interval> = (1..row.coeffs.len())
        .map(|k| {
            let c = row.coeffs[k];
            let kf = k as f64;
            Interval::new(mul_down(kf, c), mul_up(kf, c))
        })
        .collect();

    // --- x: P(x) in T = out - R.
    let t = interval_sub(&out, &r_all);
    let slack = |v: f64| FEAS_TOL * v.abs().max(1.0);
    let t = Interval::new(
        if t.lo.is_finite() {
            sub_down(t.lo, slack(t.lo))
        } else {
            t.lo
        },
        if t.hi.is_finite() {
            add_up(t.hi, slack(t.hi))
        } else {
            t.hi
        },
    );
    if t.lo.is_finite() || t.hi.is_finite() {
        let lo = match shave(&p, &dp, &t, xb.lo, xb.hi, true) {
            Some(v) => v,
            None => return false,
        };
        let hi = shave(&p, &dp, &t, lo, xb.hi, false).unwrap_or(xb.hi);
        vb[row.x] = Interval::new(xb.lo.max(lo), xb.hi.min(hi));
    }

    // --- each single-variable linear R term c*y held once in R.
    let xb = vb[row.x];
    let mut image: Option<Interval> = None;
    for (i, term) in row.rest.iter().enumerate() {
        if term.factors.len() != 1 || term.factors[0].1 != 1 || term.coeff == 0.0 {
            continue;
        }
        let y = term.factors[0].0;
        if row
            .rest
            .iter()
            .enumerate()
            .any(|(j, o)| j != i && o.factors.iter().any(|&(v, _)| v == y))
        {
            continue;
        }
        // c*y in out - P - (R - c*y)
        let mut others = Interval::point(0.0);
        for (j, tj) in terms.iter().enumerate() {
            if j != i {
                others = interval_add(&others, tj);
            }
        }
        let c = term.coeff;
        let cur = vb[y];
        let img = *image.get_or_insert_with(|| match image_cache {
            Some((at, img)) if at.lo == xb.lo && at.hi == xb.hi => *img,
            _ => {
                let img = poly_image(&p, &dp, xb.lo, xb.hi);
                *image_cache = Some((xb, img));
                img
            }
        });
        let cy = interval_sub(&interval_sub(&out, &img), &others);
        let (ylo, yhi) = if c > 0.0 {
            (div_down(cy.lo, c), div_up(cy.hi, c))
        } else {
            (div_down(cy.hi, c), div_up(cy.lo, c))
        };
        let ylo = if ylo.is_nan() { f64::NEG_INFINITY } else { ylo };
        let yhi = if yhi.is_nan() { f64::INFINITY } else { yhi };
        let nl = cur.lo.max(sub_down(ylo, slack(ylo)));
        let nh = cur.hi.min(add_up(yhi, slack(yhi)));
        if nl > nh + FEAS_TOL * nl.abs().max(nh.abs()).max(1.0) {
            return false;
        }
        vb[y] = Interval::new(nl, nh.max(nl));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{BinOp, ConstraintRepr, ExprArena, ModelBuilder, VarType};

    /// `y - (a1 x + a2 x^2 + a3 x^3) == c` -- the gams02 head-loss row.
    fn cubic_model(ylb: f64, yub: f64) -> ModelRepr {
        let mut b = ModelBuilder::new();
        let xi = b.add_variable(
            "x".into(),
            VarType::Continuous,
            vec![],
            vec![6324.0],
            vec![15810.0],
        );
        let yi = b.add_variable(
            "y".into(),
            VarType::Continuous,
            vec![],
            vec![ylb],
            vec![yub],
        );
        let (x, y) = (b.var_expr_ids[xi], b.var_expr_ids[yi]);
        let a = &mut b.arena;
        let t = a.add(ExprNode::Constant(0.001));
        let tx = a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: t,
            right: x,
        });
        let two = a.add(ExprNode::Constant(2.0));
        let three = a.add(ExprNode::Constant(3.0));
        let tx2 = a.add(ExprNode::BinaryOp {
            op: BinOp::Pow,
            left: tx,
            right: two,
        });
        let tx3 = a.add(ExprNode::BinaryOp {
            op: BinOp::Pow,
            left: tx,
            right: three,
        });
        let c1 = a.add(ExprNode::Constant(0.0931081));
        let c2 = a.add(ExprNode::Constant(-7.21509));
        let c3 = a.add(ExprNode::Constant(0.1917443));
        let m1 = a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c1,
            right: x,
        });
        let m2 = a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c2,
            right: tx2,
        });
        let m3 = a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c3,
            right: tx3,
        });
        let s1 = a.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: m1,
            right: m2,
        });
        let s2 = a.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: s1,
            right: m3,
        });
        let body = a.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: y,
            right: s2,
        });
        let zero = a.add(ExprNode::Constant(0.0));
        b.objective = Some(zero);
        b.constraints.push(ConstraintRepr {
            body,
            sense: ConstraintSense::Eq,
            rhs: -364.247,
            name: None,
        });
        b.build()
    }

    fn p(x: f64) -> f64 {
        let t = 0.001 * x;
        0.0931081 * x - 7.21509 * t * t + 0.1917443 * t * t * t - 364.247
    }

    /// The arki0003 row's quintic (MINLPLib), `x` in [0, 1375].
    const QUINTIC: [f64; 6] = [
        0.0,
        -0.080575275078125,
        6.326169424351133e-5,
        -3.7252096383884183e-9,
        4.3569653092111065e-13,
        -1.3966317061839963e-16,
    ];

    fn as_intervals(c: &[f64]) -> (Vec<Interval>, Vec<Interval>) {
        let p = c.iter().map(|&v| Interval::point(v)).collect();
        let dp = (1..c.len())
            .map(|k| Interval::new(mul_down(k as f64, c[k]), mul_up(k as f64, c[k])))
            .collect();
        (p, dp)
    }

    fn uniform_image(p: &[Interval], dp: &[Interval], a: f64, b: f64) -> Interval {
        let w = (b - a) / IMAGE_PIECES as f64;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for k in 0..IMAGE_PIECES {
            let r = if k + 1 == IMAGE_PIECES {
                b
            } else {
                a + w * (k + 1) as f64
            };
            let e = enclose(p, dp, a + w * k as f64, r);
            lo = lo.min(e.lo);
            hi = hi.max(e.hi);
        }
        Interval::new(lo, hi)
    }

    #[test]
    fn the_adaptive_image_holds_every_sampled_value_and_is_no_looser() {
        let mut checked = 0;
        for (c, a, b) in [
            (&QUINTIC[..], 0.0, 1375.0),
            (&QUINTIC[..], 200.0, 900.0),
            (&[0.0, -1.0, 0.0, 1.0][..], -2.0, 2.0),
            (&[1.0, 0.0, -3.0, 0.0, 1.0][..], -2.5, 2.5),
        ] {
            let (p, dp) = as_intervals(c);
            let img = poly_image(&p, &dp, a, b);
            let uni = uniform_image(&p, &dp, a, b);
            assert!(
                img.lo >= uni.lo && img.hi <= uni.hi,
                "{img:?} looser than {uni:?}"
            );
            for k in 0..=20_000 {
                let x = a + (b - a) * k as f64 / 2e4;
                let v = c.iter().rev().fold(0.0, |acc, &q| acc * x + q);
                let tol = 1e-12 * v.abs().max(1.0);
                assert!(
                    img.lo - tol <= v && v <= img.hi + tol,
                    "P({x}) = {v} outside {img:?}"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 4 * 20_001);
    }

    #[test]
    fn the_memo_replays_exactly_what_a_fresh_propagation_gives() {
        let m = cubic_model(0.0, 87.6581);
        let rows = UniPolyRows::detect(&m);
        let a = vec![Interval::new(6324.0, 15810.0), Interval::new(0.0, 87.6581)];
        let b = vec![Interval::new(9000.0, 12000.0), Interval::new(0.0, 87.6581)];
        let fresh = |box0: &Vec<Interval>| {
            let mut vb = box0.clone();
            assert!(rows.propagate_constraint(&m, 0, &mut vb));
            vb
        };
        let mut memo = UniPolyMemo::default();
        let mut compared = 0;
        for box0 in [&a, &b, &a, &a, &b] {
            let mut vb = box0.clone();
            assert!(rows.propagate_constraint_memo(&m, 0, &mut vb, &mut memo));
            let want = fresh(box0);
            for (g, w) in vb.iter().zip(want.iter()) {
                assert_eq!((g.lo, g.hi), (w.lo, w.hi));
                compared += 1;
            }
            // Propagating the result again is a skip and changes nothing.
            let before = vb.clone();
            assert!(rows.propagate_constraint_memo(&m, 0, &mut vb, &mut memo));
            assert_eq!(
                before.iter().map(|i| (i.lo, i.hi)).collect::<Vec<_>>(),
                vb.iter().map(|i| (i.lo, i.hi)).collect::<Vec<_>>()
            );
        }
        assert_eq!(compared, 10);
    }

    #[test]
    fn detects_the_cubic_row_once() {
        let m = cubic_model(0.0, 87.6581);
        let rows = UniPolyRows::detect(&m);
        assert_eq!(rows.rows.len(), 1);
        assert_eq!(rows.rows[0].x, 0);
        assert_eq!(rows.rows[0].coeffs.len(), 4);
    }

    #[test]
    fn shaves_x_to_the_exact_preimage_and_y_to_the_image() {
        let m = cubic_model(0.0, 87.6581);
        let rows = UniPolyRows::detect(&m);
        let mut vb: Vec<Interval> =
            vec![Interval::new(6324.0, 15810.0), Interval::new(0.0, 87.6581)];
        assert!(rows.propagate(&m, &mut vb));
        // Exact preimage lower end: the root of p(x) = 0 in [6324, 15810].
        let (mut l, mut r) = (6324.0_f64, 15810.0_f64);
        assert!(p(l) < 0.0 && p(r) > 0.0);
        for _ in 0..200 {
            let mid = 0.5 * (l + r);
            if p(mid) < 0.0 {
                l = mid
            } else {
                r = mid
            }
        }
        assert!(vb[0].lo <= l, "cut a feasible x: {} > {}", vb[0].lo, l);
        assert!(vb[0].lo > l - 5e-2, "not tight: {} vs {}", vb[0].lo, l);
        // y's new upper bound encloses p's maximum over the box.
        let ymax = (0..=100_000)
            .map(|k| p(6324.0 + (15810.0 - 6324.0) * k as f64 / 1e5))
            .fold(f64::MIN, f64::max);
        assert!(
            vb[1].hi >= ymax && vb[1].hi < ymax + 1.0,
            "y ub {} vs max {}",
            vb[1].hi,
            ymax
        );
    }

    #[test]
    fn never_removes_a_sampled_feasible_point() {
        let m = cubic_model(0.0, 87.6581);
        let rows = UniPolyRows::detect(&m);
        let mut vb: Vec<Interval> =
            vec![Interval::new(6324.0, 15810.0), Interval::new(0.0, 87.6581)];
        assert!(rows.propagate(&m, &mut vb));
        let mut checked = 0;
        for k in 0..=200_000 {
            let x = 6324.0 + (15810.0 - 6324.0) * k as f64 / 2e5;
            let y = p(x);
            if (0.0..=87.6581).contains(&y) {
                checked += 1;
                assert!(vb[0].lo <= x && x <= vb[0].hi, "x {} cut", x);
                assert!(vb[1].lo <= y && y <= vb[1].hi, "y {} cut", y);
            }
        }
        assert!(checked > 1000);
    }

    #[test]
    fn proves_an_infeasible_row() {
        // y in [100, 200] is above p's maximum (~62) over the box.
        let m = cubic_model(100.0, 200.0);
        let rows = UniPolyRows::detect(&m);
        let mut vb: Vec<Interval> =
            vec![Interval::new(6324.0, 15810.0), Interval::new(100.0, 200.0)];
        assert!(!rows.propagate(&m, &mut vb));
    }

    #[test]
    fn plain_fbbt_misses_the_bound_and_the_flag_finds_it() {
        let m = cubic_model(0.0, 87.6581);
        UNIPOLY_FORCE.with(|c| c.set(Some(false)));
        let off = super::super::fbbt::fbbt(&m, 50, 1e-9);
        UNIPOLY_FORCE.with(|c| c.set(Some(true)));
        let on = super::super::fbbt::fbbt(&m, 50, 1e-9);
        UNIPOLY_FORCE.with(|c| c.set(None));
        assert!(
            off[0].lo < 6400.0,
            "plain FBBT already tight: {}",
            off[0].lo
        );
        assert!(on[0].lo > 7000.0, "flag did not tighten: {}", on[0].lo);
    }

    #[test]
    fn worklist_fbbt_runs_the_rule_under_the_flag() {
        use super::super::fbbt_fp::{fbbt_fixed_point, FbbtFpOptions};
        let m = cubic_model(0.0, 87.6581);
        let fresh = || vec![Interval::new(6324.0, 15810.0), Interval::new(0.0, 87.6581)];
        UNIPOLY_FORCE.with(|c| c.set(Some(false)));
        let mut off = fresh();
        fbbt_fixed_point(&m, &mut off, FbbtFpOptions::default());
        UNIPOLY_FORCE.with(|c| c.set(Some(true)));
        let mut on = fresh();
        let st = fbbt_fixed_point(&m, &mut on, FbbtFpOptions::default());
        UNIPOLY_FORCE.with(|c| c.set(None));
        assert!(!st.infeasible);
        assert!(
            off[0].lo < 6400.0,
            "worklist FBBT already tight: {}",
            off[0].lo
        );
        assert!(on[0].lo > 7000.0, "flag did not tighten: {}", on[0].lo);
        assert!(
            on[1].hi < 63.0,
            "y not tightened to the image: {}",
            on[1].hi
        );
    }

    fn two_var_model(
        build: impl FnOnce(&mut ExprArena, ExprId, ExprId, ExprId) -> ExprId,
    ) -> ModelRepr {
        let mut b = ModelBuilder::new();
        let xi = b.add_variable(
            "x".into(),
            VarType::Continuous,
            vec![],
            vec![0.0],
            vec![4.0],
        );
        let yi = b.add_variable(
            "y".into(),
            VarType::Continuous,
            vec![],
            vec![0.0],
            vec![4.0],
        );
        let zi = b.add_variable(
            "z".into(),
            VarType::Continuous,
            vec![],
            vec![0.0],
            vec![4.0],
        );
        let (x, y, z) = (b.var_expr_ids[xi], b.var_expr_ids[yi], b.var_expr_ids[zi]);
        let body = build(&mut b.arena, x, y, z);
        let zero = b.arena.add(ExprNode::Constant(0.0));
        b.objective = Some(zero);
        b.constraints.push(ConstraintRepr {
            body,
            sense: ConstraintSense::Eq,
            rhs: 0.0,
            name: None,
        });
        b.build()
    }

    #[test]
    fn a_shared_subtree_without_a_power_is_still_detected() {
        // t = 0.5 x shared: t*t + 3 t - y == 0 is x^2/4 + 1.5 x - y.
        let m = two_var_model(|a, x, y, _| {
            let h = a.add(ExprNode::Constant(0.5));
            let t = a.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: h,
                right: x,
            });
            let tt = a.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: t,
                right: t,
            });
            let three = a.add(ExprNode::Constant(3.0));
            let t3 = a.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: three,
                right: t,
            });
            let s = a.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: tt,
                right: t3,
            });
            a.add(ExprNode::BinaryOp {
                op: BinOp::Sub,
                left: s,
                right: y,
            })
        });
        let rows = UniPolyRows::detect(&m);
        assert_eq!(rows.rows.len(), 1);
        assert_eq!(rows.rows[0].x, 0);
    }

    #[test]
    fn a_power_of_a_multivariate_base_is_skipped_before_expansion() {
        // (x y)^2 + z: an integer power, but its base mentions two variables, so
        // no monomial is a power of one variable alone.
        let m = two_var_model(|a, x, y, z| {
            let xy = a.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: x,
                right: y,
            });
            let two = a.add(ExprNode::Constant(2.0));
            let sq = a.add(ExprNode::BinaryOp {
                op: BinOp::Pow,
                left: xy,
                right: two,
            });
            a.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: sq,
                right: z,
            })
        });
        assert!(!may_be_nonlinear_polynomial(
            &m.arena,
            m.constraints[0].body
        ));
        assert!(UniPolyRows::detect(&m).rows.is_empty());
    }

    #[test]
    fn a_product_of_distinct_variables_is_skipped_before_expansion() {
        let m = two_var_model(|a, x, y, z| {
            let xy = a.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: x,
                right: y,
            });
            a.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: xy,
                right: z,
            })
        });
        assert!(!may_be_nonlinear_polynomial(
            &m.arena,
            m.constraints[0].body
        ));
        assert!(UniPolyRows::detect(&m).rows.is_empty());
    }

    #[test]
    fn worklist_probe_context_runs_the_rule_under_the_flag() {
        use super::super::probe_worklist::WorklistCtx;
        let m = cubic_model(0.0, 87.6581);
        let fresh = || vec![Interval::new(6324.0, 15810.0), Interval::new(0.0, 87.6581)];
        let run = |on: bool| {
            UNIPOLY_FORCE.with(|c| c.set(Some(on)));
            let mut ctx = WorklistCtx::new(&m, 1000, 1e-9);
            let mut b = fresh();
            ctx.propagate_all(&mut b, None);
            UNIPOLY_FORCE.with(|c| c.set(None));
            b
        };
        assert!(run(false)[0].lo < 6400.0);
        assert!(run(true)[0].lo > 7000.0);
    }
}
