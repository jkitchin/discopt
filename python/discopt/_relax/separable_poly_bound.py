"""Rigorous separable lower bound for a polynomial objective over a (possibly
unbounded) box (#1869 part (c)).

A box with an unbounded side defeats both the McCormick relaxation and plain interval
arithmetic on a polynomial whose terms change sign: ``x**6/6 - 1.05*x**4`` over
``[P, inf)`` evaluates to ``inf - inf``. Yet such a polynomial is often *coercive*, and
its value on an outer piece is enormous. ``ex4_1_5`` (``2x^2 - 1.05x^4 + x^6/6 - xy +
y^2``, optimum 0) is the probe: its outer pieces carried no bound at all, so the tree
could never close them.

The bound. Write the objective as ``d + sum_i p_i(x_i) + sum_{i<j} c_ij x_i x_j`` (any
other multivariate monomial abstains). Each cross term is split by
``c x_i x_j >= -(|c|/2)(x_i**2 + x_j**2)`` (AM-GM), which leaves a sum of univariate
polynomials ``q_i``; the bound is ``d + sum_i min_{x_i in [l_i, u_i]} q_i(x_i)``. Each
univariate minimum is computed rigorously, with no root finding: every critical point of
``q`` lies within the Cauchy radius ``R`` of ``q'``, so outside ``[-R, R]`` the
polynomial is monotone and its minimum over ``[l, u]`` is at a finite endpoint or inside
``[l, u] ∩ [-R, R]``, where an interval branch-and-bound with outward rounding gives a
guaranteed lower bound. An unbounded side along which ``q -> -inf`` gives ``-inf``.
"""

from __future__ import annotations

import heapq
import math
import os
import weakref
from fractions import Fraction
from typing import Optional

from discopt._relax._directed import (
    add_down,
    add_up,
    mul_down,
    mul_up,
    next_down,
    next_up,
    sub_down,
    sub_up,
)

#: Interval branch-and-bound budget per univariate minimum (leaves popped).
_UNIVARIATE_BB_STEPS = 64
#: Stop refining once the best leaf is this narrow relative to its magnitude.
_UNIVARIATE_BB_REL_WIDTH = 1e-9

#: The most monomials an expansion may hold; a larger objective abstains.
_MAX_MONOMIALS = 100_000

#: Per-model separable minorant structure, keyed by the objective's sign. Exact: the
#: expansion multiplies and adds coefficients, and a rounded one is no minorant (#2610).
_Structure = Optional[tuple[Fraction, dict[int, list[Fraction]]]]
#: Exact polynomial, ``sorted variable indices -> coefficient``.
_Poly = dict[tuple[int, ...], Fraction]
_CACHE: "weakref.WeakKeyDictionary[object, dict[float, _Structure]]" = weakref.WeakKeyDictionary()


def separable_poly_bound_enabled() -> bool:
    """``DISCOPT_SEPARABLE_POLY_BOUND`` gate (#1869 (c)). Bound-changing (a tighter
    node bound fathoms more), so gated per CLAUDE.md section 5; read at call time.

    **Graduated (default ON, 2026-10-22).** Panel over the 120 local MINLPLib
    instances (<= 200 vars/cons) that keep an unbounded continuous variable after
    FBBT, ON vs OFF, 30 s, interleaved: cert-clean (240 rows, 0 problems: no bound
    past an optimum, every incumbent passes ``verify_point`` on a fresh model) and
    net-positive -- certified 86 -> 87, none lost (``ex4_1_5`` time limit with no
    bound -> optimal in 159 nodes / 2.5 s; SCIP 2.8 s); node counts identical on all
    86 instances both arms certify, SGM wall 2.99 vs 2.99 s. It only fires where
    plain interval arithmetic gave no finite bound. ``=0`` is the opt-out.
    """
    return os.environ.get("DISCOPT_SEPARABLE_POLY_BOUND", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


# ── outward-rounded scalar interval arithmetic ──


# Directed rounding from ``_directed``, which leaves an EXACT result alone. A
# blanket one-ulp step on every product and sum (the original ``_down``/``_up``)
# turned an exact 0 into a negative subnormal that reached ``SolveResult.bound``
# (``-3e-323`` on ex8_1_4, #2313; the #957 pattern).


def _imul(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    pairs = [(a[0], b[0]), (a[0], b[1]), (a[1], b[0]), (a[1], b[1])]
    if any(math.isnan(x * y) for x, y in pairs):  # 0 * inf
        return (-math.inf, math.inf)
    return (min(mul_down(x, y) for x, y in pairs), max(mul_up(x, y) for x, y in pairs))


def _iadd(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    lo, hi = a[0] + b[0], a[1] + b[1]
    if math.isnan(lo) or math.isnan(hi):
        return (-math.inf, math.inf)
    return (add_down(a[0], b[0]), add_up(a[1], b[1]))


def _horner(coeffs: list[float], x: tuple[float, float]) -> tuple[float, float]:
    """Interval enclosure of ``sum_k coeffs[k] x^k`` (Horner, outward rounded)."""
    acc = (coeffs[-1], coeffs[-1])
    for c in reversed(coeffs[:-1]):
        acc = _iadd(_imul(acc, x), (c, c))
    return acc


def _deriv(coeffs: list[float]) -> list[float]:
    return [k * coeffs[k] for k in range(1, len(coeffs))] or [0.0]


def _enclose(coeffs: list[float], dcoeffs: list[float], a: float, b: float) -> float:
    """Lower end of an enclosure of the polynomial on ``[a, b]``: the better of the
    natural Horner form and the mean-value form ``q(m) + q'([a,b])([a,b] - m)``."""
    nat = _horner(coeffs, (a, b))[0]
    m = 0.5 * (a + b)
    qm = _horner(coeffs, (m, m))
    dq = _horner(dcoeffs, (a, b))
    mv = _iadd(qm, _imul(dq, (sub_down(a, m), sub_up(b, m))))[0]
    return max(nat, mv)


def _univariate_min(coeffs: list[float], lb: float, ub: float) -> float:
    """Rigorous lower bound on ``q(x) = sum_k coeffs[k] x^k`` over ``[lb, ub]``."""
    while len(coeffs) > 1 and coeffs[-1] == 0.0:
        coeffs = coeffs[:-1]
    deg = len(coeffs) - 1
    if deg == 0:
        return coeffs[0]
    lead = coeffs[-1]
    # Asymptotics: an unbounded side along which q decreases without bound.
    if ub == math.inf and lead < 0.0:
        return -math.inf
    if lb == -math.inf and lead * (-1.0) ** deg < 0.0:
        return -math.inf
    dcoeffs = _deriv(coeffs)
    # Cauchy radius of q' (degree deg-1): every real critical point lies inside it.
    dlead = dcoeffs[-1]
    if len(dcoeffs) == 1 or dlead == 0.0:
        radius = 0.0
    else:
        radius = next_up(1.0 + max(abs(c / dlead) for c in dcoeffs[:-1]))
    candidates: list[float] = []
    for e in (lb, ub):
        if math.isfinite(e):
            candidates.append(_horner(coeffs, (e, e))[0])
    lo, hi = max(lb, -radius), min(ub, radius)
    if lo <= hi:
        candidates.append(_interval_bb(coeffs, dcoeffs, lo, hi))
    if not candidates:  # [lb, ub] lies beyond R on an unbounded side: monotone, and the
        # asymptotic check above says it increases away from the finite end -- which
        # would be a finite endpoint already listed. Reaching here means both ends are
        # infinite with R < 0, impossible; abstain.
        return -math.inf
    return min(candidates)


def _interval_bb(coeffs: list[float], dcoeffs: list[float], a: float, b: float) -> float:
    """Guaranteed lower bound on the polynomial over a FINITE ``[a, b]``: best-first
    bisection; the answer is the smallest leaf lower bound when the budget runs out."""
    heap = [(_enclose(coeffs, dcoeffs, a, b), a, b)]
    for _ in range(_UNIVARIATE_BB_STEPS):
        lbv, x0, x1 = heapq.heappop(heap)
        if x1 - x0 <= _UNIVARIATE_BB_REL_WIDTH * (1.0 + abs(x0) + abs(x1)):
            heapq.heappush(heap, (lbv, x0, x1))
            break
        mid = 0.5 * (x0 + x1)
        heapq.heappush(heap, (_enclose(coeffs, dcoeffs, x0, mid), x0, mid))
        heapq.heappush(heap, (_enclose(coeffs, dcoeffs, mid, x1), mid, x1))
    return heap[0][0]


# ── structure ──


def _structure(model, sign: float) -> _Structure:
    """``(d, {flat_idx: univariate coeffs})`` -- the separable minorant of
    ``sign * f`` -- or ``None`` when the objective is not such a polynomial. Cached
    per (model, sign)."""
    per_model = _CACHE.setdefault(model, {})
    if sign not in per_model:
        # The distribution walk recurses once per expression level, so a long
        # ``.nl`` sum chain (arki0004 in a corpus scan)
        # overflowed the default limit outside a solve; size the headroom by the
        # deepest body, as the other ``distribute_products`` callers do (#2387).
        from discopt._relax.convex_tangent_rows import _with_depth_headroom

        per_model[sign] = _with_depth_headroom(model, lambda: _build_structure(model, sign))
    return per_model[sign]


def _exact_poly(root, model) -> Optional[_Poly]:
    """The exact expansion of ``root``, or ``None`` when it is not a polynomial of the
    original variables. A power above 2 is expanded over a single monomial only."""
    from discopt._relax.milp_relaxation import (
        _constant_value,
        _get_flat_index,
        sum_is_full_reduction,
    )
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        SumExpression,
        SumOverExpression,
        UnaryOp,
    )

    memo: dict[int, Optional[_Poly]] = {}

    def total(parts) -> Optional[_Poly]:
        out: _Poly = {}
        for node, scale in parts:
            p = expand(node)
            if p is None:
                return None
            for mono, c in p.items():
                out[mono] = out.get(mono, Fraction(0)) + scale * c
            if len(out) > _MAX_MONOMIALS:
                return None
        return out

    def times(a: _Poly, b: _Poly) -> Optional[_Poly]:
        if len(a) * len(b) > _MAX_MONOMIALS:
            return None
        out: _Poly = {}
        for ma, ca in a.items():
            for mb, cb in b.items():
                mono = tuple(sorted(ma + mb))
                out[mono] = out.get(mono, Fraction(0)) + ca * cb
        return out

    def constant(e) -> Optional[Fraction]:
        c = _constant_value(e) if isinstance(e, Constant) else None
        return Fraction(c) if c is not None and math.isfinite(c) else None

    def expand(e) -> Optional[_Poly]:
        if id(e) not in memo:
            memo[id(e)] = _expand(e)
        return memo[id(e)]

    def _expand(e) -> Optional[_Poly]:
        if isinstance(e, Constant):
            c = constant(e)
            return None if c is None else {(): c}
        flat = _get_flat_index(e, model)
        if flat is not None:
            return {(int(flat),): Fraction(1)}
        if isinstance(e, UnaryOp):
            return total([(e.operand, -1)]) if e.op == "neg" else None
        if isinstance(e, SumExpression):
            return expand(e.operand) if sum_is_full_reduction(e) else None
        if isinstance(e, SumOverExpression):
            return total([(t, 1) for t in e.terms])
        if not isinstance(e, BinaryOp):
            return None
        if e.op in ("+", "-"):
            return total([(e.left, 1), (e.right, 1 if e.op == "+" else -1)])
        if e.op == "*":
            a, b = expand(e.left), expand(e.right)
            return None if a is None or b is None else times(a, b)
        c = constant(e.right)
        if e.op == "/" and c:
            return total([(e.left, 1 / c)])
        if e.op != "**" or c is None or c.denominator != 1 or not 0 < c <= 64:
            return None
        base = expand(e.left)
        if base is None or (c > 2 and len(base) != 1):
            return None
        acc: Optional[_Poly] = base
        for _ in range(int(c) - 1):
            acc = None if acc is None else times(acc, base)
        return acc

    return expand(root)


def _build_structure(model, sign: float) -> _Structure:
    obj = getattr(model, "_objective", None)
    if obj is None:
        return None
    poly = _exact_poly(obj.expression, model)
    if poly is None:
        return None
    side = -1 if sign < 0.0 else 1
    const = Fraction(0)
    uni: dict[int, list[Fraction]] = {}

    def _add(var: int, power: int, value: Fraction) -> None:
        row = uni.setdefault(var, [Fraction(0)])
        row.extend([Fraction(0)] * (power + 1 - len(row)))
        row[power] += value

    for monomial, coeff in poly.items():
        c = side * coeff
        if not monomial:
            const = c
        elif c == 0:
            continue
        elif len(set(monomial)) == 1:
            _add(monomial[0], len(monomial), c)
        elif len(monomial) == 2:
            # c x y >= -(|c|/2)(x^2 + y^2): the minorant takes the AM-GM split.
            for v in monomial:
                _add(v, 2, -abs(c) / 2)
        else:
            return None  # a multivariate monomial beyond bilinear: abstain
    return (const, uni) if uni else None


def _enclosing_floats(v: Fraction) -> Optional[tuple[float, float]]:
    """The doubles around ``v``, one value where it is a double."""
    try:
        f = float(v)
    except OverflowError:
        return None
    if Fraction(f) == v:
        return f, f
    return (next_down(f), f) if Fraction(f) > v else (f, next_up(f))


def float_minorant(model, sign: float, lb, ub) -> Optional[tuple[float, dict[int, list[float]]]]:
    """:func:`_structure` in doubles, still below the objective on ``[lb, ub]``.

    A coefficient that is no double is rounded down where its power is not negative on
    the box, up where it is not positive, and on a box of both signs what rounding down
    can lose goes to the neighbouring even powers."""
    st = _structure(model, sign)
    if st is None:
        return None
    ends = _enclosing_floats(st[0])
    if ends is None:
        return None
    const = ends[0]
    out: dict[int, list[float]] = {}
    for var, coeffs in st[1].items():
        row = [0.0] * len(coeffs)
        for p, c in enumerate(coeffs):
            ends = _enclosing_floats(c)
            if ends is None:
                return None
            a, b = ends
            if p % 2 == 0 or a == b or float(lb[var]) >= 0.0:
                row[p] = add_down(row[p], a)
            elif float(ub[var]) <= 0.0:
                row[p] = b
            else:
                # c x^p >= a x^p - (b - a) |x|^p, |x|^p <= (x^(p-1) + x^(p+1)) / 2
                row[p] = a
                half = -0.5 * sub_up(b, a)
                if p == 1:
                    const = add_down(const, half)
                else:
                    row[p - 1] = add_down(row[p - 1], half)
                if len(row) == p + 1:
                    row.append(0.0)
                row[p + 1] = add_down(row[p + 1], half)
        out[var] = row
    return const, out


def separable_poly_lower_bound(model, node_lb, node_ub, negate: bool) -> float:
    """Rigorous lower bound on the internal (minimised) objective over the box, or
    ``-inf`` when the objective is not a polynomial of this shape or its minorant is
    unbounded below there. ``negate``: the model maximises, so ``-f`` is bounded."""
    st = float_minorant(model, -1.0 if negate else 1.0, node_lb, node_ub)
    if st is None:
        return -math.inf
    const, uni = st
    total = (const, const)
    for i, coeffs in uni.items():
        m = _univariate_min(list(coeffs), float(node_lb[i]), float(node_ub[i]))
        if not math.isfinite(m):
            return -math.inf
        total = _iadd(total, (m, m))
    return total[0] if math.isfinite(total[0]) else -math.inf
