"""Exact termwise curvature certificates for rational-log and entropy blocks (#2388).

Some MINLPLib objectives are long sums of small blocks in two or three variables.
Each block is jointly concave or convex on its box, but the composition rules of
:mod:`rules` cannot prove it, so the model is sent to spatial branch and bound.
This module proves two such block classes exactly and hands the verdict to the
classifier, whose existing sum rule then combines it with the other terms
(a sum of convex terms is convex; an unproved block still leaves the sum
unproved). The analysis is due to S. Gusev ("Termwise joint curvature of
rational-log and entropy blocks"); the derivation below is re-done here.

Rational-log blocks
-------------------
``log R`` with ``R(t, x) = (alpha(x) + beta(x) t) / q(x)``, where ``alpha``,
``beta`` and ``q`` are affine in ``x`` -- affine in ``t`` with one affine pole in
``x`` (the "saturation" terms of ``arki0019``-``arki0021``). ``R`` itself has an
indefinite Hessian (``R_tt = 0``, ``R_tx != 0``), so "log of concave" does not
apply, yet ``log R`` can be jointly concave.

Write ``a = alpha/q``, ``b = beta/q`` (so ``R = a + b t``) and let ``g = grad R``.
``R^2 * Hess(log R) = R Hess(R) - g g^T =: M`` with

* ``M_tt = -b^2``,
* ``M_tx = a b' - a' b`` (the ``t`` terms cancel),
* ``M_xx = R (a'' + b'' t) - (a' + b' t)^2``.

Using ``b (a' + b' t) = b' R - (a b' - a' b)`` the determinant collapses to

    det M = R * N(t, x),
    N = 2 a' b b' - a b'^2 - b^2 a'' + t * b (b'^2 - b b'').

When ``b != 0`` on the box, ``M_tt < 0`` and ``M`` (hence the Hessian, as
``R > 0``) is negative semidefinite iff ``det M >= 0`` iff ``N >= 0``. ``N`` is
affine in ``t``, so ``N >= 0`` on ``[t_l, t_u] x [x_l, x_u]`` iff it holds at both
``t`` endpoints for every ``x``: an exact *if and only if* test, not a sufficient
one. With ``q = d0 + d1 x``, ``A = a1 d0 - a0 d1`` and ``B = b1 d0 - b0 d1``
(``alpha = a0 + a1 x``, ``beta = b0 + b1 x``) one has ``a' = A/q^2``,
``a'' = -2 A d1 / q^3`` and likewise for ``b``, so

    q^5 N = 2 A B beta - alpha B^2 + 2 A d1 beta^2 + t * beta (B^2 + 2 B d1 beta),

a quadratic in ``x`` for fixed ``t``. With ``q > 0`` on the box its sign is the
sign of ``N``, and the test is two exact quadratic minima over ``[x_l, x_u]``.
(The issue text writes the ``t`` coefficient as ``b'^2 - b b''``; the factor
``b`` is needed, and the sampled-eigenvalue test in
``test_2388_termwise_convexity.py`` checks the form used here.) ``log R`` is never
convex when ``b != 0`` (``M_tt < 0``), so only CONCAVE is ever certified.

Entropy blocks
--------------
``p * {c + sum_j rho_j log(kappa_j p / q_j)}`` with ``p`` and ``q_j`` affine and
positive on the box. Each ``p log(p / q)`` is the perspective of ``-log``, jointly
convex for ``p, q > 0``, and stays convex under the affine maps; ``p * (c + rho log
kappa)`` is affine. So the block is convex when every oriented weight is ``>= 0``
and concave when every one is ``<= 0`` (a log written ``log(q / p)`` contributes
``-rho``). ``chem`` is ten such blocks plus four affine rows.

Exactness and the proof box
---------------------------
Every coefficient is read from the expression as an exact dyadic rational
(``Fraction(float)``) and all arithmetic is exact; there is no interval Hessian,
tolerance or subdivision, and the answer is "proved" or "no answer". The premises
(``R > 0``, ``q > 0``, ``b != 0``, ``p > 0``, ``q_j > 0``) are decided by exact
endpoint tests over the box. The box is the declared box tightened by exact FBBT
over the model's *linear* rows (outward-rounded to floats), then widened outward
by :data:`PROOF_BOX_WIDEN`. Linear rows only, each relaxed by :data:`ROW_SLACK` in
row space, so the box contains every point that satisfies the linear rows to that
tolerance, which every LP relaxation and OA master point does: the relaxation's
tangent separation (``uniform_relax``'s DCP arm) may then take a tangent at such
a point. The widening covers a point that meets its variable bounds only to
tolerance, and the row slack one that meets its rows only to tolerance, such as
the one a local NLP returns; the convex-NLP certificate additionally refuses a
point outside the box (``solver._termwise_certificate_region``). Both only
enlarge the set the proof covers.

Gate
----
``DISCOPT_TERMWISE_CONVEXITY``, **default ON** (graduated on #2388's §5 panel; see
:func:`termwise_enabled`), ``=0`` opts out. Bound-changing: a proof sends a model
down the convex route and adds DCP tangents in the relaxation.
"""

from __future__ import annotations

import math
import os
from fractions import Fraction
from typing import Any, NamedTuple, Optional

import numpy as np

from discopt._flat_index import resolve_scalar_slot
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Expression,
    FunctionCall,
    IndexExpression,
    Model,
    UnaryOp,
    Variable,
)

from .lattice import Curvature, Sign

#: Relative/absolute outward widening of every proof-box bound: a bound ``v``
#: becomes ``v -/+ PROOF_BOX_WIDEN * max(1, |v|)``. It covers a point that meets
#: its *variable bounds* only to tolerance (an LP enforces bounds to ~1e-9).
PROOF_BOX_WIDEN = 1e-6

#: Row-space slack of the proof-box FBBT: each linear row ``a.x <= b`` is
#: propagated as ``a.x <= b + ROW_SLACK * max(1, |b|)`` (both sides of an
#: equality). The variable-space widening alone does not cover a point that
#: violates a *row* by ``eps``: that point can sit ``eps / |a_j|`` past an FBBT
#: bound, more after a chain of rows (PR #2390 review: ``eps = 1e-7`` with
#: ``|a_j| = 1e-3`` is 1e-4, a hundred times the widening). FBBT is sound for
#: the system it propagates, so on the relaxed rows the box contains, exactly,
#: every point within this row tolerance. Sized as Ipopt's default
#: ``constr_viol_tol`` (1e-4), far above LP and MILP feasibility tolerances.
ROW_SLACK = 1e-4

#: Extraction limits: a polynomial with more terms, or a node of higher degree,
#: is not one of the blocks this module certifies, so it abstains early.
_MAX_TERMS = 64
_MAX_DEGREE = 4
_MAX_NODES = 4096

#: Linear FBBT limits: rounds over the rows, and the total nonzeros beyond which
#: the declared box is used alone (a superset, so still sound).
_FBBT_ROUNDS = 3
_FBBT_MAX_NNZ = 50_000


#: Cache keys in the classifier's per-model cache dict.
_BOX_KEY = "__termwise_proof_box__"


def termwise_enabled() -> bool:
    """Whether the termwise certificates are active (``DISCOPT_TERMWISE_CONVEXITY``).

    **Default ON** since #2388's §5 panel; ``0``/``false``/``no``/``off`` opts
    out and restores the composition rules alone. The panel (74 vendored ``.nl`` +
    chem, arki0011-14, arki0019-21; 20 s; ON vs OFF, then 2 interleaved reps of
    the rows that differed): 0 bounds past an oracle over 32 checks; certified
    57 -> 61 (chem, arki0019-21, incumbents feasibility-verified at 1e-6); the
    certificate fires on none of the 74 vendored instances, whose 4 differing
    rows (cvxnonsep_nsig30/psig30, nvs05, tspn08; 0 upgrades) vary as much
    between OFF repetitions; wall over the 78 untouched rows 545.8 -> 541.7 s.
    Recorded in ``docs/dev/flag-retirement-audit.md``.
    """
    return os.environ.get("DISCOPT_TERMWISE_CONVEXITY", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


# ──────────────────────────────────────────────────────────────────────
# Exact polynomials and rational functions
# ──────────────────────────────────────────────────────────────────────
#
# A polynomial is ``{monomial: Fraction}``; a monomial is a sorted tuple of
# ``(slot, power)`` pairs (``()`` is the constant monomial). Zero coefficients are
# never stored. A rational function is a ``(numerator, denominator)`` pair.

Poly = dict[tuple, Fraction]
Rat = tuple[Poly, Poly]


class _Abstain(Exception):
    """The expression is outside the certified class; the certificate abstains."""


class _DeadlinePassed(Exception):
    """The classifier's deadline passed during the proof-box FBBT."""


def _p_const(c: Fraction) -> Poly:
    return {(): c} if c != 0 else {}


def _p_add(a: Poly, b: Poly, sign: int = 1) -> Poly:
    out = dict(a)
    for k, v in b.items():
        w = out.get(k, Fraction(0)) + sign * v
        if w == 0:
            out.pop(k, None)
        else:
            out[k] = w
    if len(out) > _MAX_TERMS:
        raise _Abstain("too many terms")
    return out


def _m_mul(m1: tuple, m2: tuple) -> tuple:
    acc: dict[int, int] = dict(m1)
    for s, e in m2:
        acc[s] = acc.get(s, 0) + e
    return tuple(sorted(acc.items()))


def _p_mul(a: Poly, b: Poly) -> Poly:
    out: Poly = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            k = _m_mul(k1, k2)
            if sum(e for _, e in k) > _MAX_DEGREE:
                raise _Abstain("degree too high")
            w = out.get(k, Fraction(0)) + v1 * v2
            if w == 0:
                out.pop(k, None)
            else:
                out[k] = w
    if len(out) > _MAX_TERMS:
        raise _Abstain("too many terms")
    return out


def _p_scale(a: Poly, c: Fraction) -> Poly:
    if c == 0:
        return {}
    return {k: v * c for k, v in a.items()}


def _p_const_value(a: Poly) -> Optional[Fraction]:
    """The value of a constant polynomial, else ``None``."""
    if not a:
        return Fraction(0)
    if len(a) == 1 and () in a:
        return a[()]
    return None


def _p_slots(a: Poly) -> set[int]:
    return {s for k in a for s, _ in k}


def _p_degree(a: Poly) -> int:
    return max((sum(e for _, e in k) for k in a), default=0)


def _r_normalize(num: Poly, den: Poly) -> Rat:
    c = _p_const_value(den)
    if c is not None:
        if c == 0:
            raise _Abstain("division by zero")
        return _p_scale(num, 1 / c), {(): Fraction(1)}
    return num, den


def _r_add(x: Rat, y: Rat, sign: int = 1) -> Rat:
    (n1, d1), (n2, d2) = x, y
    if d1 == d2:
        return _r_normalize(_p_add(n1, n2, sign), d1)
    return _r_normalize(_p_add(_p_mul(n1, d2), _p_mul(n2, d1), sign), _p_mul(d1, d2))


def _r_mul(x: Rat, y: Rat) -> Rat:
    return _r_normalize(_p_mul(x[0], y[0]), _p_mul(x[1], y[1]))


def _r_div(x: Rat, y: Rat) -> Rat:
    if not y[0]:
        raise _Abstain("division by zero")
    return _r_normalize(_p_mul(x[0], y[1]), _p_mul(x[1], y[0]))


def _exact_scalar(value: Any) -> Fraction:
    arr = np.asarray(value)
    if arr.ndim != 0 and arr.size != 1:
        raise _Abstain("non-scalar constant")
    v = float(arr.reshape(-1)[0])
    if not math.isfinite(v):
        raise _Abstain("non-finite constant")
    return Fraction(v)


def _children(node: Expression) -> tuple[Expression, ...]:
    if isinstance(node, BinaryOp):
        return (node.left, node.right)
    if isinstance(node, UnaryOp):
        return (node.operand,)
    return ()


def to_rational(expr: Expression, model: Model) -> Rat:
    """``expr`` as an exact rational function of scalar variable slots.

    Handles constants, scalar variables (and indexed scalar elements), ``neg``,
    ``+ - * /`` and ``**`` with a small nonnegative integer exponent. Anything
    else -- a :class:`~discopt.modeling.core.Parameter` included, whose value can
    change after the proof -- raises :class:`_Abstain`. Iterative, so a deep
    ``.nl`` chain cannot exhaust the recursion limit.
    """
    return _to_rational(expr, model, _MAX_NODES)


def _to_rational(expr: Expression, model: Model, max_nodes: int) -> Rat:
    memo: dict[int, Rat] = {}
    stack: list[tuple[Expression, bool]] = [(expr, False)]
    visits = 0
    while stack:
        node, expanded = stack.pop()
        if id(node) in memo:
            continue
        visits += 1
        if visits > max_nodes:
            raise _Abstain("expression too large")
        if not expanded:
            stack.append((node, True))
            for ch in _children(node):
                if id(ch) not in memo:
                    stack.append((ch, False))
            continue
        memo[id(node)] = _rational_node(node, model, memo)
    return memo[id(expr)]


def _rational_node(node: Expression, model: Model, memo: dict[int, Rat]) -> Rat:
    one = {(): Fraction(1)}
    if isinstance(node, Constant):
        return _p_const(_exact_scalar(node.value)), one
    if isinstance(node, Variable):
        if node.size != 1:
            raise _Abstain("array variable")
        return {((model._flat_var_offset(node), 1),): Fraction(1)}, one
    if isinstance(node, IndexExpression):
        slot = resolve_scalar_slot(node, model)
        if slot is None:
            raise _Abstain("non-scalar index")
        return {((slot, 1),): Fraction(1)}, one
    if isinstance(node, UnaryOp):
        if node.op != "neg":
            raise _Abstain(f"unary {node.op}")
        n, d = memo[id(node.operand)]
        return _p_scale(n, Fraction(-1)), d
    if isinstance(node, BinaryOp):
        if node.op == "**":
            base = memo[id(node.left)]
            e = _p_const_value(memo[id(node.right)][0]) if memo[id(node.right)][1] == one else None
            if e is None or e.denominator != 1 or not 0 <= e <= _MAX_DEGREE:
                raise _Abstain("non-integer power")
            out: Rat = (one, one)
            for _ in range(int(e)):
                out = _r_mul(out, base)
            return out
        lhs, rhs = memo[id(node.left)], memo[id(node.right)]
        if node.op == "+":
            return _r_add(lhs, rhs)
        if node.op == "-":
            return _r_add(lhs, rhs, -1)
        if node.op == "*":
            return _r_mul(lhs, rhs)
        if node.op == "/":
            return _r_div(lhs, rhs)
        raise _Abstain(f"binary {node.op}")
    raise _Abstain(type(node).__name__)


# ──────────────────────────────────────────────────────────────────────
# Proof box
# ──────────────────────────────────────────────────────────────────────


def _widen_down(v: float) -> float:
    if not math.isfinite(v):
        return v
    return float(np.nextafter(v - PROOF_BOX_WIDEN * max(1.0, abs(v)), -np.inf))


def _widen_up(v: float) -> float:
    if not math.isfinite(v):
        return v
    return float(np.nextafter(v + PROOF_BOX_WIDEN * max(1.0, abs(v)), np.inf))


def proof_box(model: Model, cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """The (widened) box the certificates are proved on, memoized in ``cache``.

    Declared bounds tightened by :func:`_fbbt` (exact, linear rows only), every
    finite bound then widened outward by :data:`PROOF_BOX_WIDEN`. The box contains
    every point that satisfies the linear rows, so a proof on it covers both the
    feasible set and every LP relaxation point.
    """
    cached = cache.get(_BOX_KEY)
    if cached is not None:
        return cached  # type: ignore[no-any-return]
    n = sum(v.size for v in model._variables)
    lb = np.empty(n, dtype=np.float64)
    ub = np.empty(n, dtype=np.float64)
    off = 0
    for v in model._variables:
        lb[off : off + v.size] = np.asarray(v.lb, dtype=np.float64).reshape(-1)
        ub[off : off + v.size] = np.asarray(v.ub, dtype=np.float64).reshape(-1)
        off += v.size
    # Memoized on the model too, keyed on its current declared box and row count,
    # since many callers classify with a fresh cache dict. A changed bound or an
    # added row changes the key, so a stale box is never reused.
    # The key holds the constraint objects themselves and compares them by
    # identity: a presolve pass can replace a row in place with the same count
    # (``solvers/_root_presolve.py`` swaps in a coefficient-tightened row that is
    # valid only for integer points), and a box memoized across that swap would
    # be stale. Holding the objects keeps their identities from being reused.
    key = (n, lb.tobytes(), ub.tobytes())
    rows = tuple(model._constraints)
    memo = getattr(model, "_termwise_proof_box_memo", None)
    if (
        memo is not None
        and memo[0] == key
        and len(memo[1]) == len(rows)
        and all(a is b for a, b in zip(memo[1], rows))
    ):
        cache[_BOX_KEY] = memo[2]
        return memo[2]  # type: ignore[no-any-return]
    # The solver's 9.999e19 "default bound" is infinity, not a finite endpoint.
    lb = np.where(lb <= -1e19, -np.inf, lb)
    ub = np.where(ub >= 1e19, np.inf, ub)
    from .rules import _DEADLINE_KEY

    try:
        fb = _fbbt(model, n, lb, ub, cache.get(_DEADLINE_KEY))
    except _DeadlinePassed:
        # Declared box, and not memoized: a later classification with time left
        # computes the tight box instead of reusing this looser one.
        return (
            np.array([_widen_down(float(v)) for v in lb], dtype=np.float64),
            np.array([_widen_up(float(v)) for v in ub], dtype=np.float64),
        )
    if fb is not None:
        lb, ub = fb
    box = (
        np.array([_widen_down(float(v)) for v in lb], dtype=np.float64),
        np.array([_widen_up(float(v)) for v in ub], dtype=np.float64),
    )
    cache[_BOX_KEY] = box
    try:
        setattr(model, "_termwise_proof_box_memo", (key, rows, box))
    except AttributeError:
        pass  # a model that cannot carry the memo recomputes the box
    return box


#: Set on a model once a termwise rule (or the proof-box sign shortcut) has
#: contributed to one of its verdicts; read by :func:`certificate_region`.
#: Attribute on a model holding the :class:`ProofRegion` its convexity verdicts
#: rest on, recorded when the proof is made; read by :func:`certificate_region`.
_REGION_ATTR = "_termwise_proof_region"

_DECLARED_KEY = "__termwise_declared_box__"


class ProofRegion(NamedTuple):
    """The set a model-level convexity verdict holds on (PR #2390 review).

    ``lo <= x <= hi`` (the declared box widened by :data:`PROOF_BOX_WIDEN`,
    intersected with :func:`proof_box` when that was used) and ``A x <= b`` (the
    linear rows relaxed by :data:`ROW_SLACK`, equalities as two inequalities,
    from ``LinearContext.relaxed_rows``). Sign premises proved by the LP pair hold
    on the polyhedron, not on the box, so a tangent anchor is checked against both.
    """

    lo: np.ndarray
    hi: np.ndarray
    A: Any
    b: np.ndarray

    def contains(self, x: np.ndarray) -> bool:
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.shape != self.lo.shape:
            return False
        if np.any(x < self.lo) or np.any(x > self.hi):
            return False
        if self.A.shape[0] == 0:
            return True
        return bool(np.all(self.A @ x <= self.b))


def declared_box(model: Model, cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """The declared bounds widened by :data:`PROOF_BOX_WIDEN`, memoized in ``cache``.

    The box the termwise rules use when no ``LinearContext`` is in the cache: a
    bare ``classify_expr(expr, model)`` stays box-only, so its verdict holds on
    every sub-box of the declared one (``uniform_relax._dcp`` evaluates it on node
    boxes; PR #2390 review).
    """
    cached = cache.get(_DECLARED_KEY)
    if cached is not None:
        return cached  # type: ignore[no-any-return]
    n = sum(v.size for v in model._variables)
    lb = np.empty(n, dtype=np.float64)
    ub = np.empty(n, dtype=np.float64)
    off = 0
    for v in model._variables:
        lb[off : off + v.size] = np.asarray(v.lb, dtype=np.float64).reshape(-1)
        ub[off : off + v.size] = np.asarray(v.ub, dtype=np.float64).reshape(-1)
        off += v.size
    lb = np.where(lb <= -1e19, -np.inf, lb)
    ub = np.where(ub >= 1e19, np.inf, ub)
    box = (
        np.array([_widen_down(float(v)) for v in lb], dtype=np.float64),
        np.array([_widen_up(float(v)) for v in ub], dtype=np.float64),
    )
    cache[_DECLARED_KEY] = box
    return box


def record_proof_use(model: Model, cache: dict) -> None:
    """Record on ``model`` the :class:`ProofRegion` a verdict now rests on.

    Called when a model-level classification (a ``LinearContext`` in ``cache``)
    proves something the declared box alone does not: a termwise rule, a sign on
    the proof box, or a strict sign from the LP pair over the relaxed rows. The
    region is the widened declared box, intersected with the proof box when this
    classification computed one, and the relaxed linear rows. A no-op without a
    ``LinearContext`` (a box-only verdict needs no region).
    """
    from .rules import _LINEAR_CONTEXT_KEY

    ctx = cache.get(_LINEAR_CONTEXT_KEY)
    if ctx is None:
        return
    lo, hi = declared_box(model, cache)
    pb = cache.get(_BOX_KEY)
    if pb is not None:
        lo, hi = np.maximum(lo, pb[0]), np.minimum(hi, pb[1])
    A, b = ctx.relaxed_rows()
    try:
        setattr(model, _REGION_ATTR, ProofRegion(lo, hi, A, b))
    except AttributeError:
        pass  # a model that cannot carry the record is never handed a proof here


def clear_proof_use(model: Model) -> None:
    """Forget the recorded region (a model-level classification starts afresh)."""
    model.__dict__.pop(_REGION_ATTR, None)


def certificate_region(model: Model, n: int) -> Optional[ProofRegion]:
    """The :class:`ProofRegion` a tangent anchor must lie in, or ``None``.

    ``None`` when no verdict on ``model`` rests on more than its declared box:
    nothing changes for it. Otherwise the region recorded when the proof was made
    (not recomputed, so it cannot drift if the model changes later). The convex
    certificate, the OA cut generators and the per-node convex bound refuse or
    drop a tangent anchored outside it. ``n`` is the caller's variable count; a
    mismatch raises :class:`ValueError`, which the callers treat as "refuse".
    """
    region = getattr(model, _REGION_ATTR, None)
    if region is None:
        return None
    if region.lo.size != n:
        raise ValueError(f"proof region has {region.lo.size} entries, caller has {n}")
    return region  # type: ignore[no-any-return]


def _fbbt(
    model: Model, n: int, lb: np.ndarray, ub: np.ndarray, deadline: Optional[float] = None
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Exact FBBT over the model's *linear* rows only, or ``None``.

    Linear rows only, each relaxed by :data:`ROW_SLACK` in row space, so the box
    contains every point that satisfies the linear rows to that tolerance and the
    declared bounds -- not only the feasible set. That is what makes
    a proof on it usable by the relaxation: a relaxation point satisfies the
    linear rows (to tolerance, covered by :data:`ROW_SLACK`) but not the
    nonlinear ones, so a box tightened through a nonlinear row could exclude the
    very point a tangent is taken at. Each row's activity bounds are computed in
    exact rational arithmetic and every new bound is rounded outward to a float.
    ``None`` when the rows exceed :data:`_FBBT_MAX_NNZ` or a row proves the box
    empty (no proof is drawn from a contradiction). When the classifier's
    ``deadline`` (a ``time.perf_counter()`` stamp) passes mid-sweep, it raises
    :class:`_DeadlinePassed` and :func:`proof_box` uses the declared box, a
    superset, so the proof is only looser. Measured: 1.1 s on
    ``arki0011`` (19,314 variables, 17,430 rows), 0.12 s on ``arki0021``.
    """
    import time

    from discopt.modeling.core import Constraint

    rows: list[tuple[list[tuple[int, Fraction]], Optional[Fraction], Optional[Fraction]]] = []
    nnz = 0
    for c in model._constraints:
        if not isinstance(c, Constraint) or c.sense not in ("<=", ">=", "=="):
            continue
        aff = _exact_affine(c.body, model)
        if aff is None:
            continue
        terms, const = aff
        if not terms:
            continue
        try:
            rhs = _exact_scalar(c.rhs) - const
        except _Abstain:
            continue
        slack = Fraction(ROW_SLACK) * max(Fraction(1), abs(rhs))
        lo_r = rhs - slack if c.sense in (">=", "==") else None
        hi_r = rhs + slack if c.sense in ("<=", "==") else None
        rows.append((list(terms.items()), lo_r, hi_r))
        nnz += len(terms)
        if nnz > _FBBT_MAX_NNZ:
            return None
    if not rows:
        return lb, ub
    lb = lb.copy()
    ub = ub.copy()
    for _ in range(_FBBT_ROUNDS):
        changed = False
        for row_terms, lo_r, hi_r in rows:
            if deadline is not None and time.perf_counter() > deadline:
                raise _DeadlinePassed
            # min/max activity: finite part + count of infinite contributions.
            amin, amax = Fraction(0), Fraction(0)
            ninf_min = ninf_max = 0
            for j, a in row_terms:
                lo_j, hi_j = float(lb[j]), float(ub[j])
                e_min, e_max = (lo_j, hi_j) if a > 0 else (hi_j, lo_j)
                if math.isfinite(e_min):
                    amin += a * Fraction(e_min)
                else:
                    ninf_min += 1
                if math.isfinite(e_max):
                    amax += a * Fraction(e_max)
                else:
                    ninf_max += 1
            if lo_r is not None and ninf_max == 0 and amax < lo_r:
                return None
            if hi_r is not None and ninf_min == 0 and amin > hi_r:
                return None
            for j, a in row_terms:
                lo_j, hi_j = float(lb[j]), float(ub[j])
                e_min, e_max = (lo_j, hi_j) if a > 0 else (hi_j, lo_j)
                # Activity of the other terms, leaving out x_j's contribution.
                if math.isfinite(e_min):
                    rest_min_inf = ninf_min
                    rest_min = amin - a * Fraction(e_min)
                else:
                    rest_min_inf = ninf_min - 1
                    rest_min = amin
                if math.isfinite(e_max):
                    rest_max_inf = ninf_max
                    rest_max = amax - a * Fraction(e_max)
                else:
                    rest_max_inf = ninf_max - 1
                    rest_max = amax
                # a x_j <= hi_r - rest_min ; a x_j >= lo_r - rest_max
                cand_hi = cand_lo = None
                if hi_r is not None and rest_min_inf == 0:
                    v = (hi_r - rest_min) / a
                    if a > 0:
                        cand_hi = v
                    else:
                        cand_lo = v
                if lo_r is not None and rest_max_inf == 0:
                    v = (lo_r - rest_max) / a
                    if a > 0:
                        cand_lo = v if cand_lo is None else max(cand_lo, v)
                    else:
                        cand_hi = v if cand_hi is None else min(cand_hi, v)
                if cand_lo is not None:
                    f = _round_down(cand_lo)
                    if f > lb[j]:
                        lb[j] = f
                        changed = True
                if cand_hi is not None:
                    f = _round_up(cand_hi)
                    if f < ub[j]:
                        ub[j] = f
                        changed = True
                if lb[j] > ub[j]:
                    return None
        if not changed:
            break
    return lb, ub


def _round_down(v: Fraction) -> float:
    """The largest float ``<= v`` (``-inf`` below the float range)."""
    try:
        f = float(v)
    except OverflowError:  # |v| beyond the float range (PR #2390 review)
        return float(np.finfo(np.float64).max) if v > 0 else -math.inf
    if Fraction(f) > v:
        f = float(np.nextafter(f, -np.inf))
    return f


def _round_up(v: Fraction) -> float:
    """The smallest float ``>= v`` (``+inf`` above the float range)."""
    try:
        f = float(v)
    except OverflowError:
        return math.inf if v > 0 else -float(np.finfo(np.float64).max)
    if Fraction(f) < v:
        f = float(np.nextafter(f, np.inf))
    return f


def _exact_affine(expr: Expression, model: Model) -> Optional[tuple[dict[int, Fraction], Fraction]]:
    """``expr`` as exact ``({slot: coeff}, const)`` when it is affine, else ``None``.

    Iterative and size-unbounded (an ``.nl`` linear row is one deep ``+`` chain
    of thousands of terms); only ``+ - neg`` and multiplication/division by a
    constant are followed.
    """
    from discopt.modeling.core import Parameter

    terms: dict[int, Fraction] = {}
    const = Fraction(0)
    stack: list[tuple[Expression, Fraction]] = [(expr, Fraction(1))]
    try:
        while stack:
            node, w = stack.pop()
            if isinstance(node, Constant):
                const += w * _exact_scalar(node.value)
            elif isinstance(node, Parameter):
                return None
            elif isinstance(node, Variable):
                if node.size != 1:
                    return None
                j = model._flat_var_offset(node)
                terms[j] = terms.get(j, Fraction(0)) + w
            elif isinstance(node, IndexExpression):
                slot = resolve_scalar_slot(node, model)
                if slot is None:
                    return None
                terms[slot] = terms.get(slot, Fraction(0)) + w
            elif isinstance(node, UnaryOp) and node.op == "neg":
                stack.append((node.operand, -w))
            elif isinstance(node, BinaryOp) and node.op in ("+", "-"):
                stack.append((node.left, w))
                stack.append((node.right, w if node.op == "+" else -w))
            elif isinstance(node, BinaryOp) and node.op == "*" and isinstance(node.left, Constant):
                stack.append((node.right, w * _exact_scalar(node.left.value)))
            elif isinstance(node, BinaryOp) and node.op == "*" and isinstance(node.right, Constant):
                stack.append((node.left, w * _exact_scalar(node.right.value)))
            elif isinstance(node, BinaryOp) and node.op == "/" and isinstance(node.right, Constant):
                d = _exact_scalar(node.right.value)
                if d == 0:
                    return None
                stack.append((node.left, w / d))
            else:
                return None
    except _Abstain:
        return None
    return {j: a for j, a in terms.items() if a != 0}, const


def _exact_interval(box: tuple[np.ndarray, np.ndarray], slot: int) -> tuple[Fraction, Fraction]:
    lo, hi = float(box[0][slot]), float(box[1][slot])
    if not (math.isfinite(lo) and math.isfinite(hi)) or not lo < hi:
        # Infinite or degenerate: the endpoint tests below need a finite,
        # nondegenerate box.
        raise _Abstain("box not finite and nondegenerate")
    return Fraction(lo), Fraction(hi)


def _affine_min_max(p: Poly, box: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    """Exact ``(min, max)`` of an affine ``p`` over the box, as floats rounded
    outward only in that an infinite contribution is reported as ``-/+inf``."""
    lo = Fraction(0)
    hi = Fraction(0)
    lo_inf = hi_inf = False
    for k, c in p.items():
        if k == ():
            lo += c
            hi += c
            continue
        if len(k) != 1 or k[0][1] != 1:
            raise _Abstain("not affine")
        s = k[0][0]
        a, b = float(box[0][s]), float(box[1][s])
        for which, end in ((0, a if c > 0 else b), (1, b if c > 0 else a)):
            if not math.isfinite(end):
                if which == 0:
                    lo_inf = True
                else:
                    hi_inf = True
                continue
            if which == 0:
                lo += c * Fraction(end)
            else:
                hi += c * Fraction(end)
    return (-math.inf if lo_inf else lo), (math.inf if hi_inf else hi)  # type: ignore[return-value]


def _affine_strictly_positive(p: Poly, box: tuple[np.ndarray, np.ndarray]) -> bool:
    lo, _ = _affine_min_max(p, box)
    return lo > 0


def affine_sign_on_box(
    expr: Expression, model: Model, box: tuple[np.ndarray, np.ndarray]
) -> Optional[Sign]:
    """The exact sign of an affine ``expr`` over ``box``, else ``None``.

    ``None`` when ``expr`` is not affine. ``Sign.UNKNOWN`` when the box does not
    decide it. Only a strict sign is meant to be used as a premise.
    """
    try:
        num, den = to_rational(expr, model)
    except _Abstain:
        return None
    if den != {(): Fraction(1)} or not _is_affine_poly(num):
        return None
    if not _p_slots(num):
        return None
    lo, hi = _affine_min_max(num, box)
    if lo > 0:
        return Sign.POS
    if hi < 0:
        return Sign.NEG
    return Sign.UNKNOWN


# ──────────────────────────────────────────────────────────────────────
# Rational-log blocks
# ──────────────────────────────────────────────────────────────────────


def _quad_min_nonneg(c2: Fraction, c1: Fraction, c0: Fraction, lo: Fraction, hi: Fraction) -> bool:
    """Whether ``c2 x^2 + c1 x + c0 >= 0`` for every ``x`` in ``[lo, hi]`` (exact)."""

    def val(x: Fraction) -> Fraction:
        return (c2 * x + c1) * x + c0

    if val(lo) < 0 or val(hi) < 0:
        return False
    if c2 > 0:
        v = -c1 / (2 * c2)
        if lo < v < hi and val(v) < 0:
            return False
    return True


def _coeff(p: Poly, mono: tuple) -> Fraction:
    return p.get(mono, Fraction(0))


def rational_log_concave(arg: Expression, model: Model, box_fn: Any) -> bool:
    """Whether ``log(arg)`` is proved jointly concave on ``box`` (exact test).

    ``arg`` must be ``(alpha(x) + beta(x) t) / (d0 + d1 x)`` in exactly two
    variables with ``alpha``, ``beta`` affine. ``box_fn()`` returns the proof
    box; it is called only once the shape matches. ``False`` is "no proof", not a
    claim of nonconcavity.
    """
    try:
        num, den = to_rational(arg, model)
        return _rational_log_concave(num, den, box_fn)
    except _Abstain:
        return False


def _rational_log_concave(num: Poly, den: Poly, box_fn: Any) -> bool:
    slots = _p_slots(num) | _p_slots(den)
    if len(slots) != 2:
        raise _Abstain("not a two-variable block")
    den_slots = _p_slots(den)
    if len(den_slots) > 1 or _p_degree(den) > 1:
        raise _Abstain("denominator not affine in one variable")
    orders = [tuple(slots - den_slots) + tuple(den_slots)] if den_slots else []
    if not den_slots:
        s1, s2 = sorted(slots)
        orders = [(s1, s2), (s2, s1)]
    box = box_fn()
    return any(_rational_log_concave_ordered(num, den, t, x, box) for t, x in orders)


def _rational_log_concave_ordered(
    num: Poly, den: Poly, t: int, x: int, box: tuple[np.ndarray, np.ndarray]
) -> bool:
    mt, mx, mtx = ((t, 1),), ((x, 1),), tuple(sorted(((t, 1), (x, 1))))
    allowed = {(), mt, mx, mtx}
    if any(k not in allowed for k in num):
        return False
    a0, a1 = _coeff(num, ()), _coeff(num, mx)
    b0, b1 = _coeff(num, mt), _coeff(num, mtx)
    d0, d1 = _coeff(den, ()), _coeff(den, mx)
    tl, tu = _exact_interval(box, t)
    xl, xu = _exact_interval(box, x)

    # q != 0 with one sign on [xl, xu]; orient so that q > 0.
    q_l, q_u = d0 + d1 * xl, d0 + d1 * xu
    if q_l > 0 and q_u > 0:
        pass
    elif q_l < 0 and q_u < 0:
        a0, a1, b0, b1, d0, d1 = -a0, -a1, -b0, -b1, -d0, -d1
    else:
        return False
    # b != 0 on the box: beta = b0 + b1 x keeps one strict sign on [xl, xu].
    be_l, be_u = b0 + b1 * xl, b0 + b1 * xu
    if not ((be_l > 0 and be_u > 0) or (be_l < 0 and be_u < 0)):
        return False
    # R > 0 on the box: the bilinear numerator alpha + beta t is positive at the
    # four vertices (a bilinear function attains its box extrema at vertices).
    for tv in (tl, tu):
        for xv in (xl, xu):
            if a0 + a1 * xv + (b0 + b1 * xv) * tv <= 0:
                return False
    big_a = a1 * d0 - a0 * d1
    big_b = b1 * d0 - b0 * d1
    # q^5 N as c2 x^2 + c1 x + c0 for fixed t, with alpha = a0 + a1 x and
    # beta = b0 + b1 x:
    #   2AB*beta - B^2*alpha + 2A d1 beta^2 + t*(B^2 beta + 2B d1 beta^2).
    for tv in (tl, tu):
        k_beta = 2 * big_a * big_b + tv * big_b * big_b  # coefficient of beta
        k_beta2 = 2 * big_a * d1 + tv * 2 * big_b * d1  # coefficient of beta^2
        k_alpha = -big_b * big_b  # coefficient of alpha
        c2 = k_beta2 * b1 * b1
        c1 = k_beta * b1 + k_beta2 * 2 * b0 * b1 + k_alpha * a1
        c0 = k_beta * b0 + k_beta2 * b0 * b0 + k_alpha * a0
        if not _quad_min_nonneg(c2, c1, c0, xl, xu):
            return False
    return True


# ──────────────────────────────────────────────────────────────────────
# Entropy blocks
# ──────────────────────────────────────────────────────────────────────


def _is_affine_poly(p: Poly) -> bool:
    return all(k == () or (len(k) == 1 and k[0][1] == 1) for k in p)


def _proportional(a: Poly, b: Poly) -> Optional[Fraction]:
    """``k`` with ``a == k * b`` exactly (``b`` nonconstant), else ``None``."""
    if not b or set(a) != set(b):
        return None
    k0 = None
    for m, v in b.items():
        k = a[m] / v
        if k0 is None:
            k0 = k
        elif k != k0:
            return None
    return k0


def _log_sum_terms(expr: Expression, model: Model) -> list[tuple[Fraction, Optional[Expression]]]:
    """``expr`` as ``[(weight, log_arg_or_None)]``, ``None`` marking a constant.

    Accepts sums/differences/negations/constant multiples of constants and
    ``log(...)`` calls; anything else raises :class:`_Abstain`.
    """
    out: list[tuple[Fraction, Optional[Expression]]] = []
    stack: list[tuple[Expression, Fraction]] = [(expr, Fraction(1))]
    while stack:
        node, w = stack.pop()
        if len(out) > _MAX_TERMS:
            raise _Abstain("too many log terms")
        if isinstance(node, Constant):
            out.append((w * _exact_scalar(node.value), None))
        elif isinstance(node, FunctionCall) and node.func_name == "log" and len(node.args) == 1:
            out.append((w, node.args[0]))
        elif isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((node.operand, -w))
        elif isinstance(node, BinaryOp) and node.op in ("+", "-"):
            stack.append((node.left, w))
            stack.append((node.right, w if node.op == "+" else -w))
        elif isinstance(node, BinaryOp) and node.op == "*" and isinstance(node.left, Constant):
            stack.append((node.right, w * _exact_scalar(node.left.value)))
        elif isinstance(node, BinaryOp) and node.op == "*" and isinstance(node.right, Constant):
            stack.append((node.left, w * _exact_scalar(node.right.value)))
        else:
            raise _Abstain("not a weighted log sum")
    return out


def entropy_block_curvature(expr: Expression, model: Model, box_fn: Any) -> Optional[Curvature]:
    """CONVEX/CONCAVE for a proved entropy block ``p * S``, else ``None``.

    ``expr`` is a product ``p * S`` (either order) with ``p`` affine and
    ``S = c + sum_j rho_j log(N_j / D_j)``, every log argument a ratio of affine
    forms one of which is proportional to ``p``. With ``p > 0`` and the other
    affine form (scaled by the proportionality constant) ``> 0`` on the box, each
    term is ``+/- rho_j`` times a relative entropy plus an affine term.
    """
    if not (isinstance(expr, BinaryOp) and expr.op == "*"):
        return None
    for p_side, s_side in ((expr.left, expr.right), (expr.right, expr.left)):
        try:
            verdict = _entropy_block(p_side, s_side, model, box_fn)
        except _Abstain:
            verdict = None
        if verdict is not None:
            return verdict
    return None


def _entropy_block(
    p_expr: Expression, s_expr: Expression, model: Model, box_fn: Any
) -> Optional[Curvature]:
    # The log test first (#2894): it reads ``s_expr``'s sum only, while ``to_rational``
    # expands ``p_expr``, and a chain of N products asks for all of its prefixes. On
    # MINLPLib ``johnall``, which has no log, those expansions took 10 of 30 s.
    terms = _log_sum_terms(s_expr, model)
    if not any(arg is not None and w != 0 for w, arg in terms):
        return None
    p_num, p_den = to_rational(p_expr, model)
    if p_den != {(): Fraction(1)} or not _is_affine_poly(p_num) or not _p_slots(p_num):
        return None
    box = box_fn()
    # Orient p > 0 (p * S == (-p) * (-S)).
    flip = 1
    if _affine_strictly_positive(p_num, box):
        p = p_num
    elif _affine_strictly_positive(_p_scale(p_num, Fraction(-1)), box):
        p, flip = _p_scale(p_num, Fraction(-1)), -1
    else:
        return None
    signs: set[int] = set()
    for w, arg in terms:
        if arg is None:
            continue
        w = flip * w
        n, d = to_rational(arg, model)
        if not (_is_affine_poly(n) and _is_affine_poly(d)):
            return None
        kn = _proportional(n, p)
        kd = _proportional(d, p)
        if kn is not None and kd is not None:
            # log of the constant kn / kd: affine contribution, defined only when
            # kn / kd > 0 (PR #2390 review: ``log((-p) / p)`` was accepted).
            if kn * kd <= 0:
                return None
            continue
        if w == 0:
            # A zero weight contributes nothing, but the log must still be
            # defined on the box (PR #2390 review): its argument n / d > 0.
            if not (
                (_affine_strictly_positive(n, box) and _affine_strictly_positive(d, box))
                or (
                    _affine_strictly_positive(_p_scale(n, Fraction(-1)), box)
                    and _affine_strictly_positive(_p_scale(d, Fraction(-1)), box)
                )
            ):
                return None
            continue
        if kn is not None:
            # log(kn p / d) = log(p / (d/kn)) [+ 0]: w * p log(p / q), q = d/kn
            q = _p_scale(d, 1 / kn)
            sign = 1 if w > 0 else -1
        elif kd is not None:
            # log(n / (kd p)) = -log(p / (n/kd)): -w * p log(p / q), q = n/kd
            q = _p_scale(n, 1 / kd)
            sign = -1 if w > 0 else 1
        else:
            return None
        if not _affine_strictly_positive(q, box):
            return None
        signs.add(sign)
    if not signs:
        return None  # affine: the walker's own rules already cover it
    if signs == {1}:
        return Curvature.CONVEX
    if signs == {-1}:
        return Curvature.CONCAVE
    return None


# ──────────────────────────────────────────────────────────────────────
# Log of a product and CES aggregators (arki0011-0014)
# ──────────────────────────────────────────────────────────────────────


def _flatten_mul(expr: Expression) -> list[Expression]:
    out: list[Expression] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, BinaryOp) and node.op == "*":
            stack.append(node.left)
            stack.append(node.right)
        else:
            out.append(node)
    return out


def _const_value(expr: Expression) -> Optional[float]:
    if isinstance(expr, Constant):
        arr = np.asarray(expr.value)
        if arr.size == 1:
            v = float(arr.reshape(-1)[0])
            if math.isfinite(v):
                return v
    return None


def log_product_concave(arg: Expression, model: Model, info_of: Any) -> bool:
    """Whether ``log(arg)`` is concave because ``arg`` is a product of positives.

    ``log(c * prod_i f_i^{p_i}) = log c + sum_i p_i log f_i`` for ``c > 0`` and every
    ``f_i > 0``. Each ``p_i log f_i`` with ``p_i > 0`` is concave when ``f_i`` is
    concave (``log`` is concave and nondecreasing), so the sum is. ``info_of(e)``
    returns the classifier's :class:`ExprInfo` for ``e``; the strict sign of each
    factor is the classifier's own (box- and linear-row-refined) sign. Covers
    arki0011's ``log(x * y)``, which the walker leaves UNKNOWN because ``x * y`` is
    bilinear.
    """
    from .lattice import is_pos

    factors = _flatten_mul(arg)
    if len(factors) < 2:
        return False
    nonconst = 0
    for f in factors:
        c = _const_value(f)
        if c is not None:
            if c <= 0:
                return False
            continue
        base, p = f, 1.0
        if isinstance(f, BinaryOp) and f.op == "**":
            pv = _const_value(f.right)
            if pv is None:
                return False
            base, p = f.left, pv
        if p <= 0:
            return False
        info = info_of(base)
        if not is_pos(info.sign):
            return False
        if info.curvature not in (Curvature.CONCAVE, Curvature.AFFINE):
            return False
        nonconst += 1
    return nonconst >= 1


def _sum_terms(expr: Expression) -> Optional[list[Expression]]:
    """``expr`` as a list of ``+``-terms, or ``None`` when a ``-`` or negation
    appears (a subtracted term would break the positivity the rule needs)."""
    out: list[Expression] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, BinaryOp) and node.op == "+":
            stack.append(node.left)
            stack.append(node.right)
        elif isinstance(node, UnaryOp) or (isinstance(node, BinaryOp) and node.op == "-"):
            return None
        else:
            out.append(node)
    return out


def ces_parts(expr: Expression) -> Optional[tuple[Fraction, list[Expression]]]:
    """``(q, [h_i])`` when ``expr`` is ``(sum_i h_i) ** (-q)`` with ``q > 0``, or
    ``k / sum_i h_i`` (``q = 1``, ``k > 0``; a positive scale preserves
    concavity, so ``k`` plays no part in the test); else ``None``. ``q`` is the
    exact dyadic value of the exponent."""
    if isinstance(expr, BinaryOp) and expr.op == "**":
        e = _const_value(expr.right)
        if e is None or e >= 0:
            return None
        terms = _sum_terms(expr.left)
        q = -Fraction(e)
    elif isinstance(expr, BinaryOp) and expr.op == "/":
        k = _const_value(expr.left)
        if k is None or k <= 0:
            return None
        terms = _sum_terms(expr.right)
        q = Fraction(1)
    else:
        return None
    if not terms or len(terms) < 2:
        return None
    return q, terms


def ces_term_powers(
    term: Expression, info_of: Any
) -> Optional[tuple[float, list[tuple[Expression, Fraction]]]]:
    """``(a, [(b_j, e_j)])`` for ``term = a * prod_j b_j ** e_j`` with ``a > 0``,
    every ``e_j < 0`` and every base affine and strictly positive; ``(a, [])`` for
    a positive constant; else ``None``."""
    from .lattice import is_pos

    a = 1.0
    powers: list[tuple[Expression, Fraction]] = []
    for f in _flatten_mul(term):
        cv = _const_value(f)
        if cv is not None:
            if cv <= 0:
                return None
            a *= cv
            continue
        if not (isinstance(f, BinaryOp) and f.op == "**"):
            return None
        p = _const_value(f.right)
        if p is None or p >= 0:
            return None
        info = info_of(f.left)
        if info.curvature != Curvature.AFFINE or not is_pos(info.sign):
            return None
        powers.append((f.left, Fraction(p)))
    return a, powers


def ces_concave(expr: Expression, model: Model, info_of: Any) -> bool:
    """Whether ``expr = (sum_i h_i) ** (-q)`` (``q > 0``) is concave, exactly.

    Write ``rho = 1/q`` and ``h_i = a_i * prod_j b_j^{e_j}`` (``a_i > 0``,
    ``e_j < 0``, ``b_j`` affine and positive). Then ``h_i = a_i g_i^{-rho}`` with
    ``g_i = prod_j b_j^{-e_j q}``, and ``expr = (sum_i a_i g_i^{-rho})^{-1/rho}``
    is the CES aggregator of the ``g_i``, concave and nondecreasing in each
    ``g_i > 0`` for ``rho > 0`` (it is positively homogeneous of degree one and
    quasi-concave; for ``rho = 1`` it is the parallel sum, ``1/n`` times the
    harmonic mean; Boyd & Vandenberghe §3.1.5, exercise 3.18). Each ``g_i`` is a
    weighted geometric mean of affine positives, concave iff its exponents
    ``-e_j q`` sum to at most 1. That sum is decided in exact arithmetic on the
    dyadic exponents, so a model whose float exponents overshoot (arki0011's
    ``0.45 + 0.55`` is ``1 + 5.6e-17`` in binary64) is refused here; the
    equality-relaxation route (``eq_relax``) handles it by over-estimation. A
    ``k / g`` term with ``g`` concave positive is accepted for ``q = 1`` (its
    ``g_i`` is ``g/k``). Covers arki0011-0014's CES rows.
    """
    from .lattice import is_pos

    parts = ces_parts(expr)
    if parts is None:
        return False
    q, terms = parts
    for t in terms:
        if q == 1 and isinstance(t, BinaryOp) and t.op == "/":
            k = _const_value(t.left)
            if k is None or k <= 0:
                return False
            info = info_of(t.right)
            if not (is_pos(info.sign) and info.curvature in (Curvature.CONCAVE, Curvature.AFFINE)):
                return False
            continue
        tp = ces_term_powers(t, info_of)
        if tp is None:
            return False
        if q * sum(-e for _, e in tp[1]) > 1:
            return False
    return True


__all__ = [
    "PROOF_BOX_WIDEN",
    "ROW_SLACK",
    "ProofRegion",
    "certificate_region",
    "clear_proof_use",
    "declared_box",
    "record_proof_use",
    "log_product_concave",
    "ces_concave",
    "ces_parts",
    "ces_term_powers",
    "entropy_block_curvature",
    "proof_box",
    "rational_log_concave",
    "termwise_enabled",
    "to_rational",
]
