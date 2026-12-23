"""Shared-service perspective cuts across mutually exclusive modes (#2591).

A facility can run one of several modes ``j``, picked by binaries ``y_j`` with
``sum_j y_j <= 1`` (or ``== 1``). Mode ``j`` carries a load ``t_j`` that is zero
when the mode is off (``t_j <= M_j y_j``) and, when it is on, is capped by a
rational capacity law in a service level ``s`` that all modes share::

    t_j <= alpha_j s / (c_j + s)      <=>      s >= f_j(t_j) = c_j t_j / (alpha_j - t_j)

At an integer point at most one mode is on and every inactive load is zero, so
``s >= sum_j y_j f_j(t_j / y_j)``. Each ``f_j`` is convex on ``[0, alpha_j)``; its
tangent at ``alpha_j (1 - 1/k)`` (``k >= 1``) is ``(c_j/alpha_j) k^2 t - c_j (k-1)^2``,
and its perspective gives the linear cut

    s >= sum_j ( (c_j/alpha_j) k_j^2 t_j - c_j (k_j - 1)^2 y_j )

with an independent ``k_j`` per mode. At a fractional point the per-mode
perspectives can each be satisfied while their sum is not; that sum is what this
pass adds. Theory: Gunluk and Linderoth's perspective of the congestion term,
combined across the disjunction (Ceria and Soares); the derivation is the one in
the issue.

**Recognized capacity forms** (any positive scaling, ``<=`` or ``>=`` written):

* rational: ``t - alpha s/(c + s) <= 0``;
* polynomial: ``t s + c t - alpha s <= 0`` (``t (c + s) <= alpha s``);
* perspective: ``t s + c t y - alpha s y <= 0`` (the ``persp`` models), where ``y``
  must be the same selector as ``t``'s off link.

**Premises checked, else the group is skipped:** the packing row really excludes two
modes (equal positive coefficients, rhs equal to them); every member's off link is
a two-term row ``t <= M y`` on a selector of that packing row; no selector carries
two members of the same service column; ``s``, ``t`` have lower bound ``>= 0``;
``alpha, c, M > 0``.

**Tolerances.** A point the solver accepts satisfies each row only to its
tolerance, and its selectors are integral only to ``INT_TOL``. Every cut's
right-hand side is widened by an analytic bound on what such a point can violate
it by (:func:`_widening`), so the cut is valid on the tolerance-widened set, not only
on the exact one. A cut whose widened form no longer separates the point is not
added.

Default **OFF** (``DISCOPT_SHARED_SERVICE_CUTS=1`` turns it on) pending its CLAUDE.md
section 5 panel; flag-retirement audit row. Entry experiments: performance-plan §161.
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from discopt._relax import bigm_hull as _bh
from discopt.modeling.core import Constraint

logger = logging.getLogger(__name__)

FLAG = "DISCOPT_SHARED_SERVICE_CUTS"
#: Name prefix of every row this pass adds; ``Model.solve`` drops their duals.
ROW_PREFIX = "_shared_service"

#: Tolerances the right-hand side is widened for (the same as #2588's hull rows).
FEAS_TOL = _bh.FEAS_TOL
INT_TOL = _bh.INT_TOL
#: Shared tangent parameters added for every group before any separation round.
STARTERS = (1.5, 2.0, 4.0)
#: Largest tangent parameter (tangent point ``alpha (1 - 1/k)``).
K_MAX = 50.0
#: Relaxation solves at most; each adds the violated per-group cuts.
MAX_SEPARATION_ROUNDS = 4
#: A cut must be violated at the point by more than this (relative).
SEPARATION_TOL = 1e-6
#: Expression nodes visited per constraint before the recognizer gives up.
_MAX_NODES = 400


def enabled() -> bool:
    """``DISCOPT_SHARED_SERVICE_CUTS`` (default ON since #2591's graduation panel,
    performance-plan §163; ``"0"`` is the opt-out). Read like every other
    ``DISCOPT_*`` gate (``solver_tuning._env_flag``): unset is ON, ``"0"`` is OFF,
    any other value is ON. It used to accept only ``1/true/yes/on`` and read
    anything else silently as OFF (#2598 review)."""
    from discopt.solver_tuning import _env_flag

    return _env_flag(FLAG, default=True)


@dataclass(frozen=True)
class _Member:
    t: int  # load column
    y: int  # selector column
    M: float  # off link: t <= M y
    off_eps: float  # off link tolerance in t units
    alpha: float
    c: float
    persp: bool  # capacity is t (c y + s) <= alpha s y
    eps1: float  # capacity tolerance inside the fraction: t <= (alpha s Y + eps1)/(c Y + s)
    eps2: float  # capacity tolerance outside it: ... + eps2


@dataclass(frozen=True)
class Group:
    s: int
    members: tuple[_Member, ...]


@dataclass
class ServiceReport:
    """What one call did; the counters add up (CLAUDE.md section 6)."""

    n_packing: int = 0
    n_groups: int = 0
    n_cuts: int = 0
    n_rounds: int = 0
    skipped: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    abandoned: bool = False
    seconds: float = 0.0


# --------------------------------------------------------------------------- #
# Expression recognition: a body as a sum of polynomial-over-polynomial terms
# --------------------------------------------------------------------------- #

Poly = dict  # {monomial (sorted tuple of columns): coefficient}


class _Decline(Exception):
    """The body is outside the grammar; the constraint is not a capacity row."""


def _col_of(expr: Any, col_index: dict[int, int]) -> Optional[int]:
    from discopt.modeling.core import IndexExpression, Variable

    if isinstance(expr, Variable):
        if expr.shape != ():
            return None
        return col_index.get(id(expr))
    if isinstance(expr, IndexExpression) and isinstance(expr.base, Variable):
        base = expr.base
        start = col_index.get(id(base))
        if start is None:
            return None
        idx = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        if len(idx) != len(base.shape) or not all(isinstance(i, (int, np.integer)) for i in idx):
            return None
        try:
            flat = int(np.ravel_multi_index(tuple(int(i) for i in idx), base.shape))
        except ValueError:
            return None
        return start + flat
    return None


def _pmul(a: Poly, b: Poly) -> Poly:
    out: dict = defaultdict(float)
    for ma, ca in a.items():
        for mb, cb in b.items():
            out[tuple(sorted(ma + mb))] += ca * cb
    return {m: c for m, c in out.items() if c != 0.0}


def _terms(expr: Any, col_index: dict[int, int], budget: list[int]) -> list[tuple[Poly, Poly]]:
    """``expr`` as ``sum_i N_i / D_i`` (polynomials), or raise :class:`_Decline`."""
    from discopt.modeling.core import BinaryOp, Constant, UnaryOp

    budget[0] -= 1
    if budget[0] < 0:
        raise _Decline("too large")
    col = _col_of(expr, col_index)
    if col is not None:
        return [({(col,): 1.0}, {(): 1.0})]
    if isinstance(expr, Constant):
        v = np.asarray(expr.value, dtype=float)
        if v.shape != () or not np.isfinite(v):
            raise _Decline("constant")
        return [({(): float(v)}, {(): 1.0})] if float(v) != 0.0 else []
    if isinstance(expr, UnaryOp) and expr.op == "neg":
        return [
            ({m: -c for m, c in n.items()}, d) for n, d in _terms(expr.operand, col_index, budget)
        ]
    if isinstance(expr, BinaryOp):
        left = _terms(expr.left, col_index, budget)
        right = _terms(expr.right, col_index, budget)
        if expr.op == "+":
            return left + right
        if expr.op == "-":
            return left + [({m: -c for m, c in n.items()}, d) for n, d in right]
        if expr.op == "*":
            if len(left) * len(right) > 16:
                raise _Decline("product too large")
            return [(_pmul(nl, nr), _pmul(dl, dr)) for nl, dl in left for nr, dr in right]
        if expr.op == "/":
            if len(right) > 1 and all(d == {(): 1.0} for _n, d in right):
                merged: dict = defaultdict(float)
                for n, _d in right:
                    for m, c in n.items():
                        merged[m] += c
                right = [({m: c for m, c in merged.items() if c != 0.0}, {(): 1.0})]
            if len(right) != 1 or not right[0][0]:
                raise _Decline("divisor is a sum of fractions")
            nr, dr = right[0]
            return [(_pmul(nl, dr), _pmul(dl, nr)) for nl, dl in left]
    raise _Decline(type(expr).__name__)


def _split_body(
    body: Any, col_index: dict[int, int]
) -> Optional[tuple[Poly, list[tuple[Poly, Poly]]]]:
    """``(polynomial part, [fraction terms])`` of ``body``, or ``None``."""
    try:
        terms = _terms(body, col_index, [_MAX_NODES])
    except _Decline:
        return None
    poly: dict = defaultdict(float)
    fracs = []
    for n, d in terms:
        if d == {(): 1.0}:
            for m, c in n.items():
                poly[m] += c
        elif len(d) == 1 and () in d:
            for m, c in n.items():
                poly[m] += c / d[()]
        else:
            fracs.append((n, d))
    return {m: c for m, c in poly.items() if c != 0.0}, fracs


@dataclass(frozen=True)
class _Capacity:
    t: int
    s: int
    y: Optional[int]  # the perspective form's selector
    alpha: float
    c: float
    eps1: float
    eps2: float


def _capacity(
    con: Any, col_index: dict[int, int], isint: np.ndarray, isbin: np.ndarray
) -> Optional[_Capacity]:
    """Recognize ``con`` as one of the capacity forms (module docstring)."""
    if con.sense not in ("<=", ">="):
        return None
    rhs = float(np.asarray(con.rhs, dtype=float)) if np.ndim(con.rhs) == 0 else None
    if rhs is None or not math.isfinite(rhs):
        return None
    split = _split_body(con.body, col_index)
    if split is None:
        return None
    poly, fracs = split
    sign = 1.0 if con.sense == "<=" else -1.0
    const = poly.pop((), 0.0)
    r = sign * (rhs - const)  # sign*(poly + fracs) <= r
    if r != 0.0:
        return None
    poly = {m: sign * c for m, c in poly.items()}
    fracs = [({m: sign * c for m, c in n.items()}, d) for n, d in fracs]
    eps = FEAS_TOL * max(1.0, abs(rhs))
    if not fracs:
        return _polynomial_capacity(poly, eps, isint, isbin)
    if len(fracs) != 1 or len(poly) != 1:
        return None
    ((mono, lam),) = poly.items()
    if len(mono) != 1 or lam <= 0.0:
        return None
    t = mono[0]
    n, d = fracs[0]
    # n / d = (p s) / (q + r s) with p < 0, q, r > 0 (in either orientation of signs).
    if len(n) != 1 or len(d) != 2 or () not in d:
        return None
    ((nm, p),) = n.items()
    if len(nm) != 1:
        return None
    s = nm[0]
    if set(d) != {(), (s,)} or s == t:
        return None
    q, rr = d[()], d[(s,)]
    if rr < 0.0:
        p, q, rr = -p, -q, -rr
    if p >= 0.0 or q <= 0.0 or rr <= 0.0:
        return None
    alpha, c = -p / (lam * rr), q / rr
    return _Capacity(t=t, s=s, y=None, alpha=alpha, c=c, eps1=0.0, eps2=eps / lam)


def _polynomial_capacity(
    poly: Poly, eps: float, isint: np.ndarray, isbin: np.ndarray
) -> Optional[_Capacity]:
    """``lam (t s + c t Y - alpha s Y) <= 0`` with ``Y`` a selector or 1."""
    if len(poly) != 3 or any(len(m) > 2 for m in poly):
        return None
    bil = [m for m in poly if len(m) == 2]
    lin = [m for m in poly if len(m) == 1]
    if len(bil) == 3:  # perspective: {t, s}, {t, y}, {s, y}
        cols = sorted({k for m in bil for k in m})
        if len(cols) != 3:
            return None
        ys = [k for k in cols if isbin[k]]
        if len(ys) != 1:
            return None
        y = ys[0]
        a, b = [k for k in cols if k != y]
        # A square leaves a pair out: x*x + x*z - x*y has no z*y.
        if any(tuple(sorted(p)) not in poly for p in ((a, b), (a, y), (b, y))):
            return None
        lam = poly[tuple(sorted((a, b)))]
        ca, cb = poly[tuple(sorted((a, y)))], poly[tuple(sorted((b, y)))]
        if lam <= 0.0:
            return None
        if ca > 0.0 > cb:
            t, s, ct, cs = a, b, ca, cb
        elif cb > 0.0 > ca:
            t, s, ct, cs = b, a, cb, ca
        else:
            return None
        if isint[t] or isint[s]:
            return None
        return _Capacity(t=t, s=s, y=y, alpha=-cs / lam, c=ct / lam, eps1=eps / lam, eps2=0.0)
    if len(bil) == 1 and len(lin) == 2:  # t s + c t - alpha s
        (pair,) = bil
        lam = poly[pair]
        if lam <= 0.0:
            return None
        a, b = pair
        ca, cb = poly.get((a,), 0.0), poly.get((b,), 0.0)
        if ca > 0.0 > cb:
            t, s, ct, cs = a, b, ca, cb
        elif cb > 0.0 > ca:
            t, s, ct, cs = b, a, cb, ca
        else:
            return None
        if isint[t] or isint[s]:
            return None
        return _Capacity(t=t, s=s, y=None, alpha=-cs / lam, c=ct / lam, eps1=eps / lam, eps2=0.0)
    return None


# --------------------------------------------------------------------------- #
# Group recognition
# --------------------------------------------------------------------------- #


def _col_index(model: Any) -> dict[int, int]:
    out, o = {}, 0
    for v in model._variables:
        out[id(v)] = o
        o += int(v.size)
    return out


def find_groups(model: Any) -> tuple[list[Group], tuple, ServiceReport]:
    """The shared-service groups of ``model`` (module docstring's premises)."""
    rep = ServiceReport()
    cols, isint, isbin, lb, ub = _bh._flat_columns(model)
    if not isbin.any():
        # A group needs a packing row over binaries: with no binary column there is
        # none, so do not build the model's repr to look for one.
        rep.skipped["no_binary"] += 1
        return [], (cols, lb, ub), rep
    rows = _bh._linear_rows(model, len(cols))
    if rows is None:
        rep.skipped["no_repr"] += 1
        return [], (cols, lb, ub), rep
    packing = _bh._selector_groups(rows, isbin)
    rep.n_packing = len(packing)
    if not packing:
        return [], (cols, lb, ub), rep
    # Off links: a t + b y <= 0 (any sign convention) with a > 0 > b.
    off: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for terms, sense, rhs, _ci in rows:
        if len(terms) != 2 or rhs != 0.0 or sense not in ("<=", ">="):
            continue
        sg = 1.0 if sense == "<=" else -1.0
        (k1, a1), (k2, a2) = ((k, sg * v) for k, v in terms.items())
        for t, at, y, ay in ((k1, a1, k2, a2), (k2, a2, k1, a1)):
            if isbin[y] and not isint[t] and at > 0.0 > ay:
                off[t].append((y, -ay / at, FEAS_TOL / at))
    col_index = _col_index(model)
    caps: dict[int, list[_Capacity]] = defaultdict(list)
    for con in model._constraints:
        if not off:
            break
        if not isinstance(con, Constraint):
            # A GDP disjunction (``_DisjunctiveConstraint``) or another structured
            # entry: not an algebraic row, so not a capacity.
            continue
        cap = _capacity(con, col_index, isint, isbin)
        if cap is not None and cap.t in off:
            caps[cap.t].append(cap)
    groups: list[Group] = []
    for g, (_eq, _row) in packing.items():
        gset = set(g)
        by_s: dict[int, list[_Member]] = defaultdict(list)
        for t, links in off.items():
            for y, M, oeps in links:
                if y not in gset:
                    continue
                for cap in caps.get(t, []):
                    if cap.y is not None and cap.y != y:
                        continue
                    by_s[cap.s].append(
                        _Member(
                            t=t,
                            y=y,
                            M=M,
                            off_eps=oeps,
                            alpha=cap.alpha,
                            c=cap.c,
                            persp=cap.y is not None,
                            eps1=cap.eps1,
                            eps2=cap.eps2,
                        )
                    )
        for s, members in by_s.items():
            # One member per (selector, load); two loads on one selector would
            # both be on together, and their sum is not what the cut bounds.
            uniq: dict[tuple[int, int], _Member] = {}
            for mb in members:
                uniq.setdefault((mb.y, mb.t), mb)
            ys = [k[0] for k in uniq]
            ts = [k[1] for k in uniq]
            if len(set(ys)) != len(ys) or len(set(ts)) != len(ts):
                rep.skipped["selector_with_two_loads"] += 1
                continue
            if len(uniq) < 2:
                continue
            ok = lb[s] >= 0.0 and not isint[s] and all(lb[m.t] >= 0.0 for m in uniq.values())
            if not ok or not all(
                m.alpha > 0.0
                and m.c > 0.0
                and m.M > 0.0
                and all(map(math.isfinite, (m.alpha, m.c, m.M)))
                for m in uniq.values()
            ):
                rep.skipped["premise"] += 1
                continue
            rep.n_groups += 1
            groups.append(Group(s=s, members=tuple(sorted(uniq.values(), key=lambda m: m.y))))
    return groups, (cols, lb, ub), rep


# --------------------------------------------------------------------------- #
# Cuts
# --------------------------------------------------------------------------- #


def _coefs(m: _Member, k: float) -> tuple[float, float]:
    """``(A, B)`` of the member's tangent term ``A t - B y`` at parameter ``k``."""
    return m.c / m.alpha * k * k, m.c * (k - 1.0) ** 2


def _active_excess(m: _Member, A: float, B: float) -> float:
    """Upper bound on ``A t - B y - s`` over the member's ON state, tolerance-widened.

    ON: ``y in [1 - INT_TOL, 1 + INT_TOL]``, ``s >= -FEAS_TOL`` and the capacity row to
    its tolerance, ``t <= (alpha s Y + eps1)/(c Y + s) + eps2`` (``Y = y`` in the
    perspective form, else 1). At ``y = 1`` the maximum over ``s`` is attained where
    ``(c + s)^2 = A (alpha c - eps1)`` (concave in ``s``). In exact arithmetic it is 0:
    the cut is the tangent. Moving ``y`` within ``INT_TOL`` moves the value by at most
    ``INT_TOL * sup |d/dy|`` (envelope bound), with
    ``|d/dy| <= A alpha + A eps1 / (c (1 - INT_TOL)^2) + B``.
    """
    a, c, e1, e2 = m.alpha, m.c, m.eps1, m.eps2
    rad = A * (a * c - e1)
    if rad <= 0.0:
        return math.inf
    s_star = max(math.sqrt(rad) - c, -FEAS_TOL)

    def h(s: float) -> float:
        return A * ((a * s + e1) / (c + s) + e2) - B - s

    val = max(h(s_star), h(max(s_star - 1e-9 * (1.0 + abs(s_star)), -FEAS_TOL)))
    if m.persp:
        val += INT_TOL * (A * a + A * e1 / (c * (1.0 - INT_TOL) ** 2) + B)
    else:
        val += INT_TOL * B
    # Floating-point guard on the cancellation in h (terms of size A*alpha + B).
    return val + 1e-12 * (A * a + B + c + 1.0)


def _inactive_excess(m: _Member, A: float, B: float) -> float:
    """Upper bound on ``A t - B y`` over the member's OFF state, tolerance-widened:
    ``y in [-INT_TOL, INT_TOL]``, ``t <= M y + off_eps``."""
    return A * (m.M * INT_TOL + m.off_eps) + B * INT_TOL


def cut(group: Group, ks: list[float]) -> tuple[dict[int, float], float]:
    """``(coefs, rhs)`` of ``sum_j (A_j t_j - B_j y_j) - s <= rhs`` for ``ks``.

    ``rhs`` (>= 0) bounds what any tolerance-accepted point can violate the exact
    cut (rhs 0) by: at most one selector is near 1 (two would break the packing row
    beyond its tolerance), so the widening is the larger of the all-off case and
    each one-on case.
    """
    coefs: dict[int, float] = defaultdict(float)
    ab = [_coefs(m, k) for m, k in zip(group.members, ks)]
    off = [_inactive_excess(m, A, B) for m, (A, B) in zip(group.members, ab)]
    total_off = sum(off)
    widen = total_off + FEAS_TOL
    for m, (A, B), o in zip(group.members, ab, off):
        widen = max(widen, total_off - o + _active_excess(m, A, B))
        coefs[m.t] += A
        coefs[m.y] -= B
    coefs[group.s] -= 1.0
    return dict(coefs), widen


def _k_at(m: _Member, x: np.ndarray) -> float:
    """The tangent parameter at the point's perspective load ``t/y`` (1 when off)."""
    yv, tv = float(x[m.y]), float(x[m.t])
    if yv <= 1e-6:
        return 1.0
    r = min(max(tv / yv / m.alpha, 0.0), 0.98)
    return float(np.clip(1.0 / (1.0 - r), 1.0, K_MAX))


def _violation(coefs: dict[int, float], rhs: float, x: np.ndarray) -> float:
    return sum(v * float(x[k]) for k, v in coefs.items()) - rhs


def _with_rows(model: Any, cols: list[Any], cuts: list[tuple[dict[int, float], float]]) -> Any:
    import copy as _copy

    from discopt.modeling.core import Constraint

    new_constraints = list(model._constraints)
    for i, (coefs, rhs) in enumerate(cuts):
        con = sum(v * cols[k] for k, v in sorted(coefs.items())) <= rhs
        new_constraints.append(
            Constraint(body=con.body, sense=con.sense, rhs=con.rhs, name=f"{ROW_PREFIX}{i}")
        )
    new_model = _copy.copy(model)
    new_model._constraints = new_constraints
    setattr(new_model, "_convexity_classification_cache", None)
    return new_model


def add_service_cuts(
    model: Any,
    *,
    deadline: Optional[Callable[[], bool]] = None,
    solve_deadline: Optional[float] = None,
    groups: Optional[tuple[list[Group], ServiceReport, int]] = None,
) -> tuple[Any, ServiceReport]:
    """Return ``model`` with shared-service cuts appended, or ``model`` itself.

    Every group gets the shared-tangent cuts ``k in STARTERS``; then up to
    :data:`MAX_SEPARATION_ROUNDS` relaxation solves each add, per group, the cut with
    the per-mode tangent at the point's own load ratio when it is violated (after
    widening). A shallow copy with a fresh constraint list, as
    :func:`discopt._relax.bigm_hull.add_hull_cuts` builds it.
    """
    t0 = time.perf_counter()
    if groups is None:
        found, (cols, _lb, _ub), rep = find_groups(model)
    else:
        # Recognized on an earlier form of the same model (``detect``): a rewrite
        # since then (the squared-SOC pass) changes rows, never the columns.
        found, rep, n_cols = groups
        cols = _bh._flat_columns(model)[0]
        if len(cols) != n_cols:
            raise ValueError(
                f"shared service: groups were found on {n_cols} columns, the model has {len(cols)}"
            )
    groups_ = found
    if not groups_:
        rep.seconds = time.perf_counter() - t0
        rep.skipped = dict(rep.skipped)
        return model, rep
    chosen: list[tuple[dict[int, float], float]] = []
    for g in groups_:
        for k in STARTERS:
            coefs, rhs = cut(g, [k] * len(g.members))
            if math.isfinite(rhs):
                chosen.append((coefs, rhs))
    current = _with_rows(model, cols, chosen)
    last_x: Optional[np.ndarray] = None
    for _round in range(MAX_SEPARATION_ROUNDS):
        if deadline is not None and deadline():
            rep.abandoned = True
            break
        left = None if solve_deadline is None else solve_deadline - time.perf_counter()
        if left is not None and left <= 0.0:
            rep.abandoned = True
            break
        x = _bh._relaxation_point(current, left, start=last_x)
        if x is None or x.size < len(cols):
            if _round == 0:
                rep.skipped["no_relaxation_point"] += 1
            break
        last_x = x
        rep.n_rounds += 1
        added = 0
        for g in groups_:
            coefs, rhs = cut(g, [_k_at(m, x) for m in g.members])
            if not math.isfinite(rhs):
                continue
            if _violation(coefs, rhs, x) > SEPARATION_TOL * (1.0 + abs(rhs)):
                chosen.append((coefs, rhs))
                added += 1
        if not added:
            break
        current = _with_rows(model, cols, chosen)
    rep.n_cuts = len(chosen)
    rep.seconds = time.perf_counter() - t0
    rep.skipped = dict(rep.skipped)
    logger.info(
        "shared service: %d cut(s) on %d group(s) (%d packing rows), %d round(s), %.2fs; "
        "skipped %s",
        rep.n_cuts,
        rep.n_groups,
        rep.n_packing,
        rep.n_rounds,
        rep.seconds,
        rep.skipped,
    )
    out = _with_rows(model, cols, chosen)
    if last_x is not None:
        setattr(out, _bh.RELAXATION_HINT, last_x)
    return out, rep


def detect(model: Any) -> tuple[list[Group], ServiceReport, int]:
    """Recognize the groups on ``model`` now, for :func:`add_service_cuts` later.

    The solve rewrites the perspective capacity rows into norm (cone) form before
    the cut passes run (``soc_rewrite``), and the recognizer reads the written
    form; the cuts are then separated on the rewritten model, whose relaxation is
    the convex one. Columns are shared between the two forms.
    """
    found, (cols, _lb, _ub), rep = find_groups(model)
    return found, rep, len(cols)


def strip_duals(result: Any) -> None:
    """Drop the added rows' multipliers from ``result.constraint_duals``."""
    duals = getattr(result, "constraint_duals", None)
    if isinstance(duals, dict) and any(str(k).startswith(ROW_PREFIX) for k in duals):
        result.constraint_duals = {
            k: v for k, v in duals.items() if not str(k).startswith(ROW_PREFIX)
        }


__all__ = [
    "FLAG",
    "ROW_PREFIX",
    "Group",
    "ServiceReport",
    "add_service_cuts",
    "detect",
    "cut",
    "enabled",
    "find_groups",
    "strip_duals",
]
