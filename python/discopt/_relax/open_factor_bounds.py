"""Finite bounds for the open factors of a mixed-integer model (#2892).

McCormick rows need finite factor bounds: with one open, the native spatial kernel declines
the model and the relaxation around the factor is empty, so no heuristic has a useful start.
MINLPLib ``wager`` has 24 such columns, and discopt found no point on it. Interval
propagation cannot close them, for two reasons this module handles.

**Implied bounds.** Write a row as ``A(y) x + B(y) <= 0``. Where ``A >= a > 0``,
``x <= max(0, sup(-B)) / a``. In ``x (r i1 + 2 r i2 + 3 r i3) <= z`` with binaries and
``i1 + i2 + i3 = 1`` the coefficient is at least ``r``, but each binary alone can be 0, so
interval arithmetic finds ``A >= 0`` and no bound. Here ``A`` and ``B`` are bounded once per
choice of the one-hot rows they touch. Every feasible point satisfies the result. Bounds the
linear rows imply (one LP a side) are taken as well.

**Dominated bounds.** Take a column ``x`` open above that never helps the objective by
growing. If every row that ``x`` appears in holds for all ``x >= U`` whatever the other
columns are, a feasible point with ``x > U`` can have ``x`` lowered to ``U``: the rows still
hold and the objective is no worse. So ``x <= U`` keeps the optimal value and whether the
model is feasible. An open lower side is the mirror image. This is the dual side of bound
tightening (dual fixing), for rows that are polynomials in the other columns. A row
``A(y) x + B(y) >= 0`` qualifies when

* ``A <= 0`` on the box: lowering ``x`` never hurts; or
* ``A >= 0`` and ``B = -A R`` exactly: the row is ``A (x - R) >= 0``, true for every
  ``x >= sup R``. ``wager`` has ``s**2 (x - 10**4) >= 0`` with ``s`` a difference of binaries
  ("a change costs 10**4").

An equality that defines a free column used otherwise only, linearly, in the objective is
substituted out first; any other equality disqualifies the column.

The polynomials are the exact rational expansion of ``block_symmetry.poly_model``; a row it
cannot expand is not read, and its columns get no dominated bound. Signs are proved exactly
(interval arithmetic, or a rational ``L D L'`` factorization of a quadratic), never sampled.

Only infinite bounds of columns that are a factor of a nonlinear term are closed, and only in
a model with integer columns that is not proven convex: a linear column has no envelope to
gain, and a continuous model's solve reports duals, which a bound active in place of a row
would move.
"""

from __future__ import annotations

import math
import os
import time
from collections import Counter
from fractions import Fraction
from typing import Any, Optional

import numpy as np

#: Probe counters (CLAUDE.md section 6).
OPEN_FACTOR_STATS: "Counter[str]" = Counter()

_INF = 1e19
#: A bound past this closes nothing useful: the relaxation treats it as open.
_MAX_BOUND = 1e12
#: Seconds the convexity walk may take.
_CONVEX_PROOF_SECONDS = 0.5
#: Columns a quadratic coefficient may have for the exact factorization.
_MAX_GRAM = 40
#: Terms one exact division may produce.
_MAX_QUOTIENT = 200
#: Seconds for the linear-subsystem LPs that bound a threshold's own columns.
_LP_SECONDS = 1.0
#: Choices of the one-hot rows enumerated for one bound.
_MAX_CASES = 64
#: Rounds over the open columns (``wager`` takes 2).
_MAX_ROUNDS = 5
#: Largest expression body, in nodes, and largest Jacobian the pass expands. The expansion of
#: ``hadamard_9``'s 1.5M-node objective row took 9 s.
_MAX_BODY_NODES = 20_000
_MAX_JACOBIAN = 100_000

#: The row never stops the column (below every level a finite box gives).
_NEVER = Fraction(-(10**400))

_Terms = dict[tuple[int, ...], Fraction]


def open_factor_bounds_enabled() -> bool:
    """``DISCOPT_OPEN_FACTOR_BOUNDS`` (default ON; ``=0`` opts out), read at call time."""
    raw = os.environ.get("DISCOPT_OPEN_FACTOR_BOUNDS", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw not in ("", "1", "true", "yes", "on"):
        raise ValueError(
            f"DISCOPT_OPEN_FACTOR_BOUNDS={raw!r} is not recognized (expected "
            "1/true/yes/on or 0/false/no/off)"
        )
    return True


def _sup(terms: _Terms, lb: np.ndarray, ub: np.ndarray, need: set[int]) -> Optional[Fraction]:
    """An upper bound on the polynomial over the box, exact arithmetic on its monomials;
    ``None`` (and the open columns added to ``need``) when one of them is unbounded."""
    total = Fraction(0)
    open_cols = {j for key in terms for j in key if not (abs(lb[j]) < _INF and abs(ub[j]) < _INF)}
    if open_cols:
        # A linear term needs one side only.
        for key, c in terms.items():
            for j in key:
                if j not in open_cols:
                    continue
                if len(key) > 1 or not abs(ub[j] if c > 0 else lb[j]) < _INF:
                    need |= open_cols
                    return None
    for key, c in terms.items():
        if len(key) == 1:
            total += c * Fraction(float(ub[key[0]] if c > 0 else lb[key[0]]))
            continue
        lo = hi = Fraction(1)
        for j in key:
            a, b = Fraction(float(lb[j])), Fraction(float(ub[j]))
            corners = (lo * a, lo * b, hi * a, hi * b)
            lo, hi = min(corners), max(corners)
        total += max(c * lo, c * hi)
    return total


def _is_psd(terms: _Terms) -> bool:
    """Whether a polynomial of degree at most 2 is ``>= 0`` everywhere, proved exactly: its
    Gram matrix over ``(1, y)`` is positive semidefinite by symmetric elimination."""
    cols = sorted({j for key in terms for j in key})
    if len(cols) > _MAX_GRAM or any(len(key) > 2 for key in terms):
        return False
    at = {j: k + 1 for k, j in enumerate(cols)}
    size = len(cols) + 1
    q = [[Fraction(0)] * size for _ in range(size)]
    for key, c in terms.items():
        a, b = ([at[j] for j in key] + [0, 0])[:2]
        q[a][b] += c / 2
        q[b][a] += c / 2
    for k in range(size):
        pivot = q[k][k]
        if pivot < 0:
            return False
        if pivot == 0:
            if any(q[k][i] != 0 for i in range(k + 1, size)):
                return False
            continue
        for i in range(k + 1, size):
            if q[i][k] == 0:
                continue
            f = q[i][k] / pivot
            for j in range(k + 1, size):
                q[i][j] -= f * q[k][j]
    return True


def _nonnegative(terms: _Terms, lb: np.ndarray, ub: np.ndarray) -> bool:
    worst = _sup({key: -c for key, c in terms.items()}, lb, ub, set())
    return (worst is not None and worst <= 0) or _is_psd(terms)


def _divide(num: _Terms, den: _Terms) -> Optional[_Terms]:
    """The polynomial ``num / den`` when the division is exact, else ``None``."""

    def rank(key: tuple[int, ...]) -> tuple:
        # Graded lexicographic: compatible with multiplication, so leading terms multiply.
        return (len(key), [-j for j in key])

    lead = max(den, key=rank)
    rest = dict(num)
    out: _Terms = {}
    while rest:
        if len(out) > _MAX_QUOTIENT:
            return None
        top = max(rest, key=rank)
        left = Counter(top)
        left.subtract(Counter(lead))
        if min(left.values(), default=0) < 0:
            return None
        key = tuple(sorted(left.elements()))
        c = rest[top] / den[lead]
        out[key] = out.get(key, Fraction(0)) + c
        for k, a in den.items():
            merged = tuple(sorted(k + key))
            value = rest.get(merged, Fraction(0)) - c * a
            if value:
                rest[merged] = value
            else:
                rest.pop(merged, None)
    return out


def _split(terms: _Terms, j: int, scale: int) -> Optional[tuple[_Terms, _Terms]]:
    """``(A, B)`` with ``scale * terms = A x_j + B``; ``None``: not affine in ``x_j``."""
    a: _Terms = {}
    b: _Terms = {}
    for key, c in terms.items():
        k = key.count(j)
        if k > 1:
            return None
        if k:
            rest = list(key)
            rest.remove(j)
            a[tuple(rest)] = scale * c
        else:
            b[key] = scale * c
    return a, b


def _one_hot_rows(m: Any) -> list[list[int]]:
    """The rows that say exactly one of a set of binaries is 1."""
    out = []
    for sense, terms in m.rows:
        if sense != "==" or len(terms) < 3 or () not in terms:
            continue
        cols = [key[0] for key in terms if len(key) == 1]
        a = -terms[()]
        if len(cols) == len(terms) - 1 and all(
            terms[(j,)] == a and m.integer[j] and m.lb[j] >= 0 and m.ub[j] <= 1 for j in cols
        ):
            out.append(cols)
    return out


def _cases(cols: set[int], one_hot: list[list[int]]) -> list[dict[int, int]]:
    """Fixings of one-hot binaries, one of which holds at every feasible point."""
    cases: list[dict[int, int]] = [{}]
    for row in one_hot:
        if len(cols.intersection(row)) < 2 or len(cases) * len(row) > _MAX_CASES:
            continue
        cases = [
            {**case, **{j: int(j == one) for j in row}}
            for case in cases
            for one in row
            if case.get(one, 1) == 1 and not any(case.get(j) == 1 for j in row if j != one)
        ]
    return cases


def _fixed(terms: _Terms, case: dict[int, int]) -> _Terms:
    if not case:
        return terms
    out: _Terms = {}
    for key, c in terms.items():
        if any(case.get(j) == 0 for j in key):
            continue
        rest = tuple(j for j in key if j not in case)
        out[rest] = out.get(rest, Fraction(0)) + c
    return {key: c for key, c in out.items() if c}


def _implied(
    terms: _Terms, sense: str, j: int, up: int, box: tuple, one_hot: list[list[int]]
) -> Optional[Fraction]:
    """An upper bound on ``z`` (``x_j = up * z``) that the row implies, or ``None``."""
    lb, ub = box
    for s in {"<=": (1,), ">=": (-1,), "==": (1, -1)}[sense]:
        parts = _split(terms, j, s)
        if parts is None:
            return None
        a = {key: up * c for key, c in parts[0].items()}
        minus_b = {key: -c for key, c in parts[1].items()}
        best: Optional[Fraction] = Fraction(0)
        for case in _cases({i for key in terms for i in key}, one_hot):
            low = _sup({key: -c for key, c in _fixed(a, case).items()}, lb, ub, set())
            if low is None or low >= 0:  # A may vanish
                best = None
                break
            top = _sup(_fixed(minus_b, case), lb, ub, set())
            if top is None:
                best = None
                break
            best = top / -low if best is None else max(best, top / -low)
        if best is not None:
            return best
    return None


def _threshold(terms: _Terms, sense: str, j: int, up: int, box: tuple) -> Optional[Fraction]:
    """With ``x_j = up * z``: a ``U`` such that lowering ``z`` to any value ``>= U`` keeps the
    row. :data:`_NEVER` when every value does; ``None`` when no finite ``U`` was found."""
    lb, ub = box
    parts = _split(terms, j, 1 if sense == ">=" else -1)
    if parts is None:
        return None
    a = {key: up * c for key, c in parts[0].items()}
    if _nonnegative({key: -c for key, c in a.items()}, lb, ub):
        return _NEVER
    if not _nonnegative(a, lb, ub):
        return None
    ratio = _divide({key: -c for key, c in parts[1].items()}, a)
    return None if ratio is None else _sup(ratio, lb, ub, set())


def _substituted_objective(
    m: Any, where: list[list[int]]
) -> Optional[tuple[dict[int, Fraction], dict[int, int], set[int]]]:
    """``(slopes, defines, nonlinear)`` of the objective with its defined free columns
    substituted out; ``defines`` maps the defining row to the column. ``None``: definitions
    chain."""
    nonlinear = {j for key in m.objective if len(key) > 1 for j in key}
    slope = {key[0]: c for key, c in m.objective.items() if len(key) == 1}
    defines: dict[int, int] = {}
    for y, c_y in list(slope.items()):
        if (
            y in nonlinear
            or m.pinned[y]
            or m.integer[y]
            or m.lb[y] > -_INF
            or m.ub[y] < _INF
            or len(where[y]) != 1
        ):
            continue
        i = where[y][0]
        sense, terms = m.rows[i]
        if sense != "==" or i in defines or any(len(key) > 1 for key in terms):
            continue
        defines[i] = y
        for key, a in terms.items():
            if key and key[0] != y:
                slope[key[0]] = slope.get(key[0], Fraction(0)) - c_y * a / terms[(y,)]
    gone = set(defines.values())
    for i, y in defines.items():
        if any(j != y and j in gone for key in m.rows[i][1] for j in key):
            return None
    return slope, defines, nonlinear


def open_factor_bounds(
    m: Any, box: Optional[tuple[np.ndarray, np.ndarray]] = None
) -> Optional[tuple[np.ndarray, np.ndarray, int, int]]:
    """``(lb, ub, implied, dominated)`` with that many infinite bounds of the factors of the
    ``PolyModel`` closed, or ``None``: none was.

    ``box``, when given, is a tighter box that the rows imply. ``m`` keeps the declared one,
    which says which columns are free to follow a definition."""
    if m.objective is None or not np.any(m.integer):
        return None
    lb, ub = (m.lb.copy(), m.ub.copy()) if box is None else (box[0].copy(), box[1].copy())
    where: list[list[int]] = [[] for _ in range(m.n)]
    factors = {j for key in m.objective if len(key) > 1 for j in key}
    for i, (_, terms) in enumerate(m.rows):
        for j in {j for key in terms for j in key}:
            where[j].append(i)
        factors.update(j for key in terms if len(key) > 1 for j in key)
    targets = [j for j in sorted(factors) if lb[j] <= -_INF or ub[j] >= _INF]
    if not targets:
        return None
    one_hot = _one_hot_rows(m)
    objective = _substituted_objective(m, where)
    counts = [0, 0]

    def dominated(j: int, up: int) -> Optional[Fraction]:
        if objective is None or m.pinned[j]:
            return None
        slope, defines, nonlinear = objective
        if j in nonlinear or j in defines.values() or up * slope.get(j, Fraction(0)) < 0:
            return None
        floor = lb[j] if up == 1 else -ub[j]
        level = Fraction(float(floor)) if floor > -_INF else _NEVER
        for i in where[j]:
            if i in defines:
                continue
            sense, terms = m.rows[i]
            t = None if sense == "==" else _threshold(terms, sense, j, up, (lb, ub))
            if t is None:
                return None
            level = max(level, t)
        return None if level == _NEVER else level

    for _ in range(_MAX_ROUNDS):
        before = sum(counts)
        for j in targets:
            for up in (1, -1):  # ``x_j = up * z``; ``z`` is open above
                if (ub[j] if up == 1 else -lb[j]) < _INF:
                    continue
                kind = 0
                found = [
                    _implied(m.rows[i][1], m.rows[i][0], j, up, (lb, ub), one_hot) for i in where[j]
                ]
                known = [b for b in found if b is not None]
                level = min(known) if known else None
                if level is None:
                    kind, level = 1, dominated(j, up)
                floor = lb[j] if up == 1 else -ub[j]
                if level is None or abs(level) > _MAX_BOUND:
                    continue
                if floor > -_INF and level < Fraction(float(floor)):
                    continue  # past the floor: the row refutes the box, FBBT's to say
                if m.integer[j]:
                    level = Fraction(math.ceil(level))
                bound = float(level)
                if Fraction(bound) < level:
                    bound = math.nextafter(bound, math.inf)
                if up == 1:
                    ub[j] = bound
                else:
                    lb[j] = -bound
                counts[kind] += 1
        if sum(counts) == before:
            break
    return (lb + 0.0, ub + 0.0, counts[0], counts[1]) if any(counts) else None


def close_open_factors(
    model: Any, evaluator: Any, deadline: float, deterministic: bool = False
) -> int:
    """Close ``model``'s open factor bounds in place; returns how many.

    The caller restores the declared box after the solve and checks the result against it.
    Under ``deterministic`` the two steps with a time share of their own (the convexity
    proof and the LPs) run to ``deadline`` instead, so the box does not depend on speed.
    """
    from discopt._relax.block_symmetry import poly_model
    from discopt._relax.convexity.rules import proven_convex_quick
    from discopt._relax.factorable_reform import _max_expr_node_count
    from discopt._relax.model_utils import flat_variable_bounds
    from discopt._relax.obbt import bootstrap_finite_bounds
    from discopt._relax.scalarize import static_shape
    from discopt.modeling.core import Constraint, VarType

    lb, ub = flat_variable_bounds(model)
    lb = np.array(lb, dtype=np.float64).ravel()
    ub = np.array(ub, dtype=np.float64).ravel()
    if not np.any((lb <= -_INF) | (ub >= _INF)):
        return 0
    integer: list[int] = []
    off = 0
    for v in model._variables:
        if v.var_type in (VarType.INTEGER, VarType.BINARY):
            integer.extend(range(off, off + v.size))
        off += v.size
    # A condition on a column that no row shows (a disjunction, an indicator, SOS, a
    # registered result check) would make the dominance argument wrong, not weak: decline.
    constraints = getattr(evaluator, "_source_constraints", None)
    if (
        not integer
        or constraints is None
        or not all(type(c) is Constraint for c in model._constraints)
        or len(constraints) != len(model._constraints)
        or getattr(model, "_builder", None) is not None
        or getattr(model, "_solve_result_checks", None)
        or _max_expr_node_count(model) > _MAX_BODY_NODES
        or len(evaluator.jacobian_structure()[0]) > _MAX_JACOBIAN
    ):
        return 0
    senses: list[str] = []
    for c in constraints:
        shape = static_shape(c.body)
        if shape is None:
            return 0
        senses.extend([c.sense] * int(np.prod(shape)))
    poly = poly_model(evaluator, lb, ub, integer, senses)
    if poly is None or poly.objective is None:
        return 0
    factors = np.zeros(lb.size, dtype=bool)
    for terms in (poly.objective, *(terms for _, terms in poly.rows)):
        for key in terms:
            if len(key) > 1:
                factors[list(key)] = True
    if not np.any(factors & ((lb <= -_INF) | (ub >= _INF))):
        return 0

    # A convex model goes to a route that relaxes by tangents, not envelopes. The bounds
    # gain it nothing and changed its tree for the worse (``smallinvDAX``: seven of its
    # models, certified in 8-11 s, timed out at 20 s).
    def share(seconds: float) -> float:
        return deadline if deterministic else min(deadline, time.perf_counter() + seconds)

    if proven_convex_quick(model, deadline=share(_CONVEX_PROOF_SECONDS)):
        OPEN_FACTOR_STATS["convex"] += 1
        return 0
    OPEN_FACTOR_STATS["calls"] += 1
    # The linear rows first: the bounds below are functions of the other columns' bounds.
    wide_lb, wide_ub, _n, _t = bootstrap_finite_bounds(model, lb, ub, deadline=share(_LP_SECONDS))
    box = np.maximum(lb, wide_lb), np.minimum(ub, wide_ub)
    found = open_factor_bounds(poly, box)
    if found is not None:
        implied, dominated = found[2:]
        box = found[:2]
        OPEN_FACTOR_STATS["implied"] += implied
        OPEN_FACTOR_STATS["dominated"] += dominated
    new_lb = np.where(factors & (lb <= -_INF), box[0], lb)
    new_ub = np.where(factors & (ub >= _INF), box[1], ub)
    moved = int(np.count_nonzero(new_lb != lb) + np.count_nonzero(new_ub != ub))
    if not moved:
        return 0
    off = 0
    for v in model._variables:
        k = v.size
        if np.any(new_lb[off : off + k] != lb[off : off + k]):
            v.lb = np.reshape(new_lb[off : off + k], v.shape)
        if np.any(new_ub[off : off + k] != ub[off : off + k]):
            v.ub = np.reshape(new_ub[off : off + k], v.shape)
        off += k
    OPEN_FACTOR_STATS["applied"] += 1
    OPEN_FACTOR_STATS["closed"] += moved
    return moved
