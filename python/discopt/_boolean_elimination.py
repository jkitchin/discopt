"""Exact minimization of a polynomial over the Boolean cube by variable elimination.

Scope
-----
A model whose whole feasible set is a box of 0/1 coordinates and whose objective
is a polynomial in them is solved exactly here, before branch and bound:

* every variable is binary, a ``{0, 1}`` integer, fixed, or a bounded continuous
  variable that enters the polynomial only multilinearly (a multilinear function is
  affine in each coordinate, so its minimum over a box is attained at a vertex,
  Rosenberg 1972; such a variable is mapped to ``lo + (hi - lo) * y`` with
  ``y`` in ``{0, 1}``);
* there are no constraints, except the one row of the ``.nl`` objective-variable
  convention: a free scalar ``tau`` that is the whole objective and occurs, linearly,
  in exactly one row ``a*tau + g(x) <sense> rhs`` that binds on the improving side.
  Then ``tau = (rhs - g(x)) / a`` at every optimum and the reduced objective is that
  polynomial.

Method
------
Bucket (variable) elimination for min-sum (Dechter 1999; Crama, Hansen and Jaumard
1990 for pseudo-Boolean functions): eliminate coordinates in a min-fill order; at
each step combine the factors that contain the coordinate into one table over the
coordinate and its neighbours, take the minimum over the coordinate and keep its
argmin. The work is ``O(sum_t 2^{w_t})`` for elimination widths ``w_t``, so the
route applies when the interaction graph has a narrow elimination order. When the
polynomial is invariant under complementing every coordinate (checked exactly), one
coordinate is fixed to 0 first: a complemented minimizer is also a minimizer.

Exactness
---------
Every source constant is read as the exact rational of its binary64 value, the
polynomial is expanded in exact rational arithmetic, scaled to integers by the least
common denominator of its non-constant coefficients, and eliminated in ``int64``.
Every table entry is a sum of a subset of the integer coefficients, so it is bounded
by the sum of their absolute values; that sum is required to be below ``2**62``
before any table is built, which rules out overflow everywhere. The witness is then
evaluated exactly against the integer polynomial and the rational objective (both
must reproduce the computed minimum), and :func:`verify_point` independently
evaluates the model's own rows and objective at it. Any failure of those checks
raises: it would be a defect, not a structure to decline.

Anything outside the scope, or a width, work or time budget that would be exceeded,
is a *decline*: the caller continues with its usual route, and nothing was changed.

Provenance: the idea of solving such models exactly before the tree, and of using the
complement symmetry, follows the "Exact Boolean optimization" topic of the SECQUOIA
agent-swarm campaign on discopt, https://secquoia.github.io/minlp-solver-agent-swarms/
(``secquoia-agent-swarms-2026`` in ``docs/references.bib``; fork
``sergey-gusev94/discopt-dev``, ``python/discopt/solvers/boolean_exact.py``, EPL-2.0,
(c) 2026 Sergey Gusev). This is an independent implementation of the textbook method,
not a translation of that code. Method: bucket elimination (``Dechter1999``), the
pseudo-Boolean basic algorithm (``CramaHansenJaumard1990``), and the vertex property
of multilinear functions on a box (``Rosenberg1972``).

Default ON since its section 5 panel; ``DISCOPT_BOOLEAN_ELIMINATION=0`` opts out. See
``docs/dev/flag-retirement-audit.md``.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

import numpy as np

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Expression,
    Model,
    ObjectiveSense,
    Parameter,
    SolveResult,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

logger = logging.getLogger(__name__)

#: Largest table built, in coordinates (``2**24`` int64 entries = 128 MiB).
MAX_TABLE_BITS = 24
#: Total table entries over all eliminations (a work bound).
MAX_TOTAL_CELLS = 1 << 40
#: Total stored argmin entries (one bit each: 2**32 bits = 512 MiB).
MAX_TRACE_CELLS = 1 << 32
#: Conservative elimination throughput (table entry-operations per second) used to
#: decline up front a model whose estimated work would not fit the time budget.
_OPS_PER_SECOND = 3e8
#: Monomials of the expanded polynomial.
CAPTURE_SECONDS = 2.0  # capture budget floor; 2% of the time limit if larger ...
CAPTURE_MAX_SECONDS = 10.0  # ... up to this ceiling (#1153: a carve must saturate)
MAX_TERMS = 500_000
#: Expansion operations (products and additions of monomials).
MAX_EXPAND_OPS = 20_000_000
#: Coordinates of the cube.
MAX_COORDINATES = 5_000
#: Largest integer exponent expanded.
MAX_POWER = 16
#: A variable bound at or beyond this magnitude is infinite.
_FREE = 1e19
#: Sum of absolute integer coefficients allowed (no int64 overflow below 2**63).
_INT_LIMIT = 1 << 62


def boolean_elimination_enabled() -> bool:
    """``DISCOPT_BOOLEAN_ELIMINATION`` -- solve pure Boolean polynomial models exactly
    by variable elimination before branch and bound.

    Default ON after its section 5 panel (CLAUDE.md): flag ON vs OFF on the 95
    MINLPLib models it applies to, 60 s, interleaved, 524 checks and 0 violations;
    certified 17 OFF -> 54 ON, the 46 declined models unchanged. It captures none of
    the in-repo corpus (worst decline 7 ms). ``=0`` restores the previous routing.
    """
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_BOOLEAN_ELIMINATION", default=True)


class Decline(Exception):
    """The model is outside the route's scope or a budget would be exceeded."""


# ---------------------------------------------------------------------------
# Exact expansion
# ---------------------------------------------------------------------------

_ONE: frozenset = frozenset()


def _exact(value) -> Fraction | int:
    """The exact value of a binary64 constant: an ``int`` when integral (cheap
    arithmetic on the common case), else a ``Fraction``. Both are exact."""
    v = float(value)
    if not math.isfinite(v):
        raise Decline("non-finite constant")
    if v.is_integer():
        return int(v)
    return Fraction(v)


def _scalar(node) -> Fraction | int:
    arr = np.asarray(node.value)
    if arr.size != 1:
        raise Decline("non-scalar constant")
    return _exact(arr.reshape(()))


def _leaf(node: Expression) -> Optional[tuple[Variable, int]]:
    from discopt._relax.binary_multilinear_reform import _leaf_ref

    ref = _leaf_ref(node)
    return None if ref is None else (ref[0], ref[1])


@dataclass
class _Expander:
    """Expands expressions into ``{frozenset(keys): Fraction}`` exactly.

    A key is ``(variable_index, flat_element)``. ``boolean`` holds the keys whose
    repeated factor collapses (``b*b == b``); any other repeated factor declines,
    so every expansion that succeeds is multilinear in the non-Boolean keys.
    """

    boolean: set
    fixed: dict
    variables: dict = field(default_factory=dict)
    deadline: Optional[float] = None
    _next_clock: int = 0
    ops: int = 0

    def charge(self, n: int) -> None:
        self.ops += n
        if self.ops > MAX_EXPAND_OPS:
            raise Decline("expansion work budget")
        if self.deadline is not None and self.ops >= self._next_clock:
            self._next_clock = self.ops + (1 << 16)
            if time.perf_counter() > self.deadline:
                raise Decline("deadline while expanding")

    def leaf(self, var: Variable, elem: int) -> dict:
        key = (var._index, elem)
        self.variables[key] = (var, elem)
        if key in self.fixed:
            v = self.fixed[key]
            return {_ONE: v} if v else {}
        return {frozenset((key,)): 1}

    def add(self, out: dict, q: dict, sign: Fraction | int = 1) -> None:
        self.charge(len(q))
        for m, c in q.items():
            nc = out.get(m, 0) + sign * c
            if nc:
                out[m] = nc
            else:
                out.pop(m, None)
        if len(out) > MAX_TERMS:
            raise Decline("term budget")

    def mul(self, p: dict, q: dict) -> dict:
        self.charge(len(p) * len(q))
        out: dict = {}
        for row, (m1, c1) in enumerate(p.items()):
            if row & 255 == 255 and self.deadline is not None:
                if time.perf_counter() > self.deadline:
                    raise Decline("deadline while expanding")
            for m2, c2 in q.items():
                dup = m1 & m2
                if dup and not dup <= self.boolean:
                    raise Decline("repeated non-Boolean factor")
                m = m1 | m2
                nc = out.get(m, 0) + c1 * c2
                if nc:
                    out[m] = nc
                else:
                    out.pop(m, None)
        if len(out) > MAX_TERMS:
            raise Decline("term budget")
        return out

    def children(self, node) -> list:
        if _leaf(node) is not None or isinstance(node, (Constant, Parameter)):
            return []
        if isinstance(node, SumOverExpression):
            return list(node.terms)
        if isinstance(node, BinaryOp):
            return [node.left, node.right]
        if isinstance(node, UnaryOp):
            if node.op != "neg":
                raise Decline(f"unary {node.op!r}")
            return [node.operand]
        if isinstance(node, SumExpression):
            if getattr(node.operand, "_shape", None) not in ((), None):
                raise Decline("array sum")
            return [node.operand]
        raise Decline(f"unsupported node {type(node).__name__}")

    def expand(self, root: Expression) -> dict:
        memo: dict[int, dict] = {}
        stack = [root]
        while stack:
            node = stack[-1]
            if id(node) in memo:
                stack.pop()
                continue
            pending = [c for c in self.children(node) if id(c) not in memo]
            if pending:
                stack.extend(pending)
                continue
            stack.pop()
            self.charge(1)
            memo[id(node)] = self.value(node, memo)
        return memo[id(root)]

    def value(self, node, memo) -> dict:
        ref = _leaf(node)
        if ref is not None:
            return self.leaf(*ref)
        if isinstance(node, (Constant, Parameter)):
            v = _scalar(node)
            return {_ONE: v} if v else {}
        if isinstance(node, SumOverExpression):
            out: dict = {}
            for t in node.terms:
                self.add(out, memo[id(t)])
            return out
        if isinstance(node, UnaryOp):
            return {m: -c for m, c in memo[id(node.operand)].items()}
        if isinstance(node, SumExpression):
            return dict(memo[id(node.operand)])
        left, right = memo[id(node.left)], memo[id(node.right)]
        if node.op in ("+", "-"):
            out = dict(left)
            self.add(out, right, 1 if node.op == "+" else -1)
            return out
        if node.op == "*":
            return self.mul(left, right)
        if node.op == "/":
            if set(right) - {_ONE} or not right.get(_ONE):
                raise Decline("division by a non-constant or zero")
            d = right[_ONE]
            return {m: Fraction(c) / d for m, c in left.items()}
        if node.op == "**":
            if set(right) - {_ONE}:
                raise Decline("non-constant exponent")
            k = right.get(_ONE, Fraction(0))
            if k.denominator != 1 or not 0 <= k <= MAX_POWER:
                raise Decline("exponent not a small non-negative integer")
            out = {_ONE: Fraction(1)}
            for _ in range(int(k)):
                out = self.mul(out, left)
            return out
        raise Decline(f"operator {node.op!r}")


# ---------------------------------------------------------------------------
# Model capture
# ---------------------------------------------------------------------------


@dataclass
class Capture:
    """The reduced problem: minimize ``sign * objective`` over the cube.

    ``poly`` maps frozensets of coordinate indices to exact rationals and is the
    function to MINIMIZE (already multiplied by ``sign``). Coordinate ``i`` sets
    variable element ``coords[i] = (var, elem)`` to ``lo[i] + (hi[i]-lo[i]) * y_i``.
    """

    poly: dict
    coords: list
    lo: list
    hi: list
    sign: int  # +1 minimize, -1 maximize: user objective = sign * min-poly value
    carrier: Optional[tuple[Variable, Fraction, Fraction, dict]]  # tau, a, rhs, g(x)
    fixed_values: dict  # key -> Fraction for fixed variables
    other_values: dict  # key -> float for variables the objective does not read


def _domains(model: Model, carrier: Optional[Variable]):
    boolean: set = set()
    fixed: dict = {}
    box: dict = {}
    for var in model._variables:
        if carrier is not None and var is carrier:
            continue
        lbs = np.asarray(var.lb, dtype=np.float64).reshape(-1)
        ubs = np.asarray(var.ub, dtype=np.float64).reshape(-1)
        for e in range(var.size):
            key = (var._index, e)
            lb, ub = float(lbs[e]), float(ubs[e])
            if var.var_type in (VarType.BINARY, VarType.INTEGER):
                lo = math.ceil(lb) if lb > -_FREE else None
                hi = math.floor(ub) if ub < _FREE else None
                if lo is None or hi is None or lo > hi:
                    raise Decline("unbounded or empty integer domain")
                if lo == hi:
                    fixed[key] = Fraction(lo)
                elif lo == 0 and hi == 1:
                    boolean.add(key)
                else:
                    raise Decline("general integer variable")
            elif var.var_type == VarType.CONTINUOUS:
                if lb == ub and math.isfinite(lb):
                    fixed[key] = _exact(lb)
                elif lb > -_FREE and ub < _FREE and lb < ub:
                    box[key] = (_exact(lb), _exact(ub))
                else:
                    box[key] = None  # unbounded: allowed only if never read
            else:
                raise Decline(f"variable type {var.var_type}")
    return boolean, fixed, box


def _carrier(model: Model, mu: int):
    """``(tau, row_index)`` for the objective-variable convention, else ``None``."""
    assert model._objective is not None
    expr = model._objective.expression
    if not isinstance(expr, Variable) or expr.size != 1 or expr.shape != ():
        return None
    if expr.var_type != VarType.CONTINUOUS:
        return None
    lb = float(np.asarray(expr.lb).reshape(()))
    ub = float(np.asarray(expr.ub).reshape(()))
    if lb > -_FREE or ub < _FREE:
        return None
    # With a single row, that row is the only candidate. capture() validates it
    # exactly (tau linear, on the improving side) and declines otherwise. A generic
    # row search here cost 43 s on hadamard_9 and is not needed.
    if len(model._constraints) != 1:
        return None
    return (expr, 0)


def capture(model: Model, deadline: Optional[float] = None) -> Capture:
    """Read ``model`` into a :class:`Capture`, or raise :class:`Decline`."""
    from discopt._relax.binary_multilinear_reform import _model_carries_unsupported_state

    if model._objective is None:
        raise Decline("no objective")
    # At most one row (the objective-variable carrier) can be accepted; say no before
    # the carrier search, which scans every row (seconds on faclay80).
    if len(model._constraints) > 1:
        raise Decline("constraints beyond the objective row")
    if _model_carries_unsupported_state(model) or getattr(model, "_complementarities", None):
        raise Decline("model carries structure outside rows")
    mu = -1 if model._objective.sense == ObjectiveSense.MAXIMIZE else 1
    found = _carrier(model, mu)
    tau = found[0] if found else None
    rows = [c for i, c in enumerate(model._constraints) if not (found and i == found[1])]
    if rows:
        raise Decline("constraints beyond the objective row")
    boolean, fixed, box = _domains(model, tau)
    ex = _Expander(boolean=boolean, fixed=fixed, deadline=deadline)
    carrier = None
    if found is None:
        poly = ex.expand(model._objective.expression)  # the user objective f(x)
    else:
        row = model._constraints[found[1]]
        if not isinstance(row, Constraint):
            raise Decline("objective row is not a plain row")
        # tau is unbounded continuous: keep it as a non-Boolean key and read its
        # coefficient off the exact expansion.
        assert tau is not None
        tkey = (tau._index, 0)
        body = ex.expand(row.body)
        a = Fraction(0)
        g: dict = {}
        for m, c in body.items():
            if tkey in m:
                if m != frozenset((tkey,)):
                    raise Decline("objective variable enters nonlinearly")
                a = c
            else:
                g[m] = c
        if a == 0:
            raise Decline("objective variable has no coefficient")
        rhs = _exact(row.rhs)
        sense = row.sense
        # min tau: the row must bound tau from below; max tau: from above.
        ok = sense == "==" or ((sense == ">=" and mu * a > 0) or (sense == "<=" and mu * a < 0))
        if not ok:
            raise Decline("objective row does not bind on the improving side")
        # tau* = (rhs - g(x)) / a  =>  f(x) = rhs/a - g(x)/a
        poly = {m: -Fraction(c) / a for m, c in g.items()}
        poly[_ONE] = poly.get(_ONE, 0) + Fraction(rhs) / a
        if not poly[_ONE]:
            del poly[_ONE]
        carrier = (tau, a, rhs, g)
    # Map read variables to coordinates; anything unbounded that is read declines.
    keys = sorted({k for m in poly for k in m})
    coords: list = []
    lo: list[Fraction] = []
    hi: list[Fraction] = []
    index: dict = {}
    for k in keys:
        if k in boolean:
            lo_k, hi_k = Fraction(0), Fraction(1)
        elif k in box and box[k] is not None:
            lo_k, hi_k = box[k]
        else:
            raise Decline("objective reads an unbounded variable")
        index[k] = len(coords)
        coords.append(ex.variables[k])
        lo.append(lo_k)
        hi.append(hi_k)
    if len(coords) > MAX_COORDINATES:
        raise Decline("too many coordinates")
    # Substitute x_k = lo + (hi - lo) * y for box coordinates and multiply by mu.
    reduced: dict = {}
    for m, c in poly.items():
        part = {_ONE: Fraction(mu) * c}
        for k in m:
            i = index[k]
            if lo[i] == 0 and hi[i] == 1:
                factor = {frozenset((i,)): Fraction(1)}
            else:
                factor = {frozenset((i,)): hi[i] - lo[i]}
                if lo[i]:
                    factor[_ONE] = lo[i]
            part = ex.mul(part, factor)
        ex.add(reduced, part)
    others = {}
    read = set(keys)
    for var in model._variables:
        if var is tau:
            continue
        lbs = np.asarray(var.lb, dtype=np.float64).reshape(-1)
        ubs = np.asarray(var.ub, dtype=np.float64).reshape(-1)
        for e in range(var.size):
            key = (var._index, e)
            if key in read or key in fixed:
                continue
            # Unread and unconstrained: any value in its domain is optimal.
            others[key] = float(min(max(0.0, lbs[e]), ubs[e]))
    return Capture(reduced, coords, lo, hi, mu, carrier, fixed, others)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Elimination
# ---------------------------------------------------------------------------


def _flip_symmetric(terms: dict[frozenset, int]) -> bool:
    """Exactly: is ``p(y) == p(1 - y)`` as polynomials (constant included)?"""
    flipped: dict = {}
    work = 0
    for m, c in terms.items():
        items = sorted(m)
        work += 1 << len(items)
        if work > MAX_EXPAND_OPS:
            return False
        for mask in range(1 << len(items)):
            sub = frozenset(items[i] for i in range(len(items)) if mask >> i & 1)
            v = flipped.get(sub, 0) + (c if len(sub) % 2 == 0 else -c)
            if v:
                flipped[sub] = v
            else:
                flipped.pop(sub, None)
    return flipped == {m: c for m, c in terms.items() if c}


def _min_fill_order(
    adj: dict[int, set[int]],
    deadline: Optional[float],
    rank: Optional[dict[int, int]] = None,
) -> tuple[list[int], int]:
    """Greedy min-fill elimination order (ties: degree, index) and its width.

    With ``rank``, a vertex of a lower rank is always taken first: min-fill within
    each layer of a level structure, layer by layer.
    """
    adj = {v: set(n) for v, n in adj.items()}
    rank = rank or {}

    def fill(v: int) -> int:
        nb = sorted(adj[v])
        f = 0
        for i, a in enumerate(nb):
            na = adj[a]
            for b in nb[i + 1 :]:
                if b not in na:
                    f += 1
        return f

    score = {v: (rank.get(v, 0), fill(v), len(adj[v]), v) for v in adj}
    order: list[int] = []
    width = 0
    while adj:
        if deadline is not None and len(order) % 64 == 0 and time.perf_counter() > deadline:
            raise Decline("deadline while ordering")
        v = min(score.values())[3]
        nb = adj.pop(v)
        del score[v]
        width = max(width, len(nb))
        if width > MAX_TABLE_BITS:
            raise Decline(f"elimination width above {MAX_TABLE_BITS}")
        order.append(v)
        touched = set(nb)
        for a in nb:
            adj[a].discard(v)
            adj[a] |= nb - {a}
        for a in nb:
            touched |= adj[a]
        for a in touched:
            if a in adj:
                score[a] = (rank.get(a, 0), fill(a), len(adj[a]), a)
    return order, width


def _order_width(adj: dict[int, set[int]], order: list[int], cap: int) -> Optional[int]:
    """Width of eliminating in ``order`` (largest neighbourhood met), ``None`` above cap."""
    adj = {v: set(n) for v, n in adj.items()}
    width = 0
    for v in order:
        nb = adj.pop(v)
        width = max(width, len(nb))
        if width > cap:
            return None
        for a in nb:
            adj[a].discard(v)
            adj[a] |= nb - {a}
    return width


def _layer_orders(adj: dict[int, set[int]]) -> list[list[int]]:
    """Cuthill-McKee breadth-first orders from a pseudo-peripheral vertex of each
    component (George and Liu 1979), and their reverses.

    On graphs that are long and thin (a chain of narrow layers, such as round-robin
    objectives) eliminating layer by layer keeps the frontier at about one layer,
    where greedy min-fill can wander into much wider orders.
    """

    def bfs(start: int, allowed: set[int]) -> list[list[int]]:
        levels, seen, frontier = [], {start}, [start]
        while frontier:
            levels.append(frontier)
            nxt = []
            for v in frontier:
                for u in sorted(adj[v], key=lambda u: (len(adj[u]), u)):
                    if u in allowed and u not in seen:
                        seen.add(u)
                        nxt.append(u)
            frontier = nxt
        return levels

    order: list[int] = []
    remaining = set(adj)
    while remaining:
        start = min(remaining, key=lambda v: (len(adj[v]), v))
        component = set()
        for _ in range(8):  # pseudo-peripheral search
            levels = bfs(start, remaining)
            component = {v for lv in levels for v in lv}
            far = min(levels[-1], key=lambda v: (len(adj[v]), v))
            if len(bfs(far, remaining)) <= len(levels):
                break
            start = far
        for lv in bfs(start, remaining):
            order.extend(lv)
        remaining -= component
    return [order, list(reversed(order))]


def _peripheral_levels(adj: dict[int, set[int]]) -> dict[int, int]:
    """Layer index of every vertex: breadth-first distance, per component, from the
    set of minimum-degree vertices on one side of the component.

    Within a component, take ``d``, the lowest-index vertex of minimum degree, and
    ``e``, a minimum-degree vertex farthest from it; the sources are the
    minimum-degree vertices strictly nearer ``d`` than ``e`` (or ``{d}``). On a
    chain of narrow layers whose end layers hold the minimum-degree vertices, the
    layers found are the chain's own (the level rule of the SECQUOIA "Exact Boolean
    optimization" write-up, used here only to propose an order: any order is exact).
    """

    def dist(sources: list[int], allowed: set[int]) -> dict[int, int]:
        out = {s: 0 for s in sources}
        frontier = list(sources)
        while frontier:
            nxt = []
            for v in frontier:
                for u in adj[v]:
                    if u in allowed and u not in out:
                        out[u] = out[v] + 1
                        nxt.append(u)
            frontier = nxt
        return out

    rank: dict[int, int] = {}
    remaining = set(adj)
    base = 0
    while remaining:
        seed = min(remaining)
        component = set(dist([seed], remaining))
        low = min(len(adj[v]) for v in component)
        vmin = sorted(v for v in component if len(adj[v]) == low)
        d = vmin[0]
        dd = dist([d], component)
        e = max(vmin, key=lambda v: (dd[v], -v))
        de = dist([e], component)
        sources = [v for v in vmin if dd[v] < de[v]] or [d]
        levels = dist(sources, component)
        for v, k in levels.items():
            rank[v] = base + k
        base += max(levels.values()) + 1
        remaining -= component
    return rank


@dataclass
class Elimination:
    """Result of :func:`minimize`: the exact minimum of the integer polynomial."""

    value: int
    y: list[int]
    width: int
    cells: int


def minimize(
    terms: dict[frozenset, int],
    n: int,
    *,
    deadline: Optional[float] = None,
    order: Optional[list[int]] = None,
) -> Elimination:
    """Exact ``min`` of ``sum_M terms[M] * prod_{i in M} y_i`` over ``{0,1}^n``.

    Coefficients are Python ints with ``sum |c| < 2**62``. Raises :class:`Decline`
    when a width, cell or time budget would be exceeded. ``order`` fixes the
    elimination order (tests use it to check that every order gives the same value).
    """
    if sum(abs(c) for c in terms.values()) >= _INT_LIMIT:
        raise Decline("coefficients too large for exact int64 tables")
    total = int(terms.get(_ONE, 0))
    mono = {m: int(c) for m, c in terms.items() if m and c}
    adj: dict[int, set[int]] = {}
    for m in mono:
        for i in m:
            adj.setdefault(i, set()).update(m - {i})
    if order is not None:
        given = _order_width(adj, [v for v in order if v in adj], 64)
        if given is None:
            raise Decline("given order wider than 64")
        width = given
        order = [v for v in order if v in adj]
    else:
        order, width = _choose_order(adj, deadline)
    pos = {v: t for t, v in enumerate(order)}
    # Work estimate before any table is built.
    buckets: dict[int, list] = {v: [] for v in order}
    for m, c in mono.items():
        mscope = tuple(sorted(m, key=pos.__getitem__))
        buckets[mscope[0]].append((mscope, c))
    est_adj = {v: set(n) for v, n in adj.items()}
    cells = trace = 0
    for v in order:
        nb = est_adj.pop(v)
        k = len(nb) + 1
        direct = sum(1 << (k - len(s)) for s, _ in buckets[v])
        # monomials (direct or zeta, as below), then factor sums, min and argmin
        cells += min(direct, k << (k - 1)) + (4 << k)
        trace += 1 << len(nb)
        for a in nb:
            est_adj[a].discard(v)
            est_adj[a] |= nb - {a}
    if cells > MAX_TOTAL_CELLS or trace > MAX_TRACE_CELLS:
        raise Decline("elimination work above budget")
    if deadline is not None and cells / _OPS_PER_SECOND > deadline - time.perf_counter():
        raise Decline("estimated elimination time above the time budget")
    # A bucket item is (scope, table): an int64 table of shape (2,)*len(scope) over a
    # scope sorted by elimination position, or an int for a monomial (its
    # coefficient at the all-ones corner of its scope).
    argmins: dict[int, tuple[tuple, tuple, np.ndarray]] = {}
    for v in order:
        if deadline is not None and time.perf_counter() > deadline:
            raise Decline("deadline while eliminating")
        items = buckets.pop(v)
        if not items:
            continue
        scope = sorted({u for s, _ in items for u in s}, key=pos.__getitem__)
        k = len(scope)
        ax = {u: i for i, u in enumerate(scope)}
        table = np.zeros((2,) * k, dtype=np.int64)
        monomials = [(s, f) for s, f in items if not isinstance(f, np.ndarray)]
        # Adding a monomial directly touches 2**(k - degree) entries; the zeta
        # transform below touches k * 2**(k-1) once. Take the cheaper.
        direct = sum(1 << (k - len(s)) for s, _ in monomials)
        zeta = bool(monomials) and direct > k << (k - 1)
        for s, f in monomials:
            idx: list = [0 if zeta else slice(None)] * k
            for u in s:
                idx[ax[u]] = 1
            table[tuple(idx)] += f
        if zeta:
            # Subset-sum (zeta) transform: entry S becomes the sum of the
            # coefficients of the monomials contained in S, i.e. their value at S.
            for axis in range(k):
                lo_ix: list = [slice(None)] * k
                hi_ix: list = [slice(None)] * k
                lo_ix[axis], hi_ix[axis] = 0, 1
                table[tuple(hi_ix)] += table[tuple(lo_ix)]
        for s, f in items:
            if isinstance(f, np.ndarray):
                shape = [1] * k
                for u in s:
                    shape[ax[u]] = 2
                table += f.reshape(shape)
        arg = np.argmin(table, axis=0)  # ties -> 0
        reduced = np.min(table, axis=0)
        rest = tuple(scope[1:])
        argmins[v] = (rest, arg.shape, np.packbits(arg.astype(np.uint8).ravel()))
        if rest:
            buckets[rest[0]].append((rest, reduced))
        else:
            total += int(reduced)
    y = [0] * n
    for v in reversed(order):
        if v not in argmins:
            continue
        kept, kshape, packed = argmins[v]
        flat = int(np.ravel_multi_index(tuple(y[u] for u in kept), kshape)) if kept else 0
        y[v] = int(packed[flat >> 3] >> (7 - (flat & 7))) & 1
    # Exact check of the witness against the integer polynomial.
    value = int(terms.get(_ONE, 0)) + sum(c for m, c in mono.items() if all(y[i] for i in m))
    if value != total:
        raise AssertionError(f"elimination witness value {value} != computed minimum {total}")
    return Elimination(total, y, width, cells)


def _choose_order(adj: dict[int, set[int]], deadline: Optional[float]) -> tuple[list[int], int]:
    """The narrowest of the candidate orders (breadth-first and min-fill variants)."""
    order, width = None, MAX_TABLE_BITS + 1
    for candidate in _layer_orders(adj):
        w = _order_width(adj, candidate, min(width - 1, MAX_TABLE_BITS))
        if w is not None:
            order, width = candidate, w
    levels = _peripheral_levels(adj)
    top = max(levels.values(), default=0)
    for rank in (None, levels, {v: top - k for v, k in levels.items()}):
        try:
            fill_order, fill_width = _min_fill_order(adj, deadline, rank)
        except Decline as why:
            if "deadline" in str(why):
                raise
            continue
        if fill_width < width:
            order, width = fill_order, fill_width
    if order is None:
        raise Decline(f"elimination width above {MAX_TABLE_BITS}")
    return order, width


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------


def _round_bound(value: Fraction, down: bool) -> float:
    f = float(value)
    if down and Fraction(f) > value:
        f = math.nextafter(f, -math.inf)
    if not down and Fraction(f) < value:
        f = math.nextafter(f, math.inf)
    return f


def solve(
    model: Model, *, time_limit: float, budget_fraction: float = 0.5
) -> Optional[SolveResult]:
    """Solve ``model`` exactly if it is in scope; ``None`` on a decline.

    Spends at most ``budget_fraction * time_limit`` seconds before declining.
    """
    t0 = time.perf_counter()
    deadline = t0 + budget_fraction * float(time_limit)
    # Reading the model must stay cheap next to the solve it may replace.
    capture_s = min(CAPTURE_MAX_SECONDS, max(CAPTURE_SECONDS, 0.02 * float(time_limit)))
    capture_deadline = min(deadline, t0 + capture_s)
    try:
        cap = capture(model, capture_deadline)
        poly = cap.poly
        n = len(cap.coords)
        nonconst = [c for m, c in poly.items() if m]
        scale = math.lcm(*(c.denominator for c in nonconst)) if nonconst else 1
        terms = {m: int(c * scale) for m, c in poly.items() if m}
        fixed_coord = None
        if terms and _flip_symmetric({**terms, _ONE: 0}):
            # A complemented minimizer is a minimizer: fix the busiest coordinate.
            deg: dict[int, int] = {}
            for m in terms:
                for i in m:
                    deg[i] = deg.get(i, 0) + 1
            fixed_coord = max(deg, key=lambda i: (deg[i], -i))
            terms = {m: c for m, c in terms.items() if fixed_coord not in m}
        elim = minimize(terms, n, deadline=deadline)
    except Decline as why:
        logger.info("boolean elimination declined: %s", why)
        return None
    y = elim.y
    if fixed_coord is not None:
        y[fixed_coord] = 0
    # Exact value of the reduced (minimized) rational polynomial at the witness.
    exact_min = poly.get(_ONE, Fraction(0)) + Fraction(elim.value, scale)
    at_y = sum(c for m, c in poly.items() if all(y[i] for i in m))
    if at_y != exact_min:
        raise AssertionError(f"rational witness value {at_y} != minimum {exact_min}")
    objective = cap.sign * exact_min  # in the user's sense
    # Assemble the point.
    values: dict = {}
    for key, v in cap.fixed_values.items():
        values[key] = float(v)
    values.update(cap.other_values)
    for i, (var, elem) in enumerate(cap.coords):
        values[(var._index, elem)] = float(cap.lo[i] + (cap.hi[i] - cap.lo[i]) * y[i])
    if cap.carrier is not None:
        tau = cap.carrier[0]
        values[(tau._index, 0)] = float(objective)
    x_flat = np.asarray(
        [values.get((var._index, e), 0.0) for var in model._variables for e in range(var.size)],
        dtype=np.float64,
    )
    from discopt.gp import _x_flat_to_dict
    from discopt.validation.feasibility import verify_point

    check = verify_point(model, x_flat, with_objective=True)
    if not check.ok:
        raise AssertionError(f"boolean elimination witness rejected by verify_point: {check}")
    obj_eval = float(check.objective) if check.objective is not None else float("nan")
    tol = 1e-6 * max(1.0, abs(float(objective)))
    if not abs(obj_eval - float(objective)) <= tol:
        raise AssertionError(
            f"model objective {obj_eval} at the witness disagrees with exact {float(objective)}"
        )
    minimize_sense = cap.sign == 1
    bound = _round_bound(objective, down=minimize_sense)
    wall = time.perf_counter() - t0
    logger.info(
        "boolean elimination: %d coordinates, width %d, %d cells, %.3f s",
        n,
        elim.width,
        elim.cells,
        wall,
    )
    return SolveResult(
        status="optimal",
        objective=float(objective),
        bound=bound,
        gap=0.0,
        x=_x_flat_to_dict(model, x_flat),
        node_count=0,
        wall_time=wall,
        convex_fast_path=False,
        gap_certified=True,
        _model=model,
        algorithm_route=(
            "boolean-elimination: exact variable elimination over the Boolean cube "
            f"({n} coordinates, width {elim.width})"
        ),
    )
