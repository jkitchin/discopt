"""Connected-components decomposition, a port of SCIP's ``components`` presolver.

SCIP's ``presol_components`` / ``cons_components`` (Gamrath, Koch, Maher et al.)
finds the connected components of the variable-constraint graph after presolve
has fixed what it can, solves each independent component on its own, and adds
their objectives. A branch-and-bound over the union of independent blocks has
to close the gap of all of them jointly, so on a decomposable model this is the
difference between solving three small problems and one product-sized one.
This module ports the idea, not the code: it is an independent implementation
over discopt's own expression DAG, and no SCIP source was translated.

Measured entry experiment (performance-plan §148.7/§148.8): on ``carton9`` SCIP
with the ``components`` presolver disabled keeps 247 variables / 41 nonlinear
rows, and discopt on that model is no better than on the original (512, bound
60, optimum 205.137); with it enabled SCIP splits the model into blocks of 105,
99 and 48 variables, and discopt on SCIP's presolved model reaches 205.137 with
bound 167.9. discopt's own graph was one block, because two things link it that
are not real couplings over the presolved box:

* **products annihilated by a variable fixed at zero** (``x3*x11`` with
  ``x11 = 0``), which keep ``x3`` in a row it no longer affects;
* **rows redundant over the box** (every point of the box satisfies them).

Ignoring both, discopt's graph splits into [105, 99, 60], SCIP's split up to
probing.

Exactness
---------
Let ``B`` be the box of a root presolve run on a copy of the model
(:func:`presolved_copy`). That presolve only removes infeasible points (an
optimality-derived box is refused by ``propagate_bounds_to_model``, and the
route declines), so every feasible point of the model lies in ``B``. Over ``B``:

* a row whose interval enclosure (outward-rounded) lies inside its feasible
  set holds at every point, so dropping it changes no feasible set;
* a product with a factor that is identically zero is zero at every point,
  provided the other factor is defined everywhere (it is built only from
  ``+``, ``-``, ``*``, negation, constants and variables: a *total* expression,
  so ``0 * log(x)`` is never annihilated);
* a variable fixed in ``B`` (``lb == ub``) is a constant.

What remains partitions the free variables into groups that share no row and
no objective term, so the model is the sum of independent problems over
``B``. Each group is solved on a copy of the presolved model in which every
other free variable is fixed at a point of ``B``: those variables reach the
group's rows only through annihilated products and its objective only through
terms with no free variable, so the value chosen does not matter. The optimum
of the model is the sum of the group optima and its proven bound is the sum of
the group bounds (each in the user's sense, so the sum holds for MAXIMIZE as
for MINIMIZE). Objective terms with no free variable are constants over ``B``;
they are carried by one group, the largest, whose copy evaluates them exactly.

The combined point is verified on the ORIGINAL model with
:func:`~discopt.validation.feasibility.verify_point` (#772 false-primal guard),
and its objective there must agree with the sum of the group objectives or the
route raises: a disagreement means the split was wrong, and then so is the
summed bound.

Graduated default ON (``DISCOPT_COMPONENTS=0`` opts out) on its panel: see the
flag-retirement audit row and performance-plan §148.8. Pure LP and MILP are left
to HiGHS, whose presolve decomposes them.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

if TYPE_CHECKING:
    from discopt.modeling.core import SolveResult

logger = logging.getLogger(__name__)

FLAG = "DISCOPT_COMPONENTS"


def components_enabled() -> bool:
    """Default ON since its graduation panel (flag-retirement audit row);
    ``DISCOPT_COMPONENTS=0`` restores the whole-model solve."""
    return os.environ.get(FLAG, "1").strip().lower() not in ("0", "false", "off", "no")


# --------------------------------------------------------------------------
# Outward-rounded interval arithmetic over the presolved box
# --------------------------------------------------------------------------

_INF = math.inf


def _down(v: float) -> float:
    return v if math.isinf(v) or math.isnan(v) else math.nextafter(v, -_INF)


def _up(v: float) -> float:
    return v if math.isinf(v) or math.isnan(v) else math.nextafter(v, _INF)


def _add(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    lo = a[0] + b[0]
    hi = a[1] + b[1]
    return (_down(lo) if not math.isnan(lo) else -_INF, _up(hi) if not math.isnan(hi) else _INF)


def _neg(a: tuple[float, float]) -> tuple[float, float]:
    return (-a[1], -a[0])


def _mul(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    prods = []
    for x in a:
        for y in b:
            if (x == 0.0 and math.isinf(y)) or (y == 0.0 and math.isinf(x)):
                prods.append(0.0)  # an endpoint 0 times an unbounded end: the factor is 0
            else:
                prods.append(x * y)
    if any(math.isnan(p) for p in prods):
        return (-_INF, _INF)
    return (_down(min(prods)), _up(max(prods)))


_UNKNOWN = (-_INF, _INF)


@dataclass
class _Info:
    """What a subexpression contributes over the presolved box."""

    free: frozenset[int]  # flat indices of the free (non-fixed) variables it depends on
    zero: bool  # identically zero over the box
    total: bool  # built only from +, -, *, neg, constants, variables: defined everywhere
    ivl: tuple[float, float]  # outward-rounded enclosure over the box


# --------------------------------------------------------------------------
# The split
# --------------------------------------------------------------------------


@dataclass
class Group:
    """One independent block: free variables, its rows, its objective terms."""

    variables: list[int]  # flat indices
    constraints: list[int]  # positions in model._constraints
    terms: list[tuple[float, Any]] = field(default_factory=list)  # (sign, expression)


@dataclass
class Split:
    """The presolved model and its independent groups (largest first)."""

    model: Any  # the presolved clone the groups refer to
    groups: list[Group]
    n_redundant: int
    n_annihilated: int
    lb: np.ndarray
    ub: np.ndarray
    integral: np.ndarray


#: Blocks of at most this many variables stay in the main group (see ``find_split``).
_TINY = 10
#: Share of the time limit the side groups may spend before the main group runs.
_SIDE_POOL = 0.5


def _absorb(into: Group, other: Group) -> None:
    """Fold ``other`` into ``into`` (two independent blocks solved as one)."""
    into.variables = sorted(into.variables + other.variables)
    into.constraints = sorted(into.constraints + other.constraints)
    into.terms = into.terms + other.terms


class _Unsupported(Exception):
    """The model holds something the split does not model; decline the route."""


def _flat_layout(model) -> tuple[list[int], int]:
    offsets = []
    n = 0
    for v in model._variables:
        offsets.append(n)
        n += int(v.size)
    return offsets, n


def model_supported(model) -> Optional[str]:
    """``None`` if the split can model ``model``, else the reason it cannot."""
    from discopt.modeling.core import Constraint

    if model._objective is None:
        return "no objective"
    if any(type(c) is not Constraint for c in model._constraints):
        return "declared logic (indicator, disjunction, SOS or logical) rows"
    for attr in (
        "_complementarities",
        "_if_else_auxes",
        "_piecewise_domains",
        "_simplex_lowerings",
        "_gdp_factory_disjunctions",
        "_builder_linear_blocks",
        "_lowered_complementarities",
    ):
        if getattr(model, attr, None):
            return f"model carries {attr}"
    if getattr(model, "_builder_linear_objective", None) is not None:
        return "fast-API linear objective"
    if getattr(model, "_builder_quadratic_objective", None) is not None:
        return "fast-API quadratic objective"
    return None


def find_split(presolved, box: Optional[tuple[np.ndarray, np.ndarray]] = None) -> Optional[Split]:
    """Partition ``presolved`` (bounds already presolved) into independent groups.

    Returns ``None`` when there are fewer than two groups that need a solve.
    Raises :class:`_Unsupported` on a structure it does not model (the caller
    then solves the model whole).
    """
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        IndexExpression,
        Parameter,
        UnaryOp,
        Variable,
        VarType,
        _iter_model_leaves,
    )

    offsets, n = _flat_layout(presolved)
    var_index = {id(v): k for k, v in enumerate(presolved._variables)}
    if box is not None:
        lb = np.asarray(box[0], dtype=np.float64)
        ub = np.asarray(box[1], dtype=np.float64)
        if lb.shape != (n,) or ub.shape != (n,):
            raise _Unsupported(f"the presolved box has {lb.shape} elements, the model {n}")
    else:
        lb = np.concatenate(
            [np.ravel(np.asarray(v.lb, dtype=np.float64)) for v in presolved._variables]
        )
        ub = np.concatenate(
            [np.ravel(np.asarray(v.ub, dtype=np.float64)) for v in presolved._variables]
        )
    integral = np.concatenate(
        [
            np.full(int(v.size), v.var_type in (VarType.BINARY, VarType.INTEGER))
            for v in presolved._variables
        ]
    )
    if np.any(lb > ub):
        raise _Unsupported("the presolved box is empty")
    fixed = lb == ub

    def block_elements(v) -> list[int]:
        k = var_index.get(id(v))
        if k is None:
            raise _Unsupported(f"variable {v.name!r} is not a variable of this model")
        return list(range(offsets[k], offsets[k] + int(v.size)))

    def free_of(elements) -> frozenset[int]:
        return frozenset(j for j in elements if not fixed[j])

    def conservative(node) -> _Info:
        els: list[int] = []
        for leaf in _iter_model_leaves(node):
            if isinstance(leaf, Variable):
                els.extend(block_elements(leaf))
        return _Info(free_of(els), False, False, _UNKNOWN)

    memo: dict[int, _Info] = {}

    def scalar_element(node) -> Optional[int]:
        """Flat index of a scalar variable leaf or scalar index into one, else None."""
        if isinstance(node, Variable):
            if int(node.size) == 1:
                return block_elements(node)[0]
            return None
        if isinstance(node, IndexExpression) and isinstance(node.base, Variable):
            k = var_index.get(id(node.base))
            if k is None:
                raise _Unsupported(f"variable {node.base.name!r} is not a variable of this model")
            shape = tuple(node.base.shape or ())
            try:
                sel = np.arange(int(node.base.size)).reshape(shape)[node.index]
            except (IndexError, TypeError, ValueError):
                return None
            if np.ndim(sel) == 0:
                return offsets[k] + int(sel)
        return None

    def kids(node) -> tuple:
        """The children ``combine`` reads, or ``()`` for a node it closes itself."""
        if isinstance(node, BinaryOp) and node.op in ("+", "-", "*"):
            if scalar_element(node) is None:
                return (node.left, node.right)
        if isinstance(node, UnaryOp) and node.op == "neg":
            return (node.operand,)
        return ()

    def combine(node) -> _Info:
        if isinstance(node, Constant):
            val = np.asarray(node.value, dtype=np.float64)
            if val.size != 1:
                return _Info(frozenset(), bool(np.all(val == 0.0)), False, _UNKNOWN)
            c = float(val.reshape(-1)[0])
            if not math.isfinite(c):
                return _Info(frozenset(), False, False, _UNKNOWN)
            return _Info(frozenset(), c == 0.0, True, (c, c))
        if isinstance(node, Parameter):
            return _Info(frozenset(), False, False, _UNKNOWN)
        j = scalar_element(node)
        if j is not None:
            lo, hi = float(lb[j]), float(ub[j])
            if fixed[j]:
                return _Info(frozenset(), lo == 0.0, True, (lo, hi))
            return _Info(frozenset((j,)), False, True, (lo, hi))
        if isinstance(node, (Variable, IndexExpression)):
            return conservative(node)
        if isinstance(node, BinaryOp) and node.op in ("+", "-", "*"):
            a = memo[id(node.left)]
            b = memo[id(node.right)]
            if node.op == "*":
                # Annihilation: a factor identically zero makes the product zero at
                # every point where the other factor is defined -- everywhere, when
                # that factor is total.
                if (a.zero and b.total) or (b.zero and a.total):
                    return _Info(frozenset(), True, True, (0.0, 0.0))
                return _Info(a.free | b.free, False, a.total and b.total, _mul(a.ivl, b.ivl))
            ivl = _add(a.ivl, b.ivl) if node.op == "+" else _add(a.ivl, _neg(b.ivl))
            return _Info(a.free | b.free, a.zero and b.zero, a.total and b.total, ivl)
        if isinstance(node, UnaryOp) and node.op == "neg":
            a = memo[id(node.operand)]
            return _Info(a.free, a.zero, a.total, _neg(a.ivl))
        return conservative(node)

    def walk(root) -> _Info:
        """Post-order without recursion: a long ``+`` chain is thousands deep."""
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if id(node) in memo:
                continue
            ch = kids(node)
            if expanded or not ch:
                memo[id(node)] = combine(node)
                continue
            stack.append((node, True))
            for c in ch:
                if id(c) not in memo:
                    stack.append((c, False))
        return memo[id(root)]
        if isinstance(node, BinaryOp) and node.op in ("+", "-", "*"):
            a = walk(node.left)
            b = walk(node.right)
            if node.op == "*":
                # Annihilation: a factor identically zero makes the product zero at
                # every point where the other factor is defined -- everywhere, when
                # that factor is total.
                if (a.zero and b.total) or (b.zero and a.total):
                    return _Info(frozenset(), True, True, (0.0, 0.0))
                return _Info(a.free | b.free, False, a.total and b.total, _mul(a.ivl, b.ivl))
            ivl = _add(a.ivl, b.ivl) if node.op == "+" else _add(a.ivl, _neg(b.ivl))
            return _Info(a.free | b.free, a.zero and b.zero, a.total and b.total, ivl)
        if isinstance(node, UnaryOp) and node.op == "neg":
            a = walk(node.operand)
            return _Info(a.free, a.zero, a.total, _neg(a.ivl))
        return conservative(node)

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def unite(items: frozenset[int]) -> Optional[int]:
        it = iter(items)
        first = next(it, None)
        if first is None:
            return None
        r = find(first)
        for j in it:
            s = find(j)
            if s != r:
                parent[s] = r
        return first

    n_redundant = 0
    constant_rows: list[int] = []
    row_anchor: list[Optional[int]] = []
    for c in presolved._constraints:
        if float(c.rhs) != 0.0:
            raise _Unsupported("a row with a non-zero rhs")
        info = walk(c.body)
        lo, hi = info.ivl
        redundant = (
            (c.sense == "<=" and hi <= 0.0)
            or (c.sense == ">=" and lo >= 0.0)
            or (c.sense == "==" and lo == 0.0 and hi == 0.0)
        )
        if redundant:
            n_redundant += 1
            row_anchor.append(None)
            continue
        if not info.free:
            # A constant row the enclosure cannot prove satisfied (a fixed equality
            # one ulp off zero, or a violated row). The largest group's copy carries
            # it and judges it with the solver's own tolerances.
            constant_rows.append(len(row_anchor))
            row_anchor.append(None)
            continue
        row_anchor.append(unite(info.free))

    terms: list[tuple[float, Any]] = []

    todo = [(presolved._objective.expression, 1.0)]
    while todo:
        node, sign = todo.pop()
        if isinstance(node, BinaryOp) and node.op in ("+", "-"):
            todo.append((node.right, sign if node.op == "+" else -sign))
            todo.append((node.left, sign))
        elif isinstance(node, UnaryOp) and node.op == "neg":
            todo.append((node.operand, -sign))
        else:
            terms.append((sign, node))
    term_anchor = [unite(walk(t).free) for _, t in terms]

    n_annihilated = 0
    for node_id, info in memo.items():
        if info.zero and info.total and info.ivl == (0.0, 0.0):
            n_annihilated += 1

    by_root: dict[int, Group] = {}
    for j in range(n):
        if not fixed[j]:
            by_root.setdefault(find(j), Group([], [])).variables.append(j)
    for i, anchor in enumerate(row_anchor):
        if anchor is not None:
            by_root[find(anchor)].constraints.append(i)
    constant_terms = []
    for (sign, t), anchor in zip(terms, term_anchor):
        if anchor is None:
            constant_terms.append((sign, t))
        else:
            by_root[find(anchor)].terms.append((sign, t))

    # Blocks with neither rows nor objective terms need no solve: any point of the
    # box serves; the main group's copy carries them. The largest block is the
    # main group, as in SCIP, where it stays in the main problem. A block of at
    # most ``_TINY`` variables is folded into it: a nested solve costs a model
    # copy and a presolve, which on 72 small blocks (product2) cost the incumbent.
    work = [g for g in by_root.values() if g.constraints or g.terms]
    idle = [g for g in by_root.values() if not (g.constraints or g.terms)]
    if not work:
        return None
    work.sort(key=lambda g: (-len(g.variables), g.variables[0]))
    main, rest = work[0], work[1:]
    groups = [main] + [g for g in rest if len(g.variables) > _TINY]
    for g in [g for g in rest if len(g.variables) <= _TINY] + idle:
        _absorb(main, g)
    if len(groups) < 2:
        return None
    main.terms.extend(constant_terms)
    main.constraints = sorted(main.constraints + constant_rows)
    return Split(presolved, groups, n_redundant, n_annihilated, lb, ub, integral)


def _point_in_box(lo: float, hi: float, integral: bool) -> float:
    """A point of ``[lo, hi]``, preferring 0, integral where the column is."""
    if lo <= 0.0 <= hi:
        v = 0.0
    elif math.isfinite(lo) and lo > 0.0:
        v = lo
    elif math.isfinite(hi):
        v = hi
    else:
        v = lo if math.isfinite(lo) else 0.0
    if integral:
        c = math.ceil(v - 1e-9)
        v = float(c if c <= hi else math.floor(hi))
    return v


def _group_model(split: Split, group: Group):
    """A copy of the presolved model holding only ``group``'s rows and terms."""
    from discopt.modeling.core import Constant, ObjectiveSense

    memo: dict[int, Any] = {}
    sub = copy.deepcopy(split.model, memo)
    offsets, _ = _flat_layout(sub)
    mine = set(group.variables)
    for k, v in enumerate(sub._variables):
        size = int(v.size)
        # The presolved box as declared bounds: the redundancy and annihilation the
        # split relies on hold over it, and every feasible point lies in it.
        lo = split.lb[offsets[k] : offsets[k] + size].copy()
        hi = split.ub[offsets[k] : offsets[k] + size].copy()
        changed = bool(
            np.any(lo != np.ravel(np.asarray(v.lb, dtype=np.float64)))
            or np.any(hi != np.ravel(np.asarray(v.ub, dtype=np.float64)))
        )
        for e in range(size):
            j = offsets[k] + e
            if j in mine or lo[e] == hi[e]:
                continue
            p = _point_in_box(float(lo[e]), float(hi[e]), bool(split.integral[j]))
            lo[e] = hi[e] = p
            changed = True
        if changed:
            shape = tuple(v.shape or ())
            v.lb = lo.reshape(shape) if shape else lo[0]
            v.ub = hi.reshape(shape) if shape else hi[0]
    sub._constraints = [sub._constraints[i] for i in group.constraints]
    expr: Any = None
    for sign, t in group.terms:
        node = memo[id(t)]
        piece = node if sign > 0 else -node
        expr = piece if expr is None else expr + piece
    if expr is None:
        expr = Constant(0.0)
    if split.model._objective.sense == ObjectiveSense.MAXIMIZE:
        sub.maximize(expr)
    else:
        sub.minimize(expr)
    # The ``.nl`` source describes the whole model; nothing on the solve path reads
    # it, and a copy that is a part of the model must not claim it.
    for attr in ("_nl_repr", "_source_nl_path", "_source_nl_sha256"):
        if attr in sub.__dict__:
            sub.__dict__[attr] = None
    sub._components_inner = True
    return sub


def presolved_copy(model, time_limit_s: float):
    """``model``'s copy with the root presolve's box applied (model itself untouched)."""
    from discopt._relax.presolve_pipeline import propagate_bounds_to_model, run_root_presolve
    from discopt._rust import model_to_repr

    work = model.clone()
    try:
        repr_ = model_to_repr(work, getattr(work, "_builder", None))
    except Exception as exc:  # noqa: BLE001 - a decline, logged by the caller
        # The same build ``solve_model`` attempts, which on failure proceeds
        # without presolve (and warns). Without a presolved box there is no split,
        # so the route declines and the whole-model solve meets the failure itself.
        raise _Unsupported(f"no Rust model repr ({type(exc).__name__}: {exc})") from exc
    repr_, stats = run_root_presolve(
        repr_,
        eliminate=True,
        polynomial=False,
        fbbt=True,
        time_limit_ms=max(1, int(time_limit_s * 1000)),
    )
    if stats.get("terminated_by") == "Infeasible":
        # The box is empty; the whole-model solve proves and reports it.
        raise _Unsupported("root presolve found the model infeasible")
    if stats.get("bounds_optimality_derived"):
        # Not a box of feasible points: the split's exactness argument needs one.
        raise _Unsupported("the presolved box is optimality-derived")
    propagate_bounds_to_model(work, repr_, stats)
    return work


def solve_by_components(
    outer, split: Split, solve_args: dict[str, Any], deadline: float
) -> "SolveResult":
    """Solve each group of ``split``; combine into ``outer``'s :class:`SolveResult`."""
    from discopt.modeling.core import SolveResult, _withhold_false_primal
    from discopt.solver import _resolve_abs_gap_tolerance
    from discopt.solvers._gap import reported_gap
    from discopt.validation.feasibility import verify_point

    t0 = time.perf_counter()
    args = dict(solve_args)
    for derived in ("llm", "sensitivity", "validate"):
        args[derived] = False
    gap_tol = float(args.get("gap_tolerance", 1e-4))
    abs_tol = _resolve_abs_gap_tolerance(args.get("abs_gap_tolerance"))

    # SCIP's schedule (presol_components): the side groups are solved first, each
    # under a work limit, and one that does not close goes back into the main
    # problem. Here the side groups share ``_SIDE_POOL`` of the time, smallest
    # first, each with an equal share of what is left of the pool (a quick group
    # hands its time on). The main group, with every side group that did not
    # close folded back in, gets the rest.
    main = split.groups[0]
    side = sorted(range(1, len(split.groups)), key=lambda g: len(split.groups[g].variables))
    results: dict[int, Any] = {}

    def run(group: Group, budget: float, label: str) -> Any:
        sub = _group_model(split, group)
        args["time_limit"] = budget
        res = sub.solve(**args)
        if not isinstance(res, SolveResult):
            raise TypeError(f"components: expected a SolveResult, got {type(res).__name__}")
        logger.info(
            "components: %s group of %d vars, %d rows -> %s obj=%s bound=%s in %.2fs, %d nodes",
            label,
            len(group.variables),
            len(group.constraints),
            res.status,
            res.objective,
            res.bound,
            res.wall_time,
            res.node_count,
        )
        return res

    pool_end = time.perf_counter() + _SIDE_POOL * max(0.0, deadline - time.perf_counter())
    merged = Group(list(main.variables), list(main.constraints), list(main.terms))
    folded = 0
    for pos, g in enumerate(side):
        budget = max(0.0, pool_end - time.perf_counter()) / (len(side) - pos)
        res = run(split.groups[g], budget, "side")
        if res.status == "infeasible":
            results[g] = res
            break
        if res.status == "optimal" and res.gap_certified and res.x:
            results[g] = res
        else:
            _absorb(merged, split.groups[g])
            folded += 1
    if not any(r.status == "infeasible" for r in results.values()):
        left = max(0.0, deadline - time.perf_counter())
        results[0] = run(merged, left, "main")
    stats: dict[str, Any] = {
        "components/groups": float(len(split.groups)),
        "components/sizes": [len(g.variables) for g in split.groups],
        "components/side_groups_folded_back": float(folded),
        "components/redundant_rows": float(split.n_redundant),
        "components/statuses": [results[g].status for g in sorted(results)],
    }
    node_count = int(sum(r.node_count for r in results.values()))
    wall = time.perf_counter() - t0

    if any(r.status == "infeasible" for r in results.values()):
        # One independent group has no feasible point, so neither does the model.
        culprit = next(r for r in results.values() if r.status == "infeasible")
        out = SolveResult(
            status="infeasible",
            wall_time=wall,
            node_count=node_count,
            solver_stats=stats,
            gap_certified=culprit.gap_certified,
        )
        out._model = outer
        return out

    # ``results`` holds the main solve (key 0, every folded group inside it) and
    # each side group that closed: together they cover every free column once.
    bounds = [r.bound for r in results.values()]
    bound: Optional[float] = None
    if 0 in results and all(b is not None and math.isfinite(b) for b in bounds):
        bound = float(sum(bounds))  # type: ignore[arg-type]

    have_x = 0 in results and all(r.x for r in results.values())
    if not have_x:
        out = SolveResult(
            status="time_limit",
            bound=bound,
            wall_time=wall,
            node_count=node_count,
            solver_stats=stats,
            gap_certified=False,
        )
        out._model = outer
        return out

    # Assemble the point: each free column from its own group's solve, fixed
    # columns at their value (any group's copy carries it).
    offsets, n = _flat_layout(split.model)
    flat = np.empty(n)
    owner = np.full(n, -1)
    for g in results:
        if g != 0:
            owner[split.groups[g].variables] = g
    for k, v in enumerate(split.model._variables):
        for e in range(int(v.size)):
            j = offsets[k] + e
            g = int(owner[j]) if owner[j] >= 0 else 0
            flat[j] = float(np.ravel(np.asarray(results[g].x[v.name], dtype=np.float64))[e])
    sub_obj = float(sum(r.objective for r in results.values()))  # type: ignore[misc]

    check = verify_point(outer, flat, with_objective=True)
    x = {}
    for k, v in enumerate(outer._variables):
        size = int(v.size)
        seg = flat[offsets[k] : offsets[k] + size]
        x[v.name] = seg.reshape(tuple(v.shape)) if v.shape else np.asarray(seg[0])
    gap = reported_gap(sub_obj, bound, abs_tol=abs_tol)
    certified = bound is not None and all(
        r.status == "optimal" and r.gap_certified for r in results.values()
    )
    converged = certified and gap is not None and gap <= gap_tol
    status = (
        "optimal"
        if converged
        else (
            "time_limit" if any(r.status == "time_limit" for r in results.values()) else "feasible"
        )
    )
    out = SolveResult(
        status=status,
        objective=sub_obj,
        bound=bound,
        gap=gap,
        x=x,
        wall_time=wall,
        node_count=node_count,
        solver_stats=stats,
        gap_certified=bool(certified),
    )
    out._model = outer
    if not check.ok:
        logger.error(
            "components: the combined point fails the original model (%s); withholding it",
            check.reason,
        )
        _withhold_false_primal(
            out,
            "the point combined from the components is infeasible in the original "
            f"model ({check.reason}); it was withheld (false-primal guard, #772)",
        )
        stats["components/combined_point_refused"] = 1.0
        return out
    if check.objective is not None:
        scale = max(1.0, abs(sub_obj))
        if abs(float(check.objective) - sub_obj) > 1e-6 * scale:
            raise RuntimeError(
                "components: the original objective at the combined point is "
                f"{check.objective!r}, the sum of the group objectives {sub_obj!r}. "
                "The split is not exact, so the summed bound is not a certificate."
            )
    return out


def try_solve(model, solve_args: dict[str, Any], deadline: float) -> "Optional[SolveResult]":
    """The route's entry, from the caller's top-level ``Model.solve``: the combined
    result, or ``None`` to solve ``model`` whole (the reason is logged).

    It runs before ``solve_model``, on a copy that gets its own root presolve
    (:func:`presolved_copy`). Inside ``solve_model`` the split would read that
    solve's presolve instead, but that presolve comes after the exact rewrites
    (convexity, SOC, factorable lifts), and on the decomposable instances those
    cost most of the budget: the hook was reached at 24.7 s of 30 on arki0003 and
    15.9 s on chp_partload, against 0.49 s and 0.58 s for this copy's presolve and
    split. Every block then repeats its own share of that setup. Here the blocks
    get the whole limit, at the price of a second presolve when the model does
    not split (1.06 s on gastrans582_cold13, the largest measured).
    """
    if solve_args.get("deterministic"):
        # The side groups share a wall-clock pool (``_SIDE_POOL``), so which group
        # closes before it runs out is set by machine speed. ``deterministic`` keeps
        # the whole-model solve, as the other residual wall-clock routes do (#912).
        logger.info("%s: not splitting %r (deterministic=True)", FLAG, model.name)
        return None
    reason = model_supported(model)
    if reason is None:
        from discopt._relax.problem_classifier import ProblemClass, classify_problem

        if classify_problem(model) in (ProblemClass.LP, ProblemClass.MILP):
            # Routed to HiGHS, whose presolve finds its own components; a linear
            # model has no product to annihilate, so the split would add nothing
            # but nested solves.
            reason = "pure LP/MILP (HiGHS presolve decomposes it)"
    if reason is not None:
        logger.info("%s: not splitting %r (%s)", FLAG, model.name, reason)
        return None
    try:
        presolved = presolved_copy(model, max(0.0, deadline - time.perf_counter()))
        split = find_split(presolved)
    except _Unsupported as exc:
        logger.info("%s: not splitting %r (%s)", FLAG, model.name, exc)
        return None
    if split is None:
        logger.info("%s: %r is one block over its presolved box", FLAG, model.name)
        return None
    logger.info(
        "%s: %r splits into %d groups of %s variables (%d rows redundant over the box)",
        FLAG,
        model.name,
        len(split.groups),
        [len(g.variables) for g in split.groups],
        split.n_redundant,
    )
    return solve_by_components(model, split, solve_args, deadline)
