"""Objective-defining-equality relaxation (the SUSPECT "objective constraint").

Many MINLP models -- especially MINLPLib / GAMS instances -- are written as

    minimize  z
    s.t.      z = g(x)            (a single equality "defining" the objective)
              other constraints not involving z

where ``z`` is a *free* scalar variable that appears in exactly one
constraint, affinely. When ``g`` is convex this is a convex problem in
disguise, yet the equality ``z = g(x)`` has a *non-convex* feasible set
(an equality is convex only when its body is affine), so a syntactic
convexity check correctly rejects it and the solver falls back to
nonconvex spatial branch-and-bound -- with no valid lower bound and an
erratic NLP multistart incumbent (issue: du-opt).

The classical fix (BARON, SCIP, and SUSPECT all do this internally) is to
relax the *defining equality* to the inequality the objective binds
against:

    minimize z   s.t.  z >= g(x)        (for ``min``, ``z`` free below)

The objective may use several such variables, each with its own defining
equality, and other terms besides:

    minimize  sum_k c_k z_k + h(x)   s.t.  z_k = g_k(x)   (c_k != 0)

``z_k = g_k(x)`` is then relaxed to ``z_k >= g_k(x)`` where ``c_k > 0`` and to
``z_k <= g_k(x)`` where ``c_k < 0`` (MINLPLib ``torsion*``: two sums of squares
and two linear ones, #2921).

This relaxation is **exact at the optimum**: at any optimum of the relaxed
problem with ``z_k* > g_k(x*)`` we could lower ``z_k*`` to ``g_k(x*)`` -- still
feasible (``z_k >= g_k`` holds), no other constraint involves ``z_k``, and the
objective strictly improves -- contradicting optimality. Hence
``z_k* = g_k(x*)`` for every ``k``: the relaxed optimum is feasible for the
original equalities and has the same objective value. The argument needs no
assumption on the curvature of ``g_k`` (it is exact for convex *and*
nonconvex ``g_k``); convexity only governs whether the *relaxed* constraint
is itself convex and therefore unlocks the convex solve path.

Soundness invariant
-------------------
An equality is relaxed only when the rewrite is provably exact *and* turns
the constraint convex:

1. The objective is affine in a continuous scalar variable ``z``, with a constant
   nonzero coefficient: ``z`` occurs in no other term of it. (An integer ``z``
   would stop at the next integer, not at ``g(x)``.)
2. ``z`` appears in exactly one constraint, which is an equality, and in
   that constraint ``z`` appears *affinely* with a constant nonzero
   coefficient (a structural proof, not sampling -- see
   :func:`_affine_split`). ``z`` appears in no other constraint, a row added
   in bulk included. A constraint of another kind (an indicator, a disjunction, an
   SOS set) is not read, so with one present nothing is relaxed.
3. The bound of ``z`` cannot stop the objective from driving the inequality tight:
   there is none on that side (``|bound| >= 1e15``), or the row implies it on the
   box (:func:`_bound_cannot_block`).
4. The body is genuinely curved (not affine -- an affine defining equality
   is better handled by presolve's singleton-equality substitution) and
   the relaxed inequality is convex by the syntactic curvature walker.
5. Unless the objective is ``z`` alone, no other curved equality is left. With
   one the model stays nonconvex, and there relaxing part of it only took a row
   from the search: the same result on MINLPLib ``water`` and ``t1000``, a worse
   point on ``waterx`` in 3 of 3 runs.

``DISCOPT_WIDE_OBJECTIVE_EPIGRAPH=0`` limits the rewrite to an objective that is ``z``
alone and to a ``z`` with no bound on the side it is pushed to.

Every structural analyzer here abstains *conservatively*: an
unrecognised node makes occurrence detection report "might occur" and
:func:`_affine_split` return ``None``. Both directions cause the
transform to skip, never to fire on an unproven model. The transform is
therefore general (it keys on structure, not on any single instance) and
can only ever leave the optimum unchanged.

References
----------
Ceccon, Siirola, Misener (2020), "SUSPECT," TOP — the "objective
  constraint" detection this mirrors.
Tawarmalani, Sahinidis (2005), "A polyhedral branch-and-cut approach to
  global optimization," Math. Prog. — BARON's epigraph handling.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    FunctionCall,
    IndexExpression,
    ObjectiveSense,
    Parameter,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)
from discopt.solver_tuning import _env_flag

# A bound is treated as "free" in the binding direction when its magnitude
# exceeds this threshold. Mirrors the solver's own large-bound handling
# (declared ±1e20 free variables in GAMS imports).
_FREE_BOUND = 1e15

#: Relative excess of the values a defining row asks for over the column's own bound that
#: :func:`_bound_cannot_block` puts down to rounding.
_BOUND_TOL = 1e-9


_EMPTY_NAMES: frozenset = frozenset()


def _name_walk_children(expr):
    """``(kind, children)`` for the variable-name walk.

    ``kind`` is ``"var"`` (a scalar variable reference), ``"empty"`` (provably
    variable-free), ``"combine"`` (the name set is the union of the children's,
    ``None`` if any child is ``None``), or ``"opaque"`` (unrecognised node —
    abstain with ``None``).

    The isinstance ladder must stay in the same order as the semantics it
    encodes; :func:`_affine_split` and :class:`VarNameIndex` both read it,
    so the two can never drift apart.
    """
    if isinstance(expr, Variable):
        return "var", ()
    if isinstance(expr, (Constant, Parameter)):
        return "empty", ()
    if isinstance(expr, IndexExpression):
        return "combine", (expr.base,)
    if isinstance(expr, UnaryOp):
        return "combine", (expr.operand,)
    if isinstance(expr, BinaryOp):
        return "combine", (expr.left, expr.right)
    if isinstance(expr, FunctionCall):
        return "combine", tuple(expr.args)
    if isinstance(expr, SumExpression):
        return "combine", (expr.operand,)
    if isinstance(expr, SumOverExpression):
        return "combine", tuple(expr.terms)
    # Unknown / opaque node (CustomCall, MatMul, ...): cannot prove the
    # variable is absent — abstain.
    return "opaque", ()


class WorkCounter:
    """A deterministic work allowance shared across a family of DAG walks.

    #912's rule for this layer: a pass that decides *how much* analysis to run
    must spend a deterministic quantity, never a clock, or the search tree
    becomes a function of machine speed. This counts elementary operations —
    node visits and name-set element unions — so a caller can bound an analysis
    phase without consulting ``time.perf_counter()``.

    ``spend`` returns ``False`` once the allowance is gone; every caller here
    treats that as "abstain", which is the sound direction for all of them.
    """

    __slots__ = ("remaining", "limit")

    def __init__(self, limit: int):
        self.limit = int(limit)
        self.remaining = int(limit)

    def spend(self, units: int) -> bool:
        """Charge ``units``; ``False`` once the allowance is exhausted."""
        if self.remaining <= 0:
            return False
        self.remaining -= units
        return self.remaining > 0

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    @property
    def spent(self) -> int:
        return self.limit - max(0, self.remaining)


class VarNameIndex:
    """Memoized variable-name sets for every node of one expression DAG.

    Built once in ``O(nodes)``; :meth:`names` and :meth:`occurs` are then ``O(1)``
    dict lookups. The naive recursive walk allocates a fresh set at every node
    and re-expands shared subexpressions, so an occurrence test called at each
    level of a structural analyzer costs ``O(nodes^2)`` per variable — the
    ``t1000`` non-termination in issue #1104 (1002 candidate names against a
    5003-node, depth-1004 sum chain).

    Two properties matter for correctness:

    * **DAG-correct.** Keyed by ``id(node)``, so a subexpression reachable
      through several parents is walked once. The index holds a reference to
      every node it memoizes (values are ``(node, names)``), so CPython can
      never recycle an ``id`` while the index is alive — the usual hazard of
      ``id()``-keyed memos.
    * **Iterative.** An explicit stack, not recursion: a depth-1004 body is
      already close to the default recursion limit, and MINLPLib carries
      deeper ones.

    An index is valid only for expressions that are *not mutated* while it
    lives; the analyzers here build one per constraint body and discard it.

    Cost is ``O(nodes)`` in *node visits* but ``O(sum of |names| over nodes)`` in
    element operations, because each combine node unions its children's name
    sets — on a 1000-variable sum chain that is ~1e6 set-element ops, not 5e3.
    An optional :class:`WorkCounter` charges those ops so a caller can bound the
    build deterministically; when it runs out the index becomes *exhausted* and
    reports ``None`` (opaque, the sound direction) for every node, which every
    analyzer here already handles as "nothing provable".
    """

    __slots__ = ("_memo", "_exhausted")

    _memo: Dict[int, Tuple[Any, Optional[frozenset]]]
    _exhausted: bool

    def __init__(self, root, work: Optional["WorkCounter"] = None):
        # id(node) -> (node, names|None). The node is stored to pin the id.
        memo: Dict[int, Tuple[Any, Optional[frozenset]]] = {}
        self._exhausted = False
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            key = id(node)
            if key in memo:
                continue
            kind, children = _name_walk_children(node)
            if not expanded and children:
                # Post-order: revisit this node once every child is memoized.
                stack.append((node, True))
                for child in children:
                    if id(child) not in memo:
                        stack.append((child, False))
                continue
            if work is not None and not work.spend(1):
                # Out of work units: drop the partial memo and report opaque
                # everywhere rather than answer from an incomplete index.
                self._exhausted = True
                memo = {}
                break
            if kind == "var":
                memo[key] = (node, frozenset((node.name,)))
                continue
            if kind == "empty":
                memo[key] = (node, _EMPTY_NAMES)
                continue
            if kind == "opaque":
                memo[key] = (node, None)
                continue
            # "combine" with no children collapses to the empty set, matching
            # the union-over-nothing of the recursive walk.
            acc: set = set()
            opaque = False
            for child in children:
                sub = memo[id(child)][1]
                if sub is None:
                    opaque = True
                    break
                if work is not None and not work.spend(len(sub)):
                    self._exhausted = True
                    memo = {}
                    stack.clear()
                    opaque = True
                    break
                acc |= sub
            if self._exhausted:
                break
            memo[key] = (node, None if opaque else frozenset(acc))
        self._memo = memo

    @property
    def exhausted(self) -> bool:
        """True when the build ran out of work units and reports opaque."""
        return self._exhausted

    def __len__(self) -> int:
        """Number of distinct DAG nodes indexed (0 when exhausted)."""
        return len(self._memo)

    def names(self, expr) -> Optional[frozenset]:
        """Variable names referenced by ``expr``, or ``None`` if opaque.

        ``expr`` must be a node of the DAG this index was built from; a foreign
        node raises ``KeyError`` rather than silently reporting "no variables"
        (a wrong-but-plausible answer that would make an occurrence test unsound).
        An *exhausted* index reports ``None`` for everything, foreign or not:
        it has no memo left to check against, and ``None`` is the sound answer.
        """
        if self._exhausted:
            return None
        return self._memo[id(expr)][1]

    def occurs(self, expr, varname: str) -> bool:
        """True when ``varname`` *might* appear in ``expr`` (conservative)."""
        if self._exhausted:
            return True  # exhausted index — assume it might occur (sound)
        names = self._memo[id(expr)][1]
        if names is None:
            return True  # opaque node — assume it might occur (sound)
        return varname in names


def _affine_split(expr) -> Optional[tuple[Dict[str, float], set[str]]]:
    """``(coefficients, nonlinear)`` of the variables in ``expr``, or ``None``.

    ``expr`` is a sum of constant multiples of variables and of other terms.
    ``coefficients[name]`` is the constant that multiplies the whole variable ``name`` there
    (0.0 when its terms cancel) and ``nonlinear`` holds the names inside the other terms, so
    ``expr`` is affine in ``name`` exactly when ``name`` is not in ``nonlinear``. An element
    of an array variable counts as nonlinear in it. ``None`` when a node is opaque: it may
    hold any variable.

    One visit per node of the DAG, and no recursion.
    """
    # Every parent before its children, over the nodes that add or scale by a constant.
    order: list = []
    seen: set[int] = set()
    stack = [(expr, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.append((node, True))
        stack.extend((child, False) for child, _ in _affine_children(node))
    weight = {id(node): 0.0 for node in order}
    weight[id(expr)] = 1.0
    coefficients: Dict[str, float] = {}
    rest = []
    for node in reversed(order):
        children = _affine_children(node)
        if isinstance(node, Variable):
            coefficients[node.name] = coefficients.get(node.name, 0.0) + weight[id(node)]
        elif children:
            for child, factor in children:
                weight[id(child)] += factor * weight[id(node)]
        else:
            rest.append(node)

    nonlinear: set[str] = set()
    seen = set()
    while rest:
        node = rest.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        kind, below = _name_walk_children(node)
        if kind == "opaque":
            return None
        if kind == "var":
            nonlinear.add(node.name)
        rest.extend(below)
    return coefficients, nonlinear


def _affine_children(expr) -> tuple[tuple[Any, float], ...]:
    """``((child, factor), ...)`` when ``expr`` is ``sum(factor * child)`` plus a constant."""
    if isinstance(expr, UnaryOp) and expr.op in ("-", "neg", "+", "pos"):
        return ((expr.operand, -1.0 if expr.op in ("-", "neg") else 1.0),)
    if isinstance(expr, SumOverExpression):
        return tuple((term, 1.0) for term in expr.terms)
    if not isinstance(expr, BinaryOp):
        return ()
    if expr.op == "+":
        return (expr.left, 1.0), (expr.right, 1.0)
    if expr.op == "-":
        return (expr.left, 1.0), (expr.right, -1.0)
    if expr.op == "*":
        for scale, child in ((expr.right, expr.left), (expr.left, expr.right)):
            k = _const_value(scale)
            if k is not None:
                return ((child, k),)
    if expr.op == "/":
        k = _const_value(expr.right)
        if k is not None and k != 0.0:
            return ((expr.left, 1.0 / k),)
    return ()


def _const_value(expr) -> Optional[float]:
    """Return a scalar constant value for ``expr`` if it is one, else ``None``."""
    if isinstance(expr, Constant):
        try:
            v = np.asarray(expr.value, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if v.size == 1:
            return float(v.reshape(-1)[0])
    if isinstance(expr, Parameter):
        try:
            v = np.asarray(expr.value, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if v.size == 1:
            return float(v.reshape(-1)[0])
    return None


def _wide_objective_epigraph_enabled() -> bool:
    """``DISCOPT_WIDE_OBJECTIVE_EPIGRAPH`` (#2921, default ON; ``=0`` opts out).

    ``=0`` keeps the rewrite to what it was before: an objective that is the column ``z``
    alone, and a ``z`` with no bound where the objective pushes it. The other conditions of
    the module docstring are about soundness and hold either way.
    """
    return _env_flag("DISCOPT_WIDE_OBJECTIVE_EPIGRAPH", default=True)


def _bound_cannot_block(
    model, z: Variable, push: float, row: Constraint, a: float, *, implied: bool = True
) -> bool:
    """Whether ``row``, ``a z + rest(x) == rhs``, holds for a ``z`` inside its own bound.

    ``push`` is +1 when the objective lowers ``z``, and only that side matters. A column with
    no bound there passes. So does one whose bound the row implies on the box, as every bound
    presolve derives from the row is: shown by an interval enclosure of ``rest``, and not
    asked with ``implied=False``.
    """
    from discopt._relax.convexity.interval import Interval
    from discopt._relax.convexity.interval_eval import evaluate_interval

    bound = float(np.min(z.lb)) if push > 0.0 else float(np.max(z.ub))
    if push * bound <= -_FREE_BOUND:
        return True
    if not implied:
        return False
    zero = np.zeros(z.shape)
    rest = evaluate_interval(row.body, model, {z: Interval(zero, zero)})
    ends = (float(row.rhs) - np.array([np.min(rest.lo), np.max(rest.hi)])) / a
    reach = float(np.min(push * ends))  # the lowest (highest) value the row asks of ``z``
    return bool(reach >= push * bound - _BOUND_TOL * (1.0 + abs(bound)))


def _bulk_row_names(model, names) -> list[str]:
    """Those of ``names`` that a row added with ``add_linear_constraints`` uses.

    Such a row is not in ``model._constraints`` until the search moves it there.
    """
    from discopt.export._common import block_columns

    used: set[str] = set()
    for A, x, _sense, _b, _name in getattr(model, "_builder_linear_blocks", None) or ():
        variables, position, _local = block_columns(x)
        columns = np.unique(A.indices[A.data != 0.0])
        used.update(variables[int(k)].name for k in np.unique(np.asarray(position)[columns]))
    return [name for name in names if name in used]


def relax_objective_defining_equality(model, deadline: Optional[Callable[[], bool]] = None):
    """Relax objective-defining equalities to their (exact) binding inequalities.

    Returns ``(model, changed)``. Every equality that matches the structural pattern in the
    module docstring and is convex once relaxed gets the binding sense, in a shallow copy of
    ``model``; ``(model, False)`` when there is none, and once ``deadline``, which is asked at
    each row, says so.

    The returned model never aliases the caller's constraint objects: new ``Constraint``
    objects replace the rewritten ones in a fresh ``_constraints`` list on a shallow-copied
    ``Model``.
    """
    import copy as _copy

    obj = getattr(model, "_objective", None)
    if obj is None:
        return model, False
    wide = _wide_objective_epigraph_enabled()
    if not wide and not isinstance(obj.expression, Variable):
        return model, False
    split = _affine_split(obj.expression)
    if split is None:
        return model, False
    sign = 1.0 if obj.sense == ObjectiveSense.MINIMIZE else -1.0

    # (1): the columns the minimized objective is affine in. The value is the sign of its
    # push: +1 lowers the column.
    push: Dict[str, float] = {}
    by_name = {
        v.name: v for v in model._variables if v.size == 1 and v.var_type == VarType.CONTINUOUS
    }
    for name, coefficient in split[0].items():
        if name in by_name and name not in split[1] and coefficient != 0.0:
            if np.isfinite(coefficient):
                push[name] = 1.0 if sign * coefficient > 0.0 else -1.0
    if not push:
        return model, False

    # (2): each in one constraint only, an equality it enters affinely. ``None`` rules a
    # column out for good.
    where: Dict[str, Optional[tuple[int, float]]] = dict.fromkeys(_bulk_row_names(model, push))
    affine_rows: set[int] = set()
    for ci, c in enumerate(model._constraints):
        if deadline is not None and deadline():
            return model, False
        if not isinstance(c, Constraint):
            # An indicator, a disjunction, a logical row or an SOS set: what it holds is not
            # read here, and it may be one of the columns.
            return model, False
        split = _affine_split(c.body)
        if split is None:
            return model, False
        coefficients, nonlinear = split
        if not nonlinear:
            affine_rows.add(ci)
        for name in push.keys() & (coefficients.keys() | nonlinear):
            a = coefficients.get(name, 0.0)
            usable = (
                name not in where
                and name not in nonlinear
                and c.sense == "=="
                and a != 0.0
                and np.isfinite(a)
            )
            where[name] = (ci, a) if usable else None

    # (3), (4): the binding sense, required convex and genuinely curved (skip affine bodies
    # -- presolve substitution is better there), with nothing to stop the column short of it.
    from discopt._relax.convexity import Curvature, classify_expr
    from discopt._relax.tangent_rounding import is_affine_expression

    relaxed: Dict[int, str] = {}
    for name in push:
        found = where.get(name)
        if found is None or found[0] in affine_rows or found[0] in relaxed:
            continue
        if deadline is not None and deadline():
            return model, False
        ci, a = found
        sense = ">=" if a * push[name] > 0.0 else "<="
        # #1520: no except. ``classify_expr`` answers ``Curvature.UNKNOWN`` when it cannot
        # prove curvature; without a deadline cache it has no documented exception, so a
        # raise is a defect, not "not convex".
        curvature = classify_expr(model._constraints[ci].body, model)
        if curvature != (Curvature.CONCAVE if sense == ">=" else Curvature.CONVEX):
            continue
        row = model._constraints[ci]
        if _bound_cannot_block(model, by_name[name], push[name], row, a, implied=wide):
            relaxed[ci] = sense
    if not relaxed:
        return model, False
    # (5): only what can make the model convex, unless the objective is the column alone.
    # An element of an array variable keeps its row out of ``affine_rows``: ask again.
    if not isinstance(obj.expression, Variable) and any(
        c.sense == "=="
        and ci not in affine_rows
        and ci not in relaxed
        and not is_affine_expression(c.body)
        for ci, c in enumerate(model._constraints)
    ):
        return model, False

    # Build the rewritten model without mutating the caller's objects.
    new_constraints = list(model._constraints)
    for ci, sense in relaxed.items():
        old = new_constraints[ci]
        new_constraints[ci] = Constraint(body=old.body, sense=sense, rhs=old.rhs, name=old.name)
    new_model = _copy.copy(model)
    new_model._constraints = new_constraints
    return new_model, True


__all__ = ["relax_objective_defining_equality"]
