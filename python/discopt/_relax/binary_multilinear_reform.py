"""Pure-binary multilinear exact linearization (Fortet/Glover) — issue #187.

A polynomial over binary-valued variables is *multilinear* on its feasible
points (``b**2 == b`` for ``b in {0,1}``), so every monomial
``coef * prod_i b_i`` can be replaced exactly by an auxiliary ``z`` with the
Fortet/Glover linearization

    z <= b_i          (for every factor i)
    z >= sum_i b_i - (n - 1)
    z >= 0

which forces ``z == prod_i b_i`` at every binary vertex (Fortet 1960; Glover &
Woolsey 1974; pattern P10 in ``design/relaxation-patterns.md``). Applying it to
every monomial of degree >= 2 turns the model into an **equivalent pure MILP**
whose optimum equals the original optimum — no spatial relaxation and no JAX
Jacobian is ever needed.

This is the architectural fix for the ``autocorr_bern*`` wall (issue #187): the
Bernasconi autocorrelation objective ``sum_k (sum_i s_i s_{i+k})**2`` over
``{0,1}``-valued variables expands to a ~3000-monomial quartic whose full-DAG
JAX Jacobian compile and sparsity walk each exceed a 30 s budget on their own.
All work here happens directly on the *factored* DAG with plain dict
arithmetic over monomials (never materializing an expanded expression DAG and
never touching sympy/JAX), and the reformulated model routes to the MILP
branch-and-bound.

Two exact encodings are combined:

1. **Squared integer-valued forms** (the autocorr structure). An objective
   addend ``c * E**2`` where ``E`` expands to a multilinear polynomial with
   *integer* coefficients over *integer-valued* variables takes only integer
   values, so ``E**2`` is described exactly at integer points by the secants of
   the parabola between consecutive integers:

       y == E_linearized,   t >= (2j+1)*y - j*(j+1)   for j = lo .. hi-1,

   where ``[lo, hi]`` is an interval bound on ``E``. At every attainable
   integer ``y`` the max of the secants equals ``y**2`` exactly, so every
   original solution stays feasible at its original objective value (validity)
   and the reformulated optimum is exact, *provided the optimization pressure
   pushes ``t`` down onto the secant envelope* — guaranteed when the addend
   sits in the objective with a min-effective positive coefficient (or the
   equivalent condition in the objective variable's defining row, see below).
   Between attainable points the chords of the convex parabola lie above it,
   which only *tightens* the continuous relaxation. Compared to flat expansion
   this needs O(range) rows per square instead of O(#monomials) rows total:
   autocorr_bern25-25 drops from ~15k rows to ~1.2k.

2. **Flat monomial linearization** (the general case). Everything not
   expressible as (1) — constraint bodies, squares with the wrong sign, or an
   objective already delivered in expanded form — is expanded to its
   multilinear normal form and every degree>=2 monomial is Fortet-linearized
   per the scheme above. Budgeted: a blow-up aborts and falls back.

The `.nl` "objvar" convention (objective = a bare free variable ``tau`` whose
value is pinned by one defining row ``a*tau + g(b) <sense> rhs``) is
recognized so encoding (1) applies inside that row exactly when the sign/sense
conditions make the row transmit the objective's minimization pressure to the
squares (``mu * (-c/a) > 0`` with ``mu = +1`` for MIN / ``-1`` for MAX, and
the row either an equality or the inequality that bounds ``tau`` on its
objective-improving side, with ``tau`` free, scalar, continuous, and appearing
nowhere else). Everything else falls back to (2).

Scope and soundness rules:

- ``{0,1}``-bounded ``INTEGER`` variables are recognized as binary-valued
  (``from_nl`` types MINLPLib's 0/1 columns as ``INTEGER``, issue #187
  correction 1) — the linearization only needs *values* in ``{0,1}``, which
  integrality plus the bounds guarantees.
- Every monomial of degree >= 2 must consist exclusively of binary-valued
  factors; a continuous or general-integer variable may appear **linearly**
  only. Anything else (transcendentals, fractional/negative powers, divisions
  by non-constants, array-valued expressions) aborts the pass, which then
  returns the model **unchanged** — the solver keeps its existing paths, so the
  pass never regresses a model it cannot handle exactly. A *scalar-valued*
  ``@`` (``c @ x``, ``x @ Q @ x``) is read as its explicit contraction (#1744).
- The rewrite fires when a term of total degree >= 2 is present (#1619 C-01b,
  ``DISCOPT_BINARY_QUADRATIC_MILP``, default ON). Before that it required degree
  >= ``_MIN_DEGREE`` (3), on the argument that McCormick is already exact per
  term on a binary product -- true of the node relaxation, but it left a binary
  QP on spatial branch and bound, where the issue's 16-binary lattice took 83
  nodes against 5 for HiGHS on the linearization (graduation panel: wall
  84.5 s -> 16.1 s over 39 instances). ``=0`` restores the degree-3 threshold.
- Expansion and the emitted MILP are budgeted (``_MAX_MONOMIALS``,
  ``_MAX_EXPAND_OPS``, ``_MAX_ROWS``): a blow-up aborts and falls back
  rather than emitting a MILP too large for the (dense-marshaling) in-house
  MILP engines.

The solver adopts the reformulation only under the same guard as the
integer-bilinear pass (a genuinely pure MILP per both ``classify_problem`` and
the DAG-walking ``classify_nonlinear_terms``), and routes it to the MILP
engine.

All DAG walks here are **iterative**: ``from_nl`` builds n-ary sums as
left-associative ``BinaryOp`` chains, so a ~3000-term objective is a
~3000-deep tree and any recursive walk would hit Python's recursion limit
(silently disabling the pass on exactly the models it targets). For the same
reason the rebuilt linear bodies use *balanced* sum trees, keeping downstream
recursive walkers (term classifier, LP extractor) at O(log n) depth.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from discopt._relax.presolve_deadline import WalkDeadline
from discopt._relax.scalarize import scalar_matmul_contraction
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Expression,
    IndexExpression,
    MatMulExpression,
    Model,
    Objective,
    ObjectiveSense,
    Parameter,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
    affine_array_sum,
    carry_validation_guards,
)
from discopt.mpec import carry_complementarities

# A monomial is a frozenset of scalar-variable keys ``(var._index, elem)``;
# the empty frozenset is the constant term. Binary factors collapse via set
# union (``b**2 == b``); the expansion aborts if a *non*-binary factor would
# collapse (that would silently rewrite ``x**2 -> x``) or appears in a
# degree>=2 monomial (not multilinear-reducible).
_Mono = frozenset
_EMPTY: frozenset = frozenset()

# The legacy threshold (``DISCOPT_BINARY_QUADRATIC_MILP=0``): fire only when a
# degree>=3 term exists, on the argument that n=2 products are exact per term
# under McCormick and degree >= 3 is where the nested-bilinear relaxation is
# loose. See :func:`_min_degree` for the default.
_MIN_DEGREE = 3

#: #1619 C-01b: also fire on degree-2-only binary-product models, sending a
#: binary QP (``x_s * x_t`` over binaries) to the MILP route as its exact
#: Fortet linearization instead of to spatial branch and bound, and hand every
#: exact MILP this pass produces to the default pure-MILP route
#: (:func:`discopt.solver._lp_engine`) rather than forcing an engine here. Default ON; ``=0``
#: restores the degree-3 threshold and the forced engine.
BINARY_QUADRATIC_MILP_ENV = "DISCOPT_BINARY_QUADRATIC_MILP"


def binary_quadratic_milp_enabled() -> bool:
    """``DISCOPT_BINARY_QUADRATIC_MILP`` (#1619 C-01b), read at call time.

    Graduated on introduction (CLAUDE.md §5) by
    ``discopt_benchmarks/scripts/issue1619_binary_quadratic_milp_panel.py``: 39
    instances (the two corpus members it reaches, seeded dopant-lattice, max-cut,
    unconstrained BQP, quadratic-knapsack, k-cardinality, facility, and the
    degree >= 3 autocorrelation / cubic families whose engine it changes), 60 s,
    OFF/ON interleaved, brute-force oracle on every pure-binary instance with
    n <= 20: 0 false certificates, 0 incumbents failing re-verification, 0 lost,
    0 disagreements, certified 39/39 in both arms; wall 84.5 s -> 16.1 s, nodes
    2065 -> 157, no family slower. ``=0`` opts out.
    """
    return os.environ.get(BINARY_QUADRATIC_MILP_ENV, "1") != "0"


def _min_degree() -> int:
    """The smallest product degree the pass fires on: ``_MIN_DEGREE``, or 2 under
    :func:`binary_quadratic_milp_enabled`."""
    return 2 if binary_quadratic_milp_enabled() else _MIN_DEGREE


# Budget caps: abort (fall back to the existing paths) rather than emit an
# intractable MILP. The row cap was 6,000, calibrated to a dense LP marshaling
# (an (m, n+m) float64 matrix) that no MILP route performs any more: measured
# 2026-12-09 (#2487) through ``Model.solve`` on the reformed MINLPLib
# ``pedigree_ex1058`` (50,119 rows x 50,310 columns) and ``color_lab2_4x0``
# (74,462 x 45,150), peak RSS was 813 / 835 MB on the default (HiGHS) route and
# 648 / 701 MB under ``DISCOPT_LP_ENGINE=rust``; a dense matrix of the first
# would be 20 GB. At 6,000 the pass refused the whole pedigree family, the
# smallest of which (``pedigree_ex485``, 7,300 rows) solves as the exact MILP and
# not on any other route (performance-plan section 140). The cap now only keeps
# the emitted MILP within the sizes measured.
_MAX_MONOMIALS = 200_000
# #2487: 2,000,000 (was 10,000,000). The work charged changed (additions no longer
# pay for a copy of the accumulator; every node visited is charged), so the old
# value no longer bounded the time: refusals took up to 4x longer than before.
# Measured over the 308 MINLPLib instances whose nonlinear terms involve binaries
# only: the 188 the pass fires on need at most 1,279,832 (``telecomsp_metro``);
# the refusals it bounds are ``hadamard_9``, ``pedigree_sim2000`` and ``pb*``.
_MAX_EXPAND_OPS = 2_000_000
_MAX_ROWS = 100_000
# Largest constant integer exponent expanded by repeated multiplication.
_MAX_POW = 16
# Syntactic degree values in the cheap gate saturate here (avoids overflow on
# deep power towers; anything at the cap is "large enough" for the witness).
_DEG_CAP = 64
# A variable bound at/above this magnitude counts as free (matches discopt's
# effective-infinity sentinel).
_FREE_BOUND = 1e19


class _Unsupported(Exception):
    """Structure this pass cannot linearize exactly — abort and fall back."""


def _scalar_constant(node: Constant) -> float:
    v = node.value
    if v.ndim != 0 and v.size != 1:
        raise _Unsupported("non-scalar constant")
    return float(v.reshape(()))


def _binary_like(var: Variable, elem: int) -> bool:
    """True if ``var[elem]`` can only take values in ``{0, 1}``: declared
    BINARY, or INTEGER with bounds inside ``(-1, 2)`` (so the only integers in
    the box are 0/1). This is the {0,1}-integer recognition of issue #187."""
    if var.var_type == VarType.BINARY:
        return True
    if var.var_type != VarType.INTEGER:
        return False
    lo = float(np.asarray(var.lb).flat[elem])
    hi = float(np.asarray(var.ub).flat[elem])
    return lo > -1.0 and hi < 2.0


def _has_binary_like(var: Variable) -> bool:
    """Whether :func:`_binary_like` holds for some element of ``var``."""
    if var.var_type != VarType.INTEGER:
        return var.var_type == VarType.BINARY
    return bool(np.any((np.asarray(var.lb) > -1.0) & (np.asarray(var.ub) < 2.0)))


def _fixed_value(var: Variable, elem: int) -> Optional[float]:
    """The value of ``var[elem]`` when its bounds fix it (``lb == ub``, finite), else
    ``None``. A fixed column is a constant at every point of the model's box, so the
    expansion reads it as one (#2487): MINLPLib's ``pedigree_*`` write fixed
    continuous columns into products with binaries (``b*x``, ``x**2`` with
    ``x.fx = 0``), and reading ``x**2`` as a repeated non-binary factor made the
    whole exact linearization abstain."""
    lo = float(np.asarray(var.lb).flat[elem])
    hi = float(np.asarray(var.ub).flat[elem])
    if lo == hi and math.isfinite(lo):
        return lo
    return None


def _integer_valued(var: Variable) -> bool:
    return var.var_type in (VarType.BINARY, VarType.INTEGER)


def _leaf_ref(node: Expression) -> Optional[tuple[Variable, int, Expression]]:
    """If *node* references one scalar variable element, return
    ``(variable, flat_element, reference_expression)``, else ``None``."""
    if isinstance(node, Variable):
        if node.size == 1 and node.shape == ():
            return node, 0, node
        return None
    if isinstance(node, IndexExpression):
        base = node.base
        if not isinstance(base, Variable):
            return None
        idx = node.index
        if isinstance(idx, (int, np.integer)):
            flat = int(idx)
            if 0 <= flat < base.size and len(base.shape) <= 1:
                return base, flat, node
            return None
        if isinstance(idx, tuple) and all(isinstance(i, (int, np.integer)) for i in idx):
            try:
                flat = int(np.ravel_multi_index(tuple(int(i) for i in idx), base.shape))
            except ValueError:
                return None
            return base, flat, node
        return None
    return None


def _affine_entries(var: Variable, coefs: np.ndarray):
    """``(variable, flat_element, reference_expression, coefficient)`` for each
    nonzero entry of ``dm.sum(C * x)`` (see :func:`affine_array_sum`): the same
    leaves the term-by-term sum ``C[0] * x[0] + ...`` would have registered, read
    off the coefficient array instead of refused as a non-scalar constant."""
    shape = tuple(var.shape)
    for e in np.flatnonzero(coefs):
        idx = int(e) if len(shape) == 1 else tuple(int(i) for i in np.unravel_index(e, shape))
        yield var, int(e), var[idx], float(coefs[e])


#: ``id(MatMulExpression) -> (node, contraction or None)``. Holding the node
#: keeps its ``id`` from being reused while the walk's memo is keyed on it.
_MatMulCache = dict[int, tuple[Expression, Optional[Expression]]]


def _matmul_contraction(
    node: MatMulExpression, cache: _MatMulCache, walk: Optional[WalkDeadline] = None
) -> Optional[Expression]:
    """The explicit ``sum_k left[k] * right[k]`` of a scalar-valued ``@`` (#1744).

    ``c @ x`` and ``x @ Q @ x`` are the same polynomials as ``dm.sum(c * x)`` and
    ``sum_ij Q[i,j] * x[i] * x[j]``, but the walks below only understand scalar
    operators, so one ``@`` anywhere aborted the pass for the whole model and left
    a binary QP on spatial B&B. The contraction is built by
    :func:`~discopt._relax.scalarize.scalar_matmul_contraction`, which is
    value-preserving by construction; ``None`` (an array-valued or unexpandable
    ``@``) keeps the old refusal. Cached so every visit of *node* in one walk sees
    the same contraction object -- the walks memoize on ``id``.
    """
    hit = cache.get(id(node))
    if hit is None:
        hit = (node, scalar_matmul_contraction(node, None if walk is None else walk.check))
        cache[id(node)] = hit
    return hit[1]


# ---------------------------------------------------------------------------
# Cheap syntactic gate
# ---------------------------------------------------------------------------


def has_binary_multilinear_work(model: Model, abort_deadline: Optional[float] = None) -> bool:
    """True if the objective or a constraint contains a product/power subterm
    of syntactic degree >= ``_MIN_DEGREE`` whose variables are all
    binary-valued — the witness that the exact Fortet/Glover linearization has
    something to gain. Cheap (one iterative pass over each DAG, O(1) per node)
    and safe: ``False`` means the pass is skipped, never that a model is
    mis-rewritten. An error in the scan propagates (#1497): answering ``False``
    on a crash made a broken scan indistinguishable from "nothing to do".

    ``abort_deadline`` (absolute ``perf_counter`` time) stops the scan with
    :class:`~discopt._relax.presolve_deadline.WalkDeadlineReached` (#2833): one visit
    per node still takes 3-4 s on MINLPLib's ``milinfract``."""
    if model._objective is None:
        return False
    if not any(_has_binary_like(v) for v in model._variables):
        return False  # a witness has degree >= 1 in them; 30 s of scan on a dense QP
    bodies = [model._objective.expression]
    for c in model._constraints:
        if isinstance(c, Constraint):
            bodies.append(c.body)
    walk = WalkDeadline(abort_deadline)
    return any(_witness_scan(b, walk) for b in bodies)


def _gate_children(
    node: Expression, mm: _MatMulCache, walk: Optional[WalkDeadline] = None
) -> Optional[list[Expression]]:
    if isinstance(node, MatMulExpression):
        contraction = _matmul_contraction(node, mm, walk)
        return None if contraction is None else [contraction]
    if affine_array_sum(node) is not None:
        return []  # read as its coefficients (``_affine_entries``)
    if isinstance(node, BinaryOp):
        return [node.left, node.right]
    if isinstance(node, UnaryOp):
        return [node.operand]
    if isinstance(node, SumExpression):
        return [node.operand]
    if isinstance(node, SumOverExpression):
        return list(node.terms)
    if isinstance(node, (Constant, Variable, IndexExpression, Parameter)):
        return []
    return None  # unsupported node type


def _witness_scan(root: Expression, walk: Optional[WalkDeadline] = None) -> bool:
    """Iterative post-order scan computing, per node, ``(degree, all_binary,
    supported)`` — degree saturating at ``_DEG_CAP`` — and reporting whether
    any ``*``/``**`` node reaches degree >= ``_MIN_DEGREE`` with all-binary
    variables and fully supported structure underneath (degree >= 2 under
    ``DISCOPT_BINARY_QUADRATIC_MILP=1``, #1619)."""
    walk = walk or WalkDeadline(None)
    min_degree = _min_degree()
    # memo: id(node) -> (deg, all_bin, ok)
    memo: dict[int, tuple[int, bool, bool]] = {}
    mm: _MatMulCache = {}
    stack: list[Expression] = [root]
    while stack:
        walk.tick()
        node = stack[-1]
        if id(node) in memo:
            stack.pop()
            continue
        children = _gate_children(node, mm, walk)
        if children is None:
            memo[id(node)] = (0, True, False)
            stack.pop()
            continue
        pending = [c for c in children if id(c) not in memo]
        if pending:
            stack.extend(pending)
            continue
        stack.pop()
        memo[id(node)] = _gate_eval(node, memo, mm)
        deg, all_bin, ok = memo[id(node)]
        if (
            ok
            and all_bin
            and deg >= min_degree
            and isinstance(node, BinaryOp)
            and node.op in ("*", "**")
        ):
            return True
    return False


def _gate_eval(
    node: Expression, memo: dict[int, tuple[int, bool, bool]], mm: _MatMulCache
) -> tuple[int, bool, bool]:
    if isinstance(node, (Constant, Parameter)):
        return (0, True, True)
    if isinstance(node, MatMulExpression):
        contraction = _matmul_contraction(node, mm)
        return (0, True, False) if contraction is None else memo[id(contraction)]
    affine = affine_array_sum(node)
    if affine is not None:
        var, coefs = affine
        live = [int(e) for e in np.flatnonzero(coefs) if _fixed_value(var, int(e)) is None]
        return (1 if live else 0, all(_binary_like(var, e) for e in live), True)
    ref = _leaf_ref(node)
    if ref is not None:
        if _fixed_value(ref[0], ref[1]) is not None:
            return (0, True, True)
        return (1, _binary_like(ref[0], ref[1]), True)
    if isinstance(node, (IndexExpression, Variable)):
        return (0, True, False)  # vector/opaque reference
    if isinstance(node, UnaryOp):
        d, b, ok = memo[id(node.operand)]
        return (d, b, ok and node.op == "neg")
    if isinstance(node, (SumExpression, SumOverExpression)):
        children = _gate_children(node, mm) or []
        deg, all_bin, ok = 0, True, True
        for c in children:
            d, b, o = memo[id(c)]
            deg, all_bin, ok = max(deg, d), all_bin and b, ok and o
        return (deg, all_bin, ok)
    if isinstance(node, BinaryOp):
        dl, bl, okl = memo[id(node.left)]
        dr, br, okr = memo[id(node.right)]
        ok = okl and okr
        all_bin = bl and br
        if node.op in ("+", "-"):
            return (max(dl, dr), all_bin, ok)
        if node.op == "*":
            return (min(dl + dr, _DEG_CAP), all_bin, ok)
        if node.op == "/":
            return (dl, all_bin, ok and dr == 0)
        if node.op == "**":
            if not (isinstance(node.right, Constant) and okl):
                return (0, True, False)
            try:
                k = _scalar_constant(node.right)
            except _Unsupported:
                return (0, True, False)
            if k != int(k) or not (0 <= k <= _MAX_POW):
                return (0, True, False)
            return (min(dl * int(k), _DEG_CAP), bl, okl)
        return (0, True, False)
    return (0, True, False)


# ---------------------------------------------------------------------------
# Exact multilinear expansion (dict arithmetic over monomials)
# ---------------------------------------------------------------------------


class _ExpandCtx:
    """Shared state of one reformulation attempt: the (var, elem) -> reference
    registry, the binary/integer-likeness caches, and the expansion-work budget."""

    def __init__(
        self, max_monomials: int = _MAX_MONOMIALS, abort_deadline: Optional[float] = None
    ) -> None:
        # #2492: the caller's abort deadline (``reformulate_binary_multilinear``);
        # charged with the same operations as the work budget below.
        self.walk = WalkDeadline(abort_deadline)
        # The largest polynomial worth building: a body with more monomials than
        # this is refused as soon as it has them (see ``_poly_accumulate``).
        self.max_monomials = max_monomials
        self.fixed: dict[tuple[int, int], Optional[float]] = {}
        self.spines: dict[int, list[tuple[float, Expression]]] = {}
        self.refs: dict[tuple[int, int], Expression] = {}
        self.is_bin: dict[tuple[int, int], bool] = {}
        self.is_int: dict[tuple[int, int], bool] = {}
        self.ops = 0
        self.matmul: _MatMulCache = {}

    def fixed_value(self, var: Variable, elem: int) -> Optional[float]:
        key = (var._index, elem)
        if key not in self.fixed:
            self.fixed[key] = _fixed_value(var, elem)
        return self.fixed[key]

    def spine(self, node: Expression) -> list[tuple[float, Expression]]:
        # Computed for the walk's children and again for the node's value. Nodes
        # are the model's own, alive for the whole pass, so an ``id`` is stable.
        key = id(node)
        if key not in self.spines:
            self.spines[key] = _additive_spine(node)
        return self.spines[key]

    def register(self, var: Variable, elem: int, ref: Expression) -> tuple[int, int]:
        key = (var._index, elem)
        if key not in self.refs:
            self.refs[key] = ref
            self.is_bin[key] = _binary_like(var, elem)
            self.is_int[key] = _integer_valued(var)
        return key


def _poly_accumulate(out: dict, q: dict, ctx: _ExpandCtx, sign: float) -> None:
    """``out += sign * q`` in place (``sign`` any scalar factor).

    #1456: ``_MAX_MONOMIALS`` bounds the SIZE of a polynomial and a product's
    charge bounds the work of ONE ``_poly_mul``; additions are charged to the same
    running total so the cumulative work of a sum is bounded too. Measured on
    hadamard_9 before that: 200,000 adds copying 2.0e10 entries over 154 s, ending
    in ``_Unsupported("monomial budget exceeded")``. This is a pre-solve pass, so a
    ``time_limit`` cannot reach it.

    #2487: the add was then ``out = dict(p); out += q``, a copy of the accumulator
    per addend, and charged ``len(p) + len(q)``, so a sum of ``N`` products cost
    ``O(N**2)`` and ``pedigree_ex485``'s one row of ~7,000 products exceeded
    ``_MAX_EXPAND_OPS``. Accumulating in place costs and charges ``len(q)``; the
    size check stays after every add, as it was, so a sum that outgrows
    ``_MAX_MONOMIALS`` is refused as soon as it does."""
    ctx.ops += len(q)
    if ctx.ops > _MAX_EXPAND_OPS:
        raise _Unsupported("expansion work budget exceeded")
    ctx.walk.tick(len(q))
    for m, c in q.items():
        nc = out.get(m, 0.0) + sign * c
        if nc == 0.0:
            out.pop(m, None)
        else:
            out[m] = nc
    if len(out) > ctx.max_monomials:
        raise _Unsupported("monomial budget exceeded")


def _poly_scale(p: dict, c: float) -> dict:
    if c == 0.0:
        return {}
    return {m: v * c for m, v in p.items()}


def _poly_mul(p: dict, q: dict, ctx: _ExpandCtx) -> dict:
    ctx.ops += len(p) * len(q)
    if ctx.ops > _MAX_EXPAND_OPS:
        raise _Unsupported("expansion work budget exceeded")
    ctx.walk.tick(len(p) * len(q))
    out: dict = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            dup = m1 & m2
            if dup:
                # Collapsing a repeated factor is ``b**2 == b`` — valid only
                # for binary-valued factors. A repeated non-binary factor
                # would be silently *rewritten* (x**2 -> x): abort instead.
                for key in dup:
                    if not ctx.is_bin[key]:
                        raise _Unsupported("repeated non-binary factor")
            m = m1 | m2
            nc = out.get(m, 0.0) + c1 * c2
            if nc == 0.0:
                out.pop(m, None)
            else:
                out[m] = nc
    if len(out) > ctx.max_monomials:
        raise _Unsupported("monomial budget exceeded")
    return out


def _poly_pow(p: dict, k: int, ctx: _ExpandCtx) -> dict:
    if k == 0:
        return {_EMPTY: 1.0}
    out = p
    for _ in range(k - 1):
        out = _poly_mul(out, p, ctx)
    return out


def _expand_children(node: Expression, ctx: _ExpandCtx) -> list[Expression]:
    if isinstance(node, MatMulExpression):
        contraction = _matmul_contraction(node, ctx.matmul, ctx.walk)
        if contraction is None:
            raise _Unsupported("array-valued or unexpandable matmul")
        return [contraction]
    if affine_array_sum(node) is not None:
        return []
    if _is_additive(node):
        return [child for _, child in ctx.spine(node)]
    if isinstance(node, BinaryOp):
        return [node.left, node.right]
    if isinstance(node, UnaryOp):
        if node.op != "neg":
            raise _Unsupported(f"unary op {node.op!r}")
        return [node.operand]
    if isinstance(node, SumExpression):
        return [node.operand]
    if isinstance(node, (Constant, Parameter)):
        return []
    if _leaf_ref(node) is not None:
        return []
    raise _Unsupported(f"unsupported node {type(node).__name__}")


def _is_additive(node: Expression) -> bool:
    return isinstance(node, SumOverExpression) or (
        isinstance(node, BinaryOp) and node.op in ("+", "-")
    )


def _additive_spine(node: Expression) -> list[tuple[float, Expression]]:
    """The addends of the ``+``/``-``/``neg``/``sum`` spine under *node*, with their
    signs, left to right. An expression ``a + b + c + ...`` arrives as a left-deep
    chain of binary ``+`` nodes; expanding it node by node built a new polynomial
    at every node, a copy of everything summed so far, so a row of ``N`` products
    cost ``O(N**2)`` and ran into ``_MAX_EXPAND_OPS`` (#2487: ``pedigree_ex485``'s
    one quadratic row, ~4,000 products). Summing the spine's addends into one
    accumulator costs the size of the addends."""
    out: list[tuple[float, Expression]] = []
    stack: list[tuple[float, Expression]] = [(1.0, node)]
    while stack:
        sign, cur = stack.pop()
        if isinstance(cur, SumOverExpression):
            stack.extend((sign, t) for t in reversed(cur.terms))
        elif isinstance(cur, BinaryOp) and cur.op in ("+", "-"):
            stack.append((-sign if cur.op == "-" else sign, cur.right))
            stack.append((sign, cur.left))
        elif isinstance(cur, UnaryOp) and cur.op == "neg" and cur is not node:
            stack.append((-sign, cur.operand))
        else:
            out.append((sign, cur))
    return out


def _leaf_product_poly(node: Expression, ctx: _ExpandCtx) -> Optional[dict]:
    """The expansion of a product chain of leaves and constants, or ``None``.

    A chain is ``*`` nodes over leaves, scalar constants and ``leaf ** k`` for a
    small non-negative integer ``k``; anything else returns ``None`` and is left
    to :func:`_expand_to_multilinear`. The arithmetic is that function's: a
    repeated binary factor collapses (``b**2 == b``), a repeated non-binary one is
    refused, a fixed leaf is its value. What it saves is a walk per addend: a
    body of ``N`` monomials paid a memo, a stack and a children list ``N`` times
    (#2487: ``pedigree_sim2000``'s row has 913,710 addends, ``hadamard_9``'s
    objective 362,881 eight-factor chains, ``pb302095``'s 331,200)."""
    coef = 1.0
    keys: set = set()
    stack: list[Expression] = [node]
    visited = 0
    while stack:
        cur = stack.pop()
        visited += 1
        if isinstance(cur, BinaryOp) and cur.op == "*":
            stack.append(cur.right)
            stack.append(cur.left)
            continue
        if isinstance(cur, Constant):
            coef *= _scalar_constant(cur)
            continue
        power = 1
        if isinstance(cur, BinaryOp) and cur.op == "**" and isinstance(cur.right, Constant):
            k = _scalar_constant(cur.right)
            if k != int(k) or not (0 <= k <= _MAX_POW):
                return None
            power, cur = int(k), cur.left
        ref = _leaf_ref(cur)
        if ref is None:
            return None
        if power == 0:
            continue
        var, elem, ref_expr = ref
        fixed = ctx.fixed_value(var, elem)
        if fixed is not None:
            coef *= fixed**power
            continue
        key = ctx.register(var, elem, ref_expr)
        if (power > 1 or key in keys) and not ctx.is_bin[key]:
            raise _Unsupported("repeated non-binary factor")
        keys.add(key)
    ctx.ops += visited
    if ctx.ops > _MAX_EXPAND_OPS:
        raise _Unsupported("expansion work budget exceeded")
    ctx.walk.tick(visited)
    if coef == 0.0:
        return {}
    return {_Mono(tuple(keys)) if keys else _EMPTY: coef}


def _leaf_poly(ref: tuple[Variable, int, Expression], ctx: _ExpandCtx) -> dict:
    var, elem, ref_expr = ref
    fixed = ctx.fixed_value(var, elem)
    if fixed is not None:
        return {_EMPTY: fixed} if fixed != 0.0 else {}
    return {_Mono((ctx.register(var, elem, ref_expr),)): 1.0}


def _expand_to_multilinear(root: Expression, ctx: _ExpandCtx) -> dict:
    """Expand *root* into ``{monomial: coefficient}`` with binary squares
    collapsed (``b**2 == b``), via an iterative post-order walk (see module
    docstring for why recursion is forbidden here). Raises ``_Unsupported`` on
    any structure the pass cannot linearize exactly."""
    memo: dict[int, dict] = {}
    stack: list[Expression] = [root]
    while stack:
        node = stack[-1]
        if id(node) in memo:
            stack.pop()
            continue
        children = _expand_children(node, ctx)
        pending = [c for c in children if id(c) not in memo]
        if pending:
            stack.extend(pending)
            continue
        stack.pop()
        # #2487: every node visited is charged too. With additions charged only
        # their size, a model of many small addends (hadamard_9: 362,882) did
        # little counted work and much uncounted walking, and took 4x longer to
        # be refused.
        ctx.ops += 1
        if ctx.ops > _MAX_EXPAND_OPS:
            raise _Unsupported("expansion work budget exceeded")
        ctx.walk.tick()
        memo[id(node)] = _expand_eval(node, memo, ctx)
    return memo[id(root)]


def _expand_eval(node: Expression, memo: dict[int, dict], ctx: _ExpandCtx) -> dict:
    if isinstance(node, Constant):
        v = _scalar_constant(node)
        return {_EMPTY: v} if v != 0.0 else {}
    if isinstance(node, Parameter):
        pv = np.asarray(node.value)
        if pv.ndim != 0 and pv.size != 1:
            raise _Unsupported("non-scalar parameter")
        v = float(pv.reshape(()))
        return {_EMPTY: v} if v != 0.0 else {}
    if isinstance(node, MatMulExpression):
        # The contraction is cached and was expanded as this node's only child.
        return memo[id(_matmul_contraction(node, ctx.matmul))]
    ref = _leaf_ref(node)
    if ref is not None:
        return _leaf_poly(ref, ctx)
    affine = affine_array_sum(node)
    if affine is not None:
        poly: dict = {}
        for var, elem, ref_expr, coef in _affine_entries(*affine):
            fixed = ctx.fixed_value(var, elem)
            if fixed is not None:
                if fixed != 0.0:
                    poly[_EMPTY] = poly.get(_EMPTY, 0.0) + coef * fixed
                continue
            poly[_Mono((ctx.register(var, elem, ref_expr),))] = coef
        return {m: c for m, c in poly.items() if c != 0.0}
    if isinstance(node, UnaryOp):  # only "neg" reaches here
        return _poly_scale(memo[id(node.operand)], -1.0)
    if isinstance(node, SumExpression):
        return memo[id(node.operand)]
    if _is_additive(node):
        out: dict = {}
        for sign, child in ctx.spine(node):
            _poly_accumulate(out, memo[id(child)], ctx, sign)
        return out
    if isinstance(node, BinaryOp):
        left = memo[id(node.left)]
        right = memo[id(node.right)]
        if node.op == "*":
            return _poly_mul(left, right, ctx)
        if node.op == "/":
            if set(right.keys()) - {_EMPTY}:
                raise _Unsupported("division by a non-constant")
            denom = right.get(_EMPTY, 0.0)
            if denom == 0.0:
                raise _Unsupported("division by zero")
            return _poly_scale(left, 1.0 / denom)
        if node.op == "**":
            if not isinstance(node.right, Constant):
                raise _Unsupported("non-constant exponent")
            k = _scalar_constant(node.right)
            if k != int(k) or not (0 <= k <= _MAX_POW):
                raise _Unsupported(f"exponent {k!r} not a small non-negative integer")
            return _poly_pow(left, int(k), ctx)
        raise _Unsupported(f"binary op {node.op!r}")
    raise _Unsupported(f"unsupported node {type(node).__name__}")


# ---------------------------------------------------------------------------
# Addend collection and squared-form detection
# ---------------------------------------------------------------------------


def _collect_addends(root: Expression) -> tuple[float, list[tuple[float, Expression]]]:
    """Split *root* into ``(constant, [(coefficient, node), ...])`` by walking
    the +/- spine iteratively, folding constant factors/divisors and unary
    negations into the coefficients. Nodes below a non-additive operation are
    returned whole (their internal structure is handled by expansion)."""
    const = 0.0
    addends: list[tuple[float, Expression]] = []
    stack: list[tuple[float, Expression]] = [(1.0, root)]
    while stack:
        coef, node = stack.pop()
        if isinstance(node, Constant):
            const += coef * _scalar_constant(node)
            continue
        if isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((-coef, node.operand))
            continue
        if isinstance(node, SumExpression) and affine_array_sum(node) is None:
            stack.append((coef, node.operand))
            continue
        if isinstance(node, SumOverExpression):
            stack.extend((coef, t) for t in reversed(node.terms))
            continue
        if isinstance(node, BinaryOp):
            if node.op == "+":
                stack.append((coef, node.right))
                stack.append((coef, node.left))
                continue
            if node.op == "-":
                stack.append((-coef, node.right))
                stack.append((coef, node.left))
                continue
            if node.op == "*":
                if isinstance(node.left, Constant):
                    stack.append((coef * _scalar_constant(node.left), node.right))
                    continue
                if isinstance(node.right, Constant):
                    stack.append((coef * _scalar_constant(node.right), node.left))
                    continue
            if node.op == "/" and isinstance(node.right, Constant):
                denom = _scalar_constant(node.right)
                if denom == 0.0:
                    raise _Unsupported("division by zero")
                stack.append((coef / denom, node.left))
                continue
        addends.append((coef, node))
    # The stack pops left-most last for '+' chains; addends were appended in
    # traversal order already (left pushed last, popped first).
    return const, addends


def _square_base(node: Expression) -> Optional[Expression]:
    """Return ``E`` when *node* is syntactically ``E**2`` or ``E*E`` (the same
    object on both sides, as DAG-shared squares are), else ``None``."""
    if isinstance(node, BinaryOp):
        if node.op == "**" and isinstance(node.right, Constant):
            try:
                if _scalar_constant(node.right) == 2.0:
                    return node.left
            except _Unsupported:
                return None
        if node.op == "*" and node.left is node.right:
            return node.left
    return None


@dataclass
class _SquareTerm:
    """One objective-pressure-encodable ``coef * E**2`` addend: ``poly`` is the
    multilinear expansion of ``E`` (integer coefficients over integer-valued
    variables), ``[lo, hi]`` its interval range snapped to the attainable
    value grid, and ``step`` the grid spacing: when every non-constant
    coefficient of ``E`` is divisible by ``g``, ``E`` only attains values
    congruent to its constant term mod ``g``, so secants are only needed
    between consecutive attainable points (autocorr's ``C_k`` has ``g = 2``,
    halving the secant rows)."""

    coef: float
    poly: dict
    lo: int
    hi: int
    step: int = 1

    @property
    def n_secants(self) -> int:
        return (self.hi - self.lo) // self.step


@dataclass
class _ProcessedBody:
    """A body split into a flat multilinear polynomial plus secant-encodable
    squared terms (empty for plain constraint bodies)."""

    flat: dict
    squares: list[_SquareTerm] = field(default_factory=list)


def _poly_int_range(poly: dict, ctx: _ExpandCtx) -> Optional[tuple[int, int]]:
    """Integer interval bound of a multilinear *poly* whose every monomial is a
    product of {0,1}-valued factors, when all coefficients (and the constant)
    are integers and all participating variables are integer-valued. Returns
    ``None`` when those conditions fail — the caller then falls back to flat
    expansion of the square."""
    lo = hi = 0.0
    for m, c in poly.items():
        if not float(c).is_integer():
            return None
        if not m:
            lo += c
            hi += c
            continue
        for key in m:
            if not ctx.is_int[key]:
                return None
        if len(m) >= 2 and not all(ctx.is_bin[key] for key in m):
            return None
        if len(m) == 1:
            key = next(iter(m))
            vlo, vhi = (0.0, 1.0) if ctx.is_bin[key] else _var_bounds(ctx.refs[key])
            if not (np.isfinite(vlo) and np.isfinite(vhi)):
                return None
            lo += min(c * vlo, c * vhi)
            hi += max(c * vlo, c * vhi)
        else:
            lo += min(c, 0.0)
            hi += max(c, 0.0)
    if abs(lo) > 2**31 or abs(hi) > 2**31:
        return None
    return int(np.floor(lo)), int(np.ceil(hi))


def _var_bounds(ref: Expression) -> tuple[float, float]:
    leaf = _leaf_ref(ref)
    assert leaf is not None
    var, elem, _ = leaf
    return (
        float(np.asarray(var.lb).flat[elem]),
        float(np.asarray(var.ub).flat[elem]),
    )


def _interval_of_dag(root: Expression) -> tuple[float, float]:
    """Sound interval enclosure of *root* over the variable box, computed on
    the *factored* DAG. On sum-of-products structure this is much tighter than
    the per-monomial interval of the expanded polynomial (autocorr's
    ``C_k = sum_i s_i s_{i+k}`` with ``s in [-1, 1]`` encloses to exactly
    ``[-(n-k), n-k]``, ~4x tighter than the expanded-poly interval), which
    directly cuts the number of secant rows. Unsupported structure yields
    ``(-inf, inf)`` — the caller intersects with the expanded-poly interval,
    so this is only ever a refinement."""
    inf = float("inf")
    memo: dict[int, tuple[float, float]] = {}
    mm: _MatMulCache = {}
    stack: list[Expression] = [root]
    while stack:
        node = stack[-1]
        if id(node) in memo:
            stack.pop()
            continue
        children = _gate_children(node, mm)
        if children is None:
            memo[id(node)] = (-inf, inf)
            stack.pop()
            continue
        pending = [c for c in children if id(c) not in memo]
        if pending:
            stack.extend(pending)
            continue
        stack.pop()
        memo[id(node)] = _interval_eval(node, memo, mm)
    return memo[id(root)]


def _interval_mul(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    products = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    products = [p for p in products if not np.isnan(p)]
    if not products:
        return (-float("inf"), float("inf"))
    return (min(products), max(products))


def _interval_eval(
    node: Expression, memo: dict[int, tuple[float, float]], mm: _MatMulCache
) -> tuple[float, float]:
    inf = float("inf")
    top = (-inf, inf)
    if isinstance(node, MatMulExpression):
        contraction = _matmul_contraction(node, mm)
        return top if contraction is None else memo[id(contraction)]
    if isinstance(node, Constant):
        try:
            v = _scalar_constant(node)
        except _Unsupported:
            return top
        return (v, v)
    if isinstance(node, Parameter):
        pv = np.asarray(node.value)
        if pv.ndim != 0 and pv.size != 1:
            return top
        v = float(pv.reshape(()))
        return (v, v)
    ref = _leaf_ref(node)
    if ref is not None:
        var, elem, _ = ref
        lo = float(np.asarray(var.lb).flat[elem])
        hi = float(np.asarray(var.ub).flat[elem])
        return (lo, hi)
    affine = affine_array_sum(node)
    if affine is not None:
        lo = hi = 0.0
        for var, elem, _, coef in _affine_entries(*affine):
            tl, th = _interval_mul(
                (coef, coef),
                (float(np.asarray(var.lb).flat[elem]), float(np.asarray(var.ub).flat[elem])),
            )
            lo, hi = lo + tl, hi + th
        return (lo, hi)
    if isinstance(node, UnaryOp):
        lo, hi = memo[id(node.operand)]
        return (-hi, -lo) if node.op == "neg" else top
    if isinstance(node, SumExpression):
        return memo[id(node.operand)]
    if isinstance(node, SumOverExpression):
        lo = hi = 0.0
        for t in node.terms:
            tl, th = memo[id(t)]
            lo, hi = lo + tl, hi + th
        return (lo, hi)
    if isinstance(node, BinaryOp):
        left = memo[id(node.left)]
        right = memo[id(node.right)]
        if node.op == "+":
            return (left[0] + right[0], left[1] + right[1])
        if node.op == "-":
            return (left[0] - right[1], left[1] - right[0])
        if node.op == "*":
            return _interval_mul(left, right)
        if node.op == "/":
            if right[0] == right[1] and right[0] not in (0.0,):
                d = right[0]
                lo, hi = left[0] / d, left[1] / d
                return (min(lo, hi), max(lo, hi))
            return top
        if node.op == "**":
            if not isinstance(node.right, Constant):
                return top
            try:
                k = _scalar_constant(node.right)
            except _Unsupported:
                return top
            if k != int(k) or not (0 <= k <= _MAX_POW):
                return top
            out = (1.0, 1.0)
            for _ in range(int(k)):
                out = _interval_mul(out, left)
            # Even powers are nonnegative regardless of the sign box.
            if int(k) % 2 == 0:
                out = (max(out[0], 0.0), out[1])
            return out
        return top
    return top


def _attainable_grid(poly: dict, lo: int, hi: int) -> Optional[tuple[int, int, int]]:
    """Snap ``[lo, hi]`` to the value grid of the integer-coefficient form
    *poly*: with ``g = gcd`` of the non-constant coefficients, every value is
    congruent to the constant term mod ``g``, so the bounds tighten to the
    outermost attainable points and secants only need spacing ``g``. Returns
    ``(lo_a, hi_a, g)`` or ``None`` when the snapped interval is empty (a
    numerically defensive impossibility — the true value is attainable and
    inside every sound interval; the caller then falls back to flat)."""
    c0 = int(round(poly.get(_EMPTY, 0.0)))
    g = 0
    for m, c in poly.items():
        if m:
            g = int(np.gcd(g, int(round(abs(c)))))
    if g <= 1:
        return (lo, hi, 1) if lo <= hi else None
    lo_a = lo + (c0 - lo) % g
    hi_a = hi - (hi - c0) % g
    if lo_a > hi_a:
        return None
    return (lo_a, hi_a, g)


def _process_body(root: Expression, ctx: _ExpandCtx, eff: Optional[float]) -> _ProcessedBody:
    """Expand *root*, peeling off addends ``coef * E**2`` for the secant
    encoding when ``eff`` (the objective-pressure multiplier of this body) is
    set and ``eff * coef > 0`` and ``E`` is an integer-valued integer-
    coefficient multilinear form. Everything else lands in the flat poly."""
    const, addends = _collect_addends(root)
    flat: dict = {_EMPTY: const} if const != 0.0 else {}
    squares: list[_SquareTerm] = []
    for coef, node in addends:
        if coef == 0.0:
            continue
        base = _square_base(node)
        if base is not None and eff is not None and eff * coef > 0.0:
            inner = _expand_to_multilinear(base, ctx)
            rng = _poly_int_range(inner, ctx)
            if rng is not None:
                # Refine with the factored-DAG interval (both are sound, so
                # their intersection is): fewer secant rows, smaller MILP.
                dlo, dhi = _interval_of_dag(base)
                lo = max(rng[0], int(np.ceil(dlo)) if np.isfinite(dlo) else rng[0])
                hi = min(rng[1], int(np.floor(dhi)) if np.isfinite(dhi) else rng[1])
                grid = _attainable_grid(inner, lo, hi)
            else:
                grid = None
            # A constant or affine-in-one-binary square is cheaper flat.
            if grid is not None and grid[1] - grid[0] >= 2 and len(inner) >= 2:
                squares.append(_SquareTerm(coef, inner, grid[0], grid[1], grid[2]))
                continue
        poly = _leaf_product_poly(node, ctx)
        if poly is None:
            poly = _expand_to_multilinear(node, ctx)
        _poly_accumulate(flat, poly, ctx, coef)
    return _ProcessedBody(flat=flat, squares=squares)


# ---------------------------------------------------------------------------
# Objective-variable ("objvar") defining-row detection
# ---------------------------------------------------------------------------


def _contains_node(root: Expression, target: Expression) -> bool:
    """Iterative scan: does *root* reference *target* (by identity)?"""
    seen: set[int] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if node is target:
            return True
        for attr in ("left", "right", "operand", "base"):
            child = getattr(node, attr, None)
            if isinstance(child, Expression):
                stack.append(child)
        for attr in ("args", "terms"):
            seq = getattr(node, attr, None)
            if isinstance(seq, (list, tuple)):
                stack.extend(c for c in seq if isinstance(c, Expression))
    return False


def _detect_objvar_row(model: Model, mu: float) -> Optional[tuple[int, float]]:
    """Detect the `.nl` objvar convention: the objective is a bare free scalar
    continuous variable ``tau`` pinned by exactly one row ``a*tau + g(x)
    <sense> rhs`` that transmits the objective pressure to ``g`` (equality, or
    the inequality bounding ``tau`` on its objective-improving side). Returns
    ``(row_index, a)`` or ``None``. ``tau`` must be genuinely free: finite
    bounds could clip the surrogate below the true objective value and break
    exactness (see module docstring)."""
    obj = model._objective
    if obj is None or not isinstance(obj.expression, Variable):
        return None
    tau = obj.expression
    if tau.var_type != VarType.CONTINUOUS or tau.size != 1 or tau.shape != ():
        return None
    lb = float(np.asarray(tau.lb).reshape(()))
    ub = float(np.asarray(tau.ub).reshape(()))
    if lb > -_FREE_BOUND or ub < _FREE_BOUND:
        return None
    rows = [i for i, c in enumerate(model._constraints) if _contains_node(c.body, tau)]
    if len(rows) != 1:
        return None
    row = model._constraints[rows[0]]
    # tau must enter the row as a plain linear addend with constant
    # coefficient a, and appear in no other addend.
    try:
        _, addends = _collect_addends(row.body)
    except _Unsupported:
        return None
    a = 0.0
    for coef, node in addends:
        if node is tau:
            if a != 0.0:
                return None
            a = coef
        elif _contains_node(node, tau):
            return None
    if a == 0.0:
        return None
    # Sense condition: '==' always transmits; an inequality only when it
    # bounds tau on its objective-improving side (min: from below; max: from
    # above). Constraint bodies are normalized against ``rhs``:
    #   '>=' means body >= rhs  ->  a*tau >= rhs - g  (lower-bounds tau iff a>0)
    #   '<=' means body <= rhs  ->  upper-bounds tau iff a>0.
    if row.sense == "==":
        return rows[0], a
    if row.sense == ">=" and mu * a > 0:
        return rows[0], a
    if row.sense == "<=" and mu * a < 0:
        return rows[0], a
    return None


# ---------------------------------------------------------------------------
# Rebuild: Fortet aux variables, secant epigraphs, linear bodies
# ---------------------------------------------------------------------------


def _mono_order(poly: dict) -> list[frozenset]:
    """Non-constant monomials of *poly* in the deterministic canonical order."""
    return sorted((m for m in poly if m), key=lambda m: tuple(sorted(m)))


def _balanced_sum(terms: list[Expression]) -> Expression:
    """Combine *terms* into a balanced ``+`` tree (depth O(log n)) so that
    downstream recursive DAG walkers never see a linear-depth chain."""
    if not terms:
        return Constant(0.0)
    while len(terms) > 1:
        terms = [
            BinaryOp("+", terms[i], terms[i + 1]) if i + 1 < len(terms) else terms[i]
            for i in range(0, len(terms), 2)
        ]
    return terms[0]


def _poly_terms(poly: dict, ctx: _ExpandCtx, aux: dict[frozenset, Variable]) -> list[Expression]:
    terms: list[Expression] = []
    const = poly.get(_EMPTY, 0.0)
    for mono in sorted((m for m in poly if m), key=lambda m: tuple(sorted(m))):
        c = poly[mono]
        base: Expression = ctx.refs[next(iter(mono))] if len(mono) == 1 else aux[mono]
        terms.append(base if c == 1.0 else BinaryOp("*", Constant(float(c)), base))
    if const != 0.0 or not terms:
        terms.append(Constant(float(const)))
    return terms


def _model_carries_unsupported_state(model: Model) -> bool:
    """True when the model holds structure this pass does not copy into the
    rebuilt model (SOS/indicator objects in ``_constraints``, builder-side
    linear blocks/objectives). Firing on such a model would silently drop that
    structure, so the pass abstains instead.

    ``_complementarities`` is deliberately **not** on this list any more (#1147).
    The guard used to key on it, but every earlier rebuilding pass emptied that
    list, so the premise evaporated at a pass boundary: after GDP lowering the
    condition is materialized into ordinary rows and the list is empty, so the
    guard fired only on a model the pass would have handled correctly anyway.
    The relation set is now forwarded explicitly by
    :func:`~discopt.mpec.carry_complementarities` — which raises rather than
    drops — so there is nothing left for the guard to protect."""
    if any(not isinstance(c, Constraint) for c in model._constraints):
        return True
    if getattr(model, "_builder_linear_blocks", None):
        return True
    if getattr(model, "_builder_linear_objective", None) is not None:
        return True
    if getattr(model, "_builder_quadratic_objective", None) is not None:
        return True
    return False


def reformulate_binary_multilinear(model: Model, abort_deadline: Optional[float] = None) -> Model:
    """Return an equivalent pure-MILP model with every binary multilinear
    monomial exactly Fortet/Glover-linearized (and objective squares of
    integer-valued forms secant-encoded), or *model* unchanged when the
    structure is out of scope or a budget is exceeded (both signalled by
    ``_Unsupported``). Any other exception -- a broken complementarity
    provenance chain (#1147) or a defect -- propagates: returning the input on an
    arbitrary error made a crashed pass read as "nothing to do" (#1497).

    ``abort_deadline`` (#2492; an absolute ``time.perf_counter()`` time, ``None``
    for none): past it the expansion stops and
    :class:`~discopt._relax.presolve_deadline.WalkDeadlineReached` propagates, so
    an unfinished pass is never read as "out of scope". ``None`` is the pass as
    before, operation for operation."""
    try:
        return _reformulate(model, abort_deadline)
    except _Unsupported:
        return model


def _reformulate(model: Model, abort_deadline: Optional[float] = None) -> Model:
    obj = model._objective
    if obj is None:
        return model
    if _model_carries_unsupported_state(model):
        return model
    # Every row is kept and every product adds at least one: a model past the row
    # cap on its own rows is refused before anything is expanded (#2487: on
    # ``faclay80``, 164,322 rows, the expansion otherwise ran to the end first).
    if len(model._constraints) > _MAX_ROWS:
        return model

    mu = 1.0 if obj.sense == ObjectiveSense.MINIMIZE else -1.0
    objvar_row = _detect_objvar_row(model, mu)

    # A sum with more than ``_MAX_ROWS + n + 1`` monomials has more than
    # ``_MAX_ROWS`` products (at most ``n + 1`` are constant or linear), and each
    # product emits a row, so it can never fit: refuse it when it gets there, not
    # after it is built (#2487: ``pb302095``'s objective has 165,900 products, and
    # expanding all of them took 4 s only to be refused at the row cap).
    n_flat = sum(v.size for v in model._variables)
    ctx = _ExpandCtx(min(_MAX_MONOMIALS, _MAX_ROWS + n_flat + 1), abort_deadline)
    if objvar_row is None:
        obj_body = _process_body(obj.expression, ctx, eff=mu)
    else:
        obj_body = _process_body(obj.expression, ctx, eff=None)
    con_bodies: list[_ProcessedBody] = []
    # A lower bound on the emitted rows, kept as the bodies are expanded: the
    # model's rows plus one Fortet row per distinct product seen so far.
    seen_products: set = {m for m in obj_body.flat if len(m) >= 2}
    for i, c in enumerate(model._constraints):
        if objvar_row is not None and i == objvar_row[0]:
            # The defining row transmits the objective pressure to its squares
            # with multiplier -mu/a (min tau with a*tau + c*E**2 + ... pins
            # tau to -(c/a)*E**2 + ..., so the min-effective coefficient of
            # E**2 is -mu*c/a).
            con_bodies.append(_process_body(c.body, ctx, eff=-mu / objvar_row[1]))
        else:
            con_bodies.append(_process_body(c.body, ctx, eff=None))
        seen_products.update(m for m in con_bodies[-1].flat if len(m) >= 2)
        if len(model._constraints) + len(seen_products) > _MAX_ROWS:
            return model
        ctx.walk.check()

    all_bodies = [obj_body, *con_bodies]

    # Structural verdict: every degree>=2 flat monomial must be purely binary
    # (a continuous / general-integer variable may only appear linearly), and
    # a genuine degree>=_MIN_DEGREE term must exist for the rewrite to pay off
    # (squares count as twice their inner degree).
    max_degree = 0
    monos: set = set()
    n_secant_rows = 0
    n_squares = 0
    for pbody in all_bodies:
        for m in pbody.flat:
            if len(m) >= 2:
                if not all(ctx.is_bin[k] for k in m):
                    return model
                monos.add(m)
                max_degree = max(max_degree, len(m))
        for sq in pbody.squares:
            for m in sq.poly:
                if len(m) >= 2:
                    monos.add(m)
            inner_deg = max((len(m) for m in sq.poly), default=0)
            max_degree = max(max_degree, 2 * inner_deg)
            n_secant_rows += sq.n_secants
            n_squares += 1
    if max_degree < _min_degree():
        return model
    sides = _fortet_sides(monos, obj_body, mu, objvar_row, model._constraints, con_bodies)
    n_rows = (
        len(model._constraints)
        + sum(  # Fortet rows per monomial: len(m) upper rows, 1 lower row
            (len(m) if sides[m][1] else 0) + (1 if sides[m][0] else 0) for m in monos
        )
        + n_squares  # y == L linking rows
        + n_secant_rows
    )
    if n_rows > _MAX_ROWS:
        return model

    new_model = Model(model.name)
    new_model._variables = list(model._variables)
    new_model._parameters = list(model._parameters)
    new_model._rebuild_name_index()

    # Flat positions of the original variables (the aux columns are appended
    # after them, so the original flat layout is a prefix of the reformed one).
    # Recorded per aux variable — in exact append order — so a warm start /
    # heuristic point over the ORIGINAL variables can be extended to a feasible
    # point of the reformed MILP (see ``extend_initial_point``).
    _flat_off: dict[int, int] = {}
    _off = 0
    for v in model._variables:
        _flat_off[v._index] = _off
        _off += v.size
    n_orig_flat = _off

    def _flat(key: tuple[int, int]) -> int:
        return _flat_off[key[0]] + key[1]

    aux_spec: list[tuple] = []

    # One aux + Fortet rows per distinct monomial, in deterministic order.
    aux: dict[frozenset, Variable] = {}
    aux_rows: list[Constraint] = []
    for i, mono in enumerate(sorted(monos, key=lambda m: tuple(sorted(m)))):
        ctx.walk.tick()
        z = Variable(
            new_model._fresh_name(f"_bml_z{i}"), VarType.CONTINUOUS, (), 0.0, 1.0, new_model
        )
        new_model._register_generated_variable(z)  # #1799
        aux[mono] = z
        aux_spec.append(("z", tuple(_flat(k) for k in sorted(mono))))
        refs = [ctx.refs[k] for k in sorted(mono)]
        need_lower, need_upper = sides[mono]
        # z <= b_i for every factor (z >= 0 is the variable's lower bound).
        if need_upper:
            for r in refs:
                aux_rows.append(Constraint(BinaryOp("-", z, r), "<=", 0.0))
        # z >= sum_i b_i - (n-1)  <=>  z - sum_i b_i + (n-1) >= 0. RHS kept at
        # 0 with the constant folded into the body (the LP extractor folds the
        # body against a zero RHS; see integer_product_reform's note).
        if need_lower:
            lower: Expression = z
            for r in refs:
                lower = BinaryOp("-", lower, r)
            lower = BinaryOp("+", lower, Constant(float(len(refs) - 1)))
            aux_rows.append(Constraint(lower, ">=", 0.0))

    # Secant epigraphs: per encodable square, y == linearized(E) plus the
    # integer-point secants t >= (2j+1)*y - j*(j+1). At every integer y their
    # max equals y**2 exactly; the objective pressure (eff*coef > 0, checked
    # at collection) pins t to the envelope at the optimum.
    sq_counter = 0

    def _encode_square(sq: _SquareTerm) -> Variable:
        nonlocal sq_counter
        ctx.walk.tick()
        y = Variable(
            new_model._fresh_name(f"_bml_y{sq_counter}"),
            VarType.CONTINUOUS,
            (),
            float(sq.lo),
            float(sq.hi),
            new_model,
        )
        new_model._register_generated_variable(y)
        t_lo = 0.0 if sq.lo <= 0 <= sq.hi else float(min(sq.lo**2, sq.hi**2))
        t_hi = float(max(sq.lo**2, sq.hi**2))
        t_name = new_model._fresh_name(f"_bml_t{sq_counter}")
        t = Variable(t_name, VarType.CONTINUOUS, (), t_lo, t_hi, new_model)
        new_model._register_generated_variable(t)
        sq_counter += 1
        y_terms = tuple(
            (sq.poly[m], tuple(_flat(k) for k in sorted(m))) for m in _mono_order(sq.poly)
        )
        aux_spec.append(("y", y_terms, float(sq.poly.get(_EMPTY, 0.0))))
        aux_spec.append(("t",))
        link = _balanced_sum([y, *(_negate(term) for term in _poly_terms(sq.poly, ctx, aux))])
        aux_rows.append(Constraint(link, "==", 0.0))
        for u in range(sq.lo, sq.hi, sq.step):
            # Secant of the parabola through (u, u^2) and (u+g, (u+g)^2):
            # t >= (2u+g)*y - u*(u+g). Exact at both endpoints, so the max of
            # all grid secants equals y**2 at every attainable y.
            v = u + sq.step
            row: Expression = BinaryOp("-", t, BinaryOp("*", Constant(float(u + v)), y))
            row = BinaryOp("+", row, Constant(float(u * v)))
            aux_rows.append(Constraint(row, ">=", 0.0))
        return t

    def _rebuild(pb: _ProcessedBody) -> Expression:
        terms = _poly_terms(pb.flat, ctx, aux)
        for sq in pb.squares:
            t = _encode_square(sq)
            terms.append(t if sq.coef == 1.0 else BinaryOp("*", Constant(float(sq.coef)), t))
        return _balanced_sum(terms)

    new_obj_expr = _rebuild(obj_body)
    rebuilt: list[Constraint] = []
    for c, pbody in zip(model._constraints, con_bodies):
        ctx.walk.check()
        # Rebuild EVERY body from its expansion, not only those that gained
        # aux terms: a body like ``b*b + x`` expands to the *linear* ``b + x``
        # (no aux, so no "work"), but keeping the original nonlinear
        # expression would make the pure-MILP adoption guard reject the whole
        # reformulation. The rebuilt form is algebraically identical on the
        # feasible set.
        rebuilt.append(Constraint(_rebuild(pbody), c.sense, c.rhs, c.name))

    new_model._constraints = rebuilt + aux_rows
    new_model._objective = Objective(expression=new_obj_expr, sense=obj.sense)

    # --- Warm-start / heuristic metadata (incumbent seeding) ---
    # Dynamic attributes (Model does not declare them): consumed only through
    # getattr by extend_initial_point / heuristic_incumbent.
    setattr(new_model, "_bml_aux_spec", aux_spec)  # noqa: B010
    setattr(new_model, "_bml_n_orig_flat", n_orig_flat)  # noqa: B010
    setattr(  # noqa: B010
        new_model,
        "_bml_binary_flat",
        frozenset(_flat(k) for k, is_b in ctx.is_bin.items() if is_b),
    )
    setattr(  # noqa: B010
        new_model,
        "_bml_heuristic",
        _heuristic_meta(model, ctx, mu, objvar_row, obj_body, con_bodies, _flat_off, n_orig_flat),
    )
    # Complementarity provenance (#1147). This pass Fortet-linearizes binary
    # monomials in constraint/objective *bodies*; a relation's source operands
    # are not rewritten and still read the shared Variable objects, so the
    # relation set forwards intact. This forwarding is what replaced the
    # ``_complementarities`` clause of ``_model_carries_unsupported_state``.
    carry_complementarities(model, new_model, pass_name="binary-multilinear linearization")
    carry_validation_guards(model, new_model)  # #1498
    return new_model


def _one_sided_fortet_enabled() -> bool:
    """``DISCOPT_BML_ONE_SIDED_FORTET`` (#2487, default ON): emit only the Fortet
    rows a monomial's uses can exploit. ``=0`` emits both sides for every monomial,
    the encoding before #2487; it is kept so the two can be A/B'd."""
    return os.environ.get("DISCOPT_BML_ONE_SIDED_FORTET", "1") != "0"


def _fortet_sides(
    monos: set,
    obj_body: _ProcessedBody,
    mu: float,
    objvar_row: Optional[tuple[int, float]],
    constraints: list,
    con_bodies: list[_ProcessedBody],
) -> dict:
    """``{monomial: (need_lower, need_upper)}`` -- which Fortet rows each aux needs.

    ``z = prod b`` is pinned by two sides: ``z >= sum b - (n-1)`` (lower) and
    ``z <= b_i`` (upper). A use of ``z`` that is hurt by a larger ``z`` (a positive
    coefficient in a ``<=`` row, negative in a ``>=`` row, positive objective
    pressure) can only be exploited by pushing ``z`` *below* the product, so it needs
    the lower side alone; the opposite sign needs the upper side alone; an equality,
    the objective-variable row and a square's linking row need both. With every
    use on one side, each feasible point of the reformed model satisfies the
    original rows at its ``b`` (the row only loosens with ``z`` on that side's
    product) and every original point extends with ``z = prod b``, so the
    projection onto ``b`` is exact -- and the LP value too: moving ``z`` onto the
    kept side's envelope never violates the dropped side (``sum b - (n-1) <=
    min b_i`` on ``[0, 1]``) and only helps every use.

    Measured (#2487): ``pedigree_ex485``'s one quadratic ``<=`` row has 7,004
    pair products with positive coefficients, 21,012 Fortet rows with both sides
    (past ``_MAX_ROWS``) and 7,004 with one."""
    both = (True, True)
    if not _one_sided_fortet_enabled():
        return dict.fromkeys(monos, both)
    need: dict = {m: [False, False] for m in monos}

    def _mark(poly: dict, direction: Optional[float]) -> None:
        # direction > 0: a larger value of the body is worse; < 0: better;
        # None: both sides matter.
        for m, c in poly.items():
            if m not in need:
                continue
            if direction is None:
                need[m][0] = need[m][1] = True
            elif direction * c > 0.0:
                need[m][0] = True
            elif direction * c < 0.0:
                need[m][1] = True

    def _mark_body(pb: _ProcessedBody, direction: Optional[float]) -> None:
        _mark(pb.flat, direction)
        for sq in pb.squares:  # y == L(E): an equality
            _mark(sq.poly, None)

    _mark_body(obj_body, mu)
    for i, (c, pb) in enumerate(zip(constraints, con_bodies, strict=True)):
        if objvar_row is not None and i == objvar_row[0]:
            _mark_body(pb, None)
        elif c.sense == "<=":
            _mark_body(pb, 1.0)
        elif c.sense == ">=":
            _mark_body(pb, -1.0)
        else:
            _mark_body(pb, None)
    return {m: (lo, hi) for m, (lo, hi) in need.items()}


def _heuristic_meta(
    model: Model,
    ctx: _ExpandCtx,
    mu: float,
    objvar_row: Optional[tuple[int, float]],
    obj_body: _ProcessedBody,
    con_bodies: list[_ProcessedBody],
    flat_off: dict[int, int],
    n_orig_flat: int,
) -> Optional[dict]:
    """Build the primal local-search description of the model, or ``None`` when
    the class-level feasibility argument does not apply. The heuristic needs
    "every 0/1 assignment of the binary variables is feasible", which holds
    exactly when the only constraint is the objective variable's defining row
    (or there are none) and every variable is binary-valued — except the free
    objective variable itself, whose value is *determined* by the bits."""
    n_extra_rows = 1 if objvar_row is not None else 0
    if len(model._constraints) != n_extra_rows:
        return None

    def _flat(key: tuple[int, int]) -> int:
        return flat_off[key[0]] + key[1]

    tau_key: Optional[tuple[int, int]] = None
    if objvar_row is not None:
        assert model._objective is not None
        tau = model._objective.expression
        assert isinstance(tau, Variable)
        tau_key = (tau._index, 0)

    bits: list[int] = []
    fixed: list[tuple[int, float]] = []
    for v in model._variables:
        for elem in range(v.size):
            key = (v._index, elem)
            if tau_key is not None and key == tau_key:
                continue
            if not _binary_like(v, elem):
                return None
            lo = float(np.asarray(v.lb).flat[elem])
            hi = float(np.asarray(v.ub).flat[elem])
            flo, fhi = max(0.0, np.ceil(lo)), min(1.0, np.floor(hi))
            if flo > fhi:
                return None
            if flo == fhi:
                fixed.append((_flat(key), flo))
            else:
                bits.append(_flat(key))

    def _poly_terms_flat(poly: dict, scale: float, skip: Optional[tuple[int, int]] = None):
        terms = []
        for m in _mono_order(poly):
            if skip is not None and m == frozenset((skip,)):
                continue
            terms.append((scale * poly[m], tuple(_flat(k) for k in sorted(m))))
        return terms, scale * poly.get(_EMPTY, 0.0)

    squares: list[tuple[float, list, float]] = []
    if objvar_row is None:
        body = obj_body
        flat_terms, const = _poly_terms_flat(body.flat, 1.0)
        for sq in body.squares:
            iterms, iconst = _poly_terms_flat(sq.poly, 1.0)
            squares.append((sq.coef, iterms, iconst))
        tau_spec = None
    else:
        # Row a*tau + R(b) + sum c_q*E_q**2 <sense> rhs pins the objective to
        # tau*(b) = (rhs - R(b) - sum c_q E_q(b)**2) / a on its binding side.
        row_idx, a = objvar_row
        c = model._constraints[row_idx]
        body = con_bodies[row_idx]
        assert tau_key is not None
        flat_terms, const = _poly_terms_flat(body.flat, -1.0 / a, skip=tau_key)
        const += float(c.rhs) / a
        for sq in body.squares:
            iterms, iconst = _poly_terms_flat(sq.poly, 1.0)
            squares.append((-sq.coef / a, iterms, iconst))
        tau_spec = _flat(tau_key)

    return {
        "bits": bits,
        "fixed": fixed,
        "tau": tau_spec,
        "flat_terms": flat_terms,
        "flat_const": const,
        "squares": squares,
        "sense_mul": mu,
        "n_orig_flat": n_orig_flat,
    }


def _negate(term: Expression) -> Expression:
    if isinstance(term, Constant):
        return Constant(-float(term.value.reshape(())))
    return UnaryOp("neg", term)


# ---------------------------------------------------------------------------
# Incumbent seeding: warm-start mapping + primal local search
# ---------------------------------------------------------------------------


def extend_initial_point(reformed: Model, x0) -> Optional[np.ndarray]:
    """Extend a point over the ORIGINAL variables (flat, length
    ``_bml_n_orig_flat``) to a point over the reformed model's full variable
    vector by evaluating each auxiliary from its recorded definition
    (``z = prod b``, ``y = E(b)``, ``t = y**2``). Binary-valued entries are
    snapped to their nearest integer first so the aux values satisfy the
    Fortet/secant rows exactly. Returns ``None`` when the model carries no
    reformulation metadata or the point has the wrong length — the caller then
    simply does not seed (the MILP driver re-validates whatever is passed, so
    this mapping is an optimization, never a soundness lever)."""
    spec = getattr(reformed, "_bml_aux_spec", None)
    n0 = getattr(reformed, "_bml_n_orig_flat", None)
    if spec is None or n0 is None:
        return None
    x = np.asarray(x0, dtype=np.float64).ravel()
    if x.size != n0 or not np.all(np.isfinite(x)):
        return None
    x = x.copy()
    for j in getattr(reformed, "_bml_binary_flat", frozenset()):
        r = round(float(x[j]))
        if abs(x[j] - r) > 1e-6:
            return None
        x[j] = float(r)
    out: list[float] = [float(v) for v in x]
    last_y = 0.0
    for entry in spec:
        kind = entry[0]
        if kind == "z":
            v = 1.0
            for j in entry[1]:
                v *= x[j]
        elif kind == "y":
            v = entry[2]
            for coef, idxs in entry[1]:
                term = coef
                for j in idxs:
                    term *= x[j]
                v += term
            last_y = v
        else:  # "t"
            v = last_y * last_y
        out.append(float(v))
    return np.asarray(out, dtype=np.float64)


def _heuristic_value(meta: dict, xb: dict[int, float]) -> float:
    """Objective value (model sense's raw value, not min-normalized) of the
    bit assignment *xb* (flat index -> 0/1) under the recorded description."""
    val = meta["flat_const"]
    for coef, idxs in meta["flat_terms"]:
        term = coef
        for j in idxs:
            term *= xb[j]
        val += term
    for coef, iterms, iconst in meta["squares"]:
        e = iconst
        for c2, idxs in iterms:
            term = c2
            for j in idxs:
                term *= xb[j]
            e += term
        val += coef * e * e
    return float(val)


class _FlipSearch:
    """1-flip steepest-descent machinery over the recorded objective
    description, with incremental deltas: flipping bit ``j`` changes each
    multilinear part by ``(1 - 2*b_j) * (sum of its j-monomials evaluated on
    the other factors)``, and each square by ``coef*(2*E*dE + dE**2)`` — so a
    flip probe costs O(terms containing j), not O(all terms)."""

    def __init__(self, meta: dict):
        self.meta = meta
        self.bits: list[int] = meta["bits"]
        # Per bit: flat-part monomials containing it, and per-square monomials
        # containing it (square index, coefficient, remaining factors).
        self.flat_by_bit: dict[int, list] = {j: [] for j in self.bits}
        self.sq_by_bit: dict[int, list] = {j: [] for j in self.bits}
        bitset = set(self.bits)
        for coef, idxs in meta["flat_terms"]:
            for j in set(idxs) & bitset:
                others = tuple(k for k in idxs if k != j)
                self.flat_by_bit[j].append((coef, others))
        for q, (_, iterms, _) in enumerate(meta["squares"]):
            for c2, idxs in iterms:
                for j in set(idxs) & bitset:
                    others = tuple(k for k in idxs if k != j)
                    self.sq_by_bit[j].append((q, c2, others))
        self.cost = {j: 1 + len(self.flat_by_bit[j]) + len(self.sq_by_bit[j]) for j in self.bits}

    def descend(self, xb: dict[int, float], budget: list) -> float:
        """Steepest-descend *xb* in place; returns the raw objective value.
        ``budget`` is ``[flip probes, work]``, two mutable countdowns shared
        across restarts (deterministic work caps). A probe of bit ``j`` charges
        one probe and ``1 + (monomials containing j)`` work, so the work cap
        bounds the time whatever the model's density (#2487)."""
        meta = self.meta
        e_vals = []
        for _, iterms, iconst in meta["squares"]:
            e = iconst
            for c2, idxs in iterms:
                term = c2
                for j in idxs:
                    term *= xb[j]
                e += term
            e_vals.append(e)
        mu = meta["sense_mul"]
        while budget[0] > 0 and budget[1] > 0:
            best_j, best_d, best_des = None, -1e-9, None
            for j in self.bits:
                budget[0] -= 1
                budget[1] -= self.cost[j]
                f = 1.0 - 2.0 * xb[j]
                d_flat = 0.0
                for coef, others in self.flat_by_bit[j]:
                    term = coef
                    for k in others:
                        term *= xb[k]
                    d_flat += f * term
                des: dict[int, float] = {}
                d_val = d_flat
                for q, c2, others in self.sq_by_bit[j]:
                    term = c2
                    for k in others:
                        term *= xb[k]
                    des[q] = des.get(q, 0.0) + f * term
                for q, de in des.items():
                    d_val += meta["squares"][q][0] * (2.0 * e_vals[q] * de + de * de)
                if mu * d_val < best_d:
                    best_j, best_d, best_des = j, mu * d_val, des
            if best_j is None:
                break
            xb[best_j] = 1.0 - xb[best_j]
            for q, de in (best_des or {}).items():
                e_vals[q] += de
        # Exact value of the terminal point (the incremental E_q caches only
        # steer the descent; the reported value is recomputed from scratch).
        return _heuristic_value(meta, xb)

    def run(self, restarts: int, max_flip_probes: int, seed: int, max_work: int = 0):
        import random

        rng = random.Random(seed)
        mu = self.meta["sense_mul"]
        starts: list[dict[int, float]] = [
            {j: 0.0 for j in self.bits},
            {j: 1.0 for j in self.bits},
        ]
        while len(starts) < restarts:
            starts.append({j: float(rng.getrandbits(1)) for j in self.bits})
        budget = [max_flip_probes, max_work if max_work > 0 else sys.maxsize]
        best_val, best_bits = None, None
        for xb in starts:
            if budget[0] <= 0 or budget[1] <= 0:
                break
            for jf, vf in self.meta["fixed"]:
                xb[jf] = vf
            v = self.descend(xb, budget)
            if best_val is None or mu * v < mu * best_val:
                best_val, best_bits = v, dict(xb)
        return best_val, best_bits


# Work cap of the flip search, in monomial visits (#2487). The probe cap alone
# let a probe's cost grow with the model's density: once the row cap was raised,
# the search ran 53 s on ising2_5-300_5555 and 76 s on autocorr_bern45-45 under a
# 30 s time limit (it reads no clock). Measured over the 188 binary-polynomial
# MINLPLib instances the pass fires on: every instance it fired on before the cap
# was raised uses at most 19.2M (chimera_mgw-c8-507-onc8-01), so their searches
# are unchanged; the rest stop after a few seconds (~3-6M visits/s).
_HEURISTIC_MAX_WORK = 20_000_000


def heuristic_incumbent(
    reformed: Model,
    *,
    restarts: int = 512,
    max_flip_probes: int = 2_000_000,
    seed: int = 0,
    max_work: int = _HEURISTIC_MAX_WORK,
) -> Optional[np.ndarray]:
    """Deterministic 1-flip steepest-descent local search over the binary
    variables of a reformed model whose recorded structure proves EVERY bit
    assignment feasible (no constraints beyond the objvar defining row; all
    non-objvar variables binary-valued). Returns the best point found,
    extended over the reformed variable vector, or ``None`` when the class
    argument does not apply. Purely a primal seed: the MILP driver re-validates
    it, and a better incumbent only prunes — it never changes the certified
    optimum. Fixed ``seed``/``restarts``/``max_flip_probes``/``max_work`` keep
    the search deterministic unconditionally — this routine reads no clock, so it does not
    depend on ``solve(deterministic=...)``, whose default is ``False``."""
    meta = getattr(reformed, "_bml_heuristic", None)
    if not meta:
        return None
    bits: list[int] = meta["bits"]
    if not bits or len(bits) > 1024:
        return None
    best_val, best_bits = _FlipSearch(meta).run(restarts, max_flip_probes, seed, max_work)
    if best_bits is None:
        return None
    x0 = np.zeros(meta["n_orig_flat"], dtype=np.float64)
    for j, v in best_bits.items():
        x0[j] = v
    if meta["tau"] is not None:
        x0[meta["tau"]] = _heuristic_value(meta, best_bits)
    return extend_initial_point(reformed, x0)
