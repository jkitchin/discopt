"""Undercover: fix a cover of the nonlinear variables, solve the remaining MIP (#2441 item 2).

The idea is SCIP's ``heur_undercover.c`` (Berthold and Gleixner, "Undercover: a
primal MINLP heuristic exploring a largest sub-MIP", Math. Program. 144, 2014):

1. **Cover.** Choose a smallest set of variables whose fixing makes every
   constraint and the objective affine in the remaining ones. It is the solution
   of a covering MIP built from the expression DAG (:func:`cover_requirements`,
   :func:`compute_cover`).
2. **Fix.** Fix the cover to the values of a reference point (a relaxation
   solution, integers rounded; then the incumbent, if there is one), one column at
   a time with bound propagation in between (:func:`fix_and_propagate`).
3. **Sub-MIP.** With the cover fixed, every row is affine in the free columns, so
   the remaining problem IS its linearisation at the fixed point: an exact MILP,
   solved on discopt's Rust MILP engine (:func:`discopt.solvers.milp_simplex.solve_milp`).
4. **Post-NLP.** The sub-MIP's integer assignment seeds a sub-NLP with those
   integers fixed and every continuous column free again, as SCIP's ``postnlp``.

This is an independent implementation of the published method; no SCIP source was
translated. SCIP Optimization Suite 10.0.2 is Copyright (c) 2002-2026 Zuse Institute
Berlin, Apache License 2.0; see ``THIRD_PARTY_NOTICES.md``.

Differences from SCIP: the cover is read from discopt's expression
DAG rather than from SCIP's constraint handlers (so a product of two
variable-bearing sums is covered by fixing either whole factor, a sufficient
condition that can be larger than SCIP's term-by-term cover); a refuted
fixing value is replaced by the next of a short list (the other rounding, the
box bounds) rather than by SCIP's multi-level backtracking; the propagation is
discopt's node FBBT. A column that a short linear equality defines is substituted
into the rows before the cover is read (:func:`defined_columns`,
:func:`substituted_model`), as SCIP's presolve aggregation of a free column would
leave the rows; a continuous cover column fixed to a box stays free
inside it in the sub-MIP (``DISCOPT_UNDERCOVER_SUBSTITUTE``, #2492).

Soundness: nothing here is trusted. A point leaves only through the caller's
``verify_point``. The sub-MIP's rows are exact only if the cover is a valid cover;
:func:`cover_is_valid` re-checks that on the DAG, and every point is re-evaluated
on the original model anyway.
"""

from __future__ import annotations

import itertools
import math
import os
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

from discopt._heuristic_ledger import attributed
from discopt._relax.sparsity import _variable_indices_iterative
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    CustomCall,
    Expression,
    FunctionCall,
    IndexExpression,
    MatMulExpression,
    Model,
    Parameter,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
)

#: A covering requirement: at least one of these column sets must be fixed
#: entirely. A one-set clause means "fix every column of this set".
Clause = tuple[frozenset[int], ...]


def _expression_requirements(expr: Expression, model: Model, out: list[Clause]) -> None:
    """Append the clauses that make ``expr`` affine once they hold.

    The rules (each sufficient; together the walk over-approximates, which only
    makes the cover larger, never invalid):

    * ``+``, ``-``, negation, summation, indexing, a product or quotient with a
      variable-free factor: affine, no clause; both operands are walked.
    * a product of two variable-bearing factors: fix one factor entirely
      (``(vars(L),) or (vars(R),)``), and walk both, since the other must itself
      be affine (a fixed factor satisfies its own clauses trivially).
    * a quotient with a variable-bearing divisor: fix the divisor, walk the
      numerator.
    * a power with a variable base or exponent, any intrinsic, any other unary
      operator, a custom call: fix every variable in it.

    Raises ``TypeError`` on an expression type it does not know rather than
    calling it affine.
    """
    stack: list = [expr]
    while stack:
        e = stack.pop()
        if isinstance(e, (Variable, Constant, Parameter)):
            continue
        if isinstance(e, IndexExpression):
            if not isinstance(e.base, Variable):
                stack.append(e.base)
            continue
        if isinstance(e, BinaryOp):
            op = e.op
            if op in ("+", "-"):
                stack.append(e.left)
                stack.append(e.right)
                continue
            lv = frozenset(_variable_indices_iterative(e.left, model))
            rv = frozenset(_variable_indices_iterative(e.right, model))
            if op == "*":
                if lv and rv:
                    out.append((lv, rv))
                stack.append(e.left)
                stack.append(e.right)
                continue
            if op == "/":
                if rv:
                    out.append((rv,))
                stack.append(e.left)
                continue
            if lv | rv:
                out.append((lv | rv,))
            continue
        if isinstance(e, UnaryOp):
            if e.op == "neg":
                stack.append(e.operand)
            else:
                uv = frozenset(_variable_indices_iterative(e.operand, model))
                if uv:
                    out.append((uv,))
            continue
        if isinstance(e, (FunctionCall, CustomCall)):
            v: frozenset[int] = frozenset()
            for arg in e.args:
                v = v | frozenset(_variable_indices_iterative(arg, model))
            if v:
                out.append((v,))
            continue
        if isinstance(e, MatMulExpression):
            lv = frozenset(_variable_indices_iterative(e.left, model))
            rv = frozenset(_variable_indices_iterative(e.right, model))
            if lv and rv:
                out.append((lv, rv))
            stack.append(e.left)
            stack.append(e.right)
            continue
        if isinstance(e, SumExpression):
            stack.append(e.operand)
            continue
        if isinstance(e, SumOverExpression):
            stack.extend(e.terms)
            continue
        raise TypeError(
            f"undercover: unhandled expression type {type(e).__name__}; refusing to call it affine"
        )


#: A definition with more right-hand-side columns than this is not used: substituting
#: it into a square makes ``O(k^2)`` monomials, and the class it serves (a column that
#: is a short linear combination of others, as in a rotated cone written with
#: ``y = (s - b) / 2``, ``z = (s + b) / 2``) needs a handful.
_MAX_DEFINITION_TERMS = 8


def undercover_fast_cover_enabled() -> bool:
    """``DISCOPT_UNDERCOVER_FAST_COVER`` (#2770), read at call time. Default ON:
    graduated default ON 2026-12-22 on its section 5 panel
    (``performance-plan.md`` section 192.14; row in ``docs/dev/flag-retirement-audit.md``);
    ``=0`` opts out.

    ON, two changes to the covering MIP, both for the time it takes:

    * **Compact rows** (:func:`compute_cover`). A clause whose every set is one column
      (a bilinear ``x_i x_j``: fix i or fix j) is one row ``sum_j y_j >= 1`` instead
      of one continuous ``z`` and one row per set. The feasible covers and the LP's
      projection onto ``y`` are the same; ties can break differently (7 of 117 covers
      on the in-repo corpus plus #2492's 33 differ in their columns, none in size).
      sjup2's MIP shrinks from 129,960 x 87,368 to 43,320 x 728 and from 4.7 s to
      3.1 s; 117 covers take 4.8 s instead of 8.2 s in all.
    * **One cover per model** (:func:`cached_cover`). A later call on the same model,
      rows and fixed columns reuses a cover the MIP proved optimal, re-checked with
      :func:`cover_is_valid` (a stale entry raises). Three solves of sjup2's MIP
      returned the same 360 columns, so the reused cover is the one a new solve gives.

    Measured (``performance-plan.md`` section 192.14): sjup2 at ``time_limit=30``, ON
    with ``DISCOPT_HEUR_FIRST_UC_LP_RERUN``: LP-only undercover finds the point inside
    its first ~4.8 s cap in 2 of 3 runs, against 0 of 9 with the full MIP (3.4-3.8 s
    of that cap went to the MIP).
    """
    from discopt._lp_dive import strict_flag

    return strict_flag("DISCOPT_UNDERCOVER_FAST_COVER")


#: ``model -> {(substitute, cost bytes, clause digest): Cover}``
#: (:func:`undercover_fast_cover_enabled`). Weak: a cover dies with its model.
_COVER_CACHE: "weakref.WeakKeyDictionary[Any, dict[tuple, Cover]]" = weakref.WeakKeyDictionary()


def cached_cover(
    model: Any,
    clauses: list[Clause],
    n: int,
    *,
    free_cost: np.ndarray,
    substitute: bool,
    time_limit: Optional[float],
) -> tuple[Optional[Cover], bool]:
    """:func:`compute_cover`, kept per model under
    :func:`undercover_fast_cover_enabled`: ``(cover, reused)``. The key is the
    model, whether its rows were substituted, the cost vector (which columns the box
    fixes) and the clauses themselves (not a hash of them, so two clause lists never
    share an entry); a hit is still re-checked with :func:`cover_is_valid` and raises
    if it is not a cover."""
    if not undercover_fast_cover_enabled():
        return compute_cover(clauses, n, free_cost=free_cost, time_limit=time_limit), False
    key = (
        substitute,
        np.asarray(free_cost, dtype=np.float64).tobytes(),
        tuple(map(tuple, clauses)),
    )
    per_model = _COVER_CACHE.setdefault(model, {})
    hit = per_model.get(key)
    if hit is not None:
        if not cover_is_valid(clauses, set(hit.columns)):
            raise RuntimeError("undercover: a cached cover does not cover this call's clauses")
        return hit, True
    cov = compute_cover(clauses, n, free_cost=free_cost, time_limit=time_limit)
    if cov is not None and (cov.status == "trivial" or cov.status.endswith("OPTIMAL")):
        per_model[key] = cov
    return cov, False


def undercover_substitute_enabled() -> bool:
    """``DISCOPT_UNDERCOVER_SUBSTITUTE`` (#2492), read at call time. Default ON
    (graduated on its section 5 panel, below); ``=0`` opts out.

    Two changes, both for a cover column that a linear equality defines:

    * **Cover on the substituted rows** (:func:`defined_columns`,
      :func:`cover_requirements`). A column ``v`` with ``v = sum a_w w + c`` on a
      linear equality row is replaced by that combination in every quadratic row it
      enters, and the clauses come from the expanded monomials (``x_i^2``: fix ``i``;
      ``x_i x_j``: fix ``i`` or ``j``). nd_netgen writes each rotated cone
      ``a f^2 <= s b`` as ``a f^2 + y^2 - z^2 <= 0`` with ``y = (s - b)/2``,
      ``z = (s + b)/2``: the row as written needs ``{f, y, z}``, whose fixing pins
      ``b = z - y`` at a fractional value, and every LP-reference fixing was refuted;
      substituted it is ``a f^2 - s b`` and needs ``{f}`` and one of ``{s}, {b}``.
    * **Boxed cover columns stay free in the sub-MIP** (:func:`solve_sub_mip`'s
      ``free_boxed``). :func:`fix_and_propagate_batched` fixes a continuous column to
      a box of relative width ``1e-7`` around its reference, and FBBT accepts the box
      when some point in it is feasible; the sub-MIP then evaluated the reference
      itself, which on nd_netgen violated a cone by 0.004 at the box corner and a flow
      balance by the LP's own 2.1e-6. Free inside its box, such a column lets the
      sub-MIP move within the box. The sub-MIP's linearization is then not exact in
      those columns (the error is the row's curvature times the box width squared);
      the caller's ``verify_point`` still decides.

    Measured before building (hand-rewritten rows, then both changes): standalone
    undercover with the LP reference found a verified point on all three nd_netgen
    instances of #2492 (5-7 s); without them, on none. Both changes apply only when
    some column is defined; otherwise undercover runs exactly as with ``=0``.

    Panel (``flag_onoff_corpus_panel.py --time-limit 30``, in-repo corpus plus the 33
    #2492 instances, 107 rows): certified 60 -> 60, no bound where OFF had none,
    points 83 -> 86 (+ the three nd_netgen instances), both-certified wall geometric
    ratio ON/OFF 0.988. That panel ran ``free_boxed`` on every model; 10 of its 107
    instances have a defined column, and on those ten (the ones the flag now touches)
    it lost nothing. The panel's absolute 1e-5 check flags two nd_netgen
    incumbents: their cone rows hold terms of 1e13-1e18 that cancel, so a double
    point misses an absolute 1e-5 by rounding alone. ``verify_point`` (row-scaled)
    accepts them, and SCIP's own points on the same two instances fail the absolute
    check too (1 and 45 rows); see ``docs/dev/flag-retirement-audit.md``.
    """
    return os.environ.get("DISCOPT_UNDERCOVER_SUBSTITUTE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _row_polynomial(expr: Expression, model: Model):
    from discopt._relax.milp_relaxation import _expr_to_polynomial
    from discopt._relax.term_classifier import distribute_products

    return _expr_to_polynomial(distribute_products(expr), model)


#: ``v -> ({w: a_w}, c, k)``: on every point of the model, ``x_v = sum a_w x_w + c``,
#: by its row ``k`` (an index into ``model._constraints``).
Definitions = dict[int, tuple[dict[int, float], float, int]]


def defined_columns(model: Model, nonlinear: set[int]) -> Definitions:
    """Columns of ``nonlinear`` that a linear equality row of ``model`` defines.

    Each equality row whose body is affine defines at most one column ``v`` (the
    lowest-index column of the row that is in ``nonlinear``, has no finite declared
    bound and has a nonzero coefficient), as ``v = -(sum_{w != v} a_w x_w + c) / a_v``.
    Only a free column is defined, as in SCIP's aggregation of a free variable: it has
    no bound for the substitution to carry, and a bounded column (a flow in a demand
    row) would turn a short square into a dense one. Chains are refused:
    a definition's right-hand side holds no defined column, and a column on some
    right-hand side is not defined later. A row with more than
    :data:`_MAX_DEFINITION_TERMS` other columns defines nothing.
    """
    defs: Definitions = {}
    on_rhs: set[int] = set()
    lo = np.concatenate([np.asarray(v.lb, dtype=np.float64).ravel() for v in model._variables])
    hi = np.concatenate([np.asarray(v.ub, dtype=np.float64).ravel() for v in model._variables])
    unbounded = (lo <= -1e20) & (hi >= 1e20)
    for k, c in enumerate(model._constraints):
        if type(c) is not Constraint or c.sense != "==":
            continue
        cols = set(_variable_indices_iterative(c.body, model))
        if not cols & nonlinear or len(cols) > _MAX_DEFINITION_TERMS + 1:
            continue
        if cols & defs.keys():
            continue
        poly = _row_polynomial(c.body, model)
        if poly is None:
            continue
        const, terms = poly
        parts: dict[int, list[float]] = {}
        affine = True
        for coef, mono in terms:
            if len(mono) == 0:
                const += float(coef)
            elif len(mono) == 1:
                parts.setdefault(int(mono[0]), []).append(float(coef))
            else:
                affine = False
                break
        if not affine:
            continue
        lin = {j: math.fsum(v) for j, v in parts.items()}
        lin = {j: a for j, a in lin.items() if a != 0.0}
        pick = [j for j in sorted(lin) if j in nonlinear and unbounded[j] and j not in on_rhs]
        if not pick:
            continue
        v = pick[0]
        av = lin[v]
        rhs = {w: -a / av for w, a in lin.items() if w != v}
        defs[v] = (rhs, -float(const) / av, k)
        on_rhs |= rhs.keys()
    return defs


def _flat_columns(model: Model) -> list[Expression]:
    """The expression of each flat column, in flat order."""
    out: list[Expression] = []
    for v in model._variables:
        if v.size == 1 and v.shape in ((), (1,)):
            out.append(v if v.shape == () else v[0])
            continue
        for k in range(v.size):
            out.append(v[tuple(int(i) for i in np.unravel_index(k, v.shape))])
    return out


def substituted_model(model: Model, defs: Definitions) -> tuple[Model, int]:
    """A copy of ``model`` whose rows holding a defined column are rewritten with the
    definitions substituted and expanded; ``(copy, rows rewritten)``.

    A row is rewritten only when its body is a polynomial of degree <= 2 (degree is
    kept by an affine substitution); the defining rows themselves are kept, so the
    copy has the same feasible set and every rewritten row equals the original on it.
    Each expanded coefficient is summed with ``fsum`` and dropped only when exactly
    zero. The objective is not rewritten.
    """
    import dataclasses

    sub = model.clone()
    X = _flat_columns(sub)
    def_rows = {k for (_rhs, _c, k) in defs.values()}
    rewritten = 0
    for k, c in enumerate(sub._constraints):
        if k in def_rows or type(c) is not Constraint:
            continue
        if not set(_variable_indices_iterative(c.body, sub)) & defs.keys():
            continue
        poly = _row_polynomial(c.body, sub)
        if poly is None:
            continue
        const, terms = poly
        if any(len(mono) > 2 for _coef, mono in terms):
            continue
        acc: dict[tuple[int, ...], list[float]] = {(): [float(const)]}
        for coef, mono in terms:
            factors: list[list[tuple[Optional[int], float]]] = []
            for j in mono:
                j = int(j)
                if j in defs:
                    rhs, c0, _k = defs[j]
                    f: list[tuple[Optional[int], float]] = list(rhs.items())
                    if c0 != 0.0:
                        f.append((None, c0))
                    factors.append(f)
                else:
                    factors.append([(j, 1.0)])
            for combo in itertools.product(*factors):
                key = tuple(sorted(w for w, _ in combo if w is not None))
                val = float(coef)
                for _, a in combo:
                    val *= a
                acc.setdefault(key, []).append(val)
        body: Expression = Constant(0.0)
        for key, vals in acc.items():
            coef = math.fsum(vals)
            if coef == 0.0:
                continue
            if len(key) == 0:
                term: Expression = Constant(coef)
            elif len(key) == 1:
                term = coef * X[key[0]]
            elif key[0] == key[1]:
                term = coef * X[key[0]] ** 2
            else:
                term = coef * X[key[0]] * X[key[1]]
            body = body + term
        sub._constraints[k] = dataclasses.replace(c, body=body)
        rewritten += 1
    return sub, rewritten


def cover_requirements(model: Model) -> list[Clause]:
    """Every clause the objective and the algebraic rows impose, deduplicated.

    Raises ``ValueError`` on a non-algebraic row (a disjunction, an indicator, a
    logical constraint): a sub-MIP built from the algebraic rows alone could
    violate it.
    """
    out: list[Clause] = []
    if model._objective is not None:
        _expression_requirements(model._objective.expression, model, out)
    for c in model._constraints:
        if type(c) is not Constraint:
            raise ValueError(f"undercover: non-algebraic constraint {type(c).__name__}")
        _expression_requirements(c.body, model, out)
    seen: set[Clause] = set()
    uniq: list[Clause] = []
    for cl in out:
        key = tuple(sorted(cl, key=lambda s: sorted(s)))
        if key not in seen:
            seen.add(key)
            uniq.append(cl)
    return uniq


def cover_is_valid(clauses: list[Clause], cover: set[int]) -> bool:
    """Every clause has a set entirely inside ``cover``."""
    return all(any(s <= cover for s in cl) for cl in clauses)


@dataclass
class Cover:
    """A cover and how it was found."""

    columns: frozenset[int]
    #: Number of columns that enter some clause (the cover is chosen among them).
    candidates: int
    #: The covering MIP's status (``"trivial"`` when no clause needs a choice).
    status: str
    clauses: list[Clause] = field(default_factory=list)


class CoverTimeLimit(Exception):
    """:func:`compute_cover`'s MILP stopped at its time limit with no cover yet."""


def compute_cover(
    clauses: list[Clause],
    n: int,
    *,
    free_cost: Optional[np.ndarray] = None,
    time_limit: Optional[float] = None,
) -> Optional[Cover]:
    """The smallest cover: a binary ``y_j`` per candidate column, minimise
    ``sum cost_j y_j`` subject to each clause having one set with every ``y = 1``.

    A clause with several sets gets one continuous ``z_t <= y_j`` (all ``j`` in set
    ``t``) per set and ``sum_t z_t >= 1``; with ``y`` binary, ``z_t > 0`` only when
    its whole set is fixed, so a feasible ``y`` is a cover. One-set clauses fix
    their columns outright and enter no row. ``free_cost`` (default 1 per column)
    lets a caller make an already-fixed column (``lb == ub``) cost nothing. Solved on
    the Rust MILP engine. ``None`` when that solve finds no feasible cover (it
    always exists: fixing everything is one), which is reported, not hidden.
    Raises :class:`CoverTimeLimit` when the solve stopped at ``time_limit`` before
    it had a cover: that is a heuristic out of time, not one that does not apply
    (#2770).
    """
    from discopt.solvers import SolveStatus
    from discopt.solvers.milp_simplex import solve_milp

    compact = undercover_fast_cover_enabled()

    forced: set[int] = set()
    choice: list[Clause] = []
    for cl in clauses:
        if len(cl) == 1:
            forced |= cl[0]
        else:
            choice.append(cl)
    # A clause already satisfied by the forced columns needs no choice.
    choice = [cl for cl in choice if not any(s <= forced for s in cl)]
    cand = sorted({j for cl in clauses for s in cl for j in s})
    if not choice:
        return Cover(frozenset(forced), len(cand), "trivial", clauses)
    cols = sorted({j for cl in choice for s in cl for j in s} - forced)
    pos = {j: k for k, j in enumerate(cols)}
    ny = len(cols)
    cost = np.ones(n) if free_cost is None else np.asarray(free_cost, dtype=np.float64)
    c_y = np.array([cost[j] for j in cols], dtype=np.float64)
    # z variables follow the y block.
    rows_r: list[int] = []
    rows_c: list[int] = []
    rows_v: list[float] = []
    b: list[float] = []
    nz = 0
    r = 0
    for cl in choice:
        # A clause whose every set is one column once the forced ones are out (a
        # bilinear ``x_i x_j``: fix i or fix j) is ``sum_j y_j >= 1``: the z block
        # below is that row lifted, with the same feasible y and the same LP
        # projection onto y, and one z and one row per set more. On sjup2's 43,320
        # such clauses it built 129,960 rows over 87,368 columns instead of 43,320
        # over 728, and solved in 3.1 s instead of 4.7 s (#2770). Under
        # ``DISCOPT_UNDERCOVER_FAST_COVER`` (:func:`undercover_fast_cover_enabled`).
        singles = [s - forced for s in cl]
        if compact and all(len(t) == 1 for t in singles):
            for j in sorted(set().union(*singles)):
                rows_r.append(r)
                rows_c.append(pos[j])
                rows_v.append(-1.0)
            b.append(-1.0)
            r += 1
            continue
        zs = []
        for s in cl:
            rest = [j for j in s if j not in forced]
            zcol = ny + nz
            nz += 1
            zs.append(zcol)
            for j in rest:  # z - y_j <= 0
                rows_r += [r, r]
                rows_c += [zcol, pos[j]]
                rows_v += [1.0, -1.0]
                b.append(0.0)
                r += 1
        for zcol in zs:  # -sum z <= -1
            rows_r.append(r)
            rows_c.append(zcol)
            rows_v.append(-1.0)
        b.append(-1.0)
        r += 1
    ntot = ny + nz
    A = sp.csr_matrix((rows_v, (rows_r, rows_c)), shape=(r, ntot))
    c = np.concatenate([c_y, np.zeros(nz)])
    integrality = np.concatenate([np.ones(ny, dtype=np.int64), np.zeros(nz, dtype=np.int64)])
    bounds = [(0.0, 1.0)] * ntot
    res = solve_milp(
        c,
        A_ub=A,
        b_ub=np.asarray(b, dtype=np.float64),
        bounds=bounds,
        integrality=integrality,
        time_limit=time_limit,
    )
    x = getattr(res, "x", None)
    if x is None:
        # The Rust engine reports any budget stop as ``ITERATION_LIMIT``; this solve
        # sets no node limit, so its only budget is ``time_limit``.
        if getattr(res, "status", None) in (SolveStatus.TIME_LIMIT, SolveStatus.ITERATION_LIMIT):
            raise CoverTimeLimit(f"the covering MIP stopped at its time limit ({time_limit} s)")
        return None
    y = np.asarray(x, dtype=np.float64)[:ny]
    chosen = {cols[k] for k in range(ny) if y[k] > 0.5}
    cover = frozenset(forced | chosen)
    if not cover_is_valid(clauses, set(cover)):
        # The engine's point violates its own rows: refuse loudly rather than
        # build a sub-MIP whose rows are not exact.
        raise RuntimeError("undercover: the covering MIP returned a non-cover")
    return Cover(cover, len(cand), str(getattr(res, "status", "")), clauses)


@dataclass
class Fixing:
    """The cover's values after fix-and-propagate, and the propagated box."""

    x: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    #: Cover columns whose first-choice value propagation refuted (another was used).
    changed: int
    #: FBBT calls run.
    propagations: int
    #: Whether propagation ran (``False``: no usable Rust repr, fixed without it).
    propagated: bool = True


def _value_choices(v: float, lo: float, hi: float, integer: bool) -> list[float]:
    """The values to try for one cover column, first choice first: the reference
    value clipped into the current box (rounded, for an integer), then the other
    rounding, then the box's bounds. Duplicates and values outside the box drop."""
    if integer:
        # An open side stays infinite (math.ceil(-inf) raises OverflowError; an
        # unbounded integer cover column reached it on wager).
        lo = float(math.ceil(lo - 1e-9)) if math.isfinite(lo) else lo
        hi = float(math.floor(hi + 1e-9)) if math.isfinite(hi) else hi
        c = min(max(v, lo), hi)
        first = float(np.round(c))
        if not math.isfinite(c):
            other = first  # dropped below with ``first``
        else:
            other = float(math.floor(c) if first > c else math.ceil(c))
        raw = [first, other, float(lo), float(hi)]
    else:
        raw = [float(min(max(v, lo), hi)), float(lo), float(hi)]
    out: list[float] = []
    for r in raw:
        if math.isfinite(r) and lo - 1e-12 <= r <= hi + 1e-12 and r not in out:
            out.append(r)
    return out


class _BoxPropagator:
    """Interval FBBT over a caller's box on discopt's Rust FBBT (``fbbt_until``).

    One ``ModelRepr`` holds the committed box; :meth:`trial` runs FBBT with one
    more column fixed and commits the result when it is not empty. The repr only
    tightens (``tighten_var_bounds`` intersects), so a refuted trial is undone by
    rebuilding it at the committed box; refutations are rare, so that is cheap.
    ``usable`` is ``False`` when the model has no Rust repr or the repr's columns
    are not the flat columns (array blocks): the caller then fixes without
    propagation, which is sound, only weaker (every point is verified anyway).
    """

    def __init__(self, model: Model, lb: np.ndarray, ub: np.ndarray, is_int: np.ndarray):
        from discopt._relax.problem_classifier import MODEL_TO_REPR_DECLINES
        from discopt._rust import model_to_repr

        self.model = model
        self.is_int = is_int
        self.lb = np.asarray(lb, dtype=np.float64).copy()
        self.ub = np.asarray(ub, dtype=np.float64).copy()
        self.calls = 0
        self.timed_out = False
        self.usable = all(int(v.size) == 1 for v in model._variables) and len(
            model._variables
        ) == len(self.lb)
        self._make = model_to_repr
        self._declines = MODEL_TO_REPR_DECLINES
        self.rep: Any = self._build(self.lb, self.ub) if self.usable else None
        if self.rep is None:
            self.usable = False

    def _build(self, lb: np.ndarray, ub: np.ndarray):
        try:
            rep = self._make(self.model, getattr(self.model, "_builder", None))
        except self._declines:
            return None
        if int(rep.n_var_blocks) != len(lb):
            return None
        for j in range(len(lb)):
            rep.tighten_var_bounds(j, [float(lb[j])], [float(ub[j])])
        return rep

    def _run(self, deadline: Optional[float]) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """FBBT from the repr's box; ``None`` when it proves the box empty."""
        from discopt.solvers._root_presolve import fbbt_budget_ms

        ms = fbbt_budget_ms(deadline)
        self.calls += 1
        fl, fu = self.rep.fbbt(max_iter=20, tol=1e-9, time_limit_ms=ms)
        tl = np.asarray(fl, dtype=np.float64).ravel()
        tu = np.asarray(fu, dtype=np.float64).ravel()
        if tl.shape != self.lb.shape:
            raise RuntimeError("undercover: FBBT returned a box of the wrong length")
        tl = np.maximum(tl, self.lb)
        tu = np.minimum(tu, self.ub)
        tl[self.is_int] = np.ceil(tl[self.is_int] - 1e-9)
        tu[self.is_int] = np.floor(tu[self.is_int] + 1e-9)
        if np.any(tl > tu + 1e-9) or np.any(np.isnan(tl)) or np.any(np.isnan(tu)):
            return None
        return np.minimum(tl, tu), tu

    def start(self, deadline: Optional[float]) -> bool:
        """Propagate the initial box; ``False`` when FBBT refutes it."""
        if not self.usable:
            return True
        out = self._run(deadline)
        if out is None:
            return False
        self._commit(*out)
        return True

    def _commit(self, lb: np.ndarray, ub: np.ndarray) -> None:
        """Make ``[lb, ub]`` the committed box. The repr already holds the previous
        committed box (and a trial's fixing), and ``tighten_var_bounds`` only
        intersects, so only the columns FBBT moved are written: the cost of a
        commit is what propagation changed, not the number of columns."""
        moved = np.flatnonzero((lb != self.lb) | (ub != self.ub))
        self.lb, self.ub = lb, ub
        for j in moved:
            self.rep.tighten_var_bounds(int(j), [float(lb[j])], [float(ub[j])])

    def trial(self, j: int, val: float, deadline: Optional[float]) -> bool:
        """Fix column ``j`` at ``val``; commit and return ``True`` unless refuted."""
        return self.trial_bounds(j, val, val, deadline)

    def trial_bounds(self, j: int, lo: float, hi: float, deadline: Optional[float]) -> bool:
        """Intersect column ``j``'s box with ``[lo, hi]`` and propagate; commit and
        return ``True`` unless refuted (the committed box is then unchanged). NLP
        diving (#2441 item 4) tightens one bound per step through this; a fixing is
        ``lo == hi``."""
        new_lo = max(float(self.lb[j]), float(lo))
        new_hi = min(float(self.ub[j]), float(hi))
        if not self.usable:
            if new_lo > new_hi + 1e-9:
                return False
            self.lb[j], self.ub[j] = new_lo, new_hi
            return True
        self.rep.tighten_var_bounds(j, [new_lo], [new_hi])
        lo_box, hi_box = self.lb.copy(), self.ub.copy()
        self.lb[j], self.ub[j] = new_lo, new_hi
        out = self._run(deadline) if new_lo <= new_hi + 1e-9 else None
        if out is None:
            self.reset(lo_box, hi_box)
            return False
        self._commit(*out)
        return True

    def reset(self, lb: np.ndarray, ub: np.ndarray) -> None:
        """Make ``[lb, ub]`` the committed box without propagating it (a box this
        propagator committed before: a refuted trial's, or a dive's backtrack
        target). The repr only intersects, so it is rebuilt at the box."""
        self.lb = np.asarray(lb, dtype=np.float64).copy()
        self.ub = np.asarray(ub, dtype=np.float64).copy()
        if not self.usable:
            return
        self.rep = self._build(self.lb, self.ub)
        if self.rep is None:  # the repr built once; a rebuild that declines is a defect
            raise RuntimeError("undercover: model_to_repr declined on a rebuild")


class _SeedBoxPropagator:
    """:class:`_BoxPropagator`'s interface without a private repr (#2492), for undercover.

    The committed box is ``(lb, ub)``; :meth:`trial` runs FBBT with one more
    column fixed and commits the result when it is not empty. Propagation is
    ``PyModelRepr.fbbt_from`` on the model's shared read-only repr
    (:func:`discopt._repr_cache.readonly_model_repr`), seeded with the box, so a
    refuted trial is undone by restoring two arrays. Until #2492 each propagator
    built its own repr, wrote the box into it and rebuilt it on every undo: about
    1 s per build on the large pooling models, paid again per refuted fixing.
    ``fbbt_from`` is the same Rust propagation as ``fbbt`` on a repr tightened to
    the box, and the seed follows ``tighten_var_bounds``' rule, so undercover's
    fixings are bit-identical to :class:`_BoxPropagator`'s on the in-repo corpus.

    NLP diving and consensus multistart keep :class:`_BoxPropagator`: they write
    each box into the model's own bounds (``_write_box``), and that class's undo
    rebuilds its repr from those, so its seed after a backtrack is the last box
    written rather than the box backtracked to. Moving them here changes their
    results (ex1226's dive finds a point it misses today) and needs its own
    measurement; it is not part of this change.

    ``usable`` is ``False`` when the model has no Rust repr or the repr's columns
    are not the flat columns (array blocks): the caller then fixes without
    propagation, which is sound, only weaker (every point is verified anyway).
    """

    def __init__(self, model: Model, lb: np.ndarray, ub: np.ndarray, is_int: np.ndarray):
        from discopt._relax.problem_classifier import MODEL_TO_REPR_DECLINES
        from discopt._repr_cache import readonly_model_repr

        self.model = model
        self.is_int = is_int
        self.lb = np.asarray(lb, dtype=np.float64).copy()
        self.ub = np.asarray(ub, dtype=np.float64).copy()
        self.calls = 0
        self.timed_out = False
        self.usable = all(int(v.size) == 1 for v in model._variables) and len(
            model._variables
        ) == len(self.lb)
        self.rep: Any = None
        if self.usable:
            try:
                rep = readonly_model_repr(model)
            except MODEL_TO_REPR_DECLINES:
                rep = None
            if rep is not None and int(rep.n_var_blocks) == len(self.lb):
                self.rep = rep
        if self.rep is None:
            self.usable = False
            return
        # The seed FBBT starts from: what a private repr tightened with
        # ``tighten_var_bounds`` would hold. That call intersects with the repr's
        # declared bounds and ignores a move of at most 1e-12, so the seed is kept
        # by the same rule; with it every propagation is bit-identical to the
        # private-repr propagator this replaced (#2492, in-repo corpus).
        n = len(self.lb)
        self._decl_lo = np.array([float(np.min(self.rep.var_lb(j))) for j in range(n)])
        self._decl_hi = np.array([float(np.max(self.rep.var_ub(j))) for j in range(n)])
        self._seed_lo = self._decl_lo.copy()
        self._seed_hi = self._decl_hi.copy()
        self._tighten_seed(np.arange(n), self.lb, self.ub)

    def _tighten_seed(self, idx: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
        """``tighten_var_bounds`` on the seed: columns ``idx`` to ``[lo, hi]`` (aligned
        with ``idx``)."""
        cur_lo, cur_hi = self._seed_lo[idx], self._seed_hi[idx]
        self._seed_lo[idx] = np.where(lo > cur_lo + 1e-12, lo, cur_lo)
        self._seed_hi[idx] = np.where(hi < cur_hi - 1e-12, hi, cur_hi)

    def _run(self, deadline: Optional[float]) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """FBBT from the committed box; ``None`` when it proves the box empty."""
        from discopt.solvers._root_presolve import fbbt_budget_ms

        ms = fbbt_budget_ms(deadline)
        self.calls += 1
        fl, fu = self.rep.fbbt_from(self._seed_lo, self._seed_hi, 20, 1e-9, ms)
        tl = np.asarray(fl, dtype=np.float64).ravel()
        tu = np.asarray(fu, dtype=np.float64).ravel()
        if tl.shape != self.lb.shape:
            raise RuntimeError("undercover: FBBT returned a box of the wrong length")
        tl = np.maximum(tl, self.lb)
        tu = np.minimum(tu, self.ub)
        tl[self.is_int] = np.ceil(tl[self.is_int] - 1e-9)
        tu[self.is_int] = np.floor(tu[self.is_int] + 1e-9)
        if np.any(tl > tu + 1e-9) or np.any(np.isnan(tl)) or np.any(np.isnan(tu)):
            return None
        return np.minimum(tl, tu), tu

    def start(self, deadline: Optional[float]) -> bool:
        """Propagate the initial box; ``False`` when FBBT refutes it."""
        if not self.usable:
            return True
        out = self._run(deadline)
        if out is None:
            return False
        self._commit(*out)
        return True

    def _commit(self, lb: np.ndarray, ub: np.ndarray) -> None:
        """Make ``[lb, ub]`` the committed box (the seed takes the columns that moved)."""
        moved = np.flatnonzero((lb != self.lb) | (ub != self.ub))
        self.lb, self.ub = lb, ub
        self._tighten_seed(moved, lb[moved], ub[moved])

    def fix(self, j: int, lo: float, hi: float) -> None:
        """Narrow column ``j`` to ``[lo, hi]`` without propagating (a batched fixing
        propagates once for the block)."""
        self.lb[j], self.ub[j] = lo, hi
        if self.usable:
            self._tighten_seed(np.array([j]), np.array([lo]), np.array([hi]))

    def trial(self, j: int, val: float, deadline: Optional[float]) -> bool:
        """Fix column ``j`` at ``val``; commit and return ``True`` unless refuted."""
        return self.trial_bounds(j, val, val, deadline)

    def trial_bounds(self, j: int, lo: float, hi: float, deadline: Optional[float]) -> bool:
        """Intersect column ``j``'s box with ``[lo, hi]`` and propagate; commit and
        return ``True`` unless refuted (the committed box is then unchanged). A
        fixing is ``lo == hi``."""
        new_lo = max(float(self.lb[j]), float(lo))
        new_hi = min(float(self.ub[j]), float(hi))
        if not self.usable:
            if new_lo > new_hi + 1e-9:
                return False
            self.lb[j], self.ub[j] = new_lo, new_hi
            return True
        lo_box, hi_box = self.lb.copy(), self.ub.copy()
        self.fix(j, new_lo, new_hi)
        out = self._run(deadline) if new_lo <= new_hi + 1e-9 else None
        if out is None:
            self.reset(lo_box, hi_box)
            return False
        self._commit(*out)
        return True

    def reset(self, lb: np.ndarray, ub: np.ndarray) -> None:
        """Make ``[lb, ub]`` the committed box without propagating it (a box this
        propagator committed before: a refuted trial's, or a dive's backtrack
        target)."""
        self.lb = np.asarray(lb, dtype=np.float64).copy()
        self.ub = np.asarray(ub, dtype=np.float64).copy()
        if self.usable:
            self._seed_lo = self._decl_lo.copy()
            self._seed_hi = self._decl_hi.copy()
            self._tighten_seed(np.arange(len(self.lb)), self.lb, self.ub)


def fix_and_propagate(
    model: Model,
    ref: np.ndarray,
    cover: frozenset[int],
    *,
    lb: np.ndarray,
    ub: np.ndarray,
    is_int: np.ndarray,
    deadline: Optional[float] = None,
) -> Fixing | str:
    """Fix the cover one column at a time, propagating after each fixing.

    SCIP's undercover fixes the cover variables in sequence with domain
    propagation in between, so a later column is fixed inside the box the earlier
    fixings imply instead of at a reference value they have already ruled out.
    Here the propagation is discopt's Rust interval FBBT over the current box
    (:class:`_SeedBoxPropagator`). A fixing it refutes is replaced by the next value of
    :func:`_value_choices`; when every value is refuted the alternative fails, with
    no deeper backtracking (SCIP's ``maxbacktracks`` allows 6 single-step
    backtracks; one level is what this does). Integers are fixed first, then
    continuous columns, each in column order.

    Returns the :class:`Fixing`, or a string saying why there is none
    (``"refuted by propagation"``, ``"time limit"``). The returned box is a subset
    of ``[lb, ub]`` that keeps every feasible point of the fixing, so a sub-MIP over
    it loses nothing; no point is trusted anyway.
    """
    prop = _SeedBoxPropagator(model, lb, ub, is_int)
    if not prop.start(deadline):
        return "refuted by propagation"
    order = sorted(cover, key=lambda j: (not bool(is_int[j]), j))
    changed = 0
    for j in order:
        if prop.lb[j] == prop.ub[j]:
            continue
        choices = _value_choices(float(ref[j]), prop.lb[j], prop.ub[j], bool(is_int[j]))
        for k, val in enumerate(choices):
            if deadline is not None and time.perf_counter() > deadline:
                return "time limit"
            if prop.trial(j, val, deadline):
                changed += k > 0
                break
        else:
            return "refuted by propagation"
    clb, cub = prop.lb, prop.ub
    x = np.clip(np.asarray(ref, dtype=np.float64), clb, cub)
    x[is_int] = np.clip(np.round(x[is_int]), clb[is_int], cub[is_int])
    return Fixing(x, clb, cub, changed, prop.calls, prop.usable)


def undercover_sub_mip_engine_follows_switch() -> bool:
    """``DISCOPT_UNDERCOVER_SUBMIP_ENGINE`` (#2492), read at call time. Default ON
    since its section 5 panel (``docs/dev/flag-retirement-audit.md``); ``=0`` keeps
    the Rust engine.

    ON: :func:`solve_sub_mip` solves its MILP on the engine ``DISCOPT_LP_ENGINE``
    names for a pure LP / MILP (:func:`discopt.solver._lp_milp_backend`:
    ``DISCOPT_LP_MILP_BACKEND`` when set, else the in-house Rust engine under
    ``auto``, #2868), with HiGHS's point-only entry
    (:func:`discopt.solvers.milp_highs.solve_milp_point`) after a Rust ``error``
    under ``auto`` (:func:`discopt.solver._lp_engine_falls_back`), or alone when the
    seam names HiGHS, as the nonconvex pump's projection does
    (:func:`discopt._relax.nonconvex_pump.projection_engine_follows_switch`). OFF:
    the Rust engine only, the route before this flag.

    Why: once the cover is fixed, the sub-MIP is a pure LP on a model with no free
    integer column. On the DOF-deficient pooling ``stp`` models of #2492 (more
    equality rows than columns) the in-house simplex took 1-18 s on it; measured
    standalone (undercover at the linear-rows LP reference, 25 s, same fixing on both
    arms, same objective where both solved): pooling_sppb5stp ITERATION_LIMIT after
    17.5 s vs OPTIMAL in 0.41 s on HiGHS, sppc3stp 12.7 vs 0.48 s, sppc1stp 2.8 vs
    0.30 s, sppa9stp 0.99 vs 0.07 s. Only a point leaves: the caller verifies it.
    (HiGHS's own MILP entry first spent 23 s of Python fitting that sub-LP's rows to
    its coefficient window, O(rows x columns); ``milp_highs._fit_rows_to_window`` now
    fits by row slice, bit for bit the same rows, in 0.3 s.)

    Panel (with ``DISCOPT_HEUR_FIRST_DOF_UNDERCOVER``, ``performance-plan.md`` section
    182): cert-clean, both-certified wall ratio ON/OFF 0.970; on the corpus the
    sub-MIPs it reaches are small and both engines return the same point.
    """
    return os.environ.get("DISCOPT_UNDERCOVER_SUBMIP_ENGINE", "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _sub_mip_solvers() -> tuple[tuple[str, Any], ...]:
    """The ``solve_milp`` engines :func:`solve_sub_mip` tries, in order: see
    :func:`undercover_sub_mip_engine_follows_switch`."""
    from discopt.solvers.milp_simplex import solve_milp as rust_milp

    if undercover_sub_mip_engine_follows_switch():
        from discopt.solver import _lp_engine_falls_back, _lp_milp_backend

        # The point-only HiGHS entry: the bound is never used, so the #1634
        # presolve-free cross-solve is not run.
        if _lp_milp_backend() == "highs":
            from discopt.solvers.milp_highs import solve_milp_point as highs_milp

            return (("highs", highs_milp),)
        if _lp_engine_falls_back("DISCOPT_LP_MILP_BACKEND"):
            # DISCOPT_LP_ENGINE=auto (#2868): Rust first, HiGHS on ``error``.
            from discopt.solvers.milp_highs import solve_milp_point as highs_milp

            return (("rust", rust_milp), ("highs", highs_milp))
    return (("rust", rust_milp),)


def undercover_lp_ref_enabled() -> bool:
    """``DISCOPT_UNDERCOVER_LP_REF`` (#2492), read at call time. Default ON since its
    section 5 panel (in-repo corpus plus the 33 #2492 instances, 30 s: 0 problems,
    certified 60 -> 60, points 77 -> 83, none lost); ``=0`` opts out.

    ON: :func:`run_undercover` tries one more fixing alternative ahead of the
    caller's: the optimum of the LP over the model's *linear* rows
    (:func:`linear_reference`), fixed by :func:`fix_and_propagate_batched`. The
    caller's references follow unchanged, with the sequential fixing.

    Why. SCIP's undercover fixes the cover at the LP solution first
    (``fixingalts="li"``); discopt's references are the NLP relaxation point or,
    when that solve fails, the box midpoint (SCIP's ``n``). On the #2492 instances
    the NLP relaxation times out and the midpoint fixing is refuted; SCIP itself
    fails there with ``n`` and succeeds with ``l``. Sequential fix-and-propagate
    runs one whole-model FBBT per cover column, which alone exceeded the budget on
    the large pooling models; the batched fixing runs one FBBT per block.
    Bound-changing only through the incumbent (every point is verified); see
    ``docs/dev/flag-retirement-audit.md``.
    """
    return os.environ.get("DISCOPT_UNDERCOVER_LP_REF", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def linear_reference(model: Model, deadline: Optional[float] = None) -> Optional[np.ndarray]:
    """An optimum of the LP over ``model``'s linear rows, its declared box, and the
    objective's linear part (minimisation sense), as a flat point; ``None`` when the
    model has no linear row, the rows cannot be read, or the LP has no optimum.

    The nonlinear rows are left out, not relaxed: the point is only a fixing
    reference, and the fixing's propagation and sub-MIP see every row. When the
    objective's linear part makes the LP unbounded, a zero objective gives a
    feasible vertex instead (as the pumps do).

    It is a pure LP, so it goes where ``DISCOPT_LP_ENGINE`` sends pure LPs
    (:func:`discopt.solver._engine_default`: the Rust simplex under ``auto`` since
    #2868, retried on HiGHS when it returns ``error`` and ``highspy`` imports).
    The engine matters beyond speed because the LP optimum is rarely unique and the
    vertex is the fixing: measured on the six #2492 instances (3 reps each), the
    HiGHS vertex leads to a verified point on all six, the Rust simplex's on five
    (arki0009's sub-MIP is infeasible at its vertex). ``DISCOPT_LP_ENGINE=highs``
    restores the HiGHS vertex.
    """
    from discopt._early_primal import linear_rows
    from discopt.solver import _engine_default, _lp_engine_falls_back
    from discopt.solvers.lp_backend import get_lp_solver
    from discopt.solvers.lp_milp_highs import solve_lp as solve_lp_std_form

    rows = linear_rows(model, deadline)
    if rows is None or rows.truncated or rows.A.shape[0] == 0:
        return None
    lo, up, A = rows.lo, rows.up, rows.A
    fin_lo, fin_up = np.isfinite(lo), np.isfinite(up)
    eq = fin_lo & fin_up & (lo == up)
    A_ub = sp.vstack([A[fin_up & ~eq], -A[fin_lo & ~eq]]).tocsr()
    b_ub = np.concatenate([up[fin_up & ~eq], -lo[fin_lo & ~eq]])
    big = 1e20  # the LP layer's infinity sentinel (CLAUDE.md, Key Constraints)
    bounds = [
        (float(a) if np.isfinite(a) else -big, float(b) if np.isfinite(b) else big)
        for a, b in zip(rows.lb, rows.ub)
    ]
    use_highs = _engine_default() == "highs"
    rust = get_lp_solver()
    for c in (rows.c, np.zeros(rows.n)):
        left = None if deadline is None else deadline - time.perf_counter()
        if left is not None and left <= 0.0:
            return None
        lp = dict(
            A_ub=A_ub if A_ub.shape[0] else None,
            b_ub=b_ub if A_ub.shape[0] else None,
            A_eq=A[eq] if eq.any() else None,
            b_eq=lo[eq] if eq.any() else None,
            bounds=bounds,
            time_limit=left,
        )
        cc = np.asarray(c, dtype=np.float64)
        if use_highs:
            res = solve_lp_std_form(cc, engine="highs", **lp)
        else:
            res = rust(cc, **lp)
            if "error" in str(getattr(res, "status", "")).lower() and _lp_engine_falls_back():
                res = solve_lp_std_form(cc, engine="highs", **lp)
        x = getattr(res, "x", None)
        if x is not None and "optimal" in str(getattr(res, "status", "")).lower():
            out = np.asarray(x, dtype=np.float64)[: rows.n]
            if np.all(np.isfinite(out)):
                return out
        if not np.any(c):
            break
    return None


#: Relative half-width of a continuous column's fixing in the batched fixing. An
#: exact fixing of a continuous column is refuted by FBBT round-off against the
#: propagator's 1e-9 emptiness test at points that are feasible (#2492: SCIP's
#: verified point on transswitch0039r and nuclear14a). The sub-MIP still fixes the
#: column at one value, inside this box.
_FIX_REL_WIDTH = 1e-7


def fix_and_propagate_batched(
    model: Model,
    ref: np.ndarray,
    cover: frozenset[int],
    *,
    lb: np.ndarray,
    ub: np.ndarray,
    is_int: np.ndarray,
    deadline: Optional[float] = None,
) -> Fixing | str:
    """:func:`fix_and_propagate`'s contract, with the cover fixed in blocks (#2492).

    Every cover column of a block is fixed at its reference value clipped into the
    committed box (integers rounded; a continuous column to a box of relative
    half-width :data:`_FIX_REL_WIDTH`), then one FBBT runs. A refuted block is
    undone and bisected; a refuted single column tries the remaining values of
    :func:`_value_choices` as the sequential fixing does. The first block is the
    whole cover (integers first, then continuous, each in column order), so a
    reference that propagation accepts costs one FBBT instead of one per column:
    on the large pooling models of #2492 the sequential fixing ran out of time
    after thousands of FBBT calls, and this needs two.
    """
    prop = _SeedBoxPropagator(model, lb, ub, is_int)
    if not prop.start(deadline):
        return "refuted by propagation"
    ref = np.asarray(ref, dtype=np.float64)
    changed = 0

    def fixing_box(j: int, v: float) -> tuple[float, float]:
        v = float(min(max(v, prop.lb[j]), prop.ub[j]))
        if is_int[j]:
            v = float(np.round(v))
            return v, v
        w = _FIX_REL_WIDTH * max(1.0, abs(v))
        return max(float(prop.lb[j]), v - w), min(float(prop.ub[j]), v + w)

    def fix_block(cols: list[int]) -> Optional[str]:
        nonlocal changed
        if deadline is not None and time.perf_counter() > deadline:
            return "time limit"
        cols = [j for j in cols if prop.lb[j] < prop.ub[j]]
        if not cols:
            return None
        if not prop.usable:
            for j in cols:
                prop.fix(j, *fixing_box(j, float(ref[j])))
            return None
        lo0, hi0 = prop.lb.copy(), prop.ub.copy()
        for j in cols:
            prop.fix(j, *fixing_box(j, float(ref[j])))
        out = prop._run(deadline)
        if out is not None:
            prop._commit(*out)
            return None
        prop.reset(lo0, hi0)
        if len(cols) > 1:
            h = len(cols) // 2
            return fix_block(cols[:h]) or fix_block(cols[h:])
        j = cols[0]
        for val in _value_choices(float(ref[j]), prop.lb[j], prop.ub[j], bool(is_int[j]))[1:]:
            if deadline is not None and time.perf_counter() > deadline:
                return "time limit"
            lo, hi = fixing_box(j, val)
            if prop.trial_bounds(j, lo, hi, deadline):
                changed += 1
                return None
        return "refuted by propagation"

    order = sorted(cover, key=lambda j: (not bool(is_int[j]), j))
    why = fix_block(order)
    if why is not None:
        return why
    clb, cub = prop.lb, prop.ub
    x = np.clip(ref, clb, cub)
    x[is_int] = np.clip(np.round(x[is_int]), clb[is_int], cub[is_int])
    return Fixing(x, clb, cub, changed, prop.calls, prop.usable)


@dataclass
class SubMipOutcome:
    """One fixing alternative's sub-MIP."""

    x: Optional[np.ndarray]
    status: str
    n_free: int
    n_rows: int
    wall: float


#: A bound this large is the 1e20 sentinel or its rounding, not a number to solve with.
_SENTINEL_FAR = 1e19


def solve_sub_mip(
    evaluator,
    model: Model,
    x_fix: np.ndarray,
    cover: frozenset[int],
    *,
    lb: np.ndarray,
    ub: np.ndarray,
    is_int: np.ndarray,
    time_limit: Optional[float] = None,
    max_nodes: int = 1_000_000,
    free_boxed: bool = False,
) -> SubMipOutcome:
    """Fix ``cover`` at ``x_fix`` and solve the remaining problem as an exact MILP.

    With the cover fixed every row and the objective are affine in the free
    columns ``U``, so ``g(x) = g(x0) + J_U(x0) (x_U - x0_U)`` holds exactly at the
    point ``x0`` (``x_fix`` with ``U`` clipped into its box); the MILP is those rows,
    the objective gradient on ``U``, ``U``'s box and its integrality. Rows that do
    not depend on ``U`` must already hold at ``x0`` (else the alternative is
    infeasible and no MILP is solved).

    ``free_boxed`` (#2492, ``DISCOPT_UNDERCOVER_SUBSTITUTE``): a continuous cover
    column whose propagated box still has width (a batched fixing's ``1e-7`` box)
    joins ``U`` inside that box. The MILP is then a linearization in those columns,
    not exact; the caller verifies every point.
    """
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    t0 = time.perf_counter()
    n = lb.shape[0]
    x0 = np.clip(np.asarray(x_fix, dtype=np.float64), lb, ub)
    x0[is_int] = np.round(x0[is_int])
    x0 = np.clip(x0, lb, ub)
    free = np.ones(n, dtype=bool)
    free[list(cover)] = False
    if free_boxed:
        free |= ~is_int
    free &= lb < ub
    U = np.flatnonzero(free)
    g0 = np.asarray(evaluator.evaluate_constraints(x0), dtype=np.float64)
    grad = np.asarray(evaluator.evaluate_gradient(x0), dtype=np.float64)
    if not (np.all(np.isfinite(g0)) and np.all(np.isfinite(grad))):
        return SubMipOutcome(None, "non-finite at the fixed point", len(U), 0, 0.0)
    cl, cu = (np.asarray(v, dtype=np.float64) for v in _infer_constraint_bounds(evaluator))
    J = evaluator.evaluate_sparse_jacobian(x0)
    J = J.tocsr() if sp.issparse(J) else sp.csr_matrix(np.asarray(J, dtype=np.float64))
    JU = J[:, U]
    # Row activity in terms of x_U: g0 - JU x0_U + JU x_U.
    const = g0 - JU @ x0[U]
    has_lo = cl > -1e20
    has_up = cu < 1e20
    eq = has_lo & has_up & (cl == cu)
    touches = np.asarray(abs(JU).sum(axis=1)).ravel() > 0.0
    # A row the free columns do not reach is decided at x0. The test uses the
    # verifier's absolute tolerance (``ABS_TOL``, scaled by the bound) because it
    # only screens: the verifier decides. A stricter one rejected relaxation points
    # sitting 1e-8 outside a row (tspn05).
    from discopt.validation.feasibility import ABS_TOL

    tol = ABS_TOL * np.maximum(
        1.0, np.maximum(np.abs(np.where(has_lo, cl, 0)), np.abs(np.where(has_up, cu, 0)))
    )
    dead_bad = ~touches & ((has_lo & (g0 < cl - tol)) | (has_up & (g0 > cu + tol)))
    if dead_bad.any():
        return SubMipOutcome(
            None,
            f"{int(dead_bad.sum())} row(s) violated by the fixing",
            len(U),
            0,
            time.perf_counter() - t0,
        )
    if U.size == 0:
        # The cover is every free column: the fixing is the whole point.
        return SubMipOutcome(x0, "fixed point", 0, 0, time.perf_counter() - t0)
    live = touches
    up_rows = np.flatnonzero(live & has_up & ~eq)
    lo_rows = np.flatnonzero(live & has_lo & ~eq)
    eq_rows = np.flatnonzero(live & eq)
    A_ub = sp.vstack([JU[up_rows], -JU[lo_rows]]).tocsr()
    b_ub = np.concatenate([cu[up_rows] - const[up_rows], -(cl[lo_rows] - const[lo_rows])])
    A_eq = JU[eq_rows].tocsr()
    b_eq = cl[eq_rows] - const[eq_rows]
    deadline = None if time_limit is None else t0 + float(time_limit)
    # A box lying wholly at the 1e20 open-bound sentinel holds no real point.
    # Propagation gets there when a caller drops a bound by moving it to 1e20 (an IIS
    # test), and HiGHS refuses the model it makes: ``[-inf, -1e20]``.
    if np.any(ub[U] <= -_SENTINEL_FAR) or np.any(lb[U] >= _SENTINEL_FAR):
        return SubMipOutcome(None, "empty box", len(U), 0, time.perf_counter() - t0)
    box = list(zip(lb[U].tolist(), ub[U].tolist()))
    res = None
    engine = ""
    for name, solve_milp in _sub_mip_solvers():
        left = None if deadline is None else deadline - time.perf_counter()
        if left is not None and left <= 0.0:
            break
        engine = name
        res = solve_milp(
            grad[U],
            A_ub=A_ub if A_ub.shape[0] else None,
            b_ub=b_ub if A_ub.shape[0] else None,
            A_eq=A_eq if A_eq.shape[0] else None,
            b_eq=b_eq if A_eq.shape[0] else None,
            bounds=box,
            integrality=is_int[U].astype(np.int64),
            time_limit=left,
            max_nodes=max_nodes,
        )
        # Only an engine error moves to the next engine (the switch's fallback rule);
        # any other status is that engine's answer.
        if "error" not in str(getattr(res, "status", "")).lower():
            break
    wall = time.perf_counter() - t0
    xu = getattr(res, "x", None)
    status = str(getattr(res, "status", "no time left"))
    if engine:
        status = f"{status} [{engine}]"
    if xu is None:
        return SubMipOutcome(None, status, len(U), int(A_ub.shape[0] + A_eq.shape[0]), wall)
    x = x0.copy()
    x[U] = np.asarray(xu, dtype=np.float64)[: len(U)]
    x[is_int] = np.round(x[is_int])
    return SubMipOutcome(x, status, len(U), int(A_ub.shape[0] + A_eq.shape[0]), wall)


#: Iteration limit of the polish when it is re-solved with slabs (``dof_slab_scope``,
#: #2894). The slab problem is stiff: on MINLPLib ``pooling_foulds{3,4,5}stp`` 12 starts of 12
#: reached the optimum, in 185 to 841 iterations, and ``subnlp``'s 300 stopped
#: ``foulds5stp`` at -7.51 of -8 and lost the point. The time budget still applies.
_SLAB_NLP_MAX_ITER = 1000


@dataclass
class UndercoverResult:
    """Undercover's points, best objective first, all unverified, and what it did.

    ``candidates`` holds the sub-MIP point and, when the post-NLP found a better
    one, that point first: the caller verifies them in order and keeps the first
    that passes, so a post-NLP point that fails verification never costs the
    sub-MIP's."""

    candidates: list[np.ndarray]
    stats: dict

    @property
    def x(self) -> Optional[np.ndarray]:
        return self.candidates[0] if self.candidates else None


def run_undercover(
    model: Model,
    evaluator,
    references: list[tuple[str, np.ndarray]],
    *,
    backend=None,
    time_budget: Optional[float] = None,
    post_nlp: bool = True,
    nlp_options: Optional[dict] = None,
    max_nodes: int = 1_000_000,
    lp_reference: Optional[bool] = None,
    dof_slab: bool = False,
) -> UndercoverResult:
    """Cover, then for each reference point in turn (SCIP's fixing alternatives:
    the relaxation solution, then the incumbent): fix the cover there and solve
    the sub-MIP; the first alternative whose sub-MIP has a point wins. The
    sub-MIP's integers then seed a sub-NLP (``post_nlp``), and the better of the
    two by objective is returned, unverified: the caller verifies.

    Each fixing is made by :func:`fix_and_propagate`. When the cover is every
    free column the propagated fixing is itself the candidate (SCIP checks it the
    same way).

    ``lp_reference`` puts the linear-rows LP optimum (:func:`linear_reference`,
    fixed by :func:`fix_and_propagate_batched`) ahead of ``references``; ``None``
    reads ``DISCOPT_UNDERCOVER_LP_REF`` (:func:`undercover_lp_ref_enabled`).

    ``dof_slab`` lets the sub-NLP run on a model with more equality rows than free
    columns (:func:`~discopt.solvers.nlp_pounce.dof_slab_scope`, #2894), which an
    interior-point solver otherwise refuses.

    Declines (``x=None``, ``stats["declined"]``) when the model has a row the
    cover analysis refuses (non-algebraic, an unknown node) or when nothing is
    nonlinear (the model is already a MILP; undercover has nothing to add).
    """
    from discopt._relax import primal_heuristics as ph
    from discopt.solvers.nlp_pounce import dof_slab_scope
    from discopt.validation.feasibility import model_integer_mask

    t0 = time.perf_counter()
    deadline = None if time_budget is None else t0 + float(time_budget)

    def left() -> Optional[float]:
        return None if deadline is None else max(0.0, deadline - time.perf_counter())

    stats: dict = {}
    try:
        clauses = cover_requirements(model)
    except (TypeError, ValueError) as exc:
        stats["declined"] = str(exc)
        return UndercoverResult([], stats)
    if not clauses:
        stats["declined"] = "nothing is nonlinear: the model is already a MILP"
        return UndercoverResult([], stats)
    # #2492 (DISCOPT_UNDERCOVER_SUBSTITUTE): the cover on the rows with their
    # linearly defined columns substituted; the boxed-column sub-MIP goes with it.
    # The cover, the fixing and the sub-MIP then run on that copy (same feasible set);
    # the post-NLP and the caller's verification stay on ``model``. With no defined
    # column nothing changes, ``free_boxed`` included: it was measured only together
    # with the substitution, and on its own it changed a solve that has no defined
    # column (``test_issue_1970_spatial_branching``'s chain model lost its certificate).
    substitute = False
    work, work_ev = model, evaluator
    if undercover_substitute_enabled():
        defs = defined_columns(model, {j for cl in clauses for st in cl for j in st})
        stats["defined_columns"] = len(defs)
        substitute = bool(defs)
        if defs:
            from discopt._tape_nlp_evaluator import make_evaluator

            work, stats["rows_substituted"] = substituted_model(model, defs)
            work_ev = make_evaluator(work)
            clauses = cover_requirements(work)
    lb, ub = (np.asarray(v, dtype=np.float64) for v in evaluator.variable_bounds)
    n = lb.shape[0]
    is_int = np.asarray(model_integer_mask(model), dtype=bool)
    # The cover is chosen once per call, on the evaluator's own box: a column
    # fixed there costs nothing. A node box would give a cheaper cover for that
    # node only, and the in-solve call runs once, at the root's relaxation point.
    cost = np.where(lb == ub, 0.0, 1.0)
    t_cov = time.perf_counter()
    try:
        cov, stats["cover_reused"] = cached_cover(
            model, clauses, n, free_cost=cost, substitute=substitute, time_limit=left()
        )
    except CoverTimeLimit as exc:
        # #2770: out of time, not inapplicable. Reported as ``declined``, the
        # heuristics-first phase's second pass never gave it more (sjup2: a 3.4-3.8 s
        # cover MIP under a 4.8 s cap).
        stats["cover_s"] = time.perf_counter() - t_cov
        stats["time_limit"] = str(exc)
        return UndercoverResult([], stats)
    stats["cover_s"] = time.perf_counter() - t_cov
    if cov is None:
        stats["declined"] = "the covering MIP found no cover"
        return UndercoverResult([], stats)
    stats.update(
        cover_size=len(cov.columns),
        cover_candidates=cov.candidates,
        n_columns=n,
        cover_status=cov.status,
    )
    best: Optional[np.ndarray] = None
    tried: list[dict] = []
    # #2492: the linear-rows LP optimum first, fixed in blocks, when the flag is on
    # (:func:`undercover_lp_ref_enabled`); the caller's references follow unchanged.
    alternatives: list[tuple[str, Any, bool]] = [(t, r, False) for t, r in references]
    if lp_reference is None:
        lp_reference = undercover_lp_ref_enabled()
    if lp_reference:
        t_lp = time.perf_counter()
        lp_ref = linear_reference(model, deadline)
        stats["linear_lp_s"] = time.perf_counter() - t_lp
        if lp_ref is not None and lp_ref.shape[0] == n:
            alternatives.insert(0, ("linear_lp", np.clip(lp_ref, lb, ub), True))
        else:
            tried.append({"fixing": "linear_lp", "status": "no LP optimum over the linear rows"})
    for tag, ref, batched in alternatives:
        rem = left()
        if rem is not None and rem <= 0.0:
            break
        ref = np.asarray(ref, dtype=np.float64)
        if ref.shape[0] != n or not np.all(np.isfinite(ref)):
            continue
        fixer = fix_and_propagate_batched if batched else fix_and_propagate
        t_fix = time.perf_counter()
        fx = fixer(work, ref, cov.columns, lb=lb, ub=ub, is_int=is_int, deadline=deadline)
        fix_s = time.perf_counter() - t_fix
        if isinstance(fx, str):
            tried.append({"fixing": tag, "status": fx, "fix_s": fix_s})
            continue
        out = solve_sub_mip(
            work_ev,
            work,
            fx.x,
            cov.columns,
            lb=fx.lb,
            ub=fx.ub,
            is_int=is_int,
            time_limit=left(),
            max_nodes=max_nodes,
            free_boxed=substitute,
        )
        tried.append(
            {
                "fixing": tag,
                "status": out.status,
                "free": out.n_free,
                "rows": out.n_rows,
                "values_changed": fx.changed,
                "propagations": fx.propagations,
                "propagated": fx.propagated,
                "fix_s": fix_s,
                "sub_mip_s": out.wall,
            }
        )
        if out.x is not None:
            best = out.x
            stats["fixing"] = tag
            break
    stats["sub_mips"] = tried
    if best is None:
        return UndercoverResult([], stats)
    cands = [best]
    stats["sub_mip_objective"] = float(evaluator.evaluate_objective(best))
    rem = left()
    if post_nlp and (rem is None or rem > 0.0):
        # The caller's own ``max_iter`` wins; ``subnlp``'s 300 is a cap for projections.
        slab_iter = None if "max_iter" in (nlp_options or {}) else _SLAB_NLP_MAX_ITER
        with dof_slab_scope(dof_slab, max_iter=slab_iter):
            polished = ph.subnlp(
                model,
                best,
                backend=backend,
                evaluator=evaluator,
                time_budget=rem,
                # #2469: the node-FBBT refutation inside the sub-NLP stops at the budget
                # too; without this it runs to the solve's deadline, of which a
                # standalone call has none (densitymod: 93 s on an 8 s cap).
                bound_refutation=rem is not None,
                nlp_options=nlp_options,
            )
        if polished is not None:
            pt = np.asarray(polished[0], dtype=np.float64)
            fo = float(evaluator.evaluate_objective(pt))
            stats["post_nlp_objective"] = fo
            if np.isfinite(fo) and fo < stats["sub_mip_objective"]:
                cands.insert(0, pt)
    return UndercoverResult(cands, stats)


def _declined_list() -> list:
    return []


@attributed("undercover", declined=_declined_list)
def undercover_candidates(
    evaluator,
    x: np.ndarray,
    *,
    model: Model,
    lift=None,
    backend=None,
    time_budget: Optional[float] = None,
    nlp_options: Optional[dict] = None,
) -> list[np.ndarray]:
    """In-solve undercover (#2441 item 2): candidate points, best first, unverified.

    ``x`` is the reference point (the relaxation solution); ``evaluator`` and
    ``model`` are the source model's. ``lift=(lift_evaluator, lift_x)`` is for a
    solve on a factorable lift whose first ``len(x)`` columns are the source
    model: each candidate's aux columns are recomputed from their defining rows
    (:func:`~discopt._relax.primal_heuristics.complete_dependent_columns`), and a
    candidate whose completion fails is dropped. Inside a solve it runs only when
    the ``undercover`` heuristic is on (the default since its §5 panel; ``off`` opts
    out); the caller verifies.

    The in-solve path has one fixing alternative, the relaxation point: it runs in
    the native kernel's seed stage, before any incumbent exists. SCIP's second
    alternative (the incumbent) is the standalone :func:`discopt.heuristics.undercover`'s
    ``incumbent=``.
    """
    from discopt._relax.primal_heuristics import complete_dependent_columns

    out = run_undercover(
        model,
        evaluator,
        [("relaxation", x)],
        backend=backend,
        time_budget=time_budget,
        nlp_options=nlp_options,
    )
    if lift is None:
        return out.candidates
    lift_ev, lift_x = lift
    lifted = []
    for cand in out.candidates:
        full = np.asarray(lift_x, dtype=np.float64)[: lift_ev.n_variables].copy()
        n = cand.shape[0]
        full[:n] = cand
        pt = complete_dependent_columns(lift_ev, full, np.arange(full.shape[0]) >= n)
        if pt is not None:
            lifted.append(pt)
    return lifted
