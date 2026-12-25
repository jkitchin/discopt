"""Projected hull cuts for disjunctions written as big-M rows (#2588).

An imported model often encodes "pick one of these modes" with binary selectors
``y`` (``sum_j y_j == 1`` or ``<= 1``) and big-M rows such as
``|z - a_j x| <= M (1 - y_j)``. Each row's continuous relaxation is weak, and
tightening the individual ``M`` coefficients barely moves the bound (#282 stage 2:
``rsyn0805m`` root gap 62.87% to 62.27%). What the rows jointly allow at a
fractional ``y`` is much more than any integer choice allows.

This pass recognizes such a *block* -- a selector group plus every affine row whose
integer columns all lie in that group, the continuous columns those rows touch
(``V``), and the purely continuous affine rows on ``V`` -- and adds valid
inequalities on the **original** columns that describe the convex hull of the
alternatives::

    conv{ (v, e_j) : v in P_j }   (plus (v, 0) for the off state of a "<= 1" group)

the Cayley embedding of the option polytopes ``P_j`` (the block's rows with
``y = e_j``). Its facets are exactly the inequalities ``n.v <= sum_j y_j h_j(n)``
of the issue (``h_j`` the support function of ``P_j``) on the selector simplex.
No column is added, so ``x`` keeps its layout and every route (the convex-MINLP
master, the spatial tree, the MILP engines) reads the rows as ordinary rows.

Construction, per distinct block (identical blocks -- multiperiod copies -- are
computed once and re-indexed):

1. Enumerate the vertices of each ``P_j`` (affine-hull reduction, then
   ``scipy.spatial.HalfspaceIntersection``). An unbounded option skips the block.
2. Lift them to ``(v, e_j)``, reduce to their affine hull and take the facet
   normals of the hull (``scipy.spatial.ConvexHull``), plus both signs of every
   affine-hull equality. These are *candidate directions only*.
3. Keep a direction only if it cuts off part of the block's own LP relaxation
   (big-M rows, column bounds, ``0 <= y <= 1``, the selector row), the strongest
   first, at most :data:`MAX_CUTS_PER_BLOCK`.
4. **Recompute the right-hand side** as the maximum of ``alpha.(v, y)`` over each
   option's tolerance-widened set: every block row relaxed by
   :data:`FEAS_TOL` (relative to ``max(1, |rhs|)``), every column bound by the same,
   the option's selector in ``[1 - INT_TOL, 1 + INT_TOL]`` and the others in
   ``[-INT_TOL, INT_TOL]`` (past ``[0, 1]`` too: an NLP solver may return a selector
   just outside its box). A point the solver accepts within those tolerances lies
   in one of these sets, so it satisfies the row.

Soundness: each right-hand side is **proven**, not estimated. An LP over each
option supplies multipliers, and :func:`_exact_bound` turns any
nonnegative multipliers into an upper bound by weak duality evaluated in exact
rational arithmetic and rounded up; an option the LP calls infeasible is skipped
only with a Farkas certificate checked the same way. A wrong or inexact LP answer
can therefore cost a row (it is dropped when no proof is found) or tightness,
never validity. Step 2's floating-point geometry only proposes directions.

Default **ON** since the #2588 graduation panel (``DISCOPT_BIGM_HULL_CUTS=0`` opts
out). Entry experiment, panels and measurements: ``docs/dev/performance-plan.md`` §158.
"""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

FLAG = "DISCOPT_BIGM_HULL_CUTS"
#: Name prefix of every row this pass adds; ``Model.solve`` drops their duals.
ROW_PREFIX = "_bigm_hull"

#: A group with more alternatives than this is skipped (the Cayley polytope's
#: dimension is ``|V| + options - 1``, and qhull's cost grows fast with it).
MAX_OPTIONS = 8
#: A block touching more continuous columns than this is skipped.
MAX_CONT = 6
#: Cayley-polytope dimension cap (qhull).
MAX_DIM = 10
#: A block with more affine rows than this is skipped.
MAX_BLOCK_ROWS = 64
#: Candidate facets beyond this mean the block is skipped, not truncated blindly.
MAX_FACETS = 4000
#: Rows kept per block, strongest first.
MAX_CUTS_PER_BLOCK = 32
#: Row feasibility tolerance the right-hand side is widened by (relative to
#: ``max(1, |rhs|)``); discopt's incumbent check uses abs 1e-6.
FEAS_TOL = 1e-6
#: Selector integrality tolerance (discopt's integrality tolerance is 1e-5).
INT_TOL = 1e-5
#: A candidate must cut the block relaxation by more than this (relative).
MIN_VIOLATION = 1e-6
#: Separation rounds (relaxation solves) at most; each adds the violated pool rows.
MAX_SEPARATION_ROUNDS = 2
#: A pool row is violated at the relaxation point by more than this (relative).
SEPARATION_TOL = 1e-6
#: Declared bounds at or beyond this magnitude mean "no bound" (#1678 sentinel).
_INF = 1e19


#: Work budget of one pass, in LP solves (deterministic, #912: a clock may decide
#: when the *solve* stops, never how much work a stage does). Measured over 251
#: MINLPLib models (the rsyn/syn/batchs/clay/slay families and the in-repo corpus):
#: median 1,250 among those with a block, max 11,370 (``rsyn0840m04m``, 2.6 s),
#: so it never binds there; it stops a pathological model, keeping the rows built.
MAX_LP_SOLVES = 50_000

#: LP solves :func:`_offers_a_row` may spend before the relaxation point is solved for
#: anyway (#2894). Largest measured need on the 70 of 460 MINLPLib models with a block:
#: 2,454 (``rsyn0840m04hfsg``, 0.8 s).
MAX_OFFER_LP_SOLVES = 5_000

#: LP solves so far in the current pass (reset by :func:`compute_hull_cuts`).
_LP_SOLVES = [0]


def enabled() -> bool:
    """``DISCOPT_BIGM_HULL_CUTS`` (default ON; ``"0"`` turns it off)."""
    return os.environ.get(FLAG, "1") != "0"


@dataclass(frozen=True)
class HullCut:
    """``sum(coefs[i] * x[cols[i]]) <= rhs`` over flat column indices."""

    cols: tuple[int, ...]
    coefs: tuple[float, ...]
    rhs: float


@dataclass
class HullReport:
    """What one call did; ``n_*`` counters always add up (CLAUDE.md §6)."""

    n_groups: int = 0
    n_blocks: int = 0
    n_blocks_with_cuts: int = 0
    n_distinct: int = 0
    n_cuts: int = 0
    #: Rows the geometry produced (``n_cuts`` is how many were added).
    n_pool: int = 0
    #: Relaxation solves the separation loop ran.
    n_rounds: int = 0
    #: LP solves the pool computation ran (its deterministic work measure).
    n_lp_solves: int = 0
    #: LP solves :func:`_offers_a_row` ran before the first relaxation solve (#2894).
    n_offer_lp_solves: int = 0
    skipped: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    abandoned: bool = False
    seconds: float = 0.0


# --------------------------------------------------------------------------- #
# Model access
# --------------------------------------------------------------------------- #


class _FlatColumns(Sequence):
    """The model's flat columns as indexable expressions, each built on first use.

    ``_flat_columns`` used to build every column's expression up front (one
    ``Variable.__getitem__`` per scalar column) although the passes that call it
    read only the columns of the rows they add, and usually none: a model with no
    binary column is rejected right after this call. Building them lazily returns
    the same expression objects (cached, so one per column) at a fraction of the
    cost; on a 97,500-column LP the eager list was most of the pass's time."""

    __slots__ = ("_vars", "_starts", "_cache", "_n")

    def __init__(self, variables: list[Any]) -> None:
        self._vars = list(variables)
        sizes = [int(v.size) for v in self._vars]
        self._starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        self._n = int(self._starts[-1])
        self._cache: dict[int, Any] = {}

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, k):  # type: ignore[override]
        if isinstance(k, slice):
            return [self[i] for i in range(*k.indices(self._n))]
        k = int(k)
        if k < 0:
            k += self._n
        if not 0 <= k < self._n:
            raise IndexError(k)
        got = self._cache.get(k)
        if got is None:
            vi = int(np.searchsorted(self._starts, k, side="right")) - 1
            v = self._vars[vi]
            off = k - int(self._starts[vi])
            got = v if v.shape == () else v[np.unravel_index(off, v.shape)]
            self._cache[k] = got
        return got


def _flat_columns(model: Any) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per flat column: an expression for it (built lazily), is-integer, is-binary, lb, ub."""
    from discopt.modeling.core import VarType

    variables = list(model._variables)
    if not variables:
        e = np.zeros(0)
        return _FlatColumns([]), e.astype(bool), e.astype(bool), e, e
    lb_a = np.concatenate(
        [np.broadcast_to(np.asarray(v.lb, dtype=float), v.shape).ravel() for v in variables]
    ).astype(float)
    ub_a = np.concatenate(
        [np.broadcast_to(np.asarray(v.ub, dtype=float), v.shape).ravel() for v in variables]
    ).astype(float)
    isint_a = np.concatenate(
        [
            np.full(int(v.size), v.var_type in (VarType.BINARY, VarType.INTEGER), dtype=bool)
            for v in variables
        ]
    )
    isbin = isint_a & (lb_a >= 0.0) & (ub_a <= 1.0)
    return _FlatColumns(variables), isint_a, isbin, lb_a, ub_a


def _linear_rows(model: Any, n: int) -> Optional[list[tuple[dict[int, float], str, float, int]]]:
    """``(terms, sense, rhs, row)`` for each affine row: ``terms.x sense rhs``.

    Read off the model's Rust repr, as ``_early_primal.linear_rows`` does: no Python
    recursion over the expression tree (a recursive walker raised ``RecursionError``
    on ``pedigree_ex1058``'s long sums). ``None`` when there is no repr or its
    columns are not the model's flat columns; the pass then declines.
    """
    from discopt._repr_cache import readonly_model_repr, repr_in_model_space

    try:
        rep = readonly_model_repr(model)
    except Exception as exc:  # noqa: BLE001 -- the repr's refusal; the solve re-raises it
        # Not swallowed (CLAUDE.md §7): the solve path builds the repr again, unguarded,
        # wherever it needs one. Only this optional pass declines, and says so.
        logger.debug("bigm hull: declined; model_to_repr refused: %s: %s", type(exc).__name__, exc)
        return None
    if int(rep.n_vars) != n or not repr_in_model_space(model, rep):
        # Not a silent remap: the rows would land on the wrong columns (#2594
        # review, item 1). A repr built from this model is always in its space, so
        # this is a defect upstream; say so and leave the model unchanged.
        logger.warning(
            "bigm hull: declined; the model's repr is not in its variable space "
            "(%d repr columns, %d model columns)",
            int(rep.n_vars),
            n,
        )
        return None
    rows = []
    for i in range(int(rep.n_constraints)):
        if not rep.is_constraint_linear(i):
            continue
        form = rep.constraint_quadratic_form(i)
        if form is None or len(form[0]) != 0:
            continue
        rhs = float(rep.constraint_rhs(i)) - float(form[5])
        sense = rep.constraint_sense(i)
        if not np.isfinite(rhs) or sense not in ("<=", ">=", "=="):
            continue
        terms: dict[int, float] = defaultdict(float)
        for c, v in zip(form[3], form[4]):
            terms[int(c)] += float(v)
        t = {c: v for c, v in terms.items() if v != 0.0}
        if t:
            rows.append((t, sense, rhs, i))
    return rows


# --------------------------------------------------------------------------- #
# Block recognition
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Block:
    group: tuple[int, ...]  # selector columns, ascending
    eq: bool  # sum y == 1 (else <= 1, with an off state)
    V: tuple[int, ...]  # continuous columns, ascending
    rows: tuple[int, ...]  # indices into the linear-row list


def _selector_groups(rows, isbin) -> dict[tuple[int, ...], tuple[bool, int]]:
    """``{group: (is_equality, row index)}`` for ``sum a*y (<=|==) a``, ``a > 0``."""
    groups: dict[tuple[int, ...], tuple[bool, int]] = {}
    for r_i, (terms, sense, rhs, _ci) in enumerate(rows):
        if len(terms) < 2 or not all(isbin[k] for k in terms):
            continue
        coefs = np.array(list(terms.values()), dtype=float)
        s = -1.0 if sense == ">=" else 1.0
        coefs, r = s * coefs, s * rhs
        if sense == "==" and coefs[0] < 0:
            coefs, r = -coefs, -r
        a = coefs[0]
        if a <= 0 or not np.all(coefs == a) or r != a:
            continue
        g = tuple(sorted(terms))
        eq = sense == "=="
        if g not in groups or (eq and not groups[g][0]):
            groups[g] = (eq, r_i)
    return groups


def find_blocks(model: Any) -> tuple[list[_Block], list, Any, HullReport]:
    """Recognize the selector blocks of ``model`` (no geometry yet)."""
    rep = HullReport()
    cols, isint, isbin, lb, ub = _flat_columns(model)
    if not isbin.any():
        # A block is selected by binaries (``_selector_groups``): with no binary column
        # there is none, so do not build the rows to look for one.
        rep.skipped["no_binary"] += 1
        return [], [], (cols, lb, ub), rep
    rows = _linear_rows(model, len(cols))
    if rows is None:
        rep.skipped["no_repr"] += 1
        return [], [], (cols, lb, ub), rep
    groups = _selector_groups(rows, isbin)
    rep.n_groups = len(groups)

    int_rows: dict[int, list[int]] = defaultdict(list)
    cont_rows: dict[int, list[int]] = defaultdict(list)
    for r_i, (terms, *_rest) in enumerate(rows):
        has_int = False
        for k in terms:
            if isint[k]:
                int_rows[k].append(r_i)
                has_int = True
        if not has_int:
            for k in terms:
                cont_rows[k].append(r_i)

    blocks: list[_Block] = []
    for g, (eq, g_row) in groups.items():
        if len(g) + (0 if eq else 1) > MAX_OPTIONS:
            rep.skipped["too_many_options"] += 1
            continue
        gset = set(g)
        ctrl = set()
        for k in g:
            for r_i in int_rows[k]:
                if r_i == g_row:
                    continue
                if all((not isint[c]) or c in gset for c in rows[r_i][0]):
                    ctrl.add(r_i)
        V = sorted({c for r_i in ctrl for c in rows[r_i][0] if not isint[c]})
        if not V:
            rep.skipped["no_continuous"] += 1
            continue
        if len(V) > MAX_CONT:
            rep.skipped["too_many_continuous"] += 1
            continue
        Vset = set(V)
        cont = {r_i for c in V for r_i in cont_rows[c] if all(k in Vset for k in rows[r_i][0])}
        block_rows = tuple(sorted(ctrl | cont))
        if len(block_rows) > MAX_BLOCK_ROWS:
            rep.skipped["too_many_rows"] += 1
            continue
        blocks.append(_Block(group=g, eq=eq, V=tuple(V), rows=block_rows))
    rep.n_blocks = len(blocks)
    return blocks, rows, (cols, lb, ub), rep


# --------------------------------------------------------------------------- #
# Geometry on one block, in local coordinates p = (v_1..v_n, y_1..y_k)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _LocalBlock:
    n: int
    k: int
    eq: bool
    A: np.ndarray  # (m, n + k) row coefficients
    sense: tuple[str, ...]
    b: np.ndarray  # (m,)
    lb: np.ndarray  # (n,) continuous bounds, +-inf allowed
    ub: np.ndarray


def _local(block: _Block, rows, lb, ub) -> _LocalBlock:
    pos = {c: i for i, c in enumerate(block.V)}
    n = len(block.V)
    pos.update({c: n + j for j, c in enumerate(block.group)})
    A = np.zeros((len(block.rows), n + len(block.group)))
    senses, b = [], []
    for i, r_i in enumerate(block.rows):
        terms, sense, rhs, _ = rows[r_i]
        for c, a in terms.items():
            A[i, pos[c]] += a
        senses.append(sense)
        b.append(rhs)
    lv = np.array([lb[c] for c in block.V], dtype=float)
    uv = np.array([ub[c] for c in block.V], dtype=float)
    lv[lv <= -_INF] = -np.inf
    uv[uv >= _INF] = np.inf
    return _LocalBlock(n, len(block.group), block.eq, A, tuple(senses), np.array(b), lv, uv)


def _signature(L: _LocalBlock) -> tuple:
    rows = sorted((tuple(L.A[i].tolist()), L.sense[i], float(L.b[i])) for i in range(L.A.shape[0]))
    return (L.n, L.k, L.eq, tuple(rows), tuple(L.lb.tolist()), tuple(L.ub.tolist()))


def _options(L: _LocalBlock) -> list[Optional[int]]:
    return list(range(L.k)) + ([] if L.eq else [None])


class _LP:
    """``min c.x`` over one fixed polytope, re-solved for many objectives.

    The engine follows ``DISCOPT_LP_ENGINE`` (``solver._engine_default``): one
    persistent HiGHS model per polytope (warm-started across objectives) when it
    names HiGHS, otherwise the in-house simplex (:class:`_RustLP`, warm-started the
    same way). ``scipy.optimize.linprog`` is only the stateless last resort for an
    answer neither engine settled. ``solve`` returns ``(status, fun, x)`` with
    scipy's codes: 0 optimal, 2 infeasible, 3 unbounded, anything else unresolved
    (the callers treat that as "cannot tell" and decline, never as a bound).

    Both engines report the optimal basis, which :func:`_basis_multipliers` re-solves
    in exact arithmetic. Before the Rust path existed an install without ``highspy``
    (or ``DISCOPT_LP_ENGINE=rust`` saying it meant Rust, which this class ignored)
    ran ``linprog`` per call, which reports no basis: on ``rsyn0810m02m`` that
    proved 62 hull rows instead of 100, in 7.65 s instead of 1.44 s, and the
    convex-MINLP route then needed 2,356 nodes instead of 140.
    """

    def __init__(self, A_ub, b_ub, A_eq, b_eq, bounds) -> None:
        self.n = len(bounds)
        self.args = (A_ub, b_ub, A_eq, b_eq, bounds)
        self.h: Any = None
        self.rust: Optional[_RustLP] = None
        from discopt.solver import _engine_default

        if _engine_default() != "highs":
            self.rust = _RustLP(A_ub, b_ub, A_eq, b_eq, bounds)
            return
        from discopt._optional_highs import require_highspy

        hp = require_highspy("bigm hull cuts")
        self.hp = hp
        h = hp.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("presolve", "off")
        # Tight dual feasibility: the exact verification below needs a basis whose
        # multipliers are dual feasible, not merely within 1e-7 (see _certify).
        h.setOptionValue("dual_feasibility_tolerance", 1e-10)
        h.setOptionValue("primal_feasibility_tolerance", 1e-10)
        inf = hp.kHighsInf
        lo = np.array([-inf if b[0] is None else b[0] for b in bounds], dtype=float)
        hi = np.array([inf if b[1] is None else b[1] for b in bounds], dtype=float)
        h.addVars(self.n, lo, hi)
        rows_lo, rows_hi, mats = [], [], []
        if A_ub is not None and len(A_ub):
            mats.append(np.asarray(A_ub, dtype=float))
            rows_lo.append(np.full(len(b_ub), -inf))
            rows_hi.append(np.asarray(b_ub, dtype=float))
        if A_eq is not None and len(A_eq):
            mats.append(np.asarray(A_eq, dtype=float))
            rows_lo.append(np.asarray(b_eq, dtype=float))
            rows_hi.append(np.asarray(b_eq, dtype=float))
        if mats:
            M = np.vstack(mats)
            starts: list[int] = []
            idx: list[int] = []
            vals: list[float] = []
            for row in M:
                nz = np.nonzero(row)[0]
                starts.append(len(idx))
                idx.extend(nz.tolist())
                vals.extend(row[nz].tolist())
            h.addRows(
                M.shape[0],
                np.concatenate(rows_lo),
                np.concatenate(rows_hi),
                len(idx),
                np.array(starts, dtype=np.int32),
                np.array(idx, dtype=np.int32),
                np.array(vals, dtype=float),
            )
        self.h = h
        self.all_idx = np.arange(self.n, dtype=np.int32)

    def solve(self, c) -> tuple[int, float, Optional[np.ndarray]]:
        st, fun, x, _y = self.solve_with_duals(c)
        return st, fun, x

    def solve_with_duals(self, c) -> tuple[int, float, Optional[np.ndarray], Optional[np.ndarray]]:
        """As :meth:`solve`, plus the row multipliers ``y`` of ``min c.x`` (rows in
        ``A_ub``-then-``A_eq`` order; ``-y >= 0`` on an active ``<=`` row). Only a
        hint: :func:`_exact_bound` proves whatever it is given, so a wrong sign
        or an inexact value costs tightness, never validity."""
        c = np.asarray(c, dtype=float)
        self.last_basis: Optional[tuple[list[int], list[int]]] = None
        if self.h is not None:
            from discopt._optional_highs import run_checked

            hp, h = self.hp, self.h
            _LP_SOLVES[0] += 1
            h.changeColsCost(self.n, self.all_idx, c)
            run_checked(h)
            st = h.getModelStatus()
            if st == hp.HighsModelStatus.kOptimal:
                sol = h.getSolution()
                x = np.array(sol.col_value, dtype=float)
                y = np.array(sol.row_dual, dtype=float)
                basis = h.getBasis()
                basic = hp.HighsBasisStatus.kBasic
                self.last_basis = (
                    (
                        [i for i, st_i in enumerate(basis.col_status) if st_i == basic],
                        [k for k, st_k in enumerate(basis.row_status) if st_k != basic],
                    )
                    if basis.valid
                    else None
                )
                return 0, float(h.getInfo().objective_function_value), x, y
            if st == hp.HighsModelStatus.kInfeasible:
                return 2, np.inf, None, None
            if st == hp.HighsModelStatus.kUnbounded:
                return 3, -np.inf, None, None
            # kUnboundedOrInfeasible and the rest: ask the stateless route.
        if self.rust is not None:
            _LP_SOLVES[0] += 1
            got = self.rust.solve(c)
            if got is not None:
                st_r, fun_r, x_r, y_r, basis_r = got
                self.last_basis = basis_r
                return st_r, fun_r, x_r, y_r
            # Numerical breakdown or a limit: ask the stateless route.
        r = _linprog(c, *self.args)
        if r.status != 0:
            return int(r.status), np.nan, None, None
        parts = []
        if getattr(r, "ineqlin", None) is not None and len(r.ineqlin.marginals):
            parts.append(np.asarray(r.ineqlin.marginals, dtype=float))
        if getattr(r, "eqlin", None) is not None and len(r.eqlin.marginals):
            parts.append(np.asarray(r.eqlin.marginals, dtype=float))
        y = np.concatenate(parts) if parts else np.zeros(0)
        return 0, float(r.fun), r.x, y


#: The Rust LP layer's infinity sentinel (CLAUDE.md "Key Constraints"): a bound at
#: or past it is unbounded. Infinite bounds are clipped to it before the call.
_RUST_INF = 1e20


class _RustLP:
    """``min c.x`` over ``A_ub x <= b_ub, A_eq x == b_eq, bounds`` on the in-house
    simplex (``solve_lp_warm_csc_py``), warm-started from the previous objective's
    basis, as the persistent HiGHS model in :class:`_LP` is.

    The binding solves ``A' z = b, lb <= z <= ub``, so each ``<=`` row gets an explicit
    slack ``s_k in [0, inf)``. Its ``dual`` is the row multiplier ``y`` (``-y >= 0`` on
    an active ``<=`` row, HiGHS's convention), and a ``<=`` row is active exactly when
    its slack is nonbasic. Nothing returned here is trusted: :func:`_exact_bound`
    proves every bound in exact arithmetic, so a wrong answer costs a row, never
    validity.
    """

    def __init__(self, A_ub, b_ub, A_eq, b_eq, bounds) -> None:
        import scipy.sparse as sp

        n = len(bounds)
        m_ub = 0 if A_ub is None or not len(A_ub) else len(A_ub)
        m_eq = 0 if A_eq is None or not len(A_eq) else len(A_eq)
        blocks = []
        if m_ub:
            blocks.append(
                sp.hstack([sp.csr_matrix(np.asarray(A_ub, dtype=float)), sp.identity(m_ub)])
            )
        if m_eq:
            blocks.append(
                sp.hstack(
                    [sp.csr_matrix(np.asarray(A_eq, dtype=float)), sp.csr_matrix((m_eq, m_ub))]
                )
            )
        self.n, self.m_ub, self.m = n, m_ub, m_ub + m_eq
        self.n_tot = n + m_ub
        A = sp.vstack(blocks).tocsc() if blocks else sp.csc_matrix((0, self.n_tot))
        A.eliminate_zeros()
        A.sort_indices()
        self.col_ptr = np.ascontiguousarray(A.indptr, dtype=np.int64)
        self.row_idx = np.ascontiguousarray(A.indices, dtype=np.int64)
        self.vals = np.ascontiguousarray(A.data, dtype=np.float64)
        parts = []
        if m_ub:
            parts.append(np.asarray(b_ub, dtype=float))
        if m_eq:
            parts.append(np.asarray(b_eq, dtype=float))
        self.b = np.ascontiguousarray(np.concatenate(parts) if parts else np.zeros(0))
        lo = [-_RUST_INF if lo_i is None else max(float(lo_i), -_RUST_INF) for lo_i, _ in bounds]
        hi = [_RUST_INF if hi_i is None else min(float(hi_i), _RUST_INF) for _, hi_i in bounds]
        self.lb = np.ascontiguousarray(lo + [0.0] * m_ub, dtype=np.float64)
        self.ub = np.ascontiguousarray(hi + [_RUST_INF] * m_ub, dtype=np.float64)
        self.warm: Optional[tuple[np.ndarray, np.ndarray]] = None

    def solve(self, c) -> Optional[tuple]:
        """``(status, fun, x, y, basis)`` with :class:`_LP`'s status codes and its
        ``last_basis`` layout (basic structural columns, active rows), or ``None``
        when the simplex settled nothing (numerical breakdown, a limit)."""
        from discopt._rust import solve_lp_warm_csc_py

        cz = np.zeros(self.n_tot)
        cz[: self.n] = c
        for start in (self.warm, None) if self.warm is not None else (None,):
            status, x, obj, _it, cs, bv, dual, _ray = solve_lp_warm_csc_py(
                cz, self.m, self.n_tot, self.col_ptr, self.row_idx, self.vals,
                self.b, self.lb, self.ub,
                None if start is None else start[0],
                None if start is None else start[1],
            )  # fmt: skip
            if status == "optimal":
                bv = np.asarray(bv, dtype=np.int64)
                basis = None
                if bv.size == self.m:
                    self.warm = (np.asarray(cs, dtype=np.int8), bv)
                    basic = set(bv.tolist())
                    basis = (
                        sorted(j for j in basic if j < self.n),
                        [k for k in range(self.m_ub) if self.n + k not in basic]
                        + list(range(self.m_ub, self.m)),
                    )
                else:
                    self.warm = None
                return (
                    0,
                    float(obj),
                    np.asarray(x, dtype=float)[: self.n],
                    np.asarray(dual, dtype=float),
                    basis,
                )
            if status == "infeasible":
                return 2, np.inf, None, None, None
            if status == "unbounded":
                return 3, -np.inf, None, None, None
            # Numerical or a limit: a warm start gets one cold retry.
        return None


def _linprog(c, A_ub, b_ub, A_eq, b_eq, bounds):
    from scipy.optimize import linprog

    _LP_SOLVES[0] += 1
    return linprog(
        c,
        A_ub=A_ub if A_ub is not None and len(A_ub) else None,
        b_ub=b_ub if b_ub is not None and len(b_ub) else None,
        A_eq=A_eq if A_eq is not None and len(A_eq) else None,
        b_eq=b_eq if b_eq is not None and len(b_eq) else None,
        bounds=bounds,
        method="highs",
    )


def _split(L: _LocalBlock, widen: float = 0.0):
    """Rows as ``A_ub p <= b_ub`` and ``A_eq p == b_eq`` (equalities widened to two
    inequalities when ``widen > 0``)."""
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for a, s, r in zip(L.A, L.sense, L.b):
        tol = widen * max(1.0, abs(r))
        if s == "<=":
            A_ub.append(a)
            b_ub.append(r + tol)
        elif s == ">=":
            A_ub.append(-a)
            b_ub.append(-r + tol)
        elif widen > 0:
            A_ub.extend([a, -a])
            b_ub.extend([r + tol, -r + tol])
        else:
            A_eq.append(a)
            b_eq.append(r)
    f = lambda x: np.array(x, dtype=float) if x else None  # noqa: E731
    return f(A_ub), f(b_ub), f(A_eq), f(b_eq)


def _option_vertices(L: _LocalBlock, j: Optional[int]) -> Optional[np.ndarray]:
    """Vertices of the exact option polytope in ``v``; ``[]`` if empty, None if
    unbounded or numerically unresolvable."""
    from scipy.linalg import null_space
    from scipy.spatial import HalfspaceIntersection

    n = L.n
    y = np.zeros(L.k)
    if j is not None:
        y[j] = 1.0
    A_ub, b_ub, A_eq, b_eq = _split(L)
    Av_ub = A_ub[:, :n] if A_ub is not None else np.zeros((0, n))
    bv_ub = (b_ub - A_ub[:, n:] @ y) if A_ub is not None else np.zeros(0)
    Av_eq = A_eq[:, :n] if A_eq is not None else np.zeros((0, n))
    bv_eq = (b_eq - A_eq[:, n:] @ y) if A_eq is not None else np.zeros(0)
    # Rows with no continuous term are checks on the selector choice alone.
    keep_ub = np.any(Av_ub != 0, axis=1)
    if np.any(bv_ub[~keep_ub] < -1e-9):
        return np.zeros((0, n))
    keep_eq = np.any(Av_eq != 0, axis=1)
    if np.any(np.abs(bv_eq[~keep_eq]) > 1e-9):
        return np.zeros((0, n))
    Av_ub, bv_ub, Av_eq, bv_eq = Av_ub[keep_ub], bv_ub[keep_ub], Av_eq[keep_eq], bv_eq[keep_eq]
    bounds = [
        (None if not np.isfinite(lo) else lo, None if not np.isfinite(hi) else hi)
        for lo, hi in zip(L.lb, L.ub)
    ]
    # Tight box: emptiness / unboundedness / a feasible point, in 2n LPs.
    lo_t, hi_t, x0 = np.empty(n), np.empty(n), None
    box_lp = _LP(Av_ub, bv_ub, Av_eq, bv_eq, bounds)
    for i in range(n):
        for sgn in (1.0, -1.0):
            c = np.zeros(n)
            c[i] = sgn
            st, fun, x = box_lp.solve(c)
            if st == 2:
                return np.zeros((0, n))
            if st != 0:
                return None
            x0 = x if x0 is None else x0
            if sgn > 0:
                lo_t[i] = fun
            else:
                hi_t[i] = -fun
    assert x0 is not None
    # Halfspaces G v <= h with the tight box included (bounded by construction).
    G = np.vstack([Av_ub, np.eye(n), -np.eye(n)])
    h = np.concatenate([bv_ub, hi_t, -lo_t])
    E, e = Av_eq, bv_eq
    scale = 1.0 + float(np.max(np.abs(np.concatenate([hi_t, lo_t]))))
    for _round in range(3):
        N = null_space(E) if E.shape[0] else np.eye(n)
        d = N.shape[1]
        if d == 0:
            return x0.reshape(1, n)
        Gt = G @ N
        ht = h - G @ x0
        nz = np.linalg.norm(Gt, axis=1) > 1e-12
        Gt, ht, Gr = Gt[nz], ht[nz], G[nz]
        hr = h[nz]
        norms = np.linalg.norm(Gt, axis=1)
        # Chebyshev centre in t-space: max r st Gt t + r |Gt_i| <= ht.
        c = np.zeros(d + 1)
        c[-1] = -1.0
        r = _linprog(
            c, np.hstack([Gt, norms[:, None]]), ht, None, None, [(None, None)] * d + [(0, None)]
        )
        if r.status != 0:
            return None
        if r.x[-1] > 1e-9 * scale:
            t0 = r.x[:d]
            break
        # Lower-dimensional: move the implicit equalities into E and retry.
        implicit = []
        slack_lp = _LP(Gt, ht, None, None, [(None, None)] * d)
        for i in range(Gt.shape[0]):
            st, fun, _x = slack_lp.solve(Gt[i])
            if st != 0:
                return None
            if ht[i] - fun <= 1e-9 * scale:
                implicit.append(i)
        if not implicit:
            return None
        E = np.vstack([E, Gr[implicit]])
        e = np.concatenate([e, hr[implicit]])
    else:
        return None
    if d == 1:
        pts = []
        seg_lp = _LP(Gt, ht, None, None, [(None, None)])
        for sgn in (1.0, -1.0):
            st, _fun, x = seg_lp.solve(np.array([sgn]))
            if st != 0 or x is None:
                return None
            pts.append(x)
        T = np.array(pts)
    else:
        hs = HalfspaceIntersection(np.hstack([Gt, -ht[:, None]]), t0)
        T = hs.intersections
    V = x0 + T @ N.T
    return np.unique(np.round(V, 12), axis=0)


def _candidate_directions(points: np.ndarray) -> Optional[np.ndarray]:
    """Facet normals of ``conv(points)`` and both signs of its affine equalities."""
    from scipy.spatial import ConvexHull, QhullError

    c = points.mean(axis=0)
    X = points - c
    U, s, _ = np.linalg.svd(X.T, full_matrices=True)
    tol = 1e-9 * max(1.0, float(s[0]) if s.size else 1.0)
    d = int(np.sum(s > tol))
    dirs = [U[:, i] for i in range(d, U.shape[1])]
    dirs += [-u for u in dirs]
    if d == 1:
        dirs += [U[:, 0], -U[:, 0]]
    elif d >= 2:
        if d > MAX_DIM:
            return None
        Q = X @ U[:, :d]
        try:
            hull = ConvexHull(Q)
        except QhullError:
            try:
                hull = ConvexHull(Q, qhull_options="QJ")
            except QhullError:
                return None
        if hull.equations.shape[0] > MAX_FACETS:
            return None
        dirs += [U[:, :d] @ eq[:-1] for eq in hull.equations]
    if not dirs:
        return np.zeros((0, points.shape[1]))
    D = np.array(dirs)
    D /= np.max(np.abs(D), axis=1, keepdims=True)
    D[np.abs(D) < 1e-9] = 0.0
    return np.unique(np.round(D, 9), axis=0)


def _box(L: _LocalBlock, widen: float, j: Optional[int], relaxed_y: bool):
    out = []
    for lo, hi in zip(L.lb, L.ub):
        lo2 = None if not np.isfinite(lo) else lo - widen * max(1.0, abs(lo))
        hi2 = None if not np.isfinite(hi) else hi + widen * max(1.0, abs(hi))
        out.append((lo2, hi2))
    for i in range(L.k):
        if relaxed_y:
            out.append((0.0, 1.0))
        elif j == i:
            # Past 1 as well: an NLP solver may return a selector just outside its
            # box (Ipopt's bound_relax_factor) and the solve reports that point as
            # returned; the rows must hold there too (#2594 review, item 3).
            out.append((1.0 - INT_TOL, 1.0 + INT_TOL))
        else:
            out.append((-INT_TOL, INT_TOL))
    return out


def _finite(v: Any) -> bool:
    return v is not None and bool(np.isfinite(v))


def _round_up(q: Any) -> float:
    """The smallest float ``>= q`` (``q`` a :class:`fractions.Fraction`)."""
    from fractions import Fraction

    f = float(q)
    if Fraction(f) < q:
        f = float(np.nextafter(f, np.inf))
    return f


def _exact_bound(alpha, A, b, bounds, lam) -> tuple[Optional[Any], dict[int, Any]]:
    """Weak duality in exact rational arithmetic.

    For any ``lam >= 0`` and ``r = alpha - A^T lam``, every ``p`` with ``A p <= b``
    and ``p`` in ``bounds`` has ``alpha.p = lam.(A p) + r.p <= lam.b +
    sum_i max(r_i lo_i, r_i hi_i)``. Each product and sum is a
    :class:`fractions.Fraction` of the float data as stored, so the bound holds
    exactly, not to a tolerance (Neumaier and Shcherbina 2004 obtain the same with
    directed rounding). ``lam`` may be inexact or wrong-signed; it is clipped to
    ``lam >= 0`` and the residual pays for any error.

    Returns ``(bound, {})``, or ``(None, unpaid)`` where ``unpaid`` maps each column
    whose residual sign needs an infinite bound to that residual. ``alpha = 0``
    gives a Farkas test: a bound below zero proves the set empty.
    """
    from fractions import Fraction

    if isinstance(lam, dict):
        lam_q = {int(k): v for k, v in lam.items() if v > 0}
    elif lam is not None:
        lam_q = {int(k): Fraction(float(lam[k])) for k in np.nonzero(np.asarray(lam) > 0)[0]}
    else:
        lam_q = {}
    r = [Fraction(float(v)) for v in alpha]
    total = Fraction(0)
    for k, lk in lam_q.items():
        total += lk * Fraction(float(b[k]))
        row = A[k]
        for i in np.nonzero(row)[0]:
            r[i] -= lk * Fraction(float(row[i]))
    unpaid: dict[int, Any] = {}
    for i, ri in enumerate(r):
        if ri == 0:
            continue
        lo, hi = bounds[i]
        lim = hi if ri > 0 else lo
        if not _finite(lim):
            unpaid[i] = ri
            continue
        total += ri * Fraction(float(lim))
    return (None, unpaid) if unpaid else (total, {})


def _exact_solve(M: list[list[Any]], rhs: list[Any]) -> Optional[list[Any]]:
    """A solution of ``M z = rhs`` in :class:`fractions.Fraction` (free unknowns
    zero), or None if inconsistent. Gaussian elimination; the systems here are
    tiny (at most ``MAX_CONT + MAX_OPTIONS`` equations)."""
    if not M:
        return []
    ncol = len(M[0])
    T = [list(row) + [v] for row, v in zip(M, rhs)]
    piv_cols: list[int] = []
    row = 0
    for col in range(ncol):
        p = next((i for i in range(row, len(T)) if T[i][col] != 0), None)
        if p is None:
            continue
        T[row], T[p] = T[p], T[row]
        pv = T[row][col]
        T[row] = [v / pv for v in T[row]]
        for i in range(len(T)):
            if i != row and T[i][col] != 0:
                f = T[i][col]
                T[i] = [vi - f * vr for vi, vr in zip(T[i], T[row])]
        piv_cols.append(col)
        row += 1
        if row == len(T):
            break
    if any(T[i][ncol] != 0 for i in range(row, len(T))):
        return None
    z = [T[0][ncol] * 0] * ncol
    for i, col in enumerate(piv_cols):
        z[col] = T[i][ncol]
    return z


def _basis_multipliers(alpha, A, basis) -> Optional[dict[int, Any]]:
    """The LP's optimal basis, re-solved in exact arithmetic: multipliers on the
    nonbasic (active) rows with ``alpha_i = sum_k lam_k A[k, i]`` exactly on every
    basic column, so no rounding residual is left on a basic column (where an
    unbounded column normally sits)."""
    from fractions import Fraction

    if A is None or basis is None:
        return None
    basic_cols, active_rows = basis
    if not active_rows:
        return None
    M = [[Fraction(float(A[k][i])) for k in active_rows] for i in basic_cols]
    lam = _exact_solve(M, [Fraction(float(alpha[i])) for i in basic_cols])
    if lam is None:
        return None
    return {k: v for k, v in zip(active_rows, lam)}


class _Option:
    """One option's tolerance-widened set ``{A p <= b, p in bounds}`` (see the
    module docstring) with an LP over it and, once settled, whether it is
    *proven* empty."""

    def __init__(self, L: _LocalBlock, j: Optional[int]) -> None:
        self.A, self.b, _, _ = _split(L, widen=FEAS_TOL)
        self.bounds = _box(L, FEAS_TOL, j, relaxed_y=False)
        self.lp = _LP(self.A, self.b, None, None, self.bounds)
        self._empty: Optional[bool] = None
        self._settled = False

    def proven_empty(self) -> Optional[bool]:
        """True if a Farkas certificate proves the set empty, False if an LP found
        a point in it, None if neither could be established."""
        if self._settled:
            return self._empty
        self._settled = True
        st, _fun, _x = self.lp.solve(np.zeros(len(self.bounds)))
        if st == 0:
            self._empty = False
            return False
        if st != 2 or self.A is None:
            return None
        # Phase 1, min t st A p - t <= b, t >= 0: its row multipliers are the
        # Farkas multipliers of the original system.
        m = self.A.shape[0]
        A1 = np.hstack([self.A, -np.ones((m, 1))])
        lp1 = _LP(A1, self.b, None, None, list(self.bounds) + [(0.0, None)])
        c = np.zeros(A1.shape[1])
        c[-1] = 1.0
        st1, fun1, _x1, y = lp1.solve_with_duals(c)
        if st1 != 0 or y is None or not fun1 > 0:
            return None
        zero = np.zeros(self.A.shape[1])
        for lam in (np.maximum(0.0, -y), np.maximum(0.0, y)):
            ub, _unpaid = _exact_bound(zero, self.A, self.b, self.bounds, lam)
            if ub is not None and ub < 0:
                self._empty = True
                return True
        return None

    def bound(self, alpha: np.ndarray) -> tuple[bool, Optional[Any], dict[int, Any]]:
        """``(resolved, bound, unpaid)``: a proven upper bound on ``max alpha.p``
        (a Fraction), or the unpaid residuals of the best multipliers found.
        ``resolved`` is False when the LP itself gave no answer."""
        st, _fun, _x, y = self.lp.solve_with_duals(-alpha)
        if st != 0 or y is None:
            return False, None, {}
        cands: list[Any] = []
        exact = _basis_multipliers(alpha, self.A, self.lp.last_basis)
        if exact is not None:
            cands.append(exact)
        cands += [np.maximum(0.0, -y), np.maximum(0.0, y)]
        best = None
        first_unpaid: Optional[dict[int, Any]] = None
        for lam in cands:
            ub, unpaid = _exact_bound(alpha, self.A, self.b, self.bounds, lam)
            if ub is not None:
                best = ub if best is None or ub < best else best
            elif first_unpaid is None:
                first_unpaid = unpaid
        if best is not None:
            return True, best, {}
        return True, None, first_unpaid or {}


def _widened_options(L: _LocalBlock) -> list[_Option]:
    return [_Option(L, j) for j in _options(L)]


#: Rounds of coefficient tilting :func:`_certify` tries before giving up on a row.
MAX_TILT_ROUNDS = 8
#: A row whose coefficients would tilt by more than this (relative to its largest
#: coefficient) is dropped instead: the tilt pays for the LP basis's dual
#: infeasibility, which HiGHS keeps below its 1e-7 dual feasibility tolerance.
MAX_TILT = 1e-6


def _certify(options: list[_Option], alpha: np.ndarray) -> Optional[tuple[np.ndarray, float]]:
    """A row ``alpha'.p <= rhs`` valid on the union of the tolerance-widened
    options, with ``rhs`` *proven*: each option is proven empty (Farkas) or bounded
    by :func:`_exact_bound`. None if no proof is found.

    ``alpha'`` is ``alpha`` *tilted*: the exact residual of the LP's multipliers can
    be nonzero on a column with no finite bound in that direction (a degenerate
    optimum leaves 1e-17 after rounding; a basis within HiGHS's dual feasibility
    tolerance leaves up to about 1e-10), and no bound can pay for it. Moving that
    coefficient by the residual, rounded away from the infinite side, zeroes or
    flips it, so the row is provable again; the LP is then re-solved with the
    tilted row. A total tilt above :data:`MAX_TILT` drops the row. The tilted row
    is the row the model receives, and it is proven as stored.
    """
    a = np.array(alpha, dtype=float)
    scale = float(np.max(np.abs(a))) if a.size else 1.0
    for _round in range(MAX_TILT_ROUNDS):
        if float(np.max(np.abs(a - alpha))) > MAX_TILT * scale:
            return None
        best = None
        need: dict[int, Any] = {}
        for opt in options:
            empty = opt.proven_empty()
            if empty is None:
                return None
            if empty:
                continue
            resolved, ub, unpaid = opt.bound(a)
            if not resolved:
                return None
            if ub is None:
                if not unpaid:
                    return None
                for i, ri in unpaid.items():
                    prev = need.get(i)
                    if prev is not None and (prev > 0) != (ri > 0):
                        return None  # one option wants it lower, another higher
                    if prev is None or abs(ri) > abs(prev):
                        need[i] = ri
            elif best is None or ub > best:
                best = ub
        if not need:
            return (a, _round_up(best)) if best is not None else None
        from fractions import Fraction

        for i, ri in need.items():
            target = Fraction(float(a[i])) - ri
            v = float(target)
            if ri > 0 and Fraction(v) > target:
                v = float(np.nextafter(v, -np.inf))
            elif ri < 0 and Fraction(v) < target:
                v = float(np.nextafter(v, np.inf))
            a[i] = v
    return None


def _block_relaxation_lp(L: _LocalBlock) -> _LP:
    """The block's own big-M LP relaxation (rows, bounds, ``0 <= y <= 1``, selector)."""
    A_ub, b_ub, A_eq, b_eq = _split(L)
    ones = np.concatenate([np.zeros(L.n), np.ones(L.k)])
    if L.eq:
        A_eq = ones[None, :] if A_eq is None else np.vstack([A_eq, ones])
        b_eq = np.array([1.0]) if b_eq is None else np.append(b_eq, 1.0)
    else:
        A_ub = ones[None, :] if A_ub is None else np.vstack([A_ub, ones])
        b_ub = np.array([1.0]) if b_ub is None else np.append(b_ub, 1.0)
    return _LP(A_ub, b_ub, A_eq, b_eq, _box(L, 0.0, None, relaxed_y=True))


def _relaxation_max(lp: _LP, alpha: np.ndarray) -> float:
    """``max alpha.p`` over the block relaxation; inf if unbounded."""
    st, fun, _x = lp.solve(-alpha)
    if st == 3:
        return np.inf
    if st != 0:
        return -np.inf  # cannot tell: treat as "cuts nothing"
    return -fun


def block_cuts(L: _LocalBlock) -> tuple[list[tuple[np.ndarray, float]], Optional[str]]:
    """Hull cuts ``alpha.p <= rhs`` for one local block, or ``([], reason)``."""
    pts = []
    for j in _options(L):
        Vj = _option_vertices(L, j)
        if Vj is None:
            return [], "option_unbounded_or_unresolved"
        if Vj.shape[0] == 0:
            continue
        y = np.zeros((Vj.shape[0], L.k))
        if j is not None:
            y[:, j] = 1.0
        pts.append(np.hstack([Vj, y]))
    if len(pts) < 2:
        return [], "fewer_than_two_feasible_options"
    P = np.vstack(pts)
    D = _candidate_directions(P)
    if D is None:
        return [], "hull_too_complex"
    relax_lp = _block_relaxation_lp(L)
    scored = []
    for alpha in D:
        est = float(np.max(P @ alpha))  # exact-hull support, uncertified
        relax = _relaxation_max(relax_lp, alpha)
        viol = relax - est
        if viol > MIN_VIOLATION * (1.0 + abs(est)):
            scored.append((viol, alpha))
    scored.sort(key=lambda t: -t[0])
    cuts = []
    options = _widened_options(L) if scored else []
    for _viol, alpha in scored[:MAX_CUTS_PER_BLOCK]:
        row = _certify(options, alpha)
        if row is None:
            continue
        alpha_c, rhs = row
        # The vertices are points of the exact options: a row they violate is wrong.
        if float(np.max(P @ alpha_c)) > rhs:
            return [], "certification_contradicts_vertices"
        cuts.append((alpha_c, rhs))
    return cuts, None if cuts else "no_cut_beyond_relaxation"


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #


def _block_outside_hull(L: _LocalBlock, v: np.ndarray, y: np.ndarray) -> bool:
    """Could a hull row of this block be violated at ``(v, y)``? False only when
    ``(v, y)`` is proven (to LP precision) within the block's disjunctive hull.

    The disaggregated (extended) formulation with the selector weights fixed to
    ``y``: option ``j`` gets its own copy ``w_j`` of the continuous columns, with
    ``A_v w_j <= (b - A_y e_j) y_j`` and ``lb y_j <= w_j <= ub y_j``, and
    ``min s`` st ``|sum_j w_j - v| <= s``. Every hull row is valid on the options
    and normalized to ``max |alpha| = 1``, so at a point within ``s`` of the hull
    (in ``v``, with ``y`` exact) it is violated by at most ``n s``; below
    ``SEPARATION_TOL / (2 n)`` none can reach the separation threshold, and the
    block's geometry is not needed. Every doubt (``y`` off its simplex by more
    than rounding, an unresolved LP) answers True, so this only ever skips work
    whose rows could not have been selected.
    """
    k = L.k
    lam = [float(y[j]) for j in range(k)]
    off = 1.0 - float(np.sum(y))
    if L.eq:
        if abs(off) > 1e-12:
            return True
    else:
        lam.append(off)
    if any(l_j < -1e-12 or l_j > 1.0 + 1e-12 for l_j in lam):
        return True
    lam = [min(1.0, max(0.0, l_j)) for l_j in lam]
    options = _options(L)
    n, K = L.n, len(options)
    A_ub, b_ub, A_eq, b_eq = _split(L)
    rows_ub: list[np.ndarray] = []
    rhs_ub: list[float] = []
    rows_eq: list[np.ndarray] = []
    rhs_eq: list[float] = []
    nv = n * K + 1
    for o, j in enumerate(options):
        ysel = np.zeros(k)
        if j is not None:
            ysel[j] = 1.0
        for A, bb, rows, rhs in ((A_ub, b_ub, rows_ub, rhs_ub), (A_eq, b_eq, rows_eq, rhs_eq)):
            if A is None:
                continue
            for a, b_i in zip(A, bb):
                row = np.zeros(nv)
                row[o * n : (o + 1) * n] = a[:n]
                rows.append(row)
                rhs.append((b_i - float(a[n:] @ ysel)) * lam[o])
    for i in range(n):
        for sgn in (1.0, -1.0):
            row = np.zeros(nv)
            row[i : n * K : n] = sgn
            row[-1] = -1.0
            rows_ub.append(row)
            rhs_ub.append(sgn * float(v[i]))
    bounds = []
    for o in range(K):
        for i in range(n):
            lo = L.lb[i] * lam[o] if np.isfinite(L.lb[i]) else None
            hi = L.ub[i] * lam[o] if np.isfinite(L.ub[i]) else None
            bounds.append((lo, hi))
    bounds.append((0.0, None))
    c = np.zeros(nv)
    c[-1] = 1.0
    lp = _LP(
        np.array(rows_ub),
        np.array(rhs_ub),
        np.array(rows_eq) if rows_eq else None,
        np.array(rhs_eq) if rows_eq else None,
        bounds,
    )
    st, fun, _x = lp.solve(c)
    if st != 0:
        return True
    return bool(fun > SEPARATION_TOL / (2.0 * max(1, n)))


def _global_cuts(blk: _Block, local: list[tuple[np.ndarray, float]]) -> list[HullCut]:
    """A block's local rows on the model's flat columns."""
    cols_local = blk.V + blk.group
    out = []
    for alpha, rhs in local:
        nz = np.nonzero(alpha)[0]
        out.append(
            HullCut(
                cols=tuple(int(cols_local[i]) for i in nz),
                coefs=tuple(float(alpha[i]) for i in nz),
                rhs=float(rhs),
            )
        )
    return out


def compute_hull_cuts(
    model: Any,
    *,
    deadline: Optional[Callable[[], bool]] = None,
    max_lp_solves: int = MAX_LP_SOLVES,
) -> tuple[list[HullCut], HullReport]:
    """All hull cuts for ``model``'s selector blocks, on its flat columns.

    Checked before each block that is not a cache hit: ``deadline`` (the solve's
    abandon hook: *when* the solve stops) and the deterministic work budget
    ``max_lp_solves`` (*how much* this stage does, the same on every machine,
    #912). Stopping early keeps the cuts already computed: each row is valid on
    its own, so a partial set is a weaker relaxation, never an unsound one.
    """
    t0 = time.perf_counter()
    _LP_SOLVES[0] = 0
    blocks, rows, (_cols, lb, ub), rep = find_blocks(model)
    cache: dict[tuple, tuple[list[tuple[np.ndarray, float]], Optional[str]]] = {}
    cuts: list[HullCut] = []
    for blk in blocks:
        L = _local(blk, rows, lb, ub)
        sig = _signature(L)
        if sig not in cache and (
            (deadline is not None and deadline()) or _LP_SOLVES[0] >= max_lp_solves
        ):
            rep.abandoned = True
            break
        # The signature sorts rows, so a cache hit may list them in another order;
        # the cuts are in (V, group) coordinates, which the signature fixes.
        if sig not in cache:
            cache[sig] = block_cuts(L)
        local, reason = cache[sig]
        if reason is not None:
            rep.skipped[reason] += 1
            continue
        rep.n_blocks_with_cuts += 1
        cuts.extend(_global_cuts(blk, local))
    rep.n_distinct = len(cache)
    rep.n_cuts = len(cuts)
    rep.n_lp_solves = _LP_SOLVES[0]
    rep.seconds = time.perf_counter() - t0
    rep.skipped = dict(rep.skipped)
    return cuts, rep


def _with_rows(model: Any, cols: list[Any], cuts: list[HullCut]) -> Any:
    """A shallow copy of ``model`` with ``cuts`` appended as ``_bigm_hull<i>`` rows."""
    import copy as _copy

    from discopt.modeling.core import Constraint

    new_constraints = list(model._constraints)
    for i, cut in enumerate(cuts):
        expr = sum(coef * cols[c] for c, coef in zip(cut.cols, cut.coefs))
        con = expr <= cut.rhs
        new_constraints.append(
            Constraint(body=con.body, sense=con.sense, rhs=con.rhs, name=f"{ROW_PREFIX}{i}")
        )
    new_model = _copy.copy(model)
    new_model._constraints = new_constraints
    setattr(new_model, "_convexity_classification_cache", None)
    return new_model


def _relaxation_point(
    model: Any, max_wall: Optional[float], start: Optional[np.ndarray] = None
) -> Optional[np.ndarray]:
    """The continuous relaxation's solution (integrality dropped), or None.

    The same solve the convex-MINLP route starts from (``oa._decompose_model`` +
    ``oa._solve_nlp_relaxation``). On a nonconvex model it is a local solution; the
    point only *selects* rows (each row is valid by construction), so a local point
    can cost strength, never soundness. ``start`` warm-starts the interior point
    method (the previous round's point: measured 2.4 to 0.5 s on rsyn0830m03m).
    """
    from discopt.solvers.oa import _decompose_model, _solve_nlp_relaxation

    # The point needs the evaluator and the box only; the OA convexity mask is
    # never read here, and classifying it cost ~200 s on routingdelay_bigm.
    decomp = _decompose_model(model, classify_convexity=False)
    if np.any(decomp.lb > decomp.ub):
        return None  # a linear row empties an integer column: no relaxation point
    x0 = None
    if start is not None and np.shape(start) == np.shape(decomp.lb):
        x0 = np.clip(np.asarray(start, dtype=float), decomp.lb, decomp.ub)
    x, _obj = _solve_nlp_relaxation(
        decomp.evaluator, decomp.lb, decomp.ub, "ipm", initial_point=x0, max_wall_time=max_wall
    )
    if x is None:
        return None
    x = np.asarray(x, dtype=float).ravel()
    return x if np.all(np.isfinite(x)) else None


def _violated(cuts: list[HullCut], x: np.ndarray) -> list[int]:
    out = []
    for i, cut in enumerate(cuts):
        lhs = sum(c * x[j] for j, c in zip(cut.cols, cut.coefs))
        if lhs - cut.rhs > SEPARATION_TOL * (1.0 + abs(cut.rhs)):
            out.append(i)
    return out


def _all_linear(model: Any) -> bool:
    """Whether the continuous relaxation of ``model`` is an LP. Read off the same repr
    as :func:`_linear_rows`, so call it only after that succeeded."""
    from discopt._repr_cache import readonly_model_repr

    rep = readonly_model_repr(model)
    return bool(rep.is_objective_linear()) and all(
        rep.is_constraint_linear(i) for i in range(int(rep.n_constraints))
    )


def _offers_a_row(
    local_blocks: list[Any],
    cache: dict[tuple, tuple[list[tuple[np.ndarray, float]], Optional[str]]],
    deadline: Optional[Callable[[], bool]],
    max_lp_solves: int,
) -> Optional[bool]:
    """Whether any block has a hull row to select (#2894); None when undecided.

    The relaxation point only selects among the rows the blocks offer, so with none
    on offer the pass returns the model unchanged whatever the point is, and solving
    for it is pure cost. That NLP is the pass's one step without a size bound: on the
    seven MINLPLib ``crudeoil_lee*`` models of #2894 it ran 12 to 30 s of a 30 s
    solve to its iteration cap, and the blocks (16 small LP families, 0.3 to 0.5 s)
    offer nothing. Stops at the first block with a row and fills ``cache``, so a
    block computed here is not computed again. None (budget or deadline) means the
    caller goes on as if this had not run.
    """
    for L in local_blocks:
        sig = _signature(L)
        if sig not in cache:
            if (deadline is not None and deadline()) or _LP_SOLVES[0] >= max_lp_solves:
                return None
            cache[sig] = block_cuts(L)
        local, reason = cache[sig]
        if reason is None and local:
            return True
    return False


#: Attribute the pass sets on the model it returns: its last relaxation point,
#: a warm start for the route's own root relaxation solve (a hint only).
RELAXATION_HINT = "_relaxation_warm_start"


def add_hull_cuts(
    model: Any,
    *,
    deadline: Optional[Callable[[], bool]] = None,
    solve_deadline: Optional[float] = None,
    max_lp_solves: int = MAX_LP_SOLVES,
    separate: bool = True,
) -> tuple[Any, HullReport]:
    """Return ``model`` with hull rows appended, or ``model`` itself if none.

    ``separate=True`` (what the solve uses) adds only the pool rows violated at
    the continuous relaxation's solution, re-solving the relaxation with them for up
    to :data:`MAX_SEPARATION_ROUNDS` rounds. Measured (``performance-plan.md`` §158):
    a row the rest of the model already implies costs LP work at every node and
    moves no bound; on slay/clay none of the pool was violated at the relaxation
    optimum and adding all of it lost two certificates and slowed slay 1.4-2x,
    while rsyn, batchs, csched1a and hda had 9-67% of their pool violated.
    With no relaxation point the pass adds nothing (``no_relaxation_point``), and with
    no row on offer from any block a nonlinear relaxation is not solved for its point
    (``no_row_on_offer``, :func:`_offers_a_row`). An all-linear model skips that check:
    its relaxation costs less than the blocks do (``2122_p2``: the pass took 1.2 s of a
    2.5 s solve with the check, 0.4 s without).
    ``separate=False`` adds the whole pool (tests, and the measurement above).

    Each round's relaxation solve is warm-started from the previous point, and
    the last point is left on the returned model as :data:`RELAXATION_HINT`, which
    the convex-MINLP route uses to warm-start its own root relaxation (it solves
    the model with every chosen row, which no round here has solved). A hint
    changes where an interior point method starts, never what is valid.

    ``deadline`` is the solve's abandon hook and ``solve_deadline`` its absolute
    end (``time.perf_counter()`` scale); a relaxation solve may use all of what is
    left, never a carved fraction (#912). The pool's work is bounded by
    ``max_lp_solves``.

    A shallow copy with a fresh ``_constraints`` list, as the other pre-solve
    rewrites build it (``soc_rewrite``, ``objective_epigraph``): the caller's model
    and its constraint objects are never mutated, and the variables are shared, so
    the solution vector keeps its layout.
    """
    t0 = time.perf_counter()
    if not separate:
        whole, rep = compute_hull_cuts(model, deadline=deadline, max_lp_solves=max_lp_solves)
        rep.n_pool = rep.n_cuts
        if not whole:
            return model, rep
        all_cols, *_ = _flat_columns(model)
        return _with_rows(model, all_cols, whole), rep

    _LP_SOLVES[0] = 0
    blocks, rows, (cols, lb, ub), rep = find_blocks(model)
    if not blocks:
        rep.seconds = time.perf_counter() - t0
        rep.skipped = dict(rep.skipped)
        return model, rep
    local_blocks = [_local(blk, rows, lb, ub) for blk in blocks]
    cache: dict[tuple, tuple[list[tuple[np.ndarray, float]], Optional[str]]] = {}
    # Rows by (block, row-in-block), so the chosen rows come out in block order
    # whatever round computed them.
    pool: dict[tuple[int, int], HullCut] = {}
    computed: set[int] = set()
    taken: set[tuple[int, int]] = set()
    last_x: Optional[np.ndarray] = None
    current = model
    stop = False
    offers: Optional[bool] = None
    if not _all_linear(model):
        offers = _offers_a_row(
            local_blocks, cache, deadline, min(MAX_OFFER_LP_SOLVES, max_lp_solves)
        )
    rep.n_offer_lp_solves = _LP_SOLVES[0]
    # The separation loop keeps its own full budget, so it picks the rows it always did.
    _LP_SOLVES[0] = 0
    if offers is False:
        for L in local_blocks:
            reason = cache[_signature(L)][1]
            if reason is not None:
                rep.skipped[reason] += 1
        rep.n_distinct = len(cache)
        rep.skipped["no_row_on_offer"] = len(blocks)
        rep.seconds = time.perf_counter() - t0
        rep.skipped = dict(rep.skipped)
        return model, rep
    for _round in range(MAX_SEPARATION_ROUNDS):
        if deadline is not None and deadline():
            rep.abandoned = True
            break
        left = None if solve_deadline is None else solve_deadline - time.perf_counter()
        if left is not None and left <= 0.0:
            rep.abandoned = True
            break
        x = _relaxation_point(current, left, start=last_x)
        if x is None or x.size < len(cols):
            if _round == 0:
                rep.skipped["no_relaxation_point"] = rep.skipped.get("no_relaxation_point", 0) + 1
            break
        last_x = x
        xv = x[: len(cols)]
        # Geometry only for the blocks the point lies outside of (lazy pool):
        # a block whose hull contains the point has no row to select.
        for bi, (blk, L) in enumerate(zip(blocks, local_blocks)):
            if bi in computed:
                continue
            if (deadline is not None and deadline()) or _LP_SOLVES[0] >= max_lp_solves:
                rep.abandoned = True
                stop = True
                break
            if not _block_outside_hull(L, xv[list(blk.V)], xv[list(blk.group)]):
                continue
            computed.add(bi)
            sig = _signature(L)
            if sig not in cache:
                cache[sig] = block_cuts(L)
            local, reason = cache[sig]
            if reason is not None:
                rep.skipped[reason] += 1
                continue
            rep.n_blocks_with_cuts += 1
            for li, cut in enumerate(_global_cuts(blk, local)):
                pool[(bi, li)] = cut
        keys = [key for key in pool if key not in taken]
        new = [keys[i] for i in _violated([pool[key] for key in keys], xv)]
        rep.n_rounds += 1
        if not new or stop:
            taken.update(new)
            break
        taken.update(new)
        current = _with_rows(model, cols, [pool[key] for key in sorted(taken)])
    chosen = [pool[key] for key in sorted(taken)]
    rep.skipped["point_inside_hull"] = len(blocks) - len(computed)
    rep.n_distinct = len(cache)
    rep.n_pool = len(pool)
    rep.n_lp_solves = _LP_SOLVES[0]
    rep.n_cuts = len(chosen)
    rep.seconds = time.perf_counter() - t0
    rep.skipped = dict(rep.skipped)
    logger.info(
        "bigm hull: %d of %d pool row(s) on %d of %d block(s) (%d distinct, %d LP "
        "solves), %d round(s), %.2fs; skipped %s",
        rep.n_cuts,
        rep.n_pool,
        rep.n_blocks_with_cuts,
        rep.n_blocks,
        rep.n_distinct,
        rep.n_lp_solves,
        rep.n_rounds,
        rep.seconds,
        rep.skipped,
    )
    if not chosen:
        return model, rep
    out = _with_rows(model, cols, chosen)
    if last_x is not None:
        setattr(out, RELAXATION_HINT, last_x)
    return out, rep


def strip_duals(result: Any) -> None:
    """Drop the added rows' multipliers from ``result.constraint_duals``: the caller
    did not write those rows, so they have no row to report a dual for."""
    duals = getattr(result, "constraint_duals", None)
    if isinstance(duals, dict) and any(str(k).startswith(ROW_PREFIX) for k in duals):
        result.constraint_duals = {
            k: v for k, v in duals.items() if not str(k).startswith(ROW_PREFIX)
        }


__all__ = [
    "FLAG",
    "ROW_PREFIX",
    "HullCut",
    "HullReport",
    "add_hull_cuts",
    "compute_hull_cuts",
    "enabled",
    "strip_duals",
    "RELAXATION_HINT",
    "find_blocks",
]
