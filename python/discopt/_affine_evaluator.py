"""Exact row and objective evaluation of an all-affine model, with no evaluator build.

#1743. After the HiGHS LP route has solved a model, four consumers re-read it:
dual recovery (``solver._matched_row_constraint_duals``), the certified-incumbent
backstop (#1561), incumbent repair (#1537 E) and objective reconciliation. The
last three used to build a general NLP evaluator -- the POUNCE tape, or, when the
model is past the tape's node cap, the JAX evaluator, whose trace over a 1M-term
per-element transport LP did not finish in 700 s after HiGHS had solved it.

They need very little of it: row values, the row Jacobian, the row map and the
objective value. For a model whose objective and constraints are all affine, every
one of those is exact from :func:`discopt._relax.affine_array.affine_of`: ``J`` and
``g(0)`` in the evaluators' own row layout, and the objective as ``c x + c0``.
That costs O(nnz) and no tape or trace.

Nothing here is an approximation of the evaluator it replaces: the Jacobian of an
affine map is constant, the row map is the same lazy constraints in the same
order, and the values differ from a tape's only by summation order (round-off).
A model that is not all-affine is declined (``None``) and the caller builds the
evaluator as before.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

from discopt.modeling.core import Constraint, Model, ObjectiveSense


def _csr_rows(A: Any, n_cols: int) -> Any:
    """``A`` as canonical CSR (sorted, duplicates summed), at most ``n_cols`` columns."""
    M = sp.csr_matrix(A, dtype=np.float64)
    if M.shape[1] > n_cols:
        M = M[:, :n_cols].tocsr()
    M.sum_duplicates()
    M.sort_indices()
    return M


def affine_constraint_rows(
    model: Model, n_orig: int, memo: Optional[dict] = None
) -> Optional[tuple[Any, np.ndarray, list[tuple[int, int, Any]]]]:
    """``(J, g(0), row_map)`` of an all-affine constraint set, or ``None`` (#1720).

    Read off :func:`discopt._relax.affine_array.affine_of`: exact, sparse, O(nnz),
    and in the evaluator's row layout -- one row per element of each body in C
    order, constraints in ``model._constraints`` order -- so ``row_map`` has the
    shape :meth:`constraint_row_map` returns. ``None`` when any body is not affine;
    the caller then uses an evaluator.

    Builder-resident rows (#840: ``add_linear_constraints`` and the
    ``Model.constraint`` linear fast path) follow, one scalar row each, read off
    their retained CSR blocks (#1743). Before, any such row declined the whole
    walk, and a per-element 1000x1000 transport LP -- past the tape's node cap --
    fell through to a JAX evaluator trace over 1M terms after HiGHS had solved it.
    The rows are named by the same lazy constraints both evaluators list after
    ``model._constraints``, and each body is the one
    :func:`discopt.modeling.core._builder_row_constraint` builds: ``a x - b`` for
    ``<=``/``==``, ``b - a x`` (sense ``<=``) for ``>=``.
    """
    from discopt._relax.affine_array import NotAffineError, affine_of, scalar_linear_of

    # One memo for every row (#1987): the bodies share their variable and element
    # nodes, which a per-row walk rebuilt as a sparse matrix once per row.
    if memo is None:
        memo = {}
    blocks = []
    row_map: list[tuple[int, int, Any]] = []
    start = 0
    # Scalar linear rows (the ``.nl`` shape) skip the per-node sparse algebra and
    # are assembled as one COO block per run of such rows (highs-parity P2.0).
    s_rows: list[np.ndarray] = []
    s_cols: list[np.ndarray] = []
    s_vals: list[np.ndarray] = []
    s_b: list[float] = []

    def _flush_scalar() -> None:
        if not s_b:
            return
        k = len(s_b)
        M = sp.csr_matrix(
            (np.concatenate(s_vals), (np.concatenate(s_rows), np.concatenate(s_cols))),
            shape=(k, n_orig),
        )
        blocks.append((M, np.asarray(s_b, dtype=np.float64)))
        for buf in (s_rows, s_cols, s_vals, s_b):
            buf.clear()

    try:
        for con in model._constraints:
            if not isinstance(con, Constraint):
                continue
            lin = scalar_linear_of(con.body, model._flat_var_offset, n_orig, elements=True)
            if lin is not None:
                cols, vals, b0 = lin
                s_rows.append(np.full(cols.shape[0], len(s_b), dtype=np.int64))
                s_cols.append(cols)
                s_vals.append(vals)
                s_b.append(b0)
                row_map.append((start, start + 1, con))
                start += 1
                continue
            _flush_scalar()
            aff = affine_of(con.body, model._flat_var_offset, n_orig, memo=memo)
            M = aff.M if aff.M is not None else sp.csr_matrix((aff.size, n_orig))
            blocks.append((M, aff.b))
            row_map.append((start, start + aff.size, con))
            start += aff.size
    except NotAffineError:
        return None
    _flush_scalar()
    builder_blocks = getattr(model, "_builder_linear_blocks", None)
    if builder_blocks:
        lazy_rows = [
            c for c in model._builder_linear_constraints(lazy=True) if isinstance(c, Constraint)
        ]
        r = 0
        for A, x, sense, b, _name in builder_blocks:
            A = sp.csr_matrix(A, dtype=np.float64)
            k, n_local = int(A.shape[0]), int(A.shape[1])
            from discopt.export._common import block_columns

            vs, pos, local = block_columns(x)
            starts = np.array([int(model._flat_var_offset(v)) for v in vs], dtype=np.int64)
            flat = starts[pos] + local
            if n_local != flat.size or flat.size and (flat.min() < 0 or flat.max() >= n_orig):
                return None
            if sense not in ("<=", ">=", "=="):
                return None
            M = sp.csr_matrix((A.data, flat[A.indices], A.indptr), shape=(k, n_orig))
            rhs = np.broadcast_to(np.asarray(b, dtype=np.float64), (k,)).copy()
            if sense == ">=":
                M, g = -M, rhs
            else:
                g = -rhs
            blocks.append((M.tocsr(), g))
            for con in lazy_rows[r : r + k]:
                row_map.append((start, start + 1, con))
                start += 1
            r += k
        if r != len(lazy_rows):
            return None
    if not blocks:
        return _csr_rows(sp.csr_matrix((0, n_orig)), n_orig), np.zeros(0), row_map
    J = _csr_rows(sp.vstack([M for M, _ in blocks], format="csr"), n_orig)
    g0 = np.concatenate([b for _, b in blocks]).astype(np.float64)
    return J, g0, row_map


def _builder_linear_objective_row(model: Model, n: int) -> Optional[tuple[Any, float]]:
    """``(c, c0)`` of an ``add_linear_objective`` objective, read off its block (#2706).

    ``(c, c0)`` is exactly what :meth:`AffineEvaluator.try_build` reads off
    ``affine_of`` of the expression that :func:`_builder_objective_expression`
    builds from that block when it has an array variable and a nonzero cost:
    ``c`` is the ``(1, n)`` canonical CSR row of the nonzero costs at the block's
    flat columns (zeros, ``-0.0`` included, dropped), and ``c0`` is the constant
    (the walk adds ``sum(c_j * 0.0)``, a zero, which leaves any constant but
    ``-0.0`` unchanged when every cost is finite; other cases are declined).
    The general walk costs ~0.4 ms on a 1,950-term cost vector and builds a scipy
    matrix per node; this is one vector op.
    ``test_2706_small_lp_overhead`` pins it bitwise against that walk. Anything else
    (a quadratic block, a placeholder with no block, a block whose columns do not
    fit) returns ``None`` and the caller walks the expression as before.
    """
    from discopt.modeling.core import Variable

    if not getattr(model._objective, "_is_placeholder", False):
        return None
    blk = getattr(model, "_builder_linear_objective", None)
    if blk is None or getattr(model, "_builder_quadratic_objective", None) is not None:
        return None
    c, x, constant, _sense = blk
    if not isinstance(x, Variable):
        return None
    c = np.asarray(c, dtype=np.float64).ravel()
    off = int(model._flat_var_offset(x))
    if c.size != int(x.size) or off < 0 or off + c.size > n:
        return None
    nz = np.flatnonzero(c != 0.0)
    if int(x.size) < 2 or nz.size == 0:
        # The expression is then a scalar tree (``Constant``, or ``Constant + c * x``)
        # that ``scalar_linear_of`` reads, with its own conventions; leave it to it.
        return None
    constant = float(constant)
    if not np.isfinite(c).all() or (constant == 0.0 and np.signbit(constant)):
        # The walk's constant is ``constant + sum(c_j * 0.0)``: NaN for an infinite
        # cost, and a signed zero whose sign depends on the costs for a ``-0.0``
        # constant. Every other case is ``constant`` exactly; these are left to it.
        return None
    row = sp.csr_matrix((c[nz], (np.zeros(nz.size, dtype=np.int64), off + nz)), shape=(1, n))
    return _csr_rows(row, n), constant


class AffineEvaluator:
    """The evaluator protocol's row and objective half, exact for an all-affine model.

    Implements what the post-solve consumers read -- ``n_variables``,
    ``n_constraints``, ``variable_bounds``, ``constraint_row_map``,
    ``evaluate_objective`` / ``evaluate_gradient`` (minimized, negated for a
    MAXIMIZE model, as the tape and JAX evaluators report it),
    ``evaluate_constraints`` and the Jacobian in sparse and dense form -- and
    nothing else: no Hessian, so an NLP solver handed one fails loudly rather than
    getting a guessed one. Build with :meth:`try_build`.
    """

    #: ``evaluate_sparse_jacobian`` is exactly ``evaluate_jacobian`` (same values,
    #: duplicates summed), so :func:`~discopt._relax.cutting_planes.jacobian_row_reader`
    #: may read rows from it without changing any cut (#2387).
    sparse_jacobian_is_exact = True

    def __init__(
        self,
        model: Model,
        J: Any,
        g0: np.ndarray,
        row_map: list[tuple[int, int, Any]],
        c: Any,
        c0: float,
    ) -> None:
        if model._objective is None:
            raise ValueError("AffineEvaluator needs a model with an objective")
        self._model = model
        self._negate = model._objective.sense == ObjectiveSense.MAXIMIZE
        self._J = J
        self._g0 = g0
        self._row_map = row_map
        self._c = c  # (1, n) CSR, or None for a constant objective
        self._c0 = float(c0)
        self._n_variables = int(J.shape[1])

    @classmethod
    def try_build(cls, model: Model) -> Optional["AffineEvaluator"]:
        """The evaluator when ``model``'s objective and every constraint are affine.

        Gated by the LP/QP family test the incumbent-verification snapshot already
        uses (``_is_fast_linear_quadratic_family``) and a degree-1 objective, both
        pure-Python degree walks, so a nonlinear model is declined before any
        matrix is assembled. Both come from the per-structure memo
        (``_model_degree_profile``) the pre-route family check filled, so this
        runs after the time limit without re-walking the objective (#2479).
        """
        from discopt._relax.affine_array import NotAffineError, affine_of, scalar_linear_of
        from discopt.modeling.core import _expression_degree, _model_degree_profile

        if model._objective is None:
            return None
        obj_degree, family = _model_degree_profile(model)
        if not family:
            return None
        obj = model._objective_expression()
        if getattr(model._objective, "_is_placeholder", False):
            # A builder objective is rebuilt from its retained block, which need not
            # be the expression the memo walked (``_objective_expression``).
            obj_degree = _expression_degree(obj)
        if obj_degree is None or obj_degree > 1:
            return None
        n = int(sum(int(v.size) for v in model._variables))
        memo: dict = {}
        rows = affine_constraint_rows(model, n, memo)
        if rows is None:
            return None
        J, g0, row_map = rows
        direct = _builder_linear_objective_row(model, n)
        if direct is not None:
            c, c0 = direct
            return cls(model, J, g0, row_map, c, c0)
        lin = scalar_linear_of(obj, model._flat_var_offset, n, elements=True)
        if lin is not None:
            cols, vals, c0 = lin
            c = _csr_rows(sp.csr_matrix((vals, (np.zeros_like(cols), cols)), shape=(1, n)), n)
            return cls(model, J, g0, row_map, c, c0)
        try:
            aff = affine_of(obj, model._flat_var_offset, n, memo=memo)
        except NotAffineError:
            return None
        if aff.size != 1:
            return None
        c = None if aff.M is None else _csr_rows(aff.M, n)
        return cls(model, J, g0, row_map, c, float(aff.b[0]))

    @property
    def n_variables(self) -> int:
        return self._n_variables

    @property
    def n_constraints(self) -> int:
        return int(self._J.shape[0])

    @property
    def variable_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lbs, ubs = [], []
        for v in self._model._variables:
            lbs.append(np.asarray(v.lb, dtype=np.float64).flatten())
            ubs.append(np.asarray(v.ub, dtype=np.float64).flatten())
        if not lbs:
            return np.zeros(0), np.zeros(0)
        return np.concatenate(lbs), np.concatenate(ubs)

    def constraint_row_map(self) -> list[tuple[int, int, Any]]:
        return list(self._row_map)

    def _x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.shape[0] != self._n_variables:
            raise ValueError(f"point has {x.shape[0]} entries, model has {self._n_variables}")
        return x

    def evaluate_objective(self, x: np.ndarray) -> float:
        x = self._x(x)
        f = self._c0 + (0.0 if self._c is None else float((self._c @ x)[0]))
        return -f if self._negate else f

    def evaluate_gradient(self, x: np.ndarray) -> np.ndarray:
        self._x(x)
        if self._c is None:
            grad = np.zeros(self._n_variables, dtype=np.float64)
        else:
            grad = np.asarray(self._c.toarray(), dtype=np.float64).ravel()
        return -grad if self._negate else grad

    def evaluate_constraints(self, x: np.ndarray) -> np.ndarray:
        g: np.ndarray = np.asarray(self._J @ self._x(x), dtype=np.float64) + self._g0
        return g

    def evaluate_sparse_jacobian(self, x: np.ndarray) -> Any:
        self._x(x)
        return self._J.copy()

    def evaluate_jacobian(self, x: np.ndarray) -> np.ndarray:
        self._x(x)
        return np.asarray(self._J.toarray(), dtype=np.float64)


#: ``cached_by_fingerprint`` treats ``None`` as a miss; a declined build is cached as this.
_DECLINED = object()


def _affine_evaluator(model: Model) -> Optional[AffineEvaluator]:
    """:meth:`AffineEvaluator.try_build`, memoized per model structure (#1987).

    Three post-solve consumers (objective reconciliation, incumbent repair, the
    certificate backstop) each built it afresh: measured on a 488-column,
    572-row facility-location MILP, the builds were ~1.4 s of a 2.2 s solve.
    Keyed on :func:`~discopt._evaluator_cache.evaluator_fingerprint` (the objects
    the rows and objective are built from, pinned so an id cannot be recycled,
    #1329). That fingerprint leaves out ``Parameter.value``, which ``affine_of``
    would bake in; it cannot go stale here because ``try_build`` declines any
    model with a parameter in a row (``_expression_degree`` is ``inf`` for one).
    Variable bounds are read live from the model.
    """
    from discopt._evaluator_cache import cached_by_fingerprint

    def _build(m: Model) -> Any:
        ev = AffineEvaluator.try_build(m)
        return _DECLINED if ev is None else ev

    built = cached_by_fingerprint(model, "_affine_evaluator_cache", _build)
    return None if built is _DECLINED else built


def post_solve_evaluator(model: Model) -> Any:
    """:class:`AffineEvaluator` for an all-affine model, else ``make_evaluator``.

    For the post-solve consumers that read only rows and the objective (#1743).
    """
    ev = _affine_evaluator(model)
    if ev is not None:
        return ev
    from discopt._tape_nlp_evaluator import make_evaluator

    return make_evaluator(model)
