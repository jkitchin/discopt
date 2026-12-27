"""Shared linear-model extraction for the decomposition solvers.

Both Benders and Lagrangian relaxation operate on the model's linear algebra:
a sparse constraint matrix and a linear (minimization) objective. Each row is
tagged with the index of the originating ``model._constraints`` entry, so
Lagrangian relaxation can pick out the rows belonging to a coupling constraint.

The native representation keeps **one row per constraint** with its original
sense (``"<="`` / ``">="`` / ``"=="``); an equality is *not* split into two rows
(so Lagrangian relaxation dualizes it with a single **free** multiplier instead
of two nonnegative ones — half the dual dimension). Consumers that need the
``<=``-canonical form (the Benders recourse LP) call :meth:`LinearModel.rows_leq`,
which expands equalities and flips ``>=`` rows. The matrix is stored sparse
(``scipy.sparse``) so a large model does not materialize an ``O(m·n)`` dense
array; per-block / per-master densification happens on demand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import scipy.sparse as _sp

    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - scipy is a hard dependency in practice
    _sp = None  # type: ignore[assignment]
    _HAVE_SCIPY = False

from discopt.modeling.core import Constraint, Model, ObjectiveSense


@dataclass
class LinearModel:
    """Linear model, internally minimizing.

    ``A`` is the native ``(m, n)`` constraint matrix (one row per constraint,
    original sense preserved), a ``scipy.sparse.csr_matrix`` when SciPy is
    available and a dense ``np.ndarray`` otherwise. ``b`` and ``sense`` are the
    per-row right-hand side and sense; ``row_source`` maps each row back to a
    ``model._constraints`` index (an array-valued constraint such as
    ``A @ x <= b`` is one entry there and one row per element here, so an index
    may repeat). A bulk row (``add_linear_constraints``, ``from_mps``, ``from_lp``)
    has no entry there and gets a negative number, :func:`bulk_row_id`: check the
    sign before indexing ``model._constraints``.
    """

    n: int
    A: Any  # csr_matrix (m, n) or dense ndarray fallback
    b: np.ndarray  # (m,) right-hand side: A x <sense> b
    sense: list[str]  # per row: "<=", ">=", "=="
    row_source: list[int]  # index into model._constraints, or bulk_row_id (negative)
    c: np.ndarray  # objective coefficients (minimization), shape (n,)
    c_offset: float
    minimize: bool  # False -> objective was maximize (c already negated)

    @property
    def m(self) -> int:
        return len(self.sense)

    def dense(self) -> np.ndarray:
        """Full native matrix as a dense ``(m, n)`` array."""
        A = self.A
        return A.toarray() if hasattr(A, "toarray") else np.asarray(A, dtype=np.float64)

    def submatrix(self, rows, cols) -> np.ndarray:
        """Dense ``A[rows][:, cols]`` for a block/master partition.

        Densifies only the requested sub-block, never the whole matrix.
        """
        rows = np.asarray(rows, dtype=int)
        cols = np.asarray(cols, dtype=int)
        A = self.A
        if hasattr(A, "tocsr"):
            if rows.size == 0 or cols.size == 0:
                return np.zeros((rows.size, cols.size), dtype=np.float64)
            return np.asarray(A[rows][:, cols].toarray(), dtype=np.float64)
        A = np.asarray(A, dtype=np.float64)
        if rows.size == 0 or cols.size == 0:
            return np.zeros((rows.size, cols.size), dtype=np.float64)
        return A[np.ix_(rows, cols)]

    def row_supports(self) -> list[np.ndarray]:
        """The columns with a nonzero coefficient, per row."""
        if _HAVE_SCIPY and _sp.issparse(self.A):
            A = self.A.tocsr()
            return [
                A.indices[lo:hi][A.data[lo:hi] != 0.0] for lo, hi in zip(A.indptr, A.indptr[1:])
            ]
        return [np.flatnonzero(row) for row in np.asarray(self.A)]

    def rows_leq(self) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """``<=``-canonical dense view ``(A_leq, b_leq, source_leq)``.

        Equalities expand to two rows (``a·x <= b`` and ``-a·x <= -b``) and
        ``>=`` rows flip sign, reproducing the classic Benders row set. The
        returned source list shares an equality's index across its two rows.
        """
        dense = self.dense()
        rows: list[np.ndarray] = []
        rhs: list[float] = []
        src: list[int] = []
        for i, sense in enumerate(self.sense):
            row = dense[i]
            bi = float(self.b[i])
            s = self.row_source[i]
            if sense == "<=":
                rows.append(row)
                rhs.append(bi)
                src.append(s)
            elif sense == ">=":
                rows.append(-row)
                rhs.append(-bi)
                src.append(s)
            else:  # "=="
                rows.append(row)
                rhs.append(bi)
                src.append(s)
                rows.append(-row)
                rhs.append(-bi)
                src.append(s)
        A_leq = np.array(rows) if rows else np.zeros((0, self.n))
        b_leq = np.array(rhs) if rhs else np.zeros(0)
        return A_leq, b_leq, src


class _ArenaRows:
    """Lazy reader of linear rows off the Rust expression arena (#1657).

    The Python-side walker ``_extract_body_coeffs`` has no arm for a full
    ``sum(...)`` reduction over an array or slice (``dm.sum(x[i, :])``,
    ``dm.sum(c * x)``) or a constant ``@`` product (``c @ x``), so a linear MILP
    spelled that way read as *nonlinear* here and ``decomposition="benders"``
    sent it to Generalized Benders. The arena's symbolic quadratic form is the
    reader the HiGHS LP/MILP route already trusts
    (``problem_classifier._linear_terms_from_repr``): a row is linear exactly
    when its quadratic map is empty, and the linear map it returns *is* the row,
    so a ``True`` here comes with its witness.

    The arena numbers constraints in ``model._constraints`` order, one row per
    scalar constraint. A vector-valued constraint fans out into several arena
    rows, which breaks that correspondence, so the reader is used only when the
    row count, column count and every row's sense agree with the model; otherwise
    it declines and the Python walker's verdict stands.
    """

    def __init__(self, model: Model, n: int):
        self._model = model
        self._n = n
        self._repr: Any = None
        self._tried = False
        self._skip = 0

    def _get(self):
        if self._tried:
            return self._repr
        self._tried = True
        from discopt._relax.problem_classifier import (
            _MODEL_TO_REPR_DECLINES,
            _repr_needs_objective,
        )

        model = self._model
        if _repr_needs_objective(model):
            return None
        try:
            from discopt._rust import model_to_repr
        except ImportError:  # pragma: no cover - the extension ships with the wheel
            return None
        try:
            repr_ = model_to_repr(model, getattr(model, "_builder", None))
        except _MODEL_TO_REPR_DECLINES:
            return None
        cons = model._constraints
        # The builder's rows come first in the arena.
        self._skip = bulk_row_count(model)
        if repr_.n_vars != self._n or repr_.n_constraints != self._skip + len(cons):
            return None
        for i, c in enumerate(cons):
            if not isinstance(c, Constraint) or repr_.constraint_sense(self._skip + i) != c.sense:
                return None
        self._repr = repr_
        return repr_

    def row(self, index: int | None):
        """``(vec, off)`` with ``body = vec . x + off`` for constraint ``index``
        (``None`` = the objective expression), or ``None`` when not provably linear.
        """
        from discopt._relax.problem_classifier import _EXTRACTION_DECLINES, _linear_terms_from_repr

        repr_ = self._get()
        if repr_ is None:
            return None
        if index is not None:
            index += self._skip
        try:
            terms, at_zero = _linear_terms_from_repr(repr_, self._n, index)
        except _EXTRACTION_DECLINES:
            return None
        vec = np.zeros(self._n, dtype=np.float64)
        for j, v in terms.items():
            vec[j] = v
        # The arena row is ``g(x) <sense> rhs`` and the model's is
        # ``body <sense> 0`` with ``body = g - rhs``.
        off = float(at_zero) - (0.0 if index is None else float(repr_.constraint_rhs(index)))
        if not (np.all(np.isfinite(vec)) and np.isfinite(off)):
            return None
        return vec, off


def first_nonlinear_reason(model: Model, *, algebraic_only: bool = False) -> str | None:
    """Why ``model`` is not a linear model the decomposition solvers can take
    apart, or ``None`` when every algebraic row and the objective are linear.

    The witness is :func:`extract_linear` itself (#1657): a model is linear here
    exactly when its rows can be extracted, so the Benders/GBD dispatcher and the
    decomposition advisor cannot disagree with the extractor they feed.
    ``algebraic_only`` skips non-algebraic rows (SOS, indicator, disjunctive)
    instead of refusing them -- the advisor's question is about *nonlinear
    terms*, not about which constructs classical Benders supports.
    """
    try:
        extract_linear(model, algebraic_only=algebraic_only)
    except NotImplementedError as exc:
        return str(exc)
    return None


def bulk_row_count(model: Model) -> int:
    """Rows held only in the Rust builder: ``add_linear_constraints``, ``from_mps``,
    ``from_lp``. They are not in ``model._constraints``."""
    return sum(int(b[0].shape[0]) for b in getattr(model, "_builder_linear_blocks", ()) or ())


def bulk_row_id(r: int) -> int:
    """The number of bulk row ``r`` (counted over all blocks) wherever constraints are
    otherwise numbered by their ``model._constraints`` index."""
    return -1 - r


def refuse_bulk_rows(model: Model, route: str) -> None:
    """Raise when ``model`` has rows a driver over ``model._constraints`` would drop.

    Dropping them is a false certificate, not a weaker answer: Benders certified 2.0 on a
    model whose optimum is 11.0 (#2793)."""
    k = bulk_row_count(model)
    if k:
        raise NotImplementedError(
            f"{route} reads constraints added with subject_to() only, and this model has {k} "
            "bulk row(s) from add_linear_constraints(), from_mps() or from_lp(). Use "
            "solve(decomposition='dantzig_wolfe'), or solve() without a decomposition."
        )


def extract_linear(
    model: Model, *, algebraic_only: bool = False, rows_only: bool = False
) -> LinearModel:
    """Extract the native linear rows and a linear objective.

    Raises ``NotImplementedError`` for nonlinear constraints/objectives or
    non-algebraic constraints (SOS, indicator, ...). ``algebraic_only=True``
    skips the non-algebraic rows instead (the result then omits them; used only
    to *ask* about linearity, never to build a solve). ``rows_only=True`` leaves the
    objective unread, whatever its form, and returns a zero one: what a question
    about feasibility needs (an IIS).
    """
    from discopt._relax.gdp_reformulate import _extract_body_coeffs, _is_linear

    n = sum(v.size for v in model._variables)
    arena = _ArenaRows(model, n)

    rows: list[Any] = []
    b_vals: list[float] = []
    senses: list[str] = []
    row_source: list[int] = []
    affine_memo: dict = {}

    def _affine_rows(expr):
        """``expr`` as ``(M, off)``, one CSR row per element, or ``None`` if not affine.

        The last reader: it is the only one that represents an array-valued body
        (``A @ x + B @ y >= b``), which the two scalar readers decline. Its map is
        exact -- it refuses a product of two variable-carrying operands rather than
        linearizing it -- so a result is a proof that the body is linear.
        """
        from discopt._relax.affine_array import NotAffineError, affine_of
        from discopt._relax.problem_classifier import _compute_var_offset

        try:
            aff = affine_of(expr, lambda v: _compute_var_offset(v, model), n, memo=affine_memo)
        except NotAffineError:
            return None
        M = _sp.csr_matrix((aff.size, n)) if aff.M is None else _sp.csr_matrix(aff.M)
        if not (np.all(np.isfinite(M.data)) and np.all(np.isfinite(aff.b))):
            return None
        return M, aff.b

    def _coeffs(expr, what: str, index: int | None):
        # The Python walker goes first, so every model it already handled keeps
        # bit-identical rows; the arena only answers the spellings it cannot read
        # (array/slice sums, ``c @ x``; #1657).
        exc: Exception | None = None
        res = None
        if index is None or _is_linear(expr):
            # ``_extract_body_coeffs`` raises (e.g. a TypeError on
            # multi-dimensional indexed variables) rather than returning None for
            # some unsupported constructs; any failure falls to the arena reader
            # and, failing that, a clean NotImplementedError so the solvers report
            # "unsupported", not a stray internal error.
            try:
                res = _extract_body_coeffs(expr, model, n)
            except Exception as e:  # noqa: BLE001 - re-raised below if the arena declines too
                exc = e
        if res is None:
            res = arena.row(index)
        if res is not None:
            vec, off = res
            # Sparsify per row: stacking dense rows first held an O(m*n) array at
            # peak (gigabytes on a 10k x 10k MPS instance) for a matrix that is
            # typically < 1% dense. The CSR result is identical.
            vec = np.asarray(vec, dtype=np.float64).reshape(1, -1)
            return (_sp.csr_matrix(vec) if _HAVE_SCIPY else vec), np.array([float(off)])
        if _HAVE_SCIPY:
            block = _affine_rows(expr)
            if block is not None and (index is not None or block[1].size == 1):
                return block
        where = what if index is None else f"{what} (model._constraints[{index}]: {expr!r:.80})"
        raise NotImplementedError(
            f"Decomposition v1 requires a linear {where}; could not extract its "
            "coefficients (a nonlinear term or an unsupported construct)"
        ) from exc

    for src, c in enumerate(model._constraints):
        if not isinstance(c, Constraint):
            if algebraic_only:
                continue
            raise NotImplementedError(
                "Decomposition v1 supports only algebraic linear constraints "
                f"(got {type(c).__name__})."
            )
        block, off = _coeffs(c.body, "constraint", src)
        # Constraint is ``body <sense> 0`` with ``body = M·x + off``, i.e.
        # ``M·x <sense> -off``. Keep each row with the original sense.
        rows.append(block)
        b_vals.extend(-float(o) for o in off)
        senses.extend([c.sense] * len(off))
        row_source.extend([src] * len(off))

    # Bulk rows live in the Rust builder. Leaving them out would make this the linear
    # model of a relaxation, whose optimum Benders would certify as the model's (#2793).
    from discopt.export._common import iter_builder_linear_matrices

    n_bulk = 0
    for M, sense, rhs, _names in iter_builder_linear_matrices(model, n):
        rows.append(M if _HAVE_SCIPY else M.toarray())
        b_vals.extend(float(r) for r in rhs)
        senses.extend([sense] * len(rhs))
        row_source.extend(bulk_row_id(n_bulk + r) for r in range(len(rhs)))
        n_bulk += len(rhs)

    if rows:
        if _HAVE_SCIPY:
            A: object = _sp.vstack(rows, format="csr")
        else:
            A = np.vstack(rows)
    else:
        A = _sp.csr_matrix((0, n)) if _HAVE_SCIPY else np.zeros((0, n))
    b = np.array(b_vals, dtype=np.float64) if b_vals else np.zeros(0)

    obj = None if rows_only else model._objective
    if obj is None:
        c_vec = np.zeros(n)
        c_off = 0.0
        minimize = True
    else:
        oc = _coeffs(obj.expression, "objective", None)
        c_vec = np.asarray(oc[0].toarray() if _HAVE_SCIPY else oc[0], dtype=np.float64).ravel()
        c_off = float(oc[1][0])
        minimize = obj.sense == ObjectiveSense.MINIMIZE
    if not minimize:
        c_vec = -c_vec
        c_off = -c_off

    return LinearModel(n, A, b, senses, row_source, c_vec, c_off, minimize)


def relative_gap(ub: float, lb: float) -> float:
    """Relative optimality gap ``(ub - lb) / max(1, |ub|, |lb|)``.

    The ``max(1, ...)`` denominator (rather than ``|ub| + eps``) keeps the gap
    well-scaled when the objective is near zero: a tiny ``|ub|`` would otherwise
    inflate the relative gap and prevent convergence on problems whose optimum is
    close to 0 (T0.5).
    """
    denom = max(1.0, abs(ub), abs(lb))
    return (ub - lb) / denom


def bound_crosses(ub: float, lb: float, tol: float) -> bool:
    """Whether the lower bound sits above the incumbent by more than ``tol``
    (floor 1e-6): one of the two is then wrong, and neither certifies the other."""
    return relative_gap(ub, lb) < -max(float(tol), 1e-6)


def gap_closed(ub: float, lb: float, tol: float) -> bool:
    """Whether ``(ub, lb)`` certifies ``ub`` to ``tol``. A signed test
    ``relative_gap(ub, lb) <= tol`` alone also accepts a bound far ABOVE the
    incumbent, which is a contradiction, not a closed gap."""
    return relative_gap(ub, lb) <= tol and not bound_crosses(ub, lb, tol)


def solution_dict(model: Model, x_full: np.ndarray) -> dict[str, np.ndarray]:
    """Split a flat solution vector into a name -> reshaped-array dict."""
    out: dict[str, np.ndarray] = {}
    off = 0
    for v in model._variables:
        vals = x_full[off : off + v.size]
        out[v.name] = np.asarray(vals).reshape(v.shape) if v.shape else vals.reshape(())
        off += v.size
    return out


__all__ = [
    "LinearModel",
    "bound_crosses",
    "extract_linear",
    "gap_closed",
    "first_nonlinear_reason",
    "relative_gap",
    "solution_dict",
]
