"""
Sparsity detection from expression DAGs using graph coloring.

Analyzes the variable-constraint incidence structure of a Model to produce
Jacobian and Hessian sparsity patterns. Uses greedy graph coloring on the
column intersection graph to compute a seed matrix for compressed forward-mode
Jacobian evaluation via JVPs.

For problems with density < 15% and n >= 50 variables, sparse Jacobian
evaluation reduces cost from O(n) JVPs to O(p) JVPs where p is the chromatic
number of the column intersection graph (typically 5-20 for sparse problems).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp

from discopt._flat_index import resolve_scalar_slot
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


@dataclass
class SparsityPattern:
    """Sparsity patterns for Jacobian and Hessian of a model.

    Attributes:
        jacobian_sparsity: CSR boolean matrix (m x n) where True indicates
            that constraint i depends on variable j.
        hessian_sparsity: CSR boolean matrix (n x n) where True indicates
            that variables i and j co-occur in a nonlinear term.
        n_vars: Number of variables.
        n_cons: Number of constraints.
        jacobian_nnz: Number of nonzeros in Jacobian pattern.
        hessian_nnz: Number of nonzeros in Hessian pattern.
    """

    jacobian_sparsity: sp.csr_matrix
    hessian_sparsity: sp.csr_matrix
    n_vars: int
    n_cons: int
    jacobian_nnz: int
    hessian_nnz: int

    @property
    def jacobian_density(self) -> float:
        """Fraction of nonzero entries in the Jacobian pattern."""
        total = self.n_cons * self.n_vars
        if total == 0:
            return 0.0
        return self.jacobian_nnz / total

    @property
    def hessian_density(self) -> float:
        """Fraction of nonzero entries in the Hessian pattern."""
        total = self.n_vars * self.n_vars
        if total == 0:
            return 0.0
        return self.hessian_nnz / total


def _var_offset(var: Variable, model: Model) -> int:
    """Compute flat offset for a variable in the concatenated vector."""
    # Delegates to ``Model._flat_var_offset``: a memoized exclusive prefix-sum table,
    # O(1) per lookup, rebuilt only when the (append-only) variable list grows. This
    # re-summed ``model._variables[: var._index]`` from scratch -- O(n_vars) per
    # variable REFERENCE -- which is the quadratic #654 removed on the paths it
    # covered. Pure speedup: ``_variables`` only grows and a Variable's ``_index`` /
    # ``size`` are immutable, so the value is unchanged (#863).
    return model._flat_var_offset(var)


def _collect_variable_indices(expr: Expression, model: Model) -> set[int]:
    """Recursively collect flat variable indices referenced by an expression."""
    if isinstance(expr, Variable):
        offset = _var_offset(expr, model)
        return set(range(offset, offset + expr.size))
    if isinstance(expr, Constant):
        return set()
    if isinstance(expr, Parameter):
        return set()
    if isinstance(expr, IndexExpression):
        if isinstance(expr.base, Variable):
            base = expr.base
            offset = _var_offset(base, model)
            idx = expr.index
            # #941: this fast path was `offset + int(idx)`, which for a negative
            # index names a slot belonging to a different variable — a sparsity
            # pattern attributing a derivative to the wrong column. The shared
            # resolver normalizes and range-checks; anything it refuses falls
            # through to the probe below, which is numpy-exact.
            slot = resolve_scalar_slot(expr, model)
            if slot is not None:
                return {slot}
            # Resolve a multi-dimensional / slice / fancy index (e.g. the 2-D
            # ``a0[i, j]`` of a collocation variable) to the exact flat element
            # set, rather than returning the whole variable. Over-reporting here
            # is amplified by the Hessian-pair collection below: a squared
            # element ``(a0[i, j] - c)**2`` would otherwise be treated as a dense
            # block over EVERY entry of ``a0``, spuriously densifying a genuinely
            # sparse (arrowhead) Hessian and forcing it off the colored-HVP path.
            shape = base.shape if base.shape else (base.size,)
            try:
                flat = np.arange(base.size).reshape(shape)
                sel = flat[idx]
                return {offset + int(k) for k in np.atleast_1d(np.asarray(sel)).ravel()}
            except (IndexError, ValueError, TypeError):
                # Anything we cannot resolve statically: fall back to the whole
                # variable (a sound over-approximation for sparsity).
                return set(range(offset, offset + base.size))
        return _collect_variable_indices(expr.base, model)
    if isinstance(expr, BinaryOp):
        left = _collect_variable_indices(expr.left, model)
        right = _collect_variable_indices(expr.right, model)
        return left | right
    if isinstance(expr, UnaryOp):
        return _collect_variable_indices(expr.operand, model)
    if isinstance(expr, (FunctionCall, CustomCall)):
        # CustomCall is an opaque AD-only callable: we cannot see inside it, so
        # conservatively treat every variable reaching its arguments as a
        # structural dependency (over-approximation is always sound for
        # sparsity — it can only declare extra nonzeros, never miss one).
        result: set[int] = set()
        for arg in expr.args:
            result |= _collect_variable_indices(arg, model)
        return result
    if isinstance(expr, MatMulExpression):
        left = _collect_variable_indices(expr.left, model)
        right = _collect_variable_indices(expr.right, model)
        return left | right
    if isinstance(expr, SumExpression):
        return _collect_variable_indices(expr.operand, model)
    if isinstance(expr, SumOverExpression):
        result = set()
        for t in expr.terms:
            result |= _collect_variable_indices(t, model)
        return result
    return set()


def _expr_is_scalar(expr: Expression, model: Model) -> bool:
    """Best-effort: does ``expr`` evaluate to a single scalar (not an array)?

    This distinguishes a scalar reduction like ``sqr(Σ aₖ xₖ)`` — whose Hessian
    is a DENSE block over every base variable — from an element-wise array power
    like ``x**2`` (``x`` a vector), whose Hessian is diagonal. Getting this wrong
    is only ever an efficiency cost in the SAFE direction: an unrecognized
    construct defaults to scalar (→ a denser, still-sound Hessian pattern), never
    to a too-small one that would corrupt the colored-HVP sparse-Hessian values.
    """
    if isinstance(expr, Variable):
        return expr.size == 1
    if isinstance(expr, Parameter):
        return int(getattr(expr, "size", 1)) == 1
    if isinstance(expr, Constant):
        return bool(np.size(getattr(expr, "value", 0)) == 1)
    if isinstance(expr, IndexExpression):
        idx = expr.index
        if isinstance(idx, (int, np.integer)):
            return True
        # A tuple of plain integers selects one element of an N-D array.
        if isinstance(idx, tuple) and all(isinstance(k, (int, np.integer)) for k in idx):
            return True
        # Slice / fancy index → still an array.
        return False
    if isinstance(expr, (SumExpression, SumOverExpression)):
        return True
    if isinstance(expr, UnaryOp):
        return _expr_is_scalar(expr.operand, model)
    if isinstance(expr, FunctionCall):
        return all(_expr_is_scalar(a, model) for a in expr.args)
    if isinstance(expr, BinaryOp):
        # ``+ - * / **`` broadcast: scalar only when BOTH sides are scalar.
        return _expr_is_scalar(expr.left, model) and _expr_is_scalar(expr.right, model)
    # MatMul / anything unrecognized: assume scalar so the Hessian block is the
    # dense (sound) over-approximation rather than a potentially-too-small one.
    return True


#: Pairs held before :class:`_Pairs` drops the duplicates (128 MB).
_MAX_PENDING_PAIRS = 16_000_000


class _Pairs:
    """A set of column pairs ``i <= j``, each stored as ``i * n + j``.

    A dense ``x @ Q @ x`` in 2,500 variables is one block of 6,250,000 pairs, which took
    5 s as a Python set of tuples. Many blocks may overlap, so duplicates go as they pile up.
    """

    def __init__(self, n_vars: int) -> None:
        self._n = n_vars
        self._parts: list[np.ndarray] = []
        self._pending = 0

    def add(self, i: np.ndarray, j: np.ndarray) -> None:
        """The pairs ``(i[k], j[k])``, in either order."""
        self._parts.append((np.minimum(i, j) * self._n + np.maximum(i, j)).ravel())
        self._pending += self._parts[-1].size
        if self._pending > _MAX_PENDING_PAIRS:
            self._parts = [self._distinct()]
            self._pending = 0

    def _distinct(self) -> np.ndarray:
        # ``np.unique`` hashes, which took 2.7 s where this takes 0.3 s.
        codes = np.sort(np.concatenate(self._parts))
        first = np.ones(codes.size, dtype=bool)
        np.not_equal(codes[1:], codes[:-1], out=first[1:])
        return codes[first]

    def add_block(self, left: set[int], right: set[int]) -> None:
        """Every column of ``left`` with every column of ``right``."""
        self.add(_index_array(left)[:, None], _index_array(right)[None, :])

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """The pairs as aligned index arrays, each once, in order."""
        if not self._parts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        return np.divmod(self._distinct(), self._n)


def _index_array(columns: set[int]) -> np.ndarray:
    return np.fromiter(columns, dtype=np.int64, count=len(columns))


def _collect_nonlinear_pairs(expr: Expression, model: Model, pairs: _Pairs) -> None:
    """Add to ``pairs`` the variables that interact nonlinearly.

    Detects:
    - BinaryOp("*", ...) where both sides contain variables (bilinear)
    - BinaryOp("**", ...) where base contains a variable (power)
    - FunctionCall where arguments contain multiple variables
    - MatMulExpression where both sides contain variables
    """
    if isinstance(expr, BinaryOp):
        left_vars = _collect_variable_indices(expr.left, model)
        right_vars = _collect_variable_indices(expr.right, model)

        if expr.op == "*" and left_vars and right_vars:
            pairs.add_block(left_vars, right_vars)

        if expr.op == "**" and left_vars:
            # A power g(x)**p whose base g is a SCALAR mixing several variables
            # has Hessian d²/dxᵢdxⱼ (g^p) = p(p-1) g^(p-2) gᵢ gⱼ + p g^(p-1) gᵢⱼ,
            # whose first term couples EVERY pair (i, j) in the base (gᵢ gⱼ ≠ 0 in
            # general). Recording only the diagonal — as this did before — under-
            # reports the Hessian for squared linear forms like sqr(Σ aₖ xₖ) (e.g.
            # MINLPLib's du-opt is built entirely from these), whose true Hessian
            # is the dense 2aaᵀ; a too-small pattern would make the colored-HVP
            # sparse path recover a diagonal approximation of a dense matrix.
            # An ELEMENT-WISE array power like ``x**2`` (x a vector), by contrast,
            # has a genuinely diagonal Hessian — so emit the dense block only when
            # the base is scalar; otherwise keep the per-variable diagonal.
            if len(left_vars) > 1 and _expr_is_scalar(expr.left, model):
                pairs.add_block(left_vars, left_vars)
            else:
                diagonal = _index_array(left_vars)
                pairs.add(diagonal, diagonal)

        _collect_nonlinear_pairs(expr.left, model, pairs)
        _collect_nonlinear_pairs(expr.right, model, pairs)

    elif isinstance(expr, UnaryOp):
        diagonal = _index_array(_collect_variable_indices(expr.operand, model))
        pairs.add(diagonal, diagonal)
        _collect_nonlinear_pairs(expr.operand, model, pairs)

    elif isinstance(expr, (FunctionCall, CustomCall)):
        # Opaque/nonlinear: assume every pair of argument variables interacts
        # nonlinearly (dense Hessian block over the touched variables). This is
        # a sound over-approximation of the true Hessian sparsity.
        all_vars: set[int] = set()
        for arg in expr.args:
            all_vars |= _collect_variable_indices(arg, model)
        pairs.add_block(all_vars, all_vars)
        for arg in expr.args:
            _collect_nonlinear_pairs(arg, model, pairs)

    elif isinstance(expr, MatMulExpression):
        left_vars = _collect_variable_indices(expr.left, model)
        right_vars = _collect_variable_indices(expr.right, model)
        if left_vars and right_vars:
            pairs.add_block(left_vars, right_vars)
        _collect_nonlinear_pairs(expr.left, model, pairs)
        _collect_nonlinear_pairs(expr.right, model, pairs)

    elif isinstance(expr, SumExpression):
        _collect_nonlinear_pairs(expr.operand, model, pairs)

    elif isinstance(expr, SumOverExpression):
        for t in expr.terms:
            _collect_nonlinear_pairs(t, model, pairs)

    elif isinstance(expr, IndexExpression):
        if not isinstance(expr.base, Variable):
            _collect_nonlinear_pairs(expr.base, model, pairs)


def _variable_indices_iterative(expr: Expression, model: Model) -> set[int]:
    """:func:`_collect_variable_indices` without recursion on the operator spine.

    Leaves (a ``Variable`` or an index into one) are resolved by
    :func:`_collect_variable_indices` itself, so slot resolution is identical; the
    operator nodes above them are walked with an explicit stack, so a long ``+``
    chain cannot exhaust the interpreter's recursion limit. Unlike the recursive
    helper, an unknown node type raises instead of contributing no variables.
    """
    found: set[int] = set()
    stack: list = [expr]
    while stack:
        e = stack.pop()
        if isinstance(e, Variable):
            found |= _collect_variable_indices(e, model)
        elif isinstance(e, IndexExpression):
            if isinstance(e.base, Variable):
                found |= _collect_variable_indices(e, model)
            else:
                stack.append(e.base)
        elif isinstance(e, (Constant, Parameter)):
            continue
        elif isinstance(e, (BinaryOp, MatMulExpression)):
            stack.append(e.left)
            stack.append(e.right)
        elif isinstance(e, (UnaryOp, SumExpression)):
            stack.append(e.operand)
        elif isinstance(e, (FunctionCall, CustomCall)):
            stack.extend(e.args)
        elif isinstance(e, SumOverExpression):
            stack.extend(e.terms)
        else:
            raise TypeError(
                f"nonlinear_columns: unhandled expression type {type(e).__name__}; "
                "refusing to report its variables as absent"
            )
    return found


def _collect_nonlinear_columns(expr: Expression, model: Model, out: set[int]) -> None:
    """Add to ``out`` every flat column that ``expr`` depends on NON-affinely.

    A column is nonlinear when it reaches the result through any operation other
    than ``+``, ``-``, negation, summation, indexing, or multiplication/division
    by a variable-free factor. Every intrinsic (``sin``, ``cos``, ``exp``, ``log``,
    ``abs``, ...), every power with a variable base or exponent, every product of
    two variable-bearing factors and every variable-bearing divisor makes its
    columns nonlinear. The walk over-approximates (e.g. ``x**1`` counts), which is
    the sound direction for its consumer: registering an extra column for spatial
    branching can only cost nodes, whereas missing one lets the tree fathom a box
    whose objective still varies over that column (issue #1490).

    Iterative (explicit stack), so a long affine ``+`` chain is linear-time and
    cannot hit the recursion limit. Raises ``TypeError`` on an expression type it
    does not know, rather than silently reporting the subtree as linear.
    """
    stack: list = [expr]  # nodes reached through an affine path only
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
            left_vars = _variable_indices_iterative(e.left, model)
            right_vars = _variable_indices_iterative(e.right, model)
            # ``*`` / ``/`` by a variable-free factor is still affine in the other
            # operand; every other case (``**``, a product or quotient of two
            # variable-bearing operands, any other operator) makes every variable
            # in the node nonlinear, and the subtree then needs no further walk.
            affine = (op == "*" and not (left_vars and right_vars)) or (
                op == "/" and not right_vars
            )
            if affine:
                stack.append(e.left)
                stack.append(e.right)
            else:
                out |= left_vars | right_vars
            continue
        if isinstance(e, UnaryOp):
            if e.op == "neg":
                stack.append(e.operand)
            else:
                out |= _variable_indices_iterative(e.operand, model)
            continue
        if isinstance(e, (FunctionCall, CustomCall)):
            for arg in e.args:
                out |= _variable_indices_iterative(arg, model)
            continue
        if isinstance(e, MatMulExpression):
            left_vars = _variable_indices_iterative(e.left, model)
            right_vars = _variable_indices_iterative(e.right, model)
            if left_vars and right_vars:
                out |= left_vars | right_vars
            else:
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
            f"nonlinear_columns: unhandled expression type {type(e).__name__}; "
            "refusing to report its variables as linear"
        )


def nonlinear_columns(model: Model) -> set[int]:
    """Flat columns that enter the objective or any constraint body non-affinely.

    Unlike :attr:`MccormickLPRelaxer.nonlinear_columns` (which lists only the
    columns of the product / monomial / fractional-power terms the LP relaxer
    envelopes), this covers EVERY nonlinearity, including unary transcendental
    intrinsics. It is the set of integer columns whose domain the spatial B&B tree
    must be able to partition: at a node whose relaxation point is integral, the
    objective can still vary over such a column's box, so the node is not resolved
    until the column is fixed or the node's bound reaches the incumbent.
    """
    out: set[int] = set()
    if model._objective is not None:
        _collect_nonlinear_columns(model._objective.expression, model, out)
    for c in model._constraints:
        if isinstance(c, Constraint):
            _collect_nonlinear_columns(c.body, model, out)
    return out


def detect_sparsity_dag(model: Model) -> SparsityPattern:
    """Detect Jacobian and Hessian sparsity patterns from a Model's expression DAG.

    Walks each constraint body to determine which variables appear in each
    constraint (Jacobian sparsity) and which variable pairs interact
    nonlinearly (Hessian sparsity).

    Args:
        model: A Model with constraints set. The rows of ``add_linear_constraints`` count,
            after the others: that is the evaluator's order (#840), and a row without its
            entries is a constant to the NLP solver.

    Returns:
        SparsityPattern with Jacobian and Hessian patterns as scipy CSR matrices.
    """
    n_vars = sum(v.size for v in model._variables)
    rows = (*model._constraints, *model._builder_linear_constraints())
    constraints = [c for c in rows if isinstance(c, Constraint)]
    n_cons = len(constraints)

    # Build Jacobian sparsity: for each constraint row, find variable columns
    jac_rows: list[int] = []
    jac_cols: list[int] = []

    # Build Hessian sparsity from nonlinear interactions
    hess_pairs = _Pairs(n_vars)

    for row_idx, con in enumerate(constraints):
        var_indices = _collect_variable_indices(con.body, model)
        for col_idx in var_indices:
            if 0 <= col_idx < n_vars:
                jac_rows.append(row_idx)
                jac_cols.append(col_idx)

        _collect_nonlinear_pairs(con.body, model, hess_pairs)

    # Also include objective nonlinear pairs
    if model._objective is not None:
        _collect_nonlinear_pairs(model._objective.expression, model, hess_pairs)

    # Build Jacobian CSR
    if jac_rows:
        data = np.ones(len(jac_rows), dtype=bool)
        jac_csr = sp.csr_matrix(
            (data, (np.array(jac_rows), np.array(jac_cols))),
            shape=(n_cons, n_vars),
        )
    else:
        jac_csr = sp.csr_matrix((n_cons, n_vars), dtype=bool)

    # Build Hessian CSR (symmetric)
    rows_i, cols_j = hess_pairs.arrays()
    off = rows_i != cols_j
    hess_rows = np.concatenate([rows_i, cols_j[off]])
    hess_cols = np.concatenate([cols_j, rows_i[off]])
    hess_csr = sp.csr_matrix(
        (np.ones(len(hess_rows), dtype=bool), (hess_rows, hess_cols)), shape=(n_vars, n_vars)
    )

    return SparsityPattern(
        jacobian_sparsity=jac_csr,
        hessian_sparsity=hess_csr,
        n_vars=n_vars,
        n_cons=n_cons,
        jacobian_nnz=jac_csr.nnz,
        hessian_nnz=hess_csr.nnz,
    )


def compute_coloring(pattern: SparsityPattern) -> tuple[np.ndarray, int]:
    """Compute a greedy graph coloring on the column intersection graph.

    Two columns share an edge if they both have a nonzero in the same row
    of the Jacobian. The coloring assigns colors to columns such that no two
    adjacent columns share a color, enabling compressed Jacobian evaluation.

    Uses smallest-degree-first ordering for near-optimal colorings.

    Args:
        pattern: SparsityPattern with Jacobian sparsity.

    Returns:
        Tuple of (colors, n_colors) where colors is an (n_vars,) int array
        and n_colors is the total number of colors used.
    """
    n = pattern.n_vars
    if n == 0:
        return np.array([], dtype=np.int32), 0

    jac = pattern.jacobian_sparsity

    # Build column intersection graph: columns i and j are adjacent if they
    # share a row. This is the nonzero pattern of J^T @ J (off-diagonal).
    jtj = (jac.T @ jac).tocsr()

    # Build adjacency lists
    adjacency: list[set[int]] = [set() for _ in range(n)]
    rows_jtj, cols_jtj = jtj.nonzero()
    for r, c in zip(rows_jtj, cols_jtj):
        if r != c:
            adjacency[r].add(c)

    # Smallest-degree-first ordering
    degrees = np.array([len(adj) for adj in adjacency])
    order = np.argsort(degrees)

    colors = np.full(n, -1, dtype=np.int32)
    n_colors = 0

    for col_idx in order:
        # Find colors used by neighbors
        used = set()
        for neighbor in adjacency[col_idx]:
            if colors[neighbor] >= 0:
                used.add(colors[neighbor])

        # Assign smallest available color
        c = 0
        while c in used:
            c += 1
        colors[col_idx] = c
        if c >= n_colors:
            n_colors = c + 1

    return colors, n_colors


def make_seed_matrix(colors: np.ndarray, n_colors: int, n_vars: int) -> np.ndarray:
    """Build a seed matrix for compressed forward-mode Jacobian evaluation.

    The seed matrix S has shape (n_vars, n_colors) where S[j, c] = 1 if
    column j has color c. Each column of S is used as a tangent direction
    in a JVP call to compute multiple Jacobian columns simultaneously.

    Args:
        colors: (n_vars,) int array of column colors.
        n_colors: Total number of colors.
        n_vars: Number of variables.

    Returns:
        (n_vars, n_colors) float64 seed matrix.
    """
    S = np.zeros((n_vars, n_colors), dtype=np.float64)
    for j in range(n_vars):
        S[j, colors[j]] = 1.0
    return S


def should_use_sparse(
    pattern: SparsityPattern,
    density_threshold: float = 0.15,
    min_vars: int = 50,
) -> bool:
    """Decide whether to use sparse or dense Jacobian evaluation.

    Sparse evaluation is beneficial when:
    1. The Jacobian density is below the threshold (default 15%)
    2. The problem has enough variables (default >= 50)

    Small or dense problems are better served by dense evaluation
    which has lower overhead and benefits from JAX's optimized dense ops.

    Args:
        pattern: SparsityPattern from detect_sparsity_dag.
        density_threshold: Maximum density for sparse evaluation.
        min_vars: Minimum number of variables for sparse evaluation.

    Returns:
        True if sparse evaluation is recommended.
    """
    if pattern.n_vars < min_vars:
        return False
    if pattern.n_cons == 0:
        return False
    return bool(pattern.jacobian_density < density_threshold)


def detect_and_color(
    model: Model,
    density_threshold: float = 0.15,
    min_vars: int = 50,
) -> Optional[tuple[SparsityPattern, np.ndarray, int, np.ndarray]]:
    """Convenience: detect sparsity, check threshold, and compute coloring.

    Returns None if sparse evaluation is not recommended (problem too small
    or too dense). Otherwise returns (pattern, colors, n_colors, seed_matrix).

    Args:
        model: A Model with constraints set.
        density_threshold: Maximum density for sparse evaluation.
        min_vars: Minimum number of variables for sparse evaluation.

    Returns:
        None if dense is preferred, or (pattern, colors, n_colors, seed_matrix).
    """
    pattern = detect_sparsity_dag(model)
    if not should_use_sparse(pattern, density_threshold, min_vars):
        return None
    colors, n_colors = compute_coloring(pattern)
    seed = make_seed_matrix(colors, n_colors, pattern.n_vars)
    return pattern, colors, n_colors, seed
