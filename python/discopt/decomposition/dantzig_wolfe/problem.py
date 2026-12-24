"""The Dantzig-Wolfe view of a model: rows, blocks and identical-block classes.

A :class:`RowModel` is the declared model read row by row in minimization form. Linear
rows keep their coefficients; a nonlinear row keeps only its columns, because it lives
in one block and is priced through the model itself. Given a set of *coupling* rows,
:func:`build_reformulation` splits the rest into independent blocks::

    min  c0 + sum_k c_k x_k + f_k(x_k) + c_s x_s
    s.t. sum_k A_k x_k + A_s x_s  (<=, >=, ==)  b        (coupling, stays in the master)
         x_k in X_k                                       (block k, convexified/priced)
         x_s in its box                                   (static columns)

*Static* columns appear in no block row and enter the objective linearly, so they stay
in the master as themselves. Blocks that are the same up to a renumbering of columns and
rows are gathered into one :class:`BlockClass` of multiplicity ``K``: the master then has
one convexity row ``sum lambda = K`` and one pricing problem, and the symmetry between
the copies is gone. Identity is decided by exact comparison after a canonical ordering;
a comparison that fails only leaves the blocks separate.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp

from discopt.modeling.core import (
    Constraint,
    Expression,
    IndexExpression,
    Model,
    ObjectiveSense,
    Variable,
    VarType,
    _iter_model_leaves,
)

INF = 1e20


@dataclass(frozen=True)
class Row:
    """One scalar row ``vals . x[cols] <sense> rhs``; nonlinear when ``vals`` is None."""

    source: int
    element: int
    cols: np.ndarray
    vals: np.ndarray | None
    sense: str
    rhs: float

    @property
    def linear(self) -> bool:
        return self.vals is not None


@dataclass
class RowModel:
    """A model read into scalar rows, internally a minimization."""

    model: Model
    n: int
    rows: list[Row]
    c: np.ndarray
    c0: float
    minimize: bool
    lb: np.ndarray
    ub: np.ndarray
    integer: np.ndarray
    #: ``(sign * coefficient, position in objective_pairs, columns)`` per nonlinear
    #: objective term.
    nl_terms: list[tuple[float, int, np.ndarray]]

    @property
    def linear(self) -> bool:
        return not self.nl_terms and all(r.linear for r in self.rows)

    def name_of(self, r: "Row") -> str:
        """Name of the constraint, or of the bulk block, that row ``r`` belongs to."""
        if r.source < 0:
            return self.model._builder_linear_blocks[-1 - r.source][4] or f"bulk{-1 - r.source}"
        return getattr(self.model._constraints[r.source], "name", None) or f"c{r.source}"

    def row_name(self, i: int) -> str:
        r = self.rows[i]
        name = self.name_of(r)
        return f"{name}[{r.element}]" if r.element >= 0 else str(name)


def _flat_columns(x, offsets: dict[str, int]) -> np.ndarray:
    """Flat column of each column of a bulk block over ``x`` (a variable or VarBlock)."""
    if hasattr(x, "vars"):
        pos, local = x.columns()
        start = np.array([offsets[v.name] for v in x.vars], dtype=np.int64)
        return np.asarray(start[pos] + local, dtype=np.int64)
    return offsets[x.name] + np.arange(int(x.size), dtype=np.int64)


def _offsets(model: Model) -> dict[str, int]:
    out, off = {}, 0
    for v in model._variables:
        out[v.name] = off
        off += int(v.size)
    return out


def expression_columns(expr: Expression, offsets: dict[str, int]) -> np.ndarray:
    """Flat columns ``expr`` references. An index that cannot be resolved counts every
    element of its array, which can only merge blocks."""
    cols: set[int] = set()
    stack: list[Any] = [expr]
    seen: set[int] = set()
    while stack:
        e = stack.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, IndexExpression) and isinstance(e.base, Variable):
            off = offsets[e.base.name]
            grid = np.arange(e.base.size).reshape(e.base.shape or (1,))
            try:
                cols.update((off + np.atleast_1d(grid[e.index]).ravel()).tolist())
            except (IndexError, TypeError):
                cols.update(range(off, off + int(e.base.size)))
        elif isinstance(e, Variable):
            off = offsets[e.name]
            cols.update(range(off, off + int(e.size)))
        else:
            kids = [
                getattr(e, a)
                for a in ("left", "right", "operand", "base")
                if isinstance(getattr(e, a, None), Expression)
            ]
            for a in ("args", "terms"):
                kids += [k for k in (getattr(e, a, None) or ()) if isinstance(k, Expression)]
            if kids:
                stack.extend(kids)
            else:
                # A leaf, or a node kind without the usual child names: the model's own
                # leaf walk knows every kind.
                for leaf in _iter_model_leaves(e):
                    if isinstance(leaf, Variable):
                        off = offsets[leaf.name]
                        cols.update(range(off, off + int(leaf.size)))
    return np.array(sorted(cols), dtype=np.int64)


def scalar_form(expr: Expression) -> Expression | None:
    """``expr`` written over scalars only: sums, ``@``, norms and products of arrays spelled
    out. ``expr`` itself when it has no array in it, ``None`` when it cannot be expanded.

    The exporters' expander does the work. It broadcasts a function it does not know over
    its arguments, which is wrong for a reduction, so such a function is declined here.
    """
    from discopt.export._arrays import elem, needs_scalarize, scalarize
    from discopt.modeling.core import _ELEMENTWISE_FUNCS, FunctionCall

    def one_element(e: IndexExpression) -> int | None:
        if not isinstance(e.base, Variable):
            return None
        grid = np.arange(int(e.base.size)).reshape(e.base.shape or (1,))
        try:
            picked = np.asarray(grid[e.index])
        except (IndexError, TypeError):
            return None
        return int(picked) if picked.ndim == 0 else None

    if not needs_scalarize(expr, one_element):
        return expr
    for e in _nodes(expr):
        if isinstance(e, FunctionCall):
            f = e.func_name
            if f not in _ELEMENTWISE_FUNCS and f != "prod" and not f.startswith("norm"):
                return None
    try:
        out = scalarize(expr)
    except (ValueError, IndexError, TypeError):
        return None  # e.g. a matrix norm: no scalar algebra stands for it
    return elem(out, ()) if out.ndim == 0 else None


def _nodes(expr: Expression):
    """Every distinct node of ``expr``."""
    stack: list[Any] = [expr]
    seen: set[int] = set()
    while stack:
        e = stack.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        yield e
        kids = [getattr(e, a, None) for a in ("left", "right", "operand", "base")]
        for a in ("args", "terms"):
            kids += list(getattr(e, a, None) or ())
        stack.extend(k for k in kids if isinstance(k, Expression))


def objective_pairs(model: Model) -> tuple[float, list[list]]:
    """``(constant, [[coefficient, term], ...])`` of the objective, over scalars where it
    can be: ``dm.sum(x**2)`` over all blocks is one term per element, so it links none."""
    from discopt.ro.formulations._common import additive_terms

    assert model._objective is not None
    expr = model._objective.expression
    scalar = scalar_form(expr)
    return additive_terms(expr if scalar is None else scalar)


def read_rows(model: Model) -> RowModel:
    """Read ``model`` into a :class:`RowModel`.

    ``NotImplementedError`` for a constraint kind that is not an algebraic row (SOS,
    indicator, disjunction): reformulate it first, e.g. with ``gdp_method``.
    """
    from scipy.sparse import csr_matrix

    from discopt._relax.affine_array import NotAffineError, affine_of
    from discopt._relax.gdp_reformulate import _extract_body_terms
    from discopt._relax.scalarize import scalar_elements, static_shape
    from discopt.decomposition._linear import _ArenaRows
    from discopt.decomposition.structure import flat_bounds
    from discopt.ro.formulations._common import additive_terms

    # As Model.solve does: canonicalizes shared sums the readers would walk as a tree.
    model.validate()
    n = sum(int(v.size) for v in model._variables)
    offsets = _offsets(model)
    arena = _ArenaRows(model, n)
    affine_memo: dict = {}

    def affine(expr):
        """The reader of last resort, for what the other two cannot read: ``c @ x`` as one
        term of a nonlinear objective, or over a one-element array, or a sum in one element
        of an array row. The map is exact, so an answer proves ``expr`` linear."""
        try:
            aff = affine_of(expr, lambda v: offsets[v.name], n, memo=affine_memo)
        except NotAffineError:
            return None
        if aff.size != 1:
            return None
        off = float(np.asarray(aff.b).reshape(-1)[0])
        if aff.M is None:
            return ({}, off) if np.isfinite(off) else None
        M = csr_matrix(aff.M)
        M.sum_duplicates()
        if not (np.isfinite(off) and np.all(np.isfinite(M.data))):
            return None
        return dict(zip(M.indices.tolist(), M.data.tolist())), off

    def linear(expr, index):
        # Term by term: the walker below recurses once per ``+`` of a Python ``sum``.
        const, pairs = additive_terms(expr)
        res: tuple[dict[int, float], float] | None = ({}, float(const))
        for coef, term in pairs:
            try:
                part = _extract_body_terms(term, model, n)
            except (TypeError, ValueError, IndexError, NotImplementedError):
                part = None  # a spelling this walker cannot read; the arena may
            if part is None:
                res = None
                break
            acc = res[0]
            for j, v in part[0].items():
                acc[j] = acc.get(j, 0.0) + coef * v
            res = (acc, res[1] + coef * part[1])
        if res is not None:
            terms, off = res
        else:
            got = None if index is None else arena.row(None if index == "obj" else index)
            if got is not None:
                vec, off = got
                terms = {int(j): float(vec[j]) for j in np.flatnonzero(vec)}
            else:
                res = affine(expr)
                if res is None:
                    return None
                terms, off = res
        cols = np.array(sorted(j for j, v in terms.items() if v != 0.0), dtype=np.int64)
        vals = np.array([terms[int(j)] for j in cols], dtype=np.float64)
        return cols, vals, float(off)

    rows: list[Row] = []
    for i, con in enumerate(model._constraints):
        if not isinstance(con, Constraint):
            raise NotImplementedError(
                "Dantzig-Wolfe supports algebraic constraints only (got "
                f"{type(con).__name__.lstrip('_')}); reformulate it first."
            )
        shape = static_shape(con.body)
        if shape == () or shape is None:
            elements = [(-1, con.body)]
        else:
            parts = scalar_elements(con.body)
            if parts is None:
                raise NotImplementedError(
                    f"cannot split the array-valued constraint {i} into scalar rows"
                )
            elements = list(enumerate(parts))
        for k, body in elements:
            got = linear(body, i if k < 0 else None)
            if got is None:
                rows.append(Row(i, k, expression_columns(body, offsets), None, con.sense, 0.0))
            else:
                cols, vals, off = got
                rows.append(Row(i, k, cols, vals, con.sense, -off))

    # Rows that live only in the Rust builder. Row.source is -1 - (block number).
    for q, (A, x, sense, b, _) in enumerate(model._builder_linear_blocks):
        A, col = A.tocsr(), _flat_columns(x, offsets)
        for i in range(A.shape[0]):
            at = slice(A.indptr[i], A.indptr[i + 1])
            on = A.data[at] != 0.0
            cols, vals = col[A.indices[at]][on], A.data[at][on]
            order = np.argsort(cols)
            rows.append(Row(-1 - q, i, cols[order], vals[order].copy(), sense, float(b[i])))

    lb, ub = flat_bounds(model)
    integer = np.zeros(n, dtype=bool)
    for v in model._variables:
        if v.var_type in (VarType.BINARY, VarType.INTEGER):
            integer[offsets[v.name] : offsets[v.name] + int(v.size)] = True
    lb = np.where(lb <= -9.9e19, -INF, lb)
    ub = np.where(ub >= 9.9e19, INF, ub)
    lb[integer] = np.ceil(lb[integer] - 1e-9)
    ub[integer] = np.floor(ub[integer] + 1e-9)

    c, c0, nl_terms, minimize = np.zeros(n), 0.0, [], True
    if model._objective is not None:
        minimize = model._objective.sense == ObjectiveSense.MINIMIZE
        sign = 1.0 if minimize else -1.0
        expr = model._objective.expression
        bulk = model._builder_linear_objective
        if bulk is not None and getattr(model._objective, "_is_placeholder", False):
            dense = np.zeros(n)
            dense[_flat_columns(bulk[1], offsets)] = bulk[0]
            nz = np.flatnonzero(dense)
            got = nz, dense[nz], float(bulk[2])
        else:
            got = linear(expr, "obj")
        if got is not None:
            cols, vals, off = got
            c[cols], c0 = sign * vals, sign * off
        else:
            const, pairs = objective_pairs(model)
            c0 = sign * const
            for pos, (coef, term) in enumerate(pairs):
                got = linear(term, None)
                if got is not None:
                    cols, vals, off = got
                    c[cols] += sign * coef * vals
                    c0 += sign * coef * off
                else:
                    nl_terms.append((sign * coef, pos, expression_columns(term, offsets)))
    return RowModel(model, n, rows, c, c0, minimize, lb, ub, integer, nl_terms)


@dataclass
class Block:
    """One independent block. Local column ``t`` is flat column ``cols[t]``."""

    index: int
    cols: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    integer: np.ndarray
    c: np.ndarray
    #: Linear block rows, local columns.
    A: sp.csr_matrix
    sense: list[str]
    b: np.ndarray
    #: Coupling coefficients, ``(coupling rows, local columns)``.
    coupling: sp.csr_matrix
    #: Row indices of the nonlinear rows and positions of nonlinear objective terms.
    nl_rows: tuple[int, ...] = ()
    nl_terms: tuple[tuple[float, int], ...] = ()

    @property
    def n(self) -> int:
        return int(self.cols.size)

    @property
    def linear(self) -> bool:
        return not self.nl_rows and not self.nl_terms

    def linear_violation(self, x: np.ndarray) -> float:
        """Largest violation of the block's linear rows and box at ``x``, relative to
        each row's scale."""
        worst = float(max(np.max(self.lb - x, initial=0.0), np.max(x - self.ub, initial=0.0)))
        if self.b.size:
            act = self.A @ x
            scale = np.maximum(1.0, np.maximum(np.abs(self.b), abs(self.A) @ np.abs(x)))
            r = (act - self.b) / scale
            for i, s in enumerate(self.sense):
                v = r[i] if s == "<=" else (-r[i] if s == ">=" else abs(r[i]))
                worst = max(worst, float(v))
        return worst


@dataclass
class BlockClass:
    """Identical blocks. ``members[k]`` is column-aligned with ``block``."""

    index: int
    block: Block
    members: list[np.ndarray]

    @property
    def multiplicity(self) -> int:
        return len(self.members)


@dataclass
class Reformulation:
    """The decomposed model: coupling rows, block classes, static columns."""

    rows: RowModel
    coupling_rows: np.ndarray
    A: sp.csr_matrix
    sense: list[str]
    b: np.ndarray
    classes: list[BlockClass]
    static_cols: np.ndarray
    #: Coupling coefficients of the static columns, CSC.
    A_static: sp.csc_matrix = field(repr=False)

    @property
    def num_blocks(self) -> int:
        return sum(c.multiplicity for c in self.classes)

    def summary(self) -> str:
        """Human-readable summary of the partition."""
        lines = [
            f"Dantzig-Wolfe reformulation: {self.num_blocks} blocks in "
            f"{len(self.classes)} classes, {self.b.size} coupling rows, "
            f"{self.static_cols.size} static columns"
        ]
        for g in self.classes[:8]:
            kind = "linear" if g.block.linear else "nonlinear"
            lines.append(
                f"  class {g.index}: {g.multiplicity} x ({g.block.n} columns, "
                f"{g.block.b.size + len(g.block.nl_rows)} rows, {kind})"
            )
        return "\n".join(lines)


def _components(n: int, cliques: Sequence[np.ndarray]) -> np.ndarray:
    """Component label per column of the graph whose rows are ``cliques``."""
    if not cliques:
        return np.arange(n)
    r = np.repeat(np.arange(len(cliques)), [c.size for c in cliques])
    c = np.concatenate(cliques) if cliques else np.zeros(0, int)
    m = len(cliques)
    g = sp.coo_matrix((np.ones(r.size), (c, n + r)), shape=(n + m, n + m))
    _, lab = sp.csgraph.connected_components(g, directed=False)
    return np.asarray(lab[:n])


def _canonical(block: Block) -> tuple[np.ndarray, tuple]:
    """A column order and a key; blocks with equal keys are identical in that order."""
    n, m = block.n, block.b.size
    A = block.A.tocoo()
    coup = block.coupling.tocsc()
    by_col: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    by_row: list[list[tuple[int, float]]] = [[] for _ in range(m)]
    for i, j, v in zip(A.row.tolist(), A.col.tolist(), A.data.tolist()):
        by_col[j].append((i, v))
        by_row[i].append((j, v))

    def col_id(j: int) -> tuple:
        s, e = coup.indptr[j], coup.indptr[j + 1]
        return (
            float(block.c[j]),
            float(block.lb[j]),
            float(block.ub[j]),
            bool(block.integer[j]),
            tuple(sorted(zip(coup.indices[s:e].tolist(), coup.data[s:e].tolist()))),
        )

    ids = [col_id(j) for j in range(n)]

    def rank(keys: list) -> list[int]:
        order = {k: r for r, k in enumerate(sorted(set(keys)))}
        return [order[k] for k in keys]

    ccol = rank(ids)
    crow = rank(list(zip(block.sense, block.b.tolist())))
    for _ in range(6):
        nrow = rank(
            [(crow[i], tuple(sorted((ccol[j], v) for j, v in by_row[i]))) for i in range(m)]
        )
        ncol = rank(
            [(ccol[j], tuple(sorted((nrow[i], v) for i, v in by_col[j]))) for j in range(n)]
        )
        done = len(set(ncol)) == len(set(ccol)) and len(set(nrow)) == len(set(crow))
        ccol, crow = ncol, nrow
        if done:
            break
    order = sorted(range(n), key=lambda j: (ccol[j], j))
    pos = {j: t for t, j in enumerate(order)}
    row_keys = sorted(
        (block.sense[i], float(block.b[i]), tuple(sorted((pos[j], v) for j, v in by_row[i])))
        for i in range(m)
    )
    return np.array(order, dtype=np.int64), (tuple(ids[j] for j in order), tuple(row_keys))


def _reorder(block: Block, order: np.ndarray) -> Block:
    return Block(
        index=block.index,
        cols=block.cols[order],
        lb=block.lb[order],
        ub=block.ub[order],
        integer=block.integer[order],
        c=block.c[order],
        A=sp.csr_matrix(block.A[:, order]),
        sense=block.sense,
        b=block.b,
        coupling=sp.csr_matrix(block.coupling[:, order]),
    )


def build_reformulation(
    rows: RowModel, coupling: Sequence[int], *, aggregate: bool = True
) -> Reformulation:
    """Split ``rows`` at the ``coupling`` row indices. See the module docstring."""
    n = rows.n
    coup = np.array(sorted(set(int(i) for i in coupling)), dtype=np.int64)
    for i in coup:
        if not rows.rows[i].linear:
            raise NotImplementedError(
                f"coupling row {rows.row_name(int(i))} is nonlinear; Dantzig-Wolfe needs "
                "linear coupling. Move its nonlinear part into a block with an auxiliary "
                "variable."
            )
    is_coup = np.zeros(len(rows.rows), dtype=bool)
    is_coup[coup] = True

    def matrix(idx, width):
        r, c, v = [], [], []
        for k, i in enumerate(idx):
            row = rows.rows[i]
            r += [k] * row.cols.size
            c += row.cols.tolist()
            v += row.vals.tolist()
        return sp.csr_matrix((v, (r, c)), shape=(len(idx), width))

    A = matrix(coup, n)
    sense = [rows.rows[i].sense for i in coup]
    b = np.array([rows.rows[i].rhs for i in coup], dtype=np.float64)

    inner = [i for i in range(len(rows.rows)) if not is_coup[i]]
    cliques = [rows.rows[i].cols for i in inner if rows.rows[i].cols.size]
    cliques += [cols for _, _, cols in rows.nl_terms if cols.size]
    label = _components(n, cliques)
    bearing = np.zeros(n, dtype=bool)
    for cl in cliques:
        bearing[cl] = True
    static_cols = np.flatnonzero(~bearing)

    members: dict[int, list[int]] = defaultdict(list)
    for j in np.flatnonzero(bearing):
        members[int(label[j])].append(int(j))
    block_rows: dict[int, list[int]] = defaultdict(list)
    for i in inner:
        cols = rows.rows[i].cols
        if cols.size:
            block_rows[int(label[cols[0]])].append(i)
        else:
            _check_constant_row(rows, i)
    block_terms: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for coef, pos, cols in rows.nl_terms:
        if cols.size == 0:
            raise NotImplementedError("a nonlinear objective term references no variable")
        block_terms[int(label[cols[0]])].append((coef, pos))

    blocks: list[Block] = []
    Acsc = A.tocsc()
    for lab in sorted(members, key=lambda q: members[q][0]):
        cols = np.array(members[lab], dtype=np.int64)
        lin = [i for i in block_rows[lab] if rows.rows[i].linear]
        blocks.append(
            Block(
                index=len(blocks),
                cols=cols,
                lb=rows.lb[cols],
                ub=rows.ub[cols],
                integer=rows.integer[cols],
                c=rows.c[cols],
                A=sp.csr_matrix(matrix(lin, n).tocsc()[:, cols]),
                sense=[rows.rows[i].sense for i in lin],
                b=np.array([rows.rows[i].rhs for i in lin], dtype=np.float64),
                coupling=sp.csr_matrix(Acsc[:, cols]),
                nl_rows=tuple(i for i in block_rows[lab] if not rows.rows[i].linear),
                nl_terms=tuple(block_terms[lab]),
            )
        )

    classes: list[BlockClass] = []
    seen: dict[tuple, BlockClass] = {}
    for blk in blocks:
        # Averaging and rounding within a class need a bounded, convex-given-integers
        # block, so nonlinear and unbounded blocks are never merged.
        bounded = bool(np.all(blk.lb > -INF) and np.all(blk.ub < INF))
        if aggregate and blk.linear and bounded:
            order, key = _canonical(blk)
            hit = seen.get(key)
            if hit is not None:
                hit.members.append(blk.cols[order])
                continue
            blk = _reorder(blk, order)
            seen[key] = BlockClass(len(classes), blk, [blk.cols])
            classes.append(seen[key])
        else:
            classes.append(BlockClass(len(classes), blk, [blk.cols]))
    return Reformulation(
        rows=rows,
        coupling_rows=coup,
        A=A,
        sense=sense,
        b=b,
        classes=classes,
        static_cols=static_cols,
        A_static=sp.csc_matrix(Acsc[:, static_cols]),
    )


def _check_constant_row(rows: RowModel, i: int) -> None:
    r = rows.rows[i]
    tol = 1e-9 * max(1.0, abs(r.rhs))
    ok = (r.sense in ("<=", "==") and 0.0 <= r.rhs + tol) or (
        r.sense == ">=" and 0.0 >= r.rhs - tol
    )
    if r.sense == "==":
        ok = abs(r.rhs) <= tol
    if not r.linear or not ok:
        raise InfeasibleRow(rows.row_name(i))


class InfeasibleRow(ValueError):
    """A row without variables is violated: the model is infeasible as written."""


__all__ = [
    "INF",
    "Block",
    "BlockClass",
    "InfeasibleRow",
    "Reformulation",
    "Row",
    "RowModel",
    "build_reformulation",
    "expression_columns",
    "read_rows",
]
