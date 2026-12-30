"""One epigraph column per convex univariate term of a separable sum (#2895).

An outer-approximation (OA) master linearises a convex row ``sum_k w_k f_k(u_k) + l(x)
<= 0`` as a whole: one tangent fixes the slope of every term at one point. A sum of
``K`` terms whose linearisation points were visited separately needs up to one tangent
per *combination* of points. With a column ``t_k >= f_k(u_k)`` per term the same points
combine freely, because the tangents of each term are independent rows
(:cite:p:`Tawarmalani2005`). SCIP and BARON build this form for every separable
expression. Measured with a model-level prototype of it (one thread, 60 s): ``slay09m``
(18 squares in the objective) went from open to certified in 11.5 s.

This is the master-side version: the NLP subproblems keep the original model, and the
master gets, once, a *link* row per separable sum,

    l(x) + sum_k w_k t_k <= rhs            (``- eta`` as well for the objective),

and, as points are visited, tangents ``f(p) + f'(p) (a.x + c - p) <= t_k`` of the terms
the point violates.

**Validity.** Every feasible ``x`` extends to ``t_k = f_k(a_k.x + c_k)``: the link rows
then restate the model's own rows and each tangent of a convex ``f_k`` holds. The block
is added next to the aggregate cuts, so it can only tighten the master. Each side is
relaxed by the rounding error of what it is computed from
(:func:`~discopt._relax._numeric.row_roundoff_slack`).

A sum is used only if *every* nonlinear term of it is a positive multiple of one of

* ``u**p`` with ``p`` a positive even integer, or ``p > 1`` with ``u >= 0``, or ``p < 0``
  with ``u > 0``; ``-u**p`` with ``0 < p < 1`` and ``u >= 0`` (``-sqrt(u)``);
* ``exp(u)``; ``-log(u)``

with ``u`` affine. That test is also what proves the sum convex.

A row ``w f(u) + l(x) <= rhs`` with a single term needs no column: its tangents are
written with ``t = (rhs - l(x)) / w`` put in (:attr:`SeparableEpigraph.folded`). It is in
the block for the grid: with tangents along its whole range before the first tree, one
tree finds a bound that took several (the hyperbolas ``a / w <= h`` of the layout models).
"""

from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple, Optional

import numpy as np
import scipy.sparse as sp

from discopt._relax._numeric import row_roundoff_slack
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Expression,
    FunctionCall,
    SumOverExpression,
    UnaryOp,
)

__all__ = ["SeparableEpigraph", "separable_epigraph_for"]

#: A box side at or beyond this is open.
_OPEN = 1e19
#: The block is declined above this many terms: it adds one column each.
MAX_TERMS = 20_000
#: Tangents :meth:`SeparableEpigraph.add_grid` may add in all.
MAX_GRID = 4_000
#: Tangents per term it may add to reach its target error.
MAX_GRID_PER_TERM = 256
#: Grid tangents of a folded term, whose rows are most of a layout master's.
MAX_GRID_FOLDED = 8
#: Samples of a term's range that place its grid.
_GRID_SAMPLES = 512
#: An argument range this wide gets no grid.
_WIDE = 1e9
#: A tangent steeper than this is not added; its row would swamp the master's scaling.
_MAX_SLOPE = 1e8
#: Relative violation of ``t_k >= f_k(u_k)`` below which no tangent is added.
_TOL = 1e-7

_POW, _EXP, _LOG = 0, 1, 2


class _Term(NamedTuple):
    kind: int
    #: ``p`` of a power term (0 otherwise) and the sign that makes it convex.
    power: float
    sign: float
    cols: tuple[int, ...]
    vals: tuple[float, ...]
    const: float


class _Link(NamedTuple):
    #: Constraint row index, or ``None`` for the objective.
    row: Optional[int]
    cols: np.ndarray
    vals: np.ndarray
    terms: np.ndarray
    weights: np.ndarray
    rhs: float


def _scalar(e: Expression) -> Optional[float]:
    if isinstance(e, Constant) and np.size(e.value) == 1:
        return float(np.ravel(e.value)[0])
    return None


def _power_of_constants(e: Expression) -> Optional[float]:
    """``3 ** 2``: what is left of a square whose variable presolve fixed."""
    if not (isinstance(e, BinaryOp) and e.op == "**"):
        return None
    base, p = _scalar(e.left), _scalar(e.right)
    if base is None or p is None or (base <= 0.0 and p != round(p)) or (base == 0.0 and p < 0.0):
        return None
    try:
        return float(base**p)
    except OverflowError:
        return None


def _flatten(expr: Expression) -> list[tuple[float, Expression]]:
    """``expr`` as ``[(coefficient, term)]`` over its scalar sums and constant factors."""
    out: list[tuple[float, Expression]] = []
    stack = [(1.0, expr)]
    while stack:
        c, e = stack.pop()
        if isinstance(e, BinaryOp):
            if e.op in ("+", "-"):
                stack.append((c if e.op == "+" else -c, e.right))
                stack.append((c, e.left))
                continue
            left, right = _scalar(e.left), _scalar(e.right)
            if e.op == "*" and left is not None:
                stack.append((c * left, e.right))
                continue
            if e.op == "*" and right is not None:
                stack.append((c * right, e.left))
                continue
            if e.op == "/" and right:
                stack.append((c / right, e.left))
                continue
        elif isinstance(e, UnaryOp) and e.op == "neg":
            stack.append((-c, e.operand))
            continue
        elif isinstance(e, SumOverExpression):
            stack.extend((c, t) for t in reversed(e.terms))
            continue
        out.append((c, e))
    return out


class _Reader:
    """Reads separable sums over one box."""

    def __init__(self, model: Any, lb: np.ndarray, ub: np.ndarray):
        self.model = model
        self.lb = lb
        self.ub = ub
        self.n = lb.size

    def affine(self, e: Expression) -> Optional[tuple[tuple[int, ...], tuple[float, ...], float]]:
        from discopt._relax.milp_relaxation import _linear_form_terms

        form = _linear_form_terms(e, self.model, self.n)
        if form is None:
            return None
        items = sorted((j, v) for j, v in form[0].items() if v != 0.0)
        return tuple(j for j, _ in items), tuple(v for _, v in items), form[1]

    def term(self, coeff: float, e: Expression) -> Optional[tuple[float, _Term]]:
        """``(w, term)`` with ``w > 0`` and ``coeff * e == w * term``, or ``None``."""
        if not math.isfinite(coeff) or coeff == 0.0:
            return None
        kind, power, arg = _POW, 0.0, None
        if isinstance(e, FunctionCall) and len(e.args) == 1:
            arg = e.args[0]
            if e.func_name == "exp":
                kind = _EXP
            elif e.func_name == "log":
                kind = _LOG
            elif e.func_name == "sqrt":
                power = 0.5
            else:
                return None
        elif isinstance(e, BinaryOp) and e.op == "**":
            p = _scalar(e.right)
            if p is None:
                return None
            power, arg = p, e.left
        elif isinstance(e, BinaryOp) and e.op == "/":
            num = _scalar(e.left)
            if num is None:
                return None
            coeff, power, arg = coeff * num, -1.0, e.right
        elif isinstance(e, BinaryOp) and e.op == "*":
            left, right = self.affine(e.left), self.affine(e.right)
            if left is None or left != right:
                return None
            power, arg = 2.0, e.left
        if arg is None or coeff == 0.0:
            return None
        form = self.affine(arg)
        if form is None or not form[0]:
            return None
        cols, vals, const = form
        lo = const + sum(v * (self.lb[j] if v > 0 else self.ub[j]) for j, v in zip(cols, vals))
        sign = 1.0
        if kind == _LOG:
            sign = -1.0
        elif kind == _POW:
            even = power > 0.0 and power == 2.0 * round(power / 2.0)
            if even or (power > 1.0 and lo >= 0.0) or (power < 0.0 and lo > 0.0):
                pass
            elif 0.0 < power < 1.0 and lo >= 0.0:
                sign = -1.0
            else:
                return None
        if coeff * sign <= 0.0:
            return None
        return abs(coeff), _Term(kind, power, sign, cols, vals, const)

    def read(
        self, expr: Expression, sign: float
    ) -> Optional[tuple[dict[int, float], float, list[tuple[float, _Term]]]]:
        """``sign * expr`` as ``(linear, constant, [(w, term)])``, or ``None``."""
        lin: dict[int, float] = {}
        const = 0.0
        terms: list[tuple[float, _Term]] = []
        for c, e in _flatten(expr):
            fixed = _power_of_constants(e)
            if fixed is not None:
                const += sign * c * fixed
                continue
            got = None
            if not isinstance(e, FunctionCall):
                got = self.affine(e)
            if got is not None:
                for j, v in zip(got[0], got[1]):
                    lin[j] = lin.get(j, 0.0) + sign * c * v
                const += sign * c * got[2]
                continue
            term = self.term(sign * c, e)
            if term is None:
                return None
            terms.append(term)
        if not terms or not math.isfinite(const):
            return None
        return lin, const, terms


def _value_slope(
    kind: np.ndarray, power: np.ndarray, sign: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``f(u)`` and ``f'(u)`` of the convex terms; not finite outside a term's domain."""
    f = np.empty_like(u)
    g = np.empty_like(u)
    with np.errstate(all="ignore"):
        k = kind == _POW
        f[k] = np.power(u[k], power[k])
        g[k] = power[k] * np.power(u[k], power[k] - 1.0)
        k = kind == _EXP
        f[k] = g[k] = np.exp(u[k])
        k = kind == _LOG
        f[k] = np.where(u[k] > 0.0, np.log(u[k]), np.nan)
        g[k] = 1.0 / u[k]
    return sign * f, sign * g


class SeparableEpigraph:
    """The master block: columns ``t``, link rows, and the tangent pool."""

    def __init__(
        self,
        terms: list[_Term],
        links: list[_Link],
        lb: np.ndarray,
        ub: np.ndarray,
    ):
        from discopt._relax._numeric import box_magnitude

        self.links = links
        self.n_vars = int(lb.size)
        self.n_cols = len(terms)
        self.kind = np.array([t.kind for t in terms], dtype=np.intp)
        self.power = np.array([t.power for t in terms], dtype=np.float64)
        self.sign = np.array([t.sign for t in terms], dtype=np.float64)
        self.const = np.array([t.const for t in terms], dtype=np.float64)
        ptr = np.cumsum([0] + [len(t.cols) for t in terms])
        self.A = sp.csr_matrix(
            (
                np.array([v for t in terms for v in t.vals], dtype=np.float64),
                np.array([j for t in terms for j in t.cols], dtype=np.intp),
                ptr,
            ),
            shape=(self.n_cols, self.n_vars),
        )
        pos, neg = self.A.maximum(0.0), self.A.minimum(0.0)
        self.u_lo = np.asarray(pos @ lb + neg @ ub).ravel() + self.const
        self.u_hi = np.asarray(pos @ ub + neg @ lb).ravel() + self.const
        #: The argument's range over the box; ``u_lo``/``u_hi`` only place the grid.
        self.u_range = (self.u_lo.copy(), self.u_hi.copy())
        self.box = box_magnitude(lb, ub)
        self.u_mag = np.asarray(abs(self.A) @ self.box).ravel() + np.abs(self.const)
        self.t_lo = self._lower_bounds()
        with np.errstate(all="ignore"):
            ends = [
                np.abs(_value_slope(self.kind, self.power, self.sign, u)[0])
                for u in (self.u_lo, self.u_hi)
            ]
        top = np.maximum(*[np.where(np.isfinite(e), e, 0.0) for e in ends])
        self.t_mag = np.where(top < _OPEN, top, 0.0)
        #: Tangent pool: ``slope * (a_k.x) - t_k <= rhs``.
        self.pool_term: list[int] = []
        self.pool_slope: list[float] = []
        self.pool_rhs: list[float] = []
        self.pool_fractional: list[bool] = []
        self.emitted: set[int] = set()
        #: Pooled tangents left out of a master build; offered again when violated.
        self.dormant: set[int] = set()
        self._seen: set[tuple[int, float]] = set()
        self.offered = 0
        self.separations = 0

    def _lower_bounds(self) -> np.ndarray:
        """A valid lower bound of every term over its argument's range."""
        lo, hi = self.u_lo, self.u_hi
        # Minimiser: 0 for an even power, else the end the monotone term falls towards.
        even = (self.kind == _POW) & (self.power > 0.0) & (self.sign > 0.0)
        falling = (self.kind == _LOG) | (self.power < 0.0) | (self.sign < 0.0)
        at = np.where(even, np.clip(0.0, lo, hi), np.where(falling, hi, lo))
        f, _ = _value_slope(self.kind, self.power, self.sign, at)
        # Below 1e19 in the argument the value is finite or the bound is the trivial one.
        trivial = np.where((self.sign > 0.0), 0.0, -1e20)
        ok = np.isfinite(f) & (np.abs(at) < _OPEN) & (np.abs(f) < _OPEN)
        slack = 1e-9 * np.maximum(1.0, np.abs(f))
        return np.where(ok, np.maximum(np.where(ok, f, 0.0) - slack, trivial), trivial)

    @functools.cached_property
    def folded(self) -> dict[int, _Link]:
        """The row of every term that is the only term of the only sum it is in: the
        block never uses that term's column. Read once the links are complete."""
        uses: dict[int, list[_Link]] = {}
        for link in self.links:
            for k in link.terms.tolist():
                uses.setdefault(k, []).append(link)
        return {
            k: ls[0]
            for k, ls in uses.items()
            if len(ls) == 1 and ls[0].row is not None and ls[0].terms.size == 1
        }

    @property
    def rows(self) -> frozenset[int]:
        """Constraint rows the block carries."""
        return frozenset(link.row for link in self.links if link.row is not None)

    @property
    def has_objective(self) -> bool:
        return any(link.row is None for link in self.links)

    def arguments(self, x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).ravel()[: self.n_vars]
        return np.asarray(self.A @ xv).ravel() + self.const

    def start_values(self, x: np.ndarray) -> np.ndarray:
        """``t_k = f_k(u_k)`` at ``x``: the block's values at a feasible point."""
        f, _ = _value_slope(self.kind, self.power, self.sign, self.arguments(x))
        out = np.where(np.isfinite(f), np.maximum(f, self.t_lo), np.maximum(self.t_lo, 0.0))
        return np.asarray(out, dtype=np.float64)

    def link_rows(self, start: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """``(columns, values, rhs)`` of the link rows. The objective has none: the
        master minimises its sum directly (:meth:`objective`)."""
        return [
            (
                np.concatenate([link.cols, start + link.terms]),
                np.concatenate([link.vals, link.weights]),
                link.rhs,
            )
            for link in self.links
            if link.row is not None and int(link.terms[0]) not in self.folded
        ]

    def objective(self, start: int) -> tuple[np.ndarray, np.ndarray, float]:
        """``(columns, values, constant)`` of the objective sum over the block."""
        link = next(link for link in self.links if link.row is None)
        cols = np.concatenate([link.cols, start + link.terms])
        return cols, np.concatenate([link.vals, link.weights]), -link.rhs

    def without_eta(
        self, cols: np.ndarray, vals: np.ndarray, rhs: float, start: int
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """A master row with the ``eta`` column replaced by the objective sum it stands
        for, when the block carries the objective; any other row unchanged."""
        if not self.has_objective:
            return cols, vals, rhs
        cols, vals = np.asarray(cols, dtype=np.intp), np.asarray(vals, dtype=np.float64)
        at = cols == self.n_vars
        if not at.any():
            return cols, vals, rhs
        e = float(vals[at].sum())
        obj_cols, obj_vals, const = self.objective(start)
        merged, inverse = np.unique(np.concatenate([cols[~at], obj_cols]), return_inverse=True)
        out = np.zeros(merged.size)
        np.add.at(out, inverse, np.concatenate([vals[~at], e * obj_vals]))
        return merged, out, rhs - e * const

    def engine_terms(self, start: int) -> dict[str, Any]:
        """The block for the MILP engine (``solve_milp(convex_terms=...)``), whose search
        then adds the tangents itself: every term, and the sums it enters."""
        folded = self.folded
        lo, hi = (np.clip(u, -_OPEN, _OPEN) for u in self.u_range)
        out: dict[str, Any] = {
            "kind": self.kind.tolist(),
            "power": self.power.tolist(),
            "sign": self.sign.tolist(),
            "const": self.const.tolist(),
            "lo": lo.tolist(),
            "hi": hi.tolist(),
            "mag": self.u_mag.tolist(),
            "col": [-1 if k in folded else start + k for k in range(self.n_cols)],
            "arg_ptr": self.A.indptr.tolist(),
            "arg_col": self.A.indices.tolist(),
            "arg_val": self.A.data.tolist(),
            "rhs": [None if link.row is None else float(link.rhs) for link in self.links],
        }
        for name, idx, val, of in (
            ("term", "term", "weight", lambda link: (link.terms, link.weights)),
            ("lin", "lin_col", "lin_val", lambda link: (link.cols, link.vals)),
        ):
            pairs = [of(link) for link in self.links]
            out[f"{name}_ptr"] = [0, *np.cumsum([p[0].size for p in pairs]).tolist()]
            out[idx] = [int(j) for p in pairs for j in p[0]]
            out[val] = [float(v) for p in pairs for v in p[1]]
        return out

    def columns(self, x: np.ndarray, start: int) -> np.ndarray:
        """The value of every term's column at a master point ``x``; of a folded term, what
        its row leaves for it."""
        t = np.array(x[start : start + self.n_cols], dtype=np.float64)
        for k, link in self.folded.items():
            t[k] = (link.rhs - float(link.vals @ x[link.cols])) / float(link.weights[0])
        return t

    def understates(self, master_x: np.ndarray, start: int) -> bool:
        """Is a sum of the block violated at ``master_x``'s own ``x``, or its objective
        worth more there than the master's value?"""
        x = np.asarray(master_x, dtype=np.float64).ravel()
        f, _ = _value_slope(self.kind, self.power, self.sign, self.arguments(x))
        f = np.where(np.isfinite(f), f, np.inf)
        t = self.columns(x, start)
        for link in self.links:
            value = float(link.vals @ x[link.cols]) + float(link.weights @ f[link.terms])
            if link.row is None:
                top = float(link.vals @ x[link.cols]) + float(link.weights @ t[link.terms])
            else:
                top = link.rhs
            if value - top > 1e-6 * max(1.0, abs(top) if link.row is None else 1.0):
                return True
        return False

    def carries(self, nonlinear_rows: list[int], *, objective: bool) -> bool:
        """Is every nonlinear row (and the objective, if ``objective``) a sum of
        univariate terms this block handles?"""
        return (self.has_objective or not objective) and self.rows.issuperset(nonlinear_rows)

    def _in_domain(self, u: np.ndarray) -> np.ndarray:
        """``u`` moved into the box and off the open end of a ``log`` or a power."""
        u = np.minimum(np.maximum(u, self.u_lo), self.u_hi)
        edge = np.maximum(self.u_lo, 1e-4 * np.maximum(1.0, np.minimum(self.u_hi, 1.0)))
        needs = (self.kind == _LOG) | ((self.kind == _POW) & (self.power < 1.0))
        return np.asarray(np.where(needs & (u <= 0.0), edge, u), dtype=np.float64)

    def add_point(
        self, x: np.ndarray, *, t: Optional[np.ndarray] = None, fractional: bool = False
    ) -> int:
        """Pool the tangent at ``x`` of every term, or, given ``t``, of every term that
        exceeds it. Returns the number of new tangents."""
        return self._add(self.arguments(x), t=t, fractional=fractional)

    def open_terms(self) -> np.ndarray:
        """Terms whose argument has no usable finite range."""
        return np.flatnonzero(~(self.u_hi - self.u_lo < _WIDE))

    def set_ranges(self, terms: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
        """Narrow where the grid puts tangents; no bound is derived from a range set here."""
        self.u_lo[terms] = np.maximum(self.u_lo[terms], lo)
        self.u_hi[terms] = np.minimum(self.u_hi[terms], hi)

    def focus(self, lb: np.ndarray, ub: np.ndarray, binary: np.ndarray) -> int:
        """Narrow the grid of every term whose rows binaries switch to the arguments the
        rows allow once switched on. ``sum (x_i - c_i)^2 <= r^2 + M (1 - y)`` needs its
        tangents within ``r`` of ``c``: with ``y = 0`` it holds anyway. Placement only, as
        :meth:`set_ranges`. Returns the number of terms narrowed."""
        width = self.u_hi - self.u_lo
        s = np.linspace(0.0, 1.0, _GRID_SAMPLES + 1)
        u = self._in_domain(
            self.u_lo + s[:, None] * np.where((width > 0.0) & (width < _WIDE), width, np.nan)
        )
        f = self._values(u)[0]
        with np.errstate(all="ignore"):
            least = np.nanmin(np.where(np.isfinite(f), f, np.inf), axis=0)
        keep = np.zeros(f.shape, dtype=bool)
        switched = np.zeros(self.n_cols, dtype=bool)
        for link in self.links:
            t = link.terms
            on = binary[link.cols]
            if link.row is None or not on.any():
                keep[:, t] = True
                continue
            low = np.where(link.vals > 0.0, lb[link.cols], ub[link.cols])
            room = link.rhs - float(link.vals @ np.where(on, link.vals > 0.0, low))
            floor = link.weights * least[t]
            with np.errstate(invalid="ignore"):
                cap = (room - (floor.sum() - floor)) / link.weights
                keep[:, t] |= f[:, t] <= cap
            switched[t] = True
        done = 0
        for k in np.flatnonzero(switched & keep.any(axis=0) & ~keep.all(axis=0)).tolist():
            at = np.flatnonzero(keep[:, k])
            # One sample more on either side, so the whole range is inside.
            a, b = max(int(at[0]) - 1, 0), min(int(at[-1]) + 1, _GRID_SAMPLES)
            self.u_lo[k], self.u_hi[k] = u[a, k], u[b, k]
            done += 1
        return done

    def _grid(self, k: int) -> np.ndarray:
        """``k`` arguments per term (rows), ``nan`` for an open one, spaced so that every
        interval between two tangents has about the same error: evenly for a square,
        denser at the small end for ``1/u``. The error over a step ``du`` across which
        the slope turns by ``dg`` is proportional to ``du * dg``."""
        width = self.u_hi - self.u_lo
        width = np.where((width > 0.0) & (width < _WIDE), width, np.nan)
        s = np.linspace(0.0, 1.0, _GRID_SAMPLES + 1)
        u = self._in_domain(self.u_lo + s[:, None] * width)
        g = self._values(u)[1]
        with np.errstate(all="ignore"):
            step = np.sqrt(np.maximum(np.diff(g, axis=0) * np.diff(u, axis=0), 0.0))
        step = np.where(np.isfinite(step), step, 0.0)
        at = np.concatenate([np.zeros((1, self.n_cols)), np.cumsum(step, axis=0)])
        want = (np.arange(k) + 0.5) / max(k, 1)
        out = np.full((k, self.n_cols), np.nan)
        for t in np.flatnonzero(np.isfinite(width)).tolist():
            total = at[-1, t]
            out[:, t] = np.interp(want * total, at[:, t], u[:, t]) if total > 0.0 else u[0, t]
        return out

    def _grid_error(self, k: int) -> float:
        """How far the objective can exceed the maximum of ``k`` tangents per term."""
        u = self._in_domain(self._grid(k))
        f, g = (np.asarray(a) for a in self._values(u))
        total = 0.0
        for link in self.links:
            if link.row is not None:
                continue
            t = link.terms
            with np.errstate(all="ignore"):
                du = np.diff(u[:, t], axis=0)
                rise = np.diff(f[:, t], axis=0) - g[:-1, t] * du
                turn = np.diff(g[:, t], axis=0)
                # Neighbouring tangents meet at ``u_i + s``; the error there bounds the
                # whole interval's.
                s = np.where(turn > 0.0, (g[1:, t] * du - np.diff(f[:, t], axis=0)) / turn, 0.0)
                at = u[:-1, t] + s
                gap = self._values(at, t)[0] - (f[:-1, t] + g[:-1, t] * s)
            worst = np.max(np.where(np.isfinite(rise), gap, np.inf), axis=0)
            total += float(link.weights @ worst)
        return total

    def _values(
        self, u: np.ndarray, terms: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        t = np.arange(self.n_cols) if terms is None else terms
        shape = u.shape
        f, g = _value_slope(
            np.broadcast_to(self.kind[t], shape),
            np.broadcast_to(self.power[t], shape),
            np.broadcast_to(self.sign[t], shape),
            u,
        )
        return f, g

    def add_grid(self, per_term: int, *, target: float = 0.0, in_rows: Optional[int] = None) -> int:
        """Pool evenly spaced tangents over the range of every term that has a finite one,
        at most ``MAX_GRID`` in all: ``per_term`` each, or, when the block carries only the
        objective, as many as put it within ``target`` of the sum if that is affordable.
        Terms the objective does not use get at most ``in_rows``. Returns the number per
        term."""
        limit = MAX_GRID // max(1, self.n_cols)
        k = min(int(per_term), limit)
        if target > 0.0 and k and self.has_objective and not self.rows:
            fine = k
            while fine <= min(limit, MAX_GRID_PER_TERM):
                if self._grid_error(fine) <= target:
                    k = fine
                    break
                fine *= 2
        count = np.full(self.n_cols, k)
        count[list(self.folded)] = min(k, MAX_GRID_FOLDED)
        if in_rows is not None:
            elsewhere = np.ones(self.n_cols, dtype=bool)
            for link in self.links:
                if link.row is None:
                    elsewhere[link.terms] = False
            count[elsewhere] = np.minimum(count[elsewhere], in_rows)
        for q in np.unique(count).tolist():
            for u in self._grid(q):
                self._add(np.where(count == q, u, np.nan))
        return k

    def add_midpoints(self, x: np.ndarray) -> int:
        """Pool tangents halfway between each term's argument at ``x`` and the nearest
        tangent on either side: where the block is loosest around ``x``."""
        u = self._in_domain(self.arguments(x))
        below, above = np.full(self.n_cols, np.nan), np.full(self.n_cols, np.nan)
        for k, p in self._seen:
            gap = p - u[k]
            if abs(gap) <= 1e-6 * max(1.0, abs(u[k])):
                continue
            side = above if gap > 0.0 else below
            if not abs(p - u[k]) >= abs(side[k] - u[k]):
                side[k] = p
        return self._add(0.5 * (u + below)) + self._add(0.5 * (u + above))

    def _add(
        self, u: np.ndarray, *, t: Optional[np.ndarray] = None, fractional: bool = False
    ) -> int:
        """Pool the tangent of term ``k`` at argument ``u[k]`` (``nan``: none)."""
        # A master point may sit a tolerance outside the box, where a term need not exist.
        u = self._in_domain(u)
        f, g = _value_slope(self.kind, self.power, self.sign, u)
        usable = np.isfinite(f) & np.isfinite(g) & (np.abs(g) <= _MAX_SLOPE)
        if t is not None:
            usable &= f - t > _TOL * np.maximum(1.0, np.abs(f))
        added = 0
        for k in np.flatnonzero(usable).tolist():
            key = (k, float(u[k]))
            if key in self._seen:
                continue
            self._seen.add(key)
            uk, fk, gk = float(u[k]), float(f[k]), float(g[k])
            slack = row_roundoff_slack(abs(fk) + abs(gk) * (self.u_mag[k] + abs(uk)))
            self.pool_term.append(k)
            self.pool_slope.append(gk)
            self.pool_rhs.append(gk * (uk - float(self.const[k])) - fk + float(slack))
            self.pool_fractional.append(fractional)
            added += 1
        return added

    def pool_row(self, i: int, start: int) -> tuple[np.ndarray, np.ndarray, float]:
        k = self.pool_term[i]
        a, b = self.A.indptr[k], self.A.indptr[k + 1]
        link = self.folded.get(k)
        if link is not None:
            # w (slope a.x - rhs_i) <= w t = link.rhs - l(x)
            w = float(link.weights[0])
            merged, inverse = np.unique(
                np.concatenate([self.A.indices[a:b], link.cols]), return_inverse=True
            )
            out = np.zeros(merged.size)
            np.add.at(
                out,
                inverse,
                np.concatenate([w * self.pool_slope[i] * self.A.data[a:b], link.vals]),
            )
            return merged, out, w * self.pool_rhs[i] + link.rhs
        # ``A.indices`` is int32 (CSR); ``np.append`` with the Python int ``start + k``
        # gave int64 and warns on numpy 2.6 that it will give int32 (which overflows
        # past 2**31). Keep int64 explicitly.
        cols = np.concatenate((self.A.indices[a:b], [start + k]), axis=None, dtype=np.int64)
        vals = np.append(self.pool_slope[i] * self.A.data[a:b], -1.0)
        return cols, vals, self.pool_rhs[i]

    def pool_rows(self, start: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Every tangent that is not dormant, now emitted."""
        ids = [i for i in range(len(self.pool_term)) if i not in self.dormant]
        self.emitted.update(ids)
        return [self.pool_row(i, start) for i in ids]

    def _activity(self, x: np.ndarray, start: int) -> np.ndarray:
        """How far every pooled tangent lies above its term's column at ``x``."""
        k = np.asarray(self.pool_term, dtype=np.intp)
        lin = np.asarray(self.A @ x[: self.n_vars]).ravel()[k]
        t = self.columns(x, start)[k]
        out = np.asarray(self.pool_slope) * lin - t - np.asarray(self.pool_rhs)
        return np.asarray(out, dtype=np.float64)

    def rest(self, x: Optional[np.ndarray], start: int, first: int) -> None:
        """Make the tangents pooled since ``first`` dormant unless active at ``x``; the
        active ones are the root's, not a node's."""
        if len(self.pool_term) <= first:
            return
        if x is None:
            slack = np.full(len(self.pool_term), -np.inf)
        else:
            tk = np.abs(self.columns(x, start)[np.asarray(self.pool_term, dtype=np.intp)])
            slack = self._activity(x, start) / np.maximum(1.0, tk)
        for i in range(first, len(self.pool_term)):
            if slack[i] < -1e-6:
                self.dormant.add(i)
            else:
                self.pool_fractional[i] = False
        self.emitted -= self.dormant

    def rest_fractional(self) -> None:
        """Make every tangent found at a fractional tree node dormant."""
        self.dormant.update(i for i, frac in enumerate(self.pool_fractional) if frac)
        self.emitted -= self.dormant

    def violated(self, master_x: np.ndarray, start: int) -> list[int]:
        """Pooled tangents ``master_x`` violates that are not in the master yet."""
        if not self.pool_term:
            return []
        x = np.asarray(master_x, dtype=np.float64).ravel()
        tk = np.abs(self.columns(x, start)[np.asarray(self.pool_term, dtype=np.intp)])
        over = self._activity(x, start) > 0.5 * _TOL * np.maximum(1.0, tk)
        return [i for i in np.flatnonzero(over).tolist() if i not in self.emitted]

    def separate(
        self, master_x: np.ndarray, n_master: int, start: int, *, fractional: bool
    ) -> list[tuple[np.ndarray, float]]:
        """Dense master rows of the tangents ``master_x`` violates, now emitted."""
        x = np.asarray(master_x, dtype=np.float64).ravel()
        if x.size < start + self.n_cols or not np.isfinite(x[: self.n_vars]).all():
            return []
        self.separations += 1
        self.add_point(x, t=self.columns(x, start), fractional=fractional)
        out = []
        for i in self.violated(x, start):
            cols, vals, rhs = self.pool_row(i, start)
            row = np.zeros(n_master, dtype=np.float64)
            row[cols] = vals
            out.append((row, rhs))
            self.emitted.add(i)
            self.dormant.discard(i)
            if not fractional:
                self.pool_fractional[i] = False
        self.offered += len(out)
        return out


def separable_epigraph_for(
    model: Any,
    row_map: list[tuple[int, int, Any]],
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    eligible_rows: Optional[list[bool]] = None,
    objective: bool = True,
    skip_rows: frozenset[int] = frozenset(),
    folded_rows: bool = True,
) -> Optional[SeparableEpigraph]:
    """The block for every separable convex sum of ``model``, or ``None`` without one.

    ``row_map`` is the evaluator's ``(start, stop, constraint)`` list, ``lb``/``ub`` a
    box holding every feasible point, ``eligible_rows`` the rows the master may cut and
    ``skip_rows`` rows another block already carries. ``folded_rows`` takes in the rows
    with a single term.
    """
    from discopt._relax._numeric import box_magnitude
    from discopt.modeling.core import ObjectiveSense

    lb = np.clip(np.asarray(lb, dtype=np.float64), -1e20, 1e20)
    ub = np.clip(np.asarray(ub, dtype=np.float64), -1e20, 1e20)
    reader = _Reader(model, lb, ub)
    sums: list[tuple[Optional[int], Expression, float, float]] = []
    if objective and model._objective is not None:
        sign = 1.0 if model._objective.sense == ObjectiveSense.MINIMIZE else -1.0
        sums.append((None, model._objective.expression, sign, 0.0))
    for start, stop, con in row_map:
        if stop - start != 1 or con.sense not in ("<=", ">=") or start in skip_rows:
            continue
        if eligible_rows is not None and not (
            start < len(eligible_rows) and bool(eligible_rows[start])
        ):
            continue
        sums.append((int(start), con.body, 1.0 if con.sense == "<=" else -1.0, float(con.rhs)))

    ids: dict[_Term, int] = {}
    links: list[_Link] = []
    box = box_magnitude(lb, ub)
    raw: list[tuple[Optional[int], dict[int, float], dict[int, float], float, float]] = []
    for row, expr, sign, rhs in sums:
        got = reader.read(expr, sign)
        if got is None:
            continue
        if len(got[2]) < (1 if folded_rows and row is not None else 2):
            continue
        lin, const, terms = got
        weights: dict[int, float] = {}
        for w, term in terms:
            k = ids.setdefault(term, len(ids))
            weights[k] = weights.get(k, 0.0) + w
        if len(ids) > MAX_TERMS:
            return None
        raw.append((row, lin, weights, sign * rhs, const))
    if not raw:
        return None
    block = SeparableEpigraph(list(ids), links, lb, ub)
    for row, lin, weights, rhs, const in raw:
        cols = np.array(sorted(lin), dtype=np.intp)
        vals = np.array([lin[j] for j in cols.tolist()], dtype=np.float64)
        tk = np.array(sorted(weights), dtype=np.intp)
        weight = np.array([weights[k] for k in tk.tolist()], dtype=np.float64)
        mag = (
            float(np.abs(vals) @ box[cols])
            + float(weight @ block.t_mag[tk])
            + abs(rhs)
            + abs(const)
        )
        side = rhs - const + float(row_roundoff_slack(mag))
        links.append(_Link(row, cols, vals, tk, weight, side))
    return block
