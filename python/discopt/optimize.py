"""scipy-style array functions: ``linprog``, ``milp``, ``qp`` and ``minimize``.

For users who already hold a problem as arrays, or as a ``scipy.optimize`` call,
this module is the shortest path to discopt. Each function mirrors a scipy
signature, builds a :class:`~discopt.modeling.core.Model` from its arguments, and
solves it with :meth:`Model.solve`, so the result is discopt's *global*,
certified answer rather than scipy's local one::

    from discopt.optimize import linprog, milp, minimize   # was: scipy.optimize
    import discopt.np as np                                # was: import numpy as np

    res = minimize(lambda x: np.sum(np.sin(3 * x) + x**2), x0=[0.5, 0.5],
                   bounds=[(-2, 2)] * 2, integrality=[1, 0])
    res.x, res.fun, res.success           # scipy's fields
    res.bound, res.gap, res.gap_certified  # plus the certificate

=================  ===============================  ==============================
function           problem                          signature modelled on
=================  ===============================  ==============================
:func:`linprog`    LP / MILP                        ``scipy.optimize.linprog``
:func:`milp`       MILP                             ``scipy.optimize.milp``
:func:`qp`         (MI)QP / QCQP, nonconvex too     ``0.5 x'Px + q'x`` (qpsolvers)
:func:`minimize`   NLP / MINLP                      ``scipy.optimize.minimize``
=================  ===============================  ==============================

How :func:`minimize` reads ``fun``
----------------------------------
``fun`` and every constraint function are called **once**, with the decision
vector as a discopt expression, and what they return is the model. That is what
lets discopt prove a global bound, and it is the one real difference from scipy:
the function must be written with operations discopt can represent. Arithmetic,
``@``, indexing and slicing already work. numpy's ufuncs (``np.exp``, ``np.sin``,
``np.linalg.norm``, ...) do not accept an expression; write ``import discopt.np as
np`` instead of ``import numpy as np`` and the same code works on both arrays and
expressions. A function that branches on the value of ``x`` (``if x[0] > 0``,
``float(x[0])``, ``max(x)``) cannot be traced; :class:`TracingError` says so and
names the alternative (``discopt.np.maximum``, or ``blackbox=True`` with
derivatives, which gives up the certificate).

Results
-------
Every function returns an :class:`OptimizeResult`, a ``scipy.optimize.OptimizeResult``
with scipy's fields (``x``, ``fun``, ``success``, ``status``, ``message``, and per
function ``slack``/``con``/``ineqlin``/``eqlin`` or ``mip_node_count``/
``mip_dual_bound``/``mip_gap``) plus discopt's: ``bound``, ``gap``,
``gap_certified``, ``discopt_status``, ``model`` and the full ``solve_result``.

``status`` follows scipy's integer codes: 0 solved (certified optimal, or a local
optimum for ``method="local"``; check ``gap_certified``), 1 a limit was reached
(``x`` may still hold the best point found), 2 infeasible, 3 unbounded, 4 other.
"""

from __future__ import annotations

import numbers
from typing import Any, Callable, Optional

import numpy as np
import scipy.optimize as _sopt
import scipy.sparse as sp

__all__ = [
    "OptimizeResult",
    "QuadraticConstraint",
    "TracingError",
    "linprog",
    "milp",
    "minimize",
    "qp",
]

_INF = np.inf


# ─────────────────────────────── result ───────────────────────────────


class OptimizeResult(_sopt.OptimizeResult):
    """``scipy.optimize.OptimizeResult`` plus discopt's certificate.

    scipy's fields: ``x``, ``fun``, ``success``, ``status``, ``message``, and,
    where they apply, ``slack``, ``con``, ``ineqlin``, ``eqlin``,
    ``mip_node_count``, ``mip_dual_bound``, ``mip_gap``.

    discopt's fields:

    ``bound``
        Proved lower bound on the optimum (``None`` when none was proved).
    ``gap``
        Relative gap between ``fun`` and ``bound``.
    ``gap_certified``
        Whether ``bound`` is a certificate. ``False`` for a local solve.
    ``discopt_status``
        discopt's own status string (``"optimal"``, ``"feasible"``,
        ``"local_optimal"``, ...; see :mod:`discopt.status`).
    ``model``
        The :class:`~discopt.modeling.core.Model` that was solved.
    ``solve_result``
        The full :class:`~discopt.modeling.core.SolveResult`.
    """


#: discopt status -> (scipy status code, success)
_STATUS = {
    "optimal": (0, True),
    "local_optimal": (0, True),
    "feasible": (1, False),
    "time_limit": (1, False),
    "node_limit": (1, False),
    "iteration_limit": (1, False),
    "local_limit": (1, False),
    "infeasible": (2, False),
    "unbounded": (3, False),
}

_MESSAGE = {
    "optimal": "Optimization terminated successfully: certified global optimum.",
    "local_optimal": "Local optimum found (no global certificate).",
    "feasible": "A limit was reached; x is the best feasible point found.",
    "time_limit": "Time limit reached.",
    "node_limit": "Node limit reached.",
    "iteration_limit": "Iteration limit reached.",
    "local_limit": "The local solver stopped on a limit; x is its last point.",
    "infeasible": "The problem is infeasible (certified).",
    "local_infeasible": "The local solver did not find a feasible point (no proof).",
    "unbounded": "The problem is unbounded.",
    "unknown": "The search ended without a feasible point and without a proof of infeasibility.",
}


def _iterations(sr) -> Optional[int]:
    """scipy's ``nit``: the branch-and-bound node count of a tree search, the
    interior-point iteration count of a single local solve where the route records
    it, and ``None`` where it does not (the POUNCE NLP arm records none), rather
    than a ``0`` that would read as "no iterations"."""
    stats = sr.solver_stats or {}
    if "pounce/iterations" in stats:
        return int(stats["pounce/iterations"])
    if str(sr.algorithm_route or "").startswith("pounce:"):
        return None
    return int(sr.node_count or 0)


def _result(sr, cols: "_Columns", model, extra: Optional[dict] = None) -> OptimizeResult:
    status = str(sr.status)
    code, success = _STATUS.get(status, (4, False))
    message = _MESSAGE.get(status, f"discopt status {status!r}.")
    limits = ("time_limit", "node_limit", "iteration_limit")
    if status == "feasible" and str(sr.termination) not in limits:
        # A feasible point with no limit reached: the search ended without proving a
        # bound (an uncertifiable term, e.g. a black box). Not a scipy "limit" (1).
        code = 4
        message = "A feasible point was found, but no global bound was proved" + (
            "." if sr.bound is None else f" closing the gap (bound {sr.bound})."
        )
    if sr.error:
        message += f" {sr.error}"
    x = cols.values(sr)
    res = OptimizeResult(
        x=x,
        fun=None if sr.objective is None else float(sr.objective),
        success=success,
        status=code,
        message=message,
        bound=None if sr.bound is None else float(sr.bound),
        gap=None if sr.gap is None else float(sr.gap),
        gap_certified=bool(sr.gap_certified),
        discopt_status=status,
        nit=_iterations(sr),
        model=model,
        solve_result=sr,
    )
    if extra:
        res.update(extra)
    return res


# ─────────────────────────────── inputs ───────────────────────────────


def _is_scalar_bound(v: Any) -> bool:
    return v is None or isinstance(v, numbers.Real)


def _side(v: Any, n: int, fill: float, what: str) -> np.ndarray:
    """One side of a bound, as a float array with ``None`` read as ``fill``."""
    if v is None:
        return np.full(n, fill)
    arr = np.asarray(v, dtype=object)
    if arr.dtype == object:
        arr = np.where(arr == None, fill, arr)  # noqa: E711 - elementwise None test
    arr = np.asarray(arr, dtype=np.float64)
    try:
        arr = np.broadcast_to(arr, (n,)).astype(np.float64)
    except ValueError:
        raise ValueError(f"{what} has shape {np.shape(v)}, expected ({n},)") from None
    if np.isnan(arr).any():
        raise ValueError(f"{what} contains NaN; use None or +/-inf for an open side")
    return arr


def _parse_bounds(
    bounds: Any, n: int, default: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Variable bounds in any form scipy accepts, as ``(lb, ub)`` arrays.

    ``None`` (the default for the function), a ``scipy.optimize.Bounds``, a single
    ``(min, max)`` pair applied to every variable, a sequence of ``n`` pairs, or an
    ``(n, 2)`` array. ``None`` on a side means that side is open.
    """
    if bounds is None:
        return np.full(n, default[0], dtype=np.float64), np.full(n, default[1], dtype=np.float64)
    if isinstance(bounds, _sopt.Bounds):
        lb = _side(bounds.lb, n, -_INF, "Bounds.lb")
        ub = _side(bounds.ub, n, _INF, "Bounds.ub")
    else:
        seq = bounds.tolist() if isinstance(bounds, np.ndarray) else bounds
        if (
            isinstance(seq, (tuple, list))
            and len(seq) == 2
            and all(_is_scalar_bound(b) for b in seq)
        ):
            pairs = [tuple(seq)] * n  # one (min, max) pair for every variable
        else:
            pairs = list(seq)
            if len(pairs) == 1 and n != 1:
                pairs = pairs * n  # scipy: a single pair in a sequence applies to all
            if len(pairs) != n:
                raise ValueError(
                    f"bounds has {len(pairs)} entries for {n} variables; pass one "
                    "(min, max) pair per variable, or a single pair for all of them"
                )
        lo, hi = [], []
        for k, p in enumerate(pairs):
            if p is None:
                p = (None, None)
            if len(p) != 2:
                raise ValueError(f"bounds[{k}] = {p!r} is not a (min, max) pair")
            lo.append(p[0])
            hi.append(p[1])
        lb = _side(lo, n, -_INF, "lower bounds")
        ub = _side(hi, n, _INF, "upper bounds")
    if (lb == _INF).any() or (ub == -_INF).any():
        raise ValueError("a variable has lower bound +inf or upper bound -inf")
    return lb, ub


def _parse_integrality(integrality: Any, n: int) -> np.ndarray:
    """scipy's integrality codes as a boolean mask (``True`` = integer)."""
    if integrality is None:
        return np.zeros(n, dtype=bool)
    arr = np.asarray(integrality)
    try:
        arr = np.broadcast_to(arr, (n,))
    except ValueError:
        raise ValueError(f"integrality has shape {arr.shape}, expected ({n},)") from None
    codes = arr.astype(np.int64)
    if not np.array_equal(codes, arr.astype(np.float64)):
        raise ValueError("integrality entries must be the integer codes 0 or 1")
    if np.isin(codes, (2, 3)).any():
        raise NotImplementedError(
            "integrality codes 2 (semi-continuous) and 3 (semi-integer) are not "
            "supported; model the on/off logic with a binary variable instead"
        )
    if not np.isin(codes, (0, 1)).all():
        raise ValueError("integrality entries must be 0 (continuous) or 1 (integer)")
    mask: np.ndarray = codes == 1
    return mask


def _cost(c: Any) -> np.ndarray:
    arr: np.ndarray = np.asarray(c, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("the problem has no variables (c is empty)")
    if not np.isfinite(arr).all():
        raise ValueError("c contains a non-finite entry")
    return arr


def _matrix(A: Any, n: int, what: str):
    """``A`` as a CSR matrix with ``n`` columns (a 1-D array is one row)."""
    if sp.issparse(A):
        M = sp.csr_matrix(A, dtype=np.float64)
    else:
        arr = np.asarray(A, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"{what} must be 2-D, got shape {arr.shape}")
        M = sp.csr_matrix(arr)
    if M.shape[1] != n:
        raise ValueError(f"{what} has {M.shape[1]} columns, expected {n}")
    if M.nnz and not np.isfinite(M.data).all():
        raise ValueError(f"{what} contains a non-finite entry")
    return M


def _rhs(b: Any, m: int, what: str) -> np.ndarray:
    arr = np.asarray(b, dtype=np.float64).ravel()
    if arr.size == 1 and m != 1:
        arr = np.full(m, arr[0])
    if arr.shape != (m,):
        raise ValueError(f"{what} has {arr.size} entries, expected {m}")
    if np.isnan(arr).any():
        raise ValueError(f"{what} contains NaN")
    return arr


def _is_abc_tuple(constraints: Any) -> bool:
    """A single ``(A, lb, ub)`` constraint, as opposed to a sequence of constraints."""
    return (
        isinstance(constraints, tuple)
        and len(constraints) == 3
        and (sp.issparse(constraints[0]) or np.ndim(constraints[0]) >= 1)
        and not isinstance(
            constraints[0], (_sopt.LinearConstraint, QuadraticConstraint, tuple, dict)
        )
    )


def _linear_constraints(constraints: Any, n: int) -> list[tuple]:
    """scipy.optimize.milp's ``constraints`` as ``[(A, lb, ub), ...]``."""
    if constraints is None:
        return []
    if isinstance(constraints, _sopt.LinearConstraint):
        constraints = [constraints]
    elif _is_abc_tuple(constraints):
        constraints = [constraints]
    out = []
    for k, con in enumerate(constraints):
        if isinstance(con, _sopt.LinearConstraint):
            A, lo, hi = con.A, con.lb, con.ub
        elif isinstance(con, QuadraticConstraint):
            raise TypeError("a QuadraticConstraint is accepted by discopt.optimize.qp only")
        else:
            try:
                A, lo, hi = con
            except (TypeError, ValueError):
                raise TypeError(
                    f"constraints[{k}] is {type(con).__name__}; expected a "
                    "scipy.optimize.LinearConstraint or an (A, lb, ub) tuple"
                ) from None
        M = _matrix(A, n, f"constraints[{k}].A")
        m = M.shape[0]
        out.append(
            (
                M,
                _side(lo, m, -_INF, f"constraints[{k}].lb"),
                _side(hi, m, _INF, f"constraints[{k}].ub"),
            )
        )
    return out


def _options(options: Optional[dict], allowed: dict[str, str], where: str) -> dict:
    """Map scipy-style option names onto :meth:`Model.solve` keywords, refusing
    any name that would otherwise be silently ignored."""
    out: dict[str, Any] = {}
    for key, val in (options or {}).items():
        if key in allowed:
            if allowed[key] == "_presolve":
                if not val:
                    raise ValueError(
                        f"{where}: presolve=False is not supported; discopt's presolve "
                        "is part of how it proves its bounds"
                    )
                continue
            out[allowed[key]] = val
        else:
            raise ValueError(
                f"{where}: option {key!r} is not supported. Supported: "
                f"{sorted(allowed)}; any other Model.solve keyword can be passed "
                "as a keyword argument directly."
            )
    return out


_SOLVE_OPTIONS = {
    "time_limit": "time_limit",
    "mip_rel_gap": "gap_tolerance",
    "gap_tolerance": "gap_tolerance",
    "node_limit": "max_nodes",
    "max_nodes": "max_nodes",
    # ``disp`` prints the solver log (see ``_solve``). NOT ``stream=True``: that asks
    # for an iterator of updates and raises today -- the Pyomo plugin's ``tee`` made
    # exactly that mistake (#1178).
    "disp": "_disp",
    "threads": "threads",
    # discopt always presolves: ``presolve=True`` is accepted so scipy code ports
    # unchanged, ``presolve=False`` is refused in ``_options`` rather than ignored.
    "presolve": "_presolve",
}


# ─────────────────────────────── columns ──────────────────────────────


class _Columns:
    """The decision vector of an array problem, as model variables.

    Matrix data (rows, ``c``, ``P``) is laid onto **one variable per column type**
    -- the layout :func:`discopt.modeling.from_mps` uses -- so a MILP's integer and
    continuous columns stay plain vector variables and the rows stay matrix blocks.
    :meth:`traced` gives the vector in the caller's column order, for a function to
    be called on.
    """

    def __init__(self, model, lb: np.ndarray, ub: np.ndarray, is_int: np.ndarray, name: str = "x"):
        from discopt.modeling.core import VarBlock

        self.model = model
        self.n = lb.size
        self.is_int = is_int
        ii = np.flatnonzero(is_int)
        cc = np.flatnonzero(~is_int)
        self.blocks = []
        if ii.size:
            name_i = name if not cc.size else f"{name}_int"
            self.blocks.append(model.integer(name_i, shape=(ii.size,), lb=lb[ii], ub=ub[ii]))
        if cc.size:
            name_c = name if not ii.size else f"{name}_cont"
            self.blocks.append(model.continuous(name_c, shape=(cc.size,), lb=lb[cc], ub=ub[cc]))
        # Model column k is caller column perm[k].
        self.perm = np.concatenate([ii, cc]).astype(np.int64)
        self.single = len(self.blocks) == 1
        self.xb = self.blocks[0] if self.single else VarBlock(self.blocks)
        self.slices = []
        start = 0
        for v in self.blocks:
            self.slices.append(slice(start, start + v.size))
            start += v.size
        self._traced = None
        self._lb, self._ub = lb, ub
        self.x0: Optional[np.ndarray] = None

    # -- matrix data ------------------------------------------------------

    def add_rows(self, A, lo: np.ndarray, hi: np.ndarray, name: str) -> dict[str, np.ndarray]:
        """``lo <= A x <= hi`` as matrix blocks; returns the row indices per block."""
        bad = np.flatnonzero((lo == _INF) | (hi == -_INF))
        if bad.size:
            raise ValueError(
                f"{name}: row {int(bad[0])} has lower bound +inf or upper bound -inf, "
                "which no point satisfies"
            )
        A = A.tocsc()[:, self.perm].tocsr()
        eq = np.isfinite(lo) & np.isfinite(hi) & (lo == hi)
        le = np.isfinite(hi) & ~eq
        ge = np.isfinite(lo) & ~eq
        rows = {}
        for sense, mask, rhs, tag in (
            ("==", eq, hi, "eq"),
            ("<=", le, hi, "le"),
            (">=", ge, lo, "ge"),
        ):
            if mask.any():
                bname = f"{name}_{tag}"
                self.model.add_linear_constraints(A[mask], self.xb, sense, rhs[mask], name=bname)
                rows[bname] = np.flatnonzero(mask)
        return rows

    def linear_expr(self, c: np.ndarray):
        """``c'x`` as an expression over the column blocks."""
        import discopt.modeling as dm

        c = c[self.perm]
        expr = None
        for var, sl in zip(self.blocks, self.slices):
            if np.any(c[sl] != 0.0):
                term = dm.sum(c[sl] * var)
                expr = term if expr is None else expr + term
        return expr

    def quadratic_expr(self, P):
        """``0.5 x'Px`` as a sum of scalar terms ``w * x[i] * x[j]`` over the upper
        triangle of the symmetric part of ``P`` (``None`` when ``P`` is zero).

        Written on the traced vector with integer subscripts: the Rust model repr
        refuses a gathered (array-subscript) product, which turns FBBT/presolve off
        for the whole solve. Measured on ``sum(x) s.t. 0.5 x'(2I)x <= 1``, n = 300:
        0.17 s in this form against 3.1 s as ``x @ P @ x``.
        """
        import discopt.modeling as dm

        upper = sp.triu(_symmetric(P, self.n)).tocoo()
        if upper.nnz == 0:
            return None
        x = self.traced()
        w = np.where(upper.row == upper.col, 0.5, 1.0) * upper.data
        # ``w * x_i**2`` and ``w * (x_i * x_j)``, never ``(w * x_i) * x_j``: on
        # ``min x0 + x1 s.t. 1.0*x0*x0 + 1.0*x1*x1 <= 1`` (free x) the latter fails
        # the convex-NLP KKT certificate (status iteration_limit) where
        # ``x0**2 + x1**2`` certifies (measured 2026-11-29).
        terms = [
            float(v) * (x[int(i)] ** 2 if i == j else x[int(i)] * x[int(j)])
            for i, j, v in zip(upper.row, upper.col, w)
        ]
        return dm.sum(terms)

    def set_objective(self, c: np.ndarray, P=None, constant: float = 0.0) -> None:
        """Minimize ``0.5 x'Px + c'x + constant``.

        Through the builder fast path (:meth:`Model.add_linear_objective` /
        :meth:`Model.add_quadratic_objective`) whenever one vector variable holds the
        columns; a mixed-integrality linear objective is a sum over the two blocks,
        as :func:`discopt.modeling.from_mps` writes it, and a mixed quadratic one
        goes onto the traced vector.
        """
        if P is not None:
            Ps = _symmetric(P, self.n)
            if Ps.nnz:
                self.model.add_quadratic_objective(Ps, c, self.traced(), constant=constant)
                return
        if self.single:
            self.model.add_linear_objective(c[self.perm], self.blocks[0], constant=constant)
            return
        from discopt.modeling.core import Constant

        expr = Constant(np.float64(constant))
        lin = self.linear_expr(c)
        if lin is not None:
            expr = expr + lin
        self.model.minimize(expr)

    # -- functions --------------------------------------------------------

    def traced(self):
        """The decision vector, in caller column order, as one vector expression.

        One column type: the variable itself. Mixed: a continuous vector ``x``
        tied to the integer block by ``x[i] == x_int[k]`` rows, so a function sees a
        single vector expression (``dm`` functions, slicing, ``@``) whatever the
        integrality pattern. The rows are exact equalities; presolve folds them.
        """
        if self._traced is not None:
            return self._traced
        if self.single and np.array_equal(self.perm, np.arange(self.n)):
            self._traced = self.blocks[0]
            return self._traced
        x = self.model.continuous("x", shape=(self.n,), lb=self._lb, ub=self._ub)
        # x[perm[k]] - xb[k] == 0, one row per column.
        k = np.arange(self.n)
        link = sp.csr_matrix(
            (
                np.concatenate([np.ones(self.n), -np.ones(self.n)]),
                (np.concatenate([k, k]), np.concatenate([self.perm, self.n + k])),
            ),
            shape=(self.n, 2 * self.n),
        )
        self.model.add_linear_constraints(link, [x, *self.blocks], "==", 0.0, name="x_link")
        self._traced = x
        return x

    def initial(self, x0: Any) -> dict:
        """``initial_solution`` for :meth:`Model.solve` from a caller-order point."""
        x0 = np.asarray(x0, dtype=np.float64).ravel()
        if x0.size != self.n:
            raise ValueError(f"x0 has {x0.size} entries, expected {self.n}")
        x0 = np.clip(x0, self._lb, self._ub)
        x0 = np.where(self.is_int, np.round(x0), x0)
        self.x0 = x0
        out = {}
        xm = x0[self.perm]
        for var, sl in zip(self.blocks, self.slices):
            out[var] = xm[sl]
        if self._traced is not None and all(self._traced is not v for v in self.blocks):
            out[self._traced] = x0
        return out

    def probe_point(self) -> np.ndarray:
        """A point inside the bounds (``x0`` once set), for sizing a black box."""
        if self.x0 is not None:
            return self.x0.copy()
        return np.clip(np.zeros(self.n), self._lb, self._ub)

    def values(self, sr) -> Optional[np.ndarray]:
        """The solve's point in caller column order (``None`` when it has none)."""
        if sr.x is None:
            return None
        xm = np.concatenate(
            [np.asarray(sr.x[v.name], dtype=np.float64).ravel() for v in self.blocks]
        )
        out = np.empty(self.n)
        out[self.perm] = xm
        return out


def _symmetric(P, n: int):
    M = (
        sp.csr_matrix(P, dtype=np.float64)
        if sp.issparse(P)
        else sp.csr_matrix(np.asarray(P, dtype=np.float64))
    )
    if M.shape != (n, n):
        raise ValueError(f"P has shape {M.shape}, expected ({n}, {n})")
    if M.nnz and not np.isfinite(M.data).all():
        raise ValueError("P contains a non-finite entry")
    if (M != M.T).nnz:
        M = (0.5 * M + 0.5 * M.T).tocsr()
    M.eliminate_zeros()
    return M


def _model(name: str):
    from discopt.modeling.core import Model

    return Model(name)


def _solve(model, solve_kw: dict):
    """:meth:`Model.solve`, printing discopt's INFO log to stdout when ``disp``.

    discopt reports progress through the ``discopt`` logger; showing it means a
    stdout handler and an INFO level for the call, both restored afterwards (the
    same as ``discopt.pyomo``'s ``tee=True``).
    """
    import logging
    import sys

    kw = dict(solve_kw)
    if not kw.pop("_disp", False):
        return model.solve(**kw)
    log = logging.getLogger("discopt")
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(message)s"))
    previous = log.level
    lift = previous == logging.NOTSET or previous > logging.INFO
    log.addHandler(handler)
    if lift:
        log.setLevel(logging.INFO)
    try:
        return model.solve(**kw)
    finally:
        log.removeHandler(handler)
        handler.flush()
        if lift:
            log.setLevel(previous)


def _row_duals(sr, rows: dict[str, np.ndarray], m: int) -> Optional[np.ndarray]:
    """Per-row duals of one user constraint group, ``None`` if the solve has none."""
    duals = sr.constraint_duals
    if not duals or m == 0:
        return None if m else np.zeros(0)
    out = np.zeros(m)
    for bname, idx in rows.items():
        d = duals.get(bname)
        if d is None:
            return None
        d = np.asarray(d, dtype=np.float64).ravel()
        if d.size != idx.size:
            return None
        out[idx] = d
    return out


# ─────────────────────────────── linprog ──────────────────────────────

_LINPROG_METHODS = {None, "highs", "highs-ds", "highs-ipm"}


def linprog(
    c,
    A_ub=None,
    b_ub=None,
    A_eq=None,
    b_eq=None,
    bounds=(0, None),
    method: Optional[str] = None,
    callback: Optional[Callable] = None,
    options: Optional[dict] = None,
    x0=None,
    integrality=None,
    *,
    use_x0: bool = False,
    **solve_kwargs: Any,
) -> OptimizeResult:
    """Minimize ``c @ x`` subject to linear rows and bounds, as ``scipy.optimize.linprog``.

    The problem is::

        min  c @ x
        s.t. A_ub @ x <= b_ub
             A_eq @ x == b_eq
             lb <= x <= ub          (bounds; default (0, None): x >= 0)
             x[i] integer where integrality[i] == 1

    Arguments are scipy's. ``A_ub``/``A_eq`` may be dense or scipy sparse.
    ``bounds`` is ``None``, a single ``(min, max)`` pair for all variables, one pair
    per variable, or a ``scipy.optimize.Bounds``; ``None`` on a side means open.
    ``method`` accepts scipy's ``"highs"`` family (discopt picks its engine;
    the result is certified either way). ``x0`` is checked and, with
    ``use_x0=True``, offered as a starting incumbent (see :func:`minimize`). ``options``
    accepts ``time_limit``, ``mip_rel_gap``, ``node_limit``, ``disp``,
    ``presolve``; any other :meth:`Model.solve` keyword can be passed directly.

    Returns an :class:`OptimizeResult` with scipy's ``x``, ``fun``, ``slack``
    (``b_ub - A_ub @ x``), ``con`` (``b_eq - A_eq @ x``), ``success``, ``status``,
    ``message`` and, for a pure LP when the solve returns duals, ``ineqlin`` /
    ``eqlin`` marginals (``{"marginals": ...}``, sensitivity of ``fun`` to the
    right-hand side, scipy's sign convention), plus discopt's certificate fields.
    """
    if method not in _LINPROG_METHODS:
        raise ValueError(
            f"linprog: method {method!r} is not available; scipy's legacy methods were "
            f"removed. Use one of {sorted(m for m in _LINPROG_METHODS if m)} (or None)."
        )
    if callback is not None:
        raise NotImplementedError(
            "linprog: callback= is not supported; use Model.solve(incumbent_callback=...) "
            "on res.model for progress callbacks"
        )
    c = _cost(c)
    n = c.size
    lb, ub = _parse_bounds(bounds, n, (0.0, _INF))
    is_int = _parse_integrality(integrality, n)
    kw = {**_options(options, _SOLVE_OPTIONS, "linprog"), **solve_kwargs}

    model = _model("linprog")
    cols = _Columns(model, lb, ub, is_int)
    groups = []
    if A_ub is not None or b_ub is not None:
        if A_ub is None or b_ub is None:
            raise ValueError("linprog: A_ub and b_ub must be given together")
        M = _matrix(A_ub, n, "A_ub")
        b = _rhs(b_ub, M.shape[0], "b_ub")
        if M.shape[0]:
            groups.append(("ub", M, b, cols.add_rows(M, np.full(b.size, -_INF), b, "ub")))
    if A_eq is not None or b_eq is not None:
        if A_eq is None or b_eq is None:
            raise ValueError("linprog: A_eq and b_eq must be given together")
        M = _matrix(A_eq, n, "A_eq")
        b = _rhs(b_eq, M.shape[0], "b_eq")
        if M.shape[0]:
            groups.append(("eq", M, b, cols.add_rows(M, b, b, "eq")))
    cols.set_objective(c)
    if x0 is not None:
        start = cols.initial(x0)  # validates the size either way
        if use_x0:
            kw.setdefault("initial_solution", start)
    sr = _solve(model, kw)
    res = _result(sr, cols, model)

    by_tag = {tag: (M, b, rows) for tag, M, b, rows in groups}
    x = res.x
    for tag, field in (("ub", "slack"), ("eq", "con")):
        if tag in by_tag:
            M, b, _ = by_tag[tag]
            res[field] = None if x is None else b - M @ x
        else:
            res[field] = np.zeros(0)
    if not is_int.any() and x is not None:
        for tag, field in (("ub", "ineqlin"), ("eq", "eqlin")):
            if tag in by_tag:
                M, b, rows = by_tag[tag]
                d = _row_duals(sr, rows, M.shape[0])
                if d is not None:
                    # discopt reports the Lagrange multiplier of the minimization
                    # (>= 0 on a binding <= row); scipy's marginal is d fun / d b,
                    # its negative. Checked against scipy and finite differences.
                    d = -d
                    res[field] = _sopt.OptimizeResult(
                        marginals=d, residual=res["slack" if tag == "ub" else "con"]
                    )
    if is_int.any():
        res["mip_node_count"] = res.nit
        res["mip_dual_bound"] = res.bound
        res["mip_gap"] = res.gap
    return res


# ─────────────────────────────── milp ─────────────────────────────────


def milp(
    c,
    *,
    integrality=None,
    bounds=None,
    constraints=None,
    options: Optional[dict] = None,
    **solve_kwargs: Any,
) -> OptimizeResult:
    """Mixed-integer linear program, as ``scipy.optimize.milp``.

    The problem is::

        min  c @ x
        s.t. b_l <= A @ x <= b_u     (constraints)
             l <= x <= u             (bounds; default Bounds(0, inf))
             x[i] integer where integrality[i] == 1

    ``constraints`` is a ``scipy.optimize.LinearConstraint``, an ``(A, b_l, b_u)``
    tuple, or a sequence of them. ``bounds`` is a ``scipy.optimize.Bounds``, an
    ``(l, u)`` pair, or anything :func:`linprog` accepts. ``options`` takes scipy's
    ``disp``, ``time_limit``, ``mip_rel_gap``, ``node_limit``, ``presolve``.

    Returns an :class:`OptimizeResult` with scipy's ``x``, ``fun``, ``success``,
    ``status``, ``message``, ``mip_node_count``, ``mip_dual_bound``, ``mip_gap``,
    plus discopt's certificate fields.
    """
    c = _cost(c)
    n = c.size
    if (
        isinstance(bounds, tuple)
        and len(bounds) == 2
        and not all(_is_scalar_bound(b) for b in bounds)
    ):
        bounds = _sopt.Bounds(*bounds)  # scipy's milp reads (l, u) as two arrays
    lb, ub = _parse_bounds(bounds, n, (0.0, _INF))
    is_int = _parse_integrality(integrality, n)
    kw = {**_options(options, _SOLVE_OPTIONS, "milp"), **solve_kwargs}

    model = _model("milp")
    cols = _Columns(model, lb, ub, is_int)
    for k, (M, lo, hi) in enumerate(_linear_constraints(constraints, n)):
        if M.shape[0]:
            cols.add_rows(M, lo, hi, f"c{k}")
    cols.set_objective(c)
    sr = _solve(model, kw)
    res = _result(sr, cols, model)
    res["mip_node_count"] = res.nit
    res["mip_dual_bound"] = res.bound
    res["mip_gap"] = res.gap
    return res


# ─────────────────────────────── qp ───────────────────────────────────


class QuadraticConstraint:
    """``lb <= 0.5 x'Px + a'x <= ub`` (a single row), for :func:`qp`.

    ``P`` is ``(n, n)``, dense or sparse; a non-symmetric ``P`` is read as its
    symmetric part. ``a`` defaults to zero; ``lb``/``ub`` default to open. ``P``
    need not be positive semidefinite: discopt solves nonconvex QCQPs globally.
    """

    def __init__(self, P, a=None, lb: Optional[float] = -_INF, ub: Optional[float] = _INF):
        self.P = P
        self.a = a
        self.lb = -_INF if lb is None else float(lb)
        self.ub = _INF if ub is None else float(ub)
        if np.isnan(self.lb) or np.isnan(self.ub):
            raise ValueError("QuadraticConstraint bounds must not be NaN")

    def __repr__(self) -> str:
        return f"QuadraticConstraint(lb={self.lb}, ub={self.ub})"


def qp(
    P,
    q=None,
    A_ub=None,
    b_ub=None,
    A_eq=None,
    b_eq=None,
    bounds=None,
    integrality=None,
    constraints: Any = (),
    constant: float = 0.0,
    x0=None,
    options: Optional[dict] = None,
    *,
    use_x0: bool = False,
    **solve_kwargs: Any,
) -> OptimizeResult:
    """Quadratic program, convex or not, optionally with integers and quadratic rows.

    The problem is::

        min  0.5 x'Px + q'x + constant
        s.t. A_ub @ x <= b_ub
             A_eq @ x == b_eq
             lb <= 0.5 x'P_k x + a_k'x <= ub     (QuadraticConstraint in constraints)
             b_l <= A @ x <= b_u                 (LinearConstraint in constraints)
             lb <= x <= ub                       (bounds; default: unbounded)
             x[i] integer where integrality[i] == 1

    The ``0.5 x'Px + q'x`` convention is cvxopt's / qpsolvers'. ``P`` need not be
    PSD: discopt returns the certified global optimum of a nonconvex QP. Note the
    default ``bounds`` is *unbounded*, as in qpsolvers (not ``x >= 0`` as in
    :func:`linprog`). Remaining arguments are as in :func:`linprog`.
    """
    q_given = q is not None
    if sp.issparse(P):
        n = P.shape[0]
    else:
        n = np.asarray(P).shape[0]
    c = np.zeros(n) if not q_given else _cost(q)
    if c.size != n:
        raise ValueError(f"q has {c.size} entries, P has {n} rows")
    lb, ub = _parse_bounds(bounds, n, (-_INF, _INF))
    is_int = _parse_integrality(integrality, n)
    kw = {**_options(options, _SOLVE_OPTIONS, "qp"), **solve_kwargs}

    model = _model("qp")
    cols = _Columns(model, lb, ub, is_int)
    if A_ub is not None or b_ub is not None:
        if A_ub is None or b_ub is None:
            raise ValueError("qp: A_ub and b_ub must be given together")
        M = _matrix(A_ub, n, "A_ub")
        b = _rhs(b_ub, M.shape[0], "b_ub")
        if M.shape[0]:
            cols.add_rows(M, np.full(b.size, -_INF), b, "ub")
    if A_eq is not None or b_eq is not None:
        if A_eq is None or b_eq is None:
            raise ValueError("qp: A_eq and b_eq must be given together")
        M = _matrix(A_eq, n, "A_eq")
        b = _rhs(b_eq, M.shape[0], "b_eq")
        if M.shape[0]:
            cols.add_rows(M, b, b, "eq")

    if isinstance(constraints, (QuadraticConstraint, _sopt.LinearConstraint)) or _is_abc_tuple(
        constraints
    ):
        constraints = [constraints]
    linear = []
    for k, con in enumerate(constraints or ()):
        if isinstance(con, QuadraticConstraint):
            expr = cols.quadratic_expr(con.P)
            if con.a is not None:
                a = np.asarray(con.a, dtype=np.float64).ravel()
                if a.size != n:
                    raise ValueError(f"constraints[{k}].a has {a.size} entries, expected {n}")
                lin = cols.linear_expr(a)
                if lin is not None:
                    expr = lin if expr is None else expr + lin
            if expr is None:
                raise ValueError(f"constraints[{k}] is identically zero (P and a are zero)")
            _add_ranged(model, expr, con.lb, con.ub, f"q{k}")
        else:
            linear.append(con)
    for k, (M, lo, hi) in enumerate(_linear_constraints(linear, n)):
        if M.shape[0]:
            cols.add_rows(M, lo, hi, f"c{k}")

    cols.set_objective(c, P, constant=float(constant))
    if x0 is not None:
        start = cols.initial(x0)  # validates the size either way
        if use_x0:
            kw.setdefault("initial_solution", start)
    sr = _solve(model, kw)
    res = _result(sr, cols, model)
    if is_int.any():
        res["mip_node_count"] = res.nit
        res["mip_dual_bound"] = res.bound
        res["mip_gap"] = res.gap
    return res


def _add_ranged(model, expr, lo: float, hi: float, name: str) -> None:
    if lo == _INF or hi == -_INF:
        raise ValueError(f"{name}: lower bound +inf or upper bound -inf is infeasible")
    if np.isfinite(lo) and np.isfinite(hi) and lo == hi:
        model.subject_to(expr == lo, name=name)
        return
    if np.isfinite(lo):
        model.subject_to(expr >= lo, name=f"{name}_lo")
    if np.isfinite(hi):
        model.subject_to(expr <= hi, name=f"{name}_hi")


# ─────────────────────────────── minimize ─────────────────────────────


class TracingError(TypeError):
    """``fun`` (or a constraint function) could not be traced into an expression.

    :func:`minimize` calls each function once with the decision vector as a
    discopt expression. This is raised when the function does something only a
    number supports. The message names the operation and the fix.
    """


_UFUNC_HINT = (
    "It applies a numpy function to the decision vector, and numpy functions do not "
    "accept discopt expressions. Write `import discopt.np as np` in place of "
    "`import numpy as np` (the same code then works on arrays and on expressions), "
    "or call the discopt.modeling function directly (dm.exp, dm.sin, dm.norm, ...)."
)
_MATH_HINT = (
    "It applies a `math` module function (math.exp, math.sin, ...) to the decision "
    "vector; those accept only plain numbers. Use the same name from `discopt.np` "
    "(`import discopt.np as np`, then np.exp, np.sin, ...) or from discopt.modeling "
    "(dm.exp, dm.sin, ...)."
)
_VALUE_HINT = (
    "It uses the *value* of x (a comparison in `if`/`while`, `float(x[i])`, "
    "`max(x)`, `int(...)`), which does not exist until the problem is solved. "
    "Express the logic algebraically instead: `discopt.np.maximum` / `minimum` / "
    "`abs` / `max` for piecewise terms, or integer variables (`integrality=`) for "
    "discrete choices. For a genuine black box, pass blackbox=True with jac= "
    "(and ideally hess=); that gives up the global certificate."
)


def _trace(fn: Callable, x, args: tuple, what: str):
    try:
        return fn(x, *args)
    except TypeError as err:
        text = str(err)
        if "does not support ufuncs" in text or "__array_ufunc__" in text:
            hint = _UFUNC_HINT
        elif "must be real number" in text:  # math.exp(x[0]) and friends
            hint = _MATH_HINT
        elif (
            "not supported between instances" in text
            or "argument must be a string or a real number" in text
            or "truth value" in text
            or "__bool__" in text
            or "cannot be interpreted as an integer" in text
        ):
            hint = _VALUE_HINT
        else:
            raise
        raise TracingError(f"{what} could not be traced: {text}\n{hint}") from err


def _scalar_expr(val: Any, what: str):
    """``fun``'s return value as a scalar expression or number."""
    from discopt.modeling.core import Expression

    if isinstance(val, Expression):
        shape = getattr(val, "shape", ())
        if shape in ((), (1,)):
            return val if shape == () else val[0]
        raise ValueError(f"{what} must return a scalar, got an expression of shape {shape}")
    if isinstance(val, np.ndarray):
        if val.size != 1:
            raise ValueError(f"{what} must return a scalar, got an array of shape {val.shape}")
        return val.reshape(()).item() if val.dtype == object else float(val.reshape(()))
    if isinstance(val, numbers.Real):
        return float(val)
    raise TypeError(f"{what} returned {type(val).__name__}; expected a scalar expression")


def _components(val: Any, what: str) -> list:
    """A constraint function's return value as a flat list of scalar entries."""
    from discopt.modeling.core import Expression

    if isinstance(val, Expression):
        shape = getattr(val, "shape", ())
        if shape == ():
            return [val]
        return [val[i] for i in np.ndindex(*shape)]
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = np.asarray(val, dtype=object)
        return [v for v in arr.flat]
    if isinstance(val, numbers.Real):
        return [float(val)]
    raise TypeError(f"{what} returned {type(val).__name__}; expected an expression or array")


def _add_bounded(model, terms: list, lb: Any, ub: Any, name: str) -> None:
    from discopt.modeling.core import Expression

    k = len(terms)
    lo = _side(lb, k, -_INF, f"{name} lb")
    hi = _side(ub, k, _INF, f"{name} ub")
    for i, t in enumerate(terms):
        if not isinstance(t, Expression):
            # A row with no variable: check it now rather than send a constant row.
            v = float(t)
            if not (lo[i] - 1e-9 <= v <= hi[i] + 1e-9):
                raise ValueError(
                    f"{name}[{i}] does not depend on x and its value {v} violates "
                    f"[{lo[i]}, {hi[i]}]: the problem is infeasible"
                )
            continue
        _add_ranged(model, t, float(lo[i]), float(hi[i]), f"{name}_{i}" if k > 1 else name)


_LOCAL_METHODS = {
    "local",
    "nelder-mead",
    "powell",
    "cg",
    "bfgs",
    "newton-cg",
    "l-bfgs-b",
    "tnc",
    "cobyla",
    "cobyqa",
    "slsqp",
    "trust-constr",
    "dogleg",
    "trust-ncg",
    "trust-exact",
    "trust-krylov",
}


def minimize(
    fun: Callable,
    x0=None,
    args: tuple = (),
    method: Optional[str] = None,
    jac: Any = None,
    hess: Any = None,
    hessp: Any = None,
    bounds=None,
    constraints: Any = (),
    tol: Optional[float] = None,
    callback: Optional[Callable] = None,
    options: Optional[dict] = None,
    *,
    integrality=None,
    n: Optional[int] = None,
    use_x0: bool = False,
    blackbox: bool = False,
    **solve_kwargs: Any,
) -> OptimizeResult:
    """Minimize ``fun(x, *args)``, as ``scipy.optimize.minimize``, but globally.

    The problem is::

        min  fun(x)
        s.t. constraints            (dicts, NonlinearConstraint, LinearConstraint)
             lb <= x <= ub          (bounds; default unbounded, as in scipy)
             x[i] integer where integrality[i] == 1

    ``fun`` and the constraint functions are traced once into a discopt model (see
    the module docstring): write them with ``import discopt.np as np``. With
    integer entries this is a MINLP.

    Parameters, scipy's
        ``x0`` gives the problem size; it may be omitted when ``bounds`` or
        ``n=`` gives the size. A global solve needs no starting point, so there
        ``x0`` is *not* used as one unless ``use_x0=True``; a local ``method``
        starts from ``x0``, as scipy's does. ``args`` are passed to ``fun`` and to
        dict constraints' functions (with their own ``"args"``). ``constraints`` is
        a dict ``{"type": "eq"|"ineq", "fun": f, "args": ()}`` (``f(x) == 0`` /
        ``f(x) >= 0``), a ``NonlinearConstraint(f, lb, ub)``, a
        ``LinearConstraint(A, lb, ub)``, or a sequence of them; a constraint
        function may return a vector. ``bounds`` is a ``Bounds`` or ``(min, max)``
        pairs. ``options`` takes ``time_limit``, ``mip_rel_gap``, ``node_limit``,
        ``disp`` and ``maxiter`` (the node limit of the global search; the
        iteration limit of a local method, which refuses the tree options).

        ``method=None`` (the default, or ``"global"``) is a certified global solve.
        A scipy local method name (``"SLSQP"``, ``"trust-constr"``, ``"L-BFGS-B"``,
        ...) or ``"local"`` asks for one local NLP solve instead, with no
        certificate (``gap_certified=False``); continuous problems only.

        ``jac``, ``hess`` and ``hessp`` are not needed: discopt differentiates the
        traced expression exactly. They are used only with ``blackbox=True``.
        ``jac=True`` (``fun`` returns ``(f, g)``) is honoured by using ``f``.
        ``tol`` and ``callback`` are refused rather than ignored: use
        ``options={"mip_rel_gap": ...}`` and :meth:`Model.solve` callbacks.

    discopt's
        ``integrality``: scipy's codes, 1 = integer. ``n``: the problem size when
        neither ``x0`` nor ``bounds`` gives it. ``use_x0=True``: pass ``x0`` to
        :meth:`Model.solve` as ``initial_solution``. Off by default because scipy
        requires an ``x0`` that is rarely a good incumbent, and a poor one can slow
        the tree: on ``scipy.optimize.rosen`` (n = 2, box [-2, 2]) the start
        ``[0.5, 0.5]`` took 12,921 nodes / 47 s against 2,117 nodes / 1.6 s without
        it (measured 2026-11-29). ``blackbox=True``: call ``fun`` and
        dict constraint functions on numpy arrays instead of tracing them, with the
        derivatives you supply: ``jac`` and ``hess`` for ``fun``; for a constraint,
        ``NonlinearConstraint(jac=..., hess=...)`` (scipy's ``hess(x, v)`` form) or
        a dict's ``"jac"`` and ``"hess"`` (shape ``out + (n, n)``). Missing Hessians
        are refused unless ``solver="direct"``. The result carries no certificate.
        Further keywords go to :meth:`Model.solve`.
    """
    if callback is not None:
        raise NotImplementedError(
            "minimize: callback= is not supported; use incumbent_callback=/node_callback= "
            "(Model.solve keywords) to follow the search"
        )
    if tol is not None:
        raise NotImplementedError(
            "minimize: tol= has no single meaning for a global solve; pass "
            "options={'mip_rel_gap': ...} (optimality gap) instead"
        )
    meth = None if method is None else str(method).lower()
    if meth not in (None, "global") and meth not in _LOCAL_METHODS:
        raise ValueError(f"minimize: unknown method {method!r}")
    local = meth in _LOCAL_METHODS

    size = _problem_size(x0, bounds, n)
    lb, ub = _parse_bounds(bounds, size, (-_INF, _INF))
    is_int = _parse_integrality(integrality, size)
    if local:
        if is_int.any():
            raise ValueError(
                f"minimize: method={method!r} is a local continuous solve and cannot "
                "handle integer variables; use method=None for the global MINLP solve"
            )
        # One interior-point solve: the tree options mean nothing here, and the
        # POUNCE route would drop them with only a warning, so refuse them. maxiter
        # is the solver's own iteration limit.
        allowed = {
            k: v
            for k, v in _SOLVE_OPTIONS.items()
            if k not in ("mip_rel_gap", "gap_tolerance", "node_limit", "max_nodes")
        }
        allowed["maxiter"] = "_maxiter"
    else:
        allowed = {**_SOLVE_OPTIONS, "maxiter": "max_nodes"}
    kw = {**_options(options, allowed, f"minimize(method={method!r})"), **solve_kwargs}
    if local:
        kw.setdefault("solver", "pounce")
        if "_maxiter" in kw:
            kw["pounce_options"] = {
                **(kw.get("pounce_options") or {}),
                "max_iter": int(kw.pop("_maxiter")),
            }

    model = _model("minimize")
    cols = _Columns(model, lb, ub, is_int)
    x = cols.traced()
    if x0 is not None:
        cols.x0 = np.clip(np.asarray(x0, dtype=np.float64).ravel(), lb, ub)

    no_hess = []
    if blackbox:
        if not _blackbox_objective(model, x, fun, args, jac, hess):
            no_hess.append("fun (pass hess=)")
    else:
        val = _trace(fun, x, tuple(args), "fun")
        if jac is True:
            val = val[0]
        obj = _scalar_expr(val, "fun")
        if not hasattr(obj, "shape"):
            obj = obj + 0.0 * x[0]  # a constant objective: a feasibility problem
        model.minimize(obj)

    for k, con in enumerate(_constraint_list(constraints)):
        if not _add_constraint(model, cols, x, con, k, tuple(args), blackbox):
            no_hess.append(f"constraints[{k}] (NonlinearConstraint(hess=...) or dict 'hess')")
    if no_hess and kw.get("solver") != "direct":
        raise ValueError(
            "minimize(blackbox=True): the NLP solve needs second derivatives, and none "
            f"were given for: {', '.join(no_hess)}. Supply them, or pass "
            "solver='direct' for a derivative-free search over a finite box (values "
            "only). Derivatives are never approximated."
        )

    if x0 is not None:
        start = cols.initial(x0)  # validates the size either way
        # A local method is defined by its start point (scipy starts it at x0), so
        # x0 is used there by default; use_x0 governs only the global search.
        if use_x0 or local:
            kw.setdefault("initial_solution", start)
    sr = _solve(model, kw)
    res = _result(sr, cols, model)
    if is_int.any():
        res["mip_node_count"] = res.nit
        res["mip_dual_bound"] = res.bound
        res["mip_gap"] = res.gap
    return res


def _problem_size(x0: Any, bounds: Any, n: Optional[int]) -> int:
    if x0 is not None:
        size = int(np.asarray(x0).size)
    elif n is not None:
        size = int(n)
    elif isinstance(bounds, _sopt.Bounds) and np.ndim(bounds.lb) + np.ndim(bounds.ub) > 0:
        size = int(np.broadcast(np.asarray(bounds.lb), np.asarray(bounds.ub)).size)
    elif bounds is not None and not (
        isinstance(bounds, (tuple, list))
        and len(bounds) == 2
        and all(_is_scalar_bound(b) for b in bounds)
    ):
        size = len(bounds)
    else:
        raise ValueError(
            "minimize: cannot tell the number of variables; pass x0, per-variable bounds, or n="
        )
    if n is not None and int(n) != size:
        raise ValueError(f"minimize: n={n} disagrees with x0/bounds ({size} variables)")
    if size == 0:
        raise ValueError("minimize: the problem has no variables")
    return size


def _constraint_list(constraints: Any) -> list:
    if constraints is None:
        return []
    if isinstance(constraints, (dict, _sopt.NonlinearConstraint, _sopt.LinearConstraint)):
        return [constraints]
    return list(constraints)


def _add_constraint(
    model, cols: _Columns, x, con: Any, k: int, args: tuple, blackbox: bool
) -> bool:
    """Add one scipy constraint; returns ``False`` only for a black-box block that
    has no Hessian."""
    name = f"con{k}"
    if isinstance(con, _sopt.LinearConstraint):
        M = _matrix(con.A, cols.n, f"constraints[{k}].A")
        m = M.shape[0]
        lo = _side(con.lb, m, -_INF, f"constraints[{k}].lb")
        hi = _side(con.ub, m, _INF, f"constraints[{k}].ub")
        bad = np.flatnonzero((lo == _INF) | (hi == -_INF))
        if bad.size:
            raise ValueError(
                f"constraints[{k}] row {int(bad[0])} is infeasible (+inf <= . or . <= -inf)"
            )
        eq = np.isfinite(lo) & np.isfinite(hi) & (lo == hi)
        for sense, mask, rhs, tag in (
            ("==", eq, hi, "eq"),
            ("<=", np.isfinite(hi) & ~eq, hi, "le"),
            (">=", np.isfinite(lo) & ~eq, lo, "ge"),
        ):
            if mask.any():
                model.add_linear_constraints(M[mask], x, sense, rhs[mask], name=f"{name}_{tag}")
        return True
    if isinstance(con, _sopt.NonlinearConstraint):
        if blackbox:
            return _blackbox_constraint(
                model,
                con.fun,
                (),
                con.jac,
                con.hess,
                "lagrangian",
                con.lb,
                con.ub,
                cols.probe_point(),
                x,
                name,
            )
        terms = _components(
            _trace(con.fun, x, (), f"constraints[{k}].fun"), f"constraints[{k}].fun"
        )
        _add_bounded(model, terms, con.lb, con.ub, name)
        return True
    if isinstance(con, dict):
        unknown = set(con) - {"type", "fun", "jac", "hess", "args"}
        if unknown:
            raise ValueError(f"constraints[{k}] has unknown keys {sorted(unknown)}")
        ctype = str(con.get("type", "")).lower()
        if ctype not in ("eq", "ineq"):
            raise ValueError(
                f"constraints[{k}]['type'] must be 'eq' or 'ineq', got {con.get('type')!r}"
            )
        fn = con["fun"]
        cargs = tuple(con.get("args", ()))
        lb, ub = (0.0, 0.0) if ctype == "eq" else (0.0, _INF)
        if blackbox:
            return _blackbox_constraint(
                model,
                fn,
                cargs,
                con.get("jac"),
                con.get("hess"),
                "stacked",
                lb,
                ub,
                cols.probe_point(),
                x,
                name,
            )
        terms = _components(
            _trace(fn, x, cargs, f"constraints[{k}]['fun']"), f"constraints[{k}]['fun']"
        )
        _add_bounded(model, terms, lb, ub, name)
        return True
    raise TypeError(
        f"constraints[{k}] is {type(con).__name__}; expected a dict, "
        "NonlinearConstraint or LinearConstraint"
    )


def _blackbox_objective(model, x, fun, args, jac, hess) -> bool:
    """Objective as a ``dm.external`` block; returns whether a Hessian was given."""
    import discopt.modeling as dm

    if jac is True:
        f_only = lambda v: np.asarray(fun(v, *args)[0], dtype=np.float64)  # noqa: E731
        g_only = lambda v: np.asarray(fun(v, *args)[1], dtype=np.float64)  # noqa: E731
    elif callable(jac):
        f_only = lambda v: np.asarray(fun(v, *args), dtype=np.float64)  # noqa: E731
        g_only = lambda v: np.asarray(jac(v, *args), dtype=np.float64)  # noqa: E731
    else:
        raise ValueError(
            "minimize(blackbox=True) needs the gradient: pass jac=callable (or jac=True "
            "with fun returning (f, g)). Derivatives are never approximated."
        )
    h_only = None
    if callable(hess):
        h_only = lambda v: np.asarray(hess(v, *args), dtype=np.float64)  # noqa: E731
    elif hess is not None:
        raise ValueError("minimize(blackbox=True): hess must be a callable or None")
    block = dm.external(f_only, jac=g_only, hess=h_only, shape=(), name="fun")
    model.minimize(block(x))
    return h_only is not None


def _blackbox_constraint(
    model, fn, args, jac, hess, hess_form: str, lb, ub, probe_at: np.ndarray, x, name: str
) -> bool:
    """Constraint function as a ``dm.external`` block; returns whether a Hessian was
    given. ``hess_form`` is ``"lagrangian"`` for scipy's ``NonlinearConstraint.hess``
    (``hess(x, v) -> sum_k v_k H_k``, read exactly one output at a time with ``v =
    e_k``) or ``"stacked"`` for a dict's ``"hess"`` (shape ``out + (n, n)``)."""
    import discopt.modeling as dm

    if not callable(jac):
        raise ValueError(
            f"minimize(blackbox=True): {name} needs an analytic jac (a callable); "
            f"got {jac!r}. Derivatives are never approximated."
        )
    # The output shape cannot be declared without one call (dm.external needs it).
    n = probe_at.size
    shape = np.asarray(fn(probe_at.copy(), *args), dtype=np.float64).shape
    m = int(np.prod(shape)) if shape else 1

    h_fn = None
    if callable(hess):
        if hess_form == "lagrangian":

            def h_fn(v):
                eye = np.eye(m)
                blocks = [np.asarray(hess(v, eye[k]), dtype=np.float64) for k in range(m)]
                return np.stack(blocks).reshape(shape + (n, n))

        else:

            def h_fn(v):
                return np.asarray(hess(v, *args), dtype=np.float64).reshape(shape + (n, n))

    block = dm.external(
        lambda v: np.asarray(fn(v, *args), dtype=np.float64).reshape(shape),
        jac=lambda v: np.asarray(jac(v, *args), dtype=np.float64).reshape(shape + (n,)),
        hess=h_fn,
        shape=shape,
        name=name,
    )
    out = block(x)
    terms = [out] if shape == () else [out[i] for i in np.ndindex(*shape)]
    _add_bounded(model, terms, lb, ub, name)
    return h_fn is not None
