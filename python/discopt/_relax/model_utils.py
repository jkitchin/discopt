"""Small helpers shared across JAX-backed solver modules."""

from __future__ import annotations

from typing import TypeGuard

import numpy as np

from discopt.modeling.core import Constant, Expression, Model, VarType


def is_scalar_constant(expr: Expression) -> TypeGuard[Constant]:
    """Whether ``expr`` is a 0-d constant, so that ``float(expr.value)`` reads it.

    ``x ** np.array([2.0, 0.7])`` has an array for its exponent: one power per entry.
    """
    return isinstance(expr, Constant) and np.ndim(expr.value) == 0


def _all_scalar(variables) -> bool:
    """Every variable is a 0-d (scalar) column.

    Reads ``_shape`` (the stored declared shape of a ``Variable``) and falls back to
    ``shape`` for any other record (``DeclaredVariable``), so it never runs the
    expression-shape inference behind ``Variable.shape`` (~0.5 us a call).
    """
    for v in variables:
        shape = getattr(v, "_shape", None)
        if shape is None:
            shape = getattr(v, "shape", None)
        if shape is None or shape != ():
            return False
    return True


def flat_bounds_of(variables) -> tuple[np.ndarray, np.ndarray]:
    """``(lb, ub)``: each variable's stored bound as float64, raveled as is (no
    broadcasting), concatenated in order. Fresh arrays the caller may write.

    #2723: when every variable is a scalar the bounds are read with one
    ``fromiter`` each instead of an array op per variable -- bit-identical (a
    float64 0-d array converts to the same double), ~5x cheaper. The reason is the
    model shape the MINLPLib ``.nl`` reader produces: watercontamination0202 has
    106,711 scalar variables, and the per-variable path cost ~0.1 s a call in
    helpers called many times per heuristic and after the search.
    """
    variables = variables if isinstance(variables, (list, tuple)) else list(variables)
    n = len(variables)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if _all_scalar(variables):
        lb = np.fromiter((v.lb for v in variables), dtype=np.float64, count=n)
        ub = np.fromiter((v.ub for v in variables), dtype=np.float64, count=n)
        return lb, ub
    lb = np.concatenate([np.asarray(v.lb, dtype=np.float64).ravel() for v in variables])
    ub = np.concatenate([np.asarray(v.ub, dtype=np.float64).ravel() for v in variables])
    return lb, ub


def variable_range(v) -> tuple[float, float]:
    """``(min lb, max ub)`` over the elements of ``v``; ``(0, 0)`` when it has none.

    Nothing reads an element of a zero-size variable, so any finite range is right.
    """
    lb, ub = np.asarray(v.lb, dtype=np.float64), np.asarray(v.ub, dtype=np.float64)
    if lb.size == 0:
        return 0.0, 0.0
    return float(lb.min()), float(ub.max())


def block_hulls(lb: np.ndarray, ub: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One ``[lo, hi]`` per variable block covering the block's slice of a flat box.

    A block of size 0 gets ``[-inf, inf]``: ``reduceat`` on the raw block starts
    returns the *next* block's first entry there, and raises when the empty block is
    the last one.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    lo = np.full(sizes.size, -np.inf)
    hi = np.full(sizes.size, np.inf)
    used = sizes > 0
    if used.any():
        starts = (np.cumsum(sizes) - sizes)[used]
        lo[used] = np.minimum.reduceat(lb, starts)
        hi[used] = np.maximum.reduceat(ub, starts)
    return lo, hi


def flat_column_flags(variables, predicate) -> np.ndarray:
    """Flat bool mask: ``predicate(v)`` repeated over each variable's ``size``
    columns, in order (one ``fromiter`` and a ``repeat``, #2723)."""
    variables = variables if isinstance(variables, (list, tuple)) else list(variables)
    n = len(variables)
    flags = np.fromiter((bool(predicate(v)) for v in variables), dtype=bool, count=n)
    if n == 0 or _all_scalar(variables):
        return flags
    sizes = np.fromiter((int(v.size) for v in variables), dtype=np.intp, count=n)
    return np.repeat(flags, sizes)


def scalar_values(values) -> "np.ndarray | None":
    """``values`` read as one float64 array when every one is a scalar (a Python
    number, a numpy scalar or a 0-d array), else ``None``.

    #2723. The test is by type, not by catching what ``np.fromiter`` does with a
    size-1 array of ``ndim > 0`` (a ``DeprecationWarning``): catching it means
    entering ``warnings.catch_warnings``, which resets every warning registry and
    made a solve warning print at every solve under a ``"once"`` filter (#2665).
    """
    values = values if isinstance(values, (list, tuple)) else list(values)
    for v in values:
        if isinstance(v, np.ndarray) and v.ndim != 0:
            return None
    try:
        return np.fromiter(values, dtype=np.float64, count=len(values))
    except (TypeError, ValueError):
        return None


def flat_values(values) -> np.ndarray:
    """Concatenate ``values`` (scalars or arrays) into one flat float64 array, each
    raveled in order -- ``np.concatenate([np.atleast_1d(np.asarray(v, float)).ravel()
    ...])``, bit for bit.

    #2723: when every value is a scalar (a Python number or a 0-d array, what a
    ``SolveResult.x`` over scalar variables holds) one ``fromiter`` reads them
    (:func:`scalar_values`); otherwise the per-value concatenation runs.
    """
    values = values if isinstance(values, (list, tuple)) else list(values)
    if not values:
        return np.zeros(0, dtype=np.float64)
    out = scalar_values(values)
    if out is not None:
        return out
    return np.concatenate([np.atleast_1d(np.asarray(v, dtype=np.float64)).ravel() for v in values])


def flat_variable_bounds(model: Model) -> tuple[np.ndarray, np.ndarray]:
    """Return flattened lower and upper bounds for all model variables.

    Each variable contributes its stored ``lb``/``ub`` raveled as is (no
    broadcasting), and the result is always a fresh array the caller may write.
    (#2706: this used to round-trip every bound through a Python list; it is called
    several times per solve, and on a 1,950-column LP that was ~0.15 ms a call.
    #2723: see :func:`flat_bounds_of`.)
    """
    return flat_bounds_of(model._variables)


def binary_flat_cols(model: Model) -> frozenset[int]:
    """Flat column indices of the model's **binary** variables — integer-typed with
    bounds ``[0, 1]``.

    A binary variable satisfies ``x**2 == x`` at every feasible (integer) point, so
    the moment-matrix diagonal ``X_ii`` equals ``x_i`` there: the PSD/moment-cut
    separator can use the original ``x_i`` column as ``X_ii`` for these variables
    even when no explicit lifted square column exists (the common case for pure
    products of distinct binaries, e.g. QAP). Only binary variables qualify — for a
    continuous ``x_i`` in ``[0,1]`` the relation ``X_ii == x_i`` is false and the
    substitution would be unsound.
    """
    lb, ub = flat_variable_bounds(model)
    is_int: list[np.ndarray] = []
    for v in model._variables:
        integral = v.var_type in (VarType.BINARY, VarType.INTEGER)
        is_int.append(np.full(int(v.size), integral, dtype=bool))
    int_mask = np.concatenate(is_int) if is_int else np.zeros(0, dtype=bool)
    binary = int_mask & np.isclose(lb, 0.0) & np.isclose(ub, 1.0)
    return frozenset(int(i) for i in np.flatnonzero(binary))
