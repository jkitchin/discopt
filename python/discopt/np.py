"""``import discopt.np as np``: numpy, but able to build discopt expressions.

discopt expressions refuse numpy ufuncs (``Expression.__array_ufunc__ = None``), so
``numpy.exp(x)`` on a decision variable raises ``TypeError``. That is deliberate in
the modeling layer, but it means a function written for ``scipy.optimize.minimize``
cannot be handed to :func:`discopt.optimize.minimize` unchanged. This module closes
that gap with a one-line change at the top of the user's file::

    import discopt.np as np          # instead of: import numpy as np

    def f(x):
        return np.sum(np.exp(x) - x) + np.linalg.norm(x - 1.0)

Each function here dispatches on its arguments: when any argument is a discopt
expression (or an object array / list holding one) it builds the expression with
the matching :mod:`discopt.modeling` function; otherwise it calls numpy itself, so
the same ``f`` still evaluates on a plain ``ndarray``. Every name not defined here
(``array``, ``zeros``, ``pi``, ``inf``, ``random``, ...) is numpy's own; a function
among them (``cumsum``, ``ravel``, ``outer``, ...) receives an expression as the object
array of its scalar entries, because numpy reads ``A @ x`` itself as one scalar.

The functions are exact: each maps to an expression with the same mathematical value
(``hypot(a, b)`` is ``sqrt(a**2 + b**2)``). ``expm1`` and ``log1p`` are intrinsics of
their own, not ``exp(x) - 1`` and ``log(1 + x)``, which lose their digits near zero. A numpy
function with no exact expression form is not wrapped and raises numpy's own
``TypeError`` on an expression, rather than being approximated.
"""

from __future__ import annotations

import builtins
import functools
from typing import Any, Callable

import numpy as _np

import discopt.modeling as _dm
from discopt.modeling.core import Expression as _Expression

__all__ = ["is_symbolic", "linalg"]


def is_symbolic(a: Any) -> bool:
    """True when *a* is a discopt expression, or an object array / list / tuple
    holding at least one."""
    if isinstance(a, _Expression):
        return True
    if isinstance(a, _np.ndarray):
        return a.dtype == object and builtins.any(isinstance(v, _Expression) for v in a.flat)
    if isinstance(a, (list, tuple)):
        return builtins.any(is_symbolic(v) for v in a)
    return False


def _as_operand(a: Any) -> Any:
    """A list/tuple of expressions becomes an object array, so ``exp([x0, x1])``
    acts elementwise as numpy would."""
    if isinstance(a, (list, tuple)):
        return _np.array(_expand(a), dtype=object)
    return a


def _expand(a: Any) -> Any:
    """*a* with every array-valued expression, also inside lists and tuples, replaced by
    the object array of its entries.

    An expression of unknown shape is refused on its own; inside a sequence it stays one
    element, which is what a scalar custom call (the usual case) is.
    """
    if isinstance(a, _Expression):
        return a if _shape(a) == () else _entries(a)
    if isinstance(a, (list, tuple)) and is_symbolic(a):
        items = [v if _unknown_shape(v) else _expand(v) for v in a]
        # A namedtuple takes its fields one by one.
        return type(a)(*items) if hasattr(a, "_fields") else type(a)(items)
    return a


def _unknown_shape(a: Any) -> bool:
    from discopt._relax.scalarize import static_shape

    return isinstance(a, _Expression) and static_shape(a) is None


def _elementwise(fn: Callable, *args: Any) -> Any:
    """Apply *fn* elementwise when an argument is an object array of scalar
    expressions (``dm`` functions take a shaped expression, not such an array)."""
    args = tuple(_as_operand(a) for a in args)
    if builtins.any(isinstance(a, _np.ndarray) and a.dtype == object for a in args):
        return _np.frompyfunc(fn, len(args), 1)(*args)
    return fn(*args)


def _dispatch(np_name: str, sym: Callable, nargs: int = 1) -> Callable:
    np_fn = getattr(_np, np_name)

    @functools.wraps(np_fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if builtins.any(is_symbolic(a) for a in args[:nargs]):
            if kwargs:
                raise TypeError(
                    f"discopt.np.{np_name} on an expression takes no keyword "
                    f"arguments (got {sorted(kwargs)})"
                )
            return _elementwise(sym, *args)
        return np_fn(*args, **kwargs)

    wrapper.__doc__ = f"numpy.{np_name}, or its discopt expression when an argument is symbolic."
    return wrapper


_DEG = _np.pi / 180.0

_UNARY: dict[str, Callable] = {
    "exp": _dm.exp,
    "log": _dm.log,
    "log10": _dm.log10,
    "log2": _dm.log2,
    "log1p": _dm.log1p,
    "sqrt": _dm.sqrt,
    "sin": _dm.sin,
    "cos": _dm.cos,
    "tan": _dm.tan,
    "arcsin": _dm.asin,
    "arccos": _dm.acos,
    "arctan": _dm.atan,
    "sinh": _dm.sinh,
    "cosh": _dm.cosh,
    "tanh": _dm.tanh,
    "arcsinh": _dm.asinh,
    "arccosh": _dm.acosh,
    "arctanh": _dm.atanh,
    "abs": _dm.abs,
    "absolute": _dm.abs,
    "fabs": _dm.abs,
    "sign": _dm.sign,
    "floor": _dm.floor,
    "ceil": _dm.ceil,
    "trunc": _dm.trunc,
    "square": lambda a: a**2,
    "negative": lambda a: -a,
    "positive": lambda a: a,
    "reciprocal": lambda a: 1.0 / a,
    "expm1": _dm.expm1,
    "exp2": lambda a: 2.0**a,
    "deg2rad": lambda a: a * _DEG,
    "radians": lambda a: a * _DEG,
    "rad2deg": lambda a: a / _DEG,
    "degrees": lambda a: a / _DEG,
}

_BINARY: dict[str, Callable] = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b,
    "true_divide": lambda a, b: a / b,
    "power": lambda a, b: a**b,
    "float_power": lambda a, b: a**b,
    "maximum": _dm.maximum,
    "minimum": _dm.minimum,
    "fmax": _dm.maximum,
    "fmin": _dm.minimum,
    "arctan2": _dm.atan2,
    "hypot": lambda a, b: _dm.sqrt(a**2 + b**2),
}

for _name, _fn in _UNARY.items():
    globals()[_name] = _dispatch(_name, _fn, 1)
for _name, _fn in _BINARY.items():
    globals()[_name] = _dispatch(_name, _fn, 2)
if hasattr(_np, "pow"):  # numpy >= 2 alias
    globals()["pow"] = _dispatch("pow", _BINARY["power"], 2)
__all__ += [*_UNARY, *_BINARY]


def _shape(a: Any) -> tuple[int, ...]:
    """The numpy shape of an operand.

    Not ``getattr(a, "shape", ())``: an ``A @ x`` node, and everything built over
    one, carries no ``shape``, and reading that as "scalar" returned ``A @ x``
    itself from ``mean`` / ``max`` / ``min`` and turned ``dot`` into an elementwise
    product. An expression whose shape cannot be determined is refused.
    """
    if not isinstance(a, _Expression):
        return _np.shape(a)
    from discopt._relax.scalarize import static_shape

    shape = static_shape(a)
    if shape is None:
        raise TypeError(
            f"discopt.np cannot determine the shape of {a!r:.120}, so it cannot tell a "
            "reduction or product over it from the scalar case; build this expression "
            "with discopt.modeling instead"
        )
    return shape


def _entries(a: Any) -> _np.ndarray:
    """*a* as an ndarray: an object array of scalar entries for an expression."""
    if not isinstance(a, _Expression):
        return _np.asarray(a)
    shape = _shape(a)
    out = _np.empty(shape, dtype=object)
    if shape == ():
        out[()] = a
        return out
    for i in _np.ndindex(*shape):
        out[i] = a[i]
    return out


def _flat_terms(a: Any) -> list:
    """The scalar entries of a symbolic operand, flat, for a reduction."""
    return list(_entries(_as_operand(a)).flat)


def _no_axis(name: str, axis: Any, kwargs: dict) -> None:
    if axis is not None or kwargs:
        raise NotImplementedError(
            f"discopt.np.{name} on an expression supports only a full reduction "
            f"(no axis= or other keywords); got axis={axis!r}, {sorted(kwargs)}"
        )


def sum(a: Any, axis: Any = None, **kwargs: Any) -> Any:  # noqa: A001
    """numpy.sum, or the expression ``dm.sum`` when *a* is symbolic."""
    if not is_symbolic(a):
        return _np.sum(a, axis=axis, **kwargs)
    if kwargs:
        _no_axis("sum", None, kwargs)
    a = _as_operand(a)
    if isinstance(a, _Expression):
        return _dm.sum(a, axis=axis)
    if axis is not None:
        return _np.sum(a, axis=axis)  # object array: numpy adds the expressions
    return _dm.sum(_flat_terms(a))


def prod(a: Any, axis: Any = None, **kwargs: Any) -> Any:
    """numpy.prod, or the expression ``dm.prod`` when *a* is symbolic."""
    if not is_symbolic(a):
        return _np.prod(a, axis=axis, **kwargs)
    _no_axis("prod", axis, kwargs)
    a = _as_operand(a)
    return _dm.prod(a if isinstance(a, _Expression) else _flat_terms(a))


def mean(a: Any, axis: Any = None, **kwargs: Any) -> Any:
    """numpy.mean, or ``sum(a) / a.size`` when *a* is symbolic."""
    if not is_symbolic(a):
        return _np.mean(a, axis=axis, **kwargs)
    _no_axis("mean", axis, kwargs)
    terms = _flat_terms(a)
    return _dm.sum(terms) / len(terms)


def _reduce_max(name: str, sym: Callable, np_fn: Callable) -> Callable:
    def reducer(a: Any, axis: Any = None, **kwargs: Any) -> Any:
        if not is_symbolic(a):
            return np_fn(a, axis=axis, **kwargs)
        _no_axis(name, axis, kwargs)
        terms = _flat_terms(a)
        return terms[0] if len(terms) == 1 else sym(*terms)

    reducer.__name__ = name
    reducer.__doc__ = f"numpy.{name}, or the expression ``dm.{sym.__name__}`` of the entries."
    return reducer


max = _reduce_max("max", _dm.maximum, _np.max)  # noqa: A001
min = _reduce_max("min", _dm.minimum, _np.min)  # noqa: A001
amax = _reduce_max("amax", _dm.maximum, _np.max)
amin = _reduce_max("amin", _dm.minimum, _np.min)


def dot(a: Any, b: Any) -> Any:
    """numpy.dot: ``a @ b`` for the operands where the two agree (*b* at most 2-D, or
    *a* 1-D), and the sum over *b*'s second-to-last axis otherwise."""
    if is_symbolic(a) or is_symbolic(b):
        a, b = _as_operand(a), _as_operand(b)
        sa, sb = _shape(a), _shape(b)
        if sa == () or sb == ():
            return a * b
        if len(sb) >= 3 and len(sa) >= 2:
            return _contract_last(_entries(a), _np.moveaxis(_entries(b), -2, -1))
        return a @ b
    return _np.dot(a, b)


def matmul(a: Any, b: Any) -> Any:
    """numpy.matmul, or ``a @ b`` when an operand is symbolic."""
    if is_symbolic(a) or is_symbolic(b):
        return _as_operand(a) @ _as_operand(b)
    return _np.matmul(a, b)


def _contract_last(a: _np.ndarray, b: _np.ndarray) -> _np.ndarray:
    """Sum of products over the last axes of two entry arrays (numpy.inner's rule)."""
    if a.shape[-1] != b.shape[-1]:
        raise ValueError(f"shapes {a.shape} and {b.shape} not aligned on the summed axis")
    k = a.shape[-1]
    flat: _np.ndarray = a.reshape(-1, k) @ b.reshape(-1, k).T
    out: _np.ndarray = flat.reshape(a.shape[:-1] + b.shape[:-1])
    return out


def inner(a: Any, b: Any) -> Any:
    """numpy.inner: the sum of products over the *last* axis of each operand (not
    ``a @ b``, which sums over *b*'s second-to-last)."""
    if is_symbolic(a) or is_symbolic(b):
        a, b = _as_operand(a), _as_operand(b)
        sa, sb = _shape(a), _shape(b)
        if sa == () or sb == ():
            return a * b
        if sa[-1] != sb[-1]:
            raise ValueError(f"shapes {sa} and {sb} not aligned: {sa[-1]} != {sb[-1]}")
        if len(sb) == 1:
            return a @ b
        if len(sa) == 1:
            return b @ a
        if len(sb) == 2 and not is_symbolic(b):
            return a @ _np.asarray(b).T  # stays one array-valued expression
        return _contract_last(_entries(a), _entries(b))
    return _np.inner(a, b)


def vdot(a: Any, b: Any) -> Any:
    """numpy.vdot: the sum of products of the flattened operands, a scalar."""
    if is_symbolic(a) or is_symbolic(b):
        a, b = _as_operand(a), _as_operand(b)
        sa, sb = _shape(a), _shape(b)
        if _np.prod(sa, dtype=int) != _np.prod(sb, dtype=int):
            raise ValueError(f"cannot take vdot of shapes {sa} and {sb}: sizes differ")
        if sa == sb == ():
            return a * b
        if len(sa) == len(sb) == 1:
            return a @ b
        ta, tb = _entries(a).ravel(), _entries(b).ravel()
        return _dm.sum([p * q for p, q in zip(ta, tb)])
    return _np.vdot(a, b)


concatenate = functools.wraps(_np.concatenate)(
    lambda arrays, axis=0, **kw: (
        _dm.concatenate(_expand(list(arrays)), axis=axis)
        if is_symbolic(list(arrays)) and not kw
        else _np.concatenate(_expand(arrays), axis=axis, **kw)
    )
)
stack = functools.wraps(_np.stack)(
    lambda arrays, axis=0, **kw: (
        _dm.stack(_expand(list(arrays)), axis=axis)
        if is_symbolic(list(arrays)) and not kw
        else _np.stack(_expand(arrays), axis=axis, **kw)
    )
)
__all__ += ["sum", "prod", "mean", "max", "min", "amax", "amin", "dot", "matmul", "inner"]
__all__ += ["vdot", "concatenate", "stack"]


#: Functions of a shape, a count or a dtype: no argument is an array to expand.
_CREATION = frozenset({"zeros", "ones", "empty", "eye", "identity", "arange", "tri", "indices"})


def _numpy_function(fn: Any) -> Any:
    """numpy's *fn*, given the entries of its expression arguments.

    Only functions are wrapped. A ufunc refuses an expression itself, and classes,
    constants and submodules pass through.
    """
    if isinstance(fn, (type, _np.ufunc)) or not callable(fn):
        return fn

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if builtins.any(is_symbolic(a) for a in (*args, *kwargs.values())):
            args = tuple(_expand(a) for a in args)
            kwargs = {k: _expand(v) for k, v in kwargs.items()}
        return fn(*args, **kwargs)

    return wrapper


class _Linalg:
    """``discopt.np.linalg``: numpy.linalg with a symbolic ``norm``."""

    def __getattr__(self, name: str) -> Any:
        return _numpy_function(getattr(_np.linalg, name))

    @staticmethod
    def norm(x: Any, ord: Any = None, axis: Any = None, keepdims: bool = False) -> Any:
        """numpy.linalg.norm, or ``dm.norm`` of a symbolic vector."""
        if not is_symbolic(x):
            return _np.linalg.norm(x, ord=ord, axis=axis, keepdims=keepdims)
        if axis is not None or keepdims:
            raise NotImplementedError(
                "discopt.np.linalg.norm on an expression supports a full vector "
                "norm only (no axis= / keepdims=)"
            )
        x = _as_operand(x)
        if isinstance(x, _Expression):
            if len(_shape(x)) >= 2:
                # numpy's default for a matrix is Frobenius, not dm.norm(X, 2)'s
                # spectral norm (5.4772 vs 5.4650 on [[1, 2], [3, 4]]): spell it out.
                if ord in (None, "fro"):
                    return _dm.sqrt(_dm.sum(x**2))
                if ord == 2:
                    return _dm.norm(x, 2)  # spectral, as numpy's matrix ord=2
                raise NotImplementedError(
                    "discopt.np.linalg.norm of a matrix expression supports ord=None / "
                    f"'fro' (Frobenius) and ord=2 (spectral), got ord={ord!r}; use "
                    "discopt.modeling.norm for other matrix norms"
                )
            return _dm.norm(x, 2 if ord is None else ord)
        # An object array of scalar expressions: the same vector norms, spelled out.
        terms = _flat_terms(x)
        if _np.ndim(x) >= 2 and ord not in (None, "fro"):
            # numpy's ord=1/2/inf of a matrix are induced norms, not folds over entries.
            raise NotImplementedError(
                "discopt.np.linalg.norm of a matrix of expressions supports ord=None / 'fro' "
                f"(Frobenius) only, got ord={ord!r}"
            )
        if ord in (None, 2, "fro"):
            return _dm.sqrt(_dm.sum([t**2 for t in terms]))
        if ord == 1:
            return _dm.sum([_dm.abs(t) for t in terms])
        if ord in (_np.inf, "inf"):
            absd = [_dm.abs(t) for t in terms]
            return absd[0] if len(absd) == 1 else _dm.maximum(*absd)
        raise NotImplementedError(
            f"discopt.np.linalg.norm of an expression array supports ord None/2/1/inf, got {ord!r}"
        )


linalg = _Linalg()


def __getattr__(name: str) -> Any:
    """Every other name is numpy's own (see :func:`_numpy_function`)."""
    value = getattr(_np, name)
    if name not in _CREATION:
        value = _numpy_function(value)
    if not name.startswith("__"):
        globals()[name] = value  # one object per name, so ``np.cumsum is np.cumsum``
    return value


def __dir__() -> list[str]:
    return sorted(set(dir(_np)) | set(__all__))
