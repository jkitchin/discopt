"""Rows near a pole, judged together.

A quotient, a logarithm or a negative power near its pole turns the ``1e-15`` that another
row is missed by into any value: ``z / t >= 2`` and ``t == x + y + z`` each hold within
their tolerance at ``z = 2e-15, t = 1e-15``, in a model without a solution. The crate judges
that (``PointCheck::undecided`` in ``crates/discopt-core/src/bnb/point_check.rs``) on the
rows of a model that it has a form of. Two kinds of model have more than that:

* rows inside a disjunction or an indicator constraint. They come after the other rows here,
  and the caller says which of them hold at its point;
* a Python function (``dm.custom``, ``dm.external``) and the other nodes in :func:`_has_form`.
  Each stands as a column with the value it has at the point. What a row with one is missed
  by moves the other columns of the row, as anywhere else; the function itself does not move.
"""

from __future__ import annotations

import importlib
import logging
import warnings
from typing import Any, Callable, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

#: The check of a model's rows together, kept on the evaluator of its rows.
_ATTR = "_pole_check"

#: Functions of the modeling layer that the crate does not know.
_UNKNOWN_FUNCTIONS = frozenset({"atan2", "signpower"})


class JointRows:
    """The rows of a model near its poles, for :meth:`undecided`."""

    def __init__(self, check: Any, held: Sequence[Callable[[np.ndarray], np.ndarray]]):
        self._check = check
        self._held = list(held)
        #: Rows, one per scalar.
        self.n_rows = int(check.shape[0])

    def undecided(self, x, lb, ub, on: Optional[np.ndarray] = None) -> Optional[str]:
        """Why the rows say nothing together at ``x``, or ``None``; ``on`` has a flag per row."""
        x, lb, ub = (np.array(v, dtype=np.float64).ravel() for v in (x, lb, ub))
        if self._held:
            held = [np.asarray(f(x), dtype=np.float64).ravel() for f in self._held]
            x, lb, ub = (np.concatenate([v, *held]) for v in (x, lb, ub))
        if x.size != self._check.shape[1] or not np.all(np.isfinite(x)):
            return None
        flags = None if on is None else np.ascontiguousarray(on, dtype=bool)
        why: Optional[str] = self._check.undecided(x, lb, ub, flags)
        return why


def joint_rows(model, inside: Sequence[Any] = ()) -> Optional[JointRows]:
    """The algebraic rows of ``model`` and after them the rows ``inside`` its logic.

    ``None`` where no value of them can be infinite, and where the crate cannot say. With a
    warning, for an extension older than this package: the checks of each row still run.
    """
    from discopt._repr_cache import readonly_model_repr, repr_in_model_space
    from discopt.modeling.core import Constraint

    PoleCheck = getattr(importlib.import_module("discopt._rust"), "PoleCheck", None)
    if PoleCheck is None:
        warnings.warn(
            "The discopt extension is older than this package: rows near a pole are checked one "
            "by one and not together. Rebuild it with `maturin develop --release`.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    own = model
    if inside or any(type(c) is not Constraint for c in model._constraints):
        own = _copy(model, [c for c in model._constraints if type(c) is Constraint] + list(inside))

    def built(m) -> Any:
        rep = readonly_model_repr(m)
        return PoleCheck.of(rep) if repr_in_model_space(m, rep) else None

    held: list = []
    try:
        try:
            check = built(own)
        except Exception as exc:  # noqa: BLE001 - as `_arena_tape`: each node it lacks has its own
            logger.debug("the crate has no form of the model: %s: %s", type(exc).__name__, exc)
            own, held = _with_values(own)
            if not held:
                return None
            check = built(own)
    except Exception as exc:  # noqa: BLE001 - as above
        logger.debug("no pole check: %s: %s", type(exc).__name__, exc)
        return None
    return None if check is None else JointRows(check, held)


def _copy(model, rows):
    """A model with the columns and the objective of ``model``, and ``rows``."""
    from discopt.modeling.core import Model

    out = Model(f"{model.name}__rows")
    out._variables = list(model._variables)
    out._parameters = list(model._parameters)
    out._constraints = list(rows)
    out._objective = model._objective
    return out


def _has_form(node) -> bool:
    """Whether the crate has a form of ``node``, whatever is below it."""
    from discopt._relax.scalarize import static_shape
    from discopt.modeling.core import CustomCall, FunctionCall

    if isinstance(node, CustomCall):
        return False
    if not isinstance(node, FunctionCall):
        return True
    if node.func_name in _UNKNOWN_FUNCTIONS:
        return False
    if node.func_name in ("norm", "norm2", "norm2.0") and len(node.args) == 1:
        return len(static_shape(node.args[0]) or ()) != 2  # the spectral norm
    return True


def _with_values(model):
    """``model`` with a column for each node without a form, and the functions of their values."""
    import dataclasses

    from discopt._point_eval import compile_point_fn
    from discopt._relax.scalarize import static_shape
    from discopt.modeling._pwl_transform import _rebuild
    from discopt.modeling.core import Variable, VarType
    from discopt.modeling.external import external_spec

    out = _copy(model, [])
    columns: dict[int, Any] = {}
    values: list[Callable[[np.ndarray], np.ndarray]] = []

    def column(node):
        if id(node) in columns:
            return columns[id(node)]
        if _has_form(node):
            return None
        value = compile_point_fn(node, model)
        spec = external_spec(getattr(node, "fn", None))
        shape = static_shape(node) if spec is None else tuple(spec.out_shape)
        if shape is None:
            shape = np.shape(value(_some_point(model)))
        name = f"__value_{len(values)}"
        columns[id(node)] = Variable(name, VarType.CONTINUOUS, shape, -np.inf, np.inf, out)
        out._variables.append(columns[id(node)])
        values.append(value)
        return columns[id(node)]

    out._constraints = [
        dataclasses.replace(c, body=_rebuild(c.body, column)) for c in model._constraints
    ]
    if model._objective is not None:
        body = _rebuild(model._objective.expression, column)
        out._objective = dataclasses.replace(model._objective, expression=body)
    return out, values


def _some_point(model) -> np.ndarray:
    """A point of the box, for the shape of a value there."""
    from discopt._relax.model_utils import flat_values

    lb, ub = (flat_values([getattr(v, k) for v in model._variables]) for k in ("lb", "ub"))
    middle = 0.5 * (np.maximum(lb, -1.0) + np.minimum(ub, 1.0))
    point: np.ndarray = np.clip(np.clip(middle, lb, ub), -1e6, 1e6)
    return point


def pole_check(model, evaluator) -> Optional[JointRows]:
    """The :class:`JointRows` of the algebraic rows of ``model``, or ``None``.

    ``None`` where :func:`joint_rows` has none, or not the rows that ``evaluator`` has. The rows
    are then judged one by one only.

    Kept on the evaluator, as :func:`~discopt.validation.domains.domain_check` is.
    ``Model.solve`` calls this when it snapshots the declared evaluator, so a presolve that
    rewrites the model in place cannot change what is judged.
    """
    known: Any = getattr(evaluator, _ATTR, False)
    if known is not False:
        return known  # type: ignore[no-any-return]
    from discopt._affine_evaluator import AffineEvaluator

    check = None if isinstance(evaluator, AffineEvaluator) else joint_rows(model)
    row_map = evaluator.constraint_row_map() if check is not None else None
    if check is not None and check.n_rows != (row_map[-1][1] if row_map else 0):
        logger.debug("no pole check: the evaluator has other rows than the model")
        check = None
    setattr(evaluator, _ATTR, check)
    return check


def undecided_near_a_pole(model, evaluator, x_flat, lb, ub, logic=None) -> Optional[str]:
    """Why the rows say nothing together at ``x_flat``, where each holds within its tolerance.

    ``logic`` is the model's :class:`~discopt.validation.feasibility.DeclaredLogic`, whose rows
    then count where they hold. ``None`` if no row's value depends on what another is missed by.
    """
    if logic:
        joint, why = logic.undecided(model, x_flat, lb, ub)
        if joint:
            return why  # type: ignore[no-any-return]
    check = pole_check(model, evaluator)
    return None if check is None else check.undecided(x_flat, lb, ub)
