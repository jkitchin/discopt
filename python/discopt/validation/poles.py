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

A point may be off its bounds by a tolerance too, and a row may hold by that alone:
``z + w <= t`` and ``z / t >= 2`` with ``w = -1e-12``, where ``w >= 0``. The rows are judged at
the point and at the one of the box next to it, as ``PointCheck::check`` moves a value onto its
bound first.

Where that cannot be done for a model that can come near a pole (:class:`NotJudged`), as with an
extension older than this package, a point is kept and ``Model.solve`` gives it no certificate.
"""

from __future__ import annotations

import importlib
import logging
import warnings
from typing import Any, Callable, NamedTuple, Optional, Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)

#: The check of a model's rows together, kept on the evaluator of its rows.
_ATTR = "_pole_check"

#: Functions of the modeling layer that the crate does not know.
_UNKNOWN_FUNCTIONS = frozenset({"atan2", "signpower"})

#: How near a pole counts, as a part of the size that the operand can have, and of 1. As
#: ``NEAR_POLE`` in the crate, which has the point and its slopes and need not go by a range.
_NEAR = 1e-2


class NotJudged(NamedTuple):
    """In the place of :class:`JointRows`: the model can come near a pole, and its rows cannot be
    judged together. Not ``None``, which says that there is nothing to judge."""

    why: str


class JointRows:
    """The rows of a model near its poles, for :meth:`undecided`."""

    def __init__(self, check: Any, held: Sequence[Callable[[np.ndarray], np.ndarray]]):
        self._check = check
        self._held = list(held)
        #: Rows, one per scalar.
        self.n_rows = int(check.shape[0])

    def undecided(self, x, lb, ub, on: Optional[np.ndarray] = None) -> Optional[str]:
        """Why the rows say nothing together at ``x`` or at the point of the box next to it, or
        ``None``; ``on`` has a flag per row."""
        x, lb, ub = (np.array(v, dtype=np.float64).ravel() for v in (x, lb, ub))
        inside = np.clip(x, lb, ub)
        why = self._undecided_at(x, lb, ub, on)
        if why is None and not np.array_equal(inside, x):
            why = self._undecided_at(inside, lb, ub, on)
        return why

    def _undecided_at(self, x, lb, ub, on) -> Optional[str]:
        if self._held:
            held = [np.asarray(f(x), dtype=np.float64).ravel() for f in self._held]
            x, lb, ub = (np.concatenate([v, *held]) for v in (x, lb, ub))
        if x.size != self._check.shape[1] or not np.all(np.isfinite(x)):
            return None
        flags = None if on is None else np.ascontiguousarray(on, dtype=bool)
        why: Optional[str] = self._check.undecided(x, lb, ub, flags)
        return why


Joint = Optional[Union[JointRows, NotJudged]]


def joint_rows(model, inside: Sequence[Any] = ()) -> Joint:
    """The algebraic rows of ``model`` and after them the rows ``inside`` its logic.

    ``None`` where none of their values can be infinite, and :class:`NotJudged` where one can and
    the crate cannot say more. The checks of each row by itself do not depend on this.
    """
    from discopt._repr_cache import readonly_model_repr, repr_in_model_space
    from discopt.modeling.core import Constraint

    PoleCheck = getattr(importlib.import_module("discopt._rust"), "PoleCheck", None)
    if PoleCheck is None:
        old = _not_judged(model, inside, "the discopt extension is older than this package")
        if old is not None:
            warnings.warn(
                "The discopt extension is older than this package: rows near a pole are checked "
                "one by one and not together, and such a model gets no certificate for a point. "
                "Rebuild it with `maturin develop --release`.",
                RuntimeWarning,
                stacklevel=2,
            )
        return old

    own = model
    if inside or any(type(c) is not Constraint for c in model._constraints):
        own = _copy(model, [c for c in model._constraints if type(c) is Constraint] + list(inside))

    def built(m) -> Any:
        rep = readonly_model_repr(m)
        if not repr_in_model_space(m, rep):
            raise ValueError("the crate's form of the model has other columns")
        return PoleCheck.of(rep)

    held: list = []
    try:
        try:
            check = built(own)
        except Exception as exc:  # noqa: BLE001 - as `_arena_tape`: each node it lacks has its own
            logger.debug("the crate has no form of the model: %s: %s", type(exc).__name__, exc)
            own, held = _with_values(own)
            check = built(own)
    except Exception as exc:  # noqa: BLE001 - as above
        logger.debug("no pole check: %s: %s", type(exc).__name__, exc)
        return _not_judged(model, inside, f"the crate has no form of the model ({exc})")
    return None if check is None else JointRows(check, held)


def _not_judged(model, inside: Sequence[Any], why: str) -> Optional[NotJudged]:
    """:class:`NotJudged` for ``why`` if a row or the objective can come near a pole."""
    from discopt.modeling.core import Constraint
    from discopt.validation.domains import _children

    rows = [c for c in model._constraints if type(c) is Constraint] + list(inside)
    stack: list = [c.body for c in rows]
    if model._objective is not None:
        stack.append(model._objective.expression)
    seen: set = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if any(_can_come_near(operand, at) for operand, at in _poles(node)):
            return NotJudged(why)
        stack.extend(_children(node))
    return None


def _poles(node) -> list[tuple[Any, float]]:
    """Each operand of ``node`` that makes its value infinite, and the value it has there: as
    ``pole_of`` in the crate, for the nodes of the modeling layer."""
    from discopt._relax.function_domains import CLOSED_DOMAINS
    from discopt.modeling.core import BinaryOp, Constant, FunctionCall, Parameter
    from discopt.validation.domains import _INFINITE_END

    if isinstance(node, FunctionCall):
        if node.func_name == "centropy":
            return [(node.args[1], 0.0)]
        ends = zip(node.args, CLOSED_DOMAINS.get(node.func_name, ()))
        infinite = _INFINITE_END.get(node.func_name, ())
        return [(arg, v) for arg, end in ends for v, yes in zip(end, infinite) if yes]
    if not isinstance(node, BinaryOp):
        return []
    if node.op == "/":
        return [(node.right, 0.0)]
    if node.op == "**":
        p = node.right
        if not isinstance(p, (Constant, Parameter)) or np.any(np.asarray(p.value) < 0.0):
            return [(node.left, 0.0)]
    return []


def _can_come_near(operand, at: float) -> bool:
    """Whether ``operand`` can be near ``at`` in the declared box, or its range is not known."""
    from discopt._relax.convexity.interval_eval import evaluate_interval

    try:
        known = evaluate_interval(operand, None)
        lo, hi = (np.asarray(v, dtype=np.float64) for v in (known.lo, known.hi))
    except Exception as exc:  # noqa: BLE001 - no range is any range
        logger.debug("no range for a divisor: %s: %s", type(exc).__name__, exc)
        return True
    near = _NEAR * np.maximum(1.0, np.maximum(np.abs(lo), np.abs(hi)))
    return not bool(np.all((lo - at > near) | (at - hi > near)))  # a NaN is near


def _copy(model, rows):
    """A model with the columns and the objective of ``model``, and ``rows``."""
    from discopt.modeling.core import Model, Variable

    out = Model(f"{model.name}__rows")
    for v in model._variables:
        if not isinstance(v, Variable):  # a frozen record of one
            v = Variable(v.name, v.var_type, v.shape, v.lb, v.ub, out)
        out._variables.append(v)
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
    """``model`` with a column for each node without a form, and the functions of their values.

    Each column in an expression is the one of ``model`` at its place. The evaluators go by the
    place, and the crate by the object: another one than in the expressions where ``model`` has the
    frozen columns of :func:`~discopt.validation.feasibility.verify_point`.
    """
    import dataclasses

    from discopt._point_eval import compile_point_fn
    from discopt._relax.scalarize import static_shape
    from discopt.modeling._pwl_transform import _rebuild
    from discopt.modeling.core import Variable, VarType
    from discopt.modeling.external import external_spec

    out = _copy(model, [])
    n_columns = len(out._variables)
    columns: dict[int, Any] = {}
    values: list[Callable[[np.ndarray], np.ndarray]] = []

    def column(node):
        if id(node) in columns:
            return columns[id(node)]
        if isinstance(node, Variable):
            own = out._variables[node._index] if node._index < n_columns else None
            if own is None or (own.name, own.shape) != (node.name, node.shape):
                raise ValueError(f"{node.name} is no column of the model")
            return own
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


def pole_check(model, evaluator) -> Joint:
    """:func:`joint_rows` of the algebraic rows of ``model``, if ``evaluator`` has these rows.

    Kept on the evaluator, as :func:`~discopt.validation.domains.domain_check` is.
    ``Model.solve`` calls this when it snapshots the declared evaluator, so a presolve that
    rewrites the model in place cannot change what is judged.
    """
    known: Any = getattr(evaluator, _ATTR, False)
    if known is not False:
        return known  # type: ignore[no-any-return]
    from discopt._affine_evaluator import AffineEvaluator

    check = None if isinstance(evaluator, AffineEvaluator) else joint_rows(model)
    if isinstance(check, JointRows):
        row_map = evaluator.constraint_row_map()
        if check.n_rows != (row_map[-1][1] if row_map else 0):
            check = _not_judged(model, (), "the evaluator has other rows than the model")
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
    return check.undecided(x_flat, lb, ub) if isinstance(check, JointRows) else None


def not_judged_near_a_pole(model, evaluator, logic=None) -> Optional[str]:
    """Why :func:`undecided_near_a_pole` cannot say anything of this model, or ``None``."""
    known = [pole_check(model, evaluator)] + ([logic.joint] if logic else [])
    return next((k.why for k in known if isinstance(k, NotJudged)), None)
