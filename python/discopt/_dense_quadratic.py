"""The Hessian of a dense quadratic model, read off its matrices.

The Hessian of a tape costs one sweep of the tape per colour, so for ``x @ Q @ x`` with a
dense ``Q`` of ``n`` rows it takes ``O(n**3)`` at every point: 0.12 s for 200 rows, 1.0 s for
400 and 4.7 s for two matrices of 600, in one call that no time limit interrupts. JAX, which
has the models a tape is too long for, compiles a kernel for it first, 2.3 s for 2,500 rows.
The Hessian of a quadratic is the same at every point. The Rust arena reads it exactly
(``ModelRepr.objective_quadratic_form``) in less time than one such sweep, and a Lagrangian
Hessian is then a sum of ready vectors.

Only for a pattern that is dense (:func:`worth_reading`): elsewhere the evaluators are as
fast, and their rounding stays what it was.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Union

import numpy as np
import scipy.sparse as sp

if TYPE_CHECKING:
    from discopt._relax.nlp_evaluator import NLPEvaluator
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator

    Evaluator = Union[TapeNLPEvaluator, NLPEvaluator]

logger = logging.getLogger(__name__)

#: Entries of the pattern from which it may be dense: 140 rows.
_MIN_ENTRIES = 10_000
#: The share of the lower triangle that a dense pattern fills.
_MIN_SHARE = 0.25
#: Values held for all functions together (160 MB).
_MAX_VALUES = 20_000_000


class QuadraticHessian(NamedTuple):
    """The second derivatives of a quadratic model, aligned to ``hessian_structure``."""

    objective: np.ndarray
    #: The rows with second derivatives, and those, one line each.
    rows: np.ndarray
    by_row: np.ndarray

    def values(self, obj_factor: float, multipliers: np.ndarray) -> np.ndarray:
        out: np.ndarray = obj_factor * self.objective
        if self.rows.size:
            out = out + multipliers[self.rows] @ self.by_row
        return out


def worth_reading(n: int, entries: int) -> bool:
    """Whether a pattern of ``entries`` in the lower triangle of ``n`` rows is dense."""
    return entries >= max(_MIN_ENTRIES, _MIN_SHARE * n * (n + 1) / 2)


def read(evaluator: Evaluator) -> Optional[QuadraticHessian]:
    """The Hessian of ``evaluator``'s model if every function of it is quadratic or linear
    and the arena reads each of them, else ``None``."""
    from discopt._relax.problem_classifier import (
        _MODEL_TO_REPR_DECLINES,
        _objective_quadratic_form,
        _repr_needs_objective,
    )
    from discopt._repr_cache import readonly_model_repr

    model = evaluator._model
    if _repr_needs_objective(model):
        return None
    try:
        arena = readonly_model_repr(model)
    except _MODEL_TO_REPR_DECLINES as exc:
        logger.debug("dense quadratic: the model has no Rust form: %s", exc)
        return None
    owners = evaluator.constraint_row_map()
    if arena.n_vars != evaluator.n_variables or arena.n_constraints != len(owners):
        return None
    curved = [k for k in range(len(owners)) if not arena.is_constraint_linear(k)]
    if not arena.is_objective_quadratic() or any(
        not arena.is_constraint_quadratic(k) or owners[k][1] - owners[k][0] != 1 for k in curved
    ):
        return None
    rows, cols = evaluator.hessian_structure()
    if (len(curved) + 1) * rows.size > _MAX_VALUES:
        return None
    n = evaluator.n_variables
    slot = np.full((n, n), -1, dtype=np.int32)
    slot[rows, cols] = np.arange(rows.size, dtype=np.int32)

    def aligned(form: Any) -> Optional[np.ndarray]:
        """The full coefficients of ``x_i * x_j`` as second derivatives."""
        if form is None:
            return None
        i, j = np.asarray(form[0], dtype=np.intp), np.asarray(form[1], dtype=np.intp)
        coefficient = np.asarray(form[2], dtype=np.float64)
        at = slot[np.maximum(i, j), np.minimum(i, j)]
        if not np.all(np.isfinite(coefficient)) or np.any(at < 0):
            return None
        out = np.zeros(rows.size, dtype=np.float64)
        np.add.at(out, at, np.where(i == j, 2.0, 1.0) * coefficient)
        return out

    objective = aligned(_objective_quadratic_form(model, arena))
    by_row = [aligned(arena.constraint_quadratic_form(k)) for k in curved]
    if objective is None or any(h is None for h in by_row):
        return None
    out = QuadraticHessian(
        -objective if evaluator._negate else objective,
        np.array([owners[k][0] for k in curved], dtype=np.intp),
        np.array(by_row, dtype=np.float64).reshape(len(curved), rows.size),
    )
    if not _agrees(evaluator, out):
        logger.warning(
            "The coefficients of a quadratic model disagree with its gradients; "
            "its Hessian is taken from the NLP evaluator instead."
        )
        return None
    return out


def _agrees(evaluator: Evaluator, hessian: QuadraticHessian) -> bool:
    """Whether ``H x`` is what the gradients change by between 0 and a point ``x``."""
    n = evaluator.n_variables
    rows, cols = evaluator.hessian_structure()
    off = rows != cols
    x = np.cos(np.arange(1.0, n + 1.0))
    zero = np.zeros(n)

    def product(values: np.ndarray) -> np.ndarray:
        out = np.bincount(rows, values * x[cols], minlength=n)
        return out + np.bincount(cols[off], values[off] * x[rows[off]], minlength=n)

    def close(change: np.ndarray, values: np.ndarray, at_zero: np.ndarray) -> bool:
        size = float(np.sum(np.abs(values))) + float(np.max(np.abs(at_zero), initial=0.0))
        return bool(np.all(np.abs(change - product(values)) <= 1e-9 * size))

    at_zero = evaluator.evaluate_gradient(zero)
    if not close(evaluator.evaluate_gradient(x) - at_zero, hessian.objective, at_zero):
        return False
    if not hessian.rows.size:
        return True
    # The JAX evaluator has a dense array where it knows no pattern.
    before = sp.csr_matrix(evaluator.evaluate_sparse_jacobian(zero))
    after = sp.csr_matrix(evaluator.evaluate_sparse_jacobian(x))
    return all(
        close((after[r] - before[r]).toarray().ravel(), values, before[r].toarray().ravel())
        for r, values in zip(hessian.rows, hessian.by_row)
    )
