"""Sizes of the additive terms of nonlinear rows, for rounding-error charges.

A row's computed Jacobian entry ``dc_r/dx_j`` is a sum of the derivatives of the
row's additive terms. When those cancel (``sqrt((70x)^2 + (168x)^2) - 182 x`` has
slope exactly 0, computed as ``2.8e-14``), the entry is pure rounding noise of size
``eps * sum_k |dt_k/dx_j|``, and nothing in the entry itself says so. A multiplier
of ``1e13`` on such a row turned that noise into a certified, wrong dual bound.

:func:`row_term_sizes` returns the uncancelled sizes ``sum_k |t_k|`` and
``sum_k |dt_k/dx_j|``. The terms are differentiated by the ordinary tape
evaluator, one tape row per term.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

import numpy as np

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Expression,
    Model,
    Parameter,
    SumOverExpression,
    UnaryOp,
)

logger = logging.getLogger(__name__)

#: Most terms one term tape may hold; above it the sizes are not computed.
MAX_TERMS = 200_000


def _const(node: Expression) -> Optional[float]:
    if not isinstance(node, (Constant, Parameter)):
        return None
    arr = np.asarray(node.value)
    return float(arr.reshape(-1)[0]) if arr.size == 1 else None


def split_terms(body: Expression) -> list[tuple[float, Expression]]:
    """``(weight, term)`` pairs with ``body == sum weight * term`` in exact
    arithmetic, split through ``+``, ``-``, negation, sums and scalar constant
    factors. Constant terms are kept (they size the row's value)."""
    out: list[tuple[float, Expression]] = []
    stack: list[tuple[float, Expression]] = [(1.0, body)]
    while stack:
        w, node = stack.pop()
        if isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((-w, node.operand))
            continue
        if isinstance(node, SumOverExpression):
            stack.extend((w, t) for t in node.terms)
            continue
        if isinstance(node, BinaryOp):
            if node.op in ("+", "-"):
                stack.append((w if node.op == "+" else -w, node.right))
                stack.append((w, node.left))
                continue
            left, right = _const(node.left), _const(node.right)
            if node.op == "*" and left is not None and math.isfinite(w * left):
                stack.append((w * left, node.right))
                continue
            if node.op == "*" and right is not None and math.isfinite(w * right):
                stack.append((w * right, node.left))
                continue
            if node.op == "/" and right and math.isfinite(w / right):
                stack.append((w / right, node.left))
                continue
        out.append((w, node))
    return out


class _TermTape:
    """The terms of a fixed set of rows as one tape, one constraint per term."""

    def __init__(self, model: Any, bodies: list[Expression]) -> None:
        from discopt._tape_nlp_evaluator import TapeNLPEvaluator

        weights: list[float] = []
        owner: list[int] = []
        terms: list[Expression] = []
        for k, body in enumerate(bodies):
            for w, t in split_terms(body):
                weights.append(abs(w))
                owner.append(k)
                terms.append(t)
        if len(terms) > MAX_TERMS:
            raise ValueError(f"{len(terms)} terms exceed the cap of {MAX_TERMS}")
        # A scratch model over the SAME variable and parameter objects: the terms
        # refer to them by identity, and nothing here writes to them.
        scratch = Model("row_terms")
        scratch._variables = model._variables
        scratch._parameters = model._parameters
        scratch.minimize(Constant(0.0))
        scratch._constraints = [t <= 0.0 for t in terms]
        self.n_rows = len(bodies)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.owner = np.asarray(owner, dtype=np.intp)
        self.evaluator = TapeNLPEvaluator(scratch)
        if self.evaluator.n_constraints != len(terms):
            raise ValueError("a term is not scalar")

    def sizes(self, x: np.ndarray) -> tuple[np.ndarray, Any]:
        import scipy.sparse as sp

        add = sp.csr_matrix(
            (self.weights, (self.owner, np.arange(self.owner.size))),
            shape=(self.n_rows, self.owner.size),
        )
        vals = np.abs(np.asarray(self.evaluator.evaluate_constraints(x), dtype=np.float64))
        jac = abs(sp.csr_matrix(self.evaluator.evaluate_sparse_jacobian(x)))
        return np.asarray(add @ vals, dtype=np.float64).ravel(), sp.csr_matrix(add @ jac)


def _row_bodies(evaluator: Any, rows: np.ndarray) -> list[Expression]:
    """The scalar body of each flat row in ``rows``."""
    from discopt._relax.scalarize import scalar_elements

    row_map = evaluator.constraint_row_map()
    starts = np.asarray([s for s, _, _ in row_map], dtype=np.intp)
    expanded: dict[int, list[Expression]] = {}
    bodies = []
    for r in rows:
        k = int(np.searchsorted(starts, r, side="right")) - 1
        start, stop, con = row_map[k]
        if not start <= r < stop:
            raise ValueError(f"row {int(r)} belongs to no constraint")
        if k not in expanded:
            elems = scalar_elements(con.body)
            if elems is None or len(elems) != stop - start:
                raise ValueError("an array-valued row cannot be scalarized")
            expanded[k] = elems
        bodies.append(expanded[k][int(r) - start])
    return bodies


def row_term_sizes(
    evaluator: Any, rows: np.ndarray, x: np.ndarray
) -> Optional[tuple[np.ndarray, Any]]:
    """``(value sizes, CSR of slope sizes)`` of the flat ``rows`` at ``x``.

    ``None`` when the evaluator carries no model to read the terms from, or the
    rows cannot be split or taped (logged). The tape is memoized per row set.
    """
    if getattr(evaluator, "_model", None) is None or not hasattr(evaluator, "constraint_row_map"):
        return None
    key = np.asarray(rows, dtype=np.intp).tobytes()
    cached = getattr(evaluator, "_row_term_tape", None)
    if cached is None or cached[0] != key:
        from discopt._tape_nlp_evaluator import pounce_usable

        tape: Optional[_TermTape] = None
        if pounce_usable():
            try:
                tape = _TermTape(evaluator._model, _row_bodies(evaluator, rows))
            except Exception as exc:  # an expression the tape or the split declines
                logger.warning(
                    "row term sizes unavailable (%s: %s); a cancellation in a row's "
                    "slope is not charged to the certificate",
                    type(exc).__name__,
                    exc,
                )
        cached = (key, tape)
        evaluator._row_term_tape = cached
    return None if cached[1] is None else cached[1].sizes(np.asarray(x, dtype=np.float64))
