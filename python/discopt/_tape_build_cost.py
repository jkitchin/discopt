"""What the second derivatives of a model cost ``pounce.build_nl_problem``.

For each nonlinear operation the build works out the second derivatives over the
variables below it, so its time grows with the *square* of their number. An operation on
three variables costs nothing. Dense ones are counted here (:class:`TermLog` in one
lowering, :func:`arena_squares` in the other), for two decisions:

* **Whether to start** (:func:`stop_if_too_slow`). The build is one compiled step that
  nothing can interrupt. The 500 ``exp`` of a 1000-variable affine form in ``min sum(exp(A
  @ x))`` cost 36 s, and a solve of that model with ``time_limit=1`` returned after 40 s
  whatever its ``solver=``. A build that would end past the published deadline
  (:mod:`discopt._setup_clock`) now ends the solve before it starts.
* **Whether POUNCE may free its expression trees** (:data:`KEEP_TREES`).
  ``keep_expressions=False`` saves the memory of the trees (#2324), but a square or a
  product of affine forms then takes 12 times as long to build: 6.5 s against 0.55 s for
  ``sum((A @ x - b)**2)`` with 40 rows and 600 variables. The problem is the same to the
  bit.

Measured with the trees kept, in ns per squared variable (for a product, per pair of
variables), on 100 to 1000 of 1000 variables: ``exp(a.x)`` 74 to 380, ``(a.x) * (b.x)`` 113
to 560, a nested call 130 to 410, ``(a.x)**2`` 36 to 130 and up to 180 in a row. The
estimate is that of ``exp`` at 200 variables, at the low end, with a square counted half.
So a build that is refused would have been too slow, and one that is not can still run
over, by less than it did.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from discopt import _setup_clock

#: More than any operation costs per squared variable, in seconds: below this no
#: measurement is needed.
_WORST_S = 1e-6
#: A build expected to take less than this always runs.
_FREE_S = 0.5
#: Operations over fewer variables are not counted: their squares are the small part of
#: what they cost.
_DENSE = 16
#: The weight of a square.
SQUARE = 0.5
#: From here on the trees are kept: 0.1 s.
KEEP_TREES = 250_000.0
#: Operations sampled in one :class:`TermLog`.
_SAMPLES = 256


class TermLog:
    """The nonlinear operations one ``_nl_expr_compiler`` lowering builds."""

    def __init__(self) -> None:
        self._entries: list[tuple[float, tuple[np.ndarray, ...], bool]] = []

    def add(self, count: float, *nodes: Any, over: bool = False) -> None:
        """``count`` operations: of one operand, or the product (``over``: the ratio) of
        two. An operand is an element of its array in ``nodes``."""
        arrays = tuple(np.asarray(n, dtype=object) for n in nodes)  # numpy unwraps 0-d
        if all(a.size for a in arrays):
            self._entries.append((count, arrays, over))

    def squares(self) -> float:
        """The squared variables of all dense operations, from at most :data:`_SAMPLES`
        entries spread over the log."""
        n = len(self._entries)
        picked = np.unique(np.linspace(0, n - 1, min(n, _SAMPLES)).astype(int))
        total = 0.0
        for i in picked:
            _setup_clock.poll(0)
            count, nodes, over = self._entries[i]
            for at in (0.0, 0.5, 1.0):  # the first, the middle and the last operation
                below = [len(a.reshape(-1)[int(at * (a.size - 1))].variables()) for a in nodes]
                if sum(below) < _DENSE:
                    continue
                if len(below) == 1:
                    total += count * below[0] ** 2 / 3.0
                else:
                    left, right = below
                    total += count * right * (left + right if over else left) / 3.0
        return total * n / max(len(picked), 1)


def arena_squares(prep: Any) -> float:
    """:meth:`TermLog.squares` for an :class:`~discopt._arena_tape.ArenaPrepared`.

    An operand has as many variables as its additive chain or n-ary sum has terms, also
    through a sign or a constant factor.
    """
    from discopt import _arena_tape as at

    prog = prep.prog
    needed, chains = prep.marked
    op, a, b = prog.op, prog.a, prog.b
    size = np.zeros(prog.n + 1)  # the last slot is the operand that is not there (-1)
    size[: prog.n][op == at.OP_VAR] = 1.0
    size[chains.roots()] = chains.lengths()
    for i in np.flatnonzero(needed & (op == at.OP_SUMOVER)):
        size[i] = len(prog.args(i))
    if size.max(initial=0.0) < _DENSE:
        return 0.0
    const = np.append(op == at.OP_CONST, True)
    times, over, power = op == at.OP_MUL, op == at.OP_DIV, op == at.OP_POW
    scaled = (op == at.OP_NEG) | (times & (const[a] | const[b])) | (over & const[b])
    for _ in range(3):  # ``-(c * (a.x) / d)`` and the like
        size[: prog.n][scaled] = np.where(const[a], size[b], size[a])[scaled]
    left, right = size[a], size[b]
    square = power & (np.append(prog.k, 0.0)[b] == 2.0)
    cost = np.where(
        (op >= at.OP_FUNC_BASE) | power,
        np.where(square, SQUARE, 1.0) * left**2,
        np.where(times, left * right, np.where(over, (left + right) * right, 0.0)),
    )
    return float(np.sum(cost[needed & ~scaled & (left + right >= _DENSE)]))


def _seconds_per_square(pounce: Any) -> float:
    """What this machine takes for a squared variable, right now (about 60 ms)."""
    n = 200
    form = pounce.NlExpr.sum([(1.0 + j / n) * pounce.NlExpr.var(j) for j in range(n)]).exp()

    def build(copies: int) -> float:
        started = time.perf_counter()
        pounce.build_nl_problem(n, pounce.NlExpr.sum([form] * copies), constraints=None)
        return time.perf_counter() - started

    # The first copies also pay for creating the entries of the Hessian.
    return max(0.0, min(build(10) for _ in range(2)) - min(build(2) for _ in range(2))) / 8 / n**2


def stop_if_too_slow(pounce: Any, squares: float) -> None:
    """End the solve if the build of these operations cannot end within its limit."""
    left = _setup_clock.remaining()
    if left is None or squares * _WORST_S <= max(left, _FREE_S):
        return
    expected = squares * _seconds_per_square(pounce)
    if expected > max(left, _FREE_S):
        _setup_clock.expire(
            f"the derivative set-up of the model ({expected:.0f} s expected, {left:.1f} s left)"
        )
