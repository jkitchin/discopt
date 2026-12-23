"""Stop an NLP whose rows stay violated without progress.

A local NLP on an infeasible (or locally infeasible) region usually ends within some
tens of iterations with ``Infeasible_Problem_Detected``. Where a row has a kink
(``abs``, ``maximum``) next to the least-violated point it may not: the iterates
circle that point until the iteration limit. Measured on a three-variable infeasible
model with ``sqrt`` and ``abs`` in its one row: one node NLP ran 3,000 iterations in
12.5 s, and local NLPs took 34.6 s of a 35.5 s solve of 3 nodes
(``performance-plan.md`` section 221).

**Rule.** :class:`StallStopCallbacks` keeps the smallest largest-row violation over the
points evaluated so far. The solve ends when that is above :data:`TOL` and has not
fallen by the fraction :data:`MIN_GAIN` in :data:`WINDOW` iterations. A solve that has
evaluated one row-feasible point is never stopped. The count is in iterations, so the
rule is the same under ``deterministic``.

**Status.** A stopped solve reports ``ERROR`` (user stop, code 5): a failure that
proves nothing, exactly as the unfinished solve did. The node stays open at its
inherited bound, and the caller's alternative starts still run.

**Scope.** :func:`stop_when_stalled` arms the rule for its ``with`` block. Primal
heuristics and *nonconvex* node NLPs arm it. A convex subproblem never does: there
``Infeasible_Problem_Detected`` is a proof (C-47), and stopping short of it could lose
a certificate. Nor does the heuristics' shared relaxation start, whose last iterate is
used. ``DISCOPT_NLP_STALL_STOP`` (default ON, ``=0`` opts out).
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from typing import Any, Iterator

import numpy as np

from discopt._relax._numeric import EFFECTIVE_INF

#: Iterations without progress before the solve is stopped. Over 1,237 NLPs that
#: converged (50 in-repo ``.nl`` models and 79 small random ones) 300 stops none; 200
#: would have stopped 1 and 100 would have stopped 4.
WINDOW = 300

#: Relative fall of the best violation that counts as progress.
MIN_GAIN = 0.01

#: Row violation (absolute) at or below which a point counts as feasible.
TOL = 1e-6

_ARMED: ContextVar[bool] = ContextVar("_DISCOPT_NLP_STALL_STOP", default=False)


def enabled() -> bool:
    """``DISCOPT_NLP_STALL_STOP``, read at call time (default ON)."""
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_NLP_STALL_STOP", default=True)


@contextlib.contextmanager
def stop_when_stalled(on: bool = True) -> Iterator[None]:
    """Arm the rule for this block, or disarm it with ``on=False``."""
    token = _ARMED.set(on)
    try:
        yield
    finally:
        _ARMED.reset(token)


def armed() -> bool:
    """Whether an NLP started now is watched."""
    return _ARMED.get() and enabled()


class StallStopCallbacks:
    """NLP callbacks whose ``intermediate`` hook applies the module's rule.

    Every other attribute is forwarded to ``inner``; a ``False`` from its own
    ``intermediate`` still ends the solve. ``stalled`` records whether this wrapper
    ended it.
    """

    def __init__(self, inner: Any, cl: np.ndarray, cu: np.ndarray) -> None:
        self._inner = inner
        # An absent side is infinite here, so the check per evaluation is one line
        # (the rule of ``_numeric.row_bound_excess``).
        cl = np.asarray(cl, dtype=np.float64)
        cu = np.asarray(cu, dtype=np.float64)
        self._cl = np.where(cl > -EFFECTIVE_INF, cl, -np.inf)
        self._cu = np.where(cu < EFFECTIVE_INF, cu, np.inf)
        self._best = np.inf
        self._mark = np.inf  # the violation the next gain is measured from
        self._idle = 0
        self.stalled = False

    def constraints(self, x):
        g = self._inner.constraints(x)
        if self._best > TOL:
            # A NaN row makes ``worst`` NaN, which compares ``False``: no progress.
            with np.errstate(invalid="ignore"):
                worst = np.maximum(self._cl - g, g - self._cu).max()
            if worst < self._best:
                self._best = float(worst)
        return g

    def intermediate(self, *args: Any, **kwargs: Any) -> bool:
        inner = getattr(self._inner, "intermediate", None)
        if inner is not None and inner(*args, **kwargs) is False:
            return False
        if self._best <= TOL:
            return True
        if self._best < self._mark * (1.0 - MIN_GAIN):
            self._mark = self._best
            self._idle = 0
            return True
        self._idle += 1
        self.stalled = self._idle >= WINDOW
        return not self.stalled

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
