"""Stop a completion NLP at its first row-feasible iterate (#2491).

The heuristics-first phase wants a first feasible point, which it then verifies on the
declared model. Its completion NLPs (``subnlp``'s fixed-integer solve, ``nl_dive``'s
leaf NLPs, ``feasibility_nlp``) used to run to their convergence test. The iterate
becomes feasible long before that. Measured on the first assignment the nonconvex pump
gives each crudeoil instance (the first iterate with every row within 1e-6, against the
whole solve):

* crudeoil_lee2_08: exact Hessian, iteration 51 at 2.97 s, against 655 iterations and
  46.4 s (iteration limit); limited-memory, iteration 61 at 2.07 s, against 14.3 s.
* crudeoil_lee4_08: exact, iteration 40 at 3.41 s, against 393 and 46.4 s; limited-memory,
  iteration 13 at 0.71 s, against 6.7 s.

:func:`first_point_phase` marks the phase's ``with`` block. Inside it,
:func:`completion_options` adds :data:`OPTION` to a completion NLP's options. The POUNCE
backend then wraps the callbacks in :class:`FeasibleStopCallbacks`. Once the solve has
run ``after_s`` seconds, its per-iteration hook ends the solve at the first evaluated
point whose rows are within ``tol`` of their bounds and whose columns are within ``tol``
of the box. The backend returns that point with ``NLPResult.stopped_feasible``. The
point is a candidate only: each caller still verifies it (``subnlp``'s own feasibility
check, ``_finish`` -> ``verify_point``). ``after_s`` keeps an NLP that converges quickly
as it was, so only the slow ones change.

Inside the phase, ``subnlp``'s completion also uses a limited-memory Hessian
(:func:`subnlp_lbfgs`). The time to the first feasible iterate is shorter that way:
0.71 s against 3.41 s on crudeoil_lee4_08, and 2.07 s against 2.97 s on lee2_08.
Inside the pump, ``subnlp``'s refutation FBBT (1.9 s) leaves the NLP a 2.6 s cap, which
the exact Hessian misses.

``DISCOPT_HEUR_FIRST_COMPLETION`` (default ON, ``=0`` opts out of both). Node NLPs, the
phase's shared start and the pump's distance projections never get the option. The
cyipopt backend drops the option and solves to convergence.
"""

from __future__ import annotations

import contextlib
import os
import time
from contextvars import ContextVar
from typing import Any, Iterator, Optional

import numpy as np

from discopt._relax._numeric import row_bound_excess

#: The options key the backend reads: ``(tol, after_s)``.
OPTION = "discopt_stop_at_feasible"

#: Row and column tolerance of the stop, absolute. It is tighter than ``subnlp``'s
#: ``feas_tol`` (1e-6), so a point that stops the solve also passes that check.
TOL = 1e-7

#: Seconds an NLP runs before the stop may fire.
AFTER_S = 1.0

_PHASE: ContextVar[bool] = ContextVar("_DISCOPT_FIRST_POINT_PHASE", default=False)


def enabled() -> bool:
    """``DISCOPT_HEUR_FIRST_COMPLETION``, read at call time (default ON)."""
    return os.environ.get("DISCOPT_HEUR_FIRST_COMPLETION", "1").strip().lower() not in (
        "0",
        "off",
        "false",
    )


@contextlib.contextmanager
def first_point_phase() -> Iterator[None]:
    """Mark a block as the heuristics-first phase, where a first point is the goal."""
    token = _PHASE.set(True)
    try:
        yield
    finally:
        _PHASE.reset(token)


def completion_options(opts: dict) -> dict:
    """``opts`` with :data:`OPTION` added inside :func:`first_point_phase` (and the
    switch on); ``opts`` unchanged otherwise. A caller's own value is kept."""
    if _PHASE.get() and enabled():
        opts.setdefault(OPTION, (TOL, AFTER_S))
    return opts


def first_point_budget() -> bool:
    """Whether ``subnlp`` keeps to its ``time_budget`` in all, the refutation pass
    taking at most a quarter of it (inside :func:`first_point_phase`, switch on).

    Measured on routingdelay_bigm in the phase at T=30: the refutation FBBT (1.2 s)
    plus an NLP given the whole budget again (#2431's split) took a 1.25 s
    ``subnlp`` to 4.2 s, and the 9 s pass never reached ``linear_rounding``, the
    pump or undercover."""
    return _PHASE.get() and enabled()


def subnlp_lbfgs(opts: dict) -> dict:
    """``opts`` with a limited-memory Hessian for ``subnlp``'s completion inside
    :func:`first_point_phase` (and the switch on); a caller's own choice is kept."""
    if _PHASE.get() and enabled():
        opts.setdefault("hessian_approximation", "limited-memory")
    return opts


class FeasibleStopCallbacks:
    """NLP callbacks whose ``intermediate`` hook ends the solve at the first evaluated
    point that is row- and box-feasible within ``tol``, once ``after_s`` has passed.

    ``constraints`` caches each point it evaluates together with its row values, so
    the stop checks a consistent ``(x, g)`` pair. Every other attribute is forwarded to
    ``inner``. A ``False`` from ``inner``'s own ``intermediate`` (the hard stop) still
    ends the solve. ``x_feasible`` is the stopping point, or ``None`` when this
    wrapper did not stop the solve.
    """

    def __init__(
        self,
        inner: Any,
        cl: np.ndarray,
        cu: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        tol: float,
        after_s: float,
    ) -> None:
        self._inner = inner
        self._cl = np.asarray(cl, dtype=np.float64)
        self._cu = np.asarray(cu, dtype=np.float64)
        self._lb = np.asarray(lb, dtype=np.float64)
        self._ub = np.asarray(ub, dtype=np.float64)
        self._tol = float(tol)
        self._not_before = time.perf_counter() + float(after_s)
        self._x: Optional[np.ndarray] = None
        self._g: Optional[np.ndarray] = None
        self.x_feasible: Optional[np.ndarray] = None

    def constraints(self, x):
        g = self._inner.constraints(x)
        self._x = np.array(x, dtype=np.float64, copy=True)
        self._g = np.array(g, dtype=np.float64, copy=True)  # the evaluator may reuse its buffer
        return g

    def _feasible(self) -> bool:
        x, g, tol = self._x, self._g, self._tol
        if x is None or g is None or g.shape != self._cl.shape or x.shape != self._lb.shape:
            return False
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(g))):
            return False
        # An open side is the 1e20 sentinel or +-inf and never counts. ``cl - g``
        # alone is NOT enough: a row value past the sentinel (``g = -6e22`` on a
        # ``<=`` row) made ``-1e20 - g`` a huge "violation" (#2571).
        if np.any(row_bound_excess(g, self._cl, self._cu) > tol):
            return False
        return not (np.any(self._lb - x > tol) or np.any(x - self._ub > tol))

    def intermediate(self, *args: Any, **kwargs: Any) -> bool:
        inner = getattr(self._inner, "intermediate", None)
        if inner is not None and inner(*args, **kwargs) is False:
            return False
        if time.perf_counter() >= self._not_before and self._feasible():
            self.x_feasible = self._x
            return False
        return True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
