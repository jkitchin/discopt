"""Decline a budgeted POUNCE solve whose first KKT factorization cannot fit (#2476).

POUNCE checks ``max_wall_time`` between factorizations. Its predictive guard
(pounce#254, ``predict_factor_overshoot``) refuses a factorization the remaining
budget cannot cover, but only after it has *observed* one, and FERAL's numeric
factorization cannot be interrupted. So the first factorization of a solve runs
to completion whatever the budget. Measured on MINLPLib ``telecomsp_metro`` in
the early primal pass's polish (4284 columns, 500 equality and 4578 inequality
rows, 271,278 inequality-Jacobian nonzeros): one factorization of 3.8e10 flops
took 9.4 s, and the sub-NLP capped at ``max_wall_time=1.0`` returned
``TIME_LIMIT`` at iteration 0 after 9.9 s. The real fix is an interruptible
numeric factorization in FERAL, wired to POUNCE's deadline
(pounce ``dev-notes/feral-factor-interrupt.md``, pounce#254); until a POUNCE
release carries it, this module bounds the overrun from discopt's side.

Before a budgeted solve, :func:`predict` runs FERAL's symbolic analysis on the
KKT pattern POUNCE will factor (``discopt._rust.ipm_kkt_work``) and converts the
predicted flops to seconds with an optimistic rate. When even that optimistic
time for ONE factorization exceeds the budget, POUNCE could not finish its
first iteration in time: it would return ``TIME_LIMIT`` at iteration 0, after
the factorization. The caller returns that outcome without starting the solve.

Why this is safe to skip:

* An interior-point solve factors the KKT matrix at least once before it can
  take a step, so a solve whose single factorization overruns the budget ends
  ``TIME_LIMIT`` with no step taken. Skipping returns the same status, at once,
  with the starting point. The one outcome it can differ from: a starting point
  that already passes POUNCE's convergence test at iteration 0, which POUNCE
  checks before the clock and would report ``OPTIMAL`` after the overrun. The
  skip returns that same point, as ``TIME_LIMIT``. Its objective is NaN, where
  POUNCE reports ``f`` at its start: see ``nlp_pounce._decline_unaffordable``.
* The prediction errs toward running the solve. The rate is the optimistic
  :data:`DEFAULT_RATE`, raised to :data:`RATE_HEADROOM` times the fastest rate
  observed in this process when that is higher. Calibration only ever loosens
  the guard: a slow machine's observed rate would make it stricter, and a larger
  factorization than any observed so far can run faster than all of them (its
  bigger fronts use multithreaded BLAS better), so a calibrated-down rate could
  decline a solve that would have fit. Even uncalibrated the guard catches the
  case it exists for: ``telecomsp_metro`` predicts 5.17e10 / 3e10 = 1.7 s against
  a 1 s cap. FERAL's estimate there overstates POUNCE's factor (3.84e10 flops):
  discopt links an older FERAL, whose ``Auto`` ordering resolved differently.
* On a first analysis of a structure, the analysis time is taken off the cap
  POUNCE is given when the solve goes ahead, so the caller's ``max_wall_time``
  still bounds the two together. Repeat solves of a structure hit the cache.
* A cheap dense bound gates the analysis: a KKT of order ``N`` costs at most
  ``N**3`` proxy flops, so when that bound fits the budget no analysis runs.
  Every model in the in-repo corpus stays under it.

Under ``deterministic`` the rate is never calibrated from timings: the decision
uses :data:`DEFAULT_RATE` only. The budget it is compared with is still read off
the wall clock there (``subsolve_wall_options`` makes ``max_wall_time`` the
role-1 remainder, and an armed hard stop is a clock), so near the deadline
whether a solve is declined can vary between runs, as POUNCE's own time limit
does. No measured *rate* enters the decision.

``DISCOPT_NLP_FACTOR_BUDGET=0`` turns the guard off. It is an opt-out for a
shipped default, kept so the guard can be A/B'd.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import time
from collections import OrderedDict
from typing import Any, Optional

import numpy as np

_logger = logging.getLogger(__name__)

#: Proxy flops per second (FERAL's ``sum ncol * nrow**2``) assumed before any
#: factorization has been observed. Deliberately optimistic: about 6x the 4.7e9
#: measured for the ``telecomsp_metro`` factorization on a 4-core Linux VM, so an
#: uncalibrated prediction under-states the time.
DEFAULT_RATE = 3.0e10

#: Factor applied to the fastest rate observed in this process before it can
#: replace :data:`DEFAULT_RATE` (only ever upward; see :func:`rate`). 2x keeps the
#: prediction under the real time even where FERAL's estimate overstates POUNCE's
#: factor (35% on ``telecomsp_metro``).
RATE_HEADROOM = 2.0

#: Smallest factorization work (proxy flops) that calibrates the rate. Below it
#: the timing is dominated by overhead and says little about the kernel speed.
MIN_CALIBRATION_FLOPS = 1.0e9

_CACHE_SIZE = 64

#: Counters, for tests and diagnosis: ``analyses`` (symbolic analyses run),
#: ``cache_hits``, ``declined`` (solves not started), ``calibrations``.
STATS: dict[str, int] = {"analyses": 0, "cache_hits": 0, "declined": 0, "calibrations": 0}

_observed_rate: Optional[float] = None
_cache: OrderedDict[bytes, dict] = OrderedDict()


def enabled() -> bool:
    """Whether the guard is on (``DISCOPT_NLP_FACTOR_BUDGET``, default on)."""
    return os.environ.get("DISCOPT_NLP_FACTOR_BUDGET", "1") != "0"


def rate() -> float:
    """The optimistic proxy-flop rate used to convert a prediction to seconds.

    Never below :data:`DEFAULT_RATE`: calibration may only loosen the guard.
    """
    from discopt.solver_tuning import deterministic_active

    if _observed_rate is None or deterministic_active():
        return DEFAULT_RATE
    return max(DEFAULT_RATE, RATE_HEADROOM * _observed_rate)


def record(linear_solver: Optional[dict]) -> None:
    """Calibrate the rate from a finished POUNCE solve's ``linear_solver`` report."""
    global _observed_rate
    if not linear_solver:
        return
    flops = linear_solver.get("total_factor_flops")
    secs = linear_solver.get("total_factor_secs")
    if flops is None or secs is None:
        return
    flops, secs = float(flops), float(secs)
    if not (flops >= MIN_CALIBRATION_FLOPS and secs > 0.0 and math.isfinite(flops / secs)):
        return
    r = flops / secs
    if _observed_rate is None or r > _observed_rate:
        _observed_rate = r
        STATS["calibrations"] += 1


def reset() -> None:
    """Forget the calibration and the cache (tests)."""
    global _observed_rate
    _observed_rate = None
    _cache.clear()
    for k in STATS:
        STATS[k] = 0


def _key(*arrays: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=20)
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.digest()


def predict(
    callbacks: Any,
    lb: np.ndarray,
    ub: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    budget: float,
) -> Optional[dict]:
    """FERAL's estimate of the first factorization, when it could exceed ``budget``.

    Returns ``None`` when the dense bound already fits the budget (no analysis
    is run). Otherwise returns the ``ipm_kkt_work`` dict with ``seconds`` (the
    optimistic predicted time of one factorization) and ``rate`` added. Raises
    what the analysis raises on a malformed structure: an instrument that hides
    its own failure is worse than none.
    """
    from discopt import _rust

    fixed = np.asarray(lb, dtype=np.float64) == np.asarray(ub, dtype=np.float64)
    is_eq = np.asarray(cl, dtype=np.float64) == np.asarray(cu, dtype=np.float64)
    n, m = fixed.size, is_eq.size
    m_eq = int(is_eq.sum())
    dim_max = n + 2 * (m - m_eq) + m_eq
    r = rate()
    if float(dim_max) ** 3 / r <= budget:
        return None
    jr, jc = callbacks.jacobianstructure()
    hr, hc = callbacks.hessianstructure()
    jr = np.asarray(jr, dtype=np.int64)
    jc = np.asarray(jc, dtype=np.int64)
    hr = np.asarray(hr, dtype=np.int64)
    hc = np.asarray(hc, dtype=np.int64)
    key = _key(fixed, is_eq, jr, jc, hr, hc)
    work = _cache.get(key)
    if work is None:
        t0 = time.perf_counter()
        work = dict(_rust.ipm_kkt_work(fixed, is_eq, jr, jc, hr, hc))
        work["analysis_secs"] = time.perf_counter() - t0
        STATS["analyses"] += 1
        _cache[key] = work
        if len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    else:
        STATS["cache_hits"] += 1
        _cache.move_to_end(key)
    out = dict(work)
    out["rate"] = r
    out["seconds"] = float(work["factor_flops"]) / r
    return out
