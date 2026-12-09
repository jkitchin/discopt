"""#2225: a restart whose reduced verdict is declined keeps the caller's deadline.

``data/iis_2225_neos1461051.npz`` is MIPcc27 ``neos-1461051`` (the full model; HiGHS
proves it infeasible in about 4 s, the Rust driver does not within a minute). Its
search restarts (``search_with_restarts``, HiGHS's ``performRestart``), and the
restarted problem's presolve comes back infeasible, a verdict the driver never trusts
and re-decides on the unreduced box. That fallback search was handed the options
clocked at the restart, before the declined reduced search ran, so it got the whole
remaining budget a second time. Measured on this model, Rust engine: a 30 s limit
returned at 49.4 s, a 60 s limit at 80 s. In the IIS entry every probe on such a model
overran its slice by the same amount. The fallback now gets what is left after the
reduced search, as the top level's fallback already did: 30.02 s and 60.03 s.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

DATA = Path(__file__).parent / "data" / "iis_2225_neos1461051.npz"


def _load():
    z = np.load(DATA)
    A = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    return A, z["row_lo"], z["row_hi"], z["col_lb"], z["col_ub"], z["is_int"]


@pytest.mark.slow
def test_restart_fallback_stops_at_the_deadline(monkeypatch):
    """A 30 s limit returns within 30 s plus a small overrun, and the run did restart and
    did decline a reduced verdict (otherwise the test checks nothing)."""
    from discopt import _rust
    from discopt.solvers.milp_handle import MilpHandle

    monkeypatch.setenv("DISCOPT_PROFILE", "1")
    A, rlo, rhi, lb, ub, integ = _load()
    h = MilpHandle(np.zeros(A.shape[1]), A, rlo, rhi, lb, ub, integ)
    limit = 30.0
    t = time.perf_counter()
    r = h.solve(time_limit=limit, presolve=True)
    wall = time.perf_counter() - t
    c = _rust.profile_counters_py()
    # Infeasible model: no feasible verdict may come back.
    assert r.status in ("node_limit", "infeasible"), r
    if r.status == "infeasible":
        pytest.skip(f"decided at {wall:.1f} s before the deadline: nothing to check")
    assert c.get("HighsRestartsTree", 0) + c.get("HighsRestartsRoot", 0) >= 1, c
    assert c.get("MilpPresolveVerifyFallback", 0) >= 1, c
    assert wall < limit + 5.0, f"returned {wall:.1f} s after a {limit} s limit"
