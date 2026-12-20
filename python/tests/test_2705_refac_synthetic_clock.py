"""#2705: refactorize on HiGHS's synthetic clock, not every 48 updates.

``DISCOPT_LP_REFAC_SYNTHETIC_CLOCK`` (default ON since 2026-12-20; ``=0`` opts out) makes
the Rust simplex refactorize when the solve work since the last build reaches the build's
own cost (HiGHS ``HEkk::updateFactor``), after at least 50 updates, instead of after a
fixed 48. The gate is read once per process,
so each arm runs in its own subprocess.

The LP is a dense-ish random one that needs a few hundred dual pivots from the slack start,
so the fixed interval refactorizes several times. On it the clock (measured when this test
was written) refactorizes less often, and the answer is the same vertex value. The test
pins: both arms optimal with the same objective (and HiGHS's), the clock arm attributes its
refactorizations to the clock and none to the interval, the interval arm the reverse, and
the clock arm refactorizes no more often than the interval arm.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

CHILD = r"""
import json
import numpy as np
import scipy.sparse as sp
import discopt._rust as _rust

rng = np.random.default_rng(2705)
m, n = 150, 300
a = sp.random(m, n, density=0.08, random_state=rng, format="csc")
a.data = rng.uniform(0.5, 2.0, a.nnz)
c = -rng.uniform(1.0, 2.0, n)                       # maximize a positive objective
b = np.full(m, 10.0)                                 # A x <= b, 0 <= x <= 5
std = sp.hstack([a, sp.identity(m, format="csc")], format="csc")
std.sort_indices()
c_std = np.concatenate([c, np.zeros(m)])
lb = np.zeros(n + m)
ub = np.concatenate([np.full(n, 5.0), np.full(m, 1e20)])
_rust.profile_reset_py()
status, x, obj, iters, *_ = _rust.solve_lp_warm_csc_py(
    c_std, m, n + m,
    np.ascontiguousarray(std.indptr, dtype=np.int64),
    np.ascontiguousarray(std.indices, dtype=np.int64),
    np.ascontiguousarray(std.data, dtype=np.float64),
    b, lb, ub, None, None, cold_dual=True,
)
ctr = _rust.profile_counters_py()
keys = ["DualPivots", "DualRefactorizations", "DualRefacCap", "DualRefacClock",
        "DualRefacUpdateLimit", "Refactorizations", "RefacCap", "RefacClock"]
out = {"status": status, "obj": float(obj)}
out.update({k: int(ctr.get(k, 0)) for k in keys})
print("@@" + json.dumps(out))
"""


def _run(clock: str | None) -> dict:
    """One arm in a fresh process; ``None`` leaves the variable unset (the default)."""
    env = dict(os.environ, DISCOPT_PROFILE="1")
    env.pop("DISCOPT_LP_REFAC_SYNTHETIC_CLOCK", None)
    if clock is not None:
        env["DISCOPT_LP_REFAC_SYNTHETIC_CLOCK"] = clock
    env.pop("DISCOPT_LP_REFAC_INTERVAL", None)
    p = subprocess.run(
        [sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=240
    )
    assert p.returncode == 0, p.stderr
    line = [x for x in p.stdout.splitlines() if x.startswith("@@")][-1]
    return json.loads(line[2:])


def _highs_obj() -> float:
    import numpy as np
    import scipy.sparse as sp
    from scipy.optimize import linprog

    rng = np.random.default_rng(2705)
    m, n = 150, 300
    a = sp.random(m, n, density=0.08, random_state=rng, format="csc")
    a.data = rng.uniform(0.5, 2.0, a.nnz)
    c = -rng.uniform(1.0, 2.0, n)
    r = linprog(c, A_ub=a, b_ub=np.full(m, 10.0), bounds=(0.0, 5.0), method="highs")
    assert r.status == 0
    return float(r.fun)


def test_the_synthetic_clock_is_read_and_refactorizes_on_cost():
    off = _run("0")
    on = _run("1")
    ref = _highs_obj()
    for arm in (off, on):
        assert arm["status"] == "optimal", arm
        assert arm["obj"] == pytest.approx(ref, rel=1e-9, abs=1e-9), (arm, ref)
    # The LP is big enough that the fixed interval refactorizes (rule 6: the
    # comparison below is not between two zeros).
    assert off["DualPivots"] > 2 * 48, off
    assert off["DualRefacCap"] > 0, off
    # Each arm's refactorizations come from its own rule.
    assert off["DualRefacClock"] == 0 and off["RefacClock"] == 0, off
    assert on["DualRefacCap"] == 0 and on["RefacCap"] == 0, on
    assert on["DualRefacUpdateLimit"] == 0, on
    # Refactorizing on cost needs at least HiGHS's 50 updates per factor, so it never
    # refactorizes more often than every 48.
    on_total = on["DualRefactorizations"] + on["Refactorizations"]
    off_total = off["DualRefactorizations"] + off["Refactorizations"]
    assert on_total <= off_total, (on, off)


def test_the_clock_is_the_default():
    """Graduated 2026-12-20: unset refactorizes on the clock, ``0`` on the interval."""
    default = _run(None)
    off = _run("0")
    assert default["status"] == "optimal" and off["status"] == "optimal"
    assert off["DualRefacCap"] > 0, off  # the comparison is not between two zeros
    assert default["DualRefacClock"] > 0, default
    assert default["DualRefacCap"] == 0 and default["RefacCap"] == 0, default
    assert off["DualRefacClock"] == 0 and off["RefacClock"] == 0, off


def test_an_unknown_value_is_refused():
    env = dict(os.environ, DISCOPT_LP_REFAC_SYNTHETIC_CLOCK="maybe")
    p = subprocess.run(
        [sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=240
    )
    assert p.returncode != 0
    assert "DISCOPT_LP_REFAC_SYNTHETIC_CLOCK" in p.stderr
