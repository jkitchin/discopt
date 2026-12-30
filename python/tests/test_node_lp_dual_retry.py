"""#2406 follow-up: ``DISCOPT_NODE_LP_DUAL_RETRY`` on a full spatial solve.

On the default ``hfactor`` LU, a warm-started spatial node of ``power_nlp`` on the box
``x in [0, 3e-9]`` inherits a basis of condition ~9e17 and ends optimal with duals
~3.3e8, so its Neumaier-Shcherbina bound trails the LP optimum by 2.3e-6 and the tree
cannot close its 1e-6 gap. The retry re-solves such a node cold and keeps the higher
certified bound.

The DSE pricing default (#2413) happens not to reach that vertex on this model, so
the test pins Devex (``DISCOPT_LP_DUAL_DSE=0``), where it does: measured 2026-12-02,
retry off ends ``node_limit`` at 2000 nodes with bound -2.34e-6; retry on certifies
in 57 nodes with 1 retry that improved the bound. The flags are read once per
process, so each arm runs in a subprocess.

The univariate tangent cuts of #2629 (``DISCOPT_KERNEL_UNI_TANGENT_CUTS``, default ON)
tighten ``x**3 - 2x**2 + x`` enough that the tree no longer visits that box: measured
2026-12-18 on ``ab2ef5de7``, retry off and retry on both certify ``optimal`` with 0
retries, so neither test below could reach the defect. Both arms therefore pin the
cuts off, which restores the measured premise; the retry is still the default and
still guards any node that inherits such a basis.

The per-block convex cuts of #2651 (``DISCOPT_KERNEL_CONVEX_CUT_SPLIT``, default ON) did
the same (#2787): with them both arms certify with 0 retries. Pinned off as well,
measured 2026-12-22: retry off ends ``node_limit`` at -2.34e-6, retry on certifies with
1 retry that improved the bound.

The robust kernel propagation of 2026-12 (``DISCOPT_KERNEL_PROPAGATION_ROBUST``, default
ON) did it a third time: on ``6979d52b0`` retry off certifies ``optimal`` at bound
-3.30e-7 with 0 retries. Of the ten kernel and LP flags added since 2026-12-21, it is the
only one whose ``=0`` restores the premise (measured 2026-12-23: ``node_limit`` at
-2.34e-6), so it is pinned off too.

Since #2968 ``Model.solve`` sends this model to the Rust solver (``rust-spatial``), whose
tree does not reach the defective box: measured 2026-12-30 on ``01b992112``, retry on and
retry off both certify ``optimal`` in 27 nodes at bound -7.53e-7 with 0 retries, with or
without the four kernel pins above, and no Python route runs the native kernel any more.
What the tests protected, a certified optimum with a sound bound on this model under the
retry's setting, is asserted on that route; the cold re-solve itself is no longer
exercised end to end (``spatial_kernel.rs``, ``node_lp_dual_retry_enabled``). The probe
that fires it is the Rust unit test ``bnb::spatial_kernel::tests::
weak_warm_dual_bound_is_recovered_by_the_cold_retry``: on this model's captured node LP
(``testdata/power_nlp_tiny_box_warm_lp.json``) it asserts the warm bound's shortfall, that
``retry_weak_dual_cold`` runs one cold solve, and that its bound is within 1e-9 of HiGHS's.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

CHILD = r"""
import json, os
import discopt._rust as rust
import discopt.modeling as dm
m = dm.Model("power_nlp")
x = m.continuous("x", lb=0, ub=3)
y = m.continuous("y", lb=-2, ub=2)
m.minimize(x**3 - 2 * x**2 + x + y**2)
rust.profile_reset_py()
r = m.solve(max_nodes=2000)
c = dict(rust.profile_counters_py())
print(json.dumps(dict(route=r.algorithm_route, status=r.status, bound=r.bound, obj=r.objective,
                      retry=c["NodeLpDualRetry"], improved=c["NodeLpDualRetryImproved"])))
"""

# x^3 - 2x^2 + x has minimum 0 at x = 0 and x = 1; with y = 0 the optimum is 0.
OPT = 0.0


def _solve(retry: str) -> dict:
    env = dict(os.environ)
    env.update(
        DISCOPT_NODE_LP_DUAL_RETRY=retry,
        DISCOPT_LP_DUAL_DSE="0",
        DISCOPT_PROFILE="1",
    )
    env.pop("DISCOPT_LU_ENGINE", None)  # the default LU, hfactor
    out = subprocess.run(
        [sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=240
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.parametrize("retry", ["1", "0"], ids=["retry_on", "retry_off"])
def test_power_nlp_certifies_soundly_with_the_retry_on_or_off(retry):
    r = _solve(retry)
    assert r["route"].startswith("rust-spatial"), r
    assert r["status"] == "optimal", r
    assert r["bound"] <= OPT + 1e-6, r
    assert r["obj"] == pytest.approx(OPT, abs=1e-6), r
    assert r["bound"] <= r["obj"] + 1e-9, r
