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

A node's coefficients too small to matter are left out since 2026-12-24
(``DISCOPT_KERNEL_DROP_TINY_COEFFS``, default ON), a fourth time: on ``8205332`` both arms
certify at -3.30e-7 with 0 retries. Of the ``DISCOPT_KERNEL_*`` flags it is the only one
whose ``=0`` restores the premise (measured 2026-12-28, each alone: ``node_limit`` at
-2.34e-6), so it is pinned off as well.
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
print(json.dumps(dict(status=r.status, bound=r.bound, obj=r.objective,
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
        DISCOPT_KERNEL_UNI_TANGENT_CUTS="0",  # see the module docstring
        DISCOPT_KERNEL_CONVEX_CUT_SPLIT="0",  # likewise
        DISCOPT_KERNEL_PROPAGATION_ROBUST="0",  # likewise
        DISCOPT_KERNEL_DROP_TINY_COEFFS="0",  # likewise
    )
    env.pop("DISCOPT_LU_ENGINE", None)  # the default LU, hfactor
    out = subprocess.run(
        [sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=240
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.slow
@pytest.mark.correctness
def test_weak_warm_dual_bound_is_retried_cold_and_certifies():
    on = _solve("1")
    # The probe fired (CLAUDE.md section 6): the weak node was met and repaired.
    assert on["retry"] >= 1 and on["improved"] >= 1, on
    assert on["status"] == "optimal", on
    assert on["bound"] <= OPT + 1e-6, on
    assert on["obj"] == pytest.approx(OPT, abs=1e-6), on


@pytest.mark.slow
@pytest.mark.correctness  # in the lane that runs the test above, or its premise goes stale unseen
def test_without_the_retry_the_tree_cannot_close():
    """The premise: on Devex + hfactor the defect still reproduces, so the test
    above is exercising it rather than passing vacuously."""
    off = _solve("0")
    assert off["retry"] == 0, off
    assert off["status"] != "optimal", off
    assert off["bound"] <= OPT + 1e-6, off
