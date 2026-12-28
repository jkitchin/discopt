"""``DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE``: the #2236 dual clean-up on the warm primal entry.

The #2236 clean-up (``DISCOPT_LP_PRIMAL_DUAL_CLEANUP``, default ON) re-optimizes a
primal solve that the final audit refused on a bounds excursion with the dual simplex
from the refused basis, and keeps the answer only when it is ``Optimal``, its point
passes the audit and its value is certified. It ran only behind the cold
``solve_lp_cols``. ``DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE`` (default ON since its §5 panel,
2026-12-01; ``=0`` opts out) runs it after the
dense (``solve_lp_scaled``) and warm (``solve_lp_cols_warm``) entries too.

Measured (census, in-repo corpus + MIPLIB population, 8 s, feral): the warm entry is
180 of 580 bounds refusals; with the flag the clean-up rescued 117 solves instead of
51. ``ex14_1_7`` (MINLPLib optimum 0) is the probe here: under a 5-node deterministic
budget its warm entry refuses about 20 times, and the clean-up rescues 4 of them
without the flag and 15 with it. Those refusals come from the kernel's
incumbent-cutoff OBBT, which #2649 skips when the seed already closes the gap, as it
does here (0 warm refusals in both arms, #2787), so the probe keeps that pass running
with ``DISCOPT_KERNEL_CUTOFF_OBBT_GAP_GATE=0``: measured 2026-12-22, 14 refusals and 1
rescue without the flag, 11 and 10 with it. The flag is read once per process, so each arm runs in
a subprocess; the profiler counters prove the warm entry refused (CLAUDE.md section 6).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(__file__)
NL = os.path.join(HERE, "data", "minlplib_nl", "ex14_1_7.nl")
#: MINLPLib optimum of ex14_1_7.
OPT = 0.0

_PROBE = r"""
import json
import discopt.modeling as dm
from discopt import _rust
_rust.profile_reset_py()
m = dm.from_nl({nl!r})
r = m.solve(time_limit=120, max_nodes=5, deterministic=True)
c = dict(_rust.profile_counters_py())
print("RESULT " + json.dumps({{
    "status": r.status,
    "objective": r.objective,
    "bound": r.bound,
    "warm_refusals": int(c["LpAuditBoundsFailColsWarm"]),
    "attempts": int(c["PrimalDualCleanupAttempts"]),
    "rescues": int(c["PrimalDualCleanupRescues"]),
}}))
"""


def _run(flag: str) -> dict:
    env = dict(os.environ)
    env.update(
        DISCOPT_LP_ENGINE="rust",
        DISCOPT_PROFILE="1",
        DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE=flag,
        DISCOPT_KERNEL_CUTOFF_OBBT_GAP_GATE="0",  # see the module docstring
    )
    env.pop("DISCOPT_LP_PRIMAL_DUAL_CLEANUP", None)
    cp = subprocess.run(
        [sys.executable, "-c", _PROBE.format(nl=NL)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    lines = [ln for ln in cp.stdout.splitlines() if ln.startswith("RESULT ")]
    assert cp.returncode == 0 and lines, cp.stderr[-2000:]
    return json.loads(lines[-1][len("RESULT ") :])


def _sound(out: dict) -> None:
    tol = 1e-6 * max(1.0, abs(OPT))
    assert out["bound"] is not None and out["bound"] <= OPT + tol, out
    if out["status"] == "optimal":
        assert abs(out["objective"] - OPT) <= 1e-4, out


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.xfail(
    strict=True,
    reason="the probe lost its instrument with the route removal: ex14_1_7's warm-entry "
    "refusals came from the native kernel's cutoff OBBT, and measured 2026-12-27 neither "
    "the Rust solver nor the Python tree refuses there (0 refusals in both arms); the "
    "probe needs an instance whose warm entry refuses on a route that remains",
)
def test_wide_clean_up_rescues_warm_entry_refusals():
    off = _run("0")
    on = _run("1")
    # The probe fired: the warm primal entry refused on a bound in both arms.
    assert off["warm_refusals"] >= 1 and on["warm_refusals"] >= 1, (off, on)
    # The flag adds clean-up attempts and rescues on that entry.
    assert on["attempts"] > off["attempts"], (off, on)
    assert on["rescues"] > off["rescues"], (off, on)
    # Neither arm reports a bound above the optimum or a wrong optimal value.
    _sound(off)
    _sound(on)


def test_unrecognized_flag_value_is_refused():
    # The flag is read by the LPs of the Rust solver's incumbent-cutoff OBBT; since #2649
    # that pass is skipped when the seed already closes the gap, as it does here, so
    # keep it running to reach the read. The solve is the default one (deterministic=
    # steps the Rust solver aside), whose engine panics on the value; Model.solve then
    # says so and goes on with the Python routes, so the process itself ends well.
    env = dict(
        os.environ,
        DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE="maybe",
        DISCOPT_LP_ENGINE="rust",
        DISCOPT_KERNEL_CUTOFF_OBBT_GAP_GATE="0",
    )
    probe = (
        "import discopt.modeling as dm\n"
        f"m = dm.from_nl({NL!r})\n"
        "m.solve(time_limit=30, max_nodes=1)\n"
    )
    cp = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env, timeout=300
    )
    assert 'DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE="maybe" is not a recognized value' in cp.stderr
    assert "the Rust solver panicked" in cp.stderr
