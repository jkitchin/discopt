"""`DISCOPT_HIGHS_LURKING_REDCOST` (#2452 item 1): HiGHS's lurking root reduced-cost bounds.

Each top-level root round stores the reduced-cost bounds a future cutoff would imply
(`HighsRedcostFixing::addRootRedcost`); every better incumbent then applies the ones its
cutoff reaches to the global domain (`propagateRootRedcost`), at the root rounds and in
the tree. Default OFF, a documented opt-in (`=1`); see its audit row.

bell5 (in-repo, about 2 s) applies stored bounds both at the root and on tree incumbents.
The test checks that the mechanism fired (CLAUDE.md §6), that OFF stores nothing, that both
arms certify the same optimum, and that garbage in the variable is refused. The bounds'
soundness on their own is checked by the Rust unit tests in
`crates/discopt-core/src/bnb/milp_driver/lurking.rs` (brute force over integer values).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

INSTANCE = Path(__file__).parent / "data" / "milp_search_sepa" / "bell5.mps.gz"

_SCRIPT = """
import json, sys
import discopt.modeling as dm
from discopt._rust import profile_counters_py, profile_reset_py
m = dm.from_mps(sys.argv[1])
profile_reset_py()
r = m.solve(time_limit=120.0, gap_tolerance=1e-4)
c = {k: int(v) for k, v in profile_counters_py().items() if "Lurking" in k}
print("@@" + json.dumps({"obj": r.objective, "bound": r.bound,
                         "cert": bool(r.gap_certified), "ctr": c}))
"""


def _solve(value: str | None):
    env = dict(os.environ, DISCOPT_LP_ENGINE="rust", DISCOPT_PROFILE="1")
    env.pop("DISCOPT_HIGHS_LURKING_REDCOST", None)
    if value is not None:
        env["DISCOPT_HIGHS_LURKING_REDCOST"] = value
    return subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(INSTANCE)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _result(out):
    assert out.returncode == 0, out.stderr[-2000:]
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("@@")]
    assert line, out.stdout[-2000:]
    return json.loads(line[-1][2:])


def test_lurking_bounds_fire_and_keep_the_certified_answer():
    on = _result(_solve("1"))
    off = _result(_solve(None))  # the default
    c = on["ctr"]
    # The probe fired: the root stored bounds, and later incumbents applied some.
    assert c.get("HighsLurkingStored", 0) > 0, c
    applied = sum(c.get(k, 0) for k in ("HighsLurkingAppliedRoot",
                                         "HighsLurkingAppliedStart",
                                         "HighsLurkingAppliedTree"))  # fmt: skip
    assert applied > 0, c
    # Default OFF: nothing stored or applied.
    assert not any(off["ctr"].values()), off["ctr"]
    assert on["cert"] and off["cert"], (on, off)
    assert on["obj"] == pytest.approx(off["obj"], rel=1e-6, abs=1e-6)
    for r in (on, off):
        # Minimisation: the bound never exceeds the certified objective.
        assert r["bound"] <= r["obj"] + 1e-6 * max(1.0, abs(r["obj"])), r


def test_lurking_switch_refuses_garbage():
    out = _solve("sometimes")
    assert out.returncode != 0
    assert "DISCOPT_HIGHS_LURKING_REDCOST" in out.stderr
