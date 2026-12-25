"""#2421: ``DISCOPT_KERNEL_PROBE_HOOK`` -- the root probe runs with the full solve's
pricer and primal hook, and a root incumbent that verifies and meets the root bound
becomes the seed, so the seed search is skipped.

Measured case: ``log(x) <= -709`` over ``x in [0, 1]`` (the adversarial enclosure
test's model). The seed spent its whole 12 s budget there (relaxation point infeasible,
17 multistart NLPs crawling near ``x = 1e-308``) and found nothing, then the kernel
found the optimum at its first node. Default ON since its section-5 panel; ``=0`` opts
out, and this file pins both arms explicitly.
"""

from __future__ import annotations

import math

import discopt.modeling as dm
import discopt.solver as S
import pytest

pytestmark = pytest.mark.smoke


def _log_floor(rhs: float = -709.0):
    m = dm.Model("log_floor")
    x = m.continuous("x", lb=0, ub=1)
    m.subject_to(dm.log(x) <= rhs)
    m.minimize(-x)
    return m


def _seed_calls(monkeypatch) -> list:
    calls: list = []
    real = S._native_kernel_seed

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(S, "_native_kernel_seed", spy)
    return calls


@pytest.mark.usefixtures("no_presolve_apply")
def test_probe_incumbent_replaces_the_seed_search(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_PROBE_HOOK", "1")
    calls = _seed_calls(monkeypatch)
    before = S.KERNEL_SEED_PROBE_STATS["probe_seed"]
    r = _log_floor().solve(time_limit=60)
    assert S.KERNEL_SEED_PROBE_STATS["probe_seed"] == before + 1
    assert calls == [], "the seed search ran although the probe supplied the seed"
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-math.exp(-709.0), rel=1e-6, abs=0)


@pytest.mark.usefixtures("no_presolve_apply")
def test_opt_out_runs_the_seed_search(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_PROBE_HOOK", "0")
    # #2436: the presolved box's upper bound, x = e^-709, is the optimum, so the
    # trivial points would attain the root bound and end the seed search first.
    monkeypatch.setenv("DISCOPT_TRIVIAL_PRIMAL", "0")
    calls = _seed_calls(monkeypatch)
    before = S.KERNEL_SEED_PROBE_STATS["probe_seed"]
    # The seed search is what costs the time; stub it so this arm stays cheap.
    monkeypatch.setattr(
        S, "_native_kernel_seed", lambda *a, **k: (calls.append(1), (None, None))[1]
    )
    r = _log_floor().solve(time_limit=60)
    assert S.KERNEL_SEED_PROBE_STATS["probe_seed"] == before
    assert calls == [1]
    assert r.status == "optimal"
