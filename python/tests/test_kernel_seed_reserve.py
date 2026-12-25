"""The native kernel's pre-search phases must leave the #933 root-bound reserve intact.

``_try_native_spatial_kernel`` withholds a slice of the budget (``rr_reserve_s``) so a
kernel that exits bound-less can still run the rigorous root-relaxation fallback. Its
seed heuristic and cutoff OBBT ran to the OUTER deadline, though, so a seed that took
the whole budget left ``remaining = 0``: the kernel ran 0 nodes and the fallback had
no time, giving ``bound=None`` where the Python tree reports its root bound. Measured
on ``kall_circles_c8a`` at ``time_limit=1`` (and on CI at ``time_limit=8``, where the
seed's multistart is ~3x slower): ``nodes=0, bound=None``; with the setup deadline,
16 nodes and bound ``-1e-12``.

The test makes the seed spend exactly the deadline it is handed, so the outcome does
not depend on machine speed.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import discopt
import discopt.modeling as dm
import discopt.solver as S
import pytest


def _spread():
    m = dm.Model("spread")
    x = [m.continuous(f"x{i}", lb=0.0, ub=1.0) for i in range(3)]
    d = m.continuous("d", lb=0.0, ub=1.0)
    for i in range(3):
        for j in range(i + 1, 3):
            m.subject_to((x[i] - x[j]) ** 2 >= d)
    m.maximize(d)
    return m


def test_loaded_code_is_this_tree():
    assert os.path.realpath(discopt.__file__).startswith(
        os.path.realpath(Path(__file__).parents[1] / "discopt")
    )


@pytest.mark.smoke
@pytest.mark.usefixtures("other_routes")
def test_a_seed_that_spends_its_budget_leaves_the_bound_reserve(monkeypatch):
    seen: list[float] = []
    real_seed = S._native_kernel_seed

    def slow_seed(model, lb, ub, sign, off, n_orig, outer_deadline=None, source=None, **kw):
        seen.append(float(outer_deadline))
        while time.perf_counter() < outer_deadline:
            time.sleep(0.01)
        return real_seed(model, lb, ub, sign, off, n_orig, outer_deadline, source=source, **kw)

    monkeypatch.setattr(S, "_native_kernel_seed", slow_seed)
    t0 = time.perf_counter()
    # The 3 s budget is what the test is about: the reserve is min(3, 0.3 * 3) = 0.9 s.
    r = _spread().solve(time_limit=3.0)
    # The probe fired (CLAUDE.md section 6): the kernel route ran the patched seed.
    assert seen, "the native kernel seed never ran"
    assert (r.algorithm_route or "").startswith("native-spatial"), r.algorithm_route
    # The seed's deadline stops short of the outer one by part of the reserve.
    assert seen[0] < t0 + 3.0 - 0.2, seen[0] - t0
    # Maximize: a finite dual bound at or above d* = 0.25.
    assert r.bound is not None, (r.status, r.node_count)
    assert r.bound >= 0.25 - 1e-6
