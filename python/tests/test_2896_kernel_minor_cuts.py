"""#2896 W4: principal-minor cuts in the native spatial kernel.

``[[1, x_i, x_j], [x_i, x_i^2, x_i x_j], [x_j, x_i x_j, x_j^2]]`` is positive
semidefinite at every feasible point, but the kernel relaxes the three products
separately. The Rust unit tests (``bnb/minor_cuts.rs``) check that every cut holds at
true points; these check the solve.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("no_shor_step")

FLAG = "DISCOPT_KERNEL_MINOR_CUTS"


def _ring(n: int, seed: int):
    """Rectangular power flow in miniature: squares capped and floored on every bus,
    and a product ``x_k x_{k+1}`` that must be large, on a symmetric box."""
    rng = np.random.default_rng(seed)
    m = dm.Model(f"ring{n}_{seed}")
    x = [m.continuous(f"x{k}", lb=-2.0, ub=2.0) for k in range(n)]
    for k in range(n):
        m.subject_to(x[k] * x[(k + 1) % n] >= float(rng.uniform(0.5, 1.0)))
    m.minimize(sum(float(rng.uniform(1.0, 2.0)) * x[k] ** 2 for k in range(n)))
    return m


def _solve(monkeypatch, on: str, **kw):
    monkeypatch.setenv(FLAG, on)
    r = _ring(kw.pop("n", 5), kw.pop("seed", 0)).solve(time_limit=60, **kw)
    assert "native-spatial" in (r.algorithm_route or ""), r.algorithm_route
    return r


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cuts_raise_the_root_and_keep_the_optimum(monkeypatch, seed):
    off = _solve(monkeypatch, "0", seed=seed)
    on = _solve(monkeypatch, "1", seed=seed)
    assert off.solver_stats["tree/minor_cuts_kept"] == 0
    assert on.solver_stats["tree/minor_cuts_kept"] > 0
    assert off.status == on.status == "optimal"
    assert on.objective == pytest.approx(off.objective, rel=1e-4)
    assert on.bound <= on.objective + 1e-6
    assert on.root_bound >= off.root_bound - 1e-6 * abs(off.root_bound)
    assert on.root_bound > off.root_bound + 0.05 * abs(on.objective)
    assert on.node_count <= off.node_count


def test_a_model_without_the_structure_is_untouched(monkeypatch):
    """No product has both squares, so the flag must not change the search."""

    def solve(on):
        monkeypatch.setenv(FLAG, on)
        m = dm.Model("nosquares")
        x = m.continuous("x", lb=-2.0, ub=3.0)
        y = m.continuous("y", lb=-1.0, ub=2.0)
        m.subject_to(x * y >= -1.5)
        m.subject_to(x + y <= 3.0)
        m.minimize(x * y + x - 0.5 * y)
        return m.solve(time_limit=60)

    off, on = solve("0"), solve("1")
    assert "native-spatial" in (on.algorithm_route or "")
    assert on.solver_stats["tree/minor_cuts_kept"] == 0
    assert (on.node_count, on.objective, on.bound) == (off.node_count, off.objective, off.bound)
