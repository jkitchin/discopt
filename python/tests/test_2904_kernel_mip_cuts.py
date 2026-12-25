"""#2904: c-MIR cuts at the root of the native spatial kernel.

The kernel's node LP read no integrality. Validity of the cuts is checked in Rust
(``bnb/kernel_mip_cuts.rs``, every cut against sampled true points of its box); these
check the solve.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest

FLAG = "DISCOPT_KERNEL_MIP_CUTS"


def _fixed_charge(seed: int, n: int = 8):
    """Fixed-charge supply with a blended (bilinear) quality limit: the LP opens a
    fraction ``x_i / u_i`` of every unit, which the rounding cuts exclude."""
    rng = np.random.default_rng(seed)
    m = dm.Model(f"fixed_charge_{seed}")
    x = [m.continuous(f"x{i}", lb=0.0, ub=20.0) for i in range(n)]
    y = [m.binary(f"y{i}") for i in range(n)]
    q = m.continuous("q", lb=1.0, ub=3.0)
    for i in range(n):
        m.subject_to(x[i] <= float(rng.uniform(12, 20)) * y[i])
    for t in range(3):
        served = [i for i in range(n) if (i + t) % 3 != 0]
        m.subject_to(sum(x[i] for i in served) >= float(rng.uniform(6, 11)))
    total = sum(x)
    grade = [float(g) for g in rng.uniform(0.5, 3.5, n)]
    m.subject_to(sum(grade[i] * x[i] for i in range(n)) <= q * total)
    m.minimize(
        sum(
            float(rng.uniform(20, 60)) * y[i] + float(rng.uniform(0.2, 1.0)) * x[i]
            for i in range(n)
        )
        + 4.0 * q
    )
    return m


def _solve(monkeypatch, on: str, model, **kw):
    monkeypatch.setenv(FLAG, on)
    r = model.solve(time_limit=60, **kw)
    assert "native-spatial" in (r.algorithm_route or ""), r.algorithm_route
    return r


def test_the_cuts_are_opt_in(monkeypatch):
    """Off unless asked for: cecil_13 ends with a looser bound with them (#2911)."""
    monkeypatch.delenv(FLAG, raising=False)
    r = _fixed_charge(1).solve(time_limit=60)
    assert "native-spatial" in (r.algorithm_route or ""), r.algorithm_route
    assert r.solver_stats["tree/mip_cuts_kept"] == 0


@pytest.mark.parametrize("seed", [0, 1, 3])
def test_cuts_raise_the_root_and_keep_the_optimum(monkeypatch, seed):
    off = _solve(monkeypatch, "0", _fixed_charge(seed))
    on = _solve(monkeypatch, "1", _fixed_charge(seed))
    assert off.solver_stats["tree/mip_cuts_kept"] == 0
    assert on.solver_stats["tree/mip_cuts_kept"] > 0
    assert off.status == on.status == "optimal"
    assert on.objective == pytest.approx(off.objective, rel=1e-4)
    assert on.bound <= on.objective + 1e-6 * abs(on.objective)
    # At least the share of the root gap the loop needs to keep its cuts.
    assert on.root_bound - off.root_bound >= 0.15 * (off.objective - off.root_bound)


def test_a_model_without_integers_is_untouched(monkeypatch):
    def solve(on):
        m = dm.Model("continuous")
        x = m.continuous("x", lb=-2.0, ub=3.0)
        y = m.continuous("y", lb=-1.0, ub=2.0)
        m.subject_to(x * y >= -1.5)
        m.subject_to(x + y <= 3.0)
        m.minimize(x * y + x - 0.5 * y)
        return _solve(monkeypatch, on, m)

    off, on = solve("0"), solve("1")
    assert on.solver_stats["tree/mip_cuts_kept"] == 0
    assert (on.node_count, on.objective, on.bound) == (off.node_count, off.objective, off.bound)


def test_deterministic_solves_repeat(monkeypatch):
    """The loop's time share is off under ``deterministic=True``; only the pivot budget is left."""
    a, b = (_solve(monkeypatch, "1", _fixed_charge(1), deterministic=True) for _ in range(2))
    assert a.solver_stats["tree/mip_cuts_kept"] > 0
    assert (a.node_count, a.objective, a.bound) == (b.node_count, b.objective, b.bound)
