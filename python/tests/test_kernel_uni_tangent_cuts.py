"""``DISCOPT_KERNEL_UNI_TANGENT_CUTS``: tangent cuts of the native spatial kernel's
univariate atoms at the node LP point (``crates/discopt-core/src/bnb/
uni_tangent_cuts.rs``; the Rust unit tests there sample cut validity on boxes).

Here: the flag reaches the kernel (cuts are added only under it), the certified
optimum is unchanged, and the cuts do the work they exist for (fewer nodes).
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt.solver import _kernel_uni_tangent_cut_rounds


def _model() -> Model:
    # -log terms (concave atoms whose loose side the minimisation pushes on),
    # coupled by bilinear terms and binaries, so the kernel's route is taken.
    m = Model("uni_tangent")
    x = m.continuous("x", shape=(3,), lb=0.1, ub=4.0)
    z = m.binary("z", shape=(3,))
    m.minimize(
        sum(-dm.log(x[i]) * (i + 1) for i in range(3))
        + sum(z[i] for i in range(3))
        + 0.2 * sum(x[i] * x[(i + 1) % 3] for i in range(3))
    )
    m.subject_to(x[0] + x[1] + x[2] <= 5.0)
    for i in range(3):
        m.subject_to(x[i] <= 1.0 + 3.0 * z[i])
    return m


def _solve(monkeypatch, flag: str):
    monkeypatch.setenv("DISCOPT_KERNEL_UNI_TANGENT_CUTS", flag)
    r = _model().solve(time_limit=60)
    assert "native-spatial" in str(r.algorithm_route), r.algorithm_route
    assert r.status == "optimal"
    return r


def test_flag_default_on(monkeypatch):
    monkeypatch.delenv("DISCOPT_KERNEL_UNI_TANGENT_CUTS", raising=False)
    assert _kernel_uni_tangent_cut_rounds() == (300, 3)
    monkeypatch.setenv("DISCOPT_KERNEL_UNI_TANGENT_CUTS", "0")
    assert _kernel_uni_tangent_cut_rounds() is None


def test_tangent_cuts_keep_the_optimum_and_cut_nodes(monkeypatch):
    off = _solve(monkeypatch, "0")
    on = _solve(monkeypatch, "1")
    # The tangents are counted apart from the convex forms' cuts.
    assert off.solver_stats["tree/uni_cuts_added"] == 0
    assert on.solver_stats["tree/uni_cuts_added"] > 0
    assert on.solver_stats["tree/uni_cut_rounds"] > 0
    assert on.objective == pytest.approx(off.objective, abs=1e-6, rel=1e-4)
    # Certificate invariant: bound <= incumbent (min sense).
    for r in (off, on):
        assert r.bound <= r.objective + 1e-6 * (1 + abs(r.objective))
    assert on.solver_stats["tree/nodes"] < off.solver_stats["tree/nodes"]


@pytest.mark.usefixtures("other_routes")
def test_root_tangents_run_past_30_rounds_while_they_pay(monkeypatch):
    """#2893 (MINLPLib gilbert): a separable convex objective over many atoms needs more
    than the old flat cap of 30 root rounds; the kernel goes on while the bound rises.
    At a cap of 30 this root stops at 347.30 of 347.64, uncertified."""
    monkeypatch.delenv("DISCOPT_KERNEL_UNI_CUT_ROUNDS_ROOT", raising=False)
    n = 300
    r = np.random.default_rng(0)
    c = r.uniform(-2, 2, n)
    row = r.uniform(0, 1, n)
    m = Model("sphere")
    x = m.continuous("x", shape=(n,), lb=-5, ub=5)
    m.minimize(
        dm.sum([float(abs(c[i]) + 0.2) * dm.exp(x[i]) + float(c[i]) * x[i] for i in range(n)])
    )
    m.subject_to(dm.sum([x[i] ** 2 for i in range(n)]) == float(n))
    m.subject_to(dm.sum([float(row[i]) * x[i] for i in range(n)]) >= 0.3 * n)
    res = m.solve(time_limit=60, max_nodes=1)
    assert "native-spatial" in str(res.algorithm_route), res.algorithm_route
    # It goes past 30 and stops on its own, well short of the 300 cap.
    assert 30 < res.solver_stats["tree/uni_cut_rounds"] < 200
    assert res.gap_certified
    assert res.bound <= res.objective + 1e-6 * (1 + abs(res.objective))
    assert res.bound >= 347.6
