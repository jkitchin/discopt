"""``ModelRepr.shrink`` and the presolve-apply route on top of it (#2892).

The pass runs bound propagation, implied and parallel rows, substitution and integer
probing to a fixed point (``crates/discopt-core/src/presolve/shrink.rs``, whose unit
tests compare feasible sets exactly). These tests cover the Python side: what the
binding returns, and that the route's answer is the original model's.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._rust import model_to_repr
from discopt.modeling import _presolve_apply as PA
from discopt.validation.feasibility import verify_point

PREFIX = "[presolve-apply"


def _repr(m):
    return model_to_repr(m, getattr(m, "_builder", None))


def _flow_model():
    """A two-direction pipe: ``fwd`` and ``bwd`` exclude each other only through the
    status rows, and ``on`` ties them to a compressor binary, so no single row is an
    equality of two columns."""
    m = dm.Model("pipe")
    fwd, bwd, on, off = (m.binary(k) for k in ("fwd", "bwd", "on", "off"))
    q = m.continuous("q", lb=-10.0, ub=10.0)
    p = [m.continuous(f"p{i}", lb=1.0, ub=8.0) for i in range(2)]
    slack = m.binary("slack")
    m.subject_to(fwd + bwd + slack <= 1)
    m.subject_to(fwd + bwd - slack >= 1)  # slack = 0, then bwd = 1 - fwd
    m.subject_to(on <= fwd)
    m.subject_to(on >= fwd)  # on = fwd
    m.subject_to(on + off == 1)
    m.subject_to(q <= 10.0 * fwd)
    m.subject_to(q >= -10.0 * bwd)
    m.subject_to(q + p[0] + p[1] <= 100.0)  # implied by the box
    m.subject_to(p[0] ** 2 - p[1] ** 2 == 3.0 * q)
    m.minimize((q - 2.0) ** 2 + dm.exp(0.1 * p[0]) + 0.5 * on + 0.25 * off)
    return m


def test_shrink_goes_beyond_the_substitution_pass():
    rep = _repr(_flow_model())
    _, old = rep.substitute(8)
    reduced, chain, stats = rep.shrink()
    assert chain.variables_eliminated > old.variables_eliminated
    # slack is fixed and fwd, bwd, on, off are one binary.
    assert chain.variables_eliminated == 4
    assert reduced.n_constraints < rep.n_constraints
    assert stats["rows_implied"] >= 1 and stats["equalities_merged"] >= 1
    assert not stats["infeasible"]


def test_probe_false_skips_the_probing():
    _, _, stats = _repr(_flow_model()).shrink(probe=False)
    assert stats["probed"] == 0 and stats["rounds"] >= 1


def test_no_time_leaves_the_model_alone():
    rep = _repr(_flow_model())
    reduced, chain, stats = rep.shrink(time_limit=0.0)
    assert chain.variables_eliminated == 0 and stats["rounds"] == 0
    assert reduced.n_constraints == rep.n_constraints


def test_a_refuted_model_is_solved_as_written(monkeypatch):
    monkeypatch.setenv(PA.FLAG, "1")
    m = dm.Model("refuted")
    a, b = m.binary("a"), m.binary("b")
    x = m.continuous("x", lb=0.0, ub=1.0)
    m.subject_to(a + b >= 1.5)
    m.subject_to(a + b + x <= 1.8)
    m.minimize(dm.exp(x) + a)
    assert _repr(m).shrink()[2]["infeasible"]
    r = m.solve(time_limit=30)
    assert r.status == "infeasible"
    assert not str(r.algorithm_route or "").startswith(PREFIX)


def _random_model(seed: int):
    """Small convex-objective MINLPs with the structure the pass looks for: status
    binaries tied by inequalities, linear definitions, and one bilinear row."""
    rng = np.random.default_rng(seed)
    m = dm.Model(f"rnd{seed}")
    b = [m.binary(f"b{i}") for i in range(4)]
    x = [m.continuous(f"x{i}", lb=-4.0, ub=4.0) for i in range(4)]
    i, j, k = rng.permutation(4)[:3]
    m.subject_to(b[i] <= b[j])
    if rng.random() < 0.6:
        m.subject_to(b[j] <= b[i])
    m.subject_to(b[j] + b[k] <= 1)
    if rng.random() < 0.7:
        m.subject_to(b[j] + b[k] >= 1)
    c = rng.choice([-2.0, -1.0, 0.5, 1.0, 2.0], size=3)
    m.subject_to(x[0] - c[0] * x[1] == round(float(rng.uniform(-1, 1)), 2))
    m.subject_to(x[2] - c[1] * b[i] - c[2] * b[k] == 0.25)
    m.subject_to(x[1] <= 3.0 * b[j] + 1.0)
    m.subject_to(x[1] * x[3] <= round(float(rng.uniform(0.0, 3.0)), 2))
    t = np.round(rng.uniform(-3, 3, size=4), 2)
    obj = sum((x[n] - float(t[n])) ** 2 for n in (1, 3)) + dm.exp(0.2 * x[3])
    m.minimize(obj + 0.3 * x[0] - 0.7 * x[2] + sum(float(t[n]) * b[n] for n in range(4)))
    return m


def test_route_matches_the_plain_solve_on_random_models(monkeypatch):
    fired = compared = 0
    for seed in range(10):
        monkeypatch.setenv(PA.FLAG, "0")
        off = _random_model(seed).solve(time_limit=30)
        monkeypatch.setenv(PA.FLAG, "1")
        m = _random_model(seed)
        on = m.solve(time_limit=30)
        assert on.status == off.status, seed
        fired += str(on.algorithm_route or "").startswith(PREFIX)
        if off.status != "optimal":
            continue
        compared += 1
        assert on.objective == pytest.approx(off.objective, rel=2e-4, abs=1e-5), seed
        flat = np.concatenate([np.ravel(np.asarray(on.x[v.name])) for v in m._variables])
        assert verify_point(m, flat).ok, seed
        assert on.bound <= off.objective + 1e-4 * max(1.0, abs(off.objective)), seed
    assert fired >= 8 and compared >= 8, (fired, compared)
