"""#2897: a big-M model whose certificate the #1296 tiny-entry gate withdrew.

An entry is noise to the LP layer when it is below 1e-10 of its row's largest one. On a
big-M row the largest one is M, and M also leaves the other columns' boxes about M wide,
so a negligible weight looked able to move its row and the finished search reported no
bound. The driver now probes the binaries for the real box and tightens M over it
(``DISCOPT_MILP_NOISE_PROBE``, Rust ``prepare_entry_probed``).
"""

import itertools
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling import from_mps

RELU_M100 = Path(__file__).parent / "data" / "issue_2897" / "relu_M100.mps"
#: HiGHS's verified optimum (maximize), the issue's reference.
RELU_M100_OPT = 0.6386403505981559
WITHDRAWN = "milp/certificate_withdrawn_unscalable_entry"

#: The gate and the probe are the Python-driven native MILP's (the Rust solver answers a
#: default solve; it certifies the same optima here, measured on the branch).
pytestmark = pytest.mark.usefixtures("python_routes")


@pytest.fixture(autouse=True)
def _rust_engine(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "rust")
    for var in ("DISCOPT_LP_MILP_BACKEND", "DISCOPT_MILP_NOISE_PROBE"):
        monkeypatch.delenv(var, raising=False)


def _relu_net(big_m: float, seed: int, tight: bool) -> dm.Model:
    """``max`` over a two-hidden-layer ReLU net with about a third of its weights in
    1e-9..1e-4, with big-M constants ``big_m`` or (``tight``) each neuron's own bound."""
    rng = np.random.default_rng(seed)
    n = 5
    m = dm.Model("relu")
    prev = m.continuous("x", shape=(2,), lb=-1, ub=1)
    lo, hi = -np.ones(2), np.ones(2)
    for layer in range(2):
        k = len(lo)
        w = rng.normal(size=(n, k))
        w[rng.random((n, k)) < 0.3] *= 10.0 ** rng.uniform(-9, -4)
        b = rng.normal(size=n) * 0.3
        up = np.maximum(np.maximum(w, 0) @ hi + np.minimum(w, 0) @ lo + b, 0) + 1e-6
        down = np.maximum(-(np.maximum(w, 0) @ lo + np.minimum(w, 0) @ hi + b), 0) + 1e-6
        on, off = (up, down) if tight else (np.full(n, big_m), np.full(n, big_m))
        h = m.continuous(f"h{layer}", shape=(n,), lb=0, ub=on)
        z = m.binary(f"z{layer}", shape=(n,))
        for i in range(n):
            pre = dm.sum(float(w[i, j]) * prev[j] for j in range(k)) + float(b[i])
            m.subject_to(h[i] >= pre)
            m.subject_to(h[i] <= pre + float(off[i]) * (1 - z[i]))
            m.subject_to(h[i] <= float(on[i]) * z[i])
        prev, lo, hi = h, np.zeros(n), up
    v = rng.normal(size=n)
    m.maximize(dm.sum(float(v[i]) * prev[i] for i in range(n)))
    return m


def test_issue_model_is_certified():
    r = from_mps(str(RELU_M100)).solve(time_limit=60)
    assert r.algorithm_route.startswith("native-milp")
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(RELU_M100_OPT, abs=1e-6)
    # A maximization: the bound is above the optimum, within the gap tolerance.
    assert RELU_M100_OPT - 1e-9 <= r.bound <= RELU_M100_OPT * (1 + 2e-4)
    assert WITHDRAWN not in r.solver_stats


def test_opt_out_withdraws_and_says_why(monkeypatch):
    monkeypatch.setenv("DISCOPT_MILP_NOISE_PROBE", "0")
    r = from_mps(str(RELU_M100)).solve(time_limit=60)
    assert r.status == "feasible" and r.bound is None and not r.gap_certified
    assert r.solver_stats[WITHDRAWN] == 1.0


@pytest.mark.parametrize("big_m, seed", [(1e2, 3), (1e4, 0), (1e4, 3), (1e6, 2), (1e6, 5)])
def test_withdrawn_big_m_nets_agree_with_the_tight_model(monkeypatch, big_m, seed):
    """Every pair is one the gate withdraws without the probe (asserted, so the test
    cannot pass on a model the change does not reach)."""
    monkeypatch.setenv("DISCOPT_MILP_NOISE_PROBE", "0")
    off = _relu_net(big_m, seed, tight=False).solve(time_limit=60)
    assert off.bound is None and off.solver_stats[WITHDRAWN] == 1.0
    monkeypatch.delenv("DISCOPT_MILP_NOISE_PROBE")
    ref = _relu_net(big_m, seed, tight=True).solve(time_limit=60)
    r = _relu_net(big_m, seed, tight=False).solve(time_limit=60)
    assert ref.status == r.status == "optimal"
    tol = 1e-6 * max(1.0, abs(ref.objective))
    assert r.objective == pytest.approx(ref.objective, abs=1e-4)
    # Maximize: neither bound may be below the other model's point.
    assert r.bound >= ref.objective - tol and ref.bound >= r.objective - tol


#: A five-neuron net with weights near 9e-9, and its optimum on the tight-M model.
NET_W = [
    [8.998242709328118e-09, 1.776491303816993],
    [-2.5532918384570134, -0.13796506137840808],
    [8.661624558321762e-09, 1.1553241199160222e-08],
    [0.6537883844162056, 1.4971178525878377],
    [0.289957591366348, 4.710247119743101e-09],
]
NET_B = [-0.24489441890727212, 0.02439091688821033, 0.08442925095244257]
NET_B += [-0.4796964977614462, -0.5192172568729152]
NET_V = [0.3550784031579345, -0.8621880728268713, 1.2083570546510172]
NET_V += [0.39454619699169213, 0.30718460927779667]
NET_OPT = 1.3052271317981972


@pytest.mark.parametrize("big_m", [1e4, 1e6, 1e8])
def test_a_loose_big_m_bound_does_not_cut_the_optimum(big_m):
    """The stored side ``b + M`` is rounded; read exactly at ``z = 1`` and divided by a
    9e-9 weight, that rounding cut the optimum. The bound was 1.30520 (certified) at
    M = 1e4 and 1.133 at M = 1e8."""
    m = dm.Model("loose")
    x = m.continuous("x", shape=(2,), lb=-1, ub=1)
    h = m.continuous("h", shape=(5,), lb=0, ub=big_m)
    z = m.binary("z", shape=(5,))
    for i in range(5):
        pre = NET_W[i][0] * x[0] + NET_W[i][1] * x[1] + NET_B[i]
        m.subject_to(h[i] >= pre)
        m.subject_to(h[i] <= pre + big_m * (1 - z[i]))
        m.subject_to(h[i] <= big_m * z[i])
    m.maximize(dm.sum(NET_V[i] * h[i] for i in range(5)))
    r = m.solve(time_limit=60)
    assert r.algorithm_route.startswith("native-milp")
    assert r.bound >= NET_OPT - 1e-9, (r.status, r.bound)
    assert r.status == "optimal"
    # Certified to the default 1e-4 relative gap, not to the last digit.
    assert r.objective == pytest.approx(NET_OPT, rel=1e-4)


@pytest.mark.parametrize("big_m", [1e6, 1e8])
def test_a_schedule_that_breaks_a_big_m_row_is_not_returned(monkeypatch, big_m):
    """Nothing here implies a smaller M, so a schedule with two jobs overlapping passes the
    search's relative row tolerance. It was returned at 9.2706 at M = 1e6, below the true
    optimum; its order is now solved exactly, excluded, and the rest searched."""
    from discopt._rust import profile_counters_py

    monkeypatch.setenv("DISCOPT_PROFILE", "1")
    p = [0.9018030830800196, 0.500780087927509, 1.0414961611570424, 1.4200732424754132]
    r0 = [0.0081048320572088, 0.7723315214704045, 3.9634487156368277, 3.14773712730562]
    w = [0.45171526937636985, 0.7547368141093896, 2.3237970004945523e-07, 2.758830876760408]

    def cost(order):
        t = v = 0.0
        for j in order:
            t = max(t, r0[j])
            v, t = v + w[j] * t, t + p[j]
        return v

    best = min(cost(o) for o in itertools.permutations(range(4)))
    m = dm.Model("sched")
    t = m.continuous("t", shape=(4,), lb=0, ub=1e6)
    for i in range(4):
        m.subject_to(t[i] >= r0[i])
        for j in range(i + 1, 4):
            y = m.binary(f"y{i}{j}")
            m.subject_to(t[i] + p[i] <= t[j] + big_m * (1 - y))
            m.subject_to(t[j] + p[j] <= t[i] + big_m * y)
    m.minimize(dm.sum(w[i] * t[i] for i in range(4)))
    r = m.solve(time_limit=60)
    assert r.algorithm_route.startswith("native-milp")
    assert r.status == "optimal"
    assert r.objective == pytest.approx(best, rel=1e-4)
    assert r.bound <= best + 1e-6
    if big_m == 1e6:  # at 1e8 the search's own point is already clean
        assert profile_counters_py()["MilpExitAssignmentsExcluded"] >= 1
    s = r.x["t"]
    for i, j in itertools.combinations(range(4), 2):
        assert s[i] + p[i] <= s[j] + 2e-6 or s[j] + p[j] <= s[i] + 2e-6, (i, j, s)
