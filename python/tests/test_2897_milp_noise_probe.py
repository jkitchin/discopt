"""#2897: a big-M model whose certificate the #1296 tiny-entry gate withdrew.

An entry is noise to the LP layer when it is below 1e-10 of its row's largest one. On a
big-M row the largest one is M, and M also leaves the other columns' boxes about M wide,
so a negligible weight looked able to move its row and the finished search reported no
bound. The driver now probes the binaries for the real box and tightens M over it
(``DISCOPT_MILP_NOISE_PROBE``, Rust ``prepare_entry_probed``).
"""

from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling import from_mps

RELU_M100 = Path(__file__).parent / "data" / "issue_2897" / "relu_M100.mps"
#: HiGHS's verified optimum (maximize), the issue's reference.
RELU_M100_OPT = 0.6386403505981559
WITHDRAWN = "milp/certificate_withdrawn_unscalable_entry"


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
