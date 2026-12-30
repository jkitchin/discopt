"""#1983: a pooling model that certified at node 1 stopped certifying under #1871's cutoff OBBT.

* **The regression.** #1871 tightens the native kernel's root box by OBBT with the
  seed incumbent's value as an objective cutoff. When the seed is already optimal,
  ``{relaxation, objective <= incumbent}`` is about one point: on the pq pooling
  model below 30 columns ended with widths 1e-17 to 1e-6, the root LP over that box
  was numerically degenerate (HiGHS: infeasible; the kernel's simplex:
  ``Numerical``), every node inherited the slivers, and the solve ran 100,000 nodes
  uncertified where the untightened box certifies at node 1. The cutoff now sits
  one kernel acceptance gap above the incumbent (``_kernel_cutoff_slack``): a
  superset of the old region, so sound, and never collapsed below the precision
  the certificate is decided at.
* **Misreporting.** A bound-less kernel exit whose rigorous root-relaxation
  fallback (#933) met the incumbent was reported ``node_limit`` with ``gap = 0``;
  it is now re-certified ``optimal``, as the Python tree does with the same bound.
  The log line named ``time_limit`` for a node-limit exit.
* **Off-kernel warning.** It fired for a model the kernel never takes (an ``exp``
  rate law), and an explicit ``tuning`` moved a solve off the kernel silently.

#2968 removed the kernel's entry from ``Model.solve`` along with the slack and the
re-certification; the pq model's certificate is now checked on the default route.
"""

from __future__ import annotations

import warnings
from functools import reduce

import discopt.modeling as dm
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _pin_python_route(monkeypatch):
    # #2421: DISCOPT_KERNEL_LINFORM_UNI lets the native kernel take this module's
    # exp/log vehicle models; the assertions here belong to the route they were
    # measured on.
    monkeypatch.setenv("DISCOPT_KERNEL_LINFORM_UNI", "0")


# ── the issue's pq pooling plant (seeded; 17 columns) ────────────────────────


def _lsum(terms):
    terms = list(terms)
    return reduce(lambda a, b: a + b, terms) if terms else 0.0


def _plant(seed=5, nI=5, nL=2, nJ=3, K=2):
    rng = np.random.default_rng(seed)
    qual = np.round(rng.uniform(0.5, 4.5, (nI, K)), 1)
    cost = np.round(18 - 2.0 * qual.mean(1) + rng.uniform(-1, 1, nI), 1)
    crude = "ABCDE"
    inputs = {
        crude[i]: dict(cost=float(cost[i]), qual=[float(v) for v in qual[i]]) for i in range(nI)
    }
    pools = {}
    for p in range(nL):
        feeds = sorted(rng.choice(nI, size=3, replace=False))
        pools[f"P{p + 1}"] = dict(
            feeds=[crude[i] for i in feeds], cap=float(np.round(rng.uniform(80, 160)))
        )
    products = {
        f"X{j + 1}": dict(
            price=float(np.round(rng.uniform(12, 18), 1)),
            demand=float(np.round(rng.uniform(50, 150))),
            qmax=[float(v) for v in np.round(rng.uniform(1.5, 3.0, K), 1)],
        )
        for j in range(nJ)
    }
    bypass = [(crude[i], j) for i in range(nI) for j in products if rng.uniform() < 0.25]
    return dict(
        inputs=inputs,
        pools=pools,
        products=products,
        bypass=bypass,
        pool_out=[(p, j) for p in pools for j in products],
    )


def pq_pooling() -> dm.Model:
    d = _plant()
    m = dm.Model("pool_pq")
    IN, POOLS, PROD = d["inputs"], d["pools"], d["products"]
    K = len(next(iter(IN.values()))["qual"])
    out = {p: [j for (q, j) in d["pool_out"] if q == p] for p in POOLS}
    cap = {p: POOLS[p]["cap"] for p in POOLS}

    def var(name, lo, hi):
        return m.continuous(name, lb=float(lo), ub=float(hi))

    y = {(p, j): var(f"y_{p}{j}", 0, min(cap[p], PROD[j]["demand"])) for (p, j) in d["pool_out"]}
    z = {(i, j): var(f"z_{i}{j}", 0, PROD[j]["demand"]) for (i, j) in d["bypass"]}
    byp_of = {j: [z[i, jj] for (i, jj) in d["bypass"] if jj == j] for j in PROD}
    sell = {j: _lsum([y[p, j] for p in POOLS if j in out[p]] + byp_of[j]) for j in PROD}
    bypassed = {i: [z[i, j] for (ii, j) in d["bypass"] if ii == i] for i in IN}
    q = {(i, p): var(f"q_{i}{p}", 0, 1) for p in POOLS for i in POOLS[p]["feeds"]}
    qy = {(i, p, j): q[i, p] * y[p, j] for p in POOLS for i in POOLS[p]["feeds"] for j in out[p]}
    for p in POOLS:
        m.subject_to(_lsum(q[i, p] for i in POOLS[p]["feeds"]) == 1)
    bought = {
        i: _lsum(
            [qy[i, p, j] for p in POOLS if i in POOLS[p]["feeds"] for j in out[p]] + bypassed[i]
        )
        for i in IN
    }
    for p in POOLS:  # the user's RLT rows (pq form)
        for j in out[p]:
            m.subject_to(_lsum(qy[i, p, j] for i in POOLS[p]["feeds"]) - y[p, j] == 0)
        for i in POOLS[p]["feeds"]:
            m.subject_to(_lsum(qy[i, p, j] for j in out[p]) - cap[p] * q[i, p] <= 0)
    for p in POOLS:
        m.subject_to(_lsum(y[p, j] for j in out[p]) <= cap[p])
    for j in PROD:
        m.subject_to(sell[j] <= PROD[j]["demand"])
        for k in range(K):
            into = [
                IN[i]["qual"][k] * qy[i, p, j]
                for p in POOLS
                if j in out[p]
                for i in POOLS[p]["feeds"]
            ]
            byp = [IN[i]["qual"][k] * z[i, jj] for (i, jj) in d["bypass"] if jj == j]
            m.subject_to(_lsum(into + byp) - PROD[j]["qmax"][k] * sell[j] <= 0)
    revenue = _lsum(PROD[j]["price"] * sell[j] for j in PROD)
    m.maximize(revenue - _lsum(IN[i]["cost"] * bought[i] for i in IN))
    return m


PQ_OPTIMUM = 402.0283839591


def _quiet_solve(m, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.solve(**kw)


# ── the slack itself ────────────────────────────────────────────────────────


# ── the regression ──────────────────────────────────────────────────────────


def _assert_pq_certified(r):
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(PQ_OPTIMUM, rel=1e-8)
    assert r.bound >= r.objective - 1e-6  # maximize: bound is an upper bound


@pytest.mark.slow
@pytest.mark.correctness
def test_pq_pooling_certifies_on_the_default_route(monkeypatch):
    """The issue's model, which certified at node 1 before #1871 and ran 100,000 nodes
    uncertified after it, certifies its optimum on the default route.

    #2968 removed the native kernel's entry from ``Model.solve``, with the cutoff slack
    (``_kernel_cutoff_slack``) and the bound-less kernel-exit re-certification this
    module was written for; the default route is the Rust crate. What the issue
    protected, a sound certificate at the optimum on this model, is asserted there."""
    r = _quiet_solve(pq_pooling(), max_nodes=200, time_limit=120)
    assert str(r.algorithm_route).startswith("rust-"), r.algorithm_route
    _assert_pq_certified(r)


# ── the off-kernel warning ──────────────────────────────────────────────────


def _bilinear():
    m = dm.Model("b")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.minimize(-x * y + x)
    m.subject_to(x + y <= 5)
    return m


def _rate_law():
    # ``atan``: outside the kernel's term families. (The original
    # ``exp(-1000 / T)`` rate law, and #2420's ``T**1.5`` stand-in, are both kernel
    # ``UniTerm``s since the #2421 merge.)
    m = dm.Model("cstr")
    T = m.continuous("T", lb=300, ub=400)
    c = m.continuous("c", lb=0, ub=1)
    m.minimize(c + 0.001 * T)
    m.subject_to(c == 1 - 0.5 * dm.atan(T / 400.0))
    return m


def _kernel_warnings(m, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = m.solve(time_limit=30, **kw)
    return r, [x for x in w if "native spatial branch-and-bound kernel" in str(x.message)]


@pytest.mark.smoke
def test_no_warning_for_a_model_the_kernel_never_takes():
    r, w = _kernel_warnings(_rate_law(), strategy="depth_first")
    assert r.status == "optimal"
    assert w == []
    # The model is outside the kernel's term families: the plain solve does not
    # reach the kernel either, so there was nothing to move.
    r0, w0 = _kernel_warnings(_rate_law())
    assert "native-spatial" not in str(r0.algorithm_route) and w0 == []
