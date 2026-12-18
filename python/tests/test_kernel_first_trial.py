"""``DISCOPT_KERNEL_FIRST_TRIAL`` (GDP plan Phase 1): a node-capped native-kernel
trial before the kernel's seed search.

On kernel-accepted gdplib lowerings the seed search was most of the wall and the
tree certified without it (eight_process big-M 2.35 s -> 0.27 s, same 15-17 nodes).
The trial runs first; a certificate ends the solve, anything else hands over to the
unchanged seeded path, which keeps the trial's point (re-verified) and bound.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import pytest

FLAG = "DISCOPT_KERNEL_FIRST_TRIAL"
NODES = "DISCOPT_KERNEL_FIRST_TRIAL_NODES"

# The flag-OFF certified optimum of ``_model`` (kernel route, 1 node).
OPT = -7.118033983738851


def _model():
    m = dm.Model("kernel_first_trial")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    z = m.binary("z")
    w = m.integer("w", lb=0, ub=3)
    m.subject_to(x + y <= 3 + 2 * z + w)
    m.subject_to(x * y <= 2 + 3 * z)
    m.subject_to(x * x - y + w >= 0.5)
    m.minimize(-x * y - x + 1.5 * z + 0.7 * w)
    return m


@pytest.fixture
def seed_calls(monkeypatch):
    calls = [0]
    orig = S._native_kernel_seed

    def counted(*a, **k):
        calls[0] += 1
        return orig(*a, **k)

    monkeypatch.setattr(S, "_native_kernel_seed", counted)
    for k in S.KERNEL_FIRST_TRIAL_STATS:
        S.KERNEL_FIRST_TRIAL_STATS[k] = 0
    return calls


def _solve(**kw):
    r = _model().solve(time_limit=60, deterministic=True, **kw)
    assert r.algorithm_route and r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    return r


def test_flag_default_off_and_cap(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.delenv(NODES, raising=False)
    assert S._tuning().kernel_first_trial is False
    assert S._kernel_first_trial_nodes() == S._KERNEL_FIRST_TRIAL_NODES
    monkeypatch.setenv(NODES, "0")
    with pytest.raises(ValueError):
        S._kernel_first_trial_nodes()


def test_certifying_trial_skips_the_seed(monkeypatch, seed_calls):
    monkeypatch.setenv(FLAG, "0")
    off = _solve()
    assert off.status == "optimal" and seed_calls[0] == 1
    seed_calls[0] = 0
    monkeypatch.setenv(FLAG, "1")
    on = _solve()
    assert on.status == "optimal"
    assert on.objective == pytest.approx(OPT, abs=1e-6)
    assert seed_calls[0] == 0
    assert S.KERNEL_FIRST_TRIAL_STATS["trials"] == 1
    assert S.KERNEL_FIRST_TRIAL_STATS["final"] == 1
    assert S.KERNEL_FIRST_TRIAL_STATS["handed_over"] == 0


def test_trial_that_does_not_certify_hands_over(monkeypatch, seed_calls):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(NODES, "2")
    r = _solve()
    assert S.KERNEL_FIRST_TRIAL_STATS["handed_over"] == 1
    assert S.KERNEL_FIRST_TRIAL_STATS["final"] == 0
    # The rerun is the unchanged seeded path, so it calls the seed once.
    assert seed_calls[0] == 1
    assert r.status == "optimal"
    assert r.objective == pytest.approx(OPT, abs=1e-6)
    assert r.bound <= OPT + 1e-6
    # The trial's two nodes are counted.
    assert r.node_count >= 3


def test_deterministic_repeat_is_bit_identical(monkeypatch, seed_calls):
    monkeypatch.setenv(FLAG, "1")
    for nodes in ("200", "2"):
        monkeypatch.setenv(NODES, nodes)
        a, b = _solve(), _solve()
        assert (a.status, a.objective, a.bound, a.node_count) == (
            b.status,
            b.objective,
            b.bound,
            b.node_count,
        )
        assert a.x == b.x


def test_caller_node_limit_at_or_below_the_cap_skips_the_trial(monkeypatch, seed_calls):
    """A trial at the caller's own ``max_nodes`` could not report what the unchanged
    path reports for that limit (that path has the seed), so it does not run: the
    trial's ``node_limit`` exit is always its own cap. The solve is the flag-OFF one."""
    monkeypatch.setenv(NODES, "200")
    rows = []
    for flag in ("0", "1"):
        monkeypatch.setenv(FLAG, flag)
        for k in S.KERNEL_FIRST_TRIAL_STATS:
            S.KERNEL_FIRST_TRIAL_STATS[k] = 0
        seed_calls[0] = 0
        r = _solve(max_nodes=200)
        assert S.KERNEL_FIRST_TRIAL_STATS["trials"] == 0
        assert seed_calls[0] == 1
        rows.append((r.status, r.objective, r.bound, r.node_count, r.x))
    assert rows[0] == rows[1]
