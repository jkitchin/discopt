"""#2421: ``DISCOPT_KERNEL_SEED_ROOT_PROBE`` -- the kernel's root node runs once before
the seed phase, so the seed can stop when it has closed the gap to the root bound,
and never starts on a root LP that is infeasible.

Measured before the flag: otpop's first seed candidate (0.10 s) was already optimal
and the pure-continuous multistart spent 11.9 s more (kernel route 13.7 s, Python
tree 1.8 s); ex7_3_6's multistart spent 11.4 s on a model with no feasible point
before the kernel's root LP was infeasible in 0.0 s (19.1 s vs 7.0 s).
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest

FLAG = "DISCOPT_KERNEL_SEED_ROOT_PROBE"


def _model():
    m = dm.Model("seed_probe")
    x = m.continuous("x", lb=0, ub=2)
    y = m.continuous("y", lb=0, ub=2)
    m.subject_to(dm.exp(x) + x * y >= 3)
    m.minimize(x * y + x)
    return m


def _seed(monkeypatch, stop_at):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    consumed: list[float] = []

    def candidates(model, lb, ub, n_orig, deadline, **_kw):
        for v in (0.5, 0.2, 0.0):
            consumed.append(v)
            yield np.array([v])

    monkeypatch.setattr(S, "_native_kernel_seed_candidates", candidates)
    out = S._native_kernel_seed(m, np.array([0.0]), np.array([1.0]), 1.0, 0.0, 1, stop_at=stop_at)
    return out, consumed


def test_flag_is_default_on(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert S._kernel_seed_root_probe_enabled()
    monkeypatch.setenv(FLAG, "0")
    assert not S._kernel_seed_root_probe_enabled()


def test_seed_stops_at_the_first_candidate_within_the_gap(monkeypatch):
    S.KERNEL_SEED_PROBE_STATS.clear()
    (obj, _pt), consumed = _seed(monkeypatch, (0.45, lambda inc: 0.1))
    assert consumed == [0.5] and obj == pytest.approx(0.5)
    assert S.KERNEL_SEED_PROBE_STATS["early_stop"] == 1
    # Outside the gap the search continues to the end, as without a probe.
    (obj, _pt), consumed = _seed(monkeypatch, (-1.0, lambda inc: 0.1))
    assert consumed == [0.5, 0.2, 0.0] and obj == pytest.approx(0.0)
    (obj, _pt), consumed = _seed(monkeypatch, None)
    assert consumed == [0.5, 0.2, 0.0] and obj == pytest.approx(0.0)


def test_the_stop_rule_reaches_inside_the_multistart(monkeypatch):
    """The continuous multistart is ONE seed candidate, so the between-candidate stop
    never cut it short: on a 600-column ``sin(sum(x)/100)*y + y`` its first start
    attained the root bound and the other starts ran to the 12 s deadline. The seed
    now hands the rule to the multistart, which ends at the first start meeting it."""
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    seen: list = []

    def candidates(model, lb, ub, n_orig, deadline, stop_when=None, **_kw):
        for v in (0.5, 0.2, 0.0):  # the multistart's improving starts
            seen.append(v)
            if stop_when is not None and stop_when(np.array([v])):
                break
        yield np.array([seen[-1]])

    monkeypatch.setattr(S, "_native_kernel_seed_candidates", candidates)
    args = (m, np.array([0.0]), np.array([1.0]), 1.0, 0.0, 1)
    obj, _pt = S._native_kernel_seed(*args, stop_at=(0.15, lambda inc: 0.1))
    assert seen == [0.5, 0.2] and obj == pytest.approx(0.2)
    seen.clear()
    obj, _pt = S._native_kernel_seed(*args, stop_at=None)
    assert seen == [0.5, 0.2, 0.0] and obj == pytest.approx(0.0)


def test_multistart_ends_when_stop_when_accepts():
    from discopt._relax.primal_heuristics import continuous_multistart
    from discopt.solvers import NLPResult, SolveStatus

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize((x - 0.3) ** 2)
    calls: list = []

    def backend(ev, x0, options=None):
        calls.append(1)
        xs = np.array([0.3 + 0.1 / len(calls)])  # improves on every start
        return NLPResult(
            status=SolveStatus.OPTIMAL, x=xs, objective=float(ev.evaluate_objective(xs))
        )

    out = continuous_multistart(m, n_starts=8, backend=backend, stop_when=lambda xb: True)
    assert out is not None and len(calls) == 1
    calls.clear()
    out = continuous_multistart(m, n_starts=8, backend=backend)
    assert out is not None and len(calls) == 8


def test_an_infeasible_root_skips_the_seed_and_hands_off(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    base = _model().solve(time_limit=30)
    assert base.algorithm_route.startswith("native-spatial"), base.algorithm_route
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(
        S, "_kernel_root_probe", lambda spec, dl, hooks=None: {"status": "infeasible"}
    )

    def no_seed(*_a, **_k):
        raise AssertionError("the seed ran after an infeasible root")

    monkeypatch.setattr(S, "_native_kernel_seed", no_seed)
    S.KERNEL_SEED_PROBE_STATS.clear()
    r = _model().solve(time_limit=30)
    assert S.KERNEL_SEED_PROBE_STATS["root_infeasible"] == 1
    # The Python tree decides the model, as it did after an infeasible kernel exit.
    assert r.algorithm_route.startswith("spatial-bb"), r.algorithm_route
    assert r.status == "optimal" and r.objective == pytest.approx(base.objective, abs=1e-6)


def test_the_probe_fires_and_the_answer_is_unchanged(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    base = _model().solve(time_limit=30)
    monkeypatch.setenv(FLAG, "1")
    S.KERNEL_SEED_PROBE_STATS.clear()
    r = _model().solve(time_limit=30)
    assert S.KERNEL_SEED_PROBE_STATS["probed"] == 1
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal" and r.objective == pytest.approx(base.objective, abs=1e-6)
