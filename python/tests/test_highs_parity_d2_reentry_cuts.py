"""highs-parity D2: the #698 re-entry run of the Rust MILP engine and the root cut budget.

``_solve_milp_simplex`` calls the Rust driver twice. Run 1 gets the graduated root cut
budget (``_milp_root_cut_budget``: 500 cuts over 50 rounds, 1,500 over 150 under the
default ``DISCOPT_MILP_ROOT_CMIR=highs`` root). Run 2 rebuilds the tree from
the root, but it was called without it, so it separated with the binding's single
16-cut pass. ``DISCOPT_MILP_REENTRY_CUTS=1`` passes the budget to run 2 as well. The
flag is default-OFF until its §5 panel passes, so the OFF arm must keep the legacy call.

The first call's status is forced to ``feasible`` so the re-entry fires
deterministically (the method of the removed ``test_1323_abs_gap_routes``).
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.solver import _milp_root_cut_budget, solve_model


def _knapsackish(n=12, seed=7):
    """A small correlated knapsack: integral, solvable, and MILP-routed."""
    rng = np.random.default_rng(seed)
    m = dm.Model("i1323_milp")
    y = m.binary("y", shape=(n,))
    w = rng.integers(3, 40, size=n).astype(float)
    p = w + 5.0
    m.subject_to(dm.sum(w[i] * y[i] for i in range(n)) <= float(w.sum()) * 0.5)
    m.maximize(dm.sum(p[i] * y[i] for i in range(n)))
    return m


def _bb_calls(monkeypatch, flag: str | None) -> list[dict]:
    import discopt._rust as _rust

    if flag is None:
        monkeypatch.delenv("DISCOPT_MILP_REENTRY_CUTS", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_MILP_REENTRY_CUTS", flag)
    monkeypatch.delenv("DISCOPT_MILP_ROOT_CUTS", raising=False)
    real = _rust.solve_milp_csc_py
    calls: list[dict] = []

    def recording(*args, **kwargs):
        calls.append(dict(kwargs))
        out = real(*args, **kwargs)
        if len([c for c in calls if "initial_incumbent" in c]) == 1 and out[0] == "optimal":
            return ("feasible", out[1], out[2], -np.inf, out[4], out[5])
        return out

    monkeypatch.setattr(_rust, "solve_milp_csc_py", recording)
    solve_model(_knapsackish(), nlp_solver="simplex", time_limit=20.0, verify_incumbent=False)
    bb = [c for c in calls if "initial_incumbent" in c]
    assert len(bb) >= 2, f"the re-entry never fired; recorded {len(calls)} driver calls"
    return bb


@pytest.mark.smoke
def test_reentry_gets_the_root_cut_budget_when_flagged(monkeypatch):
    run1, run2 = _bb_calls(monkeypatch, "1")[:2]
    budget = _milp_root_cut_budget(20.0)
    assert budget is not None
    assert run1.get("root_cuts") == budget["root_cuts"]
    assert run1.get("cut_rounds") == budget["cut_rounds"]
    assert run2.get("root_cuts") == budget["root_cuts"], f"run 2 got {run2.get('root_cuts')!r}"
    assert run2.get("cut_rounds") == budget["cut_rounds"] and run2.get("cut_select") is True
    assert run2.get("root_cut_time_s", 0.0) >= 0.5


@pytest.mark.smoke
def test_reentry_keeps_the_legacy_call_by_default(monkeypatch):
    run1, run2 = _bb_calls(monkeypatch, None)[:2]
    budget = _milp_root_cut_budget(20.0)
    assert budget is not None and run1.get("root_cuts") == budget["root_cuts"]
    assert "root_cuts" not in run2 and "cut_rounds" not in run2
