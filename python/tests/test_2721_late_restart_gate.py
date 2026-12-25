"""#2721: the LP/NLP-BB lazy master stops restarting where the HiGHS phase would stop it.

``DISCOPT_LP_NLP_BB_LATE_RESTART_GATE``: when the #2470 HiGHS primal phase is not armed
(no ``highspy``, or the phase opted out), the in-house lazy master's #2223 restarts are
allowed until the first check-in after the route has run
``_HIGHS_PRIMAL_PHASE_TRIGGER_SHARE`` of its budget. That is the check-in at which the
armed phase fires and switches restarts off on the default path. Measured with
``highspy`` blocked, ``squfl030-100persp`` and ``batchs121208m`` certified only with this
gate (performance-plan section 189).
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt.modeling.core import Model

GATE = "DISCOPT_LP_NLP_BB_LATE_RESTART_GATE"
PHASE = "DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE"


def _convex_minlp(n: int = 6) -> Model:
    """A convex MINLP whose continuous relaxation is fractional."""
    m = Model("convex_2721")
    x = [m.continuous(f"x{i}", lb=0.0, ub=5.0) for i in range(n)]
    b = [m.binary(f"b{i}") for i in range(n)]
    for i in range(n):
        m.subject_to(x[i] <= 5.0 * b[i])
    m.subject_to(sum(b) <= 3)
    m.subject_to(sum(x) >= 6.0)
    obj = 0
    for i in range(n):
        obj = obj + dm.exp(0.4 * x[i]) + (x[i] - float(i) * 0.5) ** 2 - 6.0 * b[i]
    m.minimize(obj)
    return m


def _route_hooks(monkeypatch, *, gate: str | None, phase: str, share: float | None = None):
    """Solve on the LP/NLP-BB route; return the result, the ``restart_allowed`` hook's
    answer at the first lazy-master call (``None``: no hook), and its answers after each
    of that call's non-final check-ins."""
    import discopt.solvers.milp_simplex as ms
    import discopt.solvers.oa as oa

    if gate is None:
        monkeypatch.delenv(GATE, raising=False)
    else:
        monkeypatch.setenv(GATE, gate)
    monkeypatch.setenv(PHASE, phase)
    if share is not None:
        monkeypatch.setattr(oa, "_HIGHS_PRIMAL_PHASE_TRIGGER_SHARE", share)
    real = ms.solve_milp_with_lazy_cuts
    seen: list[object] = []
    after_checkin: list[bool] = []

    def spy(**kwargs):
        hook = kwargs.get("restart_allowed")
        seen.append(None if hook is None else bool(hook()))
        inner = kwargs.get("terminate_callback")
        if hook is not None and inner is not None and len(seen) == 1:

            def watched(snapshot):
                verdict = inner(snapshot)
                if snapshot.get("context") != "final":
                    after_checkin.append(bool(hook()))
                return verdict

            kwargs["terminate_callback"] = watched
        return real(**kwargs)

    monkeypatch.setattr(ms, "solve_milp_with_lazy_cuts", spy)
    res = _convex_minlp().solve(
        solver="mip-nlp", mip_nlp_method="lp_nlp_bb", milp_solver="simplex", time_limit=60.0
    )
    assert seen, "the in-house lazy master was never called (rule 6)"
    return res, seen, after_checkin


@pytest.fixture
def lazy_tree(monkeypatch):
    """These models' nonlinear part fits the #2895 term block, and the route then goes
    straight to plain MILP rounds. The tests using this are about the lazy tree."""
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_EPIGRAPH", "0")


@pytest.mark.smoke
@pytest.mark.usefixtures("lazy_tree")
def test_gate_off_leaves_restarts_ungated(monkeypatch):
    _res, seen, _after = _route_hooks(monkeypatch, gate="0", phase="0")
    assert seen[0] is None


@pytest.mark.smoke
@pytest.mark.usefixtures("lazy_tree")
def test_gate_stops_restarts_after_the_trigger_share(monkeypatch):
    # A zero share puts the trigger at the route's start: restarts are allowed until
    # the tree's first check-in, and off from it on.
    res, seen, after = _route_hooks(monkeypatch, gate="1", phase="0", share=0.0)
    assert seen[0] is True
    assert after, "the lazy master made no check-in (rule 6)"
    assert not any(after)
    assert res.status == "optimal" and res.gap_certified


@pytest.mark.smoke
@pytest.mark.usefixtures("lazy_tree")
def test_gate_is_on_by_default(monkeypatch):
    # Graduated on its section 5 panel (performance-plan section 189).
    _res, seen, after = _route_hooks(monkeypatch, gate=None, phase="0", share=0.0)
    assert seen[0] is True
    assert after, "the lazy master made no check-in (rule 6)"
    assert not any(after)


@pytest.mark.smoke
@pytest.mark.usefixtures("lazy_tree")
def test_gate_allows_restarts_before_the_trigger_share(monkeypatch):
    res, seen, after = _route_hooks(monkeypatch, gate="1", phase="0", share=1.0)
    assert seen[0] is True
    assert after, "the lazy master made no check-in (rule 6)"
    assert all(after)
    assert res.status == "optimal" and res.gap_certified


@pytest.mark.smoke
def test_gate_is_off_under_deterministic(monkeypatch):
    monkeypatch.setenv("DISCOPT_DETERMINISTIC", "1")
    _res, seen, _after = _route_hooks(monkeypatch, gate="1", phase="0", share=0.0)
    assert seen[0] is None


@pytest.mark.smoke
@pytest.mark.usefixtures("lazy_tree")
def test_armed_phase_keeps_its_own_hook(monkeypatch):
    """With the HiGHS phase armed (the default path) the gate changes nothing: the
    hook is the phase's own, which allows restarts until the phase has run."""
    pytest.importorskip("highspy")
    _res_on, seen_on, _a = _route_hooks(monkeypatch, gate="1", phase="1", share=1.0)
    _res_off, seen_off, _b = _route_hooks(monkeypatch, gate="0", phase="1", share=1.0)
    assert seen_on[0] is True and seen_off[0] is True
    assert _res_on.objective == pytest.approx(_res_off.objective, rel=1e-9)
    assert _res_on.node_count == _res_off.node_count


@pytest.mark.smoke
@pytest.mark.parametrize("raw", ["O", "2", "maybe"])
def test_gate_refuses_an_unrecognized_value(monkeypatch, raw):
    import discopt.solvers.oa as oa

    monkeypatch.setenv(GATE, raw)
    with pytest.raises(ValueError, match="not recognized"):
        oa._lp_nlp_bb_late_restart_gate_enabled()
