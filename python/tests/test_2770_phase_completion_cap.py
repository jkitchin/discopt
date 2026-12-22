"""The heuristics-first phase's per-completion cap and the pump's resume (#2770).

``DISCOPT_HEUR_FIRST_COMPLETION_CAP``: inside the phase every heuristic runs with
``deterministic=True`` under its own deadline, which swaps each sub-NLP's own wall
cap for what is left of the heuristic (#2120). The LP pump then spent its whole
share on the first assignment it could not complete. These tests pin:

* :func:`solver_tuning.phase_completion_deadline` narrows the role-1 deadline only
  when the phase set a cap, never widens it, and restores it;
* under the flag a pump completion's sub-NLP gets the cap, not the heuristic's rest
  (fails before the change: the sub-NLP saw the whole remainder);
* the phase memory ``PHASE_TRIED`` makes a second pump run skip the assignments the
  first one completed;
* outside the phase nothing changes.
"""

from __future__ import annotations

import os
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import solver, solver_tuning
from discopt._relax import lp_feasibility_pump as P

pytestmark = pytest.mark.unit


def test_scope_is_a_noop_outside_the_phase():
    tok = solver_tuning.ROLE1_DEADLINE.set(time.perf_counter() + 100.0)
    try:
        before = solver_tuning.ROLE1_DEADLINE.get()
        with solver_tuning.phase_completion_deadline(5.0):
            assert solver_tuning.ROLE1_DEADLINE.get() == before
    finally:
        solver_tuning.ROLE1_DEADLINE.reset(tok)


def test_scope_narrows_never_widens_and_restores():
    now = time.perf_counter()
    r_tok = solver_tuning.ROLE1_DEADLINE.set(now + 100.0)
    c_tok = solver_tuning.PHASE_COMPLETION_CAP.set(1.0)
    try:
        with solver_tuning.phase_completion_deadline(5.0):
            d = solver_tuning.ROLE1_DEADLINE.get()
            assert d is not None and d <= time.perf_counter() + 1.0 + 1e-6
        # The call site's own cap below the phase's wins.
        with solver_tuning.phase_completion_deadline(0.25):
            d = solver_tuning.ROLE1_DEADLINE.get()
            assert d is not None and d <= time.perf_counter() + 0.25 + 1e-6
        assert solver_tuning.ROLE1_DEADLINE.get() == now + 100.0
        # An outer deadline nearer than the cap is kept.
        solver_tuning.ROLE1_DEADLINE.set(time.perf_counter() + 0.1)
        outer = solver_tuning.ROLE1_DEADLINE.get()
        with solver_tuning.phase_completion_deadline(5.0):
            assert solver_tuning.ROLE1_DEADLINE.get() == outer
    finally:
        solver_tuning.PHASE_COMPLETION_CAP.reset(c_tok)
        solver_tuning.ROLE1_DEADLINE.reset(r_tok)


def test_phase_tried_skips_a_repeat_only_inside_the_phase():
    t = np.array([1.0, 0.0, 1.0])
    assert P._phase_tried(t) is False and P._phase_tried(t) is False  # no phase
    tok = P.PHASE_TRIED.set(set())
    try:
        assert P._phase_tried(t) is False
        assert P._phase_tried(t) is True
        assert P._phase_tried(np.array([0.0, 0.0, 1.0])) is False
    finally:
        P.PHASE_TRIED.reset(tok)


_NL = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")


def _model() -> dm.Model:
    """A corpus model whose LP pump completes several assignments in 2 s (3 on
    st_test1, measured with a sub-NLP that completes nothing); a toy model's LP
    relaxation was integral, so the pump completed none and the test measured
    nothing."""
    return dm.from_nl(os.path.join(_NL, "st_test1.nl"))


def _spy_subnlp(monkeypatch):
    """Record the role-1 deadline each pump completion's sub-NLP sees, relative to
    when it is called, and the assignment it completes; complete nothing."""
    from discopt._relax import primal_heuristics as ph

    seen: list = []

    def fake(model, x0, **kw):
        d = solver_tuning.ROLE1_DEADLINE.get()
        seen.append((None if d is None else d - time.perf_counter(), np.array(x0)))
        return None

    monkeypatch.setattr(ph, "subnlp", fake)
    return seen


def test_phase_caps_each_pump_completion(monkeypatch):
    """Through ``_heur_first_try``, as the phase runs it: with the flag each
    completion's role-1 remainder is at most the cap; without it, the heuristic's."""
    seen = _spy_subnlp(monkeypatch)
    m = _model()
    for flag, bound in (("0", None), ("1", solver._HEUR_FIRST_COMPLETION_CAP_S)):
        monkeypatch.setenv("DISCOPT_HEUR_FIRST_COMPLETION_CAP", flag)
        seen.clear()
        t0 = time.perf_counter()
        solver._heur_first_try(m, "lp_feasibility_pump", None, 20.0, t0 + 20.0, 20.0, None)
        assert seen, "the pump completed no assignment: the probe measured nothing"
        lefts = [s[0] for s in seen if s[0] is not None]
        assert lefts, "no role-1 deadline reached the sub-NLP"
        if bound is None:
            assert max(lefts) > 5.0  # the heuristic's remainder (#2120's swap)
        else:
            assert max(lefts) <= bound + 1e-6


def test_second_run_resumes(monkeypatch):
    """With the phase memory a second pump run completes no assignment the first one
    completed."""
    seen = _spy_subnlp(monkeypatch)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_COMPLETION_CAP", "1")
    m = _model()
    from discopt.validation.feasibility import column_layout

    is_int = column_layout(m).is_int
    assert is_int.any()
    tok = P.PHASE_TRIED.set(set())
    try:
        t0 = time.perf_counter()
        solver._heur_first_try(m, "lp_feasibility_pump", None, 5.0, t0 + 5.0, 5.0, None)
        first = {np.round(s[1][is_int]).tobytes() for s in seen}
        n_first = len(seen)
        assert n_first > 0, "the first run completed nothing: nothing to resume"
        seen.clear()
        t0 = time.perf_counter()
        solver._heur_first_try(m, "lp_feasibility_pump", None, 5.0, t0 + 5.0, 5.0, None)
        again = {np.round(s[1][is_int]).tobytes() for s in seen}
        assert not (first & again)
    finally:
        P.PHASE_TRIED.reset(tok)


def test_unrecognized_value_is_refused(monkeypatch):
    """A value that is neither ON nor OFF raises out of the phase instead of reading as
    ON (review of #2783; the #2769 / #2771 rule for the dive flags)."""
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_COMPLETION_CAP", "O")
    with pytest.raises(ValueError, match="DISCOPT_HEUR_FIRST_COMPLETION_CAP"):
        solver._heur_first_point(
            _model(), 10.0, None, solve_t0=time.perf_counter(), convex_checked=True
        )
    for raw, want in (("0", False), ("off", False), ("1", True), ("yes", True)):
        monkeypatch.setenv("DISCOPT_HEUR_FIRST_COMPLETION_CAP", raw)
        assert solver._heur_first_completion_cap_enabled() is want
