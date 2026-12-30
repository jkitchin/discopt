"""#2827: two primal heuristics stop on what they have achieved.

* ``DISCOPT_MULTISTART_EXHAUSTED_STOP``: the continuous multistart ends once its starts
  have probably seen every local minimum (Boender and Rinnooy Kan's Bayesian rule).
  On ``demo7`` all 64 starts end at the same
  optimum, 1.9 s of a 3.3 s solve that needs 3 nodes.
* ``DISCOPT_NATIVE_HOOK_YIELD``: the kernel's in-tree NLP hook declines calls while
  its fruitless ones have cost too much of the tree's time. On ``genpooling_lee1``
  all 7 calls ran into the 1 s cap and found nothing: 7.1 s of a 23.6 s solve.

Scripted backends and fake clocks throughout, so nothing depends on machine speed.
"""

from __future__ import annotations

import discopt._relax.primal_heuristics as ph
import discopt.modeling as dm
import numpy as np
import pytest
from discopt.solvers import NLPResult, SolveStatus

EXHAUSTED = "DISCOPT_MULTISTART_EXHAUSTED_STOP"
YIELD = "DISCOPT_NATIVE_HOOK_YIELD"


def _model():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize((x - 0.3) ** 2)
    return m


def _run(xs_by_start, **kw):
    """The multistart on ``min (x - 0.3)**2``, start ``i`` returning ``xs_by_start[i]``."""
    calls: list = []

    def backend(ev, x0, options=None):
        x = np.array([xs_by_start[len(calls)]])
        calls.append(1)
        return NLPResult(status=SolveStatus.OPTIMAL, x=x, objective=float(ev.evaluate_objective(x)))

    stats: dict = {}
    out = ph.continuous_multistart(
        _model(), n_starts=len(xs_by_start), backend=backend, stats=stats, **kw
    )
    return len(calls), out, stats


# --- the multistart ----------------------------------------------------------------


def test_the_rule_is_boender_and_rinnooy_kans():
    first = {w: next(n for n in range(1, 200) if ph._minima_exhausted(w, n)) for w in (1, 2, 3)}
    # One value seen is treated as two: the model is not known to be convex.
    assert first == {1: 16, 2: 16, 3: 29}
    assert not any(ph._minima_exhausted(0, n) for n in range(50))


def test_the_multistart_stops_when_every_start_ends_at_one_optimum():
    n, out, stats = _run([0.5] * 16 + [0.3] * 48, exhausted_stop=True)
    assert n == 16 and stats == {"exhausted_stop": 1}
    assert out[0][0] == pytest.approx(0.5)


def test_more_optima_make_it_look_longer():
    n, out, stats = _run([0.5, 0.9, 0.8, 0.5] * 16, exhausted_stop=True)
    assert n == 29 and stats == {"exhausted_stop": 1}
    assert out[0][0] == pytest.approx(0.5)


def test_seven_starts_at_one_optimum_are_not_enough():
    # Haverly 2, q-formulation: 7 starts at the 400 optimum, then 600.
    n, out, _ = _run([0.5] * 7 + [0.3] + [0.5] * 40, exhausted_stop=True)
    assert n == 16
    assert out[0][0] == pytest.approx(0.3)


def test_new_optima_keep_it_running():
    xs = [0.31 + 0.01 * i for i in range(30)][::-1]
    n, out, stats = _run(xs, exhausted_stop=True)
    assert n == 30 and stats == {}
    assert out[0][0] == pytest.approx(0.31)


def test_starts_that_only_tie_the_incumbent_are_counted():
    n, out, stats = _run([0.5] * 30, exhausted_stop=True, incumbent_obj=(0.5 - 0.3) ** 2)
    assert n == 16 and stats == {"exhausted_stop": 1}
    assert out is None  # nothing beat the incumbent


def test_an_infeasible_point_does_not_count():
    m = _model()
    m.subject_to(m._variables[0] >= 0.45)
    calls: list = []

    def backend(ev, x0, options=None):
        # Start 0 is feasible at x=0.5; the rest report its value at x=0.1.
        x = np.array([0.5 if not calls else 0.1])
        calls.append(1)
        return NLPResult(status=SolveStatus.OPTIMAL, x=x, objective=0.04)

    ph.continuous_multistart(m, n_starts=30, backend=backend, exhausted_stop=True)
    assert len(calls) == 30


def test_every_start_runs_by_default():
    n, _, stats = _run([0.5] * 30)
    assert n == 30 and stats == {}


# --- the in-tree hook --------------------------------------------------------------
