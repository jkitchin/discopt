"""``DISCOPT_LP_WARM_STD_COLD_DUAL`` (default OFF): ``solve_lp_warm_std``'s cold
solves take the pure-LP route's equilibrated cold dual.

Entry measurement (PR #2425 CI, flag-retirement-audit row): hda's root relaxation
ran 50k-178k cold-primal phase-1 pivots per LP, 6-26 s each, 12 of 14 undecided;
the cold dual solves the same LP in 1,379 pivots. These tests prove the path is
reached when the flag is on and not when it is off, and that the root bound it
yields is sound.
"""

from __future__ import annotations

from pathlib import Path

import discopt.solvers.milp_simplex as MS
import numpy as np
import pytest
from discopt._relax.mccormick_lp import MccormickLPRelaxer
from discopt.modeling.core import from_nl

_HDA = Path(__file__).parent / "data" / "minlplib_nl" / "hda.nl"
_HDA_OPT = -5964.534084  # minlplib.solu


def _hda_root(monkeypatch):
    """Solve hda's root relaxation, recording every engine call's ``cold_dual``."""
    import discopt._rust as R

    calls: list[bool] = []
    real = R.solve_lp_warm_csc_py

    def spy(*a, **k):
        calls.append(bool(k.get("cold_dual", False)))
        return real(*a, **k)

    monkeypatch.setattr(R, "solve_lp_warm_csc_py", spy)
    model = from_nl(str(_HDA))
    lb = np.concatenate([np.asarray(v.lb, dtype=np.float64).ravel() for v in model._variables])
    ub = np.concatenate([np.asarray(v.ub, dtype=np.float64).ravel() for v in model._variables])
    return MccormickLPRelaxer(model).solve_at_node(lb, ub), calls


def test_flag_on_takes_the_cold_dual_and_stays_sound(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_WARM_STD_COLD_DUAL", "1")
    assert MS._warm_std_cold_dual_enabled()
    res, calls = _hda_root(monkeypatch)
    assert calls, "solve_lp_warm_std never reached the engine"
    assert any(calls), "the flag is on but no cold solve went through the cold dual"
    assert res.status == "optimal" and res.lower_bound is not None
    assert res.lower_bound <= _HDA_OPT, "the certified root bound must stay sound"


@pytest.mark.slow
def test_flag_off_never_passes_cold_dual(monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_WARM_STD_COLD_DUAL", raising=False)
    assert not MS._warm_std_cold_dual_enabled()
    _, calls = _hda_root(monkeypatch)
    assert calls and not any(calls)
