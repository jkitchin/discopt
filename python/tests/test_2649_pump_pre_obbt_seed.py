"""#2649: the NLP-relaxation pump also seeds from the root box before root OBBT.

Since #2593 root OBBT runs on MINLPLib ``maxmineig2`` (optimum 0.3955068972) and
tightens all 200 columns. Every local NLP the pump's seed solved over that box
landed at 0.697 or worse; over the pre-OBBT box, one solve from the root LP point
reaches 0.3955070 in under a second. The fixture solve here returned ``feasible``
at 0.697 after 60 s before the fix.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt.solver import (
    _periodic_obbt_gap_gate_enabled,
    _pump_pre_obbt_seed_box,
    _pump_pre_obbt_seed_enabled,
)


def test_seed_box_is_the_pre_obbt_box_from_the_clipped_lp_point():
    pre_lb, pre_ub = np.array([0.0, -1.0]), np.array([4.0, 1.0])
    node_lb, node_ub = np.array([1.0, -1.0]), np.array([2.0, 1.0])
    got = _pump_pre_obbt_seed_box(pre_lb, pre_ub, node_lb, node_ub, np.array([5.0, 0.5]))
    assert got is not None
    lb, ub, x0 = got
    np.testing.assert_array_equal(lb, pre_lb)
    np.testing.assert_array_equal(ub, pre_ub)
    np.testing.assert_array_equal(x0, [4.0, 0.5])  # clipped into the pre-OBBT box


@pytest.mark.parametrize(
    "case",
    ["same_box", "pre_narrower", "shape", "nonfinite_point", "no_point"],
)
def test_seed_box_declines(case):
    lb, ub = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    x = np.array([0.5, 0.5])
    args = {
        # OBBT changed nothing: the post-OBBT seed already covers this box.
        "same_box": (lb, ub, lb, ub, x),
        # A box narrower than the node's is not a pre-OBBT box worth a solve.
        "pre_narrower": (lb + 0.1, ub, lb, ub, x),
        # A reform changed the variable space.
        "shape": (np.zeros(3), np.ones(3), lb + 0.1, ub, x),
        "nonfinite_point": (lb, ub, lb + 0.1, ub, np.array([np.nan, 0.5])),
        "no_point": (lb, ub, lb + 0.1, ub, None),
    }[case]
    assert _pump_pre_obbt_seed_box(*args) is None


def test_flags_default_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("DISCOPT_PUMP_PRE_OBBT_SEED", raising=False)
    monkeypatch.delenv("DISCOPT_PERIODIC_OBBT_GAP_GATE", raising=False)
    assert _pump_pre_obbt_seed_enabled() and _periodic_obbt_gap_gate_enabled()
    monkeypatch.setenv("DISCOPT_PUMP_PRE_OBBT_SEED", "0")
    monkeypatch.setenv("DISCOPT_PERIODIC_OBBT_GAP_GATE", "0")
    assert not _pump_pre_obbt_seed_enabled() and not _periodic_obbt_gap_gate_enabled()


# The solve-level regression (maxmineig2 certifies; the pre-OBBT seed supplied the
# point; no cutoff OBBT after the gap closed) shares one solve with
# ``test_box_clip_exit_gate.py::test_maxmineig2_is_certified_at_its_optimum``.
