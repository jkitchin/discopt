"""Root-valid clamps on the native kernel's square ``BlfTerm`` forms
(``DISCOPT_KERNEL_LINFORM_CLAMP``, default OFF, CLAUDE.md section 5).

The square envelope's secant spans the form's interval on the column box, which does
not see the model's linear rows. With ordering rows ``x0 <= x1 <= x2`` every
``x_i - x_j`` (``i < j``) is nonpositive, but its box interval is the symmetric
``[-1, 1]``. Under the flag the producer minimises and maximises each square form
over the root LP (``square_form_clamps_py``) and passes the result as
``blf_form_lo/hi``. The kernel intersects it with the box interval for the envelope
rows and propagation.
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path

import discopt
import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import spatial_producer as sp

FLAG = "DISCOPT_KERNEL_LINFORM_CLAMP"


def _ordered_spread():
    """max d  s.t.  (x_i - x_j)**2 >= d,  x0 <= x1 <= x2 in [0, 1]  ->  d* = 0.25."""
    m = dm.Model("ordered_spread")
    x = [m.continuous(f"x{i}", lb=0.0, ub=1.0) for i in range(3)]
    d = m.continuous("d", lb=0.0, ub=1.0)
    for i in range(3):
        for j in range(i + 1, 3):
            m.subject_to((x[i] - x[j]) ** 2 >= d)
    m.subject_to(x[0] <= x[1])
    m.subject_to(x[1] <= x[2])
    m.maximize(d)
    return m


def test_loaded_code_is_this_tree():
    assert os.path.realpath(discopt.__file__).startswith(
        os.path.realpath(Path(__file__).parents[1] / "discopt")
    )
    from discopt import _rust

    assert hasattr(_rust, "square_form_clamps_py")


@pytest.mark.smoke
def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert not sp._linform_clamp_enabled()
    monkeypatch.setenv(FLAG, "1")
    assert sp._linform_clamp_enabled()


@pytest.mark.smoke
def test_off_passes_no_clamp(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    spec = sp.build_spatial_kernel_spec(_ordered_spread())
    assert spec is not None and any(spec["blf_square"])
    assert "blf_form_lo" not in spec and "blf_form_hi" not in spec


@pytest.mark.smoke
def test_clamps_follow_the_ordering_rows_and_hold_at_feasible_points(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    before = dict(sp.LINFORM_CLAMP_STATS)
    spec = sp.build_spatial_kernel_spec(_ordered_spread())
    assert spec is not None
    # Probe evidence (CLAUDE.md section 6): the pass ran and tightened something.
    assert sp.LINFORM_CLAMP_STATS["probes"] > before["probes"]
    assert sp.LINFORM_CLAMP_STATS["tightened"] > before["tightened"]
    lo, hi = spec["blf_form_lo"], spec["blf_form_hi"]
    sq = np.asarray(spec["blf_square"]) == 1
    assert len(lo) == len(hi) == len(sq)
    ptr, cols, coef, cst = (
        spec["blf_a_ptr"], spec["blf_a_cols"], spec["blf_a_coeffs"], spec["blf_a_const"]
    )  # fmt: skip
    n_finite = 0
    checked = 0
    grid = np.linspace(0.0, 1.0, 6)
    for k in np.flatnonzero(sq):
        c, a = cols[ptr[k] : ptr[k + 1]], coef[ptr[k] : ptr[k + 1]]
        # Each form is +-(x_i - x_j) with i < j; ordering makes one side 0.
        assert np.isfinite(lo[k]) or np.isfinite(hi[k]), (k, lo[k], hi[k])
        side = hi[k] if np.isfinite(hi[k]) else -lo[k]
        assert -1e-6 <= side <= 1e-6, (k, lo[k], hi[k])
        n_finite += int(np.isfinite(lo[k])) + int(np.isfinite(hi[k]))
        # Validity: every ordered point keeps the form inside its clamp.
        for x in itertools.product(grid, repeat=3):
            if not (x[0] <= x[1] <= x[2]):
                continue
            t = float(np.dot(a, [x[int(j)] for j in c]) + cst[k])
            assert lo[k] <= t <= hi[k], (k, x, t, lo[k], hi[k])
            checked += 1
    assert n_finite >= 3 and checked > 100, (n_finite, checked)
    # Non-square terms never get a clamp.
    assert np.all(~np.isfinite(lo[~sq])) and np.all(~np.isfinite(hi[~sq]))


def test_kernel_certifies_with_the_clamp(monkeypatch):
    """Flag ON: the native kernel certifies d* = 0.25 with the clamped envelope."""
    monkeypatch.setenv(FLAG, "1")
    # 30 s is a backstop, not the quality bar.
    r = _ordered_spread().solve(time_limit=30)
    assert (r.algorithm_route or "").startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified, (r.status, r.algorithm_route)
    assert r.objective == pytest.approx(0.25, abs=1e-6)
    assert r.bound >= 0.25 - 1e-6
