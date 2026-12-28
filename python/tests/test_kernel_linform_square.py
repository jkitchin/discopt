"""The native spatial kernel's square of a multi-column affine form
(``DISCOPT_KERNEL_LINFORM_SQUARE``, default ON since its section 5 panel; ``=0`` opts out).

``(x0 - x2)**2`` gets ``_emit_1d``'s 4-row envelope (secant + 3 tangents) from
``_build_power``, but only the single-column square had a kernel term
(``affine_square_map``). The multi-column square's rows were claimed by no term, fell to
the fixed rows, differed between the probe and the real box (the secant's slope is
``t_lo + t_hi``), and the producer declined: the kall_* packing family stayed on the
Python tree. Under the flag each such square is a ``BlfTerm`` with ``A == B`` and
``blf_square = 1``, and the kernel regenerates the same rows per box
(``mccormick_patch::linform_square_rows``).
"""

from __future__ import annotations

import os
from pathlib import Path

import discopt
import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.spatial_producer import build_spatial_kernel_spec

FLAG = "DISCOPT_KERNEL_LINFORM_SQUARE"


def _spread():
    """max d  s.t.  (x_i - x_j)**2 >= d for 3 points in [0, 1]  ->  d* = 0.25.

    Every constraint is a reverse-convex squared distance, so its relaxation leans on
    the square's box-dependent secant: the case the kernel previously declined."""
    m = dm.Model("spread")
    x = [m.continuous(f"x{i}", lb=0.0, ub=1.0) for i in range(3)]
    d = m.continuous("d", lb=0.0, ub=1.0)
    for i in range(3):
        for j in range(i + 1, 3):
            m.subject_to((x[i] - x[j]) ** 2 >= d)
    m.maximize(d)
    return m


def test_loaded_code_is_this_tree():
    assert os.path.realpath(discopt.__file__).startswith(
        os.path.realpath(Path(__file__).parents[1] / "discopt")
    )


@pytest.mark.smoke
def test_flag_defaults_on_and_opts_out(monkeypatch):
    from discopt._relax.spatial_producer import _linform_square_enabled

    monkeypatch.delenv(FLAG, raising=False)
    assert _linform_square_enabled()
    monkeypatch.setenv(FLAG, "0")
    assert not _linform_square_enabled()


@pytest.mark.smoke
def test_relaxation_records_each_multicolumn_square():
    from discopt._relax.uniform_relax import build_uniform_relaxation

    rel = build_uniform_relaxation(_spread())
    forms = sorted(tuple(sorted(f.items())) for _, f, _ in rel.linform_square_specs)
    assert forms == [
        ((0, 1.0), (1, -1.0)),
        ((0, 1.0), (2, -1.0)),
        ((1, 1.0), (2, -1.0)),
    ]
    assert all(c == 0.0 for _, _, c in rel.linform_square_specs)


@pytest.mark.smoke
def test_producer_declines_off_and_emits_square_terms_on(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    # #2420's composition takes such a square as an integer-power ``UniTerm``
    # when this family is off; with both off the decline is back.
    off = build_spatial_kernel_spec(_spread())
    assert off is not None and 1 not in off["blf_square"].tolist()
    # ``uni_meta`` holds ``[w, atom, p, cst]`` per term: three ``t**2`` (atom 0).
    meta = off["uni_meta"].reshape(-1, 4)
    assert meta[:, 1].tolist() == [0.0] * 3 and meta[:, 2].tolist() == [2.0] * 3
    monkeypatch.setenv("DISCOPT_KERNEL_LINFORM_UNI", "0")
    assert build_spatial_kernel_spec(_spread()) is None, "OFF keeps the decline"
    monkeypatch.delenv("DISCOPT_KERNEL_LINFORM_UNI")
    monkeypatch.setenv(FLAG, "1")
    spec = build_spatial_kernel_spec(_spread())
    assert spec is not None
    sq = spec["blf_square"]
    assert sq.tolist() == [1, 1, 1]
    # A == B for each square term.
    assert np.array_equal(spec["blf_a_ptr"], spec["blf_b_ptr"])
    assert np.array_equal(spec["blf_a_cols"], spec["blf_b_cols"])
    assert np.array_equal(spec["blf_a_coeffs"], spec["blf_b_coeffs"])
    assert np.array_equal(spec["blf_a_const"], spec["blf_b_const"])


def test_binding_checks_blf_square_length(monkeypatch):
    from discopt._rust import propagate_spec_py

    monkeypatch.setenv(FLAG, "1")
    spec = build_spatial_kernel_spec(_spread())
    args = {k: v for k, v in spec.items() if not k.startswith("_") and k in _PROPAGATE_KEYS}
    args["blf_square"] = np.ones(len(spec["blf_w"]) + 1, dtype=np.int64)
    with pytest.raises(ValueError, match="blf_square has 4 entries for 3 blf terms"):
        propagate_spec_py(**args, lo=spec["global_lo"].copy(), hi=spec["global_hi"].copy())


_PROPAGATE_KEYS = {
    "n_cols", "n_orig", "c", "integrality", "global_lo", "global_hi",
    "fixed_row_ptr", "fixed_cols", "fixed_coeffs", "fixed_rhs",
    "term_kind", "term_i", "term_j", "term_out", "term_p", "term_coeff", "term_cst",
    "blf_w", "blf_a_ptr", "blf_a_cols", "blf_a_coeffs", "blf_a_const",
    "blf_b_ptr", "blf_b_cols", "blf_b_coeffs", "blf_b_const", "obbt_candidates",
}  # fmt: skip


@pytest.mark.usefixtures("python_routes")
def test_kernel_certifies_the_squared_distance_model(monkeypatch):
    """Default (flag ON): the native kernel certifies d* = 0.25 (measured 27 nodes).
    With ``=0`` the model stays on the Python tree (measured uncertified after 9991
    nodes / 30 s), so no OFF solve is run here."""
    monkeypatch.delenv(FLAG, raising=False)
    # 30 s is a backstop over the ~0.1 s measured, not the quality bar.
    r = _spread().solve(time_limit=30)
    assert (r.algorithm_route or "").startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified, (r.status, r.algorithm_route)
    assert r.objective == pytest.approx(0.25, abs=1e-6)
    # Maximization: the certified bound is an upper bound on d* = 0.25.
    assert r.bound >= 0.25 - 1e-6
