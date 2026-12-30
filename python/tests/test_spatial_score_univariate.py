"""performance-plan §155: univariate terms in the #1978 spatial branching score
(``DISCOPT_SPATIAL_SCORE_UNIVARIATE``).

The Python tree's scored rule bisects the column with the largest share of the
envelope gap of the model's products and powers. ``exp``/``log``/``sqrt`` terms
were invisible to it, so on a model whose curvature sits in them (a tanh network
written with ``exp``) the rule steered every split onto the one product column.
Measured on ann_fermentation_exp with ``x6 = 0.025 x2 - 3.5`` substituted (what
the ``DISCOPT_PRESOLVE_APPLY`` route does): open after 3,003 nodes OFF, certified
in 57 nodes ON.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.mccormick_lp import (
    MccormickLPRelaxer,
    spatial_score_univariate_enabled,
    univariate_score_terms,
)
from discopt._relax.term_classifier import classify_nonlinear_terms

FLAG = "DISCOPT_SPATIAL_SCORE_UNIVARIATE"


def _ann_fermentation(drop_x6=False):
    """MINLPLib ann_fermentation_exp written out (a 2-neuron tanh network), with
    ``x6 = 0.025 x2 - 3.5`` optionally substituted by hand."""
    m = dm.Model("ann_fermentation")
    big = 1e20
    x0 = m.continuous("x0", lb=-big, ub=big)
    x1 = m.continuous("x1", lb=-big, ub=big)
    x2 = m.continuous("x2", lb=100, ub=180)
    x3 = m.continuous("x3", lb=-big, ub=big)
    x4 = m.continuous("x4", lb=1, ub=3)
    x5 = m.continuous("x5", lb=10, ub=60)
    x6 = 0.025 * x2 - 3.5 if drop_x6 else m.continuous("x6", lb=-big, ub=big)
    x7 = m.continuous("x7", lb=-big, ub=big)
    x8 = m.continuous("x8", lb=-big, ub=big)
    x9 = m.continuous("x9", lb=-big, ub=big)
    x10 = m.continuous("x10", lb=-big, ub=big)
    x11 = m.continuous("x11", lb=-big, ub=big)
    m.subject_to(2 / (dm.exp(2 * x0) + 1) + x9 - 1 == 0)
    m.subject_to(2 / (dm.exp(2 * x1) + 1) + x10 - 1 == 0)
    m.subject_to(-0.0949474 * x9 + 0.968637 * x10 + x11 - 0.0024996 == 0)
    m.subject_to(x3 - 86.324 * x11 - 92.74 == 0)
    if not drop_x6:
        m.subject_to(-0.025 * x2 + x6 + 3.5 == 0)
    m.subject_to(-x4 + x7 + 2 == 0)
    m.subject_to(-0.04 * x5 + x8 + 1.4 == 0)
    m.subject_to(x0 - 24.4381 * x6 - 22.0304 * x7 + 147.922 * x8 - 101.235 == 0)
    m.subject_to(x1 + 1.48568 * x6 - 0.0532843 * x7 + 0.910591 * x8 - 0.187713 == 0)
    m.minimize(-91.9118 * x3 / x2)
    return m


def _terms(build):
    m = dm.Model("u")
    x = m.continuous("x", lb=1, ub=5)
    y = m.continuous("y", lb=1, ub=5)
    z = m.continuous("z", shape=(2,), lb=1, ub=5)
    m.subject_to(build(x, y, z) <= 100)
    m.minimize(x + y)
    return univariate_score_terms(classify_nonlinear_terms(m).general_nl, m)


@pytest.mark.parametrize(
    "build, expect",
    [
        (lambda x, y, z: dm.exp(2 * x), [(0, 2.0, 0.0, 0)]),
        (lambda x, y, z: dm.log(3 - y / 2), [(1, -0.5, 3.0, 1)]),
        (lambda x, y, z: dm.sqrt(-(z[1] * 4) + 30), [(3, -4.0, 30.0, 2)]),
        (lambda x, y, z: dm.exp(x - 1) + dm.exp(x - 1), [(0, 1.0, -1.0, 0)]),  # deduplicated
        (lambda x, y, z: dm.exp(x + y), []),  # two columns
        (lambda x, y, z: dm.exp(x * y), []),  # nonlinear argument
        (lambda x, y, z: dm.exp(0 * x + 1), []),  # no column dependence
        (lambda x, y, z: dm.sin(x), []),  # not scored
    ],
)
def test_affine_single_column_arguments_are_extracted(build, expect):
    assert _terms(build) == expect


def test_flag_is_default_on_and_opts_out(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    assert not spatial_score_univariate_enabled()
    m = dm.Model("direct")
    x = m.continuous("x", lb=-1, ub=2)
    y = m.continuous("y", lb=1, ub=3)
    m.subject_to(dm.exp(2 * x) + dm.log(y + 1) <= 10)
    m.minimize(x + y)
    assert MccormickLPRelaxer(m)._score_univariate == []
    monkeypatch.delenv(FLAG, raising=False)
    assert spatial_score_univariate_enabled()
    assert MccormickLPRelaxer(m)._score_univariate == [(0, 2.0, 0.0, 0), (1, 1.0, 1.0, 1)]


def test_binding_rejects_partial_or_ragged_univariate_terms():
    from discopt._rust import PyTreeManager

    tree = PyTreeManager(2, [0.0, 0.0], [1.0, 1.0], [], [], "best_first")
    bil = np.zeros((0, 2), dtype=np.int64)
    none_i, none_f = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    one_i, one_f = np.zeros(1, dtype=np.int64), np.ones(1, dtype=np.float64)
    tree.set_spatial_score_terms(bil, none_i, none_f, one_i, one_f, one_f, one_i)
    with pytest.raises(ValueError, match="together"):
        tree.set_spatial_score_terms(bil, none_i, none_f, one_i, one_f)
    with pytest.raises(ValueError, match="length"):
        tree.set_spatial_score_terms(bil, none_i, none_f, one_i, none_f, one_f, one_i)
    with pytest.raises(ValueError):
        tree.set_spatial_score_terms(bil, none_i, none_f, one_i, one_f, one_f, one_i * 0 + 7)


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.parametrize("flag, certifies", [("1", True), ("0", False)])
# #2968: a model with no Python-only option goes to the Rust crate; this test is
# about a Python route, so it names it.
@pytest.mark.usefixtures("python_routes")
def test_reduced_ann_fermentation_certifies_only_with_univariate_terms(
    monkeypatch, flag, certifies
):
    """Fail-before pair: with ``x6`` eliminated the gap-scored rule needs the exp
    terms to split ``x0``/``x1``; without them it only splits ``x2`` and stalls. Its
    ``c/(exp(u) + 1)`` quotients are ``tanh`` atoms by default since #2893, which leaves no
    exp term to score, so that rewrite is pinned off. The rule is one of the Python tree, and
    the Rust crate takes a deterministic solve as well since #2972, so that is off too."""
    monkeypatch.setenv(FLAG, flag)
    monkeypatch.setenv("DISCOPT_SPATIAL_CRATE", "0")
    monkeypatch.setenv("DISCOPT_RECIPROCAL_ATOMS", "0")
    monkeypatch.delenv("DISCOPT_PRESOLVE_APPLY", raising=False)
    r = _ann_fermentation(drop_x6=True).solve(time_limit=200, max_nodes=200, deterministic=True)
    assert r.objective == pytest.approx(-99.9366, abs=1e-3)
    assert bool(r.gap_certified) is certifies, (r.status, r.bound, r.node_count)
    if certifies:
        assert r.solver_stats["tree/py_spatial_score_univariate_terms"] == 2.0


def test_default_arm_certifies_with_x6_eliminated():
    """The arm that ships: ``tanh`` atoms, no exp term to score."""
    r = _ann_fermentation(drop_x6=True).solve(time_limit=200, max_nodes=200, deterministic=True)
    assert r.objective == pytest.approx(-99.9366, abs=1e-3)
    assert r.gap_certified and r.bound >= r.objective - 1e-2 * abs(r.objective)
