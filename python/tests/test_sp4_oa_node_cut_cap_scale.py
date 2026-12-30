"""SCIP-parity SP-4: ``DISCOPT_OA_NODE_CUT_CAP_SCALE``.

The fractional-node ECP hook of the ``lp_nlp_bb`` master adds rows per object it
cuts separately (a nonlinear row, a disaggregated perspective epigraph column),
but its budget was a flat 500 rows per solve. A separable facility-location model
with 625-1000 perspective terms (``squfl020-040``, ``squfl020-050``,
``squfl025-025``) cannot receive one fractional tangent per term before that
budget is spent. With the flag on the cap is ``max(500, 8 * n_objects)``.

These tests pin the rule, the anti-vacuity record in ``solver_stats``, and the
soundness of the change on a small model of the same class: the flag ON and OFF
certify the same optimum, and every incumbent satisfies the original model.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt import Model
from discopt.solvers import oa


def _facility_model(n_fac: int, n_cust: int, seed: int = 0) -> Model:
    """A separable convex facility-location MIQP: ``sum f_i y_i + sum c_ij x_ij**2``
    with ``x_ij <= y_i`` and ``sum_i x_ij = 1``. Its objective has
    ``n_fac * n_cust`` perspective terms."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(5.0, 15.0, n_fac)
    c = rng.uniform(1.0, 10.0, (n_fac, n_cust))
    m = Model("sp4_facility")
    y = m.binary("y", shape=(n_fac,))
    x = m.continuous("x", shape=(n_fac, n_cust), lb=0.0, ub=1.0)
    obj = sum(float(f[i]) * y[i] for i in range(n_fac))
    obj = obj + sum(float(c[i, j]) * x[i, j] * x[i, j] for i in range(n_fac) for j in range(n_cust))
    m.minimize(obj)
    for j in range(n_cust):
        m.subject_to(sum(x[i, j] for i in range(n_fac)) == 1.0)
    for i in range(n_fac):
        for j in range(n_cust):
            m.subject_to(x[i, j] <= y[i])
    return m


def test_cap_scales_by_default(monkeypatch):
    monkeypatch.delenv("DISCOPT_OA_NODE_CUT_CAP", raising=False)
    monkeypatch.delenv("DISCOPT_OA_NODE_CUT_CAP_SCALE", raising=False)
    assert oa._oa_node_cut_cap(1000) == 8000


def test_cap_is_flat_with_the_opt_out(monkeypatch):
    monkeypatch.delenv("DISCOPT_OA_NODE_CUT_CAP", raising=False)
    monkeypatch.setenv("DISCOPT_OA_NODE_CUT_CAP_SCALE", "0")
    assert oa._oa_node_cut_cap(1000) == 500
    assert oa._oa_node_cut_cap() == 500


def test_cap_scales_with_objects_under_the_flag(monkeypatch):
    monkeypatch.delenv("DISCOPT_OA_NODE_CUT_CAP", raising=False)
    monkeypatch.setenv("DISCOPT_OA_NODE_CUT_CAP_SCALE", "1")
    assert oa._oa_node_cut_cap(800) == 6400
    # At most 62 objects the flat cap stands: the rule changes nothing there.
    assert oa._oa_node_cut_cap(62) == 500
    assert oa._oa_node_cut_cap(0) == 500


def test_explicit_cap_wins_over_the_flag(monkeypatch):
    monkeypatch.setenv("DISCOPT_OA_NODE_CUT_CAP_SCALE", "1")
    monkeypatch.setenv("DISCOPT_OA_NODE_CUT_CAP", "700")
    assert oa._oa_node_cut_cap(800) == 700


def test_object_count_adds_rows_and_epigraph_columns():
    class _Epi:
        terms = ((0, 1, 1.0),) * 5

    class _RowEpi:
        n_cols = 3

    assert oa._oa_cut_object_count([True, False, True], 3, None, None) == 2
    assert oa._oa_cut_object_count(None, 4, _Epi(), _RowEpi()) == 4 + 5 + 3


@pytest.mark.parametrize("flag", ["0", "1"])
def test_route_records_the_budget_and_certifies(monkeypatch, flag):
    """End to end on a 4x20 facility model (80 perspective terms): the route
    records the object count and the cap it used, and both arms certify."""
    monkeypatch.delenv("DISCOPT_OA_NODE_CUT_CAP", raising=False)
    monkeypatch.setenv("DISCOPT_OA_NODE_CUT_CAP_SCALE", flag)
    m = _facility_model(4, 20)
    # The automatic convex-MINLP route is gone; the OA tree runs when asked for.
    r = m.solve(time_limit=60, solver="mip-nlp", mip_nlp_method="lp_nlp_bb")
    stats = r.solver_stats or {}
    objects = stats.get("oa/node_cut_objects")
    cap = stats.get("oa/node_cut_cap")
    assert objects is not None and cap is not None, stats
    assert objects >= 80, objects
    assert cap == (8 * objects if flag == "1" else 500)
    assert r.status == "optimal"
    assert r.gap_certified


def test_flag_on_and_off_certify_the_same_optimum(monkeypatch):
    """Differential soundness: more valid tangents may not move the certified
    optimum, and the incumbent of each arm satisfies the original model."""
    from discopt.validation.feasibility import verify_point

    monkeypatch.delenv("DISCOPT_OA_NODE_CUT_CAP", raising=False)
    objs = {}
    checks = 0
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_OA_NODE_CUT_CAP_SCALE", flag)
        m = _facility_model(4, 20, seed=1)
        r = m.solve(time_limit=60, solver="mip-nlp", mip_nlp_method="lp_nlp_bb")
        assert r.status == "optimal" and r.gap_certified
        assert r.bound <= r.objective + 1e-6
        x = np.concatenate([np.ravel(np.asarray(r.x[v.name], float)) for v in m._variables])
        v = verify_point(m, x, with_objective=True)
        assert v.ok, v.reason
        checks += 1
        objs[flag] = r.objective
    assert checks == 2
    assert objs["0"] == pytest.approx(objs["1"], rel=1e-4, abs=1e-6)
