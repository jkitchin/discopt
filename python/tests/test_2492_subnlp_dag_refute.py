"""#2492: ``subnlp`` refutes a fixing with the Rust DAG FBBT before its NLP.

With its integers fixed, the LP pump's infeasible assignments on crudeoil_li05,
portfol_robust200_03 and gastrans582_cold13 are proved empty by
``ModelRepr.propagate_box`` in 6-18 ms (SCIP 10 proves them infeasible in 0.01-0.06 s),
while ``subnlp``'s node FBBT did not refute them and its NLP ran 2.7-10 s to its cap.
``DISCOPT_SUBNLP_DAG_REFUTE`` (default OFF, panel owed) runs that propagation first.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import primal_heuristics as PH
from discopt.solvers import NLPResult, SolveStatus


def _sum_product_model():
    """``x + z == 6 y`` and ``x z >= 10``: at ``y = 1`` the product is at most 9, so
    the fixing has no point; node FBBT alone does not see it (the NLP is called)."""
    m = dm.Model("sum_product")
    m.binary("y")
    x = m.continuous("x", lb=0.0, ub=10.0)
    z = m.continuous("z", lb=0.0, ub=10.0)
    y = m._variables[0]
    m.subject_to(x + z == 6 * y)
    m.subject_to(x * z >= 10)
    m.minimize(x + z)
    return m


class _RecordingBackend:
    def __init__(self):
        self.calls = 0

    def __call__(self, evaluator, x0, options=None, **kwargs):
        self.calls += 1
        return NLPResult(status=SolveStatus.INFEASIBLE, x=None, objective=None)


@pytest.mark.parametrize("arm", ["1", "0"])
def test_infeasible_fixing_skips_the_nlp(monkeypatch, arm):
    """ON: refuted as ``dag_fbbt`` with no NLP solved. OFF: the NLP is solved, which
    also shows node FBBT does not refute this fixing (the test discriminates)."""
    monkeypatch.setenv("DISCOPT_SUBNLP_DAG_REFUTE", arm)
    be = _RecordingBackend()
    out: dict = {}
    r = PH.subnlp(_sum_product_model(), np.array([1.0, 3.0, 3.0]), backend=be, outcome=out)
    assert r is None
    if arm == "1":
        assert out.get("refuted") == "dag_fbbt"
        assert be.calls == 0
    else:
        assert "refuted" not in out
        assert be.calls == 1


def test_feasible_fixing_is_not_refuted(monkeypatch):
    """A fixing with a point (``x + z == 7 y`` at ``y = 1``, e.g. ``x = 2, z = 5``) is
    not refused, and ``subnlp`` returns a point on it."""
    monkeypatch.setenv("DISCOPT_SUBNLP_DAG_REFUTE", "1")
    m = dm.Model("sum_product_ok")
    y = m.binary("y")
    x = m.continuous("x", lb=0.0, ub=10.0)
    z = m.continuous("z", lb=0.0, ub=10.0)
    m.subject_to(x + z == 7 * y)
    m.subject_to(x * z >= 10)
    m.minimize(x + z)
    im = PH._get_integer_mask(m)
    lb, ub = PH._get_variable_bounds(m)
    x0 = np.array([1.0, 2.0, 5.0])
    assert not PH._refuted_by_dag_fbbt(m, im, x0, lb, ub, 0.5)
    out: dict = {}
    r = PH.subnlp(m, x0, outcome=out)
    assert "refuted" not in out
    assert r is not None and r[0] is not None
    assert r[0][0] == 1.0 and abs(r[0][1] + r[0][2] - 7.0) < 1e-6


def test_no_cacheable_repr_is_no_claim():
    """A model the repr cache will not key (here: an indicator constraint) gets no repr,
    and the check makes no claim rather than marshalling the model per call."""
    from discopt._repr_cache import box_query_model_repr

    m = _sum_product_model()
    y = m._variables[0]
    m.if_then(y, [m._variables[1] <= 10.0], name="ind")
    assert box_query_model_repr(m) is None
    im = PH._get_integer_mask(m)
    lb, ub = PH._get_variable_bounds(m)
    assert not PH._refuted_by_dag_fbbt(m, im, np.array([1.0, 3.0, 3.0]), lb, ub, 0.5)


def test_box_query_repr_is_reused_across_bounds():
    """The repr is keyed without bounds: a node box (bounds rebound) reuses it."""
    from discopt._repr_cache import box_query_model_repr

    m = _sum_product_model()
    r1 = box_query_model_repr(m)
    with m.saved_bounds():
        m._variables[1].ub = np.array(4.0)
        assert box_query_model_repr(m) is r1
    m.subject_to(m._variables[1] <= 9.0)  # a structural change rebuilds it
    assert box_query_model_repr(m) is not r1


def test_default_is_off(monkeypatch):
    """Default OFF until the bchoco07 disagreement in its panel is resolved."""
    monkeypatch.delenv("DISCOPT_SUBNLP_DAG_REFUTE", raising=False)
    assert PH._subnlp_dag_refute_enabled() is False
