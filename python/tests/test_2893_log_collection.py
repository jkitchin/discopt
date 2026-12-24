"""#2893: ``x*log(a/b)`` terms collected by log argument (``_relax/log_collection.py``).

Fails before the change: a two-species Gibbs objective reached the native kernel with its
``x*log(x/(a*x + y))`` terms as ``centropy`` columns bounded by an interval only, the
kernel declined, and the Python tree left the model open (ex6_2_14: 30 s, bound -3.6
against an optimum of -0.695; 165 nodes with the terms collected).
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.factorable_reform import (
    canonicalize_entropy,
    factorable_reformulate,
    has_factorable_work,
)
from discopt._relax.log_collection import collect_log_terms
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.modeling.core import Objective


def _pair(lb=1e-3):
    m = dm.Model()
    x = m.continuous("x", lb=lb, ub=2.0)
    y = m.continuous("y", lb=1e-3, ub=3.0)
    return m, x, y


def _same_values(m, before, after, n=200):
    rng = np.random.default_rng(0)
    a, b = m.clone(), m.clone()
    a._objective = Objective(before, m._objective.sense)
    b._objective = Objective(after, m._objective.sense)
    ea, eb = make_evaluator(a), make_evaluator(b)
    lo = np.concatenate([np.ravel(v.lb) for v in m._variables])
    hi = np.concatenate([np.ravel(v.ub) for v in m._variables])
    for p in lo + rng.random((n, lo.size)) * (hi - lo):
        va, vb = ea.evaluate_objective(p), eb.evaluate_objective(p)
        assert va == pytest.approx(vb, rel=1e-12, abs=1e-12)


def _objectives(x, y):
    mix = x + 2.5 * y
    return {
        "mixing": x * dm.log(x / (x + y)) + y * dm.log(y / (x + y)),
        "wilson": x * dm.log(x / mix) - 3.0 * x * dm.log(x) + 2.5 * (dm.log(y / mix) * y),
        "scaled": x * dm.log(3.0 * x / (2.0 * x + 5.0 * y)) + mix * dm.log(mix),
        "nested": (dm.log(x / (x + y)) + dm.log(x / mix) + 0.5) * x + x * y + 1.5,
        "minus": 2.0 - (x + y) * dm.log((x + y) / y),
    }


@pytest.mark.parametrize("name", ["mixing", "wilson", "scaled", "nested", "minus"])
def test_collected_form_has_the_same_value(name):
    m, x, y = _pair()
    e = _objectives(x, y)[name]
    m.minimize(e)
    new = collect_log_terms(e, m)
    assert new is not e, "no quotient was split"
    assert "/" not in str(new)
    _same_values(m, e, new)


def test_recurring_mixture_becomes_one_univariate_atom():
    m, x, y = _pair()
    new = str(collect_log_terms(_objectives(x, y)["mixing"], m))
    assert new.count("entropy") == 3 and "log(" not in new


def test_arguments_that_differ_in_the_last_digit_are_not_merged():
    m, x, y = _pair()
    a, b = x + y, x + (1.0 + 4e-16) * y
    new = str(collect_log_terms(x * dm.log(x / a) + y * dm.log(y / b), m))
    assert new.count("log(") + new.count("entropy(") >= 4


def test_dust_of_decimal_data_is_dropped_within_its_budget():
    m, x, y = _pair()
    # 0.1 + 0.2 - 0.3 leaves 5.6e-17 on y; the multiplier of log(x + y) is x and that.
    e = x * dm.log(x / (x + y)) + (0.1 * y + 0.2 * y - 0.3 * y) * dm.log(x + y)
    assert "log(" not in str(collect_log_terms(e - y * dm.log(x + y), m)).replace("entropy", "")
    # A real 1e-9 stays.
    kept = str(collect_log_terms(e - y * dm.log(x + y) + 1e-9 * dm.log(x + y), m))
    assert "log(" in kept.replace("entropy", "")


def test_a_log_that_may_reach_zero_is_not_split():
    """``log(x/y)`` is defined where both are negative; ``log(x)`` is not."""
    m = dm.Model()
    x = m.continuous("x", lb=-1.0, ub=2.0)
    y = m.continuous("y", lb=0.5, ub=2.0)
    e = y * dm.log(x / y)
    m.minimize(e)
    assert collect_log_terms(e, m) is e


def test_no_quotient_no_rewrite():
    m, x, y = _pair()
    e = x * dm.log(x) + y * dm.log(x + y)
    m.minimize(e)
    assert collect_log_terms(e, m) is e


def test_opt_out(monkeypatch):
    m, x, y = _pair()
    m.minimize(_objectives(x, y)["wilson"])
    c = canonicalize_entropy(m)
    on = factorable_reformulate(c)
    assert "centropy" not in str(on._objective)
    monkeypatch.setenv("DISCOPT_COLLECT_LOG_TERMS", "0")
    assert "centropy" in str(factorable_reformulate(c)._objective)


def test_a_certified_convex_objective_is_left_alone():
    """Collecting turns relative entropy into a difference of convex terms."""
    m, x, y = _pair()
    m.minimize(x * dm.log(x / y))
    assert not has_factorable_work(canonicalize_entropy(m))


def test_constraint_rows_are_left_alone():
    m, x, y = _pair()
    m.subject_to(_objectives(x, y)["wilson"] <= 1.0)
    m.minimize(x + y)
    body = str(canonicalize_entropy(m)._constraints[0].body)
    assert "centropy" in body
    assert "centropy" in str(factorable_reformulate(canonicalize_entropy(m))._constraints)


@pytest.mark.correctness
def test_two_phase_gibbs_certifies():
    """The ex6_2_* shape: two phases, two species, activity terms of both signs."""
    m = dm.Model()
    v = [m.continuous(f"x{i}", lb=1e-7, ub=0.5) for i in range(4)]
    m.subject_to(v[0] + v[1] == 0.5)
    m.subject_to(v[2] + v[3] == 0.5)

    def phase(a, b):
        mix, act = a + 2.6738 * b, 0.374 * a + b
        return (
            (dm.log(a / (a + b)) + dm.log(a / (a + 0.095173 * b))) * a
            + (dm.log(b / (a + b)) + dm.log(b / (0.30384 * a + b))) * b
            + dm.log(mix) * mix
            + dm.log(act) * act
            + 2.6738 * dm.log(b / mix) * b
            + 0.374 * dm.log(a / act) * a
            - 3.6838 * dm.log(a) * a
            - 1.59549 * dm.log(b) * b
        )

    m.minimize(phase(v[0], v[2]) + phase(v[1], v[3]))
    r = m.solve(time_limit=60)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.bound, r.node_count)
    # MINLPLib ex6_2_14's optimum.
    assert r.objective == pytest.approx(-0.6953579346, abs=1e-5)
    assert r.bound <= -0.6953579346 + 1e-6
