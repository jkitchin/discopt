"""#2487: convex models with an exact pure-MILP form are solved as that MILP.

Three gaps kept MINLPLib's ``pedigree_*`` and ``tls*`` off the exact linearization
(#187) and on the convex LP/NLP-BB route, where every fixed NLP is a yes/no
evaluation of the master's integer point and no incumbent was found at 30 s:

* a fixed column inside a binary product (``b*x``, ``x**2`` with ``x.fx = 0``) was
  read as a repeated non-binary factor;
* a sum of ``N`` products cost ``O(N**2)`` to expand, and the 6,000-row cap and the
  two-sided Fortet encoding refused the family's sizes;
* ``sqrt(i*x)`` of unary-encoded discrete columns is not a polynomial at all.

And the convex route claimed such a model before the linearization was asked.
"""

from __future__ import annotations

import itertools
import os

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import binary_multilinear_reform as bml
from discopt._relax.finite_domain_substitution import substitute_finite_domain
from discopt._relax.quadratic_form import extract_quadratic_support
from discopt.solver import _exact_binary_multilinear_milp

pytestmark = pytest.mark.unit


# ── A pedigree-shaped model: pick k of n, convex quadratic budget ──────────


def _pedigree_like(n: int = 8, k: int = 4, budget: float = 5.0):
    rng = np.random.default_rng(7)
    a = rng.uniform(0.0, 0.6, size=(n, n))
    kin = np.triu(a, 1)
    kin = kin + kin.T + np.eye(n) * 2.0  # diagonally dominant: positive definite
    merit = rng.uniform(1.0, 10.0, size=n)
    m = dm.Model("pedigree_like")
    b = m.binary("b", shape=(n,))
    z = m.continuous("z", lb=0.0, ub=0.0)  # a fixed column, as the .nl files write
    q = None
    for i in range(n):
        for j in range(n):
            if kin[i, j] != 0.0:
                t = 0.5 * kin[i, j] * b[i] * b[j]
                q = t if q is None else q + t
    q = q + b[0] * z + z**2
    m.subject_to(q <= budget)
    m.subject_to(dm.sum(b) == k)
    m.maximize(dm.sum(merit * b))
    return m, kin, merit


def _brute_force(kin, merit, k, budget):
    best = None
    n = len(merit)
    for sel in itertools.combinations(range(n), k):
        x = np.zeros(n)
        x[list(sel)] = 1.0
        if 0.5 * x @ kin @ x <= budget + 1e-9:
            v = float(merit @ x)
            best = v if best is None else max(best, v)
    return best


def test_a_fixed_column_is_a_constant_in_a_binary_product():
    """Before #2487 ``z**2`` with ``z`` fixed raised "repeated non-binary factor"
    and the whole model was left on the convex route."""
    m, _, _ = _pedigree_like()
    out = bml.reformulate_binary_multilinear(m)
    assert out is not m, "the pass abstained on a fixed column"


def test_one_sided_fortet_rows_for_a_less_equal_row_with_positive_products():
    m, _, _ = _pedigree_like()
    out = bml.reformulate_binary_multilinear(m)
    with_aux = [c for c in out._constraints if "_bml_z" in str(c.body)]
    lower = [c for c in with_aux if c.sense == ">="]
    upper = [c for c in with_aux if c.sense == "<="]
    n_products = sum(1 for v in out._variables if v.name.startswith("_bml_z"))
    assert n_products > 0
    assert len(lower) == n_products, "every product needs its lower Fortet row"
    assert len([c for c in upper if c.body is not None]) <= 1, (
        "a <= row with positive coefficients needs no z <= b_i rows "
        "(at most the original quadratic row mentions an aux on the <= side)"
    )
    os.environ["DISCOPT_BML_ONE_SIDED_FORTET"] = "0"
    try:
        both = bml.reformulate_binary_multilinear(m)
    finally:
        del os.environ["DISCOPT_BML_ONE_SIDED_FORTET"]
    assert len(both._constraints) == len(out._constraints) + 2 * n_products


def test_the_convex_route_steps_aside_and_the_milp_is_exact():
    m, kin, merit = _pedigree_like()
    expected = _brute_force(kin, merit, 4, 5.0)
    assert expected is not None
    assert _exact_binary_multilinear_milp(m) is not None
    r = m.solve(time_limit=60)
    assert r.status == "optimal"
    assert "milp" in (r.algorithm_route or "")
    assert "lp_nlp_bb" not in (r.algorithm_route or "")
    assert r.objective == pytest.approx(expected, abs=1e-6)


def test_the_opt_out_keeps_the_convex_route(monkeypatch):
    monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_EXACT_MILP_FIRST", "0")
    m, kin, merit = _pedigree_like()
    r = m.solve(time_limit=60)
    assert "mip-nlp" in (r.algorithm_route or "")
    expected = _brute_force(kin, merit, 4, 5.0)
    assert r.objective == pytest.approx(expected, abs=1e-6)


def test_the_cache_is_dropped_when_the_rows_change():
    m, _, _ = _pedigree_like()
    first = _exact_binary_multilinear_milp(m)
    assert first is not None
    assert _exact_binary_multilinear_milp(m) is first
    b = m._variables[0]
    m.subject_to(b[0] + b[1] <= 1)
    assert _exact_binary_multilinear_milp(m) is not first


# ── A trim-loss-shaped model: sqrt of unary-encoded squares ────────────────


def _trim_loss_like():
    """``sqrt(i*x) = (m+1)(n+1)`` with ``i = (m+1)**2``, ``x = (n+1)**2``, each
    unary-encoded over an at-most-one group, as MINLPLib's ``tls*`` write it."""
    m = dm.Model("trim_like")
    u = m.binary("u", shape=(3,))  # m in {0, 1, 2, 3}
    w = m.binary("w", shape=(2,))  # n in {0, 1, 2}
    i = m.integer("i", lb=1, ub=100)
    x = m.continuous("x", lb=1.0, ub=50.0)
    m.subject_to(i - 3 * u[0] - 8 * u[1] - 15 * u[2] == 1)
    m.subject_to(x - 3 * w[0] - 8 * w[1] == 1)
    m.subject_to(u[0] + u[1] + u[2] <= 1)
    m.subject_to(w[0] + w[1] <= 1)
    m.subject_to(dm.sqrt(i * x) >= 7)
    m.minimize(u[0] + 2 * u[1] + 3 * u[2] + 1.5 * w[0] + 3 * w[1])
    return m


def _trim_brute_force():
    best = None
    for mi in range(4):
        for ni in range(3):
            if (mi + 1) * (ni + 1) >= 7 - 1e-9:
                v = mi + 1.5 * ni
                best = v if best is None else min(best, v)
    return best


def test_sqrt_of_unary_encoded_columns_is_tabulated_exactly():
    m = _trim_loss_like()
    s = substitute_finite_domain(m)
    assert s is not m and getattr(s, "_finite_domain_terms", 0) == 1
    # Every assignment that satisfies the encoding rows evaluates the same.
    from discopt._point_eval import evaluate_at

    row_o = m._constraints[-1].body
    row_s = s._constraints[-1].body
    checked = 0
    for mi in range(4):
        for ni in range(3):
            xv = np.zeros(sum(v.size for v in m._variables))
            if mi:
                xv[mi - 1] = 1.0
            if ni:
                xv[3 + ni - 1] = 1.0
            xv[5] = (mi + 1) ** 2
            xv[6] = (ni + 1) ** 2
            a = float(np.asarray(evaluate_at(row_o, m, xv)).reshape(()))
            b = float(np.asarray(evaluate_at(row_s, s, xv)).reshape(()))
            assert a == pytest.approx(b, abs=1e-9), (mi, ni, a, b)
            checked += 1
    assert checked == 12


def test_the_trim_loss_model_solves_as_an_exact_milp():
    m = _trim_loss_like()
    assert _exact_binary_multilinear_milp(m) is not None
    r = m.solve(time_limit=60)
    assert r.status == "optimal"
    assert "milp" in (r.algorithm_route or "")
    assert r.objective == pytest.approx(_trim_brute_force(), abs=1e-6)


def test_a_non_finite_table_entry_leaves_the_term_as_written():
    m = dm.Model("log_of_zero")
    u = m.binary("u", shape=(2,))
    v = m.continuous("v", lb=0.0, ub=10.0)
    m.subject_to(v - 2 * u[0] - 5 * u[1] == 0)  # v = 0 when no u is set
    m.subject_to(u[0] + u[1] <= 1)
    m.subject_to(dm.log(v + 0.0) >= 0.5)
    m.minimize(u[0] + u[1])
    assert substitute_finite_domain(m) is m


def test_a_continuous_column_in_the_term_is_out_of_scope():
    m = _trim_loss_like()
    y = m.continuous("y", lb=1.0, ub=2.0)
    m.subject_to(dm.sqrt(m._variables[2] * y) >= 1)
    s = substitute_finite_domain(m)
    assert s is not m
    assert s._constraints[-1] is m._constraints[-1], "a term with a free column was rewritten"


# ── The cone detector's allocation ─────────────────────────────────────────


def test_a_wide_support_is_refused_before_the_dense_allocation():
    m = dm.Model("wide")
    x = m.continuous("x", shape=(50,), lb=0.0, ub=1.0)
    body = x[0] * x[0]
    for i in range(1, 50):
        body = body + x[i] * x[i]
    assert extract_quadratic_support(body, m) is not None
    assert extract_quadratic_support(body, m, max_support=49) is None


# ── The flip-search heuristic is bounded by work, not only by probes ──────


def _dense_unconstrained(n: int = 14):
    """Every bit assignment feasible (the heuristic's class); every bit sits in
    many quartic monomials, so one flip probe visits many terms."""
    m = dm.Model("dense_quartic")
    b = m.binary("b", shape=(n,))
    obj = None
    for i, j, k, q in itertools.combinations(range(n), 4):
        t = ((i + 2 * j + 3 * k + 5 * q) % 7 - 3) * b[i] * b[j] * b[k] * b[q]
        obj = t if obj is None else obj + t
    m.minimize(obj)
    return m


def _search_work(reformed, max_work):
    meta = reformed._bml_heuristic
    fs = bml._FlipSearch(meta)
    used = [0]
    descend = fs.descend

    def counted(xb, budget):
        before = budget[1]
        value = descend(xb, budget)
        used[0] += before - budget[1]
        return value

    fs.descend = counted
    value, bits = fs.run(512, 2_000_000, 0, max_work)
    return used[0], value, bits, max(fs.cost.values()) * len(meta["bits"])


def test_the_flip_search_stops_at_its_work_cap():
    reformed = bml.reformulate_binary_multilinear(_dense_unconstrained())
    assert reformed._bml_heuristic, "the model must be in the heuristic's class"
    uncapped, _, _, sweep = _search_work(reformed, 0)
    cap = uncapped // 10
    assert cap > sweep, "the cap must be wider than one sweep for this to test anything"
    capped, value, bits, _ = _search_work(reformed, cap)
    assert bits is not None and value is not None
    # The cap is checked per sweep, so the overshoot is at most one sweep.
    assert capped <= cap + sweep
    assert capped < uncapped


def test_a_search_under_its_cap_is_unchanged():
    reformed = bml.reformulate_binary_multilinear(_dense_unconstrained(10))
    uncapped, v0, b0, _ = _search_work(reformed, 0)
    capped, v1, b1, _ = _search_work(reformed, uncapped + 1)
    assert (capped, v1, b1) == (uncapped, v0, b0)


def test_heuristic_incumbent_uses_the_default_cap(monkeypatch):
    seen = []
    run = bml._FlipSearch.run

    def spy(self, restarts, probes, seed, max_work=0):
        seen.append(max_work)
        return run(self, restarts, probes, seed, max_work)

    monkeypatch.setattr(bml._FlipSearch, "run", spy)
    reformed = bml.reformulate_binary_multilinear(_dense_unconstrained(8))
    assert bml.heuristic_incumbent(reformed) is not None
    assert seen == [bml._HEURISTIC_MAX_WORK]
