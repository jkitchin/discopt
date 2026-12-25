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


def test_a_model_the_tabulation_alone_linearizes_is_adopted():
    """#2895: ``sum c_i / x_i`` over one-hot-defined ``x_i`` tabulates to an affine
    objective, so the multilinear pass has nothing left to do. Its "unchanged" answer
    was read as an abstention and the finished MILP was thrown away (``stockcycle``)."""
    values, c = (3.0, 6.0, 12.0, 36.0), (30.0, 95.0, 400.0)
    m = dm.Model("one_hot_ratio")
    x = [m.continuous(f"x{i}", lb=3, ub=36) for i in range(3)]
    for i in range(3):
        z = [m.binary(f"z{i}_{k}") for k in range(4)]
        m.subject_to(dm.sum([v * b for v, b in zip(values, z, strict=True)]) - x[i] == 0)
        m.subject_to(dm.sum(z) == 1)
    m.subject_to(dm.sum(x) <= 45)
    m.minimize(dm.sum([ci / xi for ci, xi in zip(c, x, strict=True)]))
    assert _exact_binary_multilinear_milp(m) is not None

    best = min(
        sum(ci / vi for ci, vi in zip(c, v, strict=True))
        for v in itertools.product(values, repeat=3)
        if sum(v) <= 45
    )
    r = m.solve(time_limit=30)
    assert "milp" in r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(best, abs=1e-6)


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


# ── Tangent rows of the convex rows, added to the exact MILP ──────────────

from discopt._point_eval import compile_point_fn  # noqa: E402
from discopt._relax import convex_tangent_rows as ctr  # noqa: E402


def _coupled_like(n: int = 10, k: int = 5, budget: float = 5.5):
    """Pick k of n under a coupling-dominated PSD quadratic, ``(a.b)^2`` plus a small
    diagonal. Fortet's LP loses the coupling (``z_ij >= b_i + b_j - 1`` is slack at
    ``b = 1/2``); the convex relaxation keeps it, so the tangent rows bind."""
    rng = np.random.default_rng(3)
    a = rng.uniform(0.5, 1.5, size=n)
    kin = np.outer(a, a) + 0.05 * np.eye(n)
    merit = rng.uniform(1.0, 10.0, size=n)
    m = dm.Model("coupled")
    b = m.binary("b", shape=(n,))
    q = None
    for i in range(n):
        for j in range(n):
            t = 0.5 * kin[i, j] * b[i] * b[j]
            q = t if q is None else q + t
    m.subject_to(q <= budget)
    m.subject_to(dm.sum(b) == k)
    m.maximize(dm.sum(merit * b))
    return m, kin, merit


def _tangent_milp(n: int = 10, k: int = 5, budget: float = 5.5):
    m, kin, merit = _coupled_like(n, k, budget)
    milp = bml.reformulate_binary_multilinear(m)
    assert milp is not m
    n_before = len(milp._constraints)
    report = ctr.add_convex_tangent_rows(m, milp, nlp_solver="pounce", max_wall_time=60.0)
    return m, milp, kin, merit, report, milp._constraints[n_before:]


def _feasible_points(kin, n, k, budget):
    for sel in itertools.combinations(range(n), k):
        x = np.zeros(n)
        x[list(sel)] = 1.0
        if 0.5 * x @ kin @ x <= budget + 1e-9:
            yield x


def test_tangent_rows_cut_no_feasible_point():
    n, k, budget = 10, 5, 5.5
    m, milp, kin, _, report, rows = _tangent_milp(n, k, budget)
    assert report.rows >= 1 and len(rows) == report.rows, report
    n_flat = sum(v.size for v in milp._variables)
    fns = [(compile_point_fn(c.body, milp), c.sense) for c in rows]
    checked = 0
    for x in _feasible_points(kin, n, k, budget):
        full = np.zeros(n_flat)
        full[:n] = x  # the original columns come first in the reform
        for fn, sense in fns:
            val = float(np.asarray(fn(full)).reshape(()))
            assert (val <= 0.0) if sense == "<=" else (val >= 0.0), (x, val)
            checked += 1
    assert checked > 0, "no feasible point was sampled"


def _lp_bound(model):
    from discopt.transformations import get

    relaxed = get("core.relax_integrality").create_using(model)
    r = relaxed.solve(time_limit=60)
    assert r.status == "optimal", r.status
    return float(r.objective)


def test_tangent_rows_tighten_the_lp_and_keep_the_optimum():
    n, k, budget = 10, 5, 5.5
    m, _, _ = _coupled_like(n, k, budget)
    plain = bml.reformulate_binary_multilinear(m)
    _, milp, kin, merit, report, _ = _tangent_milp(n, k, budget)
    assert report.rows >= 1
    best = _brute_force(kin, merit, k, budget)
    without, with_rows = _lp_bound(plain), _lp_bound(milp)
    # maximize: a relaxation bound is an upper bound; tighter means smaller.
    assert with_rows >= best - 1e-7, "the rows cut off the optimum"
    assert with_rows < without - 0.5, (
        without,
        with_rows,
    )  # measured 33.758 -> 30.094 (optimum 28.284)
    r = milp.solve(time_limit=60)
    assert r.status == "optimal" and abs(r.objective - best) <= 1e-6


def test_a_nonconvex_row_gets_no_tangent():
    mm = dm.Model("indefinite")
    b = mm.binary("b", shape=(4,))
    mm.subject_to(b[0] * b[1] - b[2] * b[3] <= 0.5)
    mm.maximize(dm.sum(b))
    milp = bml.reformulate_binary_multilinear(mm)
    report = ctr.add_convex_tangent_rows(mm, milp, nlp_solver="pounce", max_wall_time=60.0)
    assert report.rows == 0 and report.reason == "no certified-convex nonlinear row"


def test_the_opt_out_adds_no_tangent_rows(monkeypatch):
    calls = []
    real = ctr.add_convex_tangent_rows

    def spy(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(ctr, "add_convex_tangent_rows", spy)
    monkeypatch.setenv("DISCOPT_BML_CONVEX_TANGENT_ROWS", "0")
    m, _, _ = _coupled_like()
    m.solve(time_limit=60)
    assert calls == []
    monkeypatch.setenv("DISCOPT_BML_CONVEX_TANGENT_ROWS", "1")
    m2, _, _ = _coupled_like()
    m2.solve(time_limit=60)
    assert calls == [1]


def test_a_finite_domain_milp_gets_no_tangent_rows(monkeypatch):
    """The tabulation's LP already beats the convex relaxation (tls2-tls12)."""
    calls = []
    real = ctr.add_convex_tangent_rows

    def spy(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(ctr, "add_convex_tangent_rows", spy)
    m = _trim_loss_like()
    milp = _exact_binary_multilinear_milp(m)
    assert milp is not None and milp._bml_from_finite_domain
    r = m.solve(time_limit=60)
    assert r.status == "optimal"
    assert calls == []


def test_the_curvature_screen_refutes_a_product_row_and_keeps_a_psd_row():
    """A bilinear row's Hessian is ``[[0, 1], [1, 0]]``: refuted. A PSD quadratic
    below its side, and a concave one above its side, survive."""
    mm = dm.Model("screen")
    b = mm.binary("b", shape=(4,))
    x = mm.continuous("x", shape=(2,), lb=-2.0, ub=3.0)
    mm.subject_to(b[0] * b[1] + b[2] <= 1.5)  # 0: bilinear, refuted
    mm.subject_to(x[0] ** 2 + x[0] * x[1] + x[1] ** 2 <= 4.0)  # 1: PSD, kept
    mm.subject_to(-(x[0] ** 2) - x[1] ** 2 >= -5.0)  # 2: concave >=, kept
    mm.subject_to(x[0] ** 2 - x[1] ** 2 <= 1.0)  # 3: indefinite, refuted
    mm.subject_to(x[0] ** 2 >= 0.25)  # 4: convex >= (nonconvex side), refuted
    mm.subject_to(dm.sum(b) + x[0] <= 3.0)  # 5: linear, not a candidate
    mm.maximize(dm.sum(b) + x[0])
    rows = ctr.nonlinear_inequality_rows(mm)
    assert rows == [0, 1, 2, 3, 4]
    assert ctr.curvature_screen(mm, rows) == [1, 2]


def test_the_curvature_screen_keeps_every_coupled_row():
    m, _, _ = _coupled_like()
    rows = ctr.nonlinear_inequality_rows(m)
    assert rows and ctr.curvature_screen(m, rows) == rows


def test_a_refuted_model_skips_the_convexity_classification(monkeypatch):
    """The dispatch classification costs seconds on one large row; a model whose
    every nonlinear row the screen refutes must not pay it for a tangent."""
    import discopt.solver as solver_mod

    calls = []
    real = solver_mod._classify_model_convexity

    def spy(model, *a, **kw):
        calls.append(len(model._constraints))
        return real(model, *a, **kw)

    monkeypatch.setattr(solver_mod, "_classify_model_convexity", spy)
    mm = dm.Model("indefinite")
    b = mm.binary("b", shape=(4,))
    mm.subject_to(b[0] * b[1] - b[2] * b[3] <= 0.5)
    mm.maximize(dm.sum(b))
    r = mm.solve(time_limit=60)
    assert r.status == "optimal"
    assert calls == [], calls
    # An exactly quadratic PSD row is proved by its Hessian: still no classification,
    # and the row is added.
    added = []
    real_add = ctr.add_convex_tangent_rows

    def add_spy(*a, **kw):
        rep = real_add(*a, **kw)
        added.append(rep.rows)
        return rep

    monkeypatch.setattr(ctr, "add_convex_tangent_rows", add_spy)
    m, _, _ = _coupled_like()
    m.solve(time_limit=60)
    assert calls == [] and added == [1], (calls, added)


def test_the_exact_quadratic_proof():
    """A PSD quadratic below its side and a concave one above it are proved; an
    indefinite, a singular, a wrong-side and a non-quadratic row are not."""
    mm = dm.Model("exact")
    x = mm.continuous("x", shape=(3,), lb=-2.0, ub=3.0)
    mm.subject_to(x[0] ** 2 + x[0] * x[1] + x[1] ** 2 + x[2] <= 4.0)  # 0: PD, proved
    mm.subject_to(-(x[0] ** 2) - x[1] ** 2 - x[2] ** 2 >= -5.0)  # 1: concave >=, proved
    mm.subject_to(x[0] ** 2 - x[1] ** 2 <= 1.0)  # 2: indefinite
    mm.subject_to((x[0] + x[1]) ** 2 <= 1.0)  # 3: PSD but singular: not proved here
    mm.subject_to(x[0] ** 2 + x[1] ** 2 >= 0.25)  # 4: convex on the wrong side
    mm.subject_to(x[0] ** 4 + x[1] ** 2 <= 2.0)  # 5: not quadratic
    mm.minimize(dm.sum(x))
    rows = ctr.nonlinear_inequality_rows(mm)
    assert rows == [0, 1, 2, 3, 4, 5]
    assert ctr.exact_quadratic_convex_rows(mm, rows) == [0, 1]


def test_exact_quadratic_curvature():
    """A definite constant Hessian proves the global verdict; a singular, an
    indefinite and a non-quadratic expression prove nothing (``None``)."""
    mm = dm.Model("curv")
    x = mm.continuous("x", shape=(3,), lb=-2.0, ub=3.0)
    mm.minimize(dm.sum(x))
    f = ctr.exact_quadratic_curvature
    assert f(x[0] ** 2 + x[0] * x[1] + x[1] ** 2 + 3.0 * x[2], mm) == "convex"
    assert f(-(x[0] ** 2) - x[1] ** 2 + x[0] * x[1], mm) == "concave"
    assert f(x[0] ** 2 - x[1] ** 2, mm) is None
    assert f((x[0] + x[1]) ** 2, mm) is None
    assert f(x[0] ** 4 + x[1] ** 2, mm) is None
    assert f(x[0] + 2.0 * x[1], mm) is None


def _dcp_walks(monkeypatch, flag: str):
    """The expressions the relaxation build's DCP check walks, and the build."""
    import discopt._relax.convexity as cvx
    from discopt._relax.uniform_relax import build_uniform_relaxation

    monkeypatch.setenv("DISCOPT_DCP_EXACT_QUADRATIC", flag)
    from discopt._relax.convexity.rules import classify_expr as orig

    walked = []

    def spy(expr, *a, **k):
        walked.append(expr)
        return orig(expr, *a, **k)

    monkeypatch.setattr(cvx, "classify_expr", spy)
    mm = dm.Model("lift")
    x = mm.continuous("x", shape=(3,), lb=-2.0, ub=3.0)
    mm.subject_to(x[0] ** 2 + x[0] * x[1] + 2.0 * x[1] ** 2 + x[1] * x[2] + x[2] ** 2 <= 4.0)
    mm.minimize(x[0] - x[1] + x[2])
    return walked, build_uniform_relaxation(mm)


def test_the_relaxation_dcp_check_proves_a_quadratic_without_the_walk(monkeypatch):
    """#2487: the convex-lift certificate proves a definite quadratic by its
    Hessian (``pedigree_ex485``'s row: 5.4 s walked, ~0.03 s proved); ``=0`` walks
    it again, and both verdicts give the same relaxation."""
    walked_on, on = _dcp_walks(monkeypatch, "1")
    walked_off, off = _dcp_walks(monkeypatch, "0")
    assert walked_on == [] and len(walked_off) == 1, (walked_on, walked_off)
    assert len(on.composite_multivar_specs) == len(off.composite_multivar_specs) == 1
    assert (on.n_aux, len(on.coverage)) == (off.n_aux, len(off.coverage))
