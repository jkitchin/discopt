"""Tests for the pure-binary multilinear exact linearization (issue #187).

The pass turns a polynomial objective over binary-valued variables into an
equivalent pure MILP (Fortet/Glover per-monomial linearization + integer-point
secant envelopes for squared integer forms) so the solver routes to the MILP
branch-and-bound instead of the spatial/JAX path whose full-DAG Jacobian XLA
compile is the ``autocorr_bern*`` wall.

Soundness gates from the issue:
- Fortet linearization exact for 0/1 products — property-tested
  ``aux == prod(binaries)`` at all integer points.
- Secant envelope exact at every attainable integer point.
- Clean fallback to the existing paths when not pure-binary-multilinear.
- Value preservation: reformulated optimum == brute-force optimum.
"""

import itertools
import os
import time

os.environ.setdefault("JAX_ENABLE_X64", "1")

import numpy as np
import pytest
from discopt import Model
from discopt._relax import binary_multilinear_reform as B

pytestmark = pytest.mark.relaxation


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------


def build_autocorr(n, K, objvar_sense=None):
    """Bernasconi low-autocorrelation instance: minimize
    ``sum_{k=1..K} (sum_i s_i s_{i+k})**2`` with ``s = 2b - 1`` and ``b`` typed
    as {0,1}-bounded INTEGER (matching ``from_nl``'s typing of MINLPLib's 0/1
    columns — the issue #187 correction). ``objvar_sense`` switches to the
    `.nl` objvar convention: ``min tau`` with ``tau <sense> E`` as a row."""
    m = Model(name=f"autocorr{n}_{K}")
    b = [m.integer(f"b{i}", lb=0, ub=1) for i in range(n)]
    s = [2 * bi - 1 for bi in b]
    E = None
    for k in range(1, K + 1):
        Ck = None
        for i in range(n - k):
            t = s[i] * s[i + k]
            Ck = t if Ck is None else Ck + t
        term = Ck * Ck
        E = term if E is None else E + term
    if objvar_sense is None:
        m.minimize(E)
    else:
        tau = m.continuous("objvar", lb=-1e20, ub=1e20)
        if objvar_sense == "==":
            m.subject_to(tau == E)
        else:
            m.subject_to(tau >= E)
        m.minimize(tau)
    return m, b


def autocorr_energy(bits, K):
    n = len(bits)
    s = [2 * x - 1 for x in bits]
    return sum(sum(s[i] * s[i + k] for i in range(n - k)) ** 2 for k in range(1, K + 1))


def brute_force_autocorr(n, K):
    return min(autocorr_energy(bits, K) for bits in itertools.product([0, 1], repeat=n))


# ---------------------------------------------------------------------------
# Property tests (issue soundness gates)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deg", [2, 3, 4, 5])
def test_fortet_aux_equals_product_at_all_integer_points(deg):
    """The Fortet rows admit exactly ``z == prod(b)`` at every binary vertex:
    the feasible z-interval [max(0, sum b - (n-1)), min b] is the singleton
    ``prod b`` for every 0/1 assignment."""
    for bits in itertools.product([0, 1], repeat=deg):
        z_lo = max(0.0, sum(bits) - (deg - 1))
        z_hi = min(bits)
        prod = float(np.prod(bits))
        assert z_lo == z_hi == prod


@pytest.mark.parametrize("lo,hi,step", [(-3, 4, 1), (-6, 6, 2), (0, 9, 3), (-5, -1, 2)])
def test_secant_envelope_exact_at_attainable_points(lo, hi, step):
    """max over grid secants ``(u+v)*y - u*v`` equals ``y**2`` exactly at every
    attainable grid point, and lies at/above the parabola in between (chords of
    a convex function) — over-approximating only where no attainable value
    exists, which tightens the relaxation without cutting any integer point."""
    secants = [(u, u + step) for u in range(lo, hi, step)]
    for y in range(lo, hi + 1, step):
        env = max((u + v) * y - u * v for u, v in secants)
        assert env == y * y
    for y in np.linspace(lo, hi, 37):
        env = max((u + v) * y - u * v for u, v in secants)
        assert env >= y * y - 1e-9


def test_expansion_matches_direct_evaluation_at_all_vertices():
    """The multilinear expansion is exact at every binary vertex."""
    n, K = 6, 5
    m, b = build_autocorr(n, K)
    ctx = B._ExpandCtx()
    poly = B._expand_to_multilinear(m._objective.expression, ctx)
    pos = {bv._index: i for i, bv in enumerate(b)}
    for bits in itertools.product([0, 1], repeat=n):
        val = sum(c * np.prod([bits[pos[vi]] for vi, _ in mono]) for mono, c in poly.items())
        assert abs(val - autocorr_energy(bits, K)) < 1e-9


# ---------------------------------------------------------------------------
# Value preservation (reformulated MILP optimum == brute force)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,K", [(6, 5), (8, 7)])
def test_reformulated_optimum_matches_brute_force(n, K):
    ref = brute_force_autocorr(n, K)
    m, _ = build_autocorr(n, K)
    m2 = B.reformulate_binary_multilinear(m)
    assert m2 is not m
    res = m2.solve(time_limit=120, nlp_solver="simplex", presolve=False)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(ref, abs=1e-5)


@pytest.mark.parametrize("row_sense", ["==", ">="])
def test_objvar_defining_row_form(row_sense):
    """The `.nl` objvar convention (objective = bare free var pinned by one
    defining row) is recognized and secant-encoded through the row."""
    n, K = 6, 5
    ref = brute_force_autocorr(n, K)
    m, _ = build_autocorr(n, K, objvar_sense=row_sense)
    m2 = B.reformulate_binary_multilinear(m)
    assert m2 is not m
    assert any(v.name.startswith("_bml_t") for v in m2._variables), (
        "expected the defining row's squares to be secant-encoded"
    )
    res = m2.solve(time_limit=120, nlp_solver="simplex", presolve=False)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(ref, abs=1e-5)


def test_maximize_sense_preserved():
    m = Model()
    b = [m.integer(f"b{i}", lb=0, ub=1) for i in range(4)]
    m.maximize(3 * b[0] * b[1] * b[2] - 2 * b[1] * b[2] * b[3] + b[0] - b[3])
    ref = max(
        3 * v[0] * v[1] * v[2] - 2 * v[1] * v[2] * v[3] + v[0] - v[3]
        for v in itertools.product([0, 1], repeat=4)
    )
    m2 = B.reformulate_binary_multilinear(m)
    assert m2 is not m
    res = m2.solve(time_limit=60, nlp_solver="simplex", presolve=False)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(ref, abs=1e-5)


def test_wrong_direction_square_falls_back_to_flat_and_stays_exact():
    """A square whose objective pressure points the wrong way (maximizing
    ``+E**2`` / minimizing ``-E**2``) must NOT be secant-encoded (the epigraph
    would be unsound) — it flat-expands and the optimum stays exact."""
    for sense in ("min", "max"):
        m = Model()
        b = [m.integer(f"b{i}", lb=0, ub=1) for i in range(4)]
        s = [2 * bi - 1 for bi in b]
        C = s[0] * s[1] + s[1] * s[2] + s[2] * s[3]
        E = C * C
        vals = [
            (lambda sv: (sv[0] * sv[1] + sv[1] * sv[2] + sv[2] * sv[3]) ** 2)(
                [2 * v[0] - 1, 2 * v[1] - 1, 2 * v[2] - 1, 2 * v[3] - 1]
            )
            for v in itertools.product([0, 1], repeat=4)
        ]
        if sense == "max":
            m.maximize(E)
            ref = max(vals)
        else:
            m.minimize(-E)
            ref = -max(vals)
        m2 = B.reformulate_binary_multilinear(m)
        assert m2 is not m
        assert not any(v.name.startswith("_bml_t") for v in m2._variables)
        res = m2.solve(time_limit=60, nlp_solver="simplex", presolve=False)
        assert res.status == "optimal"
        assert res.objective == pytest.approx(ref, abs=1e-5)


# ---------------------------------------------------------------------------
# Clean fallback (the pass must abstain, never mis-rewrite)
# ---------------------------------------------------------------------------


def test_mixed_continuous_factor_not_fired(monkeypatch):
    m = Model()
    b = [m.integer(f"b{i}", lb=0, ub=1) for i in range(2)]
    x = m.continuous("x", lb=0, ub=2)
    m.minimize(b[0] * b[1] * x + x)
    # The cheap witness sees the all-binary subterm ``b0*b1`` at degree 2 (#1619)
    # but the pass still abstains: the monomial ``b0*b1*x`` has a continuous factor.
    assert B.has_binary_multilinear_work(m)
    assert B.reformulate_binary_multilinear(m) is m
    monkeypatch.setenv(B.BINARY_QUADRATIC_MILP_ENV, "0")
    assert not B.has_binary_multilinear_work(m)
    assert B.reformulate_binary_multilinear(m) is m


def test_binary_quadratic_not_fired_under_the_legacy_threshold(monkeypatch):
    """``DISCOPT_BINARY_QUADRATIC_MILP=0``: degree-2-only binary models keep the
    spatial path (the pre-#1619 behaviour)."""
    monkeypatch.setenv(B.BINARY_QUADRATIC_MILP_ENV, "0")
    m = Model()
    b = [m.integer(f"b{i}", lb=0, ub=1) for i in range(3)]
    m.minimize(b[0] * b[1] + b[1] * b[2] - b[0])
    assert not B.has_binary_multilinear_work(m)
    assert B.reformulate_binary_multilinear(m) is m


def test_binary_quadratic_fires_by_default():
    """#1619 C-01b: a binary QP is linearized exactly and solved as a MILP."""
    m = Model()
    b = [m.integer(f"b{i}", lb=0, ub=1) for i in range(3)]
    m.minimize(b[0] * b[1] + b[1] * b[2] - b[0])
    assert B.has_binary_multilinear_work(m)
    r = B.reformulate_binary_multilinear(m)
    assert r is not m
    assert len(r._variables) > len(m._variables)
    # Exact: every bit assignment keeps its objective, so the optimum is -1.
    best = min(x0 * x1 + x1 * x2 - x0 for x0, x1, x2 in itertools.product([0, 1], repeat=3))
    res = m.solve()
    assert res.status == "optimal"
    assert res.objective == pytest.approx(best)


def test_general_integer_factor_not_fired():
    m = Model()
    b = [m.integer(f"b{i}", lb=0, ub=1) for i in range(2)]
    w = m.integer("w", lb=0, ub=3)
    m.minimize(b[0] * b[1] * w)
    assert B.reformulate_binary_multilinear(m) is m


def test_transcendental_not_fired():
    import discopt.modeling as dm

    m = Model()
    b = [m.integer(f"b{i}", lb=0, ub=1) for i in range(3)]
    m.minimize(dm.exp(b[0] * b[1] * b[2]))
    assert not B.has_binary_multilinear_work(m)
    assert B.reformulate_binary_multilinear(m) is m


def test_mixed_model_with_binary_witness_still_abstains():
    """Gate sees an all-binary cubic witness, but the model also carries a
    continuous factor in another degree>=2 monomial — the whole pass must
    abstain (partial rewrites are not exactness-preserving)."""
    m = Model()
    b = [m.integer(f"b{i}", lb=0, ub=1) for i in range(3)]
    x = m.continuous("x", lb=0, ub=2)
    m.minimize(b[0] * b[1] * b[2] + b[0] * x)
    assert B.has_binary_multilinear_work(m)
    assert B.reformulate_binary_multilinear(m) is m


def test_binary_square_in_constraint_collapses_to_linear():
    """``b*b`` in a constraint collapses to ``b`` (b**2 == b), so the rebuilt
    model is genuinely pure-MILP and the optimum is preserved."""
    m = Model()
    b = [m.integer(f"b{i}", lb=0, ub=1) for i in range(3)]
    x = m.continuous("x", lb=0, ub=2)
    m.subject_to(b[0] * b[0] + x <= 1.5)
    m.minimize(b[0] * b[1] * b[2] - 2 * b[0] - x)
    m2 = B.reformulate_binary_multilinear(m)
    assert m2 is not m
    from discopt._relax.problem_classifier import ProblemClass, classify_problem
    from discopt._relax.term_classifier import classify_nonlinear_terms

    nl = classify_nonlinear_terms(m2)
    assert not (nl.bilinear or nl.trilinear or nl.multilinear or nl.monomial or nl.general_nl)
    assert classify_problem(m2) == ProblemClass.MILP
    # b0=1 forces x <= 0.5; with b1*b2 = 0 the objective is -2 - 0.5 = -2.5
    # (b0=0 allows x=1.5 but only reaches -1.5). Verified by enumeration.
    ref = min(
        v0 * v1 * v2 - 2 * v0 - min(2.0, 1.5 - v0 * v0)
        for v0, v1, v2 in itertools.product([0, 1], repeat=3)
    )
    res = m2.solve(time_limit=60, nlp_solver="simplex", presolve=False)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(ref, abs=1e-5)
    assert res.objective == pytest.approx(-2.5, abs=1e-5)


def test_deterministic_rebuild():
    m1, _ = build_autocorr(8, 7)
    m2, _ = build_autocorr(8, 7)
    r1 = B.reformulate_binary_multilinear(m1)
    r2 = B.reformulate_binary_multilinear(m2)
    assert [v.name for v in r1._variables] == [v.name for v in r2._variables]
    assert len(r1._constraints) == len(r2._constraints)
    assert repr(r1._objective.expression) == repr(r2._objective.expression)


# ---------------------------------------------------------------------------
# End-to-end: default solve() fires the pass and clears the wall (regression)
# ---------------------------------------------------------------------------


def test_autocorr_end_to_end_certifies_within_budget(caplog, monkeypatch):
    """Issue #187 acceptance shape: an autocorr instance certifies quickly on
    a default solve. Before the pass this model burned the whole budget on the
    spatial/JAX path (n=8 dense: >60 s, no certificate); with it, the MILP
    route certifies the brute-force optimum in seconds."""
    import logging

    # An unconstrained Boolean/multilinear objective: the exact Boolean elimination
    # route would solve it before the path under test, so pin that route off.
    monkeypatch.setenv("DISCOPT_BOOLEAN_ELIMINATION", "0")
    n, K = 8, 7
    ref = brute_force_autocorr(n, K)
    m, _ = build_autocorr(n, K)
    t0 = time.time()
    with caplog.at_level(logging.INFO, logger="discopt.solver"):
        res = m.solve(time_limit=120)
    wall = time.time() - t0
    assert any("binary-multilinear linearization" in r.message for r in caplog.records), (
        "the exact linearization did not auto-fire on a default solve"
    )
    assert res.status == "optimal"
    assert res.objective == pytest.approx(ref, abs=1e-5)
    assert wall < 60, f"autocorr n=8 took {wall:.1f}s — the #187 wall is back"


def test_from_nl_round_trip_fires_and_certifies(tmp_path):
    """The real target path: a `.nl`-loaded model ({0,1} INTEGER typing,
    left-associative sum chains from reconstruction) must pass the gate,
    secant-encode its squares, and certify the brute-force optimum."""
    n, K = 6, 5
    from discopt.modeling.core import from_nl

    ref = brute_force_autocorr(n, K)
    m, _ = build_autocorr(n, K)
    path = str(tmp_path / "autocorr.nl")
    m.to_nl(path)
    loaded = from_nl(path)
    assert all(v.var_type.value == "integer" for v in loaded._variables)
    assert B.has_binary_multilinear_work(loaded)
    m2 = B.reformulate_binary_multilinear(loaded)
    assert m2 is not loaded
    assert any(v.name.startswith("_bml_t") for v in m2._variables)
    res = loaded.solve(time_limit=120)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(ref, abs=1e-5)


# ---------------------------------------------------------------------------
# Incumbent seeding: warm-start mapping + local-search heuristic
# ---------------------------------------------------------------------------


def _flat_point_satisfies_model(m2, x):
    """Every constraint row of the reformed model holds at the extended point."""
    from discopt._relax.binary_multilinear_reform import _ExpandCtx

    offs = {}
    off = 0
    for v in m2._variables:
        offs[v._index] = off
        off += v.size
    for c in m2._constraints:
        ctx = _ExpandCtx()
        poly = B._expand_to_multilinear(c.body, ctx)
        val = 0.0
        for mono, coef in poly.items():
            term = coef
            for vi, el in mono:
                term *= x[offs[vi] + el]
            val += term
        if c.sense == "==":
            assert abs(val - c.rhs) < 1e-9, f"{c.name}: {val} != {c.rhs}"
        elif c.sense == "<=":
            assert val <= c.rhs + 1e-9
        else:
            assert val >= c.rhs - 1e-9


@pytest.mark.parametrize("objvar_sense", [None, "=="])
def test_extend_initial_point_satisfies_all_reform_rows(objvar_sense):
    """The aux extension of any binary point (z = prod b, y = E(b), t = y**2,
    tau = E) satisfies every Fortet, link, and secant row exactly — so the
    Rust driver's validation accepts it and the seed's objective equals the
    original objective at that point."""
    n, K = 6, 5
    m, _ = build_autocorr(n, K, objvar_sense=objvar_sense)
    m2 = B.reformulate_binary_multilinear(m)
    n0 = m2._bml_n_orig_flat
    rng = np.random.RandomState(7)
    for _ in range(10):
        bits = rng.randint(0, 2, size=n).astype(float)
        x0 = np.zeros(n0)
        x0[:n] = bits
        if objvar_sense is not None:
            x0[n] = autocorr_energy([int(v) for v in bits], K)  # tau = E(b)
        x = B.extend_initial_point(m2, x0)
        assert x is not None and x.size == sum(v.size for v in m2._variables)
        _flat_point_satisfies_model(m2, x)


def test_extend_initial_point_rejects_fractional_binary():
    m, _ = build_autocorr(5, 4)
    m2 = B.reformulate_binary_multilinear(m)
    x0 = np.full(m2._bml_n_orig_flat, 0.5)
    assert B.extend_initial_point(m2, x0) is None


def test_heuristic_incumbent_finds_good_point_deterministically():
    n, K = 10, 9
    ref = brute_force_autocorr(n, K)
    m, _ = build_autocorr(n, K)
    m2 = B.reformulate_binary_multilinear(m)
    x1 = B.heuristic_incumbent(m2)
    x2 = B.heuristic_incumbent(m2)
    assert x1 is not None
    np.testing.assert_array_equal(x1, x2)  # deterministic
    _flat_point_satisfies_model(m2, x1)
    meta = m2._bml_heuristic
    xb = {j: x1[j] for j in meta["bits"]}
    for jf, vf in meta["fixed"]:
        xb[jf] = vf
    val = B._heuristic_value(meta, xb)
    assert val == pytest.approx(ref, abs=1e-9), "local search should nail n=10"


def test_heuristic_gated_off_with_extra_constraints():
    """An extra constraint on the bits breaks the every-assignment-feasible
    argument — the heuristic must not run on such a model."""
    m = Model()
    b = [m.integer(f"b{i}", lb=0, ub=1) for i in range(4)]
    s = [2 * bi - 1 for bi in b]
    C = s[0] * s[1] + s[1] * s[2] + s[2] * s[3]
    m.subject_to(b[0] + b[1] <= 1)
    m.minimize(C * C)
    m2 = B.reformulate_binary_multilinear(m)
    assert m2 is not m
    assert m2._bml_heuristic is None
    assert B.heuristic_incumbent(m2) is None


def test_warm_start_reaches_milp_engine_end_to_end():
    """A user initial_solution must survive the reformulation: the reported
    objective can never be worse than the (feasible) warm start's value, even
    under a truncated search."""
    n, K = 10, 9
    ref = brute_force_autocorr(n, K)
    m, b = build_autocorr(n, K)
    # brute-force the optimal bits for the warm start
    best_bits = None
    best = None
    for mask in range(1 << n):
        bits = [(mask >> i) & 1 for i in range(n)]
        e = autocorr_energy(bits, K)
        if best is None or e < best:
            best, best_bits = e, bits
    x0 = {bv: float(v) for bv, v in zip(b, best_bits)}
    res = m.solve(time_limit=60, initial_solution=x0)
    assert res.objective is not None
    assert res.objective <= ref + 1e-6
    assert res.status in ("optimal", "feasible")


def test_seeded_solve_certifies_faster_regression():
    """n=13 dense: heuristic seeding collapses the proving phase (measured
    3.7 s -> 0.4 s). Keep a loose ceiling so a silent loss of seeding (the
    regression this guards) is caught without making the test timing-flaky."""
    n, K = 13, 12
    ref = brute_force_autocorr(n, K)
    m, _ = build_autocorr(n, K)
    t0 = time.time()
    res = m.solve(time_limit=120)
    wall = time.time() - t0
    assert res.status == "optimal"
    assert res.objective == pytest.approx(ref, abs=1e-5)
    assert wall < 30, f"n=13 took {wall:.1f}s — incumbent seeding regressed"


def test_binary_valued_integer_recognized_in_model_to_sympy():
    """{0,1}-bounded INTEGER columns count as binary in the symbolic
    recognizer layer too (issue #187 correction 1)."""
    pytest.importorskip("sympy")
    from discopt._relax.symbolic.cut_recognizer import model_to_sympy

    m = Model()
    bi = m.integer("bi", lb=0, ub=1)
    bb = m.binary("bb")
    w = m.integer("w", lb=0, ub=3)
    m.minimize(bi * bb * w)
    sm = model_to_sympy(m)
    names = {s.name for s in sm.binaries}
    assert "bi" in names and "bb" in names and "w" not in names
