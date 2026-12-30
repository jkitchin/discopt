"""Regression tests for the flow-aware integer-multilinear reformulation
(issue #707, ``DISCOPT_INTEGER_MULTILINEAR_REFORM``).

The pass exact-linearizes products of >=3 variable factors where every factor
but at most one is integer/binary-valued (declared or implied) — e.g. ex1252's
objective ``(c + 1800*x15)*x0*x3*x18`` with integer flow factors ``x0,x3`` and a
0/1 indicator ``x18``. Each integer factor is binary-expanded and the resulting
binary product is lifted to its exact hull (an n-ary AND, plus one big-M product
for the single continuous factor), replacing the loose term-wise trilinear
McCormick envelope with the per-integer-level exact envelope.

The invariant under test is **soundness**: the rewrite is an exact algebraic
identity (value-preserving), so it can only tighten — never invalidate — the dual
bound. A separate slow test locks that it lifts ex1252 off its 5134 floor.
"""

import itertools
import math
import os
import time
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.integer_product_reform import (
    extend_initial_point,
    has_integer_multilinear_reformulation_work,
    reformulate_integer_multilinear,
)
from discopt.modeling.core import BinaryOp, Constant, IndexExpression, UnaryOp, Variable

_DATA = Path(__file__).parent / "data" / "minlplib"
_EX1252_OPT = 128893.74


def _flat_offsets(model):
    off, o = {}, 0
    for v in model._variables:
        off[v._index] = o
        o += v.size
    return off, o


def _eval(expr, x, off):
    """Evaluate an expression DAG at a flat point ``x`` (offsets in ``off``)."""
    if isinstance(expr, Constant):
        return float(expr.value)
    if isinstance(expr, Variable):
        return float(x[off[expr._index]])
    if isinstance(expr, IndexExpression):
        v = getattr(expr, "variable", None) or getattr(expr, "var", None)
        idx = getattr(expr, "index", 0)
        return float(x[off[v._index] + (idx if isinstance(idx, int) else 0)])
    if isinstance(expr, UnaryOp):
        a = _eval(expr.operand, x, off)
        return {
            "neg": lambda z: -z,
            "exp": math.exp,
            "log": math.log,
            "sqrt": math.sqrt,
            "abs": abs,
        }[expr.op](a)
    if isinstance(expr, BinaryOp):
        a, b = _eval(expr.left, x, off), _eval(expr.right, x, off)
        if expr.op == "+":
            return a + b
        if expr.op == "-":
            return a - b
        if expr.op == "*":
            return a * b
        if expr.op == "/":
            return a / b if b else math.inf
        if expr.op == "**":
            return a**b
        raise ValueError(f"unhandled op {expr.op}")
    raise TypeError(type(expr))


@pytest.mark.correctness
def test_ex1252_multilinear_reform_is_value_preserving():
    """The reform must be an **exact algebraic identity** on the objective: for any
    point with integer flow factors and 0/1 indicators, the reformed objective
    (aux columns reconstructed from the originals) equals the original objective.
    This is the soundness bedrock — a mismatch would mean the rewrite changes the
    problem, not just its relaxation."""
    m = dm.from_nl(str(_DATA / "ex1252.nl"))
    r = reformulate_integer_multilinear(m)
    assert r is not m, "expected a rewritten model for ex1252"
    o_off, _ = _flat_offsets(m)
    r_off, _ = _flat_offsets(r)
    rng = np.random.default_rng(0)
    max_err = 0.0
    for _ in range(500):
        x = np.zeros(len(m._variables))
        for i in range(6):  # x0..x5 integer flow factors in {0,1,2,3}
            x[i] = rng.integers(0, 4)
        for i in range(15, 18):  # x15..x17 continuous cost slopes
            x[i] = rng.uniform(0, 80)
        for i in range(18, 21):  # x18..x20 indicators in {0,1}
            x[i] = rng.integers(0, 2)
        xf = extend_initial_point(r, x)
        assert xf is not None, "warm-start extension failed on an integer point"
        vo = _eval(m._objective.expression, x, o_off)
        vr = _eval(r._objective.expression, xf, r_off)
        max_err = max(max_err, abs(vo - vr))
    assert max_err < 1e-5, f"reform not value-preserving: max abs err {max_err}"


@pytest.mark.correctness
def test_ex1252_reform_eliminates_integer_multilinear_terms():
    """After the reform, ex1252 carries no trilinear/multilinear product terms —
    the integer-multilinear objective terms are gone. The residual nonlinearity is
    the genuine *continuous* cubic cost rows, which the pass correctly leaves for
    the spatial relaxation."""
    from discopt._relax.term_classifier import classify_nonlinear_terms

    m = dm.from_nl(str(_DATA / "ex1252.nl"))
    assert has_integer_multilinear_reformulation_work(m)
    r = reformulate_integer_multilinear(m)
    nl = classify_nonlinear_terms(r)
    assert not nl.trilinear, f"trilinear terms remain: {nl.trilinear}"
    assert not nl.multilinear, f"multilinear terms remain: {nl.multilinear}"


@pytest.mark.correctness
def test_reform_noop_on_pure_continuous_product():
    """A product with two continuous factors is a genuine continuous nonlinearity,
    not exact-linearizable — the pass must be a no-op (returns the same model) so it
    never bloats or perturbs models outside its class."""
    m = dm.Model("cont")
    x = m.continuous("x", lb=0.0, ub=5.0)
    y = m.continuous("y", lb=0.0, ub=5.0)
    z = m.continuous("z", lb=0.0, ub=5.0)
    m.minimize(x * y * z)
    assert not has_integer_multilinear_reformulation_work(m)
    assert reformulate_integer_multilinear(m) is m


@pytest.mark.correctness
def test_reform_generic_integer_trilinear_is_exact_and_sound():
    """General (non-ex1252) class check: a pure integer trilinear whose continuous
    McCormick relaxation is loose. The reform is value-preserving and the model
    solves to the true integer optimum, sound throughout.

    ``max a*b*c`` s.t. ``a+b+c <= 3`` over ``a,b,c in {0,1,2,3}`` has integer
    optimum ``1`` at ``(1,1,1)`` while the continuous hull reaches ``> 1`` — the
    gap the exact reform closes."""
    m = dm.Model("tri")
    a = m.integer("a", lb=0, ub=3)
    b = m.integer("b", lb=0, ub=3)
    c = m.integer("c", lb=0, ub=3)
    m.subject_to(a + b + c <= 3)
    m.minimize(-(a * b * c))  # maximize a*b*c

    assert has_integer_multilinear_reformulation_work(m)
    r = reformulate_integer_multilinear(m)
    assert r is not m

    # Value-preserving on the product over the integer box.
    o_off, _ = _flat_offsets(m)
    r_off, _ = _flat_offsets(r)
    for av in range(4):
        for bv in range(4):
            for cv in range(4):
                x = np.array([av, bv, cv], dtype=float)
                xf = extend_initial_point(r, x)
                assert xf is not None
                assert (
                    abs(
                        _eval(m._objective.expression, x, o_off)
                        - _eval(r._objective.expression, xf, r_off)
                    )
                    < 1e-9
                )

    os.environ["DISCOPT_INTEGER_MULTILINEAR_REFORM"] = "1"
    try:
        res = m.solve(time_limit=30)
    finally:
        os.environ.pop("DISCOPT_INTEGER_MULTILINEAR_REFORM", None)
    assert res.objective is not None
    assert res.objective >= -1.0 - 1e-4, f"incumbent {res.objective} below true optimum -1"
    if res.bound is not None and math.isfinite(res.bound):
        assert res.bound <= -1.0 + 1e-4, f"UNSOUND bound {res.bound} above true optimum -1"


@pytest.mark.slow
@pytest.mark.correctness
def test_ex1252_multilinear_reform_sound_and_lifts_bound():
    """End-to-end on ex1252: with the flag on, the dual bound is sound (<= the true
    optimum) and lifts well past the structural 5134 floor that the term-wise
    trilinear McCormick envelope plateaus at. Certification of the full instance
    additionally needs the residual continuous-cubic barrier to close (spatial
    branching); here we lock soundness + the bound lift, which is the #707 gain.

    Budget-aware adoption (#732 blocker b): on the gated-configuration class the
    reform is only adopted once the budget affords its payoff (``time_limit >=
    180`` s); below that the flag-on solve is byte-identical to flag-off (a
    separate assertion in the graduation panel). So this exercises an adopting
    budget (200 s) with the full graduation stack."""
    keys = [
        "DISCOPT_INTEGER_MULTILINEAR_REFORM",
        "DISCOPT_MULTILINEAR_COUPLING_RLT",
        "DISCOPT_DISJUNCTIVE_CONFIG_BOUND",
    ]
    for k in keys:
        os.environ[k] = "1"
    try:
        m = dm.from_nl(str(_DATA / "ex1252.nl"))
        res = m.solve(time_limit=200)
    finally:
        for k in keys:
            os.environ.pop(k, None)
    assert res.bound is not None and math.isfinite(res.bound)
    # Sound: a valid dual bound never exceeds the true optimum.
    assert res.bound <= _EX1252_OPT + 1e-2, (
        f"ex1252 multilinear-reform UNSOUND dual bound {res.bound} > optimum {_EX1252_OPT}"
    )
    # Any incumbent found is feasible (>= optimum for this minimize).
    if res.objective is not None and math.isfinite(res.objective):
        assert res.objective >= _EX1252_OPT - 1e-2
    # The tightening: the bound clears the 5134 floor the term-wise envelope stalls at.
    assert res.bound > 5134.5, (
        f"ex1252 multilinear-reform bound {res.bound} did not lift past the 5134 floor"
    )


_STACK = (
    "DISCOPT_INTEGER_MULTILINEAR_REFORM",
    "DISCOPT_MULTILINEAR_COUPLING_RLT",
    "DISCOPT_DISJUNCTIVE_CONFIG_BOUND",
)


def _set_stack(monkeypatch, on: bool) -> None:
    """The flags of the reform, on the tree in Python in both arms: the flags alone send a
    solve there, so an arm without them would be answered by another engine."""
    import discopt.solver as _solver

    monkeypatch.setattr(_solver, "_crate_declines", lambda options: "a test of the Python tree")
    for k in _STACK:
        if on:
            monkeypatch.setenv(k, "1")
        else:
            monkeypatch.delenv(k, raising=False)


@pytest.mark.slow
@pytest.mark.correctness
def test_ex1252_short_budget_declines_reform_no_regression(monkeypatch):
    """Budget-aware adoption (#732 blocker b). On the gated-configuration class the
    reform's payoff (the disjunctive floor / deep spatial recursion) cannot engage
    at a short budget, so the exact-linearization is pure per-node-LP cost there:
    measured, ex1252@60 s flag-on collapsed the tree dual 9273 -> 0 and lost the
    incumbent. The gate declines adoption below the payoff budget (180 s), and the rest
    of the solve then gets the model it gets without the flags.

    This looks at that model, where the test used to compare two solves of 70 s each, and
    ``test_short_budget_solve_is_the_same_with_the_flags`` compares whole solves of a
    smaller model. The comparison was failing for two reasons (measured 2026-12-28). The
    arm without the flags is answered by the Rust solver since #2610. And the gate had
    stopped: root presolve replaces the implied binaries of ex1252's products by the
    declared ones they are equal to, which the reform did not count as indicators, so the
    model grew from 44 to 92 columns at 120 s."""
    import discopt._relax.disjunctive_config_bound as dcb
    import discopt._relax.integer_product_reform as ipr

    class _Decided(BaseException):
        """Ends the solve once the reform is adopted or declined."""

    seen: list[int] = []

    def _next_pass(model, *args, **kwargs):
        seen.append(sum(v.size for v in model._variables))
        raise _Decided

    # What gets the model next: the integer-bilinear pass where the reform was declined, and
    # the disjunctive bound where it was adopted with the budget for it.
    monkeypatch.setattr(ipr, "has_nonconvex_integer_bilinear", _next_pass)
    monkeypatch.setattr(dcb, "compute_disjunctive_config_bound", _next_pass)

    def _columns(flag_on: bool, time_limit: float) -> int:
        _set_stack(monkeypatch, flag_on)
        n = len(seen)
        with pytest.raises(_Decided):
            dm.from_nl(str(_DATA / "ex1252.nl")).solve(time_limit=time_limit, max_nodes=5)
        assert len(seen) == n + 1
        return seen[-1]

    plain = _columns(False, 120)
    assert _columns(True, 120) == plain, "the reform was adopted at a short budget"
    # The probe fired: with the budget for its payoff the reform is adopted.
    assert _columns(True, 200) > plain


def _pump_lines() -> dm.Model:
    """Two lines of ``n`` pumps by ``s`` stages behind an on/off ``y``, as in ex1252: the
    cost is ``(6 + c) * n * s * y`` with a cubic row for ``c``. Optimum 103.312."""
    m = dm.Model("lines")
    cost, flow = 0, 0
    for i in range(2):
        n, s = (m.integer(f"{k}{i}", lb=0, ub=3) for k in "ns")
        y = m.binary(f"y{i}")
        c = m.continuous(f"c{i}", lb=0, ub=80)
        f = m.continuous(f"f{i}", lb=0, ub=1)
        w = m.continuous(f"w{i}", lb=0.5, ub=1.5)
        m.subject_to(c >= (20 + 10 * i) * w**3 - 6 * w * w * f + 3 * f * f * w)
        m.subject_to(s * (w * w * (5 + i) - 3 * f * f) >= 8 * y)
        for k in (n, s):
            m.subject_to(k <= 3 * y)
            m.subject_to(k >= y)
        m.subject_to(f <= y)
        cost, flow = cost + (6 + c) * n * s * y, flow + n * f
    m.subject_to(flow >= 1.4)
    m.minimize(cost)
    return m


@pytest.mark.correctness
def test_short_budget_solve_is_the_same_with_the_flags(monkeypatch):
    """The end-to-end half of the test above: with the reform declined the model is the
    same, and so is the search under a node limit. With ``y`` not counted as an indicator
    the reform was adopted at 100 s, and the arms ended at 53.7 and 18.6. About 3 s each."""

    def _solve(flag_on: bool):
        _set_stack(monkeypatch, flag_on)
        return _pump_lines().solve(time_limit=100, max_nodes=5)

    off, on = _solve(False), _solve(True)
    assert off.node_count > 0 and off.bound is not None and on.bound is not None
    assert "Python tree" in off.algorithm_route and "Python tree" in on.algorithm_route
    assert abs(on.bound - off.bound) <= 1e-6, (on.bound, off.bound)
    assert on.node_count == off.node_count, (on.node_count, off.node_count)
    assert max(on.bound, off.bound) <= 103.31202089789848 + 1e-4


@pytest.mark.correctness
@pytest.mark.parametrize("declared", [True, False], ids=["declared", "implied"])
def test_a_binary_beside_an_integer_is_a_factor_of_the_product(declared):
    """``c * n * s * y`` is linearized whole, and ``y`` recorded as an indicator, for a
    declared binary ``y`` as for an implied one. A declared one was taken for a second
    continuous factor: ``c * n * s`` was linearized and its product with ``y`` was left."""
    from discopt._relax.term_classifier import classify_nonlinear_terms

    m = dm.Model("factor")
    b = m.binary("b")
    y = b if declared else m.continuous("y", lb=0, ub=1)
    if not declared:
        m.subject_to(y == b)
    n, s = m.integer("n", lb=0, ub=3), m.integer("s", lb=0, ub=3)
    c = m.continuous("c", lb=0, ub=80)
    m.minimize(c * n * s * y - n - s - y)
    m.subject_to(c + n + s >= 2)
    off, size = _flat_offsets(m)
    assert has_integer_multilinear_reformulation_work(m)
    r = reformulate_integer_multilinear(m)
    assert r._ipx_config_indicators == {off[y._index]}
    left = classify_nonlinear_terms(r)
    assert not (left.bilinear or left.trilinear or left.multilinear), left
    r_off, _ = _flat_offsets(r)
    checked = 0
    for nv, sv, yv, cv in itertools.product(range(4), range(4), (0, 1), (0.0, 0.3, 80.0)):
        x = np.zeros(size)
        for var, val in ((n, nv), (s, sv), (y, yv), (b, yv), (c, cv)):
            x[off[var._index]] = val
        xf = extend_initial_point(r, x)
        assert xf is not None
        want = _eval(m._objective.expression, x, off)
        assert _eval(r._objective.expression, xf, r_off) == pytest.approx(want, abs=1e-9)
        # The rows of the linearization keep every such point.
        for k in r._constraints[len(m._constraints) :]:
            v = _eval(k.body, xf, r_off) - float(k.rhs)
            assert (abs(v) if k.sense == "==" else v if k.sense == "<=" else -v) <= 1e-9
            checked += 1
    assert checked > 0


@pytest.mark.correctness
def test_a_product_with_binaries_only_is_left_alone():
    """Without an integer factor a product is not this pass's, whatever its binaries."""
    m = dm.Model("binaries")
    y, z = m.binary("y"), m.binary("z")
    c = m.continuous("c", lb=0, ub=80)
    m.minimize(c * y * z - y - z)
    m.subject_to(c >= 1)
    assert not has_integer_multilinear_reformulation_work(m)
    assert reformulate_integer_multilinear(m) is m


@pytest.mark.correctness
def test_flag_with_unextendable_seed_does_not_crash():
    """A user warm start that cannot be extended across the big-M lift (e.g. an
    off-integer value on an expanded factor) must be dropped, not left as a
    length-mismatched vector against the grown model — which would crash the
    downstream integrality check on the spatial path."""
    m = dm.Model("tri")
    a = m.integer("a", lb=0, ub=3)
    b = m.integer("b", lb=0, ub=3)
    c = m.integer("c", lb=0, ub=3)
    m.subject_to(a + b + c <= 3)
    m.minimize(-(a * b * c))
    os.environ["DISCOPT_INTEGER_MULTILINEAR_REFORM"] = "1"
    try:
        # a=0.5 is fractional on an expanded integer factor → not extendable.
        res = m.solve(time_limit=20, initial_solution={a: 0.5, b: 1.0, c: 1.0})
    finally:
        os.environ.pop("DISCOPT_INTEGER_MULTILINEAR_REFORM", None)
    # Solve still completes soundly (seed simply dropped).
    assert res.objective is None or res.objective >= -1.0 - 1e-4


@pytest.mark.correctness
def test_wide_multilinear_reform_guard_degrades_instead_of_hanging():
    """Monomial-blowup guard (#707/#732 blocker a). A product of many integer
    factors distributes into ``prod_i (1 + nbits_i)`` binary monomials — a
    12-factor ``[0,7]`` product is ``4**12 ~ 16.7M`` — each minting an AND aux.
    Before the guard this explodes the *reform build* (nvs09, a 10-factor real
    instance, hung the pass for minutes before the post-build column guard could
    reject it). The early estimate must abort the pass and return the ORIGINAL
    model (exactly the flag-off path), fast — and must NOT fire on a legitimate
    small reform.

    General/class test (Dev-Philosophy #2): the synthetic wide product stands in
    for the nvs09 structure, so this pins the mechanism with no corpus dependency
    and no multi-minute runtime.
    """
    m = dm.Model("wide")
    factors = [m.integer(f"a{i}", lb=0, ub=7) for i in range(12)]
    prod = factors[0]
    for f in factors[1:]:
        prod = prod * f
    m.minimize(-prod)
    assert has_integer_multilinear_reformulation_work(m)

    t0 = time.perf_counter()
    r = reformulate_integer_multilinear(m)
    dt = time.perf_counter() - t0
    # Degrades to the flag-off model (guard aborted the pass)...
    assert r is m, "blown-up reform must return the original model, not a partial build"
    # ...and does so from the range estimate alone — no ~16M-monomial build.
    assert dt < 5.0, f"reform guard took {dt:.1f}s — it should abort on the estimate, not build"

    # Inertness: a legitimate small product (4 factors [0,3] -> 3**4 = 81 monomials,
    # well under the cap) must still reform, so the guard never over-triggers.
    m2 = dm.Model("small")
    g = [m2.integer(f"b{i}", lb=0, ub=3) for i in range(4)]
    p2 = g[0]
    for f in g[1:]:
        p2 = p2 * f
    m2.subject_to(g[0] + g[1] + g[2] + g[3] <= 6)
    m2.minimize(-p2)
    assert reformulate_integer_multilinear(m2) is not m2, "guard falsely aborted a small reform"


@pytest.mark.slow
@pytest.mark.correctness
def test_nvs09_reform_on_certifies_and_terminates():
    """nvs09 end-to-end with the flag ON (#732 graduation blocker a). Its objective
    carries a 10-factor integer-multilinear product ([3,9] each -> ``4**10 ~ 1.05M``
    monomials) that hung the reform build for minutes and left the instance
    uncertified. With the blowup guard the reform degrades to the (fast, certifying)
    flag-off path: the solve must terminate well within the budget and certify the
    known optimum, sound throughout. Fails-before: without the guard this test times
    out in the reform build."""
    nvs09_path = Path(__file__).parent / "data" / "minlplib_nl" / "nvs09.nl"
    if not nvs09_path.exists():
        pytest.skip("nvs09.nl not present in this corpus")
    nvs09_opt = -43.134336
    os.environ["DISCOPT_INTEGER_MULTILINEAR_REFORM"] = "1"
    try:
        m = dm.from_nl(str(nvs09_path))
        t0 = time.perf_counter()
        res = m.solve(time_limit=60)
        dt = time.perf_counter() - t0
    finally:
        os.environ.pop("DISCOPT_INTEGER_MULTILINEAR_REFORM", None)
    # Terminates fast (the reform no longer hangs) — generous margin for CI load.
    assert dt < 55.0, f"nvs09 reform-on took {dt:.1f}s — the build guard should keep it fast"
    # Sound and certifies the known optimum.
    if res.bound is not None and math.isfinite(res.bound):
        assert res.bound <= nvs09_opt + 1e-2, f"nvs09 UNSOUND bound {res.bound}"
    assert res.objective is not None and res.objective <= nvs09_opt + 1e-2, (
        f"nvs09 incumbent {res.objective} did not reach the optimum {nvs09_opt}"
    )


@pytest.mark.slow
@pytest.mark.correctness
def test_flag_does_not_regress_easy_instance():
    """The spatial-path blowup guard must keep the flag from *regressing* an
    already-tractable instance. ``nvs01`` (3 variables) certifies to 12.4697 on the
    plain spatial path; its integer-multilinear reform balloons it to ~200 columns,
    so the guard rejects the non-pure-MILP reform and leaves the original model —
    the flag-on solve must reach the same optimum, not stall below it."""
    nvs01_opt = 12.46966882
    os.environ["DISCOPT_INTEGER_MULTILINEAR_REFORM"] = "1"
    try:
        m = dm.from_nl(str(_DATA / "nvs01.nl"))
        res = m.solve(time_limit=30)
    finally:
        os.environ.pop("DISCOPT_INTEGER_MULTILINEAR_REFORM", None)
    # Sound in any case.
    if res.bound is not None and math.isfinite(res.bound):
        assert res.bound <= nvs01_opt + 1e-2, f"nvs01 UNSOUND bound {res.bound}"
    # No regression: the guard preserves the fast certification (bound reaches opt).
    assert res.bound is not None and res.bound >= nvs01_opt - 1e-2, (
        f"nvs01 regressed under the flag: bound {res.bound} < optimum {nvs01_opt}"
    )
