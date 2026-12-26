"""The exact row check covers array rows and function calls (follow-up to #2773).

#2773 re-judged a row the verifier accepted only through its cancellation-noise
allowance, but only when the row was a scalar constraint with a rational body. The
same model with ``x`` of shape ``(2,)``, or with ``sqrt(x)`` for ``x``, was still
certified one below its true optimum. An array row is now evaluated element by
element and a function call is enclosed with outward-rounded intervals, in the
verifier and in the infeasibility proofs that close the search.
"""

from __future__ import annotations

from fractions import Fraction

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt.validation import exact
from discopt.validation.exact import (
    BoxProver,
    assignment_proven_infeasible,
    exact_interval,
    exact_row_residual,
    row_count,
)
from discopt.validation.feasibility import verify_point

_X = {
    "vector": ((2,), lambda x: x),
    "sqrt": ((), dm.sqrt),
    "sin": ((), dm.sin),
    "fractional-power": ((), lambda x: x**1.5),
}


def _min_model(kind):
    """``min j + 2 b``, optimum 1025: ``j = 1024, b = 0`` misses the row by 2^-15."""
    shape, f = _X[kind]
    m = Model()
    j = m.integer("j", lb=0, ub=1026)
    b = m.binary("b")
    x = m.continuous("x", shape=shape, lb=0, ub=1)
    m.subject_to(64 * j + 63 * f(x) * b >= 65536 + 2**-15)
    m.minimize(j + 2 * b)
    return m


_G = {
    "vector": ((2,), lambda x: x**2),
    "expm1": ((), lambda x: dm.expm1(x) * 2**-9),
    "log": ((), lambda x: -1 * dm.log(1 - x) * 2**-9),
}


def _max_model(kind):
    """``max b - x``, optimum -1/512: ``b = 1`` needs ``g(x) <= 0`` with ``g > 0``."""
    shape, g = _G[kind]
    m = Model()
    x = m.continuous("x", shape=shape, lb=1 / 512, ub=1 / 256)
    b = m.binary("b")
    m.subject_to(g(x) <= 8192 * (1 - b))
    m.maximize(b - (x[0] if shape else x))
    return m


def _n_x(shape):
    return int(np.prod(shape, dtype=int))


@pytest.mark.parametrize("kind", list(_X))
def test_min_model_point_and_proof(kind):
    m = _min_model(kind)
    k = _n_x(_X[kind][0])
    for x_val in (0.0, 0.5):
        assert not verify_point(m, np.array([1024.0, 0.0] + [x_val] * k)).ok
        assert verify_point(m, np.array([1025.0, 0.0] + [x_val] * k)).ok
    lb, ub = np.zeros(2 + k), np.array([1026.0, 1.0] + [1.0] * k)
    is_int = np.array([True, True] + [False] * k)
    pt = np.array([1024.0, 0.0] + [0.3] * k)
    assert assignment_proven_infeasible(m, pt, lb, ub, is_int)
    pt[1] = 1.0  # b = 1: some x satisfies the row
    assert not assignment_proven_infeasible(m, pt, lb, ub, is_int)
    prover = BoxProver(m)
    assert prover(np.array([1024.0, 0.0] + [0.0] * k), np.array([1024.0, 0.0] + [1.0] * k))
    assert not prover(np.array([1024.0, 1.0] + [0.0] * k), np.array([1024.0, 1.0] + [1.0] * k))


@pytest.mark.requires_pounce
@pytest.mark.parametrize("kind", list(_X))
@pytest.mark.usefixtures("other_routes")
def test_min_model_certifies_true_optimum(kind):
    r = _min_model(kind).solve(threads=1, time_limit=120)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(1025.0, abs=1e-9)
    assert r.bound <= 1025.0 + 1e-9


@pytest.mark.requires_pounce
@pytest.mark.parametrize("kind", list(_G))
def test_max_model_certifies_true_optimum(kind):
    m = _max_model(kind)
    assert not verify_point(m, np.array([1 / 512] * _n_x(_G[kind][0]) + [1.0])).ok
    r = m.solve(threads=1, time_limit=120)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-1 / 512, abs=1e-12)
    assert r.bound >= -1 / 512 - 1e-9


def test_array_nodes_match_numpy():
    """Every row of every array node equals numpy's value (integer data: exact)."""
    m = Model()
    X = m.continuous("X", shape=(2, 3), lb=-9, ub=9)
    v = m.continuous("v", shape=(3,), lb=-9, ub=9)
    A = np.array([[1.0, 0.0, 2.0], [3.0, -1.0, 4.0]])
    Xv, vv = np.array([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]]), np.array([2.0, -1.0, 7.0])
    cases = {
        "broadcast": (X * v + 1, Xv * vv + 1),
        "matmul 2d-1d": (A @ v, A @ vv),
        "matmul 1d-1d": (v @ v, vv @ vv),
        "sum": (dm.sum(X * X), np.sum(Xv * Xv)),
        "sum axis 0": (dm.sum(X, axis=0), Xv.sum(axis=0)),
        "sum axis -1": (dm.sum(X, axis=-1), Xv.sum(axis=-1)),
        "slice": (X[1, ::-1] - v[1], Xv[1, ::-1] - vv[1]),
        "index of expression": ((X * v)[1, 2], (Xv * vv)[1, 2]),
        "abs": (abs(X), abs(Xv)),
        "max": (dm.maximum(X, v), np.maximum(Xv, vv)),
    }
    x = np.concatenate([Xv.ravel(), vv])
    checked = 0
    for name, (body, want) in cases.items():
        want = np.ravel(want)
        assert row_count(body) == want.size, name
        for i, w in enumerate(want):
            assert exact_row_residual(m, body, x, i) == Fraction(float(w)), (name, i)
            checked += 1
        assert exact_interval(m, body, x, x, want.size) is None, name
    assert checked == sum(np.size(w) for _, w in cases.values()) > 25


_BOXES = {
    "acosh": (1.0, 9.0),
    "asin": (-1.0, 1.0),
    "acos": (-1.0, 1.0),
    "atanh": (-0.99, 0.99),
    "tan": (-1.5, 1.5),
    "log1p": (-0.9, 9.0),
    **dict.fromkeys(("log", "log2", "log10", "sqrt", "entropy"), (1e-6, 9.0)),
}


@pytest.mark.parametrize("name", sorted(exact._func_table()))
def test_function_enclosures_contain_value_and_slope(name):
    """Against 40-digit arithmetic: the value at a point and over a box, and the
    partial derivative over a box, all lie in the enclosure."""
    mp = pytest.importorskip("mpmath")
    ref = {
        "log2": lambda t: mp.log(t) / mp.log(2),
        "log10": lambda t: mp.log(t) / mp.log(10),
        "sigmoid": lambda t: 1 / (1 + mp.exp(-t)),
        "softplus": lambda t: mp.log(1 + mp.exp(t)),
        "entropy": lambda t: t * mp.log(t),
    }.get(name) or getattr(mp, name)
    m = Model()
    x = m.continuous("x", lb=-10, ub=10)
    from discopt.modeling.core import FunctionCall

    body = FunctionCall(name, x)
    lo_dom, hi_dom = _BOXES.get(name, (-6.0, 6.0))
    rng = np.random.default_rng(0)

    def mpf(q):
        return mp.mpf(q.numerator) / q.denominator

    checked = 0
    with mp.workdps(40):
        for _ in range(60):
            a, b = np.sort(rng.uniform(lo_dom, hi_dom, 2))
            box = np.array([a]), np.array([b])
            node = exact._enclose(m, body, *box, with_grad=True)
            for t in (a, b, *rng.uniform(a, b, 2)):
                y = ref(mp.mpf(float(t)))
                p = exact_interval(m, body, np.array([t]), np.array([t]))
                assert mpf(p[0]) <= y <= mpf(p[1])
                assert mpf(p[1] - p[0]) <= 1e-13 * (1 + abs(y)) * 10
                assert mpf(node.iv[0]) <= y <= mpf(node.iv[1])
                slope = mp.diff(ref, mp.mpf(float(t)))
                g_lo, g_hi = node.grad[0]
                pad = mp.mpf(10) ** -12 * (1 + abs(slope))  # mp.diff's own error
                assert (g_lo == -np.inf or mpf(g_lo) - pad <= slope) and (
                    g_hi == np.inf or slope <= mpf(g_hi) + pad
                )
                checked += 1
    assert checked == 240


def test_proof_never_excludes_an_accepted_point():
    """Random rows and boxes: a box proved empty holds no point ``verify_point``
    accepts. The rows sit near feasibility so both verdicts occur."""
    rng = np.random.default_rng(1)
    fns = (dm.exp, dm.sqrt, dm.sin, dm.log1p, lambda t: t**1.5, lambda t: t * t)
    proved = open_ = 0
    for trial in range(240):
        m = Model()
        j = m.integer("j", lb=0, ub=50)
        x = m.continuous("x", shape=(2,), lb=0, ub=1)
        f = fns[trial % len(fns)]
        c = float(2.0 ** rng.integers(-20, 12))
        body = c * j + c * 0.1 * f(x)
        a, b = np.sort(rng.uniform(0, 1, 2))
        j0 = float(rng.integers(0, 50))
        row = m._constraints
        x_lo = np.array([j0, a, a])
        lowest = float(exact_interval(m, body, x_lo, np.array([j0, b, b]))[0])
        m.subject_to(body <= lowest - c * 10.0 ** rng.uniform(-14, 0))
        box = x_lo, np.array([j0, b, b])
        empty = exact.row_proven_infeasible(m, row[-1], *box)
        proved, open_ = proved + empty, open_ + (not empty)
        if empty:
            pts = [box[0], box[1], *(np.array([j0, *rng.uniform(a, b, 2)]) for _ in range(3))]
            assert not any(verify_point(m, p).ok for p in pts), trial
    assert proved > 40 and open_ > 40, (proved, open_)


def test_domain_and_size_declines():
    m = Model()
    x = m.continuous("x", shape=(3,), lb=-1, ub=1)
    lo, hi = -np.ones(3), np.ones(3)
    assert exact_interval(m, dm.log(x), lo, hi) is None
    assert exact_interval(m, dm.sqrt(x), lo, hi, 1) is None
    assert exact_interval(m, dm.sign(x), hi, hi) is None
    long_chain = x[0]
    for _ in range(3 * exact.MAX_NODES):
        long_chain = long_chain + x[1]
    assert exact_interval(m, long_chain, hi, hi) is None
    assert not BoxProver(m)(lo, hi)


@pytest.mark.requires_pounce
@pytest.mark.parametrize(
    "K,a,b",
    [
        (750257551, 1.105343932438993, -829292631.762551),
        (734688346, 1.3423122347156795, -986181155.5370463),
    ],
)
def test_recentred_row_is_judged_as_the_declared_row(K, a, b):
    """The recentring pass solves in ``z = x - c`` and folds ``a c + b`` into one
    rounded constant. Judged exactly, the folded row refused the declared model's
    only feasible point (by 1e-10), and the certificate was withheld."""
    from discopt.modeling._recentre import recentre

    m = Model()
    x = m.integer("x", lb=K - 50, ub=K + 50)
    v = (a * K + b) ** 2
    m.subject_to((a * x + b) ** 2 <= v)
    m.subject_to((a * x + b) ** 2 >= v)
    m.minimize(x - float(K + 5))
    assert verify_point(m, np.array([float(K)])).ok
    twin = recentre(m).model
    z = np.array([50.0])
    for copy in (twin, twin.clone()):
        assert verify_point(copy, z).ok
        assert not BoxProver(copy)(z, z)
    r = m.solve(threads=1, time_limit=60)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-5.0, abs=1e-6)
