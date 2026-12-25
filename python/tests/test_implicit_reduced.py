"""``implicit(formulation="reduced")``: certified enclosure of an implicit function.

The reduced-space arm keeps ``y(u)`` (the root of ``F(u, y) = 0`` in a box ``Y``)
one opaque node and relaxes it per B&B node with a Krawczyk / Hansen-Sengupta
enclosure ported from Roberto X. Jimenez J.'s jax-go PR #99
(:mod:`discopt._relax.implicit_enclosure`).

Every example here is independent of jax-go's: a recycle reactor (quadratic
energy balance), the Colebrook friction equation, a two-state CSTR with
Arrhenius kinetics, and two isothermal CSTRs in series. Ground truth is closed
form or ``brentq`` on an independent numpy residual, never the code under test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("jax")

import discopt.modeling as dm  # noqa: E402
from discopt._relax.implicit_enclosure import ImplicitBlock, enclose_linsolve  # noqa: E402
from discopt.modeling.core import Model  # noqa: E402

LN10 = math.log(10.0)


# ── the three independent blocks ────────────────────────────────────────────


def reactor_res(U, V):
    return [(V[0] - U[0]) * (V[0] + U[1]) - 0.5 * V[0] ** 2]


def reactor_root(u):
    f0, kv = u
    b = kv - f0
    return np.array([-b + math.sqrt(b * b + 2.0 * f0 * kv)])


REACTOR = dict(res=reactor_res, n=2, m=1, y=([0.0], [50.0]), u=([1.0, 1.0], [5.0, 4.0]))


def colebrook_res(U, V):
    return [V[0] + (2 / LN10) * dm.log(U[0] / 3.7 + 2.51 * V[0] / (1e4 * U[1]))]


def colebrook_root(u):
    from scipy.optimize import brentq

    eps, re4 = u
    return np.array(
        [brentq(lambda w: w + (2 / LN10) * math.log(eps / 3.7 + 2.51 * w / (1e4 * re4)), 2, 20)]
    )


COLEBROOK = dict(res=colebrook_res, n=2, m=1, y=([2.0], [20.0]), u=([1e-4, 0.5], [1e-2, 50.0]))


def cstr_res(U, V):
    k1 = U[0] * dm.exp(2 * (1 - 1 / U[1]))
    k2 = U[0] * dm.exp(3 * (1 - 1 / U[1]))
    return [1 - V[0] - k1 * V[0], -V[1] + k1 * V[0] - k2 * V[1]]


def cstr_root(u):
    tau, th = u
    k1 = tau * math.exp(2 * (1 - 1 / th))
    k2 = tau * math.exp(3 * (1 - 1 / th))
    c0 = 1 / (1 + k1)
    return np.array([c0, k1 * c0 / (1 + k2)])


CSTR = dict(res=cstr_res, n=2, m=2, y=([0.0, 0.0], [1.0, 1.0]), u=([0.2, 0.8], [3.0, 1.3]))

K_SERIES = 1.5


def series_res(U, V):
    return [1 - V[0] - K_SERIES * U[0] * V[0], V[0] - V[1] - K_SERIES * U[1] * V[1]]


def series_root(u):
    c1 = 1 / (1 + K_SERIES * u[0])
    return np.array([c1, c1 / (1 + K_SERIES * u[1])])


SERIES = dict(res=series_res, n=2, m=2, y=([0.0, 0.0], [1.0, 1.0]), u=([0.1, 0.1], [4.0, 4.0]))

CASES = {
    "reactor": (REACTOR, reactor_root),
    "colebrook": (COLEBROOK, colebrook_root),
    "cstr": (CSTR, cstr_root),
    "series": (SERIES, series_root),
}


def _block(spec):
    return ImplicitBlock(spec["res"], spec["n"], spec["m"], *spec["y"])


def _subboxes(spec, k, rng):
    lo, hi = np.asarray(spec["u"][0]), np.asarray(spec["u"][1])
    for _ in range(k):
        a = lo + (hi - lo) * rng.random(lo.size)
        w = (hi - lo) * rng.uniform(0.02, 0.3, lo.size)
        yield a, np.minimum(a + w, hi)


# ── enclosure soundness ─────────────────────────────────────────────────────


@pytest.mark.parametrize("case", sorted(CASES))
def test_state_and_slopes_enclose_sampled_roots(case):
    """Every root in Y at sampled u lies in [G]; on a certified box every
    sampled dy/du (finite difference of the true root) lies in [S], up to the
    finite-difference error."""
    spec, root = CASES[case]
    blk = _block(spec)
    rng = np.random.default_rng(7)
    checked = certified = 0
    # 12 sub-boxes: every case still certifies at least 4 of them (measured), and
    # the test stays inside the fast-lane budget on CI, where the pure-Python
    # interval evaluator runs about 7x slower than on a dev machine.
    for ulo, uhi in _subboxes(spec, 12, rng):
        d = blk.relaxation_data(ulo, uhi)
        for _ in range(6):
            u = ulo + (uhi - ulo) * rng.random(ulo.size)
            y = root(u)
            assert np.all(d.state.lo <= y + 1e-12) and np.all(y <= d.state.hi + 1e-12), (u, y)
            checked += 1
            if d.s_lo is None:
                continue
            for j in range(u.size):
                h = 1e-7 * max(1.0, abs(u[j]))
                up = u.copy()
                up[j] = min(u[j] + h, uhi[j])
                dn = u.copy()
                dn[j] = max(u[j] - h, ulo[j])
                fd = (root(up) - root(dn)) / (up[j] - dn[j])
                slack = 1e-5 * (1 + np.abs(fd))
                assert np.all(d.s_lo[:, j] <= fd + slack) and np.all(fd <= d.s_hi[:, j] + slack)
        certified += d.state.ok
    assert checked == 72
    assert certified > 0, "no sub-box certified: the slope arm was never exercised"


def test_two_roots_in_y_is_not_certified_but_enclosed():
    """y**2 = u, Y = [-2, 2]: both roots are in Y, so no box may certify, and the
    enclosure must still hold both."""
    blk = ImplicitBlock(lambda U, V: [V[0] ** 2 - U[0]], 1, 1, [-2.0], [2.0])
    st = blk.enclose_state(np.array([1.0]), np.array([2.0]))
    assert not st.ok
    assert st.lo[0] <= -math.sqrt(2.0) and st.hi[0] >= math.sqrt(2.0)


def test_no_root_in_y_is_reported():
    """y**2 = u with u in [1, 2] and Y = [2, 3]: no root, and the method may say so
    (``none``) but must never certify."""
    blk = ImplicitBlock(lambda U, V: [V[0] ** 2 - U[0]], 1, 1, [2.0], [3.0])
    st = blk.enclose_state(np.array([1.0]), np.array([2.0]))
    assert not st.ok
    assert st.none


def test_singular_jacobian_is_not_certified():
    """y**3 = u with u spanning 0: the root at y = 0 has F_y = 0."""
    blk = ImplicitBlock(lambda U, V: [V[0] ** 3 - U[0]], 1, 1, [-1.0], [1.0])
    st = blk.enclose_state(np.array([-0.1]), np.array([0.1]))
    assert not st.ok
    lim = 0.1 ** (1 / 3)
    assert st.lo[0] <= -lim and st.hi[0] >= lim


def test_enclose_linsolve_contains_point_solutions():
    A = np.array([[4.0, 1.0], [0.5, 3.0]])
    dA = 0.05
    B = np.array([[1.0], [-2.0]])
    Slo, Shi, ok = enclose_linsolve(A - dA, A + dA, B, B)
    assert ok
    rng = np.random.default_rng(3)
    for _ in range(50):
        Ap = A + dA * rng.uniform(-1, 1, A.shape)
        s = np.linalg.solve(Ap, B)
        assert np.all(Slo <= s + 1e-12) and np.all(s <= Shi + 1e-12)


# ── MCBox rule: cv <= y(u) <= cc on sampled points ──────────────────────────


@pytest.mark.parametrize("case", sorted(CASES))
def test_mcbox_rule_brackets_true_root(case):
    from discopt._relax.mcbox import mcbox_leaves
    from discopt._relax.mccormick_subgradient import _relaxation_ctx, _to_mcbox

    spec, root = CASES[case]
    m = Model(case)
    u = m.continuous("u", shape=(spec["n"],), lb=spec["u"][0], ub=spec["u"][1])
    y = m.implicit(spec["res"], [u], spec["m"], bounds=spec["y"], formulation="reduced")
    rng = np.random.default_rng(11)
    checked = 0
    for lo, hi in _subboxes(spec, 15, rng):
        ctx = _relaxation_ctx(m, lo, hi)
        for _ in range(5):
            x = lo + (hi - lo) * rng.random(lo.size)
            yt = root(x)
            for i in range(spec["m"]):
                z = _to_mcbox(y[i], mcbox_leaves(x, lo, hi), m, ctx)
                tol = 1e-9 * (1 + abs(yt[i]))
                assert float(z.cv) <= yt[i] + tol and yt[i] <= float(z.cc) + tol
                assert float(z.lo) <= float(z.cv) + tol and float(z.cc) <= float(z.hi) + tol
                checked += 1
    assert checked == 75 * spec["m"]


# ── modeling API ────────────────────────────────────────────────────────────


def test_reduced_requires_bounds():
    m = Model("b")
    u = m.continuous("u", lb=1, ub=2)
    with pytest.raises(ValueError, match="bounds"):
        m.implicit(lambda U, V: [V[0] ** 2 - U[0]], [u], 1, formulation="reduced")


def test_forward_returns_nan_outside_y():
    """The forward Newton may converge to a root outside Y; it must not become
    a value of y(u), since the relaxation encloses roots in Y only."""
    import jax.numpy as jnp

    m = Model("nan")
    u = m.continuous("u", lb=1, ub=2)
    y = m.implicit(
        lambda U, V: [V[0] ** 2 - U[0]],
        [u],
        1,
        x0=[-1.0],  # Newton from -1 lands on -sqrt(u), outside Y
        bounds=([0.5], [3.0]),
        formulation="reduced",
    )
    out = y.fn(jnp.asarray(1.5))
    assert np.isnan(np.asarray(out)).all()


def test_whole_vector_use_is_refused_by_the_relaxation():
    from discopt._relax.mccormick_subgradient import UnsupportedRelaxation, build_reduced_relaxation

    m = Model("vec")
    u = m.continuous("u", shape=(2,), lb=CSTR["u"][0], ub=CSTR["u"][1])
    c = m.implicit(cstr_res, [u], 2, bounds=CSTR["y"], formulation="reduced")
    m.minimize(c @ np.ones(2))
    lb = np.asarray(CSTR["u"][0], float)
    ub = np.asarray(CSTR["u"][1], float)
    with pytest.raises(UnsupportedRelaxation):
        rel = build_reduced_relaxation(m, lb, ub)
        rel.obj_under(0.5 * (lb + ub))


# ── end to end: certified in reduced space, agreeing with full space ───────


def _reactor_model(form):
    m = Model("rx")
    f0 = m.continuous("F0", lb=1, ub=5)
    kv = m.continuous("kV", lb=1, ub=4)
    t = m.implicit(reactor_res, [f0, kv], 1, bounds=REACTOR["y"], formulation=form)
    m.minimize((t[0] - 4.0) ** 2 + 0.3 * f0 + 0.2 * kv)
    return m


def _colebrook_model(form):
    m = Model("cb")
    eps = m.continuous("eps", lb=1e-4, ub=1e-2)
    re4 = m.continuous("Re4", lb=0.5, ub=50)
    w = m.implicit(colebrook_res, [eps, re4], 1, bounds=COLEBROOK["y"], formulation=form)
    m.minimize((w[0] - 7.0) ** 2 + 0.01 * re4 + 50 * eps)
    return m


@pytest.mark.parametrize("build", [_reactor_model, _colebrook_model], ids=["reactor", "colebrook"])
def test_reduced_budgeted_run_is_sound(build):
    """Fast-lane end to end: a deterministic 8-node reduced solve finds the
    full-space optimum and its bound does not cross it. The certified run is the
    slow test below; each certifying reduced solve is about 50 nodes, which
    measured 18-19 s on CI, over the 15 s fast-lane budget."""
    full = build("full_space").solve(time_limit=60)
    assert full.status == "optimal" and full.gap_certified
    red = build("reduced").solve(max_nodes=8, deterministic=True, time_limit=60)
    # Which of the three depends on the node order within the 8 nodes (#2892's plunge
    # leaves the reactor at the limit); the point and the bound are what is checked.
    assert red.status in ("feasible", "optimal", "node_limit")
    assert red.objective == pytest.approx(full.objective, rel=1e-4, abs=1e-6)
    assert red.bound <= full.objective + 1e-6
    assert sum(v.size for v in build("reduced")._variables) == 2


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.parametrize("build", [_reactor_model, _colebrook_model], ids=["reactor", "colebrook"])
def test_reduced_certifies_and_matches_full_space(build):
    full = build("full_space").solve(time_limit=60)
    red = build("reduced").solve(time_limit=60)
    assert full.status == "optimal" and full.gap_certified
    assert red.status == "optimal" and red.gap_certified
    assert red.objective == pytest.approx(full.objective, rel=1e-4, abs=1e-6)
    assert red.bound <= full.objective + 1e-6
    # The reduced model carries the inputs only; y is not a variable.
    assert sum(v.size for v in build("reduced")._variables) == 2


def _series_model(form):
    """Two isothermal first-order CSTRs in series; the residence times are the
    inputs and both outlet concentrations are the implicit state."""
    m = Model("series")
    t1 = m.continuous("tau1", lb=0.1, ub=4)
    t2 = m.continuous("tau2", lb=0.1, ub=4)
    c = m.implicit(series_res, [t1, t2], 2, bounds=SERIES["y"], formulation=form)
    m.minimize(50 * (c[1] - 0.15) ** 2 + 0.1 * t1 + 0.2 * t2)
    return m


@pytest.mark.slow
@pytest.mark.correctness
def test_two_state_block_certifies_against_closed_form_grid():
    """A two-unknown block: the reduced solve certifies and matches both the
    full-space solve and a brute-force grid over the closed-form root."""
    g = np.linspace(0.1, 4, 1201)
    t1, t2 = np.meshgrid(g, g)
    c2 = 1 / (1 + K_SERIES * t1) / (1 + K_SERIES * t2)
    grid_min = float((50 * (c2 - 0.15) ** 2 + 0.1 * t1 + 0.2 * t2).min())
    for form in ("full_space", "reduced"):
        r = _series_model(form).solve(time_limit=600)
        assert r.status == "optimal" and r.gap_certified, form
        assert r.objective == pytest.approx(grid_min, abs=1e-3)
        assert r.bound <= grid_min + 1e-6
