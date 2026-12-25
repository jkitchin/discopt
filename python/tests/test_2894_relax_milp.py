"""#2894: the kernel's root relaxation solved, and refined, as a MILP inside the tree."""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as solver
import numpy as np
import pytest
from discopt import _rust
from discopt.solvers import MILPResult, SolveStatus, piecewise_milp
from discopt.solvers.milp_simplex import solve_milp
from discopt.solvers.piecewise_milp import FloorHook, PiecewiseRelaxation, _atom

pytestmark = pytest.mark.smoke

FLAG = "DISCOPT_KERNEL_RELAX_MILP"


def _spec(n_orig, lo, hi, integ, c, rows=(), products=(), monomials=(), sqrts=()):
    """A kernel spec by hand; ``products`` are ``(w, A, B)`` with forms
    ``(cols, coeffs, const)``, ``monomials`` ``(w, i, p)``, ``sqrts`` ``(w, i, coeff, cst)``."""
    f, i64 = np.float64, np.int64
    ptr = np.cumsum([0] + [len(r[0]) for r in rows]).astype(i64)
    terms = [(1, i, w, p, 0.0, 0.0) for w, i, p in monomials]
    terms += [(3, i, w, 0, a, b) for w, i, a, b in sqrts]
    out = {
        "n_cols": len(lo),
        "n_orig": n_orig,
        "c": np.array(c, f),
        "integrality": np.array(integ, i64),
        "global_lo": np.array(lo, f),
        "global_hi": np.array(hi, f),
        "fixed_row_ptr": ptr,
        "fixed_cols": np.array([j for r in rows for j in r[0]], i64),
        "fixed_coeffs": np.array([a for r in rows for a in r[1]], f),
        "fixed_rhs": np.array([r[2] for r in rows], f),
        "term_kind": np.array([t[0] for t in terms], i64),
        "term_i": np.array([t[1] for t in terms], i64),
        "term_j": np.full(len(terms), -1, i64),
        "term_out": np.array([t[2] for t in terms], i64),
        "term_p": np.array([t[3] for t in terms], i64),
        "term_coeff": np.array([t[4] for t in terms], f),
        "term_cst": np.array([t[5] for t in terms], f),
        "blf_w": np.array([p[0] for p in products], i64),
        "obbt_candidates": np.array([], i64),
    }
    for s, k in (("a", 1), ("b", 2)):
        forms = [p[k] for p in products]
        out[f"blf_{s}_ptr"] = np.cumsum([0] + [len(q[0]) for q in forms]).astype(i64)
        out[f"blf_{s}_cols"] = np.array([j for q in forms for j in q[0]], i64)
        out[f"blf_{s}_coeffs"] = np.array([a for q in forms for a in q[1]], f)
        out[f"blf_{s}_const"] = np.array([q[2] for q in forms], f)
    return out


def _mixed():
    """x, y continuous, k integer; w3 = (x - y + 1) * (2 y + k), w4 = x**3, w5 = sqrt(y + 1),
    w6 = y**2. Columns 0..2 are free, the rest follow."""
    products = [(3, ((0, 1), (1.0, -1.0), 1.0), ((1, 2), (2.0, 1.0), 0.0))]
    return _spec(
        3,
        [0.0, 0.0, 0.0, -30.0, 0.0, 0.0, 0.0],
        [2.0, 3.0, 4.0, 40.0, 8.0, 2.0, 9.0],
        [0, 0, 1, 0, 0, 0, 0],
        [0.3, -3.0, 0.5, 0.3, -0.6, -2.0, 1.1],
        rows=[((0, 1, 2), (1.0, 1.0, 1.0), 6.0), ((0, 2), (-1.0, -1.0), -1.0)],
        products=products,
        monomials=[(4, 0, 3), (6, 1, 2)],
        sqrts=[(5, 1, 1.0, 1.0)],
    )


def _lift(x, y, k):
    return np.array([x, y, k, (x - y + 1) * (2 * y + k), x**3, np.sqrt(y + 1), y * y])


def _grid_optimum(spec):
    best = np.inf
    g = np.linspace(0, 1, 121)
    for k in range(5):
        X, Y = np.meshgrid(2 * g, 3 * g)
        ok = (X + Y + k <= 6 + 1e-12) & (X + k >= 1 - 1e-12)
        w = np.stack([X, Y, 0 * X + k, (X - Y + 1) * (2 * Y + k), X**3, np.sqrt(Y + 1), Y * Y])
        best = min(best, np.min(np.where(ok, np.tensordot(spec["c"], w, 1), np.inf)))
    return best


def test_no_point_of_the_spec_is_cut_and_the_bound_climbs_to_the_optimum():
    spec = _mixed()
    relax = PiecewiseRelaxation(spec)
    assert (len(relax.products), len(relax.atoms), relax.n_skipped) == (1, 3, 0)
    best = _grid_optimum(spec)
    rng = np.random.default_rng(0)
    first, checked = None, 0
    for _ in range(12):
        c, A, b, Ae, be, bounds, integ = relax.build()
        for _ in range(30):
            k = int(rng.integers(0, 5))
            x, y = rng.uniform(0, 2), rng.uniform(0, 3)
            if x + y + k > 6 or x + k < 1:
                continue
            fixed = [(v, v) for v in _lift(x, y, k)] + bounds[relax.n :]
            # Every column of the spec fixed at a true point: some choice of pieces
            # must satisfy every row.
            got = solve_milp(0 * c, A, b, Ae, be, bounds=fixed, integrality=integ)
            assert got.status == SolveStatus.OPTIMAL, (x, y, k)
            checked += 1
        bound, x, _ = relax.solve(20.0)
        assert bound is not None and bound <= best + 1e-9
        first = bound if first is None else first
        if relax.refine(x) == 0:
            break
    assert checked >= 20
    assert relax.pieces and relax.tangents
    assert relax.bound >= best - 0.2 and first < best - 4.0  # nearly all of the gap


def test_a_cutoff_caps_the_bound_and_an_empty_milp_proves_it():
    relax = PiecewiseRelaxation(_mixed())
    bound, x, res = relax.solve(20.0, cutoff=-1000.0)
    assert res.status == SolveStatus.INFEASIBLE and x is None
    assert bound == pytest.approx(-1000.0, rel=1e-5) and bound <= -1000.0


def test_the_local_solve_reaches_a_feasible_point():
    spec = _mixed()
    relax = PiecewiseRelaxation(spec)
    _, x, _ = relax.solve(20.0)
    y = relax.local_solve(x, 10.0)
    assert y is not None
    np.testing.assert_allclose(y, _lift(*y[:3]), atol=2e-6)
    assert y[2] == round(x[2])
    assert float(spec["c"] @ y) >= _grid_optimum(spec) - 1e-2


@pytest.mark.parametrize(
    "code,p,lo,hi",
    [
        (0, 2.0, -3.0, 2.0),
        (0, 3.0, -3.0, -0.5),
        (0, 3.0, 0.0, 2.0),
        (0, -1.0, 0.5, 3.0),
        (0, -1.0, -3.0, -0.5),
        (0, -2.0, -3.0, -0.5),
        (0, 0.5, 0.0, 4.0),
        (0, 1.5, 0.0, 4.0),
        (1, 0.0, -2.0, 2.0),
        (2, 0.0, 0.5, 5.0),
        (3, 0.0, 0.5, 5.0),
        (4, 0.0, 0.5, 5.0),
        (5, 0.0, 0.0, 5.0),
        (6, -2.0, -1.0, 1.0),
        (12, 0.0, -1.0, 1.0),
    ],
)
def test_the_atoms_have_the_curvature_and_slope_they_claim(code, p, lo, hi):
    atom = _atom(code, p, lo, hi)
    assert atom is not None
    t = np.linspace(lo, hi, 41)[1:-1]
    f = np.array([atom.f(v) for v in t])
    assert np.all(atom.curv * (f[:-2] - 2 * f[1:-1] + f[2:]) > 0)
    h = 1e-6
    d = [(atom.f(v + h) - atom.f(v - h)) / (2 * h) for v in t]
    np.testing.assert_allclose([atom.df(v) for v in t], d, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("args", [(0, 3.0, -1.0, 1.0), (0, 0.5, -1.0, 1.0), (7, 0.0, 0.0, 6.0)])
def test_an_atom_without_one_curvature_gets_no_rows(args):
    assert _atom(*args) is None


def _tree(spec, hook, after=0.0, **kw):
    return _rust.solve_spatial_tree_py(
        **spec, gap_tol=1e-6, max_nodes=kw.pop("max_nodes", 100_000), floor_hook=hook,
        floor_hook_after_s=after, **kw,
    )  # fmt: skip


def test_the_tree_ends_on_a_floor_that_closes_the_gap_and_ignores_a_loose_one():
    spec = _mixed()
    plain = _tree(spec, None)
    assert plain["status"] == "optimal" and plain["n_floor_hook_calls"] == 0
    opt, seen = plain["incumbent"], []

    def closing(inc, gb):
        seen.append((inc, gb))
        return opt - 5e-7, (opt, list(_lift(*plain["incumbent_x"][:3]))), None

    res = _tree(spec, closing)
    assert res["status"] == "optimal" and res["n_floor_hook_calls"] == 1 == len(seen)
    assert res["node_count"] < plain["node_count"]
    assert opt - 1e-6 <= res["bound"] <= res["incumbent"] == pytest.approx(opt)

    loose = _tree(spec, lambda inc, gb: (opt - 5.0, None, 0.0), max_nodes=2)
    assert loose["n_floor_hook_calls"] >= 1 and loose["floor"] == pytest.approx(opt - 5.0)
    assert loose["bound"] >= opt - 5.0
    full = _tree(spec, lambda inc, gb: (opt - 5.0, None, None))
    assert full["node_count"] == plain["node_count"]
    assert full["incumbent"] == plain["incumbent"] and full["bound"] == plain["bound"]


def test_a_floor_never_lifts_the_bound_over_the_incumbent():
    spec = _mixed()
    opt = _tree(spec, None)["incumbent"]
    res = _tree(spec, lambda inc, gb: (opt + 3.0, None, None), initial_incumbent=opt + 1.0)
    assert res["bound"] <= res["incumbent"]


def test_an_error_in_the_hook_is_raised():
    def boom(inc, gb):
        raise ZeroDivisionError("hook")

    with pytest.raises(ZeroDivisionError, match="hook"):
        _tree(_mixed(), boom)


def _scripted_hook(monkeypatch, script, clock):
    """A :class:`FloorHook` on a fake clock whose ``i``-th MILP takes
    ``script[i] = (seconds, status, bound)``, cut to its slice; the slices asked for."""
    slices: list[float] = []

    class Relax:
        def __init__(self, spec):
            self.bound, self.rounds = -np.inf, 0

        def solve(self, time_limit, cutoff=None, gap=1e-4):
            wall, status, bound = script[self.rounds]
            slices.append(time_limit)
            clock[0] += min(wall, time_limit)
            self.rounds += 1
            self.bound = max(self.bound, bound)
            return bound, None, MILPResult(status=status, bound=bound)

    monkeypatch.setattr(piecewise_milp, "PiecewiseRelaxation", Relax)
    monkeypatch.setattr(piecewise_milp.time, "perf_counter", lambda: clock[0])
    return FloorHook({}, None, clock[0] + 100.0, 1e-4), slices


def test_an_unfinished_milp_hands_back_and_returns_only_while_it_leads(monkeypatch):
    """It was solved again at once with all the time left: on ``edgecross10-060`` 22 s for
    no movement, where the tree alone passes that bound."""
    clock = [0.0]
    cut = (1e9, SolveStatus.ITERATION_LIMIT, 5.0)
    hook, slices = _scripted_hook(monkeypatch, [cut] * 9, clock)
    floor, point, wait = hook(100.0, 1.0)
    assert (floor, point, slices) == (5.0, None, [25.0])
    assert wait == pytest.approx(25.0)  # the tree gets what the call took
    clock[0] += wait
    # Still ahead: twice the slice, within the share of the time that is left.
    floor, _, wait = hook(100.0, 4.0)
    assert floor == 5.0 and slices[1:] == [pytest.approx(0.8 * 50.0)]
    assert wait is None  # its budget is gone


def test_a_milp_the_tree_caught_up_with_is_not_called_again(monkeypatch):
    clock = [0.0]
    hook, slices = _scripted_hook(monkeypatch, [(1e9, SolveStatus.ITERATION_LIMIT, 5.0)] * 9, clock)
    assert hook(100.0, 1.0)[2] is not None
    clock[0] += 25.0
    assert hook(100.0, 5.0) == (None, None, None) and len(slices) == 1


def test_a_milp_that_trails_is_not_called_again(monkeypatch):
    clock = [0.0]
    hook, slices = _scripted_hook(monkeypatch, [(1e9, SolveStatus.ITERATION_LIMIT, 5.0)] * 9, clock)
    assert hook(100.0, 6.0)[2] is None and len(slices) == 1


def _pooling_with_choices():
    """Four plants, open or shut, blending into a quality limit through bilinear rows."""
    m = dm.Model("blend")
    f = m.continuous("f", shape=(4,), lb=0, ub=10)
    q = m.continuous("q", lb=0, ub=5)
    b = m.binary("b", shape=(4,))
    n = m.integer("n", lb=0, ub=4)
    quality, cost, fixed = [1.0, 2.2, 3.1, 4.4], [6.0, 4.1, 2.9, 1.7], [9.0, 7.0, 5.0, 8.0]
    total = f[0] + f[1] + f[2] + f[3]
    m.subject_to(sum(quality[i] * f[i] for i in range(4)) == q * total)
    m.subject_to(q * n + 0.5 * q <= 6.3)
    m.subject_to(total >= 7 + n)
    for i in range(4):
        m.subject_to(f[i] <= 6 * b[i])
    m.minimize(sum(cost[i] * f[i] + fixed[i] * b[i] for i in range(4)) - 7.5 * n)
    return m


def test_the_solve_uses_it_and_the_flag_turns_it_off(monkeypatch):
    monkeypatch.setattr(piecewise_milp, "TREE_FIRST_S", 0.0)
    monkeypatch.setenv("DISCOPT_KERNEL_MIP_CUTS", "0")  # they close this model at the root
    calls = []
    real = FloorHook.__call__

    def spy(self, inc, gb):
        out = real(self, inc, gb)
        calls.append((inc, gb, out, dict(self.stats)))
        return out

    monkeypatch.setattr(FloorHook, "__call__", spy)
    monkeypatch.delenv(FLAG, raising=False)
    off = _pooling_with_choices().solve(time_limit=60)
    assert not calls and off.status == "optimal"
    monkeypatch.setenv(FLAG, "1")
    on = _pooling_with_choices().solve(time_limit=60)
    assert len(calls) == 1 and calls[0][3]["rounds"] >= 1
    assert on.status == "optimal"
    assert on.objective == pytest.approx(off.objective, abs=1e-3)
    assert calls[0][2][0] <= off.objective + 1e-6 * abs(off.objective)
    monkeypatch.setattr(piecewise_milp, "TREE_FIRST_S", 0.0)
    calls.clear()
    assert _pooling_with_choices().solve(time_limit=60, deterministic=True).status == "optimal"
    assert not calls


def test_the_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert not solver._kernel_relax_milp_enabled()
    monkeypatch.setenv(FLAG, "1")
    assert solver._kernel_relax_milp_enabled()
