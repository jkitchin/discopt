"""#2591: OA masters whose certificate the #1296 tiny-entry gate withdrew.

Both fixtures are masters the convex LP/NLP route built on MINLPLib ``persp``
instances with the shared-service tangent cuts of #2591 added (dumped from
``solve_milp_lazy_csc_py``; standard form ``A z = b``, slacks after the structural
columns), each with the incumbent the route seeded it with.

* An OA tangent's zero partial derivative in a service column declared
  ``[0, inf)`` comes out as ``-5.55e-17``. ``DISCOPT_MILP_NOISE_RELAX_CUTOFF``
  (Rust) relaxes it into its row's slack over the box the seed's cutoff implies.
* On ``sssd08-04persp`` a genuine ``-1.3e-6`` sits on a column whose other entries
  are the model's objective-defining row at ``+-67691.6``: a 1.9e-11 ratio the
  MILP engine cannot represent. ``DISCOPT_OA_MASTER_ROW_SCALE``
  (``oa._build_master_milp_data``) scales the model's linear rows by exact powers
  of two.

The retired ``DISCOPT_MILP_TINY_ENTRY_CUTOFF`` kept the certificate when the gate
passed over the cutoff box but left the entry in the matrix. On the
``sssd15-06persp`` master the true optimum violates the entry's row by 1.3e-17 in
exact arithmetic, propagation through the entry excluded it, and the search
certified 539963.25 above the true optimum's 539635.54 on this master
(:func:`test_true_optimum_is_not_cut_off`).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

R = pytest.importorskip("discopt._rust")

from discopt.solvers import oa  # noqa: E402

FIXTURE = Path(__file__).parent / "data" / "oa_master_2591_sssd08_04persp.npz"


def _load():
    d = np.load(FIXTURE)
    m, n, ns = (int(x) for x in d["shape"])
    return d, m, n, ns


def _model_row_scaled(d, m, n):
    """The fixture's values and rhs with the master builder's row scaling applied to
    the model's linear rows (the rows the route does not mark relaxable; its OA cut
    rows are the relaxable ones)."""
    A = sp.csc_matrix((d["data"], d["indices"], d["indptr"]), shape=(m, n)).tocsr()
    f = np.ones(m)
    for i in np.flatnonzero(~d["relaxable_rows"]):
        row = A.getrow(i)
        f[i] = oa._master_row_scale(row.data)
    As = (sp.diags(f) @ A).tocsc()
    As.sort_indices()
    assert np.array_equal(As.indptr, d["indptr"]) and np.array_equal(As.indices, d["indices"])
    return As.data, d["b"] * f, int((f != 1.0).sum())


def _solve(d, m, n, ns, vals, b):
    R.profile_reset_py()
    out = R.solve_milp_lazy_csc_py(
        d["c"],
        m,
        n,
        d["indptr"].astype(np.int64),
        d["indices"].astype(np.int64),
        vals,
        b,
        d["lb"],
        d["ub"],
        d["integer_cols"].astype(np.int64),
        ns,
        lambda x: [],
        0.0,
        1_000_000,
        1e-4,
        relaxable_rows=d["relaxable_rows"],
        rel_gap_max_abs=True,
        abs_gap_tol=1e-6,
        time_limit_s=60.0,
        initial_incumbent=d["seed"],
    )
    counters = dict(R.profile_counters_py())
    return out, counters


@pytest.mark.parametrize(
    ("scale", "cutoff", "certified"),
    [(False, False, False), (True, False, False), (False, True, False), (True, True, True)],
)
def test_both_fixes_are_needed_and_together_certify(monkeypatch, scale, cutoff, certified):
    monkeypatch.setenv("DISCOPT_PROFILE", "1")
    monkeypatch.setenv("DISCOPT_MILP_NOISE_RELAX_CUTOFF", "1" if cutoff else "0")
    d, m, n, ns = _load()
    if scale:
        vals, b, n_scaled = _model_row_scaled(d, m, n)
        assert n_scaled >= 1  # the objective-defining row pair, at least
    else:
        vals, b = d["data"], d["b"]
    out, counters = _solve(d, m, n, ns, vals, b)
    status, obj, bound = out[0], out[2], out[3]
    assert math.isfinite(obj), out
    if certified:
        assert status == "optimal", out
        assert counters["MilpTinyEntryDecert"] == 0, counters
        assert counters["MilpNoiseRelaxCutoff"] == 1, counters
        assert math.isfinite(bound) and bound <= obj + 1e-6 * max(1.0, abs(obj)), out
    else:
        assert status != "optimal", out
        assert counters["MilpTinyEntryDecert"] == 1, counters
        assert counters["MilpNoiseRelaxCutoff"] == 0, counters
        assert bound is None or bound == -math.inf, out


def test_true_optimum_is_not_cut_off(monkeypatch):
    """The sssd15-06persp master (row-scaled by the builder when captured): the
    MINLP's true optimum, mapped into the master's columns (``xstar``), satisfies
    every row to 1e-9 but violates a tiny-entry row by 1.3e-17 exactly. With the
    flag the master certifies, and its bound may not exceed that point's value."""
    monkeypatch.setenv("DISCOPT_PROFILE", "1")
    d = np.load(Path(__file__).parent / "data" / "oa_master_2591_sssd15_06persp.npz")
    m, n, ns = (int(x) for x in d["shape"])
    A = sp.csc_matrix((d["data"], d["indices"], d["indptr"]), shape=(m, n))
    xs = d["xstar"]
    # The probe point is the true optimum's: feasible for the rows, given slacks
    # in their bounds (each slack is a singleton column; solve for it).
    resid = d["b"] - A[:, :ns] @ xs
    slack = A[:, ns:].tocsr()
    checks = 0
    for i in range(m):
        row = slack.getrow(i)
        assert row.nnz == 1, i
        k, a = ns + int(row.indices[0]), float(row.data[0])
        z = resid[i] / a
        assert d["lb"][k] - 1e-9 <= z <= d["ub"][k] + 1e-9, (i, z)
        checks += 1
    assert checks == m
    x_obj = float(d["c"][:ns] @ xs)
    for flag, want in (("0", "feasible"), ("1", "optimal")):
        monkeypatch.setenv("DISCOPT_MILP_NOISE_RELAX_CUTOFF", flag)
        out, counters = _solve(d, m, n, ns, d["data"], d["b"])
        assert out[0] == want, (flag, out[0], out[2], out[3])
        assert counters["MilpNoiseRelaxCutoff"] == int(flag), counters
        if flag == "1":
            assert out[3] <= x_obj + 1e-6 * abs(x_obj), (out[3], x_obj)
            assert out[2] <= x_obj + 1e-6 * abs(x_obj), (out[2], x_obj)


def test_row_scale_is_an_exact_power_of_two():
    for mx, want in [(67691.6374, 2.0**-16), (2.0, 1.0), (1.5, 1.0), (3.0, 0.5), (4.0, 0.25)]:
        f = oa._master_row_scale(np.array([0.3, -mx]))
        assert f == want, (mx, f)
        assert math.frexp(f)[0] == 0.5  # a power of two: scaling is exact
        assert 1.0 <= mx * f < 2.0 or mx <= 2.0
    assert oa._master_row_scale(np.array([])) == 1.0


def _tiny_master(monkeypatch, on):
    monkeypatch.setenv("DISCOPT_OA_MASTER_ROW_SCALE", "1" if on else "0")
    rows = [
        np.array([67691.6374, -1.0, 0.0]),
        np.array([1.0, 1.0, 1.0]),
        np.array([0.0, 3.0, -8.0]),
    ]
    return oa._build_master_milp_data(
        rows,
        [5.0, 2.0, 1.0],
        ["<=", "==", ">="],
        [np.array([1e-6, -1.0, 0.5])],
        [0.25],
        3,
        np.zeros(3, dtype=np.int32),
        np.zeros(3),
        np.full(3, 10.0),
        (np.array([1.0, 1.0, 1.0]), 0.0),
        True,
        True,
    )


def test_builder_scales_only_model_rows_and_keeps_the_feasible_set(monkeypatch):
    off = _tiny_master(monkeypatch, False)
    on = _tiny_master(monkeypatch, True)
    a_off, a_on = off.A_ub.toarray(), on.A_ub.toarray()
    # Row 0 (<=, max 67691.6) is scaled by 2**-16; row 1 of A_ub is the >= row
    # (max 8, scaled by 1/8); the OA cut row (last) is untouched.
    np.testing.assert_array_equal(a_on[0], a_off[0] * 2.0**-16)
    assert on.b_ub[0] == off.b_ub[0] * 2.0**-16
    np.testing.assert_array_equal(a_on[1], a_off[1] / 8.0)
    np.testing.assert_array_equal(a_on[-1], a_off[-1])
    assert on.b_ub[-1] == off.b_ub[-1]
    # The equality row's max is 1: unchanged.
    np.testing.assert_array_equal(on.A_eq.toarray(), off.A_eq.toarray())
    # Same feasible set, bit for bit: every row's sign of (A x - b) agrees on a grid.
    rng = np.random.default_rng(0)
    checks = 0
    for _ in range(2000):
        x = rng.uniform(0, 10, 3)
        r_off = a_off @ x - off.b_ub
        r_on = a_on @ x - on.b_ub
        assert np.array_equal(np.sign(r_off), np.sign(r_on))
        checks += 1
    assert checks == 2000


def test_checkins_of_a_withdrawn_master_carry_no_bound(monkeypatch):
    """The #1296 gate withdraws an unscalable master's certificate on return; its
    check-ins must not hand out the bound the result refuses. On this master they
    did, 15 of 15 finite and 3 above the true optimum's value, and the OA route's
    early exit certified one on ``sssd18-08persp`` (833428.92 against 832795.59)."""
    monkeypatch.setenv("DISCOPT_MILP_NOISE_RELAX_CUTOFF", "0")
    d = np.load(Path(__file__).parent / "data" / "oa_master_2591_sssd15_06persp.npz")
    m, n, ns = (int(x) for x in d["shape"])
    seen: list[float] = []
    out = R.solve_milp_lazy_csc_py(
        d["c"],
        m,
        n,
        d["indptr"].astype(np.int64),
        d["indices"].astype(np.int64),
        d["data"],
        d["b"],
        d["lb"],
        d["ub"],
        d["integer_cols"].astype(np.int64),
        ns,
        lambda x: [],
        0.0,
        1_000_000,
        1e-4,
        relaxable_rows=d["relaxable_rows"],
        rel_gap_max_abs=True,
        abs_gap_tol=1e-6,
        time_limit_s=60.0,
        initial_incumbent=d["seed"],
        debug_hook=lambda s: bool(seen.append(s["bound"])),
    )
    assert out[0] == "feasible" and out[3] == -math.inf, out
    assert len(seen) > 0  # the hook ran (CLAUDE.md §6)
    assert all(b == -math.inf for b in seen), seen


def test_route_early_exit_refuses_a_withdrawn_master(monkeypatch):
    """The LP/NLP-BB route's early exit stops the in-house master on a check-in
    bound. If the tree it stopped returns with its certificate withdrawn, the stop is
    not convergence and the check-in bound certifies nothing. The withdrawal is
    injected after a real solve (the route's own check-in fires with the final
    objective), so the test does not depend on finding an unscalable master."""
    from discopt import Model
    from discopt.solvers import milp_simplex as MS

    real = MS.solve_milp_with_lazy_cuts
    fired = []

    def withdrawn(*args, **kwargs):
        res = real(*args, **kwargs)
        term = kwargs.get("terminate_callback")
        if term is not None and res.objective is not None:
            fired.append(term({"dual_bound": float(res.objective), "nodes": 1}))
        stats = dict(res.callback_stats or {})
        stats["final_tree_bound"] = -math.inf
        res.callback_stats = stats
        res.bound = -math.inf
        return res

    monkeypatch.setattr(MS, "solve_milp_with_lazy_cuts", withdrawn)
    mdl = Model("oa2591_withdrawn")
    xs = [mdl.continuous(f"x{i}", lb=0.0, ub=3.0) for i in range(4)]
    ys = [mdl.binary(f"y{i}") for i in range(4)]
    for xi, yi in zip(xs, ys):
        mdl.subject_to(xi <= 3.0 * yi)
    mdl.subject_to(sum(xs) >= 3.0)
    mdl.minimize(sum((xi - 0.5) ** 2 for xi in xs) + 0.001 * sum(ys))
    r = oa.solve_lp_nlp_bb(mdl, time_limit=60.0, gap_tolerance=1e-4, milp_solver="simplex")
    stats = r.mip_nlp_trace["summary"]["callback_stats"]
    assert True in fired, fired  # the route's check-in said stop (CLAUDE.md §6)
    assert stats["early_exit_unconfirmed"] is True, stats
    assert stats["converged_early"] is False, stats
    assert not r.gap_certified
    assert r.bound is None or r.bound == -math.inf, r.bound
