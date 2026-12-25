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
  MILP engine cannot represent, and no relaxation may drop a genuine entry, so the
  gate keeps that master uncertified. ``DISCOPT_OA_MASTER_ROW_SCALE`` scaled such
  rows; it was retired (performance-plan §163: made conditional on the gate it
  never fired on 141 instances, and unconditionally it cost ``batchs121208m``).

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


@pytest.mark.parametrize("cutoff", [False, True])
def test_genuine_small_entry_keeps_the_master_uncertified(monkeypatch, cutoff):
    """The cutoff relaxation removes only noise; the genuine -1.3e-6 entry stays,
    so the #1296 gate withdraws the certificate with the flag on or off."""
    monkeypatch.setenv("DISCOPT_PROFILE", "1")
    monkeypatch.setenv("DISCOPT_MILP_NOISE_RELAX_CUTOFF", "1" if cutoff else "0")
    d, m, n, ns = _load()
    out, counters = _solve(d, m, n, ns, d["data"], d["b"])
    status, obj, bound = out[0], out[2], out[3]
    assert math.isfinite(obj), out
    assert status != "optimal", out
    assert counters["MilpTinyEntryDecert"] == 1, counters
    assert counters["MilpNoiseRelaxCutoff"] == 0, counters
    assert bound is None or bound == -math.inf, out


def test_true_optimum_is_not_cut_off(monkeypatch):
    """The sssd15-06persp master (captured with the since-retired row scaling): the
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


@pytest.fixture
def lazy_tree(monkeypatch):
    """These models' nonlinear part fits the #2895 term block, and the route then goes
    straight to plain MILP rounds. The tests using this are about the lazy tree."""
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_EPIGRAPH", "0")


@pytest.mark.usefixtures("lazy_tree")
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


def test_cutoff_relaxation_is_counted_in_a_fresh_profiled_process():
    """``MilpNoiseRelaxCutoff`` was incremented in ``prepare_entry``, before the
    search's ``profile::begin_solve``. In a fresh process profiling is not armed
    until ``begin_solve`` reads ``DISCOPT_PROFILE``, so the increment was a no-op,
    and once armed ``begin_solve`` zeroes the per-solve dump anyway. Both read-outs
    said 0 on a solve the relaxation certified, and a panel took that as "never
    fired" (performance-plan §163). Counted now where ``settle_cutoff`` counts its
    withdrawals, after the search."""
    import os
    import re
    import subprocess
    import sys

    script = f"""
import numpy as np, discopt._rust as R
d = np.load({str(Path(__file__).parent / "data" / "oa_master_2591_sssd15_06persp.npz")!r})
m, n, ns = (int(x) for x in d["shape"])
out = R.solve_milp_lazy_csc_py(d["c"], m, n, d["indptr"].astype(np.int64),
    d["indices"].astype(np.int64), d["data"], d["b"], d["lb"], d["ub"],
    d["integer_cols"].astype(np.int64), ns, lambda x: [], 0.0, 1_000_000, 1e-4,
    relaxable_rows=d["relaxable_rows"], rel_gap_max_abs=True, abs_gap_tol=1e-6,
    time_limit_s=60.0, initial_incumbent=d["seed"])
print("STATUS", out[0], "TOTAL", dict(R.profile_counters_py())["MilpNoiseRelaxCutoff"])
"""
    env = dict(os.environ, DISCOPT_PROFILE="1", DISCOPT_MILP_NOISE_RELAX_CUTOFF="1")
    p = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=240
    )
    assert p.returncode == 0, p.stderr[-2000:]
    assert "STATUS optimal TOTAL 1" in p.stdout, p.stdout
    dumped = [int(v) for v in re.findall(r"^\s*MilpNoiseRelaxCutoff\s+(\d+)\s*$", p.stderr, re.M)]
    assert dumped, "no profile dump on stderr"  # the dump was read (CLAUDE.md §6)
    assert sum(dumped) == 1, dumped


def test_cutoff_relaxation_is_on_by_default(monkeypatch):
    """Graduated default ON (performance-plan §163); ``=0`` is the opt-out."""
    monkeypatch.delenv("DISCOPT_MILP_NOISE_RELAX_CUTOFF", raising=False)
    monkeypatch.setenv("DISCOPT_PROFILE", "1")
    d = np.load(Path(__file__).parent / "data" / "oa_master_2591_sssd15_06persp.npz")
    m, n, ns = (int(x) for x in d["shape"])
    out, counters = _solve(d, m, n, ns, d["data"], d["b"])
    assert out[0] == "optimal", out
    assert counters["MilpNoiseRelaxCutoff"] == 1, counters


def test_shared_service_cuts_are_on_by_default(monkeypatch):
    from discopt._relax import shared_service

    monkeypatch.delenv("DISCOPT_SHARED_SERVICE_CUTS", raising=False)
    assert shared_service.enabled() is True
    monkeypatch.setenv("DISCOPT_SHARED_SERVICE_CUTS", "0")
    assert shared_service.enabled() is False


def test_master_builder_takes_equality_rows():
    """Retiring ``DISCOPT_OA_MASTER_ROW_SCALE`` left the equality-row loop
    unpacking the removed scale factor: every master with a linear equality raised
    ``ValueError`` and the LP/NLP-BB route fell back to the default path (measured
    on ``sssd08-04persp``: uncertified at 30 s instead of certified in ~3 s)."""
    rows = [np.array([4.0, -1.0, 0.0]), np.array([1.0, 1.0, 1.0]), np.array([0.0, 3.0, -8.0])]
    data = oa._build_master_milp_data(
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
    np.testing.assert_array_equal(data.A_eq.toarray()[0, :3], [1.0, 1.0, 1.0])
    assert data.b_eq[0] == 2.0
    np.testing.assert_array_equal(data.A_ub.toarray()[0, :3], [4.0, -1.0, 0.0])
    assert data.b_ub[0] == 5.0
