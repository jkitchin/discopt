"""#2462: the pre-kernel spec passes (#2430) are bounded and take a deadline.

``presolve_spec`` (``DISCOPT_KERNEL_PRESOLVE``) and ``break_sign_symmetries``
(``DISCOPT_KERNEL_SIGN_SYMMETRY``) run before the native kernel and used to take no
deadline. On MINLPLib autocorr_bern55-28 and qspp_0_11_0_1_10_1, ``solve(time_limit=30)``
did not return within 85 s: the presolve rescanned every term, BLF and row entry per
substitution, and the symmetry detector eliminated a dense ``equations x columns``
GF(2) matrix in Python (3.2 GB on qspp).

* The GF(2) solver is checked against the dense elimination it replaced, on random
  systems: same free columns, same basis vectors (the result is canonical).
* The presolve's column index (``_uses``) and row magnitude multisets (``_clean_row``)
  are checked against brute-force scans at every substitution of a real presolve.
* An expired deadline makes both passes decline.
* A deterministic work count on a chain of doubleton equalities under one long row
  (the autocorr_bern shape: every substitution rewrites the epigraph row) bounds
  the index reads of ``_uses`` and the row scans of ``_clean_row``, both once
  quadratic.
* ``slow``: ``solve(time_limit=T)`` returns near ``T`` on the two MINLPLib instances of
  the issue (read from the benchmark corpus; skipped where it is absent).
"""

from __future__ import annotations

import collections
import pathlib
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import spatial_presolve as P
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._relax.spatial_symmetry import (
    SIGN_SYMMETRY_STATS,
    _gf2_canonical_basis,
    break_sign_symmetries,
    detect_sign_symmetries,
)
from discopt.modeling.core import from_nl

DATA = pathlib.Path(__file__).parent / "data" / "minlplib_nl"
BENCH = pathlib.Path.home() / "Dropbox" / "projects" / "discopt-minlp-benchmark" / "minlplib" / "nl"


def _dense_reference(n: int, eqs: list[set[int]]) -> list[tuple[int, list[int]]]:
    """The elimination ``detect_sign_symmetries`` used before #2462, verbatim."""
    m = np.zeros((len(eqs), n), dtype=np.uint8)
    for r, e in enumerate(eqs):
        for j in e:
            m[r, j] ^= 1
    piv: list[int] = []
    row = 0
    for col in range(n - 1, -1, -1):
        if row >= len(m):
            break
        nz = np.nonzero(m[row:, col])[0]
        if len(nz) == 0:
            continue
        pr = row + int(nz[0])
        m[[row, pr]] = m[[pr, row]]
        others = np.nonzero(m[:, col])[0]
        others = others[others != row]
        m[others] ^= m[row]
        piv.append(col)
        row += 1
    pset = set(piv)
    out = []
    for f in (j for j in range(n) if j not in pset):
        g = np.zeros(n, dtype=np.uint8)
        g[f] = 1
        for r, pc in enumerate(piv):
            if m[r, f]:
                g[pc] = 1
        out.append((f, np.nonzero(g)[0].tolist()))
    return out


def _random_system(rng, n: int) -> list[set[int]]:
    eqs: list[set[int]] = []
    for _ in range(int(rng.integers(0, 2 * n))):
        size = int(rng.choice([1, 2, 2, 3, 3, 4, 6]))
        e: set[int] = set()
        for j in rng.integers(0, n, size=size).tolist():
            e ^= {int(j)}  # a repeated column cancels, as in detect_sign_symmetries
        eqs.append(e)
    return eqs


@pytest.mark.parametrize("seed", range(40))
def test_gf2_basis_matches_the_dense_elimination(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 40))
    eqs = _random_system(rng, n)
    got = _gf2_canonical_basis(n, eqs, None)
    want = _dense_reference(n, eqs)
    assert got == want
    # every basis vector solves every equation (independent of both eliminations)
    for _f, cols in got:
        s = set(cols)
        assert all(len(e & s) % 2 == 0 for e in eqs)


def test_gf2_basis_counts_a_nontrivial_mix():
    """The random systems above do reach every branch: free classes inside and
    outside the long-equation system, pivots with dependents, pins and unions."""
    n_hard_free = n_dependents = n_cases = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 40))
        eqs = _random_system(rng, n)
        for _f, cols in _gf2_canonical_basis(n, eqs, None):
            n_cases += 1
            n_dependents += len(cols) > 1
            n_hard_free += any(len(e & set(cols)) == 2 for e in eqs if len(e) >= 3)
    assert n_cases > 100 and n_dependents > 20 and n_hard_free > 5


def test_gf2_basis_honours_an_expired_deadline():
    assert _gf2_canonical_basis(4, [{0, 1, 2}, {1, 2, 3}], time.perf_counter() - 1.0) is None


def _kernel_spec(monkeypatch, path: pathlib.Path) -> dict:
    """The spec the solver hands the kernel presolve for the model at ``path``."""
    import discopt.solver as S

    got: list = []

    def capture(spec, solve_kwargs, deadline=None):
        got.append(dict(spec))
        return spec, None

    with monkeypatch.context() as mp:
        mp.setattr(S, "_kernel_presolve_main", capture)
        mp.setenv("DISCOPT_KERNEL_SIGN_SYMMETRY", "0")
        from_nl(str(path)).solve(time_limit=30)
    assert got, f"{path.name} did not reach the native kernel"
    return got[0]


def test_presolve_index_and_row_magnitudes_match_full_scans(monkeypatch):
    """At every substitution, ``_uses`` equals a scan of every term and BLF, and each
    row's magnitude multiset equals its coefficients' (#2462 bookkeeping)."""
    spec = _kernel_spec(monkeypatch, DATA / "nvs06.nl")
    checks = collections.Counter()
    real_sub = P._Problem._substitute

    def brute_uses(prob, j):
        out = dict(t_in=[], t_out=[], b_in=[], b_out=[])
        for t, d in prob.terms.items():
            if d["i"] == j or (d["kind"] == 0 and d["j"] == j):
                out["t_in"].append(t)
            if d["out"] == j:
                out["t_out"].append(t)
        for t, d in prob.blfs.items():
            if j in d["A"][0] or j in d["B"][0]:
                out["b_in"].append(t)
            if d["w"] == j:
                out["b_out"].append(t)
        return out

    def checked(prob, j, form, b, *, eliminate):
        for k in range(prob.n):
            assert prob._uses(k) == brute_uses(prob, k), k
            checks["uses"] += 1
        for r, (row, _rhs) in prob.rows.items():
            assert prob.row_abs[r] == collections.Counter(abs(a) for a in row.values()), r
            checks["rows"] += 1
        return real_sub(prob, j, form, b, eliminate=eliminate)

    monkeypatch.setattr(P._Problem, "_substitute", checked)
    out = P.presolve_spec(spec)
    assert out is not None and out[2]["n_fixed"] + out[2]["n_eliminated"] > 0
    assert checks["uses"] > 100 and checks["rows"] > 100, checks


def test_both_passes_decline_past_their_deadline(monkeypatch):
    spec = _kernel_spec(monkeypatch, DATA / "nvs06.nl")
    assert P.presolve_spec(spec) is not None  # it does reduce this spec
    before = P.PRESOLVE_STATS["declined_deadline"]
    assert P.presolve_spec(spec, deadline=time.perf_counter() - 1.0) is None
    assert P.PRESOLVE_STATS["declined_deadline"] == before + 1

    m = dm.Model("circle")
    x = m.continuous("x", lb=-1, ub=1)
    y = m.continuous("y", lb=-1, ub=1)
    t = m.continuous("t", lb=-2, ub=2)
    m.minimize(t)
    m.subject_to(t >= x)
    m.subject_to(x**2 + y**2 == 1)
    sspec = {k: v for k, v in build_spatial_kernel_spec(m).items() if not k.startswith("meta_")}
    assert detect_sign_symmetries(sspec)[0]  # y -> -y is found without a deadline
    before = SIGN_SYMMETRY_STATS["declined_deadline"]
    out, info = break_sign_symmetries(sspec, deadline=time.perf_counter() - 1.0)
    assert out is sspec and info["generators"] == [] and info["declined"] == "deadline"
    assert SIGN_SYMMETRY_STATS["declined_deadline"] == before + 1


def _chain_spec(n: int) -> dict:
    """``x_0 = x_1 = ... = x_{n-1}`` (doubleton equalities) plus one row over every
    column and a bilinear term per column: each aggregation rewrites the long row
    and the terms, as on autocorr_bern* (one epigraph row over ~20k columns)."""
    rows: list[tuple[dict, float]] = []
    for i in range(n - 1):
        rows.append(({i: 1.0, i + 1: -1.0}, 0.0))
        rows.append(({i: -1.0, i + 1: 1.0}, 0.0))
    rows.append(({k: 1.0 + k for k in range(2 * n)}, 100.0))
    ptr, cols, coefs, rhs = [0], [], [], []
    for row, b in rows:
        cols += list(row)
        coefs += list(row.values())
        rhs.append(b)
        ptr.append(len(cols))
    m = 2 * n
    i64, f64 = np.int64, np.float64
    spec = dict(
        n_cols=m,
        n_orig=n,
        c=np.zeros(m),
        integrality=np.zeros(m, dtype=i64),
        global_lo=np.full(m, -1.0),
        global_hi=np.full(m, 1.0),
        fixed_row_ptr=np.asarray(ptr, dtype=i64),
        fixed_cols=np.asarray(cols, dtype=i64),
        fixed_coeffs=np.asarray(coefs, dtype=f64),
        fixed_rhs=np.asarray(rhs, dtype=f64),
        # w_k = x_k * x_{(k+1) % n}
        term_kind=np.zeros(n, dtype=i64),
        term_i=np.arange(n, dtype=i64),
        term_j=np.asarray([(k + 1) % n for k in range(n)], dtype=i64),
        term_out=np.arange(n, m, dtype=i64),
        term_p=np.zeros(n, dtype=i64),
        term_coeff=np.zeros(n),
        term_cst=np.zeros(n),
        obbt_candidates=np.arange(m, dtype=i64),
        blf_w=np.zeros(0, dtype=i64),
    )
    for side in ("a", "b"):
        spec[f"blf_{side}_ptr"] = np.zeros(1, dtype=i64)
        spec[f"blf_{side}_cols"] = np.zeros(0, dtype=i64)
        spec[f"blf_{side}_coeffs"] = np.zeros(0)
        spec[f"blf_{side}_const"] = np.zeros(0)
    return spec


@pytest.mark.parametrize("n", [50, 400])
def test_presolve_bookkeeping_work_is_linear(n):
    """Deterministic work count, the fast-lane stand-in for the wall-clock test: the
    chain aggregates ``n - 1`` columns, each rewriting the ``2n``-entry row. Before
    #2462 ``_clean_row`` read that row whole per substitution and ``_uses`` read
    every term per call, ``O(n^2)`` each; now the row is never scanned (no entry is
    within 1e-12 of its largest) and ``_uses`` reads ``O(degree)`` index entries."""
    out = P.presolve_spec(_chain_spec(n))
    assert out is not None
    info = out[2]
    assert info["n_eliminated"] == n - 1, info["stats"]
    assert info["work"].get("clean_row_entries_scanned", 0) == 0
    visits = info["work"]["uses_visits"]
    assert 0 < visits <= 40 * n, visits


def test_presolve_reduction_is_unchanged_by_the_bookkeeping(monkeypatch):
    """Bound-neutral: with the index and the row multisets bypassed (``_uses`` as a
    full scan, ``_clean_row`` always scanning), the reduced spec is identical."""
    spec = _kernel_spec(monkeypatch, DATA / "nvs06.nl")
    fast = P.presolve_spec(spec)

    def full_uses(prob, j):
        out = dict(t_in=[], t_out=[], b_in=[], b_out=[])
        for t, d in prob.terms.items():
            if d["i"] == j or (d["kind"] == 0 and d["j"] == j):
                out["t_in"].append(t)
            if d["out"] == j:
                out["t_out"].append(t)
        for t, d in prob.blfs.items():
            if j in d["A"][0] or j in d["B"][0]:
                out["b_in"].append(t)
            if d["w"] == j:
                out["b_out"].append(t)
        return out

    monkeypatch.setattr(P._Problem, "_uses", full_uses)
    monkeypatch.setattr(P, "_counter_discard", lambda c, v: None)
    real_clean = P._Problem._clean_row

    def always_scan(prob, r):
        prob.row_abs[r] = collections.Counter([0.0, 1.0])  # force the scan path
        return real_clean(prob, r)

    monkeypatch.setattr(P._Problem, "_clean_row", always_scan)
    slow = P.presolve_spec(spec)
    assert fast is not None and slow is not None
    n_cmp = 0
    for k in fast[0]:
        a, b = fast[0][k], slow[0][k]
        if isinstance(a, np.ndarray):
            assert np.array_equal(a, b, equal_nan=True), k
        else:
            assert a == b, k
        n_cmp += 1
    assert fast[2]["stats"] == slow[2]["stats"]
    assert n_cmp > 20


@pytest.mark.slow
@pytest.mark.parametrize("name", ["autocorr_bern55-28", "qspp_0_11_0_1_10_1"])
def test_solve_returns_near_its_time_limit(name):
    """The issue's contract: ``solve(time_limit=T)`` returns within ``T`` plus slack
    with both passes at their defaults (ON). Before #2462 neither instance returned
    within 85 s at ``T = 30`` (stacks in ``presolve_spec`` -> ``aggregate`` and in
    ``detect_sign_symmetries``). The bound is a backstop sized well above ``T``
    (CLAUDE.md time-budget rules); the fast-lane guards are the work counts above."""
    path = BENCH / f"{name}.nl"
    if not path.exists():
        pytest.skip(f"{path} not available (MINLPLib corpus)")
    m = from_nl(str(path))
    t0 = time.perf_counter()
    res = m.solve(time_limit=30)
    wall = time.perf_counter() - t0
    assert res.status in ("time_limit", "feasible", "optimal"), res.status
    assert wall < 30 + 30, wall
