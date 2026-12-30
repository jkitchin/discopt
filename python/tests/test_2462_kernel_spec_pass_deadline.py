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
* ``slow``: ``solve(time_limit=T)`` returns near ``T`` on the MINLPLib instances of
  the issue and of its full-MINLPLib comment (read from the benchmark corpus;
  skipped where it is absent).

The comment found three more passes inside ``solve()`` with no deadline, tested at
the end of this module: the #2389 free-column repair (now linear in the rows a
probe moves, and declined past the solve's deadline), the generic cone pre-gate
(polls the pass deadline per row) and ``Model.validate``'s exact canonicalization
(stops between rows; the solve returns ``time_limit``).
"""

from __future__ import annotations

import pathlib
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import spatial_presolve as P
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


#: The issue's two instances, then the ones its full-MINLPLib comment added: the
#: kernel presolve again (hadamard_7, autocorr_bern40-40), the #2389 free-column
#: repair (emfl100_3_3), the generic cone pre-gate (johnall) and the exact
#: canonicalization in ``validate`` (telecomsp_nor_sun).
_OVERRUN_INSTANCES = [
    "autocorr_bern55-28",
    "qspp_0_11_0_1_10_1",
    "hadamard_7",
    "autocorr_bern40-40",
    "emfl100_3_3",
    "johnall",
    "telecomsp_nor_sun",
]


@pytest.mark.slow
@pytest.mark.parametrize("name", _OVERRUN_INSTANCES)
def test_solve_returns_near_its_time_limit(name):
    """The issue's contract: ``solve(time_limit=T)`` returns within ``T`` plus slack
    with every pass at its default. Before #2462 none of these returned within 85 s
    at ``T = 30`` (emfl100_3_3 returned at 88 s). The bound is a backstop sized well
    above ``T`` (CLAUDE.md time-budget rules); the fast-lane guards are the work
    counts and deadline tests in this module."""
    path = BENCH / f"{name}.nl"
    if not path.exists():
        pytest.skip(f"{path} not available (MINLPLib corpus)")
    m = from_nl(str(path))
    t0 = time.perf_counter()
    res = m.solve(time_limit=30)
    wall = time.perf_counter() - t0
    assert res.status in ("time_limit", "feasible", "optimal"), res.status
    assert wall < 30 + 30, wall


# --------------------------------------------------------------------------- #
# Found while fixing #2462: a Python-built 20,000-term ``+`` chain overran
# ``time_limit=30`` by 15+ s in canonicalization (every prefix sum was built and
# interned, O(n^2)), then by 4-8 s in root OBBT's relaxation build (no abort
# deadline on the objective walk).
# --------------------------------------------------------------------------- #


def _nested_chain_reference(canon, expr):
    """The pre-#2462 chain walk: one interned ``_sum`` per prefix of the chain."""
    from discopt.modeling.core import BinaryOp

    spine = [expr]
    cur = expr.left
    while isinstance(cur, BinaryOp) and cur.op in ("+", "-"):
        spine.append(cur)
        cur = cur.left
    node = canon.canon(cur)
    for e in reversed(spine):
        sign = 1.0 if e.op == "+" else -1.0
        node = canon._sum([(1.0, node), (sign, canon.canon(e.right))], 0.0)
    return node


def _random_chain(seed: int):
    import random

    rng = random.Random(seed)
    m = dm.Model(f"chain{seed}")
    x = [m.continuous(f"x{i}", lb=-2, ub=3) for i in range(4)]
    atoms = [x[0], x[1], x[2], x[3], x[0] * x[1], x[2] ** 2, dm.exp(x[3])]
    coefs = [0.1, 0.2, 0.3, -0.7, 1e-17, 1e16, 3.0, 1.0]

    def term():
        r = rng.random()
        if r < 0.15:
            return rng.choice([0.1, -0.3, 2.5])  # a constant operand
        t = rng.choice(atoms)
        if r < 0.5:
            t = rng.choice(coefs) * t
        if r > 0.9:
            t = t + rng.choice(atoms)  # an operand that is itself a sum
        return t

    e = x[0] * 1.0 + term()
    for _ in range(rng.randint(1, 60)):
        t = term()
        e = e + t if rng.random() < 0.6 else e - t
    # exact cancellations: a term that is added and later subtracted
    e = e + 0.1 * x[2] - 0.1 * x[2] + x[1] - x[1]
    return m, e


@pytest.mark.parametrize("seed", range(60))
def test_additive_chain_equals_the_nested_build(seed):
    """Bound-neutral: the one-accumulator walk yields the same interned sum, to the
    float bit (``repr`` of the key distinguishes -0.0 and every coefficient), as
    building, interning and flattening the sum of every prefix."""
    from discopt._relax.canonical_expr import _Canonicalizer

    m, e = _random_chain(seed)
    got = _Canonicalizer(m).canon(e)
    want = _nested_chain_reference(_Canonicalizer(m), e)
    assert repr(got.key) == repr(want.key)
    assert got.kind == want.kind


def test_additive_chain_interns_no_prefix_sums():
    """Deterministic work count: an ``n``-term chain interns one sum, not ``n``
    (each prefix sum cost its length, so the walk was O(n^2))."""
    from discopt._relax.canonical_expr import canonicalize

    n = 2000
    m = dm.Model("chain")
    x = [m.continuous(f"x{i}", lb=-1, ub=1) for i in range(n)]
    e = x[0]
    for i in range(1, n):
        e = e + (i % 7 + 1) * x[i]
    m.minimize(e)
    dag = canonicalize(m)
    # a scaled term ``c * x_i`` is itself a one-child sum; a prefix has 2 or more
    sums = [n_ for n_ in dag._intern.values() if n_.kind == "sum" and len(n_.children) > 1]
    assert len(sums) == 1 and len(sums[0].children) == n


def test_root_obbt_stops_quietly_past_its_abort_deadline(caplog):
    """An expired ``abort_deadline`` ends root OBBT before any tightening, with the
    box unchanged and no builder-failure warning (it is a planned stop)."""
    import logging

    from discopt._relax.obbt import obbt_tighten_root

    m = dm.Model("obbt")
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=-3, ub=3)
    m.minimize(x * y)
    m.subject_to(x * y >= 1)
    m.subject_to(x + y <= 1)
    lb, ub = np.array([-3.0, -3.0]), np.array([3.0, 3.0])
    live = obbt_tighten_root(m, lb.copy(), ub.copy(), rounds=1)
    assert live.n_tightened > 0  # the pass does tighten this box when it may build
    with caplog.at_level(logging.WARNING):
        res = obbt_tighten_root(
            m, lb.copy(), ub.copy(), rounds=1, abort_deadline=time.perf_counter() - 1.0
        )
    assert res.n_tightened == 0 and not res.infeasible
    assert np.array_equal(res.lb, lb) and np.array_equal(res.ub, ub)
    assert not [r for r in caplog.records if "OBBT" in r.getMessage()]


def _autocorr_chain_model(n: int, k_max: int):
    """MINLPLib autocorr_bern{n}-{k_max} written in Python: Bernasconi's energy over
    spins ``2x - 1``, expanded into multilinear binary monomials and summed term by
    term (a left-folded ``+`` chain, 20,000+ terms at 55-28)."""
    import collections as _c
    import itertools as _it

    poly: _c.Counter = _c.Counter()
    for k in range(1, k_max):
        for i in range(n - k):
            for j in range(n - k):
                idx = (i, i + k, j, j + k)
                for pick in _it.product((0, 1), repeat=4):
                    coef, cols = 1, set()
                    for take, a in zip(pick, idx):
                        if take:
                            coef *= 2
                            cols.add(a)
                        else:
                            coef *= -1
                    poly[frozenset(cols)] += coef
    m = dm.Model(f"autocorr_{n}_{k_max}")
    x = [m.binary(f"x{i}") for i in range(n)]
    obj = 0
    for cols, coef in sorted(poly.items(), key=lambda t: sorted(t[0])):
        if coef:
            term = coef
            for a in sorted(cols):
                term = term * x[a]
            obj = obj + term
    t = m.continuous("t", lb=-1e7, ub=1e7)
    m.subject_to(obj - t <= 0)
    m.minimize(t)
    return m


@pytest.mark.slow
def test_python_built_long_chain_returns_near_its_time_limit():
    """Before: still canonicalizing at 45 s with ``time_limit=30`` (no return in
    200 s); after the chain fix alone, 34-38 s (root OBBT's objective walk). Now
    ~30 s. Backstop sized well above ``T``."""
    m = _autocorr_chain_model(55, 28)
    t0 = time.perf_counter()
    res = m.solve(time_limit=30)
    wall = time.perf_counter() - t0
    assert res.status in ("time_limit", "feasible", "optimal"), res.status
    assert wall < 30 + 15, wall


def _circle_model():
    m = dm.Model("circle")
    x = m.continuous("x", lb=-1, ub=1)
    y = m.continuous("y", lb=-1, ub=1)
    t = m.continuous("t", lb=-2, ub=2)
    m.minimize(t)
    m.subject_to(t >= x)
    m.subject_to(x**2 + y**2 == 1)
    return m


# --------------------------------------------------------------------------- #
# The issue's full-MINLPLib comment: three more passes inside ``solve()`` ran with
# no deadline -- the #2389 free-column repair, the generic cone pre-gate and the
# exact canonicalization in ``Model.validate``.
# --------------------------------------------------------------------------- #

from discopt import solver as S  # noqa: E402
from test_2389_free_column_repair import _curved, _probe_for, _repair_inputs  # noqa: E402


def _curved_blocks(k: int):
    """``k`` copies of test_2389's curvature-held family, at a KKT point with the
    rounding-size noise an IPM leaves (so rows alone cannot certify it)."""
    m, opt, x1, lam1 = _curved(0.7, 0.1, 0.1, 0.3, k=k)
    x = np.concatenate([np.full(k, x1[0]), np.full(k, x1[1] + 3e-13), np.full(k, x1[2] - 2e-13)])
    return m, opt, x, np.tile(lam1, k)


@pytest.mark.parametrize("k", [8, 32])
def test_free_repair_support_values_sum_only_the_rows_a_probe_moves(k):
    """Each curvature support's value used to be summed over every multiplier row
    (emfl100_3_3: 2,704 supports x 2,620 rows, 27 s per repair, three repairs). It
    is now the base sum plus the rows the probe moved, which are the rows of one
    column: constant here, while the multiplier rows grow with ``k``."""
    m, opt, x, lam = _curved_blocks(k)
    log: list = []
    token = S._FREE_REPAIR_SUPPORT_ROWS.set(log)
    try:
        bound = S._exact_free_repair_bound(*_repair_inputs(m, x, lam), _probe_for(m))
    finally:
        S._FREE_REPAIR_SUPPORT_ROWS.reset(token)
    assert np.isfinite(bound)
    assert opt - 1e-9 * (1 + abs(opt)) <= bound <= opt + 1e-12 * (1 + abs(opt)), (bound, opt)
    assert len(log) >= k, log  # the probe fired: at least one support per block
    assert all(n_rows == 2 * k for _, n_rows in log), log
    assert max(moved for moved, _ in log) <= 2, log


def test_free_repair_declines_past_the_solve_deadline():
    """Past the solve's (role-1) deadline the repair returns ``-inf`` (no repair,
    the caller keeps its bound); with time left it certifies as before."""
    m, opt, x, lam = _curved_blocks(2)
    args = (*_repair_inputs(m, x, lam), _probe_for(m))
    token = S._ROLE1_DEADLINE.set(time.perf_counter() + 3600.0)
    try:
        assert np.isfinite(S._exact_free_repair_bound(*args))
    finally:
        S._ROLE1_DEADLINE.reset(token)
    token = S._ROLE1_DEADLINE.set(time.perf_counter() - 1.0)
    try:
        assert S._exact_free_repair_bound(*args) == -np.inf
    finally:
        S._ROLE1_DEADLINE.reset(token)


def _cone_candidate_model():
    """Two rows that are cone candidates (``x^2 + y^2 <= t^2``-shaped quadratics)
    and one that is not, so the pre-gate tests every row."""
    m = dm.Model("pregate2462")
    x = m.continuous("x", lb=-1, ub=1)
    y = m.continuous("y", lb=-1, ub=1)
    z = m.continuous("z", lb=-1, ub=1)
    m.subject_to(x**2 + y**2 <= 1)
    m.subject_to(x * y + z**2 <= 0.5)
    m.subject_to(dm.exp(x) + y <= 3)
    m.minimize(x + y + z)
    return m


def test_cone_pre_gate_polls_the_pass_deadline(monkeypatch):
    """johnall: the generic cone pre-gate ran every row's candidate test (about 1 s
    each over the distribution budget, 192 rows) before the scan's per-row deadline
    check. It now polls the solve's deadline before each row and gives up
    (``None``, "no generic detection") once it has passed."""
    from discopt._relax import quadratic_cone as qc
    from discopt._relax import soc_rewrite as sr

    m = _cone_candidate_model()
    calls: list = []
    real = qc.cone_candidate
    monkeypatch.setattr(qc, "cone_candidate", lambda c, mm: calls.append(c) or real(c, mm))

    baseline = sr._generic_can_make_model_convex(m, qc)
    n_baseline = len(calls)
    assert n_baseline > 0  # the probe fired
    calls.clear()
    assert sr._generic_can_make_model_convex(m, qc, time.perf_counter() + 3600.0) == baseline
    assert len(calls) == n_baseline
    calls.clear()
    assert sr._generic_can_make_model_convex(m, qc, time.perf_counter() - 1.0) is None
    assert calls == []


def _rows_model(n: int):
    m = dm.Model("canon2462")
    x = m.continuous("x", shape=(n,), lb=0, ub=1)
    for i in range(n):
        m.subject_to(x[i] + 2 * x[(i + 1) % n] <= 1)
    m.minimize(dm.sum(x))
    return m


def test_canonicalization_stops_between_rows_past_its_deadline():
    """telecomsp_nor_sun spent 50 s in ``validate``'s exact like-term collection
    (21,270 rows), before ``time_limit`` reached anything. ``canonicalize_model``
    polls a deadline between rows (never before the first)."""
    from discopt.modeling._exact_polynomial import CanonicalizationExpired, canonicalize_model

    m = _rows_model(5)
    canonicalize_model(m, deadline=time.perf_counter() + 3600.0)
    with pytest.raises(CanonicalizationExpired, match="before row 1 of 5"):
        canonicalize_model(_rows_model(5), deadline=time.perf_counter() - 1.0)
    canonicalize_model(_rows_model(1), deadline=time.perf_counter() - 1.0)  # one row: no poll


def test_solve_returns_time_limit_when_canonicalization_expires(monkeypatch):
    """``Model.solve`` charges the collection to ``time_limit``: when it expires the
    solve returns ``time_limit`` with no search, instead of solving rows it has not
    collected. A streaming solve and an invalid ``time_limit`` get no deadline."""
    from discopt.modeling import core

    assert core._validate_deadline(10.0, 5, stream=True) is None
    assert core._validate_deadline(10.0, float("inf"), stream=False) is None
    assert core._validate_deadline(10.0, -1.0, stream=False) is None
    assert core._validate_deadline(10.0, 5, stream=False) == 15.0

    monkeypatch.setattr(core, "_validate_deadline", lambda t0, tl, st: time.perf_counter() - 1.0)
    res = _rows_model(5).solve(time_limit=30)
    assert res.status == "time_limit"
    assert res.node_count == 0
    assert res.objective is None and res.bound is None
