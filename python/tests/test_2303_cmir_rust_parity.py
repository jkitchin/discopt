"""#2303: ``separate_cmir`` evaluates its rows in Rust (``discopt._rust.cmir_rows_py``),
and the Rust function returns the same bits as the Python reference ``_cmir_row``.

The Python loop over rows was ~85% of NLP-BB's root-cut stage on #2303's GDP. The port
is bound-neutral by construction: same cuts, same rounds, same tree. These tests pin
that: every row's result (cut or not, coefficients, rhs, violation) compared bit for
bit, on generated rows and on the rows a real root-cut stage hands the separator.
Each test counts its comparisons and fails if it made none (CLAUDE.md §6).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from discopt._relax import cmir_cuts as C
from discopt._rust import cmir_rows_py

pytestmark = pytest.mark.usefixtures("python_routes")

DATA = Path(__file__).parent / "data" / "minlplib_nl"


def _rust_row(a, b, xstar, lb, ub, is_int):
    return cmir_rows_py(
        np.ascontiguousarray(np.asarray(a, dtype=np.float64)[None, :]),
        np.array([float(b)]),
        np.ascontiguousarray(xstar, dtype=np.float64),
        np.ascontiguousarray(lb, dtype=np.float64),
        np.ascontiguousarray(ub, dtype=np.float64),
        np.ascontiguousarray(is_int, dtype=bool),
    )[0]


def _same(ref, got) -> bool:
    if ref is None or got is None:
        return ref is None and got is None
    return ref[0].tobytes() == got[0].tobytes() and ref[1] == got[1] and ref[2] == got[2]


def _random_row(rng, n):
    """A row of the kinds the stage builds: integer columns with integral bounds, some
    one-sided or free continuous columns, coefficients near and far from integers."""
    is_int = rng.random(n) < 0.6
    lb = np.where(rng.random(n) < 0.15, -np.inf, np.floor(rng.uniform(-3, 2, n)))
    ub = np.where(rng.random(n) < 0.15, np.inf, lb + np.floor(rng.uniform(1, 6, n)))
    lb[np.isinf(lb) & np.isinf(ub)] = 0.0  # mostly bounded on at least one side
    lo = np.where(np.isfinite(lb), lb, ub - 5.0)
    hi = np.where(np.isfinite(ub), ub, lb + 5.0)
    xstar = rng.uniform(lo, hi)
    a = rng.normal(0, 3, n) * (rng.random(n) < 0.7)
    near = rng.random(n) < 0.3
    a[near] = np.round(a[near]) + rng.choice([0.0, 1e-10, -1e-10, 0.5], near.sum())
    b = float(a @ xstar) + rng.choice([0.0, rng.uniform(0, 2)])
    return a, b, xstar, lb, ub, is_int


def test_rust_rows_match_the_python_reference_bit_for_bit():
    rng = np.random.default_rng(2303)
    compared = cuts = 0
    for _ in range(4000):
        n = int(rng.integers(1, 40))
        args = _random_row(rng, n)
        ref, got = C._cmir_row(*args), _rust_row(*args)
        assert _same(ref, got), args
        compared += 1
        cuts += ref is not None
    assert compared == 4000 and cuts >= 200, (compared, cuts)


@pytest.mark.parametrize(
    ("b", "exc"),
    [(np.inf, OverflowError), (np.nan, ValueError)],
)
def test_a_non_finite_rhs_raises_the_reference_exception(b, exc):
    args = (np.array([1.0]), b, np.array([0.5]), np.array([0.0]), np.array([1.0]), [True])
    with pytest.raises(exc):
        C._cmir_row(*args)
    with pytest.raises(exc):
        _rust_row(*args)


def test_a_real_root_cut_stage_gets_the_reference_rows(monkeypatch):
    """flay02m on NLP-BB: every batch ``separate_cmir`` sends to Rust is re-evaluated
    row by row by the Python reference, and must agree bit for bit."""
    import discopt._rust as R
    import discopt.solvers._root_cuts as RC
    from discopt.modeling.core import from_nl

    monkeypatch.setenv("DISCOPT_CONVEX_KERNEL", "0")
    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    counts = {"rows": 0, "cuts": 0, "stage": 0}
    real_rows = R.cmir_rows_py

    def checked(rows, b, xstar, lb, ub, is_int):
        got = real_rows(rows, b, xstar, lb, ub, is_int)
        for i in range(rows.shape[0]):
            ref = C._cmir_row(rows[i], float(b[i]), xstar, lb, ub, is_int)
            assert _same(ref, got[i]), i
            counts["rows"] += 1
            counts["cuts"] += ref is not None
        return got

    real_stage = RC.generate_root_cuts

    def stage(*a, **k):
        counts["stage"] += 1
        return real_stage(*a, **k)

    monkeypatch.setattr(R, "cmir_rows_py", checked)
    monkeypatch.setattr(RC, "generate_root_cuts", stage)
    r = from_nl(str(DATA / "flay02m.nl")).solve(time_limit=60)
    assert counts["stage"] >= 1, "the root-cut stage never ran"
    assert counts["rows"] > 1000 and counts["cuts"] > 0, counts
    assert r.status == "optimal" and r.gap_certified
