"""#2591: an OA master whose certificate the #1296 tiny-entry gate withdrew.

The fixture is the first master the convex LP/NLP route built on MINLPLib
``sssd08-04persp`` with the shared-service tangent cuts of #2591 added (dumped from
``solve_milp_lazy_csc_py``; standard form ``A z = b``, slacks after the structural
columns). Two entries trip the gate:

* row 53 holds ``-5.55e-17`` on the service column 47: roundoff of an OA tangent's
  zero partial derivative, on a column declared ``[0, inf)``.
  ``DISCOPT_MILP_TINY_ENTRY_CUTOFF`` (Rust) re-tests the gate over the cutoff box.
* row 51 holds a genuine ``-1.3e-6`` on column 46, whose other entries are the
  model's objective-defining row (``objvar = sum c_j x_j``) at ``+-67691.6``: a
  1.9e-11 ratio the MILP engine cannot represent. ``DISCOPT_OA_MASTER_ROW_SCALE``
  (``oa._build_master_milp_data``) scales the model's linear rows by exact powers
  of two.

Each flag alone leaves the master decertified; both together certify it.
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
    )
    counters = dict(R.profile_counters_py())
    return out, counters


@pytest.mark.parametrize(
    ("scale", "cutoff", "certified"),
    [(False, False, False), (True, False, False), (False, True, False), (True, True, True)],
)
def test_both_fixes_are_needed_and_together_certify(monkeypatch, scale, cutoff, certified):
    monkeypatch.setenv("DISCOPT_PROFILE", "1")
    monkeypatch.setenv("DISCOPT_MILP_TINY_ENTRY_CUTOFF", "1" if cutoff else "0")
    d, m, n, ns = _load()
    if scale:
        vals, b, n_scaled = _model_row_scaled(d, m, n)
        assert n_scaled >= 1  # the objective-defining row pair, at least
    else:
        vals, b = d["data"], d["b"]
    out, counters = _solve(d, m, n, ns, vals, b)
    status, obj, bound = out[0], out[2], out[3]
    # The gate ran: it either withdrew the certificate or kept it under the cutoff.
    assert counters["MilpTinyEntryDecert"] + counters["MilpTinyEntryCutoffKept"] >= 1, counters
    assert math.isfinite(obj), out
    if certified:
        assert status == "optimal", out
        assert counters["MilpTinyEntryDecert"] == 0, counters
        assert math.isfinite(bound) and bound <= obj + 1e-6 * max(1.0, abs(obj)), out
    else:
        assert status != "optimal", out
        assert counters["MilpTinyEntryDecert"] >= 1, counters
        assert bound is None or bound == -math.inf, out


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
