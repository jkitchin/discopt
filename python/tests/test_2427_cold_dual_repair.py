"""#2427: cold MINLP root LPs through the cold dual plus a local NS dual repair.

``DISCOPT_LP_COLD_DUAL_REPAIR`` (default OFF) routes ``solve_lp_warm_std``'s cold
solves through the equilibrated cold dual and repairs the row duals of any optimal
solve whose certified bound trails its objective (``_ns_dual_repair``).

Measured on hda's root relaxation: the cold primal runs 51k+ phase-1 pivots per LP
(25.8 s for the root, the first LP undecided); the cold dual alone is fast (1.19 s)
but certifies -7062.945890 against today's -7062.846360, because its duals carry
1e-11 noise that the NS bound multiplies by a 9e9 implied box. With the repair the
root takes 1.4 s and certifies -7062.8463597884.
"""

from __future__ import annotations

from pathlib import Path

import discopt.solvers.milp_simplex as MS
import numpy as np
import pytest
import scipy.sparse as sp

_HDA = Path(__file__).parent / "data" / "minlplib_nl" / "hda.nl"
#: hda's root McCormick bound on the default route (flag OFF), measured on the
#: commit that added this test. The flag may not certify anything looser.
_HDA_ROOT_TODAY = -7062.8463598416365
#: hda's global optimum (minlplib.solu); every root bound must sit at or below it.
_HDA_OPT = -5964.534


def _std_form(c, a_ub, b, lb, ub):
    m, n = a_ub.shape
    a_std = sp.hstack([sp.csc_matrix(a_ub), sp.identity(m, format="csc")], format="csc")
    return (
        np.concatenate([c, np.zeros(m)]),
        a_std.tocsc(),
        np.asarray(b, dtype=np.float64),
        np.concatenate([lb, np.zeros(m)]),
        np.concatenate([ub, np.full(m, MS._INF)]),
    )


def _wide_chain_lp():
    """``min -x0``: x0 <= x1 (row 0), x1 - x2 <= 1 (row 1), x1 in [0, 2], x2 in
    [0, 1e9] (the wide column). Optimum -2 at x0 = x1 = 2.

    Exact optimal duals ``y = (-1, 0)``: reduced costs ``d = c - A'y`` are 0 on x0,
    -1 on x1 (at its upper bound) and exactly 0 on x2 and both slacks, so the NS
    bound is -2 = the optimum. Noise of -1e-10 on ``y_1`` turns x2's reduced cost to
    -1e-10, which the NS bound multiplies by x2's 1e9 box: a loss of 0.1.
    """
    c = np.array([-1.0, 0.0, 0.0])
    a = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
    b = np.array([0.0, 1.0])
    lb = np.array([0.0, 0.0, 0.0])
    ub = np.array([10.0, 2.0, 1e9])
    return _std_form(c, a, b, lb, ub), -2.0


def test_repair_recovers_bound_lost_to_dual_noise_on_a_wide_column():
    (c, a_std, b, lb, ub), opt = _wide_chain_lp()
    y_exact = np.array([-1.0, 0.0])
    g_exact = MS._safe_lp_lower_bound(y_exact, c, a_std, b, lb, ub)
    assert g_exact is not None and g_exact == pytest.approx(opt, abs=1e-6)
    y_noisy = y_exact + np.array([0.0, -1e-10])
    g_noisy = MS._safe_lp_lower_bound(y_noisy, c, a_std, b, lb, ub)
    assert g_noisy is not None and g_noisy < opt - 0.05, g_noisy
    repaired = MS._ns_dual_repair(y_noisy, c, a_std, b, lb, ub, opt)
    assert repaired is not None, "the repair found no better multiplier"
    assert repaired == pytest.approx(opt, abs=1e-6)
    assert repaired <= opt + 1e-9, "a repaired NS bound above the LP optimum is unsound"


def test_repair_never_exceeds_the_lp_optimum_on_random_lps():
    """Soundness sweep: the repair only ever returns a rigorous NS value, so on any
    LP it stays at or below the optimum, whatever noise the duals carry."""
    from discopt._rust import solve_lp_warm_csc_py

    rng = np.random.default_rng(2427)
    checked = 0
    for _ in range(40):
        m, n = 6, 8
        a = rng.normal(size=(m, n)) * (10.0 ** rng.integers(-6, 7, size=(m, n)))
        a[rng.random((m, n)) < 0.5] = 0.0
        lb = np.zeros(n)
        ub = 10.0 ** rng.integers(0, 10, size=n).astype(np.float64)
        x0 = rng.random(n) * np.minimum(ub, 1.0)
        b = a @ x0 + rng.random(m)
        c = rng.normal(size=n)
        cs_, a_std, bv, lbs, ubs = _std_form(c, a, b, lb, ub)
        st, x, obj, *_rest = solve_lp_warm_csc_py(
            np.ascontiguousarray(cs_),
            m,
            n + m,
            np.ascontiguousarray(a_std.indptr, dtype=np.int64),
            np.ascontiguousarray(a_std.indices, dtype=np.int64),
            np.ascontiguousarray(a_std.data),
            np.ascontiguousarray(bv),
            np.ascontiguousarray(lbs),
            np.ascontiguousarray(ubs),
            None,
            None,
        )
        if st != "optimal":
            continue
        y = np.asarray(_rest[-2], dtype=np.float64)
        # A primal-feasible point certifies the optimum from above independently.
        x = np.asarray(x)
        assert np.all(a_std @ x - bv < 1e-6 * (1 + np.abs(bv)))
        for scale in (1e-12, 1e-9, 1e-6):
            y_noisy = y + scale * rng.normal(size=m)
            rep = MS._ns_dual_repair(y_noisy, cs_, a_std, bv, lbs, ubs, float(obj))
            if rep is None:
                continue
            assert rep <= float(cs_ @ x) + 1e-7 * (1 + abs(float(cs_ @ x)))
            checked += 1
    assert checked > 0, "the sweep never exercised a repair"


@pytest.mark.skipif(not _HDA.exists(), reason="hda.nl not in the corpus")
def test_hda_root_is_fast_and_no_looser_with_the_flag(monkeypatch):
    """Fails before the change: without the flag's cold dual, hda's root runs the
    cold primal's 51k+ phase-1 pivots (and the variable has no effect)."""
    from discopt._relax.mccormick_lp import MccormickLPRelaxer
    from discopt._rust import profile_counters_py, profile_reset_py
    from discopt.modeling.core import from_nl

    monkeypatch.setenv("DISCOPT_LP_COLD_DUAL_REPAIR", "1")
    m = from_nl(str(_HDA))
    lb = np.concatenate([np.asarray(v.lb, dtype=np.float64).ravel() for v in m._variables])
    ub = np.concatenate([np.asarray(v.ub, dtype=np.float64).ravel() for v in m._variables])
    before = dict(MS.SAFE_BOUND_OUTCOMES)
    profile_reset_py()
    r = MccormickLPRelaxer(m).solve_at_node(lb, ub)
    pivots = profile_counters_py().get("Phase1Pivots", 0)
    assert r.status == "optimal"
    assert r.lower_bound is not None
    assert r.lower_bound <= _HDA_OPT
    assert r.lower_bound >= _HDA_ROOT_TODAY - 1e-9 * abs(_HDA_ROOT_TODAY)
    assert MS.SAFE_BOUND_OUTCOMES["ns_repaired"] > before.get("ns_repaired", 0)
    assert pivots < 5000, f"{pivots} cold-primal phase-1 pivots: the cold dual did not run"


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_COLD_DUAL_REPAIR", raising=False)
    assert MS._cold_dual_repair_enabled() is False
