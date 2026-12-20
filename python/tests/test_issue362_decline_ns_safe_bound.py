"""Regression tests for #362 part (b): NS safe bound at the certification edge.

Root cause (``docs/dev/nvs05-decline-taint-2026-07-16.md``): at nvs05's
certification edge one node LP (99 cols / 378 rows, coefficient magnitude up to
2.3e9 from the lifted square/product envelopes at aux scale ~1.85e8 = 13600²)
defeats BOTH in-house warm simplex attempts (bare and equilibrated: numerical /
iteration-limit), and the generic cold path that then solves it ``optimal``
(LP optimum 5.470728) carries no certificate of its own. ``_certify`` therefore
sees ``safe_bound=None`` on a fully-finite LP, and its conditioning guard
(``_max_finite_magnitude`` 2.3e9 > 1e7) rightly refuses to trust the raw vertex
— so the node produces NO bound, its NLP-failure sentinel survives, and it is
non-rigorously sentinel-fathomed carrying pop-time floor 5.469616: 2.4e-4 below
the incumbent 5.4709341, just outside the 1e-4 certification tolerance. One
declined node keeps the whole exhausted tree at ``feasible``.

Meanwhile both failed warm attempts had ALREADY yielded rigorous
Neumaier–Shcherbina safe bounds from their own dual candidates (5.288 bare,
5.4658 equilibrated) — valid for ANY multiplier vector by weak duality — and
threw them away.

Fix (same flag as #517, ``DISCOPT_NODE_NUMERICAL_DUAL_BOUND``; shipped
default OFF under the bound-changing regime, graduated to default ON after the
gates below — ``=0`` restores the legacy behavior): surface the stashed NS
bound as ``safe_bound`` on an
``optimal`` generic-path solve, so ``_certify`` certifies the node (which then
*branches* on its rigorous bound instead of tainting the tree). A finite NS
bound is itself a proof the LP is bounded, so this can never fabricate a bound
on a genuinely unbounded relaxation (himmel16 class).

Measured (in-container, 2026-07-16): nvs05 default config, tl=180 — flag OFF
``feasible`` / bound 5.469616074027518 / 173 nodes (byte-identical to
pre-change); flag ON ``optimal`` / bound 5.4705684830157715 / 179 nodes — the
first full rigorous certificate on nvs05 (issue #362).

The declining node LP is vendored verbatim (``data/nvs05_node171_decline_lp.npz``,
extracted from the live solve) so the unit tests below exercise the exact
warm-fails/equilibrated-fails/generic-optimal chain without a 100 s solve.
"""

import math
import os

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import LP_RESCUE_OFF, rerun_with_env

_DATA = os.path.join(os.path.dirname(__file__), "data")
_LP_NPZ = os.path.join(_DATA, "nvs05_node171_decline_lp.npz")
_NVS05_NL = os.path.join(_DATA, "minlplib", "nvs05.nl")

_FLAG = "DISCOPT_NODE_NUMERICAL_DUAL_BOUND"
_NVS05_OPT = 5.4709341  # MINLPLib reference optimum (minimize)
# The vendored node LP's true optimum (generic cold path, internally
# equilibrated + dual-feasibility-verified): any valid NS bound must stay below.
_NODE_LP_OPT = 5.470728084010654


def _load_decline_lp():
    d = np.load(_LP_NPZ)
    A = sp.csr_matrix((d["A_data"], d["A_indices"], d["A_indptr"]), shape=tuple(d["A_shape"]))
    bounds = [(float(lo), float(hi)) for lo, hi in d["bounds"]]
    return d["c"], A, d["b_ub"], bounds, float(d["obj_offset"][0])


def _solve_decline_lp():
    from discopt._relax.milp_relaxation import MilpRelaxationModel

    c, A, b, bounds, off = _load_decline_lp()
    milp = MilpRelaxationModel(c, A, b, bounds, obj_offset=off)
    return milp.solve(backend="simplex")


def test_decline_lp_flag_on_surfaces_ns_safe_bound(monkeypatch):
    """Flag ON: the generic-path optimal result carries the stashed NS safe
    bound (fails before the #362 fix: ``safe_bound=None`` → node declined)."""
    monkeypatch.setenv(_FLAG, "1")
    res = _solve_decline_lp()
    assert res.status == "optimal", f"vendored LP must solve optimal, got {res.status}"
    assert res.safe_bound is not None, (
        "the NS safe bound recovered from the failed warm/equilibrated duals "
        "must be surfaced on the generic-path optimal result (#362)"
    )
    assert math.isfinite(res.safe_bound)
    # Soundness: an NS bound is valid for ANY dual, so it never exceeds the
    # LP's true optimum (weak duality).
    assert res.safe_bound <= _NODE_LP_OPT + 1e-9, (
        f"UNSOUND: NS safe bound {res.safe_bound!r} exceeds the LP optimum {_NODE_LP_OPT}"
    )
    # Usefulness: at the certification edge the bound must be materially above
    # the rest of the frontier (the measured equilibrated-dual value is 5.4658).
    assert res.safe_bound >= 5.0, f"NS bound unexpectedly loose: {res.safe_bound!r}"


def test_decline_lp_flag_disabled_restores_legacy_baseline(monkeypatch, request):
    """Flag disabled (=0, the graduation escape hatch): the generic path reports
    no certificate — the pre-#362 legacy search is reachable and unchanged. Run with
    the #2212 engine stage off and primal pricing of fixed columns restored
    (``DISCOPT_LP_PRIMAL_SKIP_FIXED=0``): each now decides this LP and certifies it, so
    the legacy baseline is the engine without them (see the next test). On feral's
    ``Markowitz`` pivot order too: under #2708's default ``MarkowitzSuhl`` the plain
    engine decides this LP and certifies its optimum (5.470728084, sound), so the
    legacy failure this test pins is a property of the older order."""
    env = {**LP_RESCUE_OFF, "DISCOPT_LP_PRIMAL_SKIP_FIXED": "0", "DISCOPT_LU_PIVOTING": "markowitz"}
    if rerun_with_env(request, env):
        return
    monkeypatch.setenv(_FLAG, "0")
    res = _solve_decline_lp()
    assert res.status == "optimal"
    assert res.safe_bound is None, (
        f"flag disabled must leave the generic path certificate-free, got {res.safe_bound!r}"
    )


def test_default_pricing_decides_the_decline_lp_without_the_flag(monkeypatch, request):
    """With the engine stages off but primal pricing skipping fixed columns (the default
    since #1953), the warm solve no longer breaks down on this LP: it is decided and
    certified with the flag disabled. Measured: safe bound 5.470728084009397 against
    the LP optimum 5.470728084010654 (flag 0); ``None`` with ``DISCOPT_LP_PRIMAL_SKIP_FIXED=0``.

    Pinned to the fixed 48-update refactorization path it was measured on: on HiGHS's
    clock (#2705, default ON 2026-12-20) the warm solve without the engine rescues
    returns no safe bound here, and the default (rescues on) certifies it, which
    ``test_default_engine_certifies_the_decline_lp_on_the_clock`` pins."""
    if rerun_with_env(request, {**LP_RESCUE_OFF, "DISCOPT_LP_REFAC_SYNTHETIC_CLOCK": "0"}):
        return
    monkeypatch.setenv(_FLAG, "0")
    res = _solve_decline_lp()
    assert res.status == "optimal"
    assert res.safe_bound is not None and math.isfinite(res.safe_bound)
    assert res.safe_bound <= _NODE_LP_OPT + 1e-9, (
        f"UNSOUND: NS safe bound {res.safe_bound!r} exceeds the LP optimum {_NODE_LP_OPT}"
    )
    assert res.safe_bound >= 5.0, f"NS bound unexpectedly loose: {res.safe_bound!r}"


def test_default_engine_certifies_the_decline_lp_on_the_clock(monkeypatch, request):
    """The default engine (rescues on, HiGHS's refactorization clock) decides and
    certifies the decline LP with the flag disabled. Measured 2026-12-20: safe bound
    5.470728084009394 against the LP optimum 5.470728084010654."""
    if rerun_with_env(request, {"DISCOPT_LP_REFAC_SYNTHETIC_CLOCK": "1"}):
        return
    monkeypatch.setenv(_FLAG, "0")
    res = _solve_decline_lp()
    assert res.status == "optimal"
    assert res.safe_bound is not None and math.isfinite(res.safe_bound)
    assert res.safe_bound <= _NODE_LP_OPT + 1e-9, (
        f"UNSOUND: NS safe bound {res.safe_bound!r} exceeds the LP optimum {_NODE_LP_OPT}"
    )
    assert res.safe_bound >= 5.0, f"NS bound unexpectedly loose: {res.safe_bound!r}"


@pytest.mark.slow
def test_nvs05_flag_on_certifies_global_optimum(monkeypatch):
    """End-to-end (issue #362 part b): with the flag ON, nvs05 under the default
    config produces a sound dual bound past the 5.0 bar — and, once the tree
    exhausts, a full rigorous certificate (measured in-container: ``optimal`` /
    bound 5.47057 / ~110 s wall)."""
    monkeypatch.setenv(_FLAG, "1")
    import discopt.modeling as dm

    r = dm.from_nl(_NVS05_NL).solve(time_limit=180)
    assert r.objective is not None and abs(r.objective - _NVS05_OPT) < 1e-2
    assert r.bound is not None and math.isfinite(r.bound)
    # Soundness first: the reported dual bound never crosses the oracle optimum
    # and never crosses the incumbent (certificate invariant, minimize).
    assert r.bound <= _NVS05_OPT + 1e-3, f"UNSOUND: bound {r.bound!r} crosses the optimum"
    assert r.bound <= r.objective + 1e-9
    # Issue #362 (b) acceptance: the dual bound certifies past 5.0.
    assert r.bound >= 5.0, f"nvs05 dual bound did not certify: {r.bound!r}"
    # No false certificate: "optimal" is only legitimate with a closed gap.
    if r.status == "optimal":
        gap = (r.objective - r.bound) / max(1.0, abs(r.objective))
        assert gap <= 1e-3, f"false certificate: status=optimal with gap {gap:.3g}"
