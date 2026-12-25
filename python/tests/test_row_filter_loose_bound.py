"""A loose certified root bound is recovered by the #671 row-filtered re-solve.

#1229's ``dual_slack_basis`` free-column fix lets the warm simplex converge on hda's
root McCormick LP instead of hitting its iteration limit. The vertex is primal
feasible at -64675.25, but the Neumaier-Shcherbina bound read off its duals is
-5.71e6, and the failure-triggered row filter no longer fired. Re-solving with the
float64-intractable rows dropped certifies -64675.2492, which is sound: the
filtered LP is a superset of the original.

**#1296 superseded the loose-bound trigger on this instance, and the numbers below
are retracted as a description of the current tree.** #1296's tiny-entry gate
withdraws the certificate on hda's root McCormick LP (measured:
``MilpTinyEntryDecert == 1`` with ``DISCOPT_PROFILE=1``), which routes the node
through #671's *failure* trigger — the one the loose-bound flag does not gate. The
loose-bound re-solve therefore no longer fires here, and the two flag arms this
test used to compare are now identical (both −64675.249181289175). Measured over
the whole 66-instance in-repo corpus at this head, the loose-bound flag changes the
certified root bound on **0** instances: it is inert corpus-wide, so there is no
other instance to retarget the old assertion at.

What still discriminates on hda is the row filter *as a whole*: measured at this
head, ``DISCOPT_RELAX_ROW_FILTER=0`` certifies −77002.685837 and the default
certifies −64675.249181, a 1.19x tightening. That is what the assertions below
pin, together with soundness on both arms. The 50x bar is gone because the
pathology it guarded — a root bound six to eleven orders of magnitude below the
vertex — no longer occurs on this LP, not because the bar was inconvenient.

The absolute values moved with #1256 and the assertion below is relational as a
result. hda carries three rows of the form ``x == -log(c*4**(a + b*x0) - c)``;
``4**t`` used to canonicalize to an OPAQUE node — no envelope, so the whole row
went to the interval treatment — and now lowers to ``exp(ln(4)*t)``, which the
univariate table relaxes. Over the DECLARED box ``x0 in [0, 40]`` that exp spans
13 decades, and the envelope rows it emits carry coefficients to match: the LP
vertex is unchanged but the Neumaier-Shcherbina bound read off its duals degrades
(measured at this raw box: -5.71e6 -> -9.99e11 with the filter off). The filter
still does its job on it — -9.99e11 -> -1.38e9, a 725x recovery, where before it
was -5.71e6 -> -64675, an 88x one — and the bound stays sound either way. This is
a RAW-box call, and every real solve runs FBBT/OBBT first: measured end to end on
hda, the bound is unchanged at a 10 s limit (-124296.879066 vs -124296.879048)
and BETTER at 60 s (-64510.17 on both runs, against -122962 / -141697 across two
baseline runs — same status and node count, 3). Tightening the certified bound
under ill-conditioned envelope rows is the recorded interval max-combine
follow-up, not something this test should pin to a constant that only held for
one lowering of one operator.

**#2236 moved the premise again.** The row filter fires on a root LP that produced no
usable certified bound. With ``DISCOPT_LP_PRIMAL_DUAL_CLEANUP`` (default ON) the cold
primal's bounds-refused optimum on this LP is re-optimized by the dual simplex and comes
back ``optimal`` -- with an NS safe bound of -15,075,999.9 read off its duals. The #671
trigger therefore also fires on an ``optimal`` solve whose safe bound is missing or
loose against its objective by ``_LOOSE_BOUND_REL_GAP`` (before that change the
clean-up's root certified only -7062.951, 0.104 looser than the clean-up-OFF arm's
-7062.847; with it, -7062.846, tighter than both). The filter test below runs with the
engine's rescues off, as the other pinned-fallback tests do
(``conftest.rerun_with_lp_rescue_off``); ``test_dual_cleanup_decides_the_unfiltered_root_lp``
and ``test_cleanup_root_is_not_looser_than_the_failed_lp_path`` pin the new default.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import (
    LP_DEVEX,
    LP_RESCUE_OFF,
    LU_FERAL,
    rerun_on_feral,
    rerun_with_env,
    rerun_with_lp_rescue_off,
)
from discopt._relax.mccormick_lp import MccormickLPRelaxer
from discopt.modeling.core import from_nl

_HDA = Path(__file__).parent / "data" / "minlplib_nl" / "hda.nl"
_HDA_OPT = -5964.534084  # minlplib.solu
#: Minimum tightening the #671 row filter must still deliver on hda, as a factor on
#: the unfiltered bound's distance to zero. Measured at this head: −77002.685837 ->
#: −64675.249181, a 1.19x tightening. The bar is 1.05x so the test states "the
#: filter still earns its keep" with ~4x of headroom while still rejecting an inert
#: filter (1.00x) — see the module docstring for why the old 50x bar is gone.
_MIN_FILTER_GAIN = 1.05


def _root_bound(separate: bool = True):
    model = from_nl(str(_HDA))
    lb = np.concatenate([np.asarray(v.lb, dtype=np.float64).ravel() for v in model._variables])
    ub = np.concatenate([np.asarray(v.ub, dtype=np.float64).ravel() for v in model._variables])
    return MccormickLPRelaxer(model).solve_at_node(lb, ub, separate=separate)


def test_hda_root_bound_is_not_the_loose_safe_bound(monkeypatch, request):
    """The row filter must FIRE on hda and must tighten the certified root bound.

    Relational rather than a constant: what #671 owns is the difference between
    the two certified bounds on the same LP, and pinning the absolute value made
    the test a hostage of how one operator happens to be lowered (see the module
    docstring). The arms are the filter as a whole — ``DISCOPT_RELAX_ROW_FILTER``
    — because the narrower loose-bound flag no longer changes this bound, or any
    bound in the corpus, after #1296.

    The comparison is a DIVISION, and an earlier draft of this assertion got that
    wrong in a way worth keeping on record. Both bounds are large and negative
    here, so ``k * without`` moves *away* from zero: written that way the condition
    reads ``|with| < k*|without|``, permitting the filter to make the bound LOOSER
    and still pass. Worse, it cannot fail at all — ``mccormick_lp`` keeps the larger
    of the two certified bounds (``if _filtered_bound > bound``), so
    ``with >= without`` holds by construction, and with ``without < 0`` that gives
    ``k*without < without <= with`` for any ``k > 1``. Dividing is the tightening
    direction: ``without / k`` moves TOWARD zero.
    """
    # #2236: the filter fires only on a failed LP. On feral: the premise is feral's
    # pivot path. Measured on the default ``hfactor`` factorization with the rescues
    # off, the unfiltered LP comes back optimal at a loose -2.195e8 and the filtered one
    # at -1.431e10, so the filter does not tighten there; with the rescues on (the
    # default) the filtered root certifies -7062.846 on both factorizations
    # (``test_cleanup_root_is_not_looser_than_the_failed_lp_path``). On Devex pricing
    # too: under DSE with exact starts (the default since 2026-12-02) on feral with the
    # rescues off, the unfiltered LP does not fail -- it certifies -7062.951, and the
    # filtered one -7062.847 -- so the filter has nothing to tighten there either.
    if rerun_with_lp_rescue_off(request, lu_feral=True, devex=True):
        return
    # The filter's subject is a loose LP, and distributed products (default ON since
    # #2896) remove it here: both arms certify -7062.85, see
    # ``test_distributed_products_keep_the_hda_root_tight``.
    monkeypatch.setenv("DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS", "0")
    # Both arms without the cut rounds, and always the SAME setting on both: the bar is
    # relational, and a separated filtered bound against an unseparated unfiltered one
    # would clear it with an inert filter (measured in this env: unfiltered -1.6155e6
    # separated, -2.2263e8 not). What #671 owns is the root LP's certified bound; the
    # filter under separation is pinned by
    # ``test_cleanup_root_is_not_looser_than_the_failed_lp_path``. Separating cost this
    # test its time budget: the unfiltered arm took 29.5 s with the cut rounds and 9.8 s
    # without (filtered arm ~10 s either way), and the whole test ran 75-95 s under CI
    # coverage against its 120 s timeout, which it hit on main.
    with_filter = _root_bound(separate=False)
    assert with_filter.status == "optimal"
    assert with_filter.lower_bound is not None
    assert with_filter.lower_bound <= _HDA_OPT, "the certified bound must stay sound"

    monkeypatch.setenv("DISCOPT_RELAX_ROW_FILTER", "0")
    without = _root_bound(separate=False)
    assert without.lower_bound is not None
    assert without.lower_bound <= _HDA_OPT, "the unfiltered bound must be sound too"
    # The "fraction of the distance to zero" form below is stated for a NEGATIVE
    # unfiltered bound, which is the regime this LP is in and the reason the
    # filter exists. Fail loudly rather than pass vacuously if that ever changes.
    assert without.lower_bound < 0.0, (
        f"unfiltered bound {without.lower_bound!r} is not negative; the "
        "tightening comparison below no longer says what it means"
    )
    required = without.lower_bound / _MIN_FILTER_GAIN
    assert with_filter.lower_bound > required, (
        f"the row-filtered re-solve barely moved the bound: "
        f"{without.lower_bound!r} -> {with_filter.lower_bound!r} "
        f"(needs > {required!r}, i.e. a {_MIN_FILTER_GAIN:g}x tightening)"
    )


# slow + correctness: one hda relaxation build in a subprocess; checks hda's optimum.
@pytest.mark.slow
@pytest.mark.correctness
def test_presolved_start_decides_the_unfiltered_undistributed_root(monkeypatch, request):
    """#2894, ``DISCOPT_LP_PRESOLVE_UNAUDITED_START=1`` (default OFF): the LP the row filter
    is needed for (about -2.2e8 unfiltered) is decided from a presolved basis that is
    otherwise discarded for a small feasibility miss."""
    env = {**LP_RESCUE_OFF, **LU_FERAL, **LP_DEVEX, "DISCOPT_LP_PRESOLVE_UNAUDITED_START": "1"}
    if rerun_with_env(request, env):
        return
    monkeypatch.setenv("DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS", "0")
    monkeypatch.setenv("DISCOPT_RELAX_ROW_FILTER", "0")
    res = _root_bound(separate=False)
    assert res.status == "optimal" and res.lower_bound is not None
    assert res.lower_bound <= _HDA_OPT, "the certified bound must stay sound"
    assert res.lower_bound > -7062.847 * 1.01, res.lower_bound


# slow + correctness: one hda relaxation build in a subprocess; checks hda's optimum.
@pytest.mark.slow
@pytest.mark.correctness
def test_distributed_products_keep_the_hda_root_tight(monkeypatch, request):
    """#2896: the interaction that kept ``DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS`` off
    (#1944: -5.4e6 with the row filter off) is gone. In the configuration where the
    undistributed LP needs the filter, the distributed one certifies without it."""
    if rerun_with_lp_rescue_off(request, lu_feral=True, devex=True):
        return
    monkeypatch.setenv("DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS", "1")
    monkeypatch.setenv("DISCOPT_RELAX_ROW_FILTER", "0")
    res = _root_bound(separate=False)
    assert res.status == "optimal" and res.lower_bound is not None
    assert res.lower_bound <= _HDA_OPT, "the certified bound must stay sound"
    assert res.lower_bound > -7062.847 * 1.01, res.lower_bound


# slow + correctness: one hda relaxation build is ~30 s locally, 35.7 s on CI, over the
# fast lane's 15 s budget; it validates the certified bound against hda's optimum.
@pytest.mark.slow
@pytest.mark.correctness
def test_dual_cleanup_decides_the_unfiltered_root_lp(monkeypatch, request):
    """Fails before #2236: with the row filter off, hda's raw-box root LP failed and
    its certified bound was -15,075,999.9. The default dual clean-up decides the LP,
    and the bound is within 1% of the row-filtered one (-7062.847), and sound.

    On feral (``conftest.rerun_on_feral``): the failure the clean-up decides is feral's
    bounds refusal. On the default ``hfactor`` factorization the same LP is not refused:
    it comes back optimal with a loose NS bound (-2.195e8, measured), which the clean-up
    does not act on; the default row filter then certifies -7062.846, pinned by
    ``test_cleanup_root_is_not_looser_than_the_failed_lp_path``."""
    if rerun_on_feral(request):
        return
    monkeypatch.setenv("DISCOPT_RELAX_ROW_FILTER", "0")
    res = _root_bound()
    assert res.status == "optimal" and res.lower_bound is not None
    assert res.lower_bound <= _HDA_OPT, "the certified bound must stay sound"
    assert res.lower_bound > -7062.847 * 1.01, res.lower_bound


#: hda's certified raw-box root with the #2236 clean-up OFF: the cold primal fails, the
#: #671 filter fires, and the filtered LP certifies this.
_HDA_ROOT_CLEANUP_OFF = -7062.847167439391
#: The same root with distributed affine products, another LP (#2896).
_HDA_ROOT_DISTRIBUTED = -7062.851341697054


# slow + correctness: one hda relaxation build (~30 s); validates against hda's optimum.
@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.parametrize(
    "distribute,reference",
    [
        # The shipped LP: distributed products are default ON (#2896).
        pytest.param(None, _HDA_ROOT_DISTRIBUTED, id="shipped"),
        # The LP the #2236 reference was measured on.
        pytest.param("0", _HDA_ROOT_CLEANUP_OFF, id="undistributed"),
        # The same LP on the default pivot rule (#2894): another dual vertex, whose safe
        # bound is the shipped LP's, 7e-7 relative below the reference above.
        pytest.param("0", _HDA_ROOT_DISTRIBUTED, id="undistributed_default_pivots"),
    ],
)
def test_cleanup_root_is_not_looser_than_the_failed_lp_path(
    monkeypatch, request, distribute, reference
):
    """Fails before #2236's early-trigger change (-7062.951): the clean-up decided hda's
    root LP ``optimal`` with an unusable NS bound, so the #671 filter did not fire. With
    the row filter at its default, the certified root is no looser than the clean-up-OFF
    path's, and sound."""
    if distribute is None:
        monkeypatch.delenv("DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS", raising=False)
    else:
        # The clean-up-OFF reference belongs to the pivot rule before #2894.
        refusal = "0" if reference == _HDA_ROOT_CLEANUP_OFF else "1"
        if rerun_with_env(request, {"DISCOPT_LP_PRIMAL_PIVOT_REFUSAL": refusal}):
            return
        monkeypatch.setenv("DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS", distribute)
    res = _root_bound()
    assert res.status == "optimal" and res.lower_bound is not None
    assert res.lower_bound <= _HDA_OPT, "the certified bound must stay sound"
    assert res.lower_bound >= reference - 1e-9 * abs(reference), res.lower_bound


@pytest.mark.parametrize(
    "flag", ["DISCOPT_RELAX_ROW_FILTER_LOOSE_BOUND", "DISCOPT_RELAX_ROW_FILTER"]
)
def test_opt_out_keeps_a_valid_bound(monkeypatch, flag):
    """Each opt-out arm still certifies a sound root bound.

    Without the cut rounds (``separate=False``): what an opt-out must not break is the
    bound the root LP certifies, not separation. With them, the ``DISCOPT_RELAX_ROW_FILTER``
    arm took 162 s here once ``DISCOPT_LP_PRIMAL_SKIP_FIXED`` made its first bound usable
    (-1.88e6 against -2.20e8), so the loop ran 7 rounds instead of 1, each paying a cold
    primal phase 1 of 50k-178k pivots on this badly scaled LP (PR #2425 CI;
    highs-mip-replacement-plan 8.30). That cost is the open gap 8.30 records; the
    separating arm of the filter is ``test_cleanup_root_is_not_looser_than_the_failed_lp_path``.
    """
    monkeypatch.setenv(flag, "0")
    res = _root_bound(separate=False)
    assert res.status == "optimal" and res.lower_bound is not None
    assert res.lower_bound <= _HDA_OPT
