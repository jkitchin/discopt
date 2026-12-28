"""Regression tests for the #671 float64-intractable-row filter.

hda-class relaxations emit a small set of rows whose coefficients span more
orders than float64 can resolve at the LP feasibility tolerance (hda: 130 rows,
raw spread 2.837e26). Those rows made every float64 LP engine false-fail while
contributing zero root tightness (measured:
``docs/dev/hda-certification-rowfilter-entry-2026-07-18.md``).

Fix (flag ``DISCOPT_RELAX_ROW_FILTER`` / ``SolverTuning.relax_row_filter``,
default OFF): **failure-triggered** — only when a node LP breaks down without a
certified verdict (``numerical``, or a spurious ``infeasible`` with no Farkas
proof) does ``mccormick_lp._solve_at_node_impl`` drop such rows and re-solve
once. Sound by construction — removing relaxation rows yields a superset
feasible region (a valid, weaker outer approximation), so the bound can only
loosen, never falsify. Firing only on failure keeps every already-solving node
byte-identical (its LP is optimal/Farkas-infeasible, so the filter never runs).
"""

import math
import os

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp

_NL_DATA = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")
_FLAG = "DISCOPT_RELAX_ROW_FILTER"
_HDA_OPT = -5964.534084  # published MINLPLib global optimum


def test_flag_defaults_on(monkeypatch):
    """Graduated default ON (#671, 2026-07-18); ``=0`` opts out."""
    monkeypatch.delenv(_FLAG, raising=False)
    from discopt.solver_tuning import SolverTuning

    assert SolverTuning().relax_row_filter is True
    monkeypatch.setenv(_FLAG, "0")
    assert SolverTuning().relax_row_filter is False
    monkeypatch.setenv(_FLAG, "1")
    assert SolverTuning().relax_row_filter is True


class _FakeMilp:
    def __init__(self, a_ub, b_ub):
        self._A_ub = a_ub
        self._b_ub = b_ub


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_filter_drops_wide_rows_and_keeps_normal_ones(sparse):
    """The helper drops exactly the float64-intractable rows (ratio > 1e6 or a
    coefficient outside [1e-8, 1e8]), preserves normal and empty rows, and keeps
    the container kind."""
    from discopt._relax.milp_relaxation import _filter_unresolvable_rows

    a = np.array(
        [
            [1.0, 2.0, 0.0],  # normal — keep
            [6.3e10, -1.0, 0.0],  # |a| > 1e8 (hda Arrhenius row) — drop
            [1.0, -6.2e-10, 0.0],  # |a| < 1e-8 — drop
            [1e5, 1e-3, 0.0],  # ratio 1e8 > 1e6 — drop
            [0.0, 0.0, 0.0],  # empty — keep (may encode infeasibility)
            [-3.0, 0.5, 7.0],  # normal — keep
        ]
    )
    b = np.array([1.0, 0.0, -6.6e-11, 2.0, -1.0, 3.0])
    milp = _FakeMilp(sp.csr_matrix(a) if sparse else a, b)
    dropped = _filter_unresolvable_rows(milp)
    assert dropped == 3
    kept = sp.csr_matrix(milp._A_ub).toarray()
    assert kept.shape == (3, 3)
    np.testing.assert_array_equal(kept[0], a[0])
    np.testing.assert_array_equal(kept[1], a[4])
    np.testing.assert_array_equal(kept[2], a[5])
    np.testing.assert_array_equal(milp._b_ub, [1.0, -1.0, 3.0])
    assert sp.issparse(milp._A_ub) == sparse, "container kind must be preserved"


def test_filter_noop_on_well_conditioned_matrix():
    """A relaxation with no wide rows is untouched (byte-identical object data)."""
    from discopt._relax.milp_relaxation import _filter_unresolvable_rows

    a = np.array([[1.0, -2.0], [3.5, 0.25]])
    b = np.array([1.0, 2.0])
    milp = _FakeMilp(a.copy(), b.copy())
    assert _filter_unresolvable_rows(milp) == 0
    np.testing.assert_array_equal(np.asarray(milp._A_ub), a)
    np.testing.assert_array_equal(milp._b_ub, b)


@pytest.mark.slow
def test_hda_certifies_a_tight_bound_at_default(monkeypatch):
    """End-to-end at DEFAULT settings (#671 graduated the filter ON): hda's node
    LPs solve cleanly and the reported dual bound is the tight root-relaxation
    value (≈ −6.47e4 or better via branching) instead of candidate A's −1.80e10,
    while staying sound. The Rust solver takes hda by default now; what the Python
    tree's root LP certifies is in ``test_row_filter_loose_bound.py``."""
    monkeypatch.delenv(_FLAG, raising=False)  # rely on the graduated default (ON)
    r = dm.from_nl(os.path.join(_NL_DATA, "hda.nl")).solve(time_limit=60)
    assert r.bound is not None and math.isfinite(r.bound), f"no finite bound: {r.bound}"
    # Sound: never above the published optimum.
    assert r.bound <= _HDA_OPT + 1e-2, f"UNSOUND: bound {r.bound:.6g} > opt {_HDA_OPT}"
    # Tight: at or above the true root McCormick value (−64675.25 − slack); far
    # above candidate A's −1.80e10 floor.
    assert r.bound >= -7e4, f"bound {r.bound:.6g} not the tight root value"


# Instances whose *whole solve* is a valid ON/OFF comparison: under
# ``deterministic=True`` they terminate on WORK with real slack against the wall
# limit, which is the precondition #1116 attaches to reproducibility
# (``solver_tuning.SolverTuning.deterministic``). Measured 3 reps x 2 arms each
# (``scratchpad/issue1039/probe_deterministic.py``): byte-identical within and
# across arms, 3/3.
_WORK_TERMINATING = ["alan", "ex1221", "nvs09"]

# The instances whose root LP provokes the filter, with their best known values
# (minlplib.solu). Measured by a sweep of the root LP of all 66 vendored ``.nl``
# instances (``MccormickLPRelaxer.solve_at_node`` on the declared box): it drops rows
# on five, 4stufen 24, beuster 32, wallfix 4 (whose root LP is unbounded), contvar 148
# (12 s) and bchoco07 271.
#
# These replace bchoco07, bchoco08 and hda, which were read off a *whole solve*. That no
# longer reaches the filter: the Rust solver takes all three, and on the Python tree hda's
# loose root LP is gone since its products are distributed (#2896). A root call is also
# not at the mercy of a time budget, on which that measurement depended.
_FILTER_FIRES = {"4stufen": 116329.67057, "beuster": 116329.67057}

# Instances whose node LPs all certify, so the branch never opens, on a tree that gets to
# them. Not alan: it has no McCormick LP on any route, and no counter to read.
_FILTER_DORMANT = ["ex1221", "nvs09", "casctanks"]

_DETERMINISTIC_KW = {"deterministic": True, "max_nodes": 25, "time_limit": 120}


@pytest.mark.slow
@pytest.mark.parametrize("name", _WORK_TERMINATING)
def test_failure_triggered_is_byte_identical_on_solving_instances(name, monkeypatch):
    """The failure-triggered filter is byte-identical ON vs OFF on an already-solving
    instance: the un-filtered node LP is optimal/Farkas-infeasible, so the filter
    never fires (it only re-solves a numerically-failed node).

    #1039: this test used to run both arms under a bare ``time_limit=20`` and
    compare the results. That is not a comparison. A solve cut off by the wall
    clock is truncated at a point that depends on machine speed, so the two arms
    are two *different amounts of search* and any difference measures the
    stopwatch. Measured (``probe_deterministic.py``, 3 reps x 2 arms):

        beuster (time_limit=120, truncated)   OFF -> {9 nodes / 8362.516450208394,
                                                     9 nodes / 8362.516450208394,
                                                     5 nodes / 6395.348953445055}
                                              ON  -> {5 nodes / 6395.348953445055,
                                                     9 nodes / 8362.516450208394,
                                                     5 nodes / 6395.348953445055}

    Both outcomes occur in BOTH arms -- the variation is within an arm, so the
    old assertion was failing on truncation, not on the flag. bchoco07's
    reported "bound drifted 1.0000000000002582 -> 1.0000000000002498" is the same
    artifact: under ``deterministic=True`` all six of its runs return the
    identical 0.9999818893334098.

    So both arms now run with ``deterministic=True`` (which neutralizes the
    role-2 wall sub-budgets that cause the drift, per #1116) on the instances
    that terminate on work, and the precondition is ASSERTED rather than assumed
    -- a run that ends on ``time_limit`` fails loudly here instead of silently
    degrading back into the invalid comparison (CLAUDE.md §6).
    """
    path = os.path.join(_NL_DATA, f"{name}.nl")
    if not os.path.exists(path):
        pytest.skip(f"{name}.nl not vendored")

    monkeypatch.setenv(_FLAG, "0")
    off = dm.from_nl(path).solve(**_DETERMINISTIC_KW)
    monkeypatch.setenv(_FLAG, "1")
    on = dm.from_nl(path).solve(**_DETERMINISTIC_KW)

    # §6: the comparison is only meaningful if neither arm was truncated by the
    # wall clock. Without this the test silently reverts to comparing two
    # differently-truncated searches.
    for arm, r in (("OFF", off), ("ON", on)):
        assert r.status != "time_limit", (
            f"{name}: the {arm} arm terminated on time_limit, so this ON/OFF "
            "comparison is not valid -- raise the budget or drop the instance"
        )

    assert off.status == on.status, f"{name}: status changed {off.status} -> {on.status}"
    assert off.objective == on.objective, f"{name}: objective drifted with the flag"
    assert off.bound == on.bound, f"{name}: bound drifted ({off.bound} -> {on.bound})"
    assert off.node_count == on.node_count, f"{name}: node count drifted with the flag"


@pytest.mark.slow
@pytest.mark.parametrize("name", _FILTER_DORMANT)
def test_failure_triggered_never_fires_on_solving_instances(name, monkeypatch):
    """The mechanism claim, asserted directly: the filter never fires on these.

    #1039. The byte-identical comparison above is an *indirect* test of "the
    filter never fires" -- and it is unavailable on casctanks, which cannot finish
    on work, because a truncated search is not comparable to another truncated
    search. Counting invocations tests the same claim directly and truncation
    cannot invalidate it: whether or not the tree finished, the filter either
    opened its branch or it did not.

    ``row_filter/invocations`` is surfaced by
    ``MccormickLPRelaxer._row_filter_stats`` (#1039); the two positive controls
    below mean a zero here reads as "never fired" rather than "never wired".
    """
    path = os.path.join(_NL_DATA, f"{name}.nl")
    if not os.path.exists(path):
        pytest.skip(f"{name}.nl not vendored")

    monkeypatch.setenv(_FLAG, "1")
    # The filter belongs to the Python tree's McCormick-LP relaxer. Since #2421
    # ex1221's ``x**1.5`` atoms are a native-kernel term, so the kernel (which has
    # no such relaxer) would certify it and the counter could never appear; pin
    # the solve to the tree so the observation below stays a positive one.
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    r = dm.from_nl(path).solve(time_limit=20)
    stats = r.solver_stats or {}

    # "The filter stayed dormant" has to be a POSITIVE observation: a counter that was
    # never wired up, or a relaxer that never ran, has no zero to show.
    assert "row_filter/invocations" in stats, (
        f"{name}: row_filter/invocations is absent (algorithm_route="
        f"{r.algorithm_route!r}): this solve says nothing about the filter"
    )
    assert stats["row_filter/invocations"] == 0, (
        f"{name}: the failure-triggered filter fired "
        f"{stats['row_filter/invocations']} time(s) on an already-solving "
        "instance; its node LPs are supposed to certify without it"
    )


@pytest.mark.parametrize("name", _FILTER_FIRES)
def test_row_filter_fires_where_the_corpus_says_it_does(name, monkeypatch):
    """The other half of the mechanism claim: on the instances that DO provoke it, the
    filter opens its branch and drops rows, and ``=0`` keeps it from doing so.

    #1039. Without this, ``test_failure_triggered_never_fires_on_solving_instances``
    is a one-sided test -- a mechanism deleted outright would pass every one of its
    cases. It is a *real-instance* control, so unlike the monkeypatched one below it
    also proves the provoking condition still exists in the corpus. If a future
    numerics improvement makes both of these certify cleanly, this test fails and says
    so, instead of the mechanism quietly losing its last live exercise.
    """
    from discopt._relax.mccormick_lp import MccormickLPRelaxer

    model = dm.from_nl(os.path.join(_NL_DATA, f"{name}.nl"))
    lb, ub = (
        np.concatenate([np.ravel(np.asarray(getattr(v, side), float)) for v in model._variables])
        for side in ("lb", "ub")
    )
    bound, stats = {}, {}
    for flag in ("0", "1"):
        monkeypatch.setenv(_FLAG, flag)
        relaxer = MccormickLPRelaxer(model, backend="simplex")
        result = relaxer.solve_at_node(lb, ub)
        assert result.status == "optimal", (flag, result.status)
        bound[flag], stats[flag] = result.lower_bound, dict(relaxer._row_filter_stats)

    assert stats["0"] == {"invocations": 0, "rows_dropped": 0}, "=0 does not opt out"
    assert stats["1"]["invocations"] >= 1, (
        f"{name}: the filter did not fire -- either the branch condition changed or the "
        "root LP certifies cleanly now; re-point this test rather than deleting it"
    )
    assert stats["1"]["rows_dropped"] >= 1, f"{name}: the filter dropped no rows"
    # Sound with and without, and the better of the two bounds is kept.
    best = _FILTER_FIRES[name]
    assert bound["0"] <= bound["1"] <= best, (bound, best)


def test_row_filter_counter_moves_when_the_branch_opens(monkeypatch):
    """Positive control for the #1039 counter (CLAUDE.md §6).

    ``test_failure_triggered_never_fires_on_solving_instances`` reads a zero as
    "the mechanism did not fire". That inference is only valid if the counter can
    move at all -- a miswired counter, or one whose stats never reach
    ``solver_stats``, reports the same zero and reads as a pass. Force the branch
    open by making the node LP report a non-certified verdict, and require the
    count to appear.
    """
    from discopt._relax.milp_relaxation import MilpRelaxationModel

    _real_solve = MilpRelaxationModel.solve
    state = {"doctored": 0}

    def _uncertified_once(self, *a, **kw):
        res = _real_solve(self, *a, **kw)
        # Doctor only the first solve: "numerical" is neither ``optimal`` nor a
        # Farkas-certified ``infeasible``, which is exactly the condition the
        # failure-triggered filter exists to handle.
        if state["doctored"] == 0:
            state["doctored"] += 1
            res.status = "numerical"
            res.farkas_certified = False
        return res

    monkeypatch.setattr(MilpRelaxationModel, "solve", _uncertified_once)
    monkeypatch.setenv(_FLAG, "1")
    # The filter lives in the Python tree's node LP; keep this array model off the
    # native kernel, which has no such LP to doctor (DISCOPT_NATIVE_KERNEL_VECTOR_VARS).
    monkeypatch.setenv("DISCOPT_NATIVE_KERNEL_VECTOR_VARS", "0")
    # A bilinear objective on a box: the exact Boolean elimination route would solve
    # it at a vertex before any node LP; pin that route off.
    monkeypatch.setenv("DISCOPT_BOOLEAN_ELIMINATION", "0")

    m = dm.Model("ctl")
    x = m.continuous("x", shape=(2,), lb=0, ub=1)
    m.minimize(x[0] * x[1] - x[0])
    r = m.solve(time_limit=30)

    assert state["doctored"] == 1, "the control never doctored a node LP verdict"
    stats = r.solver_stats or {}
    assert stats.get("row_filter/invocations", 0) >= 1, (
        "the filter branch opened but row_filter/invocations did not move -- the "
        "counter or its solver_stats plumbing is broken, which would make the "
        "zero asserted above meaningless"
    )
