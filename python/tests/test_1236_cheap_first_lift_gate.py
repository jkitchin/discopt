"""#1236 item B: the integer-bilinear lift must earn its adoption -- DEFAULT OFF.

The gate was built because the lift, adopted whenever it is *possible* rather than
because it helps, looked harmful over the 12 instances it applies to: `nvs02`
297 -> 3 nodes without it, `nvs14` 273 -> 3, `ex1266` 1409 -> 268, `ex1263`
4997 -> 2317, `prob02` 37 -> 5, `prob03` 7 -> 5, with `ex1264`/`ex1265` certifying
ONLY with it.

**Every one of those numbers is a node count, and node count is the wrong metric
here.** Re-measured in wall clock on the same 12 instances (interleaved ON/OFF,
2 reps, 60 s, pooled sd <= 0.26 s) the lift is FASTER on 11 of 12: total 7.4 s
with the lift against 81.6 s with the gate, an 11.1x slowdown for a 6.9 % node
saving. `nvs02` is the lesson in one row -- 297 lifted nodes in 0.31 s against 3
un-lifted nodes in 1.06 s -- because the lifted model is a pure MILP on the Rust
simplex, so its many nodes are each far cheaper than a spatial-B&B node carrying
an NLP relaxation.

So the flag is **default-OFF**, kept (not deleted) per the `DISCOPT_CUT_INHERIT`
precedent in CLAUDE.md §5: sound, tested, measured, re-graduatable on a
wall-clock panel. These tests pin the mechanism -- it still picks the right ARM
when enabled, and never costs a certificate -- and pin the default.

The two obvious alternative separators remain measured dead (performance-plan
§68.3): root-bound tightness is *anti*-correlated with the outcome, and bit width
cannot separate `ex1263`/`ex1266` from `ex1264`/`ex1265`, which are the same
family at the same widths.
"""

from __future__ import annotations

import os

import pytest
from conftest import rerun_with_env
from discopt.modeling.core import from_nl

DATA = os.path.join(os.path.dirname(__file__), "data")
CORPORA = (
    os.path.join(DATA, "minlplib_nl"),
    os.path.join(DATA, "minlplib"),
)

#: Instances the un-lifted path closes quickly, with the node count it closes in.
#: The lift costs each of them nodes, so the gate must decline it.
#: `prob03` left this list on 2026-11-07, when `DISCOPT_MILP_ALIGNED_SLACKS` graduated:
#: the route's root cut loop now gets a full basis on the lifted model, which certifies
#: at the root (1 node, against 5 un-lifted), so the gate no longer wins there. It was
#: out once before for the same reason, while `DISCOPT_MILP_ROOT_GMI_REPAIR` was briefly
#: default ON (2026-11-06).
#: `nvs02` left it on 2026-11-14, when `DISCOPT_LP_PRIMAL_INCR_PRICING` graduated: the
#: lifted model now certifies in 2 nodes, against 3 un-lifted, same optimum
#: 5.96418452307 in both arms, so the gate no longer wins there either.
#: On 2026-12-07 (#2451, `DISCOPT_MILP_DIVE_BACKTRACK` graduated with HiGHS's RENS
#: retry) the two swapped back: the lifted `nvs14` now certifies in 2 nodes against 3
#: un-lifted (44 with the legacy dive), and the lifted `nvs02` takes 6 against 3, same
#: certified optima (-40358.1547693, 5.96418452307) in both arms.
#: Merged with #2448 (2026-12-07; its HiGHS-port MILP flags, with `_solve`'s pins): they
#: swapped again. The lifted `nvs02` certifies in 2 nodes against 3 un-lifted, and the
#: lifted `nvs14` takes 23 against 3, same certified optima. Unpinning any one of the
#: pump, the sub-MIP cutoff/effort, node basis, bound conflicts, root gap exit or the
#: backtracking dive leaves both counts as they are (nvs14 25 without bound conflicts).
#: With #2448's defaults (dive reliability reset and backtracking dive OFF again, #2454):
#: nvs02 2 vs 3, nvs14 39 vs 3.
#: Unchanged when #2454 set the backtracking dive back to default ON (2026-12-07):
#: nvs02 2 vs 3, nvs14 39 vs 3, same certified optima.
LIFT_DECLINED = {"nvs14": 3}

#: Instances that certify ONLY with the lift. The gate must keep it, and the
#: probe it spends first must not cost them their certificate.
LIFT_REQUIRED = {"ex1264": 8.6, "ex1265": 10.3}


def _path(name):
    for d in CORPORA:
        p = os.path.join(d, f"{name}.nl")
        if os.path.exists(p):
            return p
    raise AssertionError(f"{name}.nl not found in either corpus")


def _solve(name, monkeypatch, gate, time_limit=60.0):
    monkeypatch.setenv("DISCOPT_IPX_CHEAP_FIRST", "1" if gate else "0")
    # The node counts above were measured before #2015's full-support claim let the
    # native kernel take prob03's un-lifted model; pin the engines they belong to.
    monkeypatch.setenv("DISCOPT_KERNEL_BLF_FULL_SUPPORT", "0")
    # Likewise #2421's DISCOPT_KERNEL_LINFORM_UNI, which lets the kernel take nvs14.
    monkeypatch.setenv("DISCOPT_KERNEL_LINFORM_UNI", "0")
    # And DISCOPT_KERNEL_BLF_HOLD (#2421, section 123.8), whose monomial row drop past
    # ``_BIG`` closes nvs14 at the root (1 node), same certified objective.
    monkeypatch.setenv("DISCOPT_KERNEL_BLF_HOLD", "0")
    # And DISCOPT_MILP_PRESOLVE_SCALE_MIP (graduated 2026-12-06): the lifted model's MILP
    # presolve then certifies nvs14 at the root (273 -> 1 node, same objective
    # -40358.1547693), so the gate no longer wins there.
    monkeypatch.setenv("DISCOPT_MILP_PRESOLVE_SCALE_MIP", "0")
    # And DISCOPT_HIGHS_RESTART (graduated 2026-12-06): a root restart closes the
    # lifted nvs14 at the root (1 node, same certified objective), so the gate no
    # longer wins there.
    monkeypatch.setenv("DISCOPT_HIGHS_RESTART", "0")
    # And DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT (graduated 2026-12-21 with the #2674
    # bundle): the lifted nvs14 then certifies in 2 nodes (7 with only this one off, 8
    # with the whole bundle off; un-lifted 3), same certified objective -40358.1547693,
    # so the gate no longer wins there.
    monkeypatch.setenv("DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT", "0")
    # And DISCOPT_INTEGER_PRODUCT_SHARED (#2895): with one column per product the lifted
    # nvs14 certifies in 2 nodes (6 without; un-lifted 3), same certified objective
    # -40358.1547693, so the gate no longer wins there.
    monkeypatch.setenv("DISCOPT_INTEGER_PRODUCT_SHARED", "0")
    # And DISCOPT_KERNEL_MIP_CUTS (#2904, 2026-12-25): the kernel's root c-MIR cuts close
    # the un-lifted nvs14 in 1 node (3 without), same certified objective.
    monkeypatch.setenv("DISCOPT_KERNEL_MIP_CUTS", "0")
    return from_nl(_path(name)).solve(time_limit=time_limit)


@pytest.mark.smoke
@pytest.mark.parametrize("name,unlifted_nodes", sorted(LIFT_DECLINED.items()))
def test_gate_declines_a_lift_the_unlifted_path_does_not_need(
    name, unlifted_nodes, monkeypatch, request
):
    # Pinned to the fixed 48-update refactorization path: on HiGHS's clock (#2705,
    # default ON 2026-12-20) the lifted nvs14 certifies in 2 nodes against 3 un-lifted,
    # same certified objective -40358.1547693, so the gate no longer wins there. The
    # clock is a Rust ``OnceLock`` read once per process, hence a fresh interpreter.
    if rerun_with_env(request, {"DISCOPT_LP_REFAC_SYNTHETIC_CLOCK": "0"}):
        return
    off = _solve(name, monkeypatch, gate=False)
    on = _solve(name, monkeypatch, gate=True)

    # Both arms must certify, or the comparison below is between different things.
    assert off.status == "optimal" and off.gap_certified
    assert on.status == "optimal" and on.gap_certified
    assert abs(on.objective - off.objective) <= 1e-6 * max(1.0, abs(off.objective)), (
        f"{name}: the gate changed the certified objective {off.objective!r} -> {on.objective!r}"
    )
    assert on.node_count == unlifted_nodes, (
        f"{name}: gate ON explored {on.node_count} nodes, not the un-lifted "
        f"path's {unlifted_nodes} -- the lift was not declined"
    )
    assert on.node_count < off.node_count, (
        f"{name}: gate ON ({on.node_count}) is no better than OFF "
        f"({off.node_count}); this instance no longer belongs in this list"
    )


@pytest.mark.smoke
@pytest.mark.parametrize("name,reference", sorted(LIFT_REQUIRED.items()))
def test_gate_keeps_a_lift_the_unlifted_path_cannot_close(name, reference, monkeypatch):
    """The half that matters: the probe must not cost a certificate.

    `ex1264`/`ex1265` run their whole budget uncertified without the lift. The
    gate spends up to 40% of the budget proving exactly that, then hands the rest
    to the lift -- which certifies in 1.2 s and 2.3 s respectively, so the probe
    is affordable. If this ever regresses, the flag is trading a certificate for
    node counts and must not ship.
    """
    on = _solve(name, monkeypatch, gate=True)
    assert on.status == "optimal" and on.gap_certified, (
        f"{name}: gate ON returned {on.status!r} (certified={on.gap_certified}); "
        "the cheap-first probe cost this instance its certificate"
    )
    assert abs(on.objective - reference) <= 1e-6 * max(1.0, abs(reference)), (
        f"{name}: objective {on.objective!r} differs from the reference {reference}"
    )
    assert on.bound is not None
    assert on.bound <= on.objective + 1e-6 * max(1.0, abs(on.objective))


@pytest.mark.smoke
def test_gate_is_off_by_default_with_an_opt_in(monkeypatch):
    """Default OFF: the graduation panel measured node count, the wrong metric.

    It shipped default-ON on "total 4208 -> 3636 (-13.6 %) nodes". Re-measured in
    WALL CLOCK over the 12 instances the gate can change (interleaved, 2 reps,
    60 s, pooled sd <= 0.26 s) the lift is faster on 11 of 12 and the totals are
    81.6 s ON against 7.4 s OFF -- an 11.1x slowdown for a 6.9 % node saving.

    The lifted model is a pure MILP on the Rust simplex: many nodes, each far
    cheaper than an un-lifted spatial-B&B node carrying an NLP relaxation. So a
    node-count panel reads `nvs02` 297 -> 3 as a 99 % win when the wall went
    0.31 s -> 1.06 s.

    Kept (default-OFF, `=1` opts in) per the `DISCOPT_CUT_INHERIT` precedent:
    sound, tested, measured, and re-graduatable on a WALL-CLOCK panel.
    """
    import discopt.solver as solver_mod

    monkeypatch.delenv("DISCOPT_IPX_CHEAP_FIRST", raising=False)
    assert solver_mod._ipx_cheap_first_enabled() is False
    for on in ("1", "true", "yes", "on"):
        monkeypatch.setenv("DISCOPT_IPX_CHEAP_FIRST", on)
        assert solver_mod._ipx_cheap_first_enabled() is True, on
    for off in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("DISCOPT_IPX_CHEAP_FIRST", off)
        assert solver_mod._ipx_cheap_first_enabled() is False, off


# --- Review finding 1: the probe must solve the CALLER's problem ---------------
#
# `_ipx_unlifted_probe` forwards `**solve_kwargs` straight into a nested
# `solve_model`, and its result is RETURNED AS THE FINAL ANSWER when it certifies.
# It first shipped forwarding only `gap_tolerance` and `max_nodes`, so every other
# caller option vanished: with `lazy_constraints` set the probe solved a
# RELAXATION of the user's problem and would return that as a certified optimum; a
# tightened `abs_gap_tolerance` silently reverted to the route default.
#
# A list of forwarded names is only as good as its last edit, so this asserts the
# property against `solve_model`'s live signature instead: every parameter is
# forwarded, deliberately blocked, or explicitly exempt WITH a reason.

#: Parameters the probe cannot honour, so their presence declines the probe
#: outright (pre-#1236 behaviour: adopt the lift). Mirrors `_sub_blocked`.
_EXPECTED_BLOCKED = {
    "lazy_constraints",
    "incumbent_callback",
    "node_callback",
    "cut_callback",
    "initial_point",
    "warm_start",
    "decomposition_structure",
}

#: Parameters that must NOT be forwarded, each with the reason it is exempt.
_EXEMPT = {
    "model": "the probe's own positional argument",
    "time_limit": "replaced by the probe's own bounded budget",
    "kwargs": "the **kwargs catch-all, splatted through separately",
    # Retired in #1873 with the McCormick-"nlp" route: refused with ValueError at the
    # top of Model.solve and solve_model, so they can only ever hold their defaults
    # by the time the probe runs and cannot change its answer.
    "partitions": "retired in #1873; any nonzero value is refused at entry",
    "relaxation_arithmetic": "retired in #1873; any non-default value is refused at entry",
    "use_learned_relaxations": "retired in #1873; True is refused at entry",
    "incumbent_time_extension": (
        "an extra wall-clock slice granted on holding an incumbent; forwarding it "
        "would let the probe overrun the budget that bounds it"
    ),
    "pounce_scaling": (
        "#1620: refused unless solver='pounce', whose route returns at the top of "
        "solve_model, before any reformulation or probe runs"
    ),
    "trust_cuts": (
        "speaks of the cuts of cut_callback, which declines the probe; the entry the "
        "caller called judges the finished result by it"
    ),
}


def test_the_probe_forwards_every_option_that_changes_the_answer():
    import inspect

    from discopt import solver as S

    params = set(inspect.signature(S.solve_model).parameters)
    src = inspect.getsource(S.solve_model)
    # The single call site, so an unrelated `name=name` elsewhere cannot count.
    call = src.split("_ipx_unlifted_probe(", 1)
    assert len(call) == 2, "the probe call site moved; this test must follow it"
    call = call[1].split("\n                    )", 1)[0]

    forwarded = {p for p in params if f"{p}={p}," in call}
    blocked = set(S._IPX_PROBE_BLOCKING_OPTIONS)

    assert blocked == _EXPECTED_BLOCKED, (
        "the blocking set changed; a parameter added to or removed from it must be "
        f"re-justified. got {sorted(blocked)}"
    )
    # Blocked options are ALSO forwarded: the probe needs to see them to refuse.
    assert blocked <= forwarded, (
        f"blocked options must still be passed so the probe can decline on them: "
        f"{sorted(blocked - forwarded)}"
    )

    unaccounted = params - forwarded - set(_EXEMPT)
    assert not unaccounted, (
        f"{sorted(unaccounted)} reach `solve_model` but not its cheap-first probe. "
        "The probe's result is returned as the final answer, so a dropped option "
        "means certifying a different problem than the caller asked about. Forward "
        "it, add it to _IPX_PROBE_BLOCKING_OPTIONS, or add it to _EXEMPT with a "
        "reason."
    )
    # §6: the check must not pass by looking at nothing.
    assert len(forwarded) >= 40, f"only {len(forwarded)} parameters examined"


def test_a_blocking_option_declines_the_probe_instead_of_dropping_it():
    """With `lazy_constraints` set the probe must not run at all.

    Running it with the option dropped is the defect: the probe would solve a
    relaxation of the caller's problem and, on certifying, return that.
    """
    from discopt import solver as S

    calls = []
    real = S.solve_model

    def _spy(model, **kw):
        calls.append(kw)
        return real(model, **kw)

    probe, nodes = S._ipx_unlifted_probe(
        object(),
        60.0,
        0.0,
        gap_tolerance=1e-4,
        lazy_constraints=lambda *a, **k: [],
    )
    assert probe is None, "a blocked option must decline the probe"
    assert nodes == 0, "a declined probe spends nothing"
    assert not calls, "the nested solve must never have been entered"
