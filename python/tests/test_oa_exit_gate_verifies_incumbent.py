"""The OA route must not certify a point its own verifier rejects.

``solve_oa`` built its ``SolveResult`` with nothing checking the vector it
returned -- the hole #952 closed on the matrix paths and #954 closed on NLP-BB
("the last of the five solve exit paths with no verification of the point it
returns"; OA was a sixth). Measured on ``portfol_roundlot`` before the fix::

    STATUS       optimal
    OBJECTIVE    0.028292461076062838
    BOUND        0.028290211674170968
    CERTIFIED    True
    VERIFY_POINT ok=False reason='row 5 violated by 5.632e-06 (allowed 1.000e-06)'

``verify_point`` is this repository's own shipped arbiter and it was confirmed to
have RUN on that solve (zero "false-primal guard is disabled" warnings), so this
is a solver certifying a point its own verifier refuses -- a soundness defect
regardless of the magnitude.

The cause is a scale mismatch, not a bug in any one instance: OA admits a
fixed-NLP point through ``_is_primal_feasible`` at ``1e-4`` (100x the declared
``abs=1e-6``) and the NLP backend's convergence test is on *its* error, not the
model's rows. POUNCE reported ``nlp_err=7.22e-07`` while leaving four columns
``7.22e-11`` above ``lb=0``; a row with a ``78000`` coefficient turns that into
``5.6e-06``.

The fix is bound-neutral (CLAUDE.md §5 regime (a)). That is asserted here as a
DIFFERENTIAL -- the same instance solved with the gate and with a pass-through
stub, in one process -- not as a pinned float. An earlier revision of this file
did pin one machine's floats and asserted ``status == "optimal"``; CI reached a
different incumbent and reported ``feasible``, and the equalities failed while
the gate was working exactly as intended. A snapshot measures how far the search
got, which is hardware-dependent and is not the property under test.

Every solve here is bounded by OA ITERATIONS (``max_nodes``), never by the wall
clock, so the arms of a differential are stopped by the same deterministic rule
and can be compared with ``==``. The end-to-end cases assert against the MINLPLib
oracle (``best=0.0282906349``) rather than against this machine.
"""

import numpy as np
import pytest
from discopt.modeling.core import from_nl
from discopt.solvers.oa import _exit_verified_incumbent
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.smoke

_NL = "python/tests/data/minlplib/portfol_roundlot.nl"

# MINLPLib reference (``minlplib.solu``) -- the ORACLE, not a snapshot of this
# machine. An earlier revision of this file pinned the objective to the exact
# float one laptop produced (0.028292461076062838) and asserted
# ``status == "optimal"``. Both describe how far the search happened to get, not
# whether the answer is sound: CI reached 0.0284247108 and reported "feasible",
# and the equality failed while nothing was wrong. The invariants below hold on
# any machine at any search depth, and they are STRICTLY STRONGER as correctness
# statements -- a snapshot cannot catch a false primal, whereas
# ``objective >= _BEST`` can.
_BEST = 0.0282906349
_BESTDUAL = 0.0282902203
_ATOL = 1e-6  # conftest's declared abs tolerance
_RTOL = 1e-4  # conftest's declared rel tolerance

# Every solve here is bounded by OA ITERATIONS, never by the wall clock, and
# ``time_limit`` is set far above what the budget needs so it can never bind.
#
# This is not a style preference -- a wall-clock budget makes a differential
# meaningless. The first attempt compared a gated and an ungated run at
# ``time_limit=10``; on CI neither converged, both stopped at 10.0 s having done
# DIFFERENT amounts of work, and the comparison failed (0.0284247108 vs
# 0.0283830908) with the gate behaving correctly. Two arms are only comparable
# if they are stopped by the same deterministic rule.
#
# Measured: identical results over 3 repeats per budget, 0.6 s at 6 iterations
# and 1.7 s at 12 -- cheaper than the 10 s budgets they replace.
#
# Re-measured at the HiGHS-stack graduation (MILP presolve default-ON): 0.2 s at 6
# iterations but 108 s at 12, where two masters take ~49 s each to find an exactly
# feasible lot vector (the presolved master has no equality residual to exploit; see
# `data/oa_masters/README.md`, portfol_roundlot). The shared run uses 6.
#
# The control budgets run with `DISCOPT_MILP_PRESOLVE=0`: with presolve on, no point
# handed to the gate failed `verify_point` at any budget 1-13 (measured), so the gate
# would have nothing to repair. Without it, the masters' tolerance-exploiting points
# still reach the gate: the exit point is rejected at budgets 4, 5, 8 and 9.
#
# Re-measured at the HiGHS-configuration graduation (2026-11-12, `DISCOPT_HIGHS_CONFIG`
# default-ON in the MILP engine): with it on, no point handed to the gate fails
# `verify_point` at any budget 1-13 even without presolve -- its masters return points
# the verifier accepts -- while `DISCOPT_HIGHS_CONFIG=0` reproduces 4, 5, 8 and 9 exactly
# (row 5 violated by 2.7e-6 / 1.8e-6). The control therefore also runs the previous
# engine. That switch is read once per process, so the control's arms run in a child
# process with both variables set (`_control`), never by `monkeypatch.setenv`.
#
# Re-measured at the `DISCOPT_HIGHS_BASIS_FIT_MOVE` graduation (2026-12-06): with it
# on, budgets 4 and 5 hand the gate no rejected point (the start basis, hence the
# masters' vertices, change); `=0` reproduces them. The control pins it off too.
#
# Re-measured at `DISCOPT_HIGHS_SUBMIP_NODE_CHARGE` (2026-12-06, default ON: a nested
# sub-MIP's nodes count against the enclosing sub-MIP's node limit, as in HiGHS): with
# it on, budgets 4 and 5 hand the gate no rejected point; `=0` reproduces them. The
# control pins it off too.
_BUDGET = 6
# The forced-refusal case runs the same 6 iterations. The #2445 dive reliability reset
# took it from 0.33 s to 11.4 s (67.6 s on CI): from the third iteration the masters need
# an exactly feasible lot vector and our RENS gave up on its first, infeasible
# neighbourhood. HiGHS's retry (#2451, `DISCOPT_MILP_DIVE_BACKTRACK`) closes those masters
# at 1 node; measured with it, 0.13-0.18 s at every budget 1-6.
#
# Re-measured at that retry's graduation (2026-12-07): the control's masters now return
# different points, and the rejected ones moved from budgets 4, 5 and 7 (legacy dive,
# `DISCOPT_MILP_DIVE_BACKTRACK=0`) to 6, 7 and 13 (row 5 violated by 1.47e-6 at 6 and 7);
# the gate repairs each and leaves objective, bound, status and certificate unchanged at
# every budget 1-13 in both settings.
#
# Re-measured at `DISCOPT_MILP_FEASIBILITY_PUMP` default ON (#2448, merged with #2451,
# 2026-12-07): with the pump on, no budget 1-13 hands the gate a rejected point (the
# pump's incumbents change the masters' points); `=0` reproduces 6, 7 and 13 exactly
# (row 5 violated by 1.47e-6 at 6 and 7). The control pins it off too.
#
# Re-measured when #2448 set `DISCOPT_MILP_DIVE_BACKTRACK` back to default OFF (#2454):
# the control (legacy dive, pump off) rejects budgets 4, 5 and 7 again, as main measured
# for the legacy dive (row 6 violated by 1.95e-6 at 4 and 5, row 5 by 1.09e-6 at 7).
#
# Re-measured when #2454 graduated `DISCOPT_MILP_DIVE_BACKTRACK` again (2026-12-07, on
# #2448's stack with `DISCOPT_SUBMIP_TRUST_INFEASIBLE`): the control (pump off) rejects
# budgets 6, 12 and 13 of 1-13 (row 5 violated by 3.44e-6 at 6, 2.18e-6 at 12 and 13).
# Budget 6 is the refusal case, not a repair: bound snapping leaves that point's row 5
# off by 3.44e-6, so the in-loop screen refuses it and the gated solve keeps the
# verified 0.028601467 where the pass-through stub returns the rejected 0.028504987
# (deterministic in either solve order). 12 and 13 repair the point with objective,
# bound and status unchanged; they are the control.
#
# Re-measured on #2225's branch merged with main (2026-12-08): the control rejects
# budget 12 only of 1-24, and it is a refusal: row 5 off by 6.71e-6 with no coordinate
# near a bound, so the gated solve keeps the verified 0.028335221 where the stub
# returns the rejected 0.028324391 (bound 0.028290210 in both). No budget 1-24 is a
# repair end to end any more (the repair branch is covered by the unit tests below).
# Every budget from 13 on refuses an in-loop candidate and still ends identical. The
# test now classifies each budget by the gate's recorded outcome instead of relying on
# the budget being a repair.
#
# Pinned to one OpenBLAS kernel (2026-12-21, #2743's CI): the control's verdict depended
# on which kernel OpenBLAS's DYNAMIC_ARCH picked for the runner's CPU. On main
# `ad5cc04a2`, budget 13 was rejected (row 5 off by 1.635e-6, allowed 1e-6) under the
# SkylakeX (AVX-512) kernel only; under Haswell, Zen and Sandybridge no budget in
# (12, 13) was rejected, so the positive control failed on any runner without AVX-512
# (fast shard 3 and "Python without HiGHS" on #2743, fast shard 3 on #2745) and passed
# on one with it. The child now runs `OPENBLAS_CORETYPE=Haswell`, which every x86-64 CI
# runner executes. Under it, budgets 1-24 reject at 11 (row 7 off by 1.871e-6, a
# refusal that moves the answer) and 21-24 (row 5 off by 2.907e-6, a refusal that ends
# identical); 12 verifies. (11, 12) covers both gate outcomes at the old cost.
#
# Re-measured with the #2674 HiGHS-stack bundle default ON (2026-12-21, same kernel):
# budgets 1-24 hand the gate a rejected point at 7 (row 5 off by 2.725e-6), 13 and 14
# (1.635e-6) and 18 (3.270e-6), each a repair that ends identical, and at 19-24 (row 6
# off by 1.053e-6), each a refusal. At 19 the refusal keeps a verified 0.028294210 where
# the stub returns 0.028292400, bound unchanged. At 20-24 the run goes on past the
# refusal, finds a better verified point (0.028292250) and certifies it, with bound
# 0.0282902119 against the stub's 0.0282902118 (both below MINLPLib's 0.0282902203):
# sound, but it fails the "no better than the stub" and "bound unchanged" assertions
# below, which assume the refusal ends the run. A refusal therefore needs budget 19,
# and 18 and 19 cost 31 s each on this pinned route (22 s with the bundle off; 16 s
# with only `DISCOPT_LP_DUAL_DSE_CARRY=0`, which moves this legacy-engine OA run onto a
# different path: 242k against 161k dual pivots. The default route is unchanged,
# 6,805 pivots either way). Too slow for this lane, so the control runs two repairs,
# 2.4 s and 6.9 s; the refusal outcome is covered by the gate's unit tests below
# (`test_gate_refuses_to_certify_a_point_it_cannot_repair`,
# `test_a_refusal_downgrades_the_solve_result`).
#
# Re-measured when tangents took the rows' bounds for declared-open sides (2026-12-22,
# follow-up to #2798): 8 of this instance's 9 open sides are closed, so the slacks and the
# path change. Budgets 1-20 hand the gate a rejected point at 8 and 14, each a repair that
# ends identical, and at 17 and 18, each a refusal with the bound unchanged.
_CONTROL_BUDGETS = (8, 14)
_TL = 300.0  # deliberately non-binding; see above


def _flat(model, x_dict):
    return np.concatenate(
        [np.asarray(x_dict[v.name], dtype=np.float64).ravel() for v in model._variables]
    )


def _solve(max_nodes=_BUDGET):
    m = from_nl(_NL)
    return m, m.solve(time_limit=_TL, max_nodes=max_nodes, solver="mip-nlp", mip_nlp_method="oa")


@pytest.fixture(scope="module")
def oa_run():
    """One real OA solve, shared -- the end-to-end cases assert on the same run."""
    return _solve()


def test_oa_returned_incumbent_passes_the_shipped_verifier(oa_run):
    """The regression: OA certified a point ``verify_point`` rejects."""
    m, r = oa_run

    assert r.x is not None, "no incumbent -- the test measured nothing"
    verdict = verify_point(m, _flat(m, r.x))
    assert verdict.ok, (
        "OA returned a point the shipped verifier rejects while reporting "
        f"status={r.status} gap_certified={r.gap_certified}: {verdict.reason}"
    )


def test_the_certificate_survives_the_gate(oa_run):
    """The soundness invariants CLAUDE.md §1 names, against the MINLPLib oracle.

    These are what the gate must not break, and unlike a pinned float they say
    something true on every machine: the dual bound never crosses the reference
    optimum, the incumbent never sits below it (that would BE a false primal),
    and the certificate is not inverted.
    """
    _m, r = oa_run

    assert r.objective is not None and r.bound is not None
    # No false primal: a point claiming to beat the known optimum is unsound.
    assert r.objective >= _BEST - max(_ATOL, _RTOL * abs(_BEST)), (
        f"incumbent {r.objective!r} is below the reference optimum {_BEST!r}"
    )
    # The dual bound must never cross the oracle.
    assert r.bound <= _BEST + max(_ATOL, _RTOL * abs(_BEST)), (
        f"dual bound {r.bound!r} exceeds the reference optimum {_BEST!r}"
    )
    # The certificate must not be inverted by the repair.
    assert r.bound <= r.objective + _ATOL
    # A certified run must actually be within the gap it claims.
    if r.gap_certified:
        assert r.status == "optimal"


_CONTROL_SCRIPT = r"""
import json, sys
import numpy as np
import discopt.solvers.oa as oa
from discopt.modeling.core import from_nl
from discopt.modeling.core import objective_sense_sign
from discopt.validation.feasibility import verify_point

nl, budget, tl = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
real = oa._exit_verified_incumbent
handed = []

def _identity(model, x_flat, obj, obj_sign, *, warn=True):
    handed.append(np.asarray(x_flat, dtype=np.float64).copy())
    return np.asarray(x_flat, dtype=np.float64), obj, None

def _flat(model, x_dict):
    return np.concatenate(
        [np.asarray(x_dict[v.name], dtype=np.float64).ravel() for v in model._variables]
    )

oa._exit_verified_incumbent = _identity
m_u = from_nl(nl)
u = m_u.solve(time_limit=tl, max_nodes=budget, solver="mip-nlp", mip_nlp_method="oa")
refused = []

def _recording(model, x_flat, obj, obj_sign, *, warn=True):
    out = real(model, x_flat, obj, obj_sign, warn=warn)
    if out[2] is not None:
        refused.append(out[2])
    return out

oa._exit_verified_incumbent = _recording
m_g = from_nl(nl)
g = m_g.solve(time_limit=tl, max_nodes=budget, solver="mip-nlp", mip_nlp_method="oa")
oa._exit_verified_incumbent = real
before = verify_point(m_u, handed[-1]) if handed else None
after = verify_point(m_g, _flat(m_g, g.x)) if g.x is not None else None
print("CONTROL " + json.dumps({
    "handed": bool(handed),
    "refused": refused,
    "sense": int(objective_sense_sign(m_g)),
    "before_ok": None if before is None else bool(before.ok),
    "before_reason": None if before is None else before.reason,
    "after_ok": None if after is None else bool(after.ok),
    "after_reason": None if after is None else after.reason,
    "u": [u.objective, u.bound, u.status, bool(u.gap_certified)],
    "g": [g.objective, g.bound, g.status, bool(g.gap_certified)],
}))
"""


def _control(budget):
    """Both arms of one control budget in a child process running the previous MILP
    engine without presolve (see `_CONTROL_BUDGETS`)."""
    import json
    import os
    import subprocess
    import sys

    env = dict(
        os.environ,
        DISCOPT_MILP_PRESOLVE="0",
        DISCOPT_HIGHS_CONFIG="0",
        DISCOPT_HIGHS_BASIS_FIT_MOVE="0",
        DISCOPT_HIGHS_SUBMIP_NODE_CHARGE="0",
        DISCOPT_MILP_FEASIBILITY_PUMP="0",
        # One BLAS kernel on every x86-64 machine; see the note above `_CONTROL_BUDGETS`.
        OPENBLAS_CORETYPE="Haswell",
    )
    p = subprocess.run(
        [sys.executable, "-c", _CONTROL_SCRIPT, _NL, str(budget), str(_TL)],
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("CONTROL ")]
    assert p.returncode == 0 and lines, (
        f"control child failed (rc={p.returncode}): {p.stderr[-2000:]}"
    )
    return json.loads(lines[-1][len("CONTROL ") :])


def test_the_gate_moves_the_answer_only_by_a_refusal():
    """Regime (a) as a DIFFERENTIAL, over deterministic iteration budgets.

    The gate has two outcomes (see :func:`_exit_verified_incumbent`), and each makes
    its own claim, so each budget is judged by what the real gate DID in the gated
    solve, recorded there, rather than by which budgets happened to repair on one
    path (the budgets have had to be re-picked after every change to the MILP
    engine's path; see the notes above ``_CONTROL_BUDGETS``):

    * **No refusal** (the point verified, or a round-off repair made it verify):
      "the repair moves the point, never the answer", so objective, bound, status
      and certificate are EXACTLY those of a pass-through stub.
    * **A refusal** (a candidate neither verified nor repaired): the gated solve
      keeps its last verified incumbent where the stub keeps the rejected point.
      Its answer may then differ, but only in the safe direction: the gated point
      verifies, its objective is no better than the stub's, and the dual bound,
      which comes from the master relaxation, is unchanged.

    The two arms are stopped by an iteration count, so they do identical work on
    any machine; that is the whole reason this can be asserted with ``==``.

    The loop also carries its own positive control (CLAUDE.md §6). A gate that
    never had anything to do would pass every assertion here while proving
    nothing, so the test additionally requires that at least one budget produced
    a point the shipped verifier REJECTS before the gate ran.
    """
    reproduced = []
    for budget in _CONTROL_BUDGETS:
        r = _control(budget)
        ungated, gated = r["u"], r["g"]
        assert ungated[0] is not None and gated[0] is not None

        # The positive control judges the point OA handed to the gate, not the
        # ungated result: the model-level certificate repair (#1537 E) now projects
        # a point with a small row excess after the solve, so the ungated RESULT
        # verifies even when the gate had work to do (measured on every budget 1-9).
        assert r["handed"], f"max_nodes={budget}: the gate was never called"
        if not r["before_ok"]:
            reproduced.append((budget, r["before_reason"]))
            assert r["after_ok"], (
                f"max_nodes={budget}: the gate returned a point the verifier "
                f"rejects: {r['after_reason']}"
            )

        # The master's dual bound never depends on the incumbent's verdict.
        assert gated[1] == ungated[1], f"max_nodes={budget}: the gate moved the bound"
        if gated[0] == ungated[0]:
            # EXACTLY unchanged -- any drift, in either direction, means the gate
            # is doing something other than clearing round-off. (JSON round-trips
            # a float exactly: `repr` is shortest-round-trip.)
            assert gated[2] == ungated[2]
            assert gated[3] == ungated[3]
            continue
        # The answer moved: only a refusal may do that, and only toward the
        # verified point, never to a better objective than the stub's.
        assert r["refused"], (
            f"max_nodes={budget}: gate moved the objective with no refusal: "
            f"{ungated[0]!r} -> {gated[0]!r}"
        )
        assert not r["before_ok"], (
            f"max_nodes={budget}: the answer moved although the stub's point verifies"
        )
        assert r["sense"] * gated[0] >= r["sense"] * ungated[0], (
            f"max_nodes={budget}: the refusal improved the objective: "
            f"{ungated[0]!r} -> {gated[0]!r}"
        )
        # Nor may it strengthen the claim: a gated certificate the stub lacks would
        # be a certificate issued on the strength of a refusal.
        assert ungated[3] or not gated[3], (
            f"max_nodes={budget}: the refusal added a certificate the stub lacks"
        )

    assert reproduced, (
        "no budget in "
        f"{_CONTROL_BUDGETS} produced a verifier-rejected point, so the "
        "assertions above compared a gate that had nothing to do. "
        "This is a probe failure, not a solver failure: re-pick the budgets."
    )


def _tiny_model():
    """A round-lot linking row: ``c*x - n == 0`` with a large ``c``.

    The shape the defect takes, in three variables, so the gate's branches can be
    exercised without depending on what any NLP backend happens to return.
    """
    import discopt.modeling as dm

    m = dm.Model("roundlot")
    x = m.continuous("x", lb=0.0, ub=1.0)
    n = m.integer("n", lb=0, ub=10)
    m.subject_to(78000.0 * x - n == 0.0)
    m.minimize(x * x + n)
    return m, x, n


def test_gate_passes_a_clean_point_through_unchanged():
    """A verifiable point is returned untouched, objective included."""
    m, _, _ = _tiny_model()
    x = np.array([0.0, 0.0], dtype=np.float64)
    assert verify_point(m, x).ok, "probe setup is wrong: the control point is infeasible"

    out, obj, refusal = _exit_verified_incumbent(m, x, 0.0, 1.0)

    assert refusal is None
    assert obj == 0.0
    np.testing.assert_array_equal(out, x)


def test_gate_repairs_a_near_bound_point_and_reports_the_repaired_objective():
    """The measured failure shape: a column left just off the bound its row forces."""
    m, _, _ = _tiny_model()
    off = np.array([7.220331e-11, 0.0], dtype=np.float64)
    # Precondition: this is exactly the defect -- feasible-looking, verifier-rejected.
    assert not verify_point(m, off).ok, "the probe's bad point is not actually rejected"

    out, obj, refusal = _exit_verified_incumbent(m, off, float(off[0] ** 2), 1.0)

    assert refusal is None, f"the gate failed to repair a near-bound point: {refusal}"
    assert verify_point(m, out).ok
    assert out[0] == 0.0
    assert obj == pytest.approx(0.0, abs=1e-12)


def test_gate_refuses_to_certify_a_point_it_cannot_repair():
    """Unrepairable: a gross violation is reported, never silently accepted.

    This branch is what stops the gate from being a repair tool that quietly
    launders anything handed to it. ``x=0.5`` is nowhere near a bound, so no snap
    applies and the point stays rejected.
    """
    m, _, _ = _tiny_model()
    bad = np.array([0.5, 0.0], dtype=np.float64)
    assert not verify_point(m, bad).ok

    out, obj, refusal = _exit_verified_incumbent(m, bad, 0.25, 1.0)

    assert refusal is not None, "an unrepairable point was accepted by the gate"
    assert "violated" in refusal or "bound" in refusal.lower()
    # The point and its objective are handed back unchanged; it is the
    # CERTIFICATE that is withheld, not the information.
    np.testing.assert_array_equal(out, bad)
    assert obj == 0.25


def test_a_refusal_downgrades_the_solve_result(monkeypatch):
    """The refusal must reach the CALLER, not just the helper's return value.

    The corpus never exercises this branch (measured: 1 rejection in 62 OA
    incumbents over ``data/minlplib``, and it repairs), so without this test the
    wiring from "the gate refused" to "the SolveResult says so" would ship
    unexercised -- the kind of path that is discovered to be inert years later.
    Forcing the refusal is the only way to reach it deterministically.
    """
    import discopt.solvers.oa as oa

    seen: list[tuple[float, np.ndarray]] = []

    def _always_refuse(model, x_flat, obj, obj_sign, *, warn=True):
        # Record every point the gate was handed, so the assertions below compare
        # the result against THIS run rather than against a float from one machine.
        # The gate runs once per candidate incumbent, and a solve can offer several
        # with the same objective (measured: points differing by 5e-15 in 6 of 17
        # entries), so the result is matched against all of them, not the last.
        seen.append((obj, np.asarray(x_flat, dtype=np.float64).copy()))
        return np.asarray(x_flat, dtype=np.float64), obj, "row 99 violated by 1.000e-03"

    monkeypatch.setattr(oa, "_exit_verified_incumbent", _always_refuse)

    m, r = _solve(_BUDGET)

    assert seen, "the gate was never called -- this test measured nothing"
    assert r.x is not None, "the forced-refusal run lost its incumbent entirely"
    # The point and its objective still reach the caller; the CERTIFICATE does not.
    # The one sanctioned change after the gate is the model-level certificate repair
    # (#1537 E, `repair_point`), which projects a point with a tiny row excess and
    # says so in `solver_stats` (measured here: excess 4.3e-10 before, the point moved
    # 5.5e-15, objective shift 0). Without a recorded repair the point must be
    # bit-identical to one the gate refused; with one, within the repair's reach and
    # with the recorded objective shift.
    stats = r.solver_stats or {}
    repaired = bool(stats.get("certificate/incumbent_repaired"))
    shift = abs(float(stats.get("certificate/repair_objective_shift", 0.0)))
    flat = _flat(m, r.x)

    def _matches(obj, x):
        if not repaired:
            return r.objective == obj and np.array_equal(flat[: x.size], x)
        return abs(r.objective - obj) <= shift + 1e-12 and np.allclose(
            flat[: x.size], x, rtol=0.0, atol=1e-6
        )

    handed = [(obj, x) for obj, x in seen if _matches(obj, x)]
    assert handed, (
        f"the returned point (objective {r.objective!r}, repaired={repaired}) is none "
        f"of the {len(seen)} points the gate refused"
    )
    assert r.status == "feasible"
    assert r.gap_certified is False
    if repaired:
        # The repair re-verified the projected point (`verify_point`), so it may carry
        # a gap again -- uncertified, and the one formula applied to that point.
        from discopt.solvers._gap import reported_gap

        assert r.gap == pytest.approx(reported_gap(r.objective, r.bound, abs_tol=1e-6))
    else:
        assert r.gap is None
    # The dual bound comes from the master relaxation, which never saw this
    # point, so a primal defect must not discard it.
    assert r.bound is not None, "a primal refusal discarded a valid dual bound"
    assert r.bound <= r.objective + _ATOL


def test_maximize_objective_units_survive_the_repair():
    """The repaired objective is converted back to OA's internal minimize units.

    ``verify_point`` reports in MODEL units (it un-negates a MAXIMIZE model) while
    ``incumbent_obj`` is internal; a missing conversion would flip the sign of
    every repaired maximize result, which no feasibility assertion would catch.
    """
    import discopt.modeling as dm

    m = dm.Model("roundlot_max")
    x = m.continuous("x", lb=0.0, ub=1.0)
    n = m.integer("n", lb=0, ub=10)
    m.subject_to(78000.0 * x - n == 0.0)
    m.maximize(x + n)

    off = np.array([7.220331e-11, 0.0], dtype=np.float64)
    assert not verify_point(m, off).ok

    # obj_sign=-1 is what solve_oa passes for a MAXIMIZE model: the internal
    # objective is the negated model objective.
    out, obj, refusal = _exit_verified_incumbent(m, off, -float(off[0]), -1.0)

    assert refusal is None
    assert verify_point(m, out).ok
    # Model objective at the repaired point is 0.0, so the internal one is too --
    # and critically NOT +0.0 via a double negation of a nonzero value.
    assert obj == pytest.approx(0.0, abs=1e-12)
