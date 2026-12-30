"""#928 — a per-node round CUT SHORT must return the rigorous floor it holds.

§14a taught a *node LP* cut short by its deadline to bank a sound
Neumaier–Shcherbina dual floor instead of returning nothing. The coupled
graduation panel (performance-plan §14b) then failed on the analogous hole one
level up: with both the #928 LP clamp and the #966 round clamp active, a *round*
cut short produced a node result carrying **no adoptable bound at all**, and a
tree whose nodes never certify anything reports ``bound=None``.

Measured on the 19-instance binding subset with a spent round grant
(``scratchpad/issue928_round_cut_short_entry.py``): 16 of 114 cells returned
``uncertified``/no bound where the same box under an unclamped round certifies
one — in BOTH ``DISCOPT_LP_WARM_DEADLINE`` arms, so the loss is the round clamp,
not the LP clamp. In every one of them the deadline-truncated build (0 constraint
rows) still carried a valid finite ``_objective_floor``, equal to the unclamped
control bound on 4 of the 5 instances (``issue928_floor_inventory.py``):
bchoco06/07/08 -1.0, tls2 0.0, hda -172201.82.

These tests pin both halves of the fix:

* a cut-short round reports that floor rather than declining (and takes the
  tighter of it and any banked deadline dual);
* the #966 round-admission check never declines the ROOT round, which holds no
  parent bound — declining it is what leaves the whole tree bound-less.

Both fail on the pre-fix tree. The default path is asserted untouched: with the
shipped flags no build is ever truncated and no node solve reports
``time_limit``, so the new floor is never even computed.
"""

from __future__ import annotations

import time
from fractions import Fraction
from pathlib import Path

import discopt._relax.milp_relaxation as mr_mod
import discopt.solver_tuning as st
import numpy as np
import pytest
from discopt import Model
from discopt._relax.mccormick_lp import MccormickLPRelaxer
from discopt._relax.milp_relaxation import MilpRelaxationResult
from discopt._relax.model_utils import flat_variable_bounds
from discopt._relax.uniform_relax import build_uniform_relaxation
from discopt.modeling.core import from_nl

CORPUS = Path(__file__).parent / "data" / "minlplib_nl"


def _spent_round() -> float:
    """A round grant that is already gone — the state #966's clamp produces."""
    return time.perf_counter() - 1.0


def _bilinear_model() -> Model:
    m = Model()
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=4.0)
    m.minimize(x * y - 2.0 * x + y)
    m.subject_to(x + y >= 1.0)
    return m


@pytest.mark.parametrize(
    ("instance", "floor"),
    [("bchoco06", -1.0), ("tls2", 0.0)],
)
def test_cut_short_round_reports_its_rigorous_floor(instance, floor):
    """A round whose grant is spent returns a sound bound, not ``uncertified``.

    Pre-fix both instances return ``status="uncertified"`` with
    ``lower_bound=None``: the truncated build solves to LP optimality and every
    certification route then declines it for want of a safe bound.
    """
    model = from_nl(str(CORPUS / f"{instance}.nl"))
    lb, ub = flat_variable_bounds(model)
    relaxer = MccormickLPRelaxer(model)

    res = relaxer.solve_at_node(lb, ub, time_limit=5.0, round_deadline=_spent_round())

    assert res.lower_bound is not None, f"{instance}: a cut-short round returned no bound"
    assert np.isfinite(res.lower_bound)
    assert res.status == "optimal"
    assert res.lower_bound == pytest.approx(floor, rel=1e-9, abs=1e-9)


def test_cut_short_floor_never_exceeds_the_unclamped_bound():
    """Soundness: the truncated round's floor is below what the full round proves.

    The floor is the box-interval bound of the same column box the LP is solved
    over, and the LP feasible region is a subset of that box, so the clamped value
    can never exceed the optimum of the unclamped LP. Its certified bound is lower than that
    by a rounding margin, so the full round takes the box's where that is higher.
    """
    model = from_nl(str(CORPUS / "bchoco06.nl"))
    lb, ub = flat_variable_bounds(model)

    full = MccormickLPRelaxer(model).solve_at_node(lb, ub, time_limit=30.0)
    cut = MccormickLPRelaxer(model).solve_at_node(
        lb, ub, time_limit=30.0, round_deadline=_spent_round()
    )

    assert full.lower_bound is not None and cut.lower_bound is not None
    assert cut.lower_bound <= full.lower_bound + 1e-6 * max(1.0, abs(full.lower_bound))


def test_a_full_round_reports_no_less_than_the_box():
    """The bound of the root LP of ``bchoco06`` is -1.0000062 after its rounding to the safe
    side, and the box alone proves -1."""
    model = from_nl(str(CORPUS / "bchoco06.nl"))
    lb, ub = flat_variable_bounds(model)
    bounds = []
    for on in (False, True):
        token = st.set_current(st.SolverTuning(node_box_floor=on))
        try:
            bounds.append(MccormickLPRelaxer(model).solve_at_node(lb, ub, time_limit=30.0))
        finally:
            st.reset_current(token)
    alone, both = bounds
    assert alone.lower_bound <= both.lower_bound
    assert -1.0 - 1e-15 <= both.lower_bound <= -1.0


def test_the_bound_of_the_box_is_rounded_down():
    """In doubles 0.1 + 0.2 + 0.3 is more than the three are."""
    factors = (0.1, 0.2, 0.3)
    m = Model()
    xs = [m.continuous(f"x{j}", lb=1.0, ub=2.0) for j in range(3)]
    m.minimize(sum(a * x for a, x in zip(factors, xs)))
    exact = sum(Fraction(a) for a in factors)
    assert Fraction(0.1 + 0.2 + 0.3) > exact  # not ``sum``, which compensates
    floor = build_uniform_relaxation(m).model._objective_floor
    assert exact - Fraction(1, 10**14) < Fraction(floor) <= exact


def test_deadline_exit_takes_the_tighter_of_banked_dual_and_box_floor(monkeypatch):
    """A yielded LP's banked ``g(y)`` and the round's box floor are both valid.

    They are not ordered a priori — the hda node LP banked exactly ``g(0)``, the
    box floor itself, at every deadline fraction (§14a) — so the node must report
    the larger. Here the banked dual is deliberately the weaker of the two.
    """
    model = _bilinear_model()
    relaxer = MccormickLPRelaxer(model)
    relaxer._inc = None  # force the cold, build-and-solve path
    lb, ub = flat_variable_bounds(model)

    seen_floor: list[float] = []

    def _yield_on_deadline(self, time_limit=None, *args, **kwargs):
        # Stand in for a warm LP that ran out of budget having banked a floor
        # strictly below the relaxation's own box-interval floor.
        floor = self._objective_floor
        assert floor is not None and np.isfinite(floor), "no box floor to compare against"
        seen_floor.append(float(floor))
        return MilpRelaxationResult(
            status="time_limit",
            objective=None,
            bound=float(floor) - 100.0,
            x=None,
            safe_bound=float(floor) - 100.0,
        )

    monkeypatch.setattr(mr_mod.MilpRelaxationModel, "solve", _yield_on_deadline)
    res = relaxer.solve_at_node(lb, ub, time_limit=5.0)

    assert seen_floor, "the stubbed LP never ran"
    assert res.lower_bound == pytest.approx(seen_floor[0])


def test_default_path_still_declines_an_uncertifiable_node(monkeypatch):
    """Neutrality: with no clamp in force the new floor is never surfaced.

    ``4stufen``'s root relaxation solves to LP optimality and every IN-HOUSE
    certification route declines it, so the contract under test is ``uncertified``
    with no bound. Nothing about this changes — the floor is reachable only from a
    truncated build or a ``time_limit`` LP status, neither of which the default path
    produces. #1869 (b)'s verified-HiGHS route does certify this LP (bound 11672 <=
    MINLPLib's best dual 112657; pinned in ``test_issue_1869_free_column_lp_cert``),
    so it is switched off here to keep this test about the #928 floor. #1941's
    ``DISCOPT_DECLINED_LP_CERT`` hands every declined LP to the same route, so it is
    switched off for the same reason.
    """
    monkeypatch.setenv("DISCOPT_FREE_COLUMN_LP_CERT", "0")
    monkeypatch.setenv("DISCOPT_DECLINED_LP_CERT", "0")
    model = from_nl(str(CORPUS / "4stufen.nl"))
    lb, ub = flat_variable_bounds(model)

    res = MccormickLPRelaxer(model).solve_at_node(lb, ub, time_limit=10.0)

    assert res.status == "uncertified"
    assert res.lower_bound is None


class _RootRoundRan(Exception):
    """Raised by the spy once the first node-loop round has returned."""

    def __init__(self, result):
        super().__init__("root round ran")
        self.result = result


def test_root_round_is_never_declined_by_the_admission_check(monkeypatch, python_routes):
    """#966's round admission must not decline the ROOT round (rule 1).

    A branched node always carries its parent's bound, so declining its round
    forgoes tightening only. The root has no parent: declining it leaves the tree
    with no bound source at all, which is the ``bound=None`` collapse the coupled
    panel measured on contvar. Forcing the admission check to refuse every round
    (an expected build cost no grant can cover) must still let the ROOT round run.
    Pre-fix this counts zero node-loop rounds; post-fix, one.

    #2290: the solve stops on the event under test, not on the wall clock. It used
    to run with ``time_limit=5.0`` and count rounds afterwards, but the root round
    fires only after root OBBT, ~2.4 s into the solve on a dev machine (measured on
    ``nvs05``), so a ~3x slower instrumented coverage runner spent the whole 5 s
    before the node loop began and reported "every round was declined". Nor can a
    work budget alone end the run: with ``max_nodes=1`` (with or without
    ``deterministic=True``) the solve still takes ~14 s, because the feasibility
    pump, integer local search and a second root fixpoint all run after the tree
    and are sized by ``time_limit``. So the spy raises once the first round returns
    and the test reads that round's own result; ``time_limit`` is only a backstop.
    """
    monkeypatch.setenv("DISCOPT_NODE_ROUND_BUDGET", "1")
    # The probe measures a Python-tree mechanism; since #2420's composition the
    # native kernel takes this model, so pin the Python tree.
    monkeypatch.setenv("DISCOPT_KERNEL_LINFORM_UNI", "0")
    monkeypatch.setattr(MccormickLPRelaxer, "expected_build_cost", lambda self: 1e6, raising=True)

    # Count the rounds the NODE LOOPS ran: those are the calls carrying a
    # ``round_deadline`` (the one-off root LP probe passes None). The first one
    # is the root's; once it has returned there is nothing left to observe.
    rounds: list = []
    orig = MccormickLPRelaxer.solve_at_node

    def _spy(self, node_lb, node_ub, time_limit=None, **kw):
        res = orig(self, node_lb, node_ub, time_limit, **kw)
        if kw.get("round_deadline") is not None:
            rounds.append(res)
            raise _RootRoundRan(res)
        return res

    monkeypatch.setattr(MccormickLPRelaxer, "solve_at_node", _spy)

    # nvs05 is the smallest in-repo instance whose solve actually reaches the
    # spatial node loop with an LP relaxer attached (``_bilinear_model`` closes at
    # the root and never gets there, so it cannot see this gate at all).
    model = from_nl(str(CORPUS / "nvs05.nl"))
    with pytest.raises(_RootRoundRan) as seen:
        # Backstop only: the root round returns ~2.5 s in on a dev machine.
        # Pre-fix no round ever runs, the solve completes, and ``pytest.raises``
        # fails with "DID NOT RAISE" instead of a timing-dependent message.
        model.solve(time_limit=60.0)

    assert len(rounds) == 1, "the spy did not stop the solve at the first round"
    root = seen.value.result
    assert root.lower_bound is not None and np.isfinite(root.lower_bound), (
        f"the root round ran but left no bound source (status={root.status!r})"
    )
