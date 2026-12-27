"""Issue #1351 defect 2: AMP must stop when partition refinement is INERT.

When the refinement pass finds zero atoms attached to any partitioned variable it
emits no piecewise rows, so a finer partition yields a bit-identical MILP and
therefore the identical bound. Iterating on that is provably wasted work: before
this change ``ex1221`` and ``nvs04`` each burned 40 iterations, and
``cvxnonsep_psig30`` 33, to re-derive the bound they already had at iteration 1.

The stop is STRUCTURAL, not "the bound stopped improving". That distinction is
load-bearing: a flat bound is not evidence that a finer partition *cannot* move
it, so a stop-after-k rule is unsound as a bound-neutrality claim for every k. A
structural test is sound for free, because a pass that emits no rows cannot
change the relaxation. The implementation is literally
``if milp_result.partition_refinable_atoms == 0: break`` (``amp.py``) -- it never
reads the bound trajectory -- so these tests assert that MECHANISM (the
"structurally inert" log line firing, or not) rather than an iteration count.

They used to assert a trajectory shape instead, and it rotted (2026-09-20): the
control pinned ``nvs11`` at ``len(lbs) > 7``, read off a run where its bound sat
flat for seven rounds before gaining 43.3. That shape turns out to be a function
of the TIME LIMIT, not of the instance -- measured here, deterministic to the
digit over two reps each:

===========  ======  =======  =========  =====================  ======
instance     limit   rounds   flat run   LB first -> last        wall
===========  ======  =======  =========  =====================  ======
nvs11        20 s    14       7          -474.975 -> -431.042   14.7 s
nvs11        60 s     4       0          -474.975 -> -431.041    6.3 s
nvs15        20 s    16       8            -0.250 ->   0.99990  14.3 s
nvs15        60 s     5       0            -0.250 ->   0.99993   4.6 s
===========  ======  =======  =========  =====================  ======

Same optimum and same ``optimal`` status either way; only the path differs, because
a larger budget lets each MILP subsolve build a stronger relaxation and the loop
then needs far fewer rounds. (Note the smaller limit costs more than twice the
wall clock -- shrinking a budget does not always shrink a test.) An iteration
count is therefore the wrong instrument here twice over: it is not stable under
the budget, and it is not what the rule reads.

Being bound-neutral by construction, this is CLAUDE.md §5 regime (a): the
certified objective and the bound must be EXACTLY unchanged; only the iteration
count may fall.

Since #2942 and #2943 ``ex1221`` and ``flay02m``, which this file used to pin at
6.73569 (of 7.66718) and 22.2857 (of 37.9473), are no longer inert: the first
partitions its ``x1**1.5``, and the MILP of the second has the tangents of its convex
rows. AMP now widens the partition to every variable an atom needs, so the stop is
left for a partition that the caller picks.
"""

import logging
import re

import discopt.modeling as dm
import pytest
from discopt.modeling.core import from_nl

pytestmark = pytest.mark.smoke

_NL = "python/tests/data/minlplib_nl/{}.nl"
_LB_RE = re.compile(r"AMP iter (\d+): LB=(\S+?), UB=(\S+?)[,\s]")

# instance -> (the bound it stood still at, the optimum)
_WAS_INERT = {
    "ex1221": (6.73569, 7.66718),
    "flay02m": (22.2857, 37.9473),
}


class _Trajectory(logging.Handler):
    """Records the bound trajectory AND whether the inert stop actually fired.

    ``inert`` is the mechanism under test: it is set only by the log line the
    ``partition_refinable_atoms == 0`` branch emits, so asserting on it pins the
    branch itself instead of a symptom (an iteration count) that other causes --
    gap certification, the time limit, ``max_iter`` -- produce just as well.
    """

    def __init__(self):
        super().__init__()
        self.lbs: list[float] = []
        self.inert = False

    def emit(self, record):
        msg = record.getMessage()
        if "structurally inert" in msg:
            self.inert = True
        m = _LB_RE.search(msg + " ")
        if m:
            self.lbs.append(float(m.group(2)))


@pytest.fixture(autouse=True)
def _without_the_1982_bundle(monkeypatch):
    """Measure the AMP inert stop on the boxes it was written for.

    The #1982 sign/domain bundle (graduated 2026-10-26) closes ``ex1221`` at the
    root -- its bound becomes 7.66718, the MINLPLib optimum -- so refinement has
    nothing left to stall on and the inert stop, which is what this file tests,
    never fires. The pinned bounds are the pre-bundle ones; the bundle is opted out
    here so the mechanism stays covered.
    """
    for flag in (
        "DISCOPT_FBBT_SIGN_DOMAIN",
        "DISCOPT_POLE_ENVELOPE",
        "DISCOPT_POLY_ROOT_BOUND",
        "DISCOPT_ENTROPY_ATOM",
    ):
        monkeypatch.setenv(flag, "0")


def _solve_with_trajectory(model, **options):
    # The 60 s limit is NOT slack to be trimmed: on this file it is load-bearing
    # in the cheap direction. nvs11 costs 6.3 s at time_limit=60 and 14.7 s at
    # time_limit=20 (table in the module docstring) -- the budget feeds the
    # per-iteration MILP subsolves, so cutting it buys weaker relaxations and more
    # rounds.
    handler = _Trajectory()
    logger = logging.getLogger("discopt")
    prev_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        result = model.solve(
            **{"solver": "amp", "rel_gap": 1e-4, "max_iter": 40, "time_limit": 60, **options}
        )
    finally:
        logger.removeHandler(handler)
        # Restore: a leaked INFO level on ``discopt`` filters DEBUG records for
        # every later test in the same worker (it broke a #1568 caplog test).
        logger.setLevel(prev_level)
    return result, handler


def _refines_nothing():
    """A model whose terms are all functions of two variables, and a partition of ``x0``."""
    m = dm.Model("inert")
    x = m.continuous("x", shape=4, lb=0.5, ub=3)
    m.subject_to(x[0] + x[1] + x[2] + x[3] >= 4)
    m.minimize(dm.sin(x[0] + x[1]) + dm.cos(x[2] - x[3]) + 0.1 * x[0])
    return m, {"disc_var_pick": lambda context: [0]}


def test_inert_refinement_stops_after_one_iteration():
    """The loop stops immediately instead of burning max_iter, with the same bound."""
    model, options = _refines_nothing()
    result, traj = _solve_with_trajectory(model, **options)
    assert traj.lbs, "no AMP iteration logged -- the probe measured nothing"
    # The mechanism, not the symptom: the count below would also be 1 if the loop
    # had certified the gap or timed out, which is not what this test is about.
    assert traj.inert, f"the structural inert stop never fired: {traj.lbs}"
    assert len(traj.lbs) == 1, f"expected a single iteration, got {traj.lbs}"
    # A provably inert refinement cannot certify, so the honest status is kept.
    assert result.status == "feasible" and not result.gap_certified

    model, options = _refines_nothing()
    first, _ = _solve_with_trajectory(model, **options, max_iter=1)
    assert result.bound == first.bound, "this stop must be bound-NEUTRAL"


@pytest.mark.parametrize("name", sorted(_WAS_INERT))
def test_what_stood_still_moves(name):
    """#2942, #2943: these had atoms or tangents that no iteration acted on."""
    stall, optimum = _WAS_INERT[name]
    result, traj = _solve_with_trajectory(from_nl(_NL.format(name)), max_iter=2)
    assert not traj.inert
    assert stall + 0.5 * (optimum - stall) < result.bound <= optimum * (1 + 1e-4)


def test_instance_with_refinable_atoms_still_iterates():
    """Control: the stop must NOT fire where refinement can still act.

    ``nvs11`` has refinable atoms on its partitioned variables, so the structural
    branch must never take it -- the guard has to be selective, or it is just an
    unconditional stop-at-iteration-1 that happens to keep the bound its first
    relaxation found.

    This asserts the branch did not fire and that refinement went on doing real
    work (more than one round, and the bound moved). It deliberately does NOT pin
    how many rounds: the previous version required more than 7, which holds at
    ``time_limit=20`` and not at the 60 used here (module docstring), so the count
    tracked the budget rather than the rule.
    """
    result, traj = _solve_with_trajectory(from_nl(_NL.format("nvs11")))
    lbs = traj.lbs
    assert lbs, "nvs11: no AMP iteration logged -- the probe measured nothing"
    assert not traj.inert, (
        "the inert stop fired on nvs11, which HAS refinable atoms -- the guard is "
        f"no longer selective; trajectory {lbs}"
    )
    assert len(lbs) > 1, (
        f"nvs11 stopped after one iteration ({lbs}); refinement must keep acting "
        "where atoms remain to refine"
    )
    assert lbs[-1] > lbs[0], "nvs11's bound must still improve over the run"
    assert result.bound is not None
