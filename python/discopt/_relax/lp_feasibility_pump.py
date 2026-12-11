"""LP-based feasibility pump on the McCormick relaxation (#2436 step 2).

The feasibility pump of :cite:t:`Fischetti2005` alternates two points: a rounding
``x~`` of the integer columns, and a projection, the point of a relaxation nearest to
``x~`` in the L1 norm. For a MINLP the projection can be taken over the NLP
relaxation (:cite:t:`Bonami2009fp`) or over a linear outer approximation, as SCIP's
``feaspump`` does on its LP. Here it is the uniform McCormick relaxation
(:func:`~discopt._relax.milp_relaxation.build_milp_relaxation`, the same LP the
spatial tree bounds with), solved without integrality. Whenever the projection lands
within L1 distance 1 of a new rounding, that rounding's integers are fixed and the
continuous columns completed by a sub-NLP (:func:`~discopt._relax.primal_heuristics.subnlp`).

Measured on #2436's 16 ``crudeoil_*`` / ``nuclear14*`` / ``waterno2_*`` /
``chp_shorttermplan*`` instances, run alone with 30 s: this pump finds a verified
point on 9, :func:`~discopt._relax.primal_heuristics.round_and_fix` (round, perturb
at random, fix and solve, with no projection) on 2, and an NLP-projection pump on 3:
on the six ``crudeoil_lee*`` one NLP relaxation solve alone takes over 10 s, while one
projection LP here takes ~20 ms. ``docs/dev/performance-plan.md`` section 125.

Only the projection uses the relaxation. Every point this module yields is a sub-NLP
solution of the ORIGINAL model with its integers fixed, and it is still only a
candidate: the caller verifies it against the model before it may become an
incumbent. The pump therefore cannot change a bound.

The distance objective is linear in the integer columns because each target is at a
bound of its column: ``x_j - lb_j`` or ``ub_j - x_j``. A general integer whose target is
interior to its box is pulled toward the target from the side the projection is on,
``sign(x_j - x~_j) * x_j``, the usual linearization of ``|x_j - x~_j|`` at the
current point.

Provenance: :func:`_cycle_loop` (#2492) is a derived work of SCIP's
``src/scip/heur_feaspump.c`` (SCIP Optimization Suite 10.0.2, Copyright (c) 2002-2026
Zuse Institute Berlin, Apache License 2.0): its pumping loop, the 1-cycle and longer
cycle flip rules, the stall and integral-LP exits and SCIP's default parameter values
were written in Python after reading that file; no code was copied. Its docstring lists
the changes. See ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import time
from collections.abc import Iterator
from typing import Callable, Optional

import numpy as np

from discopt.modeling.core import Model

logger = logging.getLogger(__name__)

#: Cycle perturbation: flip this many of the most fractional integer columns, drawn
#: uniformly from the range (SCIP's ``heuristics/feaspump/minflips`` is 10; the upper
#: end is its random spread).
_FLIPS = (10, 30)
#: Fix and solve once the projection is within this L1 distance of a rounding that
#: has not been tried. ``1e-6`` (integral projections only) found 8 of the 16
#: instances, ``1.0`` found 9 (#2436, section 125).
_SUBNLP_DISTANCE = 1.0
#: Per sub-NLP wall cap (seconds), a role-2 budget (``solver._role2_budget``).
_SUBNLP_MAX_S = 5.0
#: Projection rounds before the pump gives up, so it ends under ``deterministic=True``
#: (where its deadline can be infinite) and does the same work on any machine. The
#: prototype's points on #2436's 16 instances came by round 453 (SCIP's
#: ``heuristics/feaspump/maxloops`` is 10000).
MAX_ROUNDS = 2000
#: SCIP ``heuristics/feaspump/cyclelength``: roundings compared for a cycle.
_CYCLE_LENGTH = 3
#: SCIP ``heuristics/feaspump/perturbfreq``: rounds between forced perturbations.
_PERTURB_FREQ = 100
#: A column is fractional beyond this distance from its rounding.
_FRAC_TOL = 1e-6
#: SCIP ``heuristics/feaspump/maxstallloops`` (default 10 there): rounds without a new
#: fewest-fractional count before the pump stops. 100 here, measured (#2492): at 10,
#: 30 and 50 the pump lost ``crudeoil_lee1_06`` (found at round 78), at 10 also
#: ``crudeoil_lee2_07``; at 100 it keeps both and stops on ``nvs02`` / ``tls2`` (no
#: integral projection in 2000 rounds) after 0.3-0.4 s instead of 4.6-5.0 s.
_MAX_STALL = 100
#: Share of the pump's remaining time a projection engine gets when another engine
#: follows it (#2492, see ``_project``).
_FIRST_ENGINE_SHARE = 0.5


def _projection_engines() -> tuple[str, ...]:
    """The ``MilpRelaxationModel.solve`` backends a projection tries, in order.

    ``"auto"`` first, as before #2436 step 0, then HiGHS when the first returns no
    point. ``"auto"`` is the Rust MILP branch-and-bound entry run on an LP; on
    ``nuclear14a``'s root projection over the kernel's presolved box it stopped at its
    iteration limit after 20.1 s with no point, where HiGHS took 0.77 s to the same
    optimum the warm-started Rust simplex reached in 1.8 s.

    HiGHS first was measured and not adopted. Run alone for 25 s on the declared box,
    12 instances x 3 seeds: ``auto`` 19 points, HiGHS first 17, the Rust simplex first
    12; on the 30 s route over 26 instances, 12 points either way, with HiGHS running
    fewer rounds on the small ``crudeoil`` LPs (14 vs 51 on ``crudeoil_lee1_06``). The
    engine changes which vertex the pump starts from more than its speed (section
    124). ``DISCOPT_LP_ENGINE=rust`` or a missing ``highspy`` leaves no fallback.
    """
    from discopt._optional_highs import highs_available
    from discopt.solver import _lp_engine

    if _lp_engine() == "rust" or not highs_available():
        return ("auto",)
    return ("auto", "highs")


def lp_feasibility_pump_enabled() -> bool:
    """``DISCOPT_LP_FEASIBILITY_PUMP`` (#2436), read at call time. Default ON;
    ``=0`` opts out. See the module docstring."""
    return os.environ.get("DISCOPT_LP_FEASIBILITY_PUMP", "1").strip() != "0"


def lp_pump_cycle_loop_enabled() -> bool:
    """``DISCOPT_LP_PUMP_CYCLE_LOOP`` (#2492), read at call time. Selects the revised
    pump: ``1`` the loop of SCIP's ``heur_feaspump.c`` (:func:`_cycle_loop`, with its
    stall limit), the relaxation built without the convex lift, and the projection
    engine cap / drop in ``_project``; ``0`` the #2436 pump. Default ON since its
    section 5 panel (#2492; with ``DISCOPT_HEUR_FIRST_LP_PUMP``, numbers in
    ``docs/dev/flag-retirement-audit.md``); ``=0`` opts out.

    Revised pump at 8104e4f (before c90539d's restart change), standalone at 30 s on
    the same 32 instances with the Rust deadline fix: 24 points; the cycle loop alone
    (no stall limit, cap or cheap build) 23. The cap gained ``chp_shorttermplan2b``; a
    stall limit of 10 lost ``crudeoil_lee1_06`` and ``crudeoil_lee2_07`` (kept at 100);
    the cheap build found the same points sooner (``chp_shorttermplan1a`` 4.2 s -> 2.0 s).

    Entry measurement (standalone, 30 s, 32 instances: #2492's class A plus the
    ``crudeoil_*`` / ``nuclear*`` / ``waterno2_*`` / ``chp_shorttermplan*`` families the
    #2436 loop was tuned on): the #2436 loop finds a verified point on 11, this loop
    on the panel recorded in the audit row. The #2436 loop never hands the sub-NLP an
    integral projection whose rounding it saw before: its cycle check perturbs the
    target first, then calls the sub-NLP on the perturbed assignment. On
    ``waterno2_09`` every one of its distance-0 calls was refuted by an integer-only
    row for that reason. With SCIP's objective blend the loop found 18 of the 32;
    without it, the numbers in the audit row (the blend lost ``nuclear14a``,
    ``nuclear25a`` and ``sfacloc2_3_95``, as #2436 measured it losing before).
    """
    return os.environ.get("DISCOPT_LP_PUMP_CYCLE_LOOP", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def lp_pump_refute_enabled() -> bool:
    """``DISCOPT_LP_PUMP_REFUTE`` (#2492), read at call time. Default ON since its
    section 5 panel (below); ``=0`` opts out.

    With it on, the revised pump (:func:`lp_pump_cycle_loop_enabled`) refutes an
    integer assignment before paying for its sub-NLP, the way SCIP's subnlp
    heuristic runs on a fixed assignment that propagation and the LP have not
    already ruled out (:func:`_assignment_refuted`): Rust FBBT on the box with the
    integers fixed, then the McCormick LP over the propagated box. Either proving
    the box empty skips the sub-NLP. The sub-NLP itself then runs without the
    #1981 sign LPs (:func:`~discopt._relax.nonlinear_bound_tightening.sign_lps_suppressed`).

    Soundness: the refutation only decides whether a primal heuristic runs; it
    never reaches a bound, a cut or a pruning decision, and every point the pump
    yields is verified as before.

    Entry measurement (#2492, standalone pump at 30 s, 50 instances, interleaved):
    a verified point on 26 instances with and without it; within the 4.5 s the pump
    has in a solve, 12 -> 16. 129 of 176 sub-NLPs refuted, no assignment whose
    sub-NLP found a point ever refuted. Time to point: ``nuclear14a`` 12.1 -> 3.7 s,
    ``crudeoil_li05`` 21.3 -> 6.7 s, ``crudeoil_pooling_ct4`` 8.0 -> 4.0 s. On
    ``crudeoil_li05``'s first assignment the sub-NLP's bound refutation spent 5.2 of
    6.2 s in 272 sign LPs and refuted nothing; FBBT + LP refuted it in 0.18 s.

    Section 5 panel (``flag_onoff_corpus_panel.py``, in-repo corpus + the 50, 124
    instances, 30 s, 2 jobs, at f2e811c): 0 errors, certified 60 -> 60, points
    96 -> 101 (gained ``4stufen``, ``crudeoil_li05``, ``heatexch_gen3``,
    ``nuclear14a``, ``portfol_robust200_03``; none lost), both-certified wall
    geo-mean ratio 0.990 (sd of log 0.092), nodes equal on 57 of 60.
    """
    return os.environ.get("DISCOPT_LP_PUMP_REFUTE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _assignment_refuted(
    model: Model,
    terms,
    prop,
    lb: np.ndarray,
    ub: np.ndarray,
    idx: np.ndarray,
    target: np.ndarray,
    deadline: float,
    engine: str,
) -> Optional[str]:
    """``"fbbt"`` or ``"lp"`` when the box ``[lb, ub]`` with ``idx`` fixed at
    ``target`` is proven empty, ``None`` otherwise (also when the deadline cuts
    either step short: no proof is no refutation).

    ``prop`` is the pump's :class:`~discopt._relax.undercover._SeedBoxPropagator`
    (``None`` when the model has no usable Rust repr: the LP then runs on the fixed
    box unpropagated). The LP is the McCormick relaxation of the propagated box
    with a zero objective; ``infeasible`` from it is a proof, any other status is
    not. SCIP refutes such an assignment the same way: on ``crudeoil_li05``'s fixed
    integers propagation alone and the LP alone do not settle it at the root, the
    two together do at node 1 (#2492).
    """
    from discopt._relax.discretization import DiscretizationState
    from discopt._relax.milp_relaxation import MilpRelaxationModel, build_milp_relaxation
    from discopt._relax.uniform_relax import RelaxationBuildAborted

    flo, fhi = lb.copy(), ub.copy()
    flo[idx] = target
    fhi[idx] = target
    if prop is not None:
        prop.reset(flo, fhi)
        if not prop.start(deadline):
            return "fbbt"
        flo, fhi = prop.lb.copy(), prop.ub.copy()
    if time.perf_counter() >= deadline:
        return None
    try:
        relax, _ = build_milp_relaxation(
            model,
            terms,
            DiscretizationState(),
            bound_override=(flo, fhi),
            build_deadline=deadline,
            abort_deadline=deadline,
            skip_convex_lift=True,
        )
    except RelaxationBuildAborted:
        return None
    left = deadline - time.perf_counter()
    if left <= 0.0:
        return None
    res = MilpRelaxationModel(
        np.zeros(len(relax._bounds), dtype=np.float64),
        relax._A_ub,
        relax._b_ub,
        relax._bounds,
        integrality=None,
    ).solve(time_limit=left if math.isfinite(left) else None, backend=engine)
    return "lp" if res.status == "infeasible" else None


def lp_feasibility_pump(
    model: Model,
    lb: np.ndarray,
    ub: np.ndarray,
    int_mask: np.ndarray,
    deadline: float,
    *,
    evaluator=None,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    seed: int = 0,
    max_rounds: int = MAX_ROUNDS,
    stats: Optional[dict] = None,
) -> Iterator[np.ndarray]:
    """Yield candidate points (flat, the model's columns) until ``deadline``.

    ``lb`` / ``ub`` are the box to relax over (the presolved root box), ``int_mask``
    the integer columns of ``model``'s flat vector. The pump stops after
    ``max_rounds`` projections whatever the clock says. ``stats`` (optional) counts
    ``built`` relaxations, ``rounds`` (projection LPs), ``subnlps`` and ``yielded``
    points. The generator ends when the deadline passes, the relaxation cannot be
    built, or a projection LP returns no point.
    """
    from discopt._relax.discretization import DiscretizationState
    from discopt._relax.milp_relaxation import MilpRelaxationModel, build_milp_relaxation
    from discopt._relax.nonlinear_bound_tightening import sign_lps_suppressed
    from discopt._relax.primal_heuristics import subnlp
    from discopt._relax.term_classifier import classify_nonlinear_terms
    from discopt._relax.uniform_relax import RelaxationBuildAborted
    from discopt.solver import _role2_budget

    st = stats if stats is not None else {}
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    n = lb.shape[0]
    idx = np.flatnonzero(np.asarray(int_mask, dtype=bool)[:n])
    if idx.size == 0 or time.perf_counter() >= deadline:
        return
    # #2492: the revised pump (``DISCOPT_LP_PUMP_CYCLE_LOOP``) is the cycle loop plus
    # the cheaper build and the engine cap below, measured together.
    revised = lp_pump_cycle_loop_enabled()
    refute = revised and lp_pump_refute_enabled()
    terms = classify_nonlinear_terms(model)
    # A relaxation that cannot be built in the budget gives no projection:
    # RelaxationBuildAborted is that documented decline (see lp_spatial_bb).
    try:
        relax, _varmap = build_milp_relaxation(
            model,
            terms,
            DiscretizationState(),
            bound_override=(lb, ub),
            build_deadline=deadline,
            abort_deadline=deadline,
            # #2492: the projection polytope needs no curvature certificates; the
            # pump's points are verified, never its LP. The convex lift's certificate
            # search was 74% of the build on gastrans582_cold13 (3.7 s -> 0.8 s
            # without it, same LP shape); on 32 instances the pump found the same 22
            # points with and without it.
            skip_convex_lift=revised,
        )
    except RelaxationBuildAborted:
        return
    st["built"] = st.get("built", 0) + 1
    A, b, bounds = relax._A_ub, relax._b_ub, relax._bounds
    n_cols = len(bounds)
    if n_cols < n:
        logger.debug("LP pump: relaxation has %d columns for %d variables", n_cols, n)
        return

    engines = list(_projection_engines())

    def _project(c: np.ndarray) -> Optional[np.ndarray]:
        st["rounds"] = st.get("rounds", 0) + 1
        for k, engine in enumerate(list(engines)):
            left = deadline - time.perf_counter()
            if left <= 0.0:
                return None
            if k > 0:
                st["engine_fallbacks"] = st.get("engine_fallbacks", 0) + 1
            # #2492: an engine with a fallback behind it gets ``_FIRST_ENGINE_SHARE``
            # of what is left, so one that grinds cannot spend the fallback's share,
            # and one that stops on its time or iteration limit is dropped for the
            # rest of the pump: every projection is the same LP with another
            # objective. Measured on gastrans582_cold13 (16897 x 5243): the Rust
            # entry stopped at its iteration limit on every projection (5 s each),
            # HiGHS solved it in 0.69 s; the pump went from 2 rounds to 7 in 30 s.
            cap = left * _FIRST_ENGINE_SHARE if revised and engine is not engines[-1] else left
            res = MilpRelaxationModel(c, A, b, bounds, integrality=None).solve(
                time_limit=cap if math.isfinite(cap) else None, backend=engine
            )
            if res.x is not None and np.ndim(res.x) == 1:
                return np.asarray(res.x, dtype=np.float64)
            if revised and res.status in ("time_limit", "iteration_limit") and len(engines) > 1:
                engines.remove(engine)
                st["engines_dropped"] = st.get("engines_dropped", 0) + 1
        return None

    x_lp = _project(np.asarray(relax._c, dtype=np.float64))
    if x_lp is None:
        # The relaxation has no optimum for the model's objective (unbounded on a
        # declared box, or the engine stopped): any point of it starts the pump.
        x_lp = _project(np.zeros(n_cols, dtype=np.float64))
    if x_lp is None:
        return

    prop = None
    if refute:
        from discopt._relax.undercover import _SeedBoxPropagator

        p = _SeedBoxPropagator(model, lb, ub, np.asarray(int_mask, dtype=bool)[:n])
        prop = p if p.usable else None

    def _complete(x_proj: np.ndarray, target: np.ndarray) -> Optional[np.ndarray]:
        """The fixed-integer sub-NLP from the projection, ``target`` on the integers
        (the #2436 loop's completion below, as a callable for :func:`_cycle_loop`)."""
        st["subnlps"] = st.get("subnlps", 0) + 1
        x0 = np.clip(x_proj[:n], lb, ub)
        x0[idx] = target
        left = deadline - time.perf_counter()
        if left <= 0.0:
            return None
        sub_deadline = time.perf_counter() + min(_SUBNLP_MAX_S, left)
        if refute:
            # #2492 (``DISCOPT_LP_PUMP_REFUTE``): skip a sub-NLP whose fixed box
            # FBBT + the McCormick LP prove empty. Heuristic gating only.
            why = _assignment_refuted(
                model, terms, prop, lb, ub, idx, x0[idx], sub_deadline, engines[-1]
            )
            if why is not None:
                st["refuted_" + why] = st.get("refuted_" + why, 0) + 1
                return None
            left = sub_deadline - time.perf_counter()
            if left <= 0.0:
                return None
        with sign_lps_suppressed() if refute else contextlib.nullcontext():
            cand = subnlp(
                model,
                x0,
                evaluator=evaluator,
                backend=backend,
                nlp_options=nlp_options,
                time_budget=_role2_budget(min(_SUBNLP_MAX_S, left)),
                # The cap must hold the refutation pass too, as in the kernel seed
                # (#2431): without it one ``crudeoil_pooling_ct4`` sub-NLP took
                # 12.1 s of a 5 s cap and ended the pump 7 s past its deadline.
                bound_refutation=True,
            )
        if cand is not None and cand[0] is not None:
            st["yielded"] = st.get("yielded", 0) + 1
            return np.asarray(cand[0], dtype=np.float64)
        return None

    if revised:
        if not _has_fractional(x_lp, idx, lb, ub):
            # SCIP's ``heur_feaspump.c`` does not run when the LP solution has no
            # fractional integer column. Measured (#2492): scheduled first in the
            # heuristics-first phase, the pump otherwise spent its share completing
            # that integral vertex (one failed sub-NLP, then a restart) on gams02 and
            # deb8, and the sub-NLP from the NLP start that finds their point had no
            # time left.
            st["lp_integral"] = st.get("lp_integral", 0) + 1
            return
        yield from _cycle_loop(
            x_lp, idx, lb, ub, n_cols, deadline, max_rounds, seed, _project, _complete, st
        )
        return

    lo_i = np.ceil(lb[idx] - 1e-9)
    hi_i = np.floor(ub[idx] + 1e-9)
    rng = np.random.default_rng(seed)
    seen: set[bytes] = set()
    solved: set[bytes] = set()
    prev: Optional[np.ndarray] = None
    for _round in range(max_rounds):
        if time.perf_counter() >= deadline:
            return
        target = np.clip(np.round(x_lp[idx]), lo_i, hi_i)
        dist = float(np.sum(np.abs(x_lp[idx] - target)))
        key = target.tobytes()
        if (prev is not None and np.array_equal(target, prev)) or key in seen:
            # A cycle. Length one: flip the most fractional columns, as the pump
            # prescribes; a rounding seen before: flip at random.
            n_flip = min(idx.size, int(rng.integers(_FLIPS[0], _FLIPS[1] + 1)))
            if key in seen:
                flip = rng.choice(idx.size, size=n_flip, replace=False)
            else:
                flip = np.argsort(-np.abs(x_lp[idx] - target), kind="stable")[:n_flip]
            up = target[flip] < hi_i[flip] - 0.5
            target[flip] = np.where(up, target[flip] + 1.0, target[flip] - 1.0)
            target = np.clip(target, lo_i, hi_i)
            key = target.tobytes()
        seen.add(key)
        prev = target.copy()

        if dist < _SUBNLP_DISTANCE and key not in solved:
            solved.add(key)
            st["subnlps"] = st.get("subnlps", 0) + 1
            x0 = np.clip(x_lp[:n], lb, ub)
            x0[idx] = target
            left = deadline - time.perf_counter()
            if left <= 0.0:
                return
            budget = _role2_budget(min(_SUBNLP_MAX_S, left))
            cand = subnlp(
                model,
                x0,
                evaluator=evaluator,
                backend=backend,
                nlp_options=nlp_options,
                time_budget=budget,
                # The cap must hold the refutation pass too, as in the kernel seed
                # (#2431): without it one ``crudeoil_pooling_ct4`` sub-NLP took
                # 12.1 s of a 5 s cap and ended the pump 7 s past its deadline.
                bound_refutation=True,
            )
            if cand is not None and cand[0] is not None:
                st["yielded"] = st.get("yielded", 0) + 1
                yield np.asarray(cand[0], dtype=np.float64)

        # Projection: min sum |x_j - target_j| over the relaxation, linear because
        # each 0/1-span target sits at a bound (see the module docstring).
        c = np.zeros(n_cols, dtype=np.float64)
        cur = x_lp[idx]
        c[idx] = np.where(
            target <= lo_i + 0.5,
            1.0,
            np.where(target >= hi_i - 0.5, -1.0, np.sign(cur - target)),
        )
        nxt = _project(c)
        if nxt is None:
            return
        x_lp = nxt


def _has_fractional(x: np.ndarray, idx: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> bool:
    """Whether a projection ``x`` has an integer column (``idx``) farther than
    ``_FRAC_TOL`` from its rounding, the rounding clipped to the column's box."""
    xi = x[idx]
    target = np.clip(np.floor(xi + 0.5), np.ceil(lb[idx] - 1e-9), np.floor(ub[idx] + 1e-9))
    return bool(np.any(np.abs(xi - target) > _FRAC_TOL))


def _cycle_loop(
    x_lp: np.ndarray,
    idx: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    n_cols: int,
    deadline: float,
    max_rounds: int,
    seed: int,
    project: Callable[[np.ndarray], Optional[np.ndarray]],
    complete: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
    st: dict,
) -> Iterator[np.ndarray]:
    """The pumping loop of SCIP's ``heur_feaspump.c`` (#2492), over the projection LP.

    A derived work of the loop as SCIP 10.0.2 runs it by default (SCIP Optimization
    Suite, Copyright (c) 2002-2026 Zuse Institute Berlin, Apache License 2.0; see the
    module docstring and ``THIRD_PARTY_NOTICES.md``). Per round:

    * Round the projection (a value at ``.5`` either way at random).
    * The sub-NLP runs only on an **integral** projection (SCIP tries the LP point
      once no integer column is fractional; its nonlinear constraint handler then
      completes it with ``subnlp``), each assignment once.
    * Cycles: the new rounding is compared with the last ``_CYCLE_LENGTH`` targets.
      A repeat of the previous one flips the most fractional columns to their other
      rounding, ``rand(min(nfrac / 2 + 1, minflips), min(nfrac, 3 minflips))`` of them
      (``handle1Cycle``); an older repeat, and every ``_PERTURB_FREQ``-th round, flips
      each fractional column whose ``min(f, 1 - f) + max(U(-0.3, 0.7), 0) > 0.5``
      (``handleCycle``). Only fractional columns are flipped.
    * The pump stops after ``_MAX_STALL`` rounds that do not lower the fewest
      fractional columns seen (``maxstallloops``); a restart starts that count anew.

    Two differences from SCIP, both measured (#2492): no blend of the original
    objective into the distance (SCIP's ``alpha``; with it 3 instances the #2436 loop
    finds were lost), and an integral projection whose completion failed restarts the
    pump by flipping ``_FLIPS`` random integer columns, where SCIP's pump ends (it is
    called again at later nodes; here it runs once). The distance objective is the
    #2436 one (module docstring).
    """
    lo_i = np.ceil(lb[idx] - 1e-9)
    hi_i = np.floor(ub[idx] + 1e-9)
    rng = np.random.default_rng(seed)
    hist: list[np.ndarray] = []  # last _CYCLE_LENGTH targets, newest first
    tried: set[bytes] = set()
    best_nfrac, stall = idx.size + 1, 0
    for rnd in range(1, max_rounds + 1):
        if time.perf_counter() >= deadline:
            return
        xi = x_lp[idx]
        target = np.floor(xi + 0.5)
        tie = np.abs(xi - np.floor(xi) - 0.5) < 1e-9
        if tie.any():
            target[tie] = np.floor(xi[tie]) + (rng.random(int(tie.sum())) > 0.5)
        target = np.clip(target, lo_i, hi_i)
        dev = np.abs(xi - target)
        frac = np.flatnonzero(dev > _FRAC_TOL)
        key = target.tobytes()

        if frac.size:
            # SCIP's stall rule: a round that does not lower the fewest fractional
            # columns seen since the (re)start counts towards ``_MAX_STALL``.
            if frac.size < best_nfrac:
                best_nfrac, stall = int(frac.size), 0
            else:
                stall += 1
                if stall >= _MAX_STALL:
                    st["stalled"] = st.get("stalled", 0) + 1
                    return

        if frac.size == 0:
            best_nfrac, stall = idx.size + 1, 0
            if key not in tried:
                tried.add(key)
                point = complete(x_lp, target)
                if point is not None:
                    yield point
                    # The caller stops at the first point; a caller that goes on
                    # gets a restart, as after a failed completion.
            # Integral and tried: nothing is fractional to flip, so restart, flipping
            # only columns whose box leaves another value (a fixed column would be
            # clipped back, so the flip would change fewer columns than drawn).
            movable = np.flatnonzero(hi_i > lo_i + 0.5)
            if movable.size == 0:
                return
            n_flip = min(movable.size, int(rng.integers(_FLIPS[0], _FLIPS[1] + 1)))
            sel = rng.choice(movable, size=n_flip, replace=False)
            up = target[sel] < hi_i[sel] - 0.5
            target[sel] = np.where(up, target[sel] + 1.0, target[sel] - 1.0)
            st["restarts"] = st.get("restarts", 0) + 1
        else:

            def _other_side(cols: np.ndarray) -> None:
                target[cols] = np.where(
                    target[cols] > xi[cols], np.floor(xi[cols]), np.ceil(xi[cols])
                )

            fracness = np.minimum(dev[frac], 1.0 - dev[frac])
            cyc = next((j for j, old in enumerate(hist) if np.array_equal(old, target)), None)
            if rnd % _PERTURB_FREQ == 0 or (cyc is not None and cyc > 0):
                p = np.maximum(rng.uniform(-0.3, 0.7, size=frac.size), 0.0)
                _other_side(frac[fracness + p > 0.5])
                st["perturbations"] = st.get("perturbations", 0) + 1
            elif cyc == 0:
                lo_n = min(frac.size // 2 + 1, _FLIPS[0])
                hi_n = min(frac.size, 3 * _FLIPS[0])
                k = int(rng.integers(min(lo_n, hi_n), hi_n + 1))
                _other_side(frac[np.argsort(-fracness, kind="stable")[:k]])
                st["one_cycles"] = st.get("one_cycles", 0) + 1
        target = np.clip(target, lo_i, hi_i)
        hist.insert(0, target.copy())
        del hist[_CYCLE_LENGTH:]

        c = np.zeros(n_cols, dtype=np.float64)
        c[idx] = np.where(
            target <= lo_i + 0.5,
            1.0,
            np.where(target >= hi_i - 0.5, -1.0, np.sign(xi - target)),
        )
        nxt = project(c)
        if nxt is None:
            return
        x_lp = nxt
