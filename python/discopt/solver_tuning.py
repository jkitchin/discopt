"""Typed, per-call solver tuning — the Pythonic replacement for ``DISCOPT_*`` flags.

The spatial-B&B relaxation has a number of advanced tuning levers (RLT families,
McCormick separation toggles, node-bound mode, …) that were historically read
straight from ``DISCOPT_*`` environment variables at scattered points inside the
relaxer. That made them global process state: not per-``Model``, not per-solve,
not thread-safe, invisible to ``help(model.solve)``, and unvalidated.

:class:`SolverTuning` collects them into one validated, typed object. Each field
still *defaults* to its ``DISCOPT_*`` env var (read at instantiation, not at
import — so it is never frozen and an explicit field always wins), so existing
env-var workflows keep working as deprecated defaults while the object is the
supported, discoverable surface::

    from discopt import SolverTuning
    model.solve(tuning=SolverTuning(rlt_quad=False, node_bound_mode="nlp"))

Internally ``solve_model`` resolves the object once and publishes it on a
:class:`~contextvars.ContextVar`; the relaxer read sites call :func:`current`
instead of touching ``os.environ``. Outside a solve, :func:`current` falls back
to a fresh env-resolved instance, so direct relaxer use (e.g. in tests) is
unaffected.
"""

from __future__ import annotations

import math
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields
from typing import Mapping, Optional, Union


def _env_flag(name: str, *, default: bool) -> bool:
    """``DISCOPT_<name>`` as a boolean (``"0"`` is false, anything else true)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw != "0"


def _env_cut_inherit(name: str) -> Optional[bool]:
    """``DISCOPT_CUT_INHERIT`` as a tri-state:

    * unset ⇒ ``False`` — **force-off is the shipped default** (opt-in flag).
      CUT-INHERIT-GRAD validated the structure gate as broadly beneficial where
      it fires and byte-identical where it does not, BUT surfaced a flag-path
      false-optimal on the pure-integer / MINLP cold-path class (nvs22 certifies
      33.55 vs the oracle 6.058; the nvs06-class reroute C-42 only partially
      fixed). Per CLAUDE.md §1 a false certificate blocks any default-ON flip, so
      the gated behaviour stays OPT-IN until that soundness bug is fixed.
    * ``"0"`` ⇒ ``False`` (explicit force-off, identical to unset today);
    * ``"gated"`` / ``"auto"`` ⇒ ``None`` (structure-gated opt-in: inherit iff a
      non-empty root pool is separated — the pool-fires predicate);
    * anything else (e.g. ``"1"``) ⇒ ``True`` (force-on).
    """
    raw = os.environ.get(name)
    if raw is None:
        return False
    low = raw.strip().lower()
    if low in ("gated", "auto"):
        return None
    return raw != "0"


#: The heuristics ``Model.solve(heuristics=...)`` switches (#2441 step 0). Each has a
#: ``SolverTuning.heur_<key>`` field and a ``DISCOPT_HEUR_<KEY>`` env default.
HEURISTIC_KEYS: tuple[str, ...] = (
    "subnlp",
    "fractional_diving",
    "objective_diving",
    "rins",
    "rens",
    "local_branching",
    "round_and_fix",
    "integer_local_search",
    "continuous_multistart",
    "enumerate_binary_seeds",
    "integer_box_search",
    "one_hot_config",
    "one_hot_swap",
    "milp_feasibility_jump",
    "milp_trivial",
    "trivial",
    "lp_feasibility_pump",
    "linear_shift_repair",
    "undercover",
    "nonconvex_pump",
    "nlp_diving",
    "consensus_multistart",
    "mpec",
    "early_primal",
    "dins",
    "gins",
    "alns",
    "linear_rounding",
    "nl_dive",
    "lp_dive",
    "feasibility_nlp",
    "oa_rounding",
    "locks",
)
_HEUR_MODES = ("auto", "on", "off")

#: Heuristics whose ``"auto"`` means OFF: new ones behind a CLAUDE.md §5 graduation
#: panel (#2441). ``"on"`` runs them; graduating one removes it from this set (and
#: keeps ``"off"`` as the opt-out). Each has a row in
#: ``docs/dev/flag-retirement-audit.md``. ``linear_shift_repair`` (#2441 item 1),
#: ``undercover`` (item 2), ``nonconvex_pump`` (item 3), ``nlp_diving`` (item 4),
#: ``mpec`` (item 5), ``consensus_multistart`` (item 6), ``early_primal`` (#2471) and
#: ``linear_rounding`` (#2469) graduated on their panels. Of item 7's in-tree LNS
#: heuristics, ``gins`` and ``alns`` graduated on their §5 panel (2026-12-08); ``dins``
#: stays here as a documented opt-in: SCIP ships DINS off (``HEUR_FREQ`` -1), its
#: neighbourhood already runs by default as an ALNS arm, and alone it gained one panel
#: instance that ALNS matches. A panel where the ``dins`` key improves on ALNS would
#: change that. ``nl_dive`` (#2491) graduated on its panel (2026-12-10, with
#: ``DISCOPT_EXACT_CONSTANT_ABS``), and ``feasibility_nlp`` (#2491) on its panel
#: (2026-12-11, with ``DISCOPT_HEUR_FIRST_LINEAR_ROWS``).
#: ``lp_dive`` (#2491) graduated on its panel (2026-12-16, #2595), run beside the
#: heuristics-first phase (``DISCOPT_LP_DIVE_CONCURRENT``).
#: ``locks`` (#2492, SCIP's ``heur_locks.c``) graduated on its panel (2026-12-18).
DEFAULT_OFF_HEURISTICS: frozenset[str] = frozenset({"dins"})

#: Old heuristic keys still accepted, each with a ``DeprecationWarning``, mapped to
#: its current name. ``feasibility_pump`` was renamed ``round_and_fix`` by #2441
#: item 3: it rounds and fixes, and the name now belongs to the projection pumps
#: (``lp_feasibility_pump``, ``nonconvex_pump``).
DEPRECATED_HEURISTIC_KEYS: dict[str, str] = {"feasibility_pump": "round_and_fix"}


def canonical_heuristic_key(name: str) -> str:
    """``name``, or its current key (with a ``DeprecationWarning``) when it is an old one."""
    new = DEPRECATED_HEURISTIC_KEYS.get(name)
    if new is None:
        return name
    import warnings

    warnings.warn(
        f"heuristic key {name!r} is deprecated; use {new!r}",
        DeprecationWarning,
        stacklevel=3,
    )
    return new


def _env_heur_renamed(name: str, old: str) -> str:
    """``_env_heur(name)``, falling back (with a ``DeprecationWarning``) to ``old``."""
    if os.environ.get(name) is None and os.environ.get(old) is not None:
        import warnings

        warnings.warn(f"{old} is deprecated; use {name}", DeprecationWarning, stacklevel=2)
        return _env_heur(old)
    return _env_heur(name)


def _env_heur(name: str) -> str:
    """``DISCOPT_HEUR_<NAME>`` as a heuristic mode (#2441): unset is ``"auto"``."""
    raw = os.environ.get(name)
    if raw is None:
        return "auto"
    low = raw.strip().lower()
    if low in ("0", "off", "false"):
        return "off"
    if low in ("1", "on", "true"):
        return "on"
    if low == "auto":
        return "auto"
    raise ValueError(f"{name}={raw!r}: expected 0/off, 1/on or auto")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None else int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw is None else float(raw)


#: Default deterministic operation caps for the root integer local search
#: (#912). Both are sized from the measured per-operation costs and the measured
#: consumption of the legacy wall-clock gate over the in-repo MINLPLib corpus;
#: see ``docs/dev/work-budget-calibration-2026-08-01.md`` for the tables.
#:
#: Measured over the 22 ILS-firing in-repo instances, legacy arm at
#: ``time_limit=60`` (so the full 5 s legacy budget): a search that converged on
#: its own used at most **796 evaluations and 217 sub-NLP solves**, while the
#: slowest instance the clock actually cut managed only **13.3 solves/s**
#: (syn05hfsg).
#:
#: Those two facts do not both fit. "Never cut a search the clock let finish"
#: wants ≥ 217 solves; "never exceed the legacy 5 s envelope" wants ≤ 67 on the
#: slowest instance. The gap is not a modelling failure — it *is* the bug: the
#: old gate handed ex1224 217 solves and syn05hfsg 67 in the same five seconds,
#: purely because their sub-NLPs differ 5x in cost. Any deterministic budget
#: must land somewhere between, and this one lands in the middle: 128 solves is
#: ~59 % of the largest natural extent and ~2x the slowest instance's legacy
#: allowance (≈9.6 s there, against a 5 s legacy ceiling).
#:
#: The evaluation cap is not contested — 20 000 is 25x the largest natural
#: consumption, so it only ever stops a genuinely runaway descent.
#: ``docs/dev/work-budget-calibration-2026-08-01.md`` records the A/B that
#: validated the choice.
_ILS_EVAL_BUDGET_DEFAULT = 20_000
_ILS_SOLVE_BUDGET_DEFAULT = 128


@dataclass(frozen=True)
class SolverTuning:
    """Advanced relaxation / branch-and-bound tuning for :meth:`Model.solve`.

    Every field defaults to its legacy ``DISCOPT_*`` environment variable
    (resolved when the instance is created), so a bare ``SolverTuning()`` exactly
    reproduces the env-driven behavior, and any explicitly-set field overrides
    it. All fields are validated on construction.
    """

    # --- #517/#362 NS dual safe bound on numerically-failed node LPs ----------
    node_numerical_dual_bound: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_NODE_NUMERICAL_DUAL_BOUND", default=True)
    )
    """Attach a Neumaier–Shcherbina safe lower bound from the in-house simplex's
    *own* dual candidate when the node LP solve breaks down numerically
    (``DISCOPT_NODE_NUMERICAL_DUAL_BOUND``, default ON since the #362 graduation
    — ``DISCOPT_NODE_NUMERICAL_DUAL_BOUND=0`` restores the legacy no-rescue
    behavior). Fires only where the certified in-house chain (warm →
    equilibrated) produced no bound: the hda-class flowsheets whose
    ill-conditioned LPs defeat phase-2 (#517, see
    ``docs/dev/hda-no-bound-simplex-robustness-2026-07-16.md``) and the nvs05
    certification-edge decline class, where the stashed NS bound is also
    surfaced as ``safe_bound`` on an ``optimal`` generic-path solve so
    ``_certify`` can certify the node instead of declining it into a
    non-rigorous sentinel fathom (#362, see
    ``docs/dev/nvs05-decline-taint-2026-07-16.md``). The NS bound is valid for
    ANY dual vector, so a drifted-basis dual only loosens it, never lifts it
    above the optimum; never fathoms on its own; a finite NS value proves the
    LP is bounded, so it can never fabricate a bound on a genuinely unbounded
    relaxation. No external solver (the removed #517 HiGHS rescue is NOT
    resurrected). Graduation evidence (2026-07-16, in-container): 65-instance
    panel ON-vs-OFF — 0 proofs lost, no bound loosened (one beuster wall-jitter
    artifact, byte-identical in isolation); differential gate GREEN
    (at-least-as-tight per box, feasible-point 0 cuts, worst 1.8e-11);
    graduation_gate cert-neutrality eligible=YES; nvs05 gains its first full
    rigorous certificate (``optimal``, bound 5.47057)."""

    # --- #1064 structured-convex engine for node-bound recovery -----------------
    structured_node_recovery: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_STRUCTURED_NODE_RECOVERY", default=True)
    )
    """Solve ``_pounce_recover_node_bound``'s re-solve with POUNCE's *structured
    convex* engine (``pounce.solve_qp``) instead of the generic callback TNLP
    path (``qp_pounce.solve_qp`` → ``pounce.Problem(problem_obj=_QPCallbacks)``)
    (``DISCOPT_STRUCTURED_NODE_RECOVERY``, default **ON** since the §5 panel
    below; ``=0`` keeps the callback path, which is retained intact).

    This is the same migration ``_solve_node_lp_pounce`` already carries, and
    for the same measured reason: the callback path hides the linear structure,
    so POUNCE's presolve cannot engage and its IPM runs ~100 iterations where
    the structured path presolves/scales and converges in ~20. Node-bound
    recovery was left behind when the MILP node path was moved over, which is
    why a *node* QP costs ~8 ms while recovering the *same* problem costs
    8-33 s.

    Measured (#1064 entry experiment 4, same fixings, both arms at each node,
    4 comparisons/instance): squfl015-060 21.8x, squfl025-040 19.4x,
    squfl020-150 5.9x. Verdicts agreed 4/4 on the first two, and objectives
    where both returned ``optimal`` agreed to 2.8e-7 / 4.8e-7 relative. On
    squfl020-150 the callback arm returned *no answer at all* (limit, ~32 s) on
    all four, where the structured arm settled every one in ~5.5 s (3
    Phase-1-certified infeasible, 1 optimal) — so the disagreement is the legacy
    path failing to answer, not a soundness split.

    Soundness is unchanged: an ``optimal`` result from the structured convex IPM
    is KKT-valid (the property ``_solve_node_lp_pounce`` already relies on) and
    ``primal_infeasible`` is Phase-1-certified; anything else stays ``None`` so
    the caller keeps the node open and never prunes on an unsettled solve.

    Graduation evidence (2026-08-19, §5 regime 2, 69 instances x 60 s, in-repo
    corpus plus the three squfl instances the corpus lacks). This flag does NOT
    graduate on its own: alone it is cert-clean (unsound=0, cert_regressions=0)
    but **not** net-positive — 0 incumbents gained, bound tighter on 1 and
    looser on 5 — which is the ``DISCOPT_CUT_INHERIT`` case exactly. It
    graduates as half of a *pair*, because it is what lets
    ``round_fix_resolve``'s re-solve answer at all on the largest instance:
    with this flag OFF, all 3 rungs of the rounding ladder return ``None``
    after 14-18 s each on squfl020-150; with it ON, rung 1 certifies infeasible
    in 5.5 s and rung 2 returns optimal in 0.13 s. The paired arm
    (``ROUND_FIX_RESOLVE`` + this) scores unsound=0, cert_regressions=0,
    3 incumbents gained / 0 lost, bound tighter 3 / looser 2, nodes fewer 9 /
    more 3, total wall 1196.7 s vs 1210.6 s OFF — cert-clean AND net-positive,
    and better than ``ROUND_FIX_RESOLVE`` alone on every axis, so the pair is
    the shipping configuration.""" ""

    # --- #1064 round-fix-resolve primal heuristic (first incumbent) -------------
    round_fix_resolve: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_ROUND_FIX_RESOLVE", default=True)
    )
    """Round a *fractional* MIQP node relaxation point to the nearest integers,
    fix them, and re-solve for the continuous completion, so a search that never
    lands near-integral can still obtain a first incumbent
    (``DISCOPT_ROUND_FIX_RESOLVE``, default **ON** since the §5 panel recorded
    under ``structured_node_recovery`` above; ``=0`` restores the old
    snap-only behaviour).

    The existing purification (``_pounce_snap_incumbent``) only accepts points
    already integral to within ``_SNAP_TOL`` = 1e-4. On squfl020-150 and
    squfl025-040 (#1064) that gate never opens: both run a full 120 s budget with
    **zero** snap re-solves and finish with no incumbent, hence no primal bound
    and nothing to prune against. Rounding is the missing step, not a faster
    engine.

    Spent only while ``tree.incumbent() is None`` and capped at 64 attempts per
    solve, so a family where every rounding is infeasible cannot consume the
    search. A rounded point can be genuinely infeasible — measured on
    squfl025-040, 7 forced fixings split 2 optimal / 3 Phase-1 infeasible / 2
    unsettled — so a non-optimal verdict is retried once with the most fractional
    coordinate rounded the other way.

    This can only ever produce an *upper* bound: it never prunes, never tightens
    a node bound, and never decertifies, and the completed point is run through
    the same ``_node_point_feasible`` gate as a snapped one before injection. A
    wrong guess costs time, not correctness."""

    # --- T-N3.2 LP-tightened ReLU big-M constants -----------------------------
    nn_lp_bigm: Optional[bool] = field(
        default_factory=lambda: (
            None
            if os.environ.get("DISCOPT_NN_LP_BIGM") is None
            else os.environ["DISCOPT_NN_LP_BIGM"] != "0"
        )
    )
    """Tighten the pre-activation bounds behind a ReLU MILP embedding by LP over
    the triangle relaxation of the earlier layers, instead of interval
    arithmetic alone (``DISCOPT_NN_LP_BIGM``; bound-changing: the bounds become
    the big-M constants and the variable boxes of the embedded network).
    ``discopt.ml.bounds.lp_tighten_bounds``. Not ``relu_complementarity``, which
    has no big-M.

    Tri-state. Unset (``None``): each formulation's default, ON for
    ``relu_bigm`` and OFF for ``relu_partition`` and ``relu_extended``
    (``ReluBigMFormulation.LP_BIGM_DEFAULT``). ``=1``: ON for all three.
    ``=0``: OFF for all three (the legacy interval path).

    Each bound is the Neumaier-Shcherbina bound of its LP from that LP's duals,
    capped by the Rust enclosed evaluation, so it holds whatever the LP
    solver's accuracy, and it is intersected with the interval bound, so the box
    only shrinks. Entry experiment E1 (docs/dev/nn-module-plan.md §6): median
    deep-layer big-M shrinkage 45-66% on 10 ReLU nets.

    §5 class panel (``surrogate_entry/nn_lp_bigm_panel.py``, E1's 10 nets, 120 s,
    65 checks clean). ``relu_bigm``: certified 5 = 5, each faster (101 -> 27.8 s
    on the slowest), dual bound tighter on all 5 uncertified, 2 incumbents
    gained. Graduated ON for it. ``relu_extended``: certified 3 = 3, dual bound tighter on 7/7, but
    the spread panel (``nn_lp_bigm_perturb_panel.py``, both arms under three
    sound 1e-9..1e-8 bound widenings, 87 checks clean) shows worse incumbents
    outside the OFF spread on the d5_32x32 pair (s0: OFF -3.35..-3.48, ON
    -1.21..-2.81) and a root-bound stall on the wide nets (d5_64x64: 0-6 nodes
    in 120 s, OFF 18-713). It stays OFF there, opt-in via ``=1``, until the
    primal loss is understood (unexplained; the class panel's controls put
    most single-run differences down to HiGHS search sensitivity, but not
    this one).

    ``relu_partition``, its own class panel (``--strategies relu_partition``,
    36 checks clean): certified 5 = 5, faster on 3 but 2x slower on d5_32x32
    s0 (27.6 -> 55.0 s, 10,709 -> 19,292 nodes); at the limit the dual bound
    is tighter on 3 of 5 but looser on 2 (d5_64x64 -51.8 -> -61.0, d10_50x50
    -133.6 -> -167.1). Not harmless, so OFF there too, opt-in via ``=1``.
    (It was first graduated ON by inheritance, unmeasured; #2323 review.)"""

    # --- Defined-variable detection v2 (array elements + affine outputs) -------
    defined_vars: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_DEFINED_VARS", default=True)
    )
    """Detect functionally dependent variables per array element, and give each
    affine defining equality one output (``DISCOPT_DEFINED_VARS``, default ON
    since 2026-11-22, ``=0`` restores the legacy detector; search-changing: it
    reorders spatial branching and switches per-node OBBT on for the models it
    marks, never a bound or relaxation change).

    The legacy detector (``_relax/dependent_vars.find_functionally_dependent_names``)
    considers only size-1 variables, so a model with array intermediates gets no
    per-node OBBT and no deprioritisation (D1), and it reads an affine row over an
    indexed reference ``x[0]`` as nonlinear (D2), so the same model marks different
    variables depending on whether its inputs are scalars or array elements.
    Measured on tanh surrogates embedded with ``discopt.ml`` full_space
    (``docs/dev/nn-module-plan.md`` §6, E3 defect 1): the array build timed out at
    300 s where the per-neuron build certified 2; 16 in 24-31 s, and with the
    detector's marks reproduced on the array build its node counts matched the
    per-neuron build exactly (19 / 117 / 165).

    Graduated on its §5 panels (2026-11-22, deterministic, interleaved, fresh
    subprocess per solve). Corpus, 74 in-repo MINLPLib instances at 30 s: 0
    problems, 128 incumbent feasibility checks, certified 55 -> 56 (the gain,
    ``cvxnonsep_nsig30``, is a 30 s edge flip: identical at 60 s), 70 instances
    identical, the 3 that change all improve (``haverly`` 69 -> 35 nodes,
    ``ex8_5_3`` 143 -> 137, ``nvs05`` bound 4.32 -> 5.07 against 5.47), wall
    748.6 -> 747.1 s. Class, 12 tanh/sigmoid/softplus full_space nets at 120 s
    (``surrogate_entry/defined_vars_nn_panel.py``): 54 checks clean, certified
    6 -> 11, nodes over the 6 both certify 12,078 -> 352, wall 948 -> 380 s."""

    # --- #671 LP iterative refinement (RHS-regularized dual + rigorous NS) ------
    lp_iterative_refinement: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_LP_ITERATIVE_REFINEMENT", default=False)
    )
    """When a node LP breaks down numerically (the hda-class ill-conditioned
    McCormick relaxations whose near-singular bases the float64 simplex cannot
    certify), recover a *tight* dual bound by re-solving a few RHS-regularized
    neighbours ``[A|I] z = b + tau`` in the **in-house** simplex and keeping the
    tightest Neumaier–Shcherbina safe bound the recovered duals imply
    (``DISCOPT_LP_ITERATIVE_REFINEMENT``, default OFF — issue #671). A small
    ``tau`` perturbs the RHS just enough for the simplex to certify the
    well-conditioned neighbour and hand back a good multiplier; the NS bound is
    then evaluated against the **original** ``b`` (never ``b+tau``), so it is a
    valid lower bound for *any* recovered dual — clamping/regularization can only
    tighten it, never lift it above the optimum. The reported bound is the **max**
    over the sweep and candidate A's drifted-dual bound (#662), so it is never
    looser than the candidate-A floor it supersedes and never unsound. Fires only
    on the numerical-failure path (root / failure-triggered), never the hot
    per-node engine, and uses **no external solver** (the #517 HiGHS rescue is not
    resurrected). On hda this moves the root dual bound from candidate A's
    −1.80e10 to ≈ −6.47e4 (the true root McCormick value). See
    ``docs/dev/issue-671-gsw-iterative-refinement-2026-07-18.md`` and the
    `crates/discopt-core/src/lp/simplex/refine.rs` kernel."""

    # --- #671 float64-intractable-row filter (hda certification path) ----------
    relax_row_filter: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_RELAX_ROW_FILTER", default=True)
    )
    """**Failure-triggered**, **default ON** (#671 graduated 2026-07-18; opt out
    with ``DISCOPT_RELAX_ROW_FILTER=0``). When a node LP breaks down without a
    certified
    verdict (`numerical`, or a spurious `infeasible` with no Farkas proof — the
    hda-class ill-conditioned relaxations), drop the rows whose coefficients
    float64 cannot resolve at the feasibility tolerance (nonzero coefficient
    magnitudes spanning > 1e6 orders, or outside ``[1e-8, 1e8]``) and re-solve once
    (``DISCOPT_RELAX_ROW_FILTER``, default ON — issue #671). Fires in
    ``mccormick_lp._solve_at_node_impl`` after the primary solve; **not** at build
    time. **Sound by construction**: removing relaxation rows yields a superset
    feasible region — a valid (weaker) outer approximation; the bound can only
    loosen, never falsify.

    Failure-triggered (not always-on) *because* the in-repo differential panel
    showed an always-on build-time filter drops rows carrying genuine tightness on
    already-solving instances — 10/66 regressions, including **nvs09 losing its
    `optimal` certificate** (see the panel in
    ``discopt_benchmarks/results/issue671/rowfilter_diff_panel.py``). Firing only
    on a failed solve makes the flag **byte-identical on every already-solving
    node** (the un-filtered solve is `optimal`/Farkas-`infeasible` there), while
    still recovering hda: its root LP false-fails, the filter drops the 130
    float64-intractable rows (raw spread 2.837e26, κ≈1e14; measured to carry ZERO
    root tightness), and the in-house simplex then solves cleanly with the tight
    NS-certified bound — no τ-sweep, no factorization hardening, no external
    solver.

    **Graduated default-ON** (§5, 2026-07-18): the graduation panel over the
    66-instance in-repo corpus + hda is cert-clean — every already-solving
    instance is byte-identical (the filter is inert there: ``rows_dropped == 0``,
    proven directly rather than via the noisy, non-deterministic ``node_count``
    proxy) — and net-positive (hda ``−1.80e10 → −64473.44``, sound ≤ opt). Sound
    SOFT losses (looser *partial* bounds when the filter fires on both-arms-
    timeout ill-conditioned instances, e.g. bchoco07/08) are acceptable per the
    §5 net-positive rule; a scoped interval-fallback max-combine on filtered nodes
    is the recorded follow-up tightening. Opt out with
    ``DISCOPT_RELAX_ROW_FILTER=0`` (the legacy no-filter path is intact). See
    ``docs/dev/hda-certification-rowfilter-entry-2026-07-18.md`` and
    ``docs/dev/issue-671-resolution-plan-2026-07-18.md``."""

    relax_row_filter_loose_bound: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_RELAX_ROW_FILTER_LOOSE_BOUND", default=True)
    )
    """Also run the #671 row-filtered re-solve when a node LP is ``optimal`` but its
    certified bound sits far below the vertex objective, and keep the tighter of
    the two certified bounds (``DISCOPT_RELAX_ROW_FILTER_LOOSE_BOUND``, default ON;
    ``=0`` restores failure-only triggering). Requires ``relax_row_filter``.

    #1229: the ``dual_slack_basis`` free-column fix lets the warm simplex converge
    on hda's root LP instead of hitting its iteration limit, so the failure trigger
    above no longer fires. The vertex is primal feasible at −64675.25, but the
    Neumaier–Shcherbina bound read off its duals is −5.71e6 (a 200-node solve:
    −64509.8 → −1.40e10). The filtered LP certifies −64675.2492, the value main
    recorded. **Sound:** dropping rows gives a superset LP, so its certified bound
    is a valid lower bound, and ``max`` of two valid bounds is valid. Inert unless
    the node's matrix has a float64-intractable row, so already-solving nodes see
    one extra ``if``. See ``docs/dev/lp-milp-highs-routing-plan.md`` §12."""

    # --- #309 sharp NS safe-bound margin ---------------------------------------
    ns_sharp_margin: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_NS_SHARP_MARGIN", default=True)
    )
    """Replace the flat ``1e-9``-relative Neumaier–Shcherbina evaluation margin
    with a rigorous forward-error bound computed from the actual data (Higham
    dot-product gammas + interval corners on sign-uncertain reduced costs)
    (``DISCOPT_NS_SHARP_MARGIN``, default ON; ``=0`` restores the flat margin).
    Graduated default-ON 2026-07-16 on the owner's direction after the
    66-instance differential panel passed (incorrect_count=0, no certification
    regression; docs/dev/integer-ratio-partition-2026-07-16.md §5b). On
    magnitude ~1e5 decompositions (gear4 piece LPs) the flat margin costs
    2.9e-4 of every certified LP bound; the sharp margin costs ~1e-6. The sharp
    path also *abstains* when a sign-uncertain reduced cost sits next to an
    unbounded box side (the legacy path silently contributes 0 there — a latent
    soundness gap the sharp path closes), so it can return ``None`` where the
    legacy path returned a value — never the reverse."""

    # --- RLT (reformulation-linearization) families ---------------------------
    rlt: bool = field(default_factory=lambda: _env_flag("DISCOPT_RLT", default=False))
    """Legacy whole-relaxation RLT toggle (``DISCOPT_RLT``). The ``rlt=`` argument
    to :meth:`Model.solve` is the primary control; this OR-s in alongside it."""

    rlt_quad: bool = field(default_factory=lambda: _env_flag("DISCOPT_RLT_QUAD", default=True))
    """Quadratic RLT row generation (``DISCOPT_RLT_QUAD``, default on)."""

    rlt_sparse_auto: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_RLT_SPARSE_AUTO", default=False)
    )
    """Structure-aware widening of the RLT auto-engage gate for **sparse-bilinear**
    models (``DISCOPT_RLT_SPARSE_AUTO``, default **off**; issue #727).

    The default RLT auto policy gates build-time level-1 RLT and the per-node RLT
    cut family on a raw *variable count* (``_AUTO_RLT_LEVEL1_MAX_VARS`` /
    ``_AUTO_CUTS_MAX_VARS`` in ``solver.py``). That is a poor cost proxy: RLT's cost
    is driven by the number of lifted product columns / rows, not the variable count.
    A pooling / bilinear-flow network has a *sparse* bilinear structure — the number
    of product terms grows ~linearly with the variable count — so its RLT relaxation
    stays small and solvable well past the raw-count cap, while a *dense* QCQP grows
    its products quadratically and is correctly excluded.

    When on, the auto gate additionally admits a model whose product-term count is
    within ``rlt_sparse_max_terms`` AND whose variable count is within
    ``rlt_sparse_max_vars`` — the sparse-bilinear envelope. RLT is always sound (a
    constraint×bound-factor product is non-negative at every feasible point), so this
    only ever trades relaxation size for bound tightness, never correctness.
    Bound-changing → default-off pending the corpus-wide differential graduation panel
    (see ``docs/dev/performance-plan.md``)."""

    rlt_sparse_max_vars: int = field(
        default_factory=lambda: _env_int("DISCOPT_RLT_SPARSE_MAX_VARS", 200)
    )
    """Variable-count ceiling for the sparse-bilinear RLT widening
    (``DISCOPT_RLT_SPARSE_MAX_VARS``, default 200). Bounds the per-node re-solve cost
    of the enlarged relaxation when a model does not close at the root. Only consulted
    when ``rlt_sparse_auto`` is on."""

    rlt_sparse_max_terms: int = field(
        default_factory=lambda: _env_int("DISCOPT_RLT_SPARSE_MAX_TERMS", 300)
    )
    """Product-term (lifted-column) budget for the sparse-bilinear RLT widening
    (``DISCOPT_RLT_SPARSE_MAX_TERMS``, default 300). Counts bilinear + trilinear +
    multilinear product terms; caps the RLT relaxation size directly, so a dense QCQP
    (products ~ n^2) is excluded while a sparse pooling network (products ~ n) is
    admitted. Only consulted when ``rlt_sparse_auto`` is on."""

    rlt_sparse_root_probe: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_RLT_SPARSE_ROOT_PROBE", default=True)
    )
    """Root-**productivity** gate on the sparse-bilinear RLT widening
    (``DISCOPT_RLT_SPARSE_ROOT_PROBE``, default **on** when ``rlt_sparse_auto`` is on;
    issue #727).

    Structure alone is *necessary but not sufficient*: a sparse-bilinear model is
    only worth the enlarged per-node relaxation if RLT actually **tightens the root
    bound**. RLT helps precisely when it closes / near-closes the root (a pooling
    network — RLT is paid once and the tree collapses); it is net-*negative* when the
    root stays open (a heat-exchanger network — the heavier node LP just starves
    branching and the incumbent search, with no bound gain). Measured root gain
    ``|b_rlt − b_noRLT| / (|b_noRLT| + 1)``: pooling ≈ 0.68, heatexch ≈ 1e-11 — ten
    orders of magnitude apart.

    When on, the widening additionally requires a bounded root probe to show a
    relative root-bound improvement ≥ ``rlt_sparse_min_root_gain``. The probe solves
    the root McCormick LP with and without RLT once at setup (cheap: the size ceiling
    keeps it small); on any probe failure the widening is *declined* (never regress the
    default). Set to off to recover the structure-only gate (for A/B)."""

    rlt_sparse_min_root_gain: float = field(
        default_factory=lambda: _env_float("DISCOPT_RLT_SPARSE_MIN_ROOT_GAIN", 1e-2)
    )
    """Minimum relative root-bound improvement for the productivity gate to engage the
    sparse RLT widening (``DISCOPT_RLT_SPARSE_MIN_ROOT_GAIN``, default 1e-2 = 1%). The
    RLT-inert vs RLT-productive populations are ~10 orders of magnitude apart
    (heatexch 1e-11 vs pooling 0.68), so the exact value is not sensitive; 1% requires
    a real, non-noise tightening. Only consulted when ``rlt_sparse_root_probe`` is on."""

    rlt_quad_max: int = field(default_factory=lambda: _env_int("DISCOPT_RLT_QUAD_MAX", 256))
    """Column cap for quadratic RLT (``DISCOPT_RLT_QUAD_MAX``, default 256)."""

    rlt_lineq: bool = field(default_factory=lambda: _env_flag("DISCOPT_RLT_LINEQ", default=True))
    """Build-time RLT products of *linear equality* constraints with the original
    variables (``DISCOPT_RLT_LINEQ``, default **on** since #1944's graduation
    panel; ``=0`` opts out).

    For a linear equality ``a'x + c == 0`` and a variable ``x_j``, the product
    ``(a'x + c) * x_j == 0`` linearizes over the lifted product columns to
    ``sum_i a_i X_ij + c x_j == 0`` — the Sherali–Adams level-1 constraint-factor
    row. It holds with equality at every feasible point, so it never cuts one.

    Unlike the bound-factor RLT families (``rlt``/``rlt_quad``), this row contains
    **no box data**: it is identical at every node, which is why it can be emitted
    once as a fixed row and carried into the native spatial kernel unchanged.

    Motivation (measured, QPLIB continuous nonconvex QPs, root LP bound vs the
    published optimum): the McCormick-only root bound is hopeless on this class,
    and *all* of the recoverable gap on the instances that respond comes from this
    equality family — the bound-factor rows added nothing on top of it:

    ==============  ===========  ================  ==========  ===========
    instance        McCormick    +linear-eq RLT    optimum     gap closed
    ==============  ===========  ================  ==========  ===========
    QPLIB_1157        -14.8046          -11.7716    -10.9482        78.6 %
    QPLIB_1493        -85.6492          -65.5915    -43.1604        47.2 %
    QPLIB_1143       -140.3576         -114.7060    -57.2467        30.9 %
    QPLIB_1423        -25.6777          -22.6093    -14.9675        28.6 %
    QPLIB_1507        -18.1057          -15.8070     -8.3014        23.4 %
    ==============  ===========  ================  ==========  ===========

    No bound crossed its published optimum on any instance in the probe.

    **On the native spatial kernel (#1944).** Until #1944 a model carrying these
    rows never reached the kernel. A row like ``X_{36,j} == 0`` (from ``x36 == 0``)
    has its support inside one product's operands, and the producer counted it as a
    fifth McCormick row and declined. The rows are now tagged
    (``UniformRelaxation.nonenvelope_rows``) and carried as fixed rows. Two
    measurements decide how to use them there:

    * **Use ``rlt_lineq_max = 0`` on the kernel.** Existing products give the same
      bound as lifting new ones. nous1's root LP is 0.0795 either way, but lifting
      grows the relaxation from 106 to 1,074 columns, and the kernel then manages 55
      nodes in 120 s instead of 16,231.
    * **The rows need a node LP that does not start cold.** The kernel's cold primal
      ends ``Numerical`` / ``IterLimit`` on these equality-rich relaxations, and an
      undecided node is bisected with no bound gain. On ``pooling_adhya2tp`` (30 s)
      undecided nodes go 6 -> 2,618 with this flag, and the instance loses its
      certificate. With ``DISCOPT_NATIVE_WARM_START=2`` or
      ``DISCOPT_LP_COLD_DUAL_START=1`` it is 0 and the instance certifies (433 nodes
      vs 387). The warm start graduated (mode 2 is the default, #1949).

    **Graduated (#1944)** together with ``rlt_ineq``, with ``rlt_lineq_max = 0``.
    ``distribute_affine_products`` was in the first bundle panel but stays opt-in
    (see its docstring). Panel: ``issue1944_rlt_panel.py --with-corpus`` on the
    warm-start ``main``, ON = lineq + ineq, OFF = both ``=0``. Population: 270
    instances (the in-repo corpus plus every nonconvex polynomial MINLPLib instance
    with at most 60 vars/cons and a proven optimum), 30 s, interleaved, every
    incumbent ``verify_point``-ed.

    * Cert-clean: 1,620 checks, 0 problems.
    * No certificate gained or lost.
    * Where both certify: nodes 66,530 -> 63,066, wall 558.8 -> 518.3 s.
    * hda's 30 s bound -64,510 -> -7,002 (optimum -5,964); nous1 0.41 -> 0.89.

    Retracted (#1983): this list also said "the Haverly pooling models close at the
    root", crediting these rows. They do not. On the in-repo Haverly models, every
    combination of ``DISCOPT_RLT_LINEQ``/``DISCOPT_RLT_INEQ`` (both on, both off)
    and ``DISCOPT_KERNEL_CUTOFF_OBBT`` gives the same result
    (``examples.example_pooling_haverly``: optimal at node 1;
    MINLPLib ``haverly``: optimal in 57 nodes, root bound -600). On the
    optimization book's Haverly instances (#1983) it is #1871's cutoff OBBT that
    closes them at the root: without it they take 3, 11 and 13 nodes, and turning
    both RLT flags off changes nothing.

    ``performance-plan.md`` section 83 has the record."""

    rlt_lineq_max: int = field(default_factory=lambda: _env_int("DISCOPT_RLT_LINEQ_MAX", 0))
    """New-column cap for linear-equality RLT (``DISCOPT_RLT_LINEQ_MAX``, default
    **0**: existing products only, the policy of SCIP's RLT separator). Products
    already registered by the base decomposition are free; only columns this pass
    has to lift itself count against the cap. The default was 4096 while the flag
    was off. #1944 measured lifting on the kernel route: the same root bound on
    nous1 (0.0795), but 1,074 columns instead of 106 and 55 nodes in 120 s
    instead of 16,231. A positive value restores lifting, which the QPLIB
    root-LP measurement above used."""

    rlt_ineq: bool = field(default_factory=lambda: _env_flag("DISCOPT_RLT_INEQ", default=True))
    """Bound-factor RLT rows for the linear inequalities in the native spatial
    kernel's relaxation, over products the build already lifted
    (``DISCOPT_RLT_INEQ``, default **on** since #1944's graduation panel, see
    ``rlt_lineq``; ``=0`` opts out).

    For ``g + a'x >= 0`` and a variable ``x_j`` in ``[l, u]`` whose product with
    every variable of the row is already a lifted column, adds the linearized
    ``(g + a'x)(x_j - l) >= 0`` and ``(g + a'x)(u - x_j) >= 0``
    (``_emit_linear_inequality_rlt``). No column is added. The rows carry the
    kernel's ROOT box, which keeps them valid at every node. They are not rebuilt
    per node.

    Measured on tln (SCIP 10 at ``limits/nodes = 1``): every RLT cut SCIP applies
    at tln4's root is in this family, and removing its RLT separator takes the
    root from 8.3 to 3.8. Only the kernel producer passes it; the Python tree's
    relaxation is unchanged.

    Measured on tln's unlifted kernel route (the integer-bilinear lift declined,
    120 s). Roots go from 3.02 / 4.03 / 5.37 to 7.66 / 9.66 / 14.69 on tln4/5/6.
    The certificates need ``DISCOPT_NATIVE_WARM_START=2`` too. With it, tln4/5/6
    certify in 0.9 / 2.2 / 36.3 s; the warm start alone gives 1.3 / 20.1 s and
    leaves tln6 open. Without the warm start, #1943's strong branching solves
    child LPs cold, and the cold primal leaves 4,943 of tln5's 11,869 nodes
    undecided, so the flag on its own is slower. tln reaches this route by
    default only if the lift is declined (``DISCOPT_IPX_CHEAP_FIRST``)."""

    distribute_affine_products: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS", default=False)
    )
    """Distribute a product of two affine forms over disjoint original variables into
    a sum of bilinear products before relaxing it (``DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS``,
    default **off**; ``=1`` opts in; #1944).

    **Why it is not the default.** It breaks #671's row-filter recovery on hda's
    raw-box root LP. ``MccormickLPRelaxer.solve_at_node`` at the declared box,
    lineq rows on: filter on/off certifies -7,063 / -7.0e8 without distribution and
    -5.6e8 / -5.4e6 with it. That is ``test_hda_root_bound_is_not_the_loose_safe_bound``.
    The real solve's root is unaffected (-7002.39 both ways after presolve), and
    the bundle panel with distribution in was cert-clean and net-positive. But the
    interaction is not understood, so the flag stays opt-in. What would change that:
    a root cause for the hda interaction and a fix, then the bundle panel re-run.

    Without it ``(c + a'x) * (d + b'y)`` is one product ``w = A*B`` whose McCormick
    envelope uses the interval of each whole form. Distributed, it becomes
    ``c d + c b'y + d a'x + sum_ij a_i b_j x_i y_j``, one McCormick envelope per pair.

    **Never looser.** Each pair envelope is the McCormick envelope of ``x_i y_j``,
    and McCormick is invariant under scaling a factor (an endpoint swap for a
    negative coefficient), so it is also the envelope of ``u_i v_j`` with
    ``u_i = a_i x_i``, ``v_j = b_j y_j``. Summing ``u_i v_j >= uL_i v_j + vL_j u_i -
    uL_i vL_j`` over ``i, j`` gives exactly ``A B >= AL B + BL A - AL BL`` with ``AL =
    sum uL_i``. The same holds for the other three inequalities, so every aggregated
    row is implied by the distributed ones. Disjoint supports are required. A
    variable in both forms would turn its pair into a square, and that argument
    does not cover the square's own envelope.

    **Usually strictly tighter, and much tighter when pairs are shared.** The
    distributed pairs are ordinary bilinear nodes, so hash-consing gives them the
    same lifted column as the same product written elsewhere in the model. On
    nous1 the objective's ``(c + a'x) * x0`` shares ``x2*x0`` and ``x3*x0`` with
    the constraints ``x24 = x2*x0`` and ``x25 = x3*x0``. Root LP at the presolved box
    (#1944): nous1 -0.847 -> -0.636, nous2 -0.830 -> -0.435.

    **Only where a pair is shared.** A product is distributed only if at least one
    of its pairs is already a product elsewhere in the model. Sharing is where the
    gain comes from; without it every pair is a new column. #1944 measured tanksize:
    38 new pairs, none shared. Its root moved 0.8382 -> 0.8419, but the kernel tree
    doubled (19,039 -> 37,709 nodes) and the instance lost its certificate in the
    panel. Over the panel population, every product distributed on an instance that
    gained had a shared pair.

    The pair count is capped by ``distribute_affine_products_max``. A product above
    the cap is left as one affine-form product, which is the flag-off behaviour."""

    distribute_affine_products_max: int = field(
        default_factory=lambda: _env_int("DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS_MAX", 64)
    )
    """Most bilinear pairs one distributed product may produce
    (``DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS_MAX``, default 64). Each pair can be a new
    lifted column with four McCormick rows."""

    multilinear_rlt_max: int = field(
        default_factory=lambda: _env_int("DISCOPT_MULTILINEAR_RLT_MAX", 4)
    )
    """Max arity for multilinear RLT lifting (``DISCOPT_MULTILINEAR_RLT_MAX``)."""

    multilinear_separate: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_MULTILINEAR_SEPARATE", default=True)
    )
    """Separate multilinear McCormick cuts (``DISCOPT_MULTILINEAR_SEPARATE``)."""

    trilinear_nested: bool = field(
        default_factory=lambda: os.environ.get("DISCOPT_TRILINEAR") == "nested"
    )
    """Force the legacy nested-bilinear trilinear path
    (``DISCOPT_TRILINEAR=nested``; equivalent to the default unless another
    trilinear selector is explicitly set)."""

    trilinear_meyer: bool = field(
        default_factory=lambda: os.environ.get("DISCOPT_TRILINEAR") == "meyer"
    )
    """Use the Meyer-Floudas/Rikun trilinear convex-hull envelope
    (``DISCOPT_TRILINEAR=meyer``, default off)."""

    trilinear_exact: bool = field(
        default_factory=lambda: os.environ.get("DISCOPT_TRILINEAR") == "exact"
    )
    """Use the best-of-three nested trilinear envelope
    (``DISCOPT_TRILINEAR=exact``, default off)."""

    trilinear_rlt: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_TRILINEAR_RLT", default=True)
    )
    """Trilinear RLT rows (``DISCOPT_TRILINEAR_RLT``, default on)."""

    integer_multilinear_reform: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_INTEGER_MULTILINEAR_REFORM", default=False)
    )
    """Flow-aware exact linearization of *integer-multilinear* products — products
    of >=3 variable factors where every factor but at most one is integer- or
    binary-valued (declared or implied), e.g. ``(c + k*x_cont)*x_i*x_j*x_ind`` with
    ``x_i,x_j`` integer flow factors and ``x_ind`` a 0/1 indicator
    (``DISCOPT_INTEGER_MULTILINEAR_REFORM``, default **off**; issue #707).

    Each integer factor is binary-expanded (``x = lo + sum 2^k e_k``) and the
    resulting product of binaries is lifted to its **exact** hull — an n-ary AND
    (``z <= e_i``, ``z >= sum e_i - (n-1)``, ``z`` binary) for the pure-integer
    monomials, plus one big-M product (``v = e*x_cont``) for the single continuous
    factor. The rewrite is a value-preserving algebraic identity; only the
    *relaxation* changes (the loose term-wise trilinear McCormick envelope over the
    continuous box is replaced by the per-integer-level exact envelope), so it is
    sound and can only tighten the dual bound. Unlike the pure-bilinear integer
    reform (which is adopted only when it yields a pure MILP), this pass is retained
    on the spatial branch-and-bound path when residual *continuous* nonlinearity
    remains — the tightening of the integer-multilinear terms is a strict gain there
    (ex1252: lifts the SOS1-selector-branch dual bound off its 5134 floor).

    Bound-changing (CLAUDE.md §5): default-off behind this flag until a corpus-wide
    differential panel graduates it."""

    # --- McCormick separation toggles -----------------------------------------
    square_separate: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_SQUARE_SEPARATE", default=True)
    )
    """Separate tightened square (``x**2``) cuts (``DISCOPT_SQUARE_SEPARATE``)."""

    edge_concave: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_EDGE_CONCAVE", default=True)
    )
    """Edge-concave aggregation cuts (``DISCOPT_EDGE_CONCAVE``, default on)."""

    # --- cost-aware PSD moment-cut gate (THRU-2a; G1.3 graduated default-ON) ----
    psd_cost_gate: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_PSD_COST_GATE", default=True)
    )
    """Adaptive cost-aware gate on the per-node PSD (moment) cut separation loop
    (``DISCOPT_PSD_COST_GATE``, default **ON** since G1.3; ``DISCOPT_PSD_COST_GATE=0``
    is the escape hatch). PSD separation dominates the QCQP root wall (~60% on
    nvs17/19/24 per THRU-1) while the certified bound is set by McCormick+RLT and
    reached by branching when PSD is absent, so unbudgeted PSD *starves the tree
    search*. When on, this bounds the wall each node's PSD loop may spend to
    :attr:`psd_cost_gate_budget` × that node's own base LP-solve wall, and abandons
    the loop early once a round's relative LP-bound improvement falls below
    :attr:`psd_cost_gate_tau` (diminishing returns). It gates ONLY the PSD
    (moment-cut) loop — the univariate-square separator was measured to over-reach
    onto non-QCQP instances (tspn05 optimal→feasible), so it is left untouched.
    Keys purely on observed per-node cost/bound-delta — never on instance
    name/shape (§0.2). SOUND by construction: dropping valid cuts can only loosen
    the relaxation, never cut a feasible point or cross the optimum.

    Graduated to default-ON (G1.3-redo, post-C-38) on gate evidence: the isolated
    held-out arm (N=40, seed 0, tl 25 s) verdicts eligible — 0 soundness
    violations, cert-neutral (bound-changing regime), regression 0 % — plus the
    bound-changing verification (differential dual bound a valid underestimator
    that never crosses =opt= on nvs17/ex5_3_3; feasible-point sample recovers the
    identical incumbent ON vs OFF). See
    ``docs/dev/flag-graduation-redo-2026-07-07.md``."""

    psd_cost_gate_budget: float = field(
        default_factory=lambda: _env_float("DISCOPT_PSD_COST_GATE_BUDGET", 1.0)
    )
    """PSD wall budget per node as a multiple of that node's base LP-solve wall
    (``DISCOPT_PSD_COST_GATE_BUDGET``, default 1.0). The PSD loop stops once its
    cumulative wall this node exceeds ``budget × base_solve_wall``. Only consulted
    when :attr:`psd_cost_gate` is on."""

    psd_cost_gate_tau: float = field(
        default_factory=lambda: _env_float("DISCOPT_PSD_COST_GATE_TAU", 1e-4)
    )
    """Relative diminishing-returns threshold for the PSD loop
    (``DISCOPT_PSD_COST_GATE_TAU``, default 1e-4). A round whose LP-bound
    improvement ``Δ ≤ tau × (1 + |lb_before|)`` abandons the remaining PSD rounds
    at that node. Only consulted when :attr:`psd_cost_gate` is on."""

    # NOTE (#581): the cost-aware univariate-square gate (``DISCOPT_SQUARE_COST_GATE``)
    # was DEPRECATED and removed. It was a default-OFF, bound-changing flag that
    # graduated-gated net-negative (PR #685: benefit 17% / regression 22% on the
    # held-out N=20 arm) — sound but not helpful, the DISCOPT_CUT_INHERIT outcome —
    # so per this issue's protocol it is removed rather than left in default-OFF
    # limbo. The per-node square-separation loop now runs unconditionally (its
    # pre-THRU-3 behaviour), which is byte-identical to the shipped default.

    # --- root-cut-pool inheritance (THRU-4, structure-gated default) -----------
    cut_inherit: Optional[bool] = field(
        default_factory=lambda: _env_cut_inherit("DISCOPT_CUT_INHERIT")
    )
    """Root-cut-pool inheritance for the per-node square/PSD separation loops —
    **tri-state, opt-in** (``DISCOPT_CUT_INHERIT``: unset / ``0`` ⇒ force-off = the
    shipped default; ``gated``/``auto`` ⇒ structure-gated opt-in; ``1`` ⇒
    force-on. Programmatically ``cut_inherit=None`` selects the structure gate.)

    THRU-3 measured that the two per-node point separators — the univariate-square
    tangent loop and the PSD (moment) loop — are the dominant per-node cost on the
    cut-firing quadratic class (nvs24: 73% + 12% of the solve wall), each
    re-deriving cuts via up to 8 full MILP re-solves at EVERY node. When active,
    the root separates the full cut chain ONCE (unchanged root behaviour), the
    accepted rows are stored in the root cut pool, and every node *inherits* the
    pool instead of re-running the square/PSD separation loops.

    **Structure gate (CUT-INHERIT-GRAD).** The activating predicate is *whether a
    non-empty root cut pool is separated at the root* — a cheap, general,
    root-time signal that keys on measured structure, never on instance
    name/shape (CLAUDE.md §2). When the model carries the square/PSD-liftable
    structure the pool populates and inheritance engages (measured broadly
    beneficial: nvs17/19/23/24 1.6–5.4×, kall_circles 1.8–2.6×, knp3-12 ~4–9×,
    dispatch 3.3×; nvs19 gains its certificate); when it does not, the pool is
    empty, nothing is inherited or skipped, and the solve is **byte-identical to
    the force-off path** (node_count + objective unchanged).

    **Why still opt-in (default force-off).** The CUT-INHERIT-GRAD entry experiment
    falsified THRU-4-graduate's "the 2–5× is specific to the dense integer-QP
    class, broad flip is throughput-neutral" (that 1.004× was a TL=30s /
    parallel-contention artifact; under clean serial measurement every pool-firing
    instance benefits, so the honest gate is *pool-fires ⇒ ON*). BUT the same
    validation surfaced a **flag-path false-optimal on the pure-integer / MINLP
    cold-path class**: nvs22 certifies 33.55 against the oracle optimum 6.0582 —
    an nvs06-class incumbent-search reroute that C-42 (#553) only partially fixed
    (its pool-drop-retry does not trigger when the pool solve *succeeds* but the
    pre-tree pump is rerouted). Per CLAUDE.md §1 a false certificate blocks any
    default-ON flip, so the flag stays OPT-IN until that bug is fixed. See
    ``docs/dev/cut-inherit-grad-2026-07-08.md``.

    SOUND (where it fires cleanly): the inherited square tangents
    (``s ≥ 2·x0·x − x0²``) and PSD eigencuts
    (``vᵀMv ≥ 0``) are valid at every feasible lifted point independent of the
    node box, and every other captured family is valid over the ROOT box, hence
    over every descendant sub-box; skipping per-node re-separation only *loosens*
    the node relaxation (never cuts a feasible point). See
    ``docs/dev/thru4-cut-inheritance-2026-07-07.md`` for the per-family validity
    classification and measurements."""

    # --- branch-and-bound / bound levers --------------------------------------
    # NOTE (#581): ``DISCOPT_ALPHABB_WITH_LP`` (force the alpha-BB bound alongside
    # the LP relaxation) and ``DISCOPT_LIFTED_FBBT`` (FBBT on lifted columns) were
    # DEPRECATED and removed. Both were default-OFF, bound-changing flags that
    # graduated-gated net-negative/flat (PR #685: alphabb_with_lp benefit 16% /
    # regression 16%, redundant when the LP relaxer supplies every node bound;
    # lifted_fbbt benefit 22% / regression 28%) — sound but not helpful. Removing
    # each default-OFF gated branch is byte-identical to the shipped default path.

    sparse_large_lp: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_SPARSE_LARGE_LP", default=False)
    )
    """Solve the per-node McCormick LP even when its lift exceeds the
    ``_MAX_RELAX_DENSE_CELLS`` dense-cell guard (``DISCOPT_SPARSE_LARGE_LP``, default
    off). The whole per-node path is now sparse — relaxation build (CSR), incremental
    patch (T11), simplex (CSC), exact-LP oracle (T8) — so the guard's "would force a
    multi-GB dense allocation" premise is obsolete: a huge lift (e.g. qap's 85756-row
    McCormick relaxation) solves in ~0.1 s at <1 GB. On this flag the guard becomes
    nonzero-based (``_MAX_INCREMENTAL_NNZ``) instead of dense-cell-based, so a large
    *sparse* lift earns its rigorous McCormick LP bound instead of being declined
    (no per-node relaxation at all when ``n_vars > 50``, where alpha-BB is
    ineligible). Sound: the LP bound is a valid lower bound and the B&B keeps the
    parent bound as a floor, so enabling it never loosens a node — only adds a bound.
    Default off pending a benchmark instance that measurably benefits (qap's
    indefinite-QP McCormick bound is ~0; see docs/dev/sparse-milp-plan.md T7/T12)."""

    root_lp_probe_tight: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_ROOT_LP_PROBE_TIGHT", default=True)
    )
    """Probe the spatial-path McCormick LP relaxer over the FBBT/OBBT-**tightened**
    root box rather than the raw declared model bounds when deciding whether to keep
    it for the whole search (``DISCOPT_ROOT_LP_PROBE_TIGHT``, **GRADUATED default-ON**
    #282 Workstream A; ``=0`` restores the legacy raw-box probe).

    The keep/discard "probe" solves the McCormick LP once at the root. Run over the
    *raw declared* bounds, a model whose continuous variables are declared ``[0, inf]``
    (the process-synthesis ``*hfsg`` family, issue #282; also ``casctanks``) makes that
    LP unbounded/None, so the rigorous relaxer is wrongly discarded (``_mc_mode =
    "none"``) and the whole spatial search falls back to a far looser
    alphaBB/interval/NLP root bound — even though the SAME relaxer yields a valid, much
    tighter bound on the tightened box the solver has already computed (measured:
    syn30hfsg root excess +955%→+571%, syn40hfsg +3041%→+2350%, syn15m02hfsg
    +124.7%→+118.1%). With the tightened box the relaxer is kept and every node gets
    the LP bound.

    SOUND by construction (CLAUDE.md §5): the probe only decides *whether* to keep the
    (rigorous outer-approximation) relaxer; every node still solves its own sub-box and
    the relaxer bound joins via ``max``, so it can only *tighten* a node bound — never
    cut a feasible point or cross the optimum. Bound-neutral (byte-identical) on every
    model whose ``_mc_mode`` the probe does not change (the convex nlp_bb half, and all
    bounded-box spatial models).

    GRADUATED default-ON on the CLAUDE.md §5 Regime-2 panel
    (``discopt_benchmarks/scripts/issue282_root_lp_probe_graduation_panel.py``; verdict
    JSON under ``discopt_benchmarks/results/issue282/``): flag ON vs OFF over the
    vendored 66-instance corpus + the 7-instance #282 panel. cert-clean — 0 flag-induced
    soundness regressions across 73 instances (no dual bound past ``=opt=``, no
    ``gap_certified True→False``, certified optima identical, incumbents differentially
    feasibility-verified: the flag introduces no infeasibility); net-positive — the
    affected spatial-McCormick set (``syn15m02hfsg``/``syn30hfsg``/``syn40hfsg`` +
    ``casctanks``, the out-of-family generality probe) tightens the root dual bound,
    everything else bound-neutral. A/B root values re-confirmed load-independent
    (``results/issue282/root_lp_probe_ab_reconfirm_*.json``)."""

    root_probe_seeds_fallback: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_ROOT_PROBE_SEEDS_FALLBACK", default=False)
    )
    """Let the root LP probe's already-proved bound count as "a bound in hand" for the
    #138 fallback's own checkpoint rules (``DISCOPT_ROOT_PROBE_SEEDS_FALLBACK``,
    default off; §5 bound-changing). Issue #930.

    ``_root_relaxation_lower_bound`` accumulates candidates in ``_have`` and consults
    it in two places that already exist: rule 1 of ``_fb_stop`` (never decline an
    optional tightening phase while NO valid bound is in hand) and the ``_sep_budget``
    clamp (once a bound has landed, the separated solve must fit in what is genuinely
    left of the grant). Both rules ask "do we already have a bound?" — and on the
    spatial path the answer is often *yes* before the fallback starts, because the
    root LP probe in ``solve_model`` proved one. ``_have`` just never learned it.

    This flag seeds ``_have`` with the probe bound when — and only when — it passes
    ``_admissible_probe_bound``'s exact box-equality gate, i.e. it is the identical
    quantity over the identical box. Measured on ``hda`` at a 10 s limit: the fallback
    re-ran ``solve_at_node`` over the same root box for 2.72 s and returned
    ``-64473.442402437024``, the same value to all 17 digits the probe had proved
    3 s earlier — pure duplicate work, and the whole of the fallback's 4.06 s against
    a 1.69 s grant.

    NOT bound-neutral, which is why it is flagged rather than unconditional. Seeding
    ``_have`` lets rule 2 decline the separated phase once the grant is spent, and the
    probe bound is not always as tight as that phase would prove: ``solve_at_node``
    relabels *unbounded*, *time_limit* and *numerical* outcomes as
    ``status="optimal"`` carrying a weak Neumaier-Shcherbina floor
    (``mccormick_lp.py`` lines 1624/1642/1654), so a starved probe can report a valid
    but much looser bound than a full separated solve would. ``status`` therefore
    cannot be used as evidence of convergence, and the trade — punctuality for
    possible bound quality — is exactly the one rule 2 already makes; this flag only
    widens what rule 2 counts as "in hand". Never unsound: every seeded value is a
    valid lower bound over the root box, and it reaches the caller through the same
    ``max``.

    Independent of #930's other half (re-admitting the probe bound as a ``max``
    candidate), which is unconditional because it can only *tighten* the reported
    bound and costs no wall time.

    **Panel verdict: stays OFF.** Sec.5 bar 1 PASSES, bar 2 does not clear the
    ``DISCOPT_CUT_INHERIT`` precedent (sound but not broadly helpful). Three-arm
    differential over the 17 non-closing in-repo instances at ``time_limit=8``,
    2 reps, arms interleaved per instance and marker-asserted on both trees
    (``discopt_benchmarks/scripts/issue930_root_probe_bound_panel.py``, raw
    results in ``discopt_benchmarks/results/issue930/``):

    * bar 1 cert-clean — over 22 flag ON/OFF bound pairs: 0 lost, 0 looser,
      0 tighter, 0 ``gap_certified True->False``, 0 bound past an ``=opt=``
      oracle or across its own incumbent (6 invariant + 11 oracle checks). The
      flag did not move a single dual bound. Five closing instances were
      node-identical and objective-identical across all three arms, confirming
      both halves are inert where neither code path is reached.
    * bar 2 net-positive — NOT met, and not merely unproven: paired wall
      ``on - off`` is **+0.048 s per run** (sd 0.369, n=34, total +1.62 s). The
      flag is fractionally *worse*, not better. The duplicate solve it removes
      is real (2.72 s on ``hda`` at a 10 s limit, above), but on this corpus the
      saving does not survive into wall time.

    RETRACTION (CLAUDE.md Sec.11). An earlier run of this same panel reported
    ``on - off`` = -0.230 s/run (sd 0.734, total -7.82 s), of which 2.89 s was
    attributed to ``contvar`` and 0.77 s to ``tls2``. That measurement is
    withdrawn on two counts. It was taken against a baseline on the #75
    JAX-removal branch rather than ``main``, so it did not measure the change
    being shipped; and the ``contvar`` component was an artifact — that
    instance's *baseline* is bimodal (11.23 s vs 8.53 s across two reps of the
    main-based panel), so the "saving" was baseline spread read as a flag
    effect. The verdict it supported (stays OFF) is unchanged and now rests on
    a stronger footing: the flag shows no benefit at all, rather than a
    benefit concentrated in 2 of 17 instances.

    What would settle it: a load-gated panel at several time limits over a corpus
    where the fallback duplicates the probe more often than it does here. Until
    then the duplicate solve is a known, measured, opt-in cost rather than a
    silent default change."""

    rlt1_root_bound: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_RLT1_ROOT_BOUND", default=False)
    )
    """Add an RLT level-1 lower bound at the root for constrained **binary** QPs
    (``DISCOPT_RLT1_ROOT_BOUND``, default off; §5 bound-changing).

    Term-wise McCormick envelopes on an indefinite ``x'Qx`` are trivially loose —
    every ``X_ij`` drops to its independent lower face, so the root LP bound is ~0
    and fathoms nothing (the qap phenomenon, issue #661). RLT-1 multiplies each
    linear **equality** ``a·x = beta`` of the model by each variable ``x_p`` to add
    the valid identities ``sum_k a_k X_{p,k} = beta x_p`` (binary diagonal
    ``X_pp = x_p``). These constraint-factor products couple the lifted variables
    across a whole constraint and tighten a constrained binary QP toward its
    Shor/SDP bound. Purely LP (no SDP solver); solved with the exact vertex simplex,
    and the surfaced value is the **Neumaier-Shcherbina safe dual bound** from that
    solve — rigorous at *any* conditioning (``<=`` the true LP min for any ``y>=0``
    by weak duality), not the raw vertex objective, which on the wide-coefficient
    RLT LP can drift above the true minimum (issue #145). It joins
    ``_root_relaxation_lower_bound``'s candidates via ``max`` — it can only *raise*
    the bound, never loosen it.

    Sound by construction: each added row is a product of valid model constraints,
    so the RLT LP minimum is a valid lower bound (``<=`` the true optimum) and never
    cuts a feasible point. Measured: qap root 0 -> ~352891 (vs true optimum 388214;
    HiGHS-ipm gauge) and small synthetic Koopmans-Beckmann QAPs 0 -> optimum via the
    exact oracle. **Default off** because the *rigorous* solve is affordable only up
    to small/medium ``n``: the exact vertex simplex is fast there (n<=6 QAP in <3 s)
    but explodes on qap's highly degenerate all-pairs RLT-1 LP (114k rows), and the
    POUNCE IPM — the only in-house alternative now that HiGHS is removed — does not
    converge on these LPs (measured: ~25 iters in 90 s on a 2778x666 RLT LP). It
    graduates once a fast *sparse* rigorous LP oracle exists at that scale (see
    docs/dev/sparse-milp-plan.md §RLT1)."""

    rlt1_max_pairs: int = field(default_factory=lambda: _env_int("DISCOPT_RLT1_MAX_PAIRS", 60_000))
    """Size guard for :attr:`rlt1_root_bound`: skip (sound no-op) when the all-pairs
    lift ``n(n-1)/2`` exceeds this (``DISCOPT_RLT1_MAX_PAIRS``, default 60000 —
    admits qap's 25200 pairs, blocks a runaway build on a much larger model)."""

    rlt1_lagrangian: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_RLT1_LAGRANGIAN", default=False)
    )
    """Compute the RLT-1 root bound by the **Lagrangian dual** of the coupling rows
    instead of the monolithic LP (``DISCOPT_RLT1_LAGRANGIAN``, default off; §5).

    Same rigorous RLT-1 bound as :attr:`rlt1_root_bound`, but reached without ever
    forming the degenerate all-pairs RLT-1 LP: the RLT product identities ``C z = 0``
    are dualized and ``g(mu) = min_{z in P_McC}(c + C^T mu)^T z`` is maximized by
    adaptive-target-level subgradient ascent, each step a cheap sparse McCormick
    solve made rigorous by the Neumaier-Shcherbina safe bound. ``g(mu) <= RLT-1 opt
    <= true opt`` for *every* ``mu`` (weak duality), so each iterate is a valid lower
    bound; it joins ``_root_relaxation_lower_bound`` via ``max``. This is the route
    that beats the exact simplex's ~10-20x-per-n wall at qap scale (the inner
    McCormick LP stays ~0.1 s while the monolithic solve is >25 min). Measured on
    synthetic QAPs: reaches 100 % of the monolithic RLT-1 bound, target-free, sound.
    **Default off** pending the qap-scale entry experiment on the real instance with
    the sparse inner oracle (see docs/dev/rlt-lagrangian-plan.md §3)."""

    rlt1_lagrangian_max_iter: int = field(
        default_factory=lambda: _env_int("DISCOPT_RLT1_LAGRANGIAN_MAX_ITER", 300)
    )
    """Subgradient iteration budget for :attr:`rlt1_lagrangian`
    (``DISCOPT_RLT1_LAGRANGIAN_MAX_ITER``, default 300). More iterations tighten the
    bound toward the RLT-1 optimum; each iterate is already a valid lower bound, so
    an early stop is sound (just looser)."""

    shor_sdp_root_bound: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_SHOR_SDP_ROOT_BOUND", default=False)
    )
    """Add a **strong-Shor SDP** lower bound at the root for constrained all-binary
    QPs (``DISCOPT_SHOR_SDP_ROOT_BOUND``, default off; root-only, §5 bound-changing).

    The global moment-matrix PSD constraint ``M = [[1, x'],[x, X]] >= 0`` that no
    local (<=6-var) moment cut can enforce, *plus* the lifted-equality RLT rows,
    the McCormick box on ``X``, and the gangster rows (the *plain* Shor SDP is
    falsified on this class — unbounded on qap; see
    ``docs/dev/issue-661-qap-sdp-entry-experiment-2026-07-17.md``). Solved with the
    first-order conic solver SCS (optional dependency ``discopt[sdp]``; missing
    solver -> sound no-op), and the surfaced value is the **safe dual bound**
    recomputed from the returned multipliers (``shor_sdp_safe_dual_bound`` — the
    SDP analogue of the Neumaier-Shcherbina safe LP bound: valid for *any*
    multipliers by weak duality plus an eigenvalue-shift on the dual slack matrix,
    so solver convergence affects only tightness, never soundness), never the
    solver's approximate objective. Joins ``_root_relaxation_lower_bound``'s
    candidates via ``max`` — it can only raise the bound. Measured (entry
    experiment): qap root ~0 (McCormick) -> 377098 = 97.1 % of the optimum 388214
    (RLT-1 LP gauge 352891, published dual 149106) at ~86 s; exact on brute-forced
    synthetic Koopmans-Beckmann QAPs. **Default off**: an ~86 s root cost is a
    deliberate opt-in, and graduation needs the §5 corpus-wide differential panel."""

    shor_sdp_max_dim: int = field(default_factory=lambda: _env_int("DISCOPT_SHOR_SDP_MAX_DIM", 400))
    """Size guard for :attr:`shor_sdp_root_bound`: skip (sound no-op) when the
    moment-matrix dimension ``n + 1`` exceeds this (``DISCOPT_SHOR_SDP_MAX_DIM``,
    default 400 — admits qap's 226, blocks a runaway SDP on a much larger model)."""

    shor_sdp_time_limit: float = field(
        default_factory=lambda: _env_float("DISCOPT_SHOR_SDP_TIME_LIMIT", 120.0)
    )
    """Wall-clock budget in seconds for the SCS solve behind
    :attr:`shor_sdp_root_bound` (``DISCOPT_SHOR_SDP_TIME_LIMIT``, default 120 —
    covers qap's ~86 s root solve). An early stop is sound: the safe dual bound is
    valid at any iterate, just looser."""

    node_bound_mode: str = field(
        default_factory=lambda: os.environ.get("DISCOPT_NODE_BOUND_MODE", "lp")
    )
    """Per-node dual bound: ``"lp"`` (default, lifted-McCormick LP) or ``"milp"``
    (legacy nested integer MILP node solve) — ``DISCOPT_NODE_BOUND_MODE``."""

    relax_space: str = field(
        default_factory=lambda: os.environ.get("DISCOPT_RELAX_SPACE", "lifted")
    )
    """Per-node relaxation *space* for the McCormick dual bound
    (``DISCOPT_RELAX_SPACE``, MAiNGO-parity plan §2 P2.3). Values:

    - ``"lifted"`` (**default**, byte-identical to pre-P2.3): today's lifted
      McCormick LP with auxiliary columns (``MccormickLPRelaxer.solve_at_node``).
    - ``"auto"``: currently an alias for ``"lifted"`` — no structural policy has
      graduated yet (P2.4). Preserves today's behavior exactly.
    - ``"reduced"``: MAiNGO-style **reduced-space** McCormick — a Kelley
      cutting-plane bound over the *original* variables only (no lifted columns),
      computed by ``reduced_mccormick_lp_bound``. The evaluator is built once per
      solve; if the model is outside the sound MCBox scope
      (``UnsupportedRelaxation`` at build time) the whole solve falls back to the
      lifted path (logged once, never an error). Per-node, an ``"unsupported"`` /
      ``"unbounded"`` status yields no reduced bound for that node (lifted-only);
      ``"infeasible"`` fathoms the node; ``"optimal"`` is a **valid** node dual
      lower bound and is combined soundly (max with any lifted bound).
    - ``"hybrid"``: reserved for P2.5 (Najman-style MC↔AVM per-term lift); raises
      ``NotImplementedError`` until then rather than silently degrading.

    CORRECTNESS-CRITICAL: the reduced-space bound certifies the node dual bound.
    A ``"reduced"`` bound is only ever used where its status is ``"optimal"``
    (valid LB) or ``"infeasible"`` (empty relaxed set → fathom); it can only
    *raise* a node bound up to (never above) the true box optimum, never cut a
    feasible point."""

    node_nlp_stride: int = field(default_factory=lambda: _env_int("DISCOPT_NODE_NLP_STRIDE", 4))
    """Solve the node NLP every k-th node (``DISCOPT_NODE_NLP_STRIDE``, default 4)."""

    phase2_dbbt: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_PHASE2_DBBT", default=False)
    )
    """Per-node cheap reduced-cost DBBT + cutoff-FBBT (Phase 2, issue #764).

    ``DISCOPT_PHASE2_DBBT`` (**default OFF**, bound-changing / Regime-2). After each
    spatial node LP solve, run ``reduce_node`` — free duality-based bound tightening
    from the node LP's reduced costs (``d_j > 0 ⇒ x_j ≤ l_j + gap/d_j``,
    ``gap = cutoff − safe_bound ≥ 0``, integer endpoints rounded inward) plus
    cutoff-FBBT — and feed the tightened box to the children via ``set_node_bounds``.
    This is BARON's signature move: cheap reduction from information the node LP
    already produced (no extra LP solves), the intended replacement for the
    exhaustive ~2n-LP per-node OBBT on the loose-root / big-tree class.

    Distinct from the retired ``DISCOPT_NODE_REDUCE`` (removed #581): that flag ran
    the same reduction but the reduced costs it needed were produced ONLY on the
    incremental/warm LP path, so on the non-composite-lift class (``tanksize`` etc.,
    which takes the cold path) it silently no-op'd — the #685 net-negative verdict.
    #764 step 1 added cold-path marginals, so DBBT now actually fires there; this
    flag re-introduces the sound consumer on top of that prerequisite. Ships OFF
    until the graduation panel (cert-clean + net-positive), and until the step-3
    OBBT-coupling entry experiment shows total-wall-to-close improves without
    regressing the #685 set."""

    adaptive_nlp: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_ADAPTIVE_NLP", default=True)
    )
    """Adaptive back-off for the *strided in-tree node NLP*
    (``DISCOPT_ADAPTIVE_NLP``, **default ON** since G2 — flag-graduation
    convention: ``=0`` restores today's fixed ``node_nlp_stride``).

    TX1 (``docs/dev/tenx-plan.md`` §3). The strided node-NLP is a **pure primal
    heuristic** — it fires ONLY where the McCormick LP relaxer supplies the node
    dual bound and the model is nonconvex (``_gate_node_nlp`` in ``solve_model``);
    there its objective is never a bound (the LP is), so throttling it can only
    change *incumbent arrival*, never the certificate. TX0 measured this bucket as
    idle waste on integer-heavy nonconvex models (nvs09: 14.3 s skippable, identical
    proof/bound). Fixed stride 4 keeps re-solving it long after the incumbent has
    stopped improving.

    When ON, the *effective* stride starts at ``node_nlp_stride`` and doubles
    (capped) after each batch whose strided node-NLP fired but did **not** improve
    the incumbent, resetting to the base stride the moment it does. Convex nodes and
    the no-LP-relaxer path (where the NLP objective IS the bound) are never touched
    — the gate that admits this back-off is exactly the existing heuristic-only
    envelope. Sound (heuristic-policy regime, CLAUDE.md §5): every injected point is
    still sub-NLP/constraint-verified and ``inject_incumbent`` enforces strict
    improvement, so the dual bound and gap certification are byte-identical to the
    fixed-stride run; only *which* nodes get a primal probe changes."""

    continuous_multistart: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_CONTINUOUS_MULTISTART", default=True)
    )
    """Stratified continuous multistart at the root for pure-continuous
    nonconvex models (``DISCOPT_CONTINUOUS_MULTISTART``, default ON; issue #188).

    The primal-heuristic suite is integer-centric: on a model with no integer
    variables, pump/ILS/diving/RINS/RENS all no-op, the root multistart NLP is
    skipped on the McCormick-LP spatial path, and the strided node NLP
    warm-starts from the parent point — zero basin diversification end to end.
    Measured on the kall_congruentcircles_c51 class (#188): the default path
    parks at the 1.5371 two-row local packing forever, while 32 stratified
    starts (~2.8 s, ~90 ms/solve) reach the 1.0730 global basin on every seed
    tried; the 4 deterministic anchors and the LP-vertex-seeded solves never do.

    When ON, ``solve_model`` runs ``primal_heuristics.continuous_multistart``
    once at the end of the root iteration on the spatial McCormick-LP path for
    nonconvex models with no integer variables: ``min(64, max(32, 2·n))``
    stratified starts, deadline-gated between starts and per-solve capped, seed
    fixed for determinism. Sound (heuristic-policy regime, CLAUDE.md §5): a
    primal finder only — every point is constraint-re-verified and
    ``inject_incumbent`` enforces strict improvement; the dual bound and
    certificate math are untouched. Set ``DISCOPT_CONTINUOUS_MULTISTART=0`` to
    restore the prior behavior."""

    ils_solve_cap: int = field(default_factory=lambda: _env_int("DISCOPT_ILS_SOLVE_CAP", 2))
    """Sub-NLP solve cap for the ``integer_local_search`` objective-descent
    (``DISCOPT_ILS_SOLVE_CAP``, **default 2 = ON** since ILS-DEFAULT, #530-followup).

    ``integer_local_search._objective_improve`` runs a first-improvement coordinate
    descent over ``int_idx × {±1,±2}``, each move a full continuous-repair sub-NLP,
    re-sweeping until its wall deadline. VOLUME-1 (#530) measured its incumbent hit
    rate at **0 %** on every ILS-firing panel instance (the incumbent is already
    found by the root multistart's first start) — the descent issues *hundreds* of
    no-op sub-NLPs. This caps a single descent to ``ils_solve_cap × max(1, n_int)``
    sub-NLP solves (a full first-improvement sweep or two — where any real gain
    lands), keyed on the integer dimension, never an instance name (§0.2).

    Default 2, broad-validated on a held-out integer MINLPLib sample
    (``docs/dev/ils-default-validation-2026-07-06.md``): 0 lost incumbents, 0
    soundness violations, geomean speedup on the ILS-firing subset. Set
    ``DISCOPT_ILS_SOLVE_CAP=0`` (or ``ils_solve_cap=0``) to restore the old
    UNCAPPED behavior — the debugging escape hatch, not a dead flag. Sound: capping
    this descent only ever *weakens* the incumbent it might find (every point is
    sub-NLP-verified and re-verified by ``inject_incumbent``); it never touches the
    dual bound or the certificate (heuristic-policy regime, CLAUDE.md §5)."""

    ils_eval_budget: int = field(
        default_factory=lambda: _env_int("DISCOPT_ILS_EVAL_BUDGET", _ILS_EVAL_BUDGET_DEFAULT)
    )
    """Evaluation cap for the root ``integer_local_search``
    (``DISCOPT_ILS_EVAL_BUDGET``, **default ON**; issue #912).

    The root integer local search used to bound its own extent with a wall clock
    (``time_budget=min(5.0, 0.15 * time_limit)``). Its descent routinely never
    converges, so *how far it gets* — and therefore the incumbent it hands the
    tree — was a function of machine speed: #912 measured ``gear2`` closing in 3
    nodes at a 5 s budget and 91 nodes at 3 s, with the default sitting exactly
    on that cliff, and reproduced the flip by scaling the process clock. A
    search whose result depends on how fast the box is cannot sit on the
    certificate path, and it silently invalidates every "node counts unchanged"
    verdict this repo relies on (CLAUDE.md §5, bound-neutral regime).

    The search now counts *operations* instead (:mod:`discopt._work_budget`) and
    stops at the same point on every machine. This field caps the cheap kind:
    constraint/objective evaluations, 0.7-2.7 us each as measured. The solve
    deadline is still passed down as a backstop so ``time_limit`` is honoured;
    it decides *when to stop*, never *how much work to do*.

    Set this **and** ``ils_solve_budget`` to 0 to restore the legacy wall-clock
    gate — the debugging escape hatch, not a dead flag. Sound either way: ILS is
    a pure incumbent finder (every point is sub-NLP-verified and re-verified by
    ``inject_incumbent``), so changing its extent can only change *which*
    feasible point it finds, never the dual bound or the certificate."""

    ils_solve_budget: int = field(
        default_factory=lambda: _env_int("DISCOPT_ILS_SOLVE_BUDGET", _ILS_SOLVE_BUDGET_DEFAULT)
    )
    """Sub-NLP-solve cap for the root ``integer_local_search``
    (``DISCOPT_ILS_SOLVE_BUDGET``, **default ON**; issue #912).

    The companion to :attr:`ils_eval_budget`, capping the expensive kind:
    continuous-repair NLP solves, 1.9-104 ms each as measured. Whichever cap is
    reached first ends the search.

    They are separate on purpose, and the separation is a measurement, not a
    preference. Converting both to one currency at their geomean cost ratio
    (12 364) was tried first and produced a real regression: ``nvs09``'s
    evaluation-dominated search was starved (5 -> 29 nodes) at a budget that
    already gave the solve-dominated ``syn05hfsg`` three times its legacy wall
    time. The ratio varies 27x across the corpus, so one number cannot price
    both. Full data in ``docs/dev/work-budget-calibration-2026-08-01.md``.

    Distinct from :attr:`ils_solve_cap`, which limits sub-NLPs *per objective
    descent* keyed on the integer dimension; this one bounds the whole call."""

    gdp_bound_pretransform: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_GDP_BOUND_PRETRANSFORM", default=True)
    )
    """Apply ``gdp.bound_pretransformation`` inside the big-M and mbigm lowerings
    (``DISCOPT_GDP_BOUND_PRETRANSFORM``, default **ON** -- graduated by the §5 panel
    below; opt out with ``DISCOPT_GDP_BOUND_PRETRANSFORM=0``, which keeps the legacy
    lowering; #1775 G2.4, bound-changing on the ``"big-m"`` / ``"mbigm"`` routes).

    A disjunct row bounding one variable becomes part of ``sum_k L_k y_k <= x <=
    sum_k U_k y_k`` on the lowering's own selectors (exact under SELECT_ONE)
    instead of a big-M row. The transformation itself is also user-selectable
    (``transformations.apply_to("gdp.bound_pretransformation", m)``).

    §5 panel (#1917; ``issue1917_gdp_flag_panel.py``, the 24-instance ``gdp_parity``
    panel under big-M and mbigm, 3 interleaved reps, 120 s; data in
    ``docs/dev/data/1917-flag-panel/``): fires on 32 of 48 lowerings. Cert-clean (0
    incorrect, 0 bound crossings, 0 solved lost). Net-positive: syngas under mbigm
    0/3 -> 3/3 solved, and the wall falls on 15 of the 16 cells solved in both
    arms (modprodnet big-M 8.2 -> 8.3 s is the exception; e.g. med_term_purchasing
    big-M 4.6 -> 3.2 s, small_batch 2.3 -> 1.8 s); SGM over the 32 cells 36.15 ->
    35.39 s. Nodes rise on spectralog (411 -> 651), nonconvex_hen (3 -> 5) and
    med_term_purchasing under mbigm (57 -> 95), at a lower wall in each. Audit row
    in ``docs/dev/flag-retirement-audit.md``."""

    mbigm_lp_components: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_MBIGM_LP_COMPONENTS", default=True)
    )
    """Solve each mbigm LP big-M over only the connected components of the LP
    relaxation that the row's body touches (``DISCOPT_MBIGM_LP_COMPONENTS``, default
    **ON** since its #1917 §5 panel; ``=0`` restores the full-LP path; bound-changing
    on the ``"mbigm"`` route).

    Two columns are connected when a linear row of the model holds both. Dropping
    the rows of components the body does not touch is a relaxation, so the sub-LP
    optimum is never tighter than the full one and the M stays sound. On a
    separable polytope the two optima are equal in exact arithmetic, but the
    simplex takes a different path, so the float M can differ in its last bits.
    It can also be smaller than OFF's M where the full LP fails and OFF falls
    back to the interval M (below). That is why this is a flag. When the touched
    components hold every column, the full LP is solved unchanged.

    Measured (#1917, GDPlib, ``gdp.mbigm`` lowering wall, load 11-21): ``biofuel``
    has 5927 components (largest 144 columns / 34 rows, against 36804 / 5576) and
    lowers in 146 s ON against 3814 s OFF, all 7416 M's bitwise equal; ``kaibel`` 40.8 -> 6.3 s with
    every M bitwise equal; ``stranded_gas`` is one component (99.6 % of columns),
    116 s OFF, 119 s ON. Per-row M differential over all 24 ``gdp_parity``
    instances: no M is larger ON, and every M is bitwise equal on 23 of them (3
    lower no LP row). On ``batch_processing``
    36 of 450 M's are smaller ON. There the in-house simplex returns ``numerical``
    on 448 of 450 full LPs, so OFF uses the interval M; each of the 48 OPTIMAL
    sub-LPs equals the HiGHS full-LP optimum (worst relative 3e-16).

    Graduated (2026-11-03) by the §5 panel pre-registered in
    ``docs/dev/data/1917-flag-panel/DISCOPT_MBIGM_LP_COMPONENTS.prereg.md``: 24
    instances, 6796 sub-LPs re-solved by the soundness audit with 0 violations;
    M's ON vs OFF 7481 equal, 40 smaller, 0 larger; solved 15/15 both arms in both
    reps, 0 incumbents lost; node geomean ON/OFF 1.00; SGM solve wall ON/OFF 0.918
    and 0.911 in the two reps; lowering faster on ``biofuel`` and ``kaibel`` in
    both reps, slower on none.
    Audit row in ``docs/dev/flag-retirement-audit.md``."""

    obbt_ns_strict: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_OBBT_NS_STRICT", default=False)
    )
    """Tighten OBBT/DBBT only to the rigorous Neumaier-Shcherbina bound
    (``DISCOPT_OBBT_NS_STRICT``, default **OFF**; bound-changing on every route that
    runs Python OBBT/DBBT; #1917).

    Today ``run_obbt`` and ``run_obbt_on_relaxation`` replace the LP vertex
    objective ``raw`` by the safe bound ``g`` only when ``raw > g + 1e-6 * (1 +
    |raw|)`` (``_OBBT_NS_GUARD``), and keep ``raw`` when ``g`` is unavailable; DBBT
    sizes its gap from the raw ``z_lp``. A vertex up to ~1e-6 above the true LP
    minimum is therefore accepted as a bound. Measured on the (retired) lifted hull
    of GDPlib ``constrained_layout_clay0203``: a min probe returned raw 1.56e-7
    against g = -1.35e-7, the 1e-6 guard accepted it, the bound cut the optimum,
    and the solve certified 41709.77 for an optimum of 41573.26. ON: OBBT tightens to
    ``min(raw, g)`` and never tightens when ``g`` is ``None``; DBBT sizes the gap
    from the NS-safe ``z_lp`` and reduced costs recomputed from the same dual ``y``
    (the ``node_reduce._dbbt_from_reduced_costs`` contract), and abstains when no
    safe ``z`` exists. Audit row in ``docs/dev/flag-retirement-audit.md``.

    OFF still takes ``min(raw, g)`` on a relaxation past ``_OBBT_COND_LIMIT``
    (``require_ns``, #2088): OBBT runs there only because ``g`` is rigorous, so the
    1e-6 guard does not apply. The flag governs well-conditioned LPs only."""

    hull_conic_quadratic: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_HULL_CONIC_QUADRATIC", default=True)
    )
    """Hull a separable convex quadratic row as a second-order cone
    (``DISCOPT_HULL_CONIC_QUADRATIC``, default **ON** -- graduated by the §5 panel
    below; ``=0`` restores the eps-perspective for every row; bound-changing on the
    ``"hull"`` route).

    Without it every nonlinear disjunct row gets the eps-perspective
    ``yhat * g(v / yhat) - eps * g(0) * (1 - y) <= 0``. For ``g = sum_i q_i (x_i -
    a_i)^2 - R`` (``q_i > 0``, ``R >= 0``: a ball or axis-aligned ellipsoid) the
    flag emits the smoothed cone ``sqrt(S + delta^2) <= sqrt(R + delta^2) y +
    delta (1 - y)``, ``S = sum_i q_i (v_i - a_i y)^2``, instead: no eps division,
    exact at every integer point, a relaxation of the perspective between them
    (``_conic_hull_body`` has the algebra), and certified convex by the convexity
    detector, so a hull of convex disjuncts keeps the convex route. A child's
    cone row in a nested hull is passed up unchanged: it contains the exact nested
    hull of its leaf and is exact at every integer point.

    Entry measurement (flat three-circle disjunction, 5 objectives x 3 interleaved
    reps, all optimal and equal to big-M): 76.8 s per rep with today's hull ->
    0.54 s smoothed (11.3 s with the unsmoothed cone), certified convex at the
    root, 1 node; big-M 0.1 s.

    §5 panel (#1917; ``issue1917_gdp_flag_panel.py``, the 24-instance
    ``gdp_parity`` panel under hull, 3 interleaved reps, 120 s; data in
    ``docs/dev/data/1917-flag-panel/``): fires on 2 lowerings
    (``constrained_layout_clay0203``, ``syngas``), identical on 21. Cert-clean (0
    incorrect, 0 bound crossings, 0 solved lost); clay0203 53.4 -> 12.3 s, 301 -> 111
    nodes, syngas unsolved in both; SGM 80.8 -> 43.8 s.

    Graduation panel (2026-11-01, ``issue1917_conic_panel.py``, rule pre-registered
    in its header; data ``DISCOPT_HULL_CONIC_QUADRATIC.wide-lowload.jsonl``): 29
    fired instances (18 seeded ``convex_gdp_generator`` clay/cover/route GDPs and
    11 Pyomo ``examples/gdp`` models), hull, 3 interleaved reps at 120 s,
    load-gated (load1 4.5-8.0), references from SCIP on Pyomo ``gdp.bigm``. ON
    arm: 0 incorrect, 0 bound crossings, 0 certifications lost, every incumbent
    verified in the Pyomo GDP. Certified 19 -> 25 of 29; SGM wall 39.22 -> 17.36 s
    (ratio 0.443); SGM nodes 68.4 -> 36.7. The only incorrect rows are the OFF
    arm's: clay0303 certified 28351.42 against the optimum 26669.11 (#2088), which
    ON certifies correctly. Audit row in ``docs/dev/flag-retirement-audit.md``."""

    hull_lift_nonconvex: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_HULL_LIFT_NONCONVEX", default=False)
    )
    """Hull a nonconvex NON-polynomial disjunct row by the eps-free lifted perspective
    (``DISCOPT_HULL_LIFT_NONCONVEX``, #2614; bound-changing on the ``"hull"`` route).

    ``hull_exact_perspective`` takes nonconvex polynomial rows; a non-polynomial one
    (``exp(0.3 x0 x1) <= 4.38``) keeps the eps-perspective, whose reciprocal
    ``1 / ((1 - eps) y + eps)`` is fixed at ``1e8`` (its square ``1e16``) when the
    disjunct is off. On the spatial kernel those columns keep infeasible node LPs from
    certifying, so such regions stay undecided at their parent's bound. With this on,
    such a row gets ``y g(t) <sense> y rhs`` with ``v = y t`` and ``t`` in the
    disjunct's own box (``_lifted_nonconvex_hull_row``): exact at ``y`` in ``{0, 1}``,
    no eps. A row the detector proves convex keeps the eps-perspective (lifting convex
    ``exp`` rows is what lost GDPlib ``eight_process`` its certificates under the
    retired ``DISCOPT_HULL_LIFTED_PERSPECTIVE``).

    **Default OFF, why** (graduated and reverted 2026-12-18 on review of #2633).
    Section 5 panel 2 (104 items: #1858 battery seeds and the Pyomo GDP examples)
    and its GDPlib arm were cert-clean and helpful (188 -> 203 of 208 and 2 -> 4 of
    18 certified, 0 lost; GDPlib ``syngas`` certified). Review found a shape those
    panels lacked: two lifted disjuncts competing over the same region (``x, z in
    [-2, 3]``, ``exp(0.4 x z) <= 1.1`` v ``cos(x + z) >= 0.6`` v a linear disjunct,
    ``min x + z``) certifies in 13 nodes with the eps-perspective and times out at
    30 s (about 500k nodes, gap about 5e-3) lifted. The bound stays valid, so it is
    bar 2 (harmful), not bar 1. Adding the two linear McCormick rows of ``v = y t``
    did not move that bound (falsified: the kernel's propagation of ``t`` is not
    the cause). What would change it: the cause of that stall found and fixed, then
    a corpus-wide flag ON vs OFF panel. Row in ``docs/dev/flag-retirement-audit.md``."""

    hull_homogenize_convex: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_HULL_HOMOGENIZE_CONVEX", default=True)
    )
    """Give a convex polynomial disjunct row the homogenized perspective too, when the
    hull lowering is not certified convex (``DISCOPT_HULL_HOMOGENIZE_CONVEX``, #2614;
    bound-changing on the ``"hull"`` route; default ON since its 2026-12-19 panel, ``=0``
    restores the eps-perspective for these rows).

    ``hull_exact_perspective`` homogenizes nonconvex polynomial rows only; a convex
    one the cone does not take (``x0^2 + x2^2 - 1.43 x1 <= 1.04``: ``x1`` has no
    square) keeps the eps-perspective ``yhat g(v / yhat)``, whose ``v / yhat`` reaches
    ``ub / eps``. That is the row's convex hull and can keep an all-convex lowering on
    the convex route. A lowering with any row or objective not certified convex goes
    to the spatial kernel whatever is done with its convex rows, and there the
    eps-perspective's McCormick rows carry coefficients near ``1e16`` (the #1858
    seed-41 model: node LPs the dual simplex leaves undecided, 50,623 refused exact
    Farkas checks in 743 nodes). With this on, a hull lowering that gave a convex polynomial row the
    eps-perspective and is not certified convex as a whole (``_lowered_convex``: a
    nonlinear row or the objective unproven) is redone with those rows homogenized
    (``_homogenized_hull_row``). A lowering certified convex is kept as it is.

    **Default ON since 2026-12-19 (#2614).** It was held OFF after review of #2633
    because, without ``hull_lift_nonconvex``, it lost #1858 seed 114 (a non-polynomial
    ``exp`` row's eps-perspective left node LPs undecided). That loss no longer
    reproduces: on the 2026-12-19 panel (every corpus item where it fires: 78 battery
    seeds and GDPlib ``hda``; 60 s, OFF/ON interleaved, 2 reps, big-M reference,
    every incumbent verified on the declared model) it was cert-clean (316 hull
    solves, 0 wrong optima, 0 bounds past the reference) and certified 142 -> 154 of
    158 with 0 lost; wall SGM 6.06 -> 3.02 s, 43 items faster and 2 slower (both
    still certified). ``hull_lift_nonconvex`` stays OFF. Row in
    ``docs/dev/flag-retirement-audit.md``."""

    hull_exact_perspective: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_HULL_EXACT_PERSPECTIVE", default=True)
    )
    """Hull a nonconvex polynomial disjunct row by the homogenized perspective
    (``DISCOPT_HULL_EXACT_PERSPECTIVE``, default **ON** -- graduated 2026-11-05 by the
    section 5 panel, performance-plan section 116; ``=0`` opts out and restores the
    eps-perspective lowering byte for byte; bound-changing on the ``"hull"`` route;
    #2142).

    For ``g(x) = sum_m c_m prod x_i <sense> rhs`` of degree ``d`` the hull emits
    ``sum_m c_m prod v_i * y^(d - |m|) <sense> rhs * y^d`` instead of the
    eps-perspective ``yhat g(v / yhat) - eps g(0) (1 - y)``: no division, no eps,
    exact at ``y in {0, 1}``, a relaxation of the disjunction between them
    (``_relax/gdp_reformulate.py`` ``_homogenized_hull_row``). A row the convexity
    detector proves convex keeps the eps-perspective / cone (its exact convex hull);
    a non-polynomial row (exp, log, division, fractional power, Parameter) is
    unchanged. Entry (GDPlib cstr, deterministic, ``PYTHONHASHSEED=0``): the lifted
    spec's largest bound 1e27 -> 1e3, 10k-node bound 0.094 -> 1.611
    (``docs/dev/data/2142-exact-hull/proposal.md`` section 5; SCIP certifies the
    lowered model in 7,470 nodes, section 0a). Audit row in
    ``docs/dev/flag-retirement-audit.md``.

    Section 115 kept it OFF on a misreading: hda's root bound 121140.98 -> 118678.93
    was recorded as "looser", but hda MAXIMIZES, so that is a tighter upper bound
    (the pure McCormick LP at the declared box gives the same pair,
    ``docs/dev/data/2142-hda-root/``). Re-run panel (section 116): see the plan doc for
    the numbers; cert-clean and net-positive."""

    gdp_enumerate_cutoff: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_GDP_ENUMERATE_CUTOFF", default=True)
    )
    """Bound each enumerated configuration against the incumbent
    (``DISCOPT_GDP_ENUMERATE_CUTOFF``, default **ON** -- graduated by the §5 panel
    below; opt out with ``DISCOPT_GDP_ENUMERATE_CUTOFF=0``; bound-changing on
    ``gdp_method="enumerate"``; #1917 G4.2).

    Once there is an incumbent ``UB``, each configuration's global subproblem gets
    the row ``f <= c``, ``c = UB - delta`` (``delta`` half the allowed gap at
    ``UB``). A configuration that cannot beat ``c`` ends on a certified
    infeasibility proof, often found by FBBT on that row alone, instead of a full
    certification, and contributes ``c`` to the LB. Every other bound obtained
    under the cutoff is recorded as ``min(bound, c)``. That is valid whether the
    configuration's minimum is below ``c`` (the row removes no minimizer) or above
    it (then ``c`` itself is below the minimum). The reported LB is looser, up to
    ``delta`` below ``UB``, but still within the gap tolerance.

    Entry measurement (7 Pyomo GDPopt models, main ``4517c7b``, one interleaved
    OFF/ON run each, load ~1, every run certified in both arms):
    strip_packing_concrete 74.9 -> 24.1 s (4090 of 4095 configurations closed by
    the cutoff), eight_process 14.3 -> 5.5 s, eight_process_logical 18.6 -> 9.3 s,
    nonconvex_hen 1.2 -> 0.9 s, constrained_layout_clay0203 127.8 -> 131.7 s,
    ex_633_trespalacios 1.2 -> 2.7 s.

    §5 panel (#1917; ``issue1917_gdp_flag_panel.py``, all 24 ``gdp_parity``
    instances under enumerate, 3 interleaved reps, 120 s; data in
    ``docs/dev/data/1917-flag-panel/``): cert-clean (0 incorrect, 0 bound crossings,
    0 solved lost; 9 instances certified in both arms); strip_packing 34.7 -> 12.8 s,
    eight_process 5.5 -> 2.2 s, eight_process_logical 6.5 -> 3.5 s, ex_633 0.6 ->
    1.0 s, clay0203 45.5 -> 47.7 s; SGM over the 18 cells that ran 30.40 -> 28.02 s.
    **State: graduated, default ON**."""

    gdp_sumover: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_GDP_SUMOVER", default=True)
    )
    """Teach the GDP/relaxation expression walkers the indexed-summation node
    ``SumOverExpression`` (``dm.sum(f(i) for i in S)``)
    (``DISCOPT_GDP_SUMOVER``, default **ON** -- graduated by the §5 panel below;
    opt out with ``DISCOPT_GDP_SUMOVER=0``, which restores the pre-#1154 walkers
    byte for byte. #1154).

    ``SumOverExpression`` holds its already-expanded term list in ``.terms``. Six
    walkers in :mod:`discopt._relax.gdp_reformulate` had no case for it, so a
    disjunct body built with ``dm.sum`` was under-reported as having no variables
    (``_collect_variables``), non-linear (``_is_linear``), unbounded
    (``_bound_expression``) and un-evaluable at the origin (``_body_at_zero``).
    On ``main`` that costs three loud refusals: ``auto``/``big-m`` cannot bound
    the body, ``hull`` cannot form ``g(0)``.

    With the flag ON the six walkers treat ``Σ[t1, …, tn]`` **exactly** as the
    left-folded chain ``t1 + … + tn`` — the desugaring the modeling layer could
    equally have produced — so nothing about the reformulation's mathematics is
    new; only the node type is newly recognised. The invariant is machine-checked
    per walker in ``python/tests/test_1154_gdp_sumover_hull.py``.

    **Graduated default-ON** (§5, 2026-09-04) on a panel that meets both bars;
    full tables in ``docs/dev/issue-1154-gdp-sumover-panel-2026-09-04.md``.

    *Cert-clean.* The flag is **structurally inert** on the ``.nl`` corpus -- the
    node is created only by the Python modeling API's ``dm.sum`` and the ``.nl``
    reader never emits one, measured at 0 occurrences in 33 376 DAG nodes over all
    66 vendored instances -- and the A/B differential is byte-identical on 63/66,
    the other 3 reproducing their whole difference *within a single arm* (a
    role-1 ``time_limit`` truncation artifact, #1116). Scored against the oracle:
    52 instances, 0 bound violations, 0 primal violations. On the class where the
    mechanism fires (108 generated GDP models x 3 routes x 2 arms = 648 solves,
    every incumbent feasibility-verified in numpy against the original
    disjunction): **0 invalid bounds**.

    *Net-positive.* Three loud refusals on the issue's repro become three
    certified optima at the true ``-30.0``. ``auto`` and ``big-m`` are
    bit-identical between a ``Σ[...]`` body and the equivalent folded chain on all
    108 cases; on ``hull`` with a nonlinear body the ``Σ`` form certifies
    **46/54** against the chain's **29/54**, sd **0.00** over 3 interleaved reps
    on a quiet machine. 731 GDP/OA/Benders/GBD/MPEC tests give identical results
    in both arms.

    Note the ordering that PR #1150 got wrong: widening ``_is_linear`` **alone**
    made hull emit the disjunct body globally with its selector coefficient
    collapsed to zero (``all_vars`` was empty, so no disaggregated variables were
    created) and return a dual bound of −3.0 on a model whose true minimum is
    −30.0. The walkers must move together; the independent-walker cross-check in
    ``_reformulate_disjunction_hull`` now refuses loudly rather than emit that row."""

    disjunctive_config_bound: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_DISJUNCTIVE_CONFIG_BOUND", default=False)
    )
    """Root disjunctive configuration bound for the gated-configuration class
    (``DISCOPT_DISJUNCTIVE_CONFIG_BOUND``, default **OFF**; #732 Stage 2).

    When the integer-multilinear reform (#707) applies, enumerate the reform's
    configuration-indicator patterns at the root, bound each configuration box by
    FBBT -> OBBT -> LP with best-first unit-peeling on the configuration count
    variables, and floor every optimal node bound at the min over configuration
    leaves — a valid bound by partition (anytime-valid: unprocessed leaves
    inherit the caller's existing root bound). Measured (ex1252, plan doc Stage
    2): the standalone root pass certifies 37945 at a 48-leaf budget (tree at
    400 nodes: 16304) and 63080 at 120 leaves once the Stage-4 spatial bisection
    engages (through the ~48k plateau — the #721 acceptance bar); end-to-end
    the reported global dual goes 0.0 -> 42725 (240 s solve) and 0.0 -> 74915
    (600 s solve, deadline-governed leaf budget). Default-OFF pending the
    CLAUDE.md §5 corpus differential panel."""

    obj_branch_priority: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_OBJ_BRANCH_PRIORITY", default=True)
    )
    """Prioritize branching on objective-defining variables
    (``DISCOPT_OBJ_BRANCH_PRIORITY``, default ON).

    Graduated per T2.6 with 3 consecutive green held-out verdicts (composed
    with the density LU route): BR-3 #602 (verdict 1), FLAG-GRAD #612
    (verdict 2), and the P0 SPATIAL-CERT re-run
    (``docs/dev/p0-spatial-cert-2026-07-10.md``, verdict 3 — incorrect 0,
    oracle-cross 0, cert-loss 0; both-certified nodes 1092 -> 1054). Set
    ``DISCOPT_OBJ_BRANCH_PRIORITY=0`` to restore the old default."""

    sos1_selector_branch: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_SOS1_SELECTOR_BRANCH", default=False)
    )
    """Spatially branch continuous SOS1 selectors before drilling aux-binaries
    (``DISCOPT_SOS1_SELECTOR_BRANCH``, default OFF; issue #196).

    A continuous one-of-N selector ``s`` (member of a selection row ``Σ s_i = 1``,
    upper-coupled to a 0/1 indicator by ``s ≤ y``, and in a nonlinear product term)
    that stays spread across a multi-line box keeps the McCormick bound of the
    gated products pinned near 0. When on, :func:`_sos1_selector_vars` detects such
    selectors and the Rust tree branches one spatially (box-midpoint) with
    precedence, concentrating the selection so a single product is forced positive
    (ex1252: an ambiguous box's bound 12658 → ~67–83k once a selector is pinned).

    Branch-ORDER metadata only (never a bound/feasibility input), so it cannot
    change a bound's validity — the midpoint split is a sound cover and its
    width-halving keeps the search complete. Default OFF pending a corpus
    differential panel (CLAUDE.md §5, ``incorrect_count = 0`` + net-positive)
    before any graduation."""

    lp_warmstart: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_LP_WARMSTART", default=True)
    )
    """Warm-start the node LP from the parent basis (``DISCOPT_LP_WARMSTART``)."""

    lp_row_logicals: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_LP_ROW_LOGICALS", default=False)
    )
    """Marshal every LP row with its own logical column, equalities included
    (``DISCOPT_LP_ROW_LOGICALS``); see :mod:`discopt._relax.std_form` for the
    layout and why the engine needs it.

    OFF reproduces the two pre-consolidation layouts exactly: the ``Model.solve``
    extractors give an equality row no column (so the basis is short of ``m``,
    which turns off the dual warm start, GMI separation and slack substitution),
    while ``milp_simplex._marshal_std_form`` splits each equality into two
    opposing ``<=`` rows to get the shape another way.

    Default OFF pending the graduation panel (CLAUDE.md §5). It is bound-CHANGING
    in effect: the columns it adds are fixed at zero, so the feasible set and
    every valid bound are unchanged, but restoring the warm start and the cut
    families changes which bounds the search actually proves, and with them the
    node counts.
    """

    lp_cold_dual_start: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_LP_COLD_DUAL_START", default=False)
    )
    """Start a COLD pure-LP solve from the sign-matched dual-feasible slack basis
    even with no deadline (``DISCOPT_LP_COLD_DUAL_START``).

    ``solve_lp_warm_std`` already builds that basis (``_dual_start_slack_basis``),
    but #928 engaged it only when the caller passed a finite ``time_limit``,
    because #928's *motivation* was an anytime bankable floor rather than speed.
    Since ``lp_warm_deadline`` is itself default-OFF, no deadline reaches the LP on
    the default path, so in practice **every** cold node LP takes the Rust cold
    PRIMAL loop — the loop whose own comment reads "a dense, degenerate
    lifted-McCormick LP can otherwise grind toward ``max_iter`` and run
    uninterruptibly for minutes" (``lp/simplex/primal.rs``).

    It does. Measured on the QPLIB relaxation LPs, one variable changed (the start
    basis) and **no deadline on either arm**, so both run to optimality and the LP
    optimum is a control (``scratchpad/qplib_run/coldstart_ab.py``):

    ==========  =====  ==================  =========================
    instance    RLT    dual-slack start    cold primal (pre-flag)
    ==========  =====  ==================  =========================
    QPLIB_1157  off    0.27 s              0.18 s
    QPLIB_1157  on     **6.17 s** optimal  **>150 s, iter-cap fail**
    QPLIB_1493  off    0.34 s              0.30 s
    QPLIB_1493  on     **2.91 s** optimal  **11.79 s, iter-cap fail**
    QPLIB_1507  off    0.19 s              0.38 s
    QPLIB_1507  on     0.56 s              0.88 s
    QPLIB_1143  off    0.88 s              1.63 s
    QPLIB_1143  on     5.17 s              14.59 s
    ==========  =====  ==================  =========================

    The dual start wins 6 of 8; both losses are under 0.1 s absolute. On 2 of 8 the
    cold primal does not merely run long, it **fails** — ``max_iter`` exhausted,
    ``None`` returned, which then cascades into the equilibrated retry and the
    ~170x-slower cold ``solve_milp``. Wherever both arms returned, the objectives
    agree to <=3e-12 (and to HiGHS likewise), so this is bound-neutral on those.

    Why the degeneracy: an equality row reaches the LP layer as two opposing
    ``<=`` rows, both tight at every feasible point. Relaxations rich in linear
    equalities (constraint-factor RLT above all — see ``rlt_lineq``) are therefore
    massively primal-degenerate, and the cold primal stalls where a dual simplex
    started dual-feasible does not. That is a property of the row structure, not of
    any instance.

    Default **off** pending the graduation panel. It is not provably bound-neutral:
    a different optimal basis can be returned on a degenerate LP, which can move
    downstream branching, and the iter-cap cases change status ``None`` -> optimal
    (a strict gain, but a change). Ineligible LPs — an open bound on the side the
    objective sign selects — keep the primal path exactly as before.
    """

    native_nlp_primal: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_NATIVE_NLP_PRIMAL", default=True)
    )
    """Run a local NLP inside the native spatial kernel's tree (#1522,
    ``DISCOPT_NATIVE_NLP_PRIMAL``).

    The kernel's only internal source of incumbents is an LP vertex at which every
    lifted term is McCormick-tight to ``mccormick_tol``; everything else depends on
    the one-shot NLP seed taken before the search. When the seed returns nothing and
    the optimum lies on a curved manifold, the tree cannot close. Measured on
    MINLPLib ``prob09`` with no seed: 100k nodes produced incumbents 2.3e-3 above an
    optimum of 0 that the root bound (``t >= 0`` from FBBT) had already proven, while
    the same kernel seeded with a local-NLP polish of its FIRST such incumbent
    certified at node 1.

    With this ON the kernel calls back into Python (``_native_kernel_primal_hook``)
    when it accepts a new incumbent and at nodes 1, 2, 4, 8, ...; the hook runs one
    KKT re-solve of the lift from the node's LP point and returns the point only if
    it verifies on the lift AND on the pre-reform model. Primal only: the reported
    bound is still the min of the closed regions' rigorous bounds. On a model with
    integer columns a scheduled call waits for an LP point integral on every
    integer column with an untried assignment (#1990, Rust
    ``DISCOPT_HOOK_INTEGRAL_POINTS``).

    **Default ON since #1990** (``=0`` opts out), graduated together with
    ``DISCOPT_KERNEL_MULTILINEAR_SPLIT`` (``docs/dev/performance-plan.md`` §97.1).
    Panel, 424 instances at 30 s: fired on 52, cert-clean, both-certify wall 1160.2
    -> 1152.5 s (genpooling_lee1 26.1 -> 21.5 s); nous1 is the measured cost, still
    certified in 3/3 reruns but 21 -> 28 s. With the split it certifies ex1252 and
    ex1252a, which neither flag does alone.
    """

    kernel_presolve: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_KERNEL_PRESOLVE", default=True)
    )
    """Column-eliminating, compacting presolve of the native spatial kernel's spec
    (``DISCOPT_KERNEL_PRESOLVE``, default **ON** since #2430, ``=0`` opts out;
    #2168, retired 2026-11-05, reopened and graduated by #2430).

    ``_relax/spatial_presolve.py``: the kernel's own root propagation fixes columns;
    a fixed factor turns a product into a linear equality (a fixed term input fixes
    its output); a doubleton equality ``x_p = +-x_q + b`` eliminates one column into
    the other everywhere (never with a scaled multiplier); and the dead and fixed
    columns are then removed from the
    index space, so the node LP no longer carries them. Iterated to closure.
    Univariate atoms are carried with their columns frozen; a spec with norm terms
    declines. The reduced spec goes to the MAIN kernel call only; every point it
    hands back is expanded to the original columns and verified on the model as
    before.

    Bound-changing in the §5 sense: the reduced problem is the same problem, but the
    node LPs differ, so the tree does. Measured on orth_d3m6's kernel spec (#2429
    head, 1,500 nodes, deterministic): columns 489 -> 165, fixed rows 707 -> 139,
    node-LP time 34.5 -> 15.6 s, the same bound. Its §5 panel (134 in-repo
    instances, 30 s) is cert-clean and not broadly harmful, with orth_d4m6_pl's bound
    0.095 -> 0.122. It was held OFF on st_e35 (47,348 ON vs 58,500-61,400 OFF at
    30 s). The cause was a kernel bug in both arms (a -1e-15 LP value at a sqrt /
    fractional-power domain edge read as an infinite gap), fixed by #2430; a row
    permutation then shows st_e35's 30 s bound spans 36k-65k either way, with the
    presolve's median higher. Graduation panel on the fixed build (134 instances,
    30 s): 0 problem instances, 114 -> 114 certified, SGM wall 0.993, every changed
    uncertified bound higher ON (st_e35 50,783 -> 60,957, orth_d4m6_pl 0.098 ->
    0.123). ``docs/dev/performance-plan.md`` section 127; audit row in
    ``docs/dev/flag-retirement-audit.md``.
    """

    kernel_sign_symmetry: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_KERNEL_SIGN_SYMMETRY", default=True)
    )
    """Break the sign-flip (reflection) symmetries of the native spatial kernel's spec
    (``DISCOPT_KERNEL_SIGN_SYMMETRY``, #2430). **Graduated (default ON, 2026-12-06);
    ``=0`` opts out** and restores the unbroken spec.

    ``_relax/spatial_symmetry.py`` finds the column sets whose negation maps the
    kernel spec onto itself with the objective unchanged (GF(2) detection, then an
    exact verification of every generator) and sets ``global_lo = 0`` on one private
    column per generator, which keeps the optimal value (the orbit argument is in the
    module docstring). MAIN kernel call only, after the kernel presolve.

    Bound-changing in the section 5 sense, and it removes feasible points by design
    (whole mirror images), so the cut-no-valid-point test is replaced by an orbit
    test. Entry experiment (performance-plan section 132): a scan of the 69 MINLPLib
    instances with a symmetric box finds verified generators on 12 of 61 kernel-routed
    ones (orth_d3m6, the knp kissing-number family, kall_ellipsoids, ex14_1_6,
    st_robot); at 30 s the knp bounds rise 17-24%, and orth_d3m6 reaches a positive
    bound in 3,000-4,000 nodes instead of 12,000-24,000. Section 5 panel (146
    instances, 30 s): cert-clean, 116 -> 116 certified, SGM wall 0.996; three reps on
    the 17 changed instances: every knp bound tighter in every rep (knp4-24 12.1-12.3
    -> 9.07), the rest within spread. Audit row in
    ``docs/dev/flag-retirement-audit.md``.
    """

    # --- determinism (#1116) --------------------------------------------------
    deterministic: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_DETERMINISTIC", default=False)
    )
    """Make the search a function of the *model* rather than of machine speed by
    rendering every **role-2** wall budget inert. ``DISCOPT_DETERMINISTIC``,
    default **OFF**; also reachable as ``Model.solve(deterministic=True)``.

    #912 draws the line this flag acts on. A clock that answers *"when do we
    stop?"* — the user's ``time_limit`` — is correct by definition (role 1). A
    clock that answers *"how much work do we do?"* — a sub-budget carved as a
    fraction of ``time_limit``, or a fixed number of seconds handed to a stage —
    makes the ANSWER a function of how fast the machine happens to be that
    minute. ``_work_budget.py`` calls that "a correctness-of-process bug, not a
    performance detail".

    #1116 measured the consequence. ``kriging_peaks-full200`` at ``max_nodes=1``,
    same process, same binary, no user time pressure, returned root dual bounds of
    −25371.8 / −28852.0 / −28072.6 — a 14 % swing — with the incumbent
    bit-identical. Neutralizing the wall budgets made the same solve reproduce
    exactly (``-1044.819…`` twice at ``max_nodes=1``, ``-754.478794470719`` twice
    at ``max_nodes=300``), and *tighter* than every wall-bounded run.

    When this is on, role-2 budgets become ``None``/``math.inf`` at the 27 sites
    that carve them (``solver._role2_budget`` / ``_role2_deadline`` /
    ``_role2_horizon``, plus the integer-ratio dive in ``_relax/mccormick_lp.py``)
    and each stage is bounded by the deterministic caps it already carries (round
    counts, iteration caps, the node budget). Expect a run to take longer:
    nothing truncates a stage early any more.

    A 28th site joined them with #1187, in a shape the first three helpers could
    not express: a slice handed to a *nested* :func:`~discopt.solver.solve_model`
    as its ``time_limit``, where neither ``None`` nor ``math.inf`` is a legal
    value. ``solver._role2_slice`` returns the caller's own ``time_limit`` there —
    elapsed-independent, and still finite, so the nested solve keeps a role-1
    bound. The gate was the NLP-BB root RENS budget, and it was measured returning
    three incumbents 25 % apart (55092.52 / 46785.55 / 41573.26) on
    ``clay0303hfsg`` at an *identical* 27 nodes with the dual bound agreeing to 12
    significant figures — this flag on, in one process, on one binary. As in
    #1116, routing it made the instance find a better incumbent (26669.11) than any
    wall-truncated repetition.

    Fixing that exposed a second gate the 25 % spread had been hiding, and it is
    the more instructive one: the GDP-config constructor's plan wave
    (``_relax/primal_heuristics.one_hot_config_subnlp``) *already carried* a
    deterministic bound — ``_WAVE_SOLVE_CAP = 48`` — but ``_gdp_config_deadline``'s
    15 s slice always expired first, so the cap was decorative and the extent was
    machine speed: 36 / 37 / 38 / 37 plans across four repetitions, and a different
    prefix of the plan order picks a different disjunct. Under the flag the wave is
    now bounded by its own cap, and the caller's deadline is left to the *dive*
    that follows it, which is what still bounds the stage overall. ``clay0303hfsg``
    then reproduces bit-exactly — node count, incumbent and dual bound — in 76 s
    against its 120 s limit.

    The lesson generalizes past this gate: a stage can carry a perfectly good
    deterministic cap and still be nondeterministic, because a wall budget upstream
    retires first. A cap that is never reached is not a bound.

    **What the flag does not cover, and why.** Two role-1 mechanisms are left
    alone on purpose, because neutralizing them would let preprocessing overrun
    the user's ``time_limit`` without bound — trading a reproducibility bug for a
    broken role-1 promise, which CLAUDE.md §1 does not permit:

    * the phase-entry gates (``_deadline_exhausted()`` / ``_remaining_budget() >
      x``), which decide whether an optional preprocessing phase *starts* at all;
    * the per-NLP ``max_wall_time`` caps (the POUNCE funnels' ``min(30.0,
      caller_limit)`` stall backstop, the multistart's 3 s per start) **when there
      is no role-1 deadline**. With one, #2120 replaces each cap with the role-1
      remainder (``subsolve_wall_seconds``) at the NLP backend boundary. A cap
      POUNCE times in Rust had been deciding the incumbent on a stalled CI runner,
      at 3 s against a 600 s ``time_limit``.

    So the guarantee is: **a solve reproduces when the role-1 budget never binds**
    — i.e. it terminates on work (``max_nodes``/gap) with real slack against
    ``time_limit``. A run cut short by ``time_limit``, or run on a machine slow
    enough that a phase-entry gate flips, is not reproducible and does not claim
    to be.

    That is not a footnote for a panel author, it is the panel's admission rule.
    **This flag cannot equalise work on a run that terminates on the wall clock,
    because the terminating condition IS the wall clock.** Measured on ``beuster``
    at ``time_limit=120`` with this flag on: two builds differing only in Python
    marshaling cost issued 3858 OBBT probe LPs against 942 — 4.1x the work — for
    the same 3 nodes and the same bound, both ending ``status=time_limit``. A gate
    that compares such rows is measuring the budget; #1180's sweep did, on 13 of
    66 rows, and manufactured a reproducible "0.516x regression" that re-measured
    as a 5x-more-nodes, 30 %-tighter-bound improvement. The benchmark harness now
    refuses those rows and reports them as unmeasured rather than passing them
    (``discopt_benchmarks/utils/cert_neutrality.wall_limited_rows``).

    The residual was measured not to bind on the reproduction instance: the 30 s
    POUNCE cap was live and real during the arm that reproduced bit-exactly, and
    the solve finished in ~7 min against the default 3600 s limit.
    """

    # --- budget saturation (#1153) --------------------------------------------
    budget_saturation: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_BUDGET_SATURATION", default=False)
    )
    """Stop role-2 sub-budgets from growing without bound in the caller's
    ``time_limit``. ``DISCOPT_BUDGET_SATURATION``, default **OFF** (bound-changing,
    CLAUDE.md §5).

    #1153 is the harm. On ``nvs19`` a 30 s budget reached ``-1098.2`` over 38 403
    nodes and a 60 s budget reached ``-1001.2`` over 7 619 — doubling the budget
    made the answer *worse* and explored **5x fewer nodes**. A user who doubles
    ``time_limit`` and gets a worse answer has no way to reason about the solver,
    and node throughput falling as the wall budget grows is measurable
    independently of whether that instance is ever solved.

    The mechanism is #1116's role-1/role-2 split read one step further. Role 1
    (*"when do we stop?"*) is the user's ``time_limit``. Role 2 (*"how much work
    does this stage do?"*) is a sub-budget carved as a fraction of it. Carving
    role 2 out of role 1 is fine as long as it **saturates**: a root stage whose
    grant keeps growing with the caller's budget goes on separating cuts that
    every subsequent node LP then carries, so the per-node cost rises with
    ``time_limit`` and the tree covered by the remaining budget shrinks.

    Under this flag each such sub-budget is capped at the value it would take at a
    :data:`ROLE2_SATURATION_S` (150 s) role-1 budget, so beyond
    that point every additional second the caller grants goes to the *search*.
    150 s is not a new number: it is the reference the root OBBT grant already
    carries (``min(max(0.1 * time_limit, 2.0), 15.0)``), and it is the loosest
    choice consistent with the ceilings the sibling root stages already have — the
    conservative direction for a default-path change. Below it nothing changes at
    all, which is why the flag is inert on short solves.

    Sound in every arm: each capped stage is optional *tightening* whose truncation
    only ever yields a weaker relaxation (fewer cuts, fewer OBBT rounds), never an
    invalid one, so no bound can rise above its true value and no certificate can
    be fabricated. The flag can only change *which* valid answer path is walked."""

    heuristic_entry_share: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_HEUR_ENTRY_SHARE", default=False)
    )
    """Require an optional root primal heuristic to fit a bounded SHARE of the
    remaining budget, not merely to fit inside it. ``DISCOPT_HEUR_ENTRY_SHARE``,
    default **OFF** (heuristic-policy, CLAUDE.md §5).

    The measured #1153 mechanism. ``heatexch_gen2``, three repetitions, zero
    spread: a 5 s budget explores **7** nodes and a 10 s budget explores **3**.
    The layer profile says where the extra five seconds went — ``root_time`` is
    3.5 s of 5.1 s at the small budget and *the entire* 10.1 s at the large one —
    and the NLP probe names the consumer: at 5 s the feasibility pump never
    starts, at 10 s it starts and its two sub-NLPs spend 6.4 s of the 10 s budget
    and return **no incumbent** (identical ``obj=None``, identical bound, in both
    arms). Doubling the budget bought one extra heuristic that consumed 64 % of it
    and produced nothing, and the tree paid for it.

    The entry gate is what admits that. It refuses a heuristic only when the time
    left cannot absorb *one whole* solve of the largest size seen so far — so a
    heuristic may consume up to 100 % of the remaining budget and still be
    admitted. Crossing that threshold therefore costs more than the budget
    increment that unlocked it, which is precisely a non-monotone step.

    The repository already applies the right doctrine one role over: an
    *improver*-role heuristic must fit a success-weighted, node-proportional
    contingent (``_improver_allowed``). The *finder* role is deliberately exempt,
    because securing a first incumbent takes priority — but priority should mean
    *runs first*, not *may consume everything*. This flag keeps the exemption and
    bounds it: a finder may start when its measured cost fits
    :data:`HEURISTIC_ENTRY_SHARE` of what is left. A large budget still admits it;
    a budget that would be eaten by it does not.

    **Scope.** The share is applied only where the caller passes ``finder=True``
    — the two feasibility-pump entries. ``_root_heur_nlp_entry_ok`` is the shared
    gate for thirteen root-heuristic entries, several of them improver-role
    (enumerate, ``integer_box_search``, node diving), and those already answer to
    their own contingent; dividing there unconditionally double-gated them.

    **Known structural limit, and why it cannot graduate as written.**
    ``_mean_heur_nlp_cost()`` returns its 2.0 s *default* until a heuristic NLP
    has actually been observed, so at the FIRST call this gate reduces to "is
    more than ``2.0 / share`` seconds left?" — on any model, independent of the
    pump's real cost, which was measured at 6.4 s. That first call is the whole
    effect on the 5-10 s rungs where #1153's harm lives, so the rule is acting on
    a 3x-wrong estimate exactly where it matters most.

    Sound: every gated call is a primal heuristic, so refusing one can change
    which incumbent is found and when, never the dual bound or the certificate
    (§0.3 heuristic-policy). ``DISCOPT_ROOT_BUDGET_GATE=0`` still disables the
    whole gate, flag or no flag."""

    # --- branch-and-reduce (cert:T2.3 / T2.4) ---------------------------------
    root_fixpoint: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_ROOT_FIXPOINT", default=True)
    )
    """Run the cutoff-aware root branch-and-reduce fixpoint (cert:T2.3) at the end
    of iteration 0: iterate {FBBT-with-cutoff, OBBT/DBBT-with-cutoff} to a fixpoint
    on the root box, refreshing the root cut pool + incremental engine base from the
    tightened box. ``DISCOPT_ROOT_FIXPOINT``, default **ON** (GRADUATED per #581
    under the one-successful-graduation-gate-run policy — CLAUDE.md §5). The
    graduation gate (`graduation_gate.py --flags root_fixpoint`, held-out N=20
    seed 0 + 41-instance cert panel) returned cert-clean (incorrect_count 0, 0
    cert violations, objective/optimal-status enforced) and net-positive
    (benefit 29% — crudeoil_pooling_ct1, ex5_3_3, powerflow0014r, qap, eg_all_s —
    with 0% regression). Set ``DISCOPT_ROOT_FIXPOINT=0`` to restore the old
    default OFF."""

    anytime_root_build: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_ANYTIME_ROOT_BUILD", default=False)
    )
    """Make the root-relaxation *fallback* build anytime/incremental so its dual
    bound accrues and the build can honor the grant (``DISCOPT_ANYTIME_ROOT_BUILD``,
    default **off**; §5 bound-changing; issue #694).

    #654 left a measured floor: on a class of large sparse network-design/QAP/graph
    -partition MINLPs (sonet\\*, qap, eg_all_s, super3t) the fallback's dual bound is
    produced by a single **uninterruptible** McCormick-LP *build* (sonet23v4: 16.8 s,
    not bounded by the solve's ``time_limit``), so ``solve(time_limit=2)`` still took
    24.5 s — truncate the build and you lose the bound (baron-gap-plan.md §8.1),
    don't and you blow the budget. This flag dissolves that fork: when on,
    ``_root_relaxation_lower_bound`` passes a ``build_deadline`` (its own grant) to
    the base ``build_milp_relaxation`` and the separated ``solve_at_node`` build, so
    the constraint-row loop **stops adding rows once the grant is spent** and the
    partial relaxation is solved for a valid (weaker) bound.

    Sound by construction: a relaxation with FEWER constraint rows is still a valid
    outer approximation, so its LP minimum is a valid lower bound — dropping rows can
    only *weaken*, never falsify (the "weaken but never falsify" property of
    baron-gap-plan.md §8, and the #694 entry experiment: a finite bound exists by
    8–45 % of build on every tested structure, because the objective is fully
    linearized before the constraint loop). It does NOT re-add the Rust LP native
    deadline (§8.2, TX2b): this truncates the Python relaxation *build*, never the LP
    *solve*. **Default off** pending the §5 corpus-wide differential panel (flag ON
    vs OFF; ``incorrect_count = 0``, no bound above its reference optimum, no
    certification regression, incumbents feasibility-verified) AND net-positive on
    the #654 class — with the must-not-regress bounds casctanks 5.698, super3t −1.0,
    sonet23v4 −53974.375 kept sound. Entry evidence:
    ``docs/dev/issue694-anytime-build-entry-2026-07-17.md``. NOTE: with the flag on
    the fallback bound becomes timing-dependent (an anytime algorithm), so it is not
    bit-reproducible run-to-run; the default (off) path is unaffected and stays
    deterministic."""

    root_build_deadline: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_ROOT_BUILD_DEADLINE", default=True)
    )
    """Deadline the **base** root-relaxation ``build_milp_relaxation``
    (``DISCOPT_ROOT_BUILD_DEADLINE``, default **ON** — GRADUATED per §5, set ``=0`` to
    opt out; §5 bound-changing; issues #832/#814).

    The #694 ``anytime_root_build`` flag truncates the *separated* build but its
    companion base build was deliberately left WHOLE — so on large ill-conditioned
    instances the base build alone overruns the grant several-fold. Measured
    (``gastrans582_mild11``, budget 3.0s): the base DCP build takes ~10.5 s and the
    fallback returns ``None`` after ~15.5 s (5.2x overrun) — 93 % of the time is the
    Python DCP relaxation build, **not** the Rust LP (2.77 ms factorize); see #832.

    When on, ``_root_relaxation_lower_bound`` passes a ``build_deadline`` (its own
    grant) to the base build, so its constraint-row loop stops adding rows once the
    grant is spent. Sound: the objective is fully linearized before the constraint
    loop, so a prefix of rows is a valid **weaker** outer relaxation (dropping rows
    only enlarges the feasible set -> the LP min stays a valid lower bound); if a
    dropped constraint un-bounds an objective cost column the existing
    ``_objective_bound_valid`` gate returns ``None`` (weaker, never falsified). On
    ``gastrans582`` the truncated base build is still ``obj_bound_valid=True`` and
    yields a valid weaker bound in ~budget instead of ``None`` after 5x the grant.

    Bound-**changing** (a truncated base build can weaken a bound or drop it to
    ``None``). GRADUATED default-ON per §5 (one passing graduation-gate run suffices):
    the ``graduation_gate.py --flags root_build_deadline`` panel (held-out N=40 seed 0
    + cert panel) returned **eligible** — soundness ok (0 violations, no bound above
    its reference optimum), cert-neutral (certified objective + optimal-status
    enforced), net-positive (benefit 23% / regression 8.6%, and 2 of the 3
    "regressions" are node-count-only labels on large wall wins: sonet24v5 33.6→14.5s,
    sonet25v6 38.2→19.5s). Set ``DISCOPT_ROOT_BUILD_DEADLINE=0`` to restore the legacy
    whole-base-build path. Like #694, with the deadline active the fallback bound
    becomes timing-dependent (an anytime algorithm), so it is not bit-reproducible
    run-to-run; the ``=0`` opt-out path stays deterministic."""

    root_build_abort: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_ROOT_BUILD_ABORT", default=True)
    )
    """Abort the **base** root-relaxation fallback build past the fallback's grant
    (``DISCOPT_ROOT_BUILD_ABORT``, default **on**, opt-out ``=0``; §5 bound-changing;
    issue #1757). Only read while ``root_build_deadline`` is on.

    ``root_build_deadline`` truncates the base build's constraint rows, but the
    objective walk that precedes them is not interruptible by it. On a dense
    nonconvex quadratic objective that walk is nearly the whole build: measured on
    QPLIB_3709 (600 vars, 165,300 products) at ``time_limit=30``, the #654 arm
    granted the fallback its last few seconds and the base build ran 36.7-40.1 s, so
    the solve returned at 57-60 s. When on, ``abort_deadline`` = grant + one fallback
    reserve (``solver._ROOT_BUILD_ABORT_GRACE_S``, 3 s) is also passed: past it the
    build raises ``RelaxationBuildAborted``, is discarded whole (never used
    truncated), and the fallback returns ``None``. The grace is measured, not
    defensive: an abort AT the grant dropped casctanks' and hda's bounds at
    ``time_limit=5`` (1.258 and -141697, built 0.1-0.2 s past a spent grant).

    Sound: no relaxation is ever used partially, so a reported bound is unchanged or
    absent, never weaker-than-claimed. Bound-changing because an aborted build loses
    a bound the overrunning build would have produced. It can only fire where the
    base build alone outlives its grant by more than the grace.

    Graduated on introduction (§5 panel, 2026-10-17, interleaved, 3-4 workers):
    66 in-repo instances x {5, 20} s, 595 checks, 0 violations, never fired (the one
    certificate the ON arm lost, ``tspn05`` at 20 s, re-certified 3/3 at 23 nodes in
    a control: load noise at load average ~20-60); 24 dense QPLIB instances
    (``obj_quad_nnz >= 50000``) x 30 s, 28 checks, 0 violations, 0 certificates lost,
    total wall 916.3 s -> 786.1 s. It fired decisively on four, which OFF ran to
    58.9-68.0 s and ON returned at 30.3 s: QPLIB_2880, 3347, 3709 and 6597. Each of
    those OFF arms reports the bound ``0.0`` that ON does not — a bound obtained 96-127%
    past the caller's ``time_limit``, which is the defect, not a result the limit
    bought. The abort is only prompt because a DCP check inside the build polls it
    too (``uniform_relax._Builder._dcp``): before that, QPLIB_2880 raised 20 s late."""

    node_build_abort: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_NODE_BUILD_ABORT", default=True)
    )
    """Abort a ``solve_at_node`` **cold relaxation build** past its deadline
    (``DISCOPT_NODE_BUILD_ABORT``, default **on**, opt-out ``=0``; §5
    bound-changing; issue #1924).

    ``build_deadline`` truncates only the constraint-row loop, so the objective walk
    and any single constraint's walk are uninterruptible by it; the node loop's cold
    build had no deadline at all unless ``DISCOPT_NODE_ROUND_BUDGET`` was on. Measured
    at ``time_limit=60`` (MINLPLib): ``chimera_mis-01`` (2,032 vars, objective only),
    ``t1000`` and ``gastrans582_cold13`` sat inside one cold build -- convexity
    certification -- past 135 s.

    When on, the root LP probe and the root cut-pool builds get ``abort_deadline`` =
    their root-setup build deadline + one fallback reserve
    (``_ROOT_BUILD_ABORT_GRACE_S``), and the node loop's builds get the solve
    deadline + the same reserve, mirroring ``root_build_abort`` (#1757). Past it the
    build raises ``RelaxationBuildAborted`` (polled every 256 node relaxations and
    before each curvature sub-box), is discarded whole, and the node reports
    ``status="aborted"`` with no LP bound: a node whose NLP also failed is kept open
    at its parent bound, never fathomed on the failure sentinel. Sound: no relaxation
    is used partially, so a bound is unchanged or absent, never weaker-than-claimed.
    Bound-changing because an aborted build loses a bound the overrunning build
    would have produced.

    Graduated on introduction (§5 panel, 2026-10-24, interleaved, frozen snapshot):
    70 in-repo instances x 10 s, 206 oracle checks, 0 violations, 0 certificates
    lost, never fired (total wall 347.5 s OFF / 347.1 s ON). Targeted at 60 s (OFF /
    ON, same status and bound): ``chimera_mis-01`` 90.9 / 62.4 s,
    ``autocorr_bern40-40`` 129.3 / 61.7 s. Row in ``docs/dev/flag-retirement-audit.md``."""

    root_setup_build_deadline: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_ROOT_SETUP_BUILD_DEADLINE", default=True)
    )
    """Bound the **pre-B&B root-setup** relaxation builds by the solve's own
    deadline, minus the root-fallback reserve
    (``DISCOPT_ROOT_SETUP_BUILD_DEADLINE``, default **ON** — GRADUATED per §5, set
    ``=0`` to opt out; §5 bound-changing; issue #1152).

    #832 gave the root-relaxation *fallback*'s builds a deadline; the root-setup
    phases that run BEFORE it — root OBBT's per-round envelope rebuild, the root LP
    probe, the root cut pool — still build unbudgeted. Each of those phases polls a
    deadline between its LP solves but not inside the build, so a build that starts
    just before the deadline runs to completion past it. Measured on ``casctanks`` at
    ``time_limit=5`` (in-repo corpus): root OBBT starts its round build at t=4.39 s
    with 0.61 s left and spends 1.85 s in it, so the solve returns at 6.4 s (1.29x)
    and — the second half of the defect — the #654 short-circuit then finds
    ``_remaining_budget() == 0`` and skips the root-relaxation fallback entirely, so
    the solve reports ``bound=None`` where a slice of a second would have proved one.

    That is issue #1152's contradiction in miniature: "honour the deadline" and "keep
    the dual bound" read as opposing contracts only because the long root operations
    are all-or-nothing. When on, ``solve_model`` threads one absolute root-setup
    deadline (``time_limit`` minus the ``_ROOT_FALLBACK_RESERVE_S`` slice the
    fallback needs) into those builds as the ``build_deadline`` the #694/#832 anytime
    mechanism already implements: the constraint-row loop stops at the deadline and
    the partial relaxation is still a valid outer approximation. It also declines to
    *start* the native-kernel spec build (two whole relaxation builds whose row sets
    must correspond, so it is not truncatable) once that deadline is spent.

    Sound by construction, in each direction the truncation reaches:

    * **OBBT** tightens ``x_i`` to the optimum of ``min x_i`` over the relaxation
      polytope. Dropping constraint rows only ENLARGES that polytope, so the LP
      optimum moves outward and the tightening is weaker — never invalid. The #208
      cascade's carried aux-column bounds are keyed by column index and a truncated
      build has a different lifted layout, so they are neither applied to nor
      captured from a truncated build.
    * **The root LP probe** decides whether to keep the relaxer and banks a bound
      that ``_root_relaxation_lower_bound`` re-gates on exact box equality; a
      truncated build can only make that bound weaker (fewer rows), and #928's
      cut-short objective floor keeps it finite.
    * **The root cut pool** only adds cuts; a truncated build separates fewer of
      them, which loosens per-node bounds and never invalidates one.

    Bound-**changing** (a truncated setup build can weaken the root box, the probe
    bound or the pool), hence flag-gated. Off is byte-identical: no build deadline is
    computed, no entry gate is consulted, and ``_setup_remaining_budget`` returns the
    plain remainder.

    GRADUATED default-ON per §5 (one passing graduation-gate run suffices) on the
    in-repo corpus differential — 66 instances x ``time_limit`` {5 s, 20 s}, both arms
    interleaved per instance, 132 pairs / 559 comparisons
    (``scratchpad/i1152/panel.py`` + ``panel_report.py``):

    * *cert-clean*: **0** soundness violations — no dual bound above its reference
      optimum, none crossing its own incumbent — **0** certification regressions and
      **0** certified objectives changed.
    * *net-positive*: 2 bounds RECOVERED from ``None`` (``casctanks`` -> 1.2584,
      ``bchoco08`` -> 1.0) and 3 tightened (``4stufen`` 18770 -> 19055, ``beuster``
      5942 -> 6352, ``nvs09`` -50.59 -> -48.99, all still below the -43.13 oracle),
      against **1** marginally looser (``tanksize`` at 20 s, 1.253535 -> 1.253040, a
      4e-4 relative move, both below the 1.26864 certified optimum) and **0** lost.
      Punctuality is neutral-to-better: mean ``wall/time_limit`` 0.447 -> 0.440 with
      the two large wins on the class the issue names (``casctanks`` 1.23x -> 1.02x,
      ``beuster`` 1.13x -> 0.98x) and no pair newly over 1.25x.

    One measured counter-example, recorded rather than averaged away: ``hda`` at an
    8 s budget (not one of the panel's two) goes the other way — 9.68 s (sd 0.25) ->
    10.26 s (sd 0.10) over 3 interleaved reps per arm, 1.21x -> 1.28x, with a
    bit-identical bound. Root setup finishing 2.4 s earlier lets the search start two
    more nodes and the last one straddles the deadline: the pre-existing per-node
    overrun (#966), given more chances to fire, not a setup overrun.

    Scope of that panel, stated rather than glossed: it is the in-repo corpus, which
    does contain ``casctanks`` (one of the four overrun instances the issue lists,
    reproducing both symptoms) but not the two the issue names. Those were run
    separately on the owner's machine during the PR review and are the arm that
    closes it — ``sonet23v4`` at ``tl=2`` and ``watercontamination0202`` at
    ``tl=30``/``tl=60``, the instances behind #1152's own two tests: **3 pass** with
    the flag on its default and **3 xfail** under
    ``DISCOPT_ROOT_SETUP_BUILD_DEADLINE=0``, back to back at load 5.4. The OFF arm is
    what attributes the pass to this flag rather than to the machine, and doubles as
    an end-to-end check that the §5 opt-out is live. See
    ``docs/dev/1152-time-limit-root-setup-contract-2026-09-04.md``."""

    node_round_budget: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_NODE_ROUND_BUDGET", default=False)
    )
    """Make a per-node separated-relaxation ROUND honor its grant end-to-end
    (``DISCOPT_NODE_ROUND_BUDGET``, default **off**; §5 bound-changing; issue #966).

    #928 made the warm pure-LP path honor its per-solve ``time_limit``, and the
    residual budget overrun measurably moved OUT of the LP layer: a round's grant
    clamps only the LP solves, while the round's non-LP cost — the cold
    ``build_uniform_relaxation`` (~1.1–3.3 s on contvar) plus separation — is spent
    AFTER the admission check, unclamped. Measured (contvar @ 20 s, both arms,
    ``scratchpad/issue966_phase_probe.py``): a node round granted 2.0 s runs
    5.3–5.8 s, ~3.3 s of it the build; the budget-honoring LPs return sooner, the
    loop fits MORE such rounds, and the ON arm's wall goes UP (issue #966's
    20 s-budget sign flip: ON−OFF +325.4/+68.5/+12.7 s over 3 reps).

    When on, the spatial B&B node loops:

    * pass the round's grant to ``solve_at_node`` as an absolute
      ``round_deadline``, which (a) truncates the cold build's constraint-row
      loop at the grant (the #694/#832 anytime-build mechanism — a prefix of
      rows is a valid weaker outer relaxation) and (b) anchors the node's
      internal solve/separation deadline at the grant instead of restarting the
      clock after the build; and
    * run a round whose grant cannot cover the relaxer's measured cold-build cost
      (an EMA over this solve's builds) in **yield mode** instead of a full
      round: no per-node separation chain, and the cold build truncated at the
      grant, so the round banks the weaker-but-valid bound and the LP vertex it
      can afford rather than nothing — **except in the ROOT batch, which always
      runs a full round** (#928 rule 1). The root has no parent bound, so a
      weakened round there leaves the whole tree with no bound source; that is
      the ``bound=None`` collapse the first coupled graduation panel measured on
      contvar (7 → 287 nodes, nothing ever certified). The same rule already
      governs the root-relaxation fallback's ``_fb_stop``: a phase is optional
      tightening only once some valid bound is in hand.

    Yield mode replaced an outright *decline* (the first cut of this flag, and
    the measured cause of the coupled panel's bound ledger: casctanks
    2.9098 → −56.5001, contvar's bound lost outright). A skipped round banks no
    bound AND no LP point, and the point is what the spatial brancher and the
    primal heuristics run on: forcing every round to skip on nvs05 @ 20 s cost
    the bound (3.514 → 0.684), the incumbent (8.73 → 523.69) and the search
    itself (29 → 1 nodes, ending 16 s inside its own budget), while yielding the
    same rounds kept the incumbent, recovered half the lost bound (1.353) and
    branched 45 nodes (``scratchpad/issue966_yield_vs_decline.py``).

    Sound by construction: build truncation and skipped separation only drop
    rows/cuts (weaker, never falsified — the ``_objective_bound_valid`` gate
    catches an un-bounded cost column), deadline-cut LP solves already bank the
    Neumaier-Shcherbina floor, and a round that IS cut short no longer returns
    nothing: it reports the rigorous box-interval objective floor of the
    (possibly truncated) relaxation it built — measured, a spent round grant lost
    the bound outright on 16 of 114 cells of the binding subset before that
    (#928, see ``_solve_at_node_impl``). Should even that floor be unavailable, a
    yielded round leaves its node OPEN at ``-inf`` (floored at the proved parent
    bound) rather than fathomed-without-proof on the failure sentinel — see
    ``solver._yield_keeps_node_open``. Default off pending the §5 corpus-wide
    differential panel (cert-clean AND net-positive); graduation is coupled to
    the #928 ``DISCOPT_LP_WARM_DEADLINE`` panel this flag exists to unblock."""

    hessian_compile_gate: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_HESS_COMPILE_GATE", default=False)
    )
    """Refuse to START a nonconvex node NLP whose first-time sparse-Hessian XLA
    compile cannot fit the solve's remaining budget
    (``DISCOPT_HESS_COMPILE_GATE``, default **off**; §5 bound-changing; issue #966).

    #966's rare severe overruns (200–500 s past a 20 s budget, BOTH
    ``DISCOPT_LP_WARM_DEADLINE`` arms) were caught in flight with
    ``faulthandler.dump_traceback_later``: the phase is the **uninterruptible
    first-time XLA compile of the colored-HVP Lagrangian-Hessian kernel**
    (``jit_batch_hvp``, ``sparse_hessian.py``), fired from a node NLP —
    heatexch_gen3 @ 20 s: entered near the deadline, XLA's own alarm reported the
    compile at 124 s, run wall 162.5 s. The F4 root-heuristic budget gate
    (``_root_heur_nlp_entry_ok``) exists for exactly this risk but the per-node
    NLP entries (root multistart on the no-relaxer class, strided node NLP,
    batch POUNCE) bypass it. An eager (``jax.disable_jit``) fallback was
    falsified as the fix (§4 entry experiment,
    ``scratchpad/issue966_eager_hessian_entry.py``): eager evaluation costs
    8–10 s PER CALL steady-state on this class — worse than useless inside a
    20 s budget. A compile cannot be interrupted, so entry refusal is the whole
    mechanism (the F4 philosophy).

    When on, the spatial node loops' per-node NLP entries (the root multistart
    on the no-relaxer class — the caught severe mode — and the strided node
    NLP; ``_hess_compile_refuses`` in ``solver.py``) plus the JAX-callback
    batch-POUNCE path decline to start a solve when the model is NONCONVEX and
    the evaluator's (conservative) first-compile estimate exceeds the remaining
    budget. Convex solves are never gated — on the convex path the node NLP is
    the bound producer (rule 1: never skip the sole bound source) — which is
    why the check lives at the loop sites, where ``_model_is_convex`` is
    authoritative (the multistart chain does not thread convexity down). The
    native-AD POUNCE path never compiles XLA and is never gated. Bound-changing
    because a refused nonconvex node also skips the
    alphaBB/interval bounds nested behind the NLP on the serial path: the node
    stays OPEN at its inherited parent bound (weaker, never false) and the
    incumbent that NLP might have found is forgone. Residual exposure, recorded
    honestly: the compile cost is measured-unpredictable (1–186 s, R² ≈ 0 vs
    size — see ``estimate_hessian_compile_s``), so an entry admitted with
    remaining budget above the risk floor can still overrun; this flag kills the
    observed late-entry severe modes, not the early-entry gamble the F4 floor
    deliberately accepts. Default off pending the §5 differential panel
    (graduation coupled to the #928/#966 panel)."""

    singular_tangent: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_SINGULAR_TANGENT", default=False)
    )
    """Recover the univariate-envelope tangent facet dropped at a **vertical
    tangent** (``DISCOPT_SINGULAR_TANGENT``, default **off**; §5 bound-changing;
    issue #1111).

    ``uniform_relax._emit_1d`` places tangents at ``lo``, the midpoint and ``hi``.
    Where ``f`` is finite at an endpoint but ``f'`` diverges there, ``_tangent_row``
    returned without emitting and the facet was silently lost, leaving the envelope
    one-sided on that side — reached by ``sqrt`` at ``t=0`` and ``asin``/``acos`` at
    ``t=±1``. When on, the facet is re-anchored at an interior ladder point (see
    ``_interior_tangent_point``); the path only ever ADDS a row where none was
    emitted, so the flag-ON polytope is a subset of the flag-OFF polytope and the
    node LP bound can only improve or stay equal.

    **The §5 panel ran. Gate 1 (cert-clean) PASSES; gate 2 (net-positive) FAILS:
    the EAGER anchor is measured HARMFUL.** On the only instance that terminates
    inside a deterministic node budget and moves at all, ``tspn08`` goes 135 → 191
    nodes (**+41.5 %**) to buy a bound gain in the 11th digit
    (290.56592504129753 → 290.56599569540646). ``mathopt5_6`` is flat at 5 → 5 with
    a bit-identical bound, and ``kriging_peaks-full010`` is flat to 14 digits. The
    subset property still holds — the ON bound *is* tighter at every node — but a
    different LP vertex changes the branching choice, so a tighter relaxation can
    still grow the tree. Soundness held throughout: no bound above its ``.solu``
    reference, no certification regression, incumbents identical.

    The root win also does not survive branching: ``kriging_peaks`` gains 13–40× at
    the root (``full200`` −74356.93 → −5596.46) yet after a few hundred nodes the
    arms agree to 14 digits. B&B was already recovering that bound cheaply.

    **DOUBLE RETRACTION (§11) — a retraction that was itself wrong.** This docstring,
    the CHANGELOG and PR #1113 previously *withdrew* the ``tspn08`` 135 → 191 result
    and recorded the flag as "sound, and neutral", on the strength of a panel showing
    135 → 135 with bit-identical bounds. **That withdrawal is itself withdrawn, and
    the +41 % is reinstated as measured above.** The panel behind it never fired.

    The instrument defect, measured not inferred: :func:`solve` is wrapped by a
    decorator (``solver.py:6274-6280``) that begins ``_set_tuning(kwargs.pop(
    "tuning", None))``, and :func:`set_current` with ``None`` publishes a **fresh,
    env-resolved** ``SolverTuning()``. A probe that installs a tuning with
    ``set_current(...)`` and then calls ``m.solve()`` without ``tuning=`` therefore
    has that context **silently discarded at the solve boundary**. Counting
    ``_interior_tangent_point`` calls inside a full solve of
    ``kriging_peaks-full010``:

    ==========================================  ======  =====
    how the flag was set                         calls  nodes
    ==========================================  ======  =====
    off (control)                                    0    311
    ``set_current(...)`` around ``m.solve()``        0    311
    ``m.solve(tuning=...)``                       2671    313
    ``DISCOPT_SINGULAR_TANGENT=1``                2671    313
    ==========================================  ======  =====

    ``tuning=`` and the environment variable agree bit-for-bit; ``set_current`` was
    inert. So "both arms bit-identical" was not a neutrality result — it is the
    signature of a probe that never fired, and it explains exactly why the arms
    agreed to the last digit. That panel carried no drops counter, so nothing caught
    it (§6). Every root-relaxation measurement quoted below is unaffected: those
    drive ``build_uniform_relaxation`` directly, where ``set_current`` does reach
    (instrumented 10/10).

    **That delivery gap is now fixed (#1117)** — the solve boundary calls
    :func:`enter_scope`, which inherits an ambient context instead of overwriting it,
    and the deep-recursion worker thread carries the caller's contextvars context
    across. The table above is kept as the record of what the broken instrument
    produced, not as current behavior; ``set_current(...)`` around a plain
    ``m.solve()`` now fires the flag exactly like ``tuning=``.

    The reinstated number was re-measured on a corrected instrument — ``tuning=``
    delivery, the ON arm asserted to have fired, a ``max_nodes`` budget with **no**
    ``time_limit`` (a wall limit changes the kernel path and makes the run
    non-reproducible; ``max_nodes`` alone is bit-reproducible over 3 repetitions per
    arm), both arms in one process on one binary — and reproduces at 135 → 191 on
    every run since.

    Still retracted, and for reasons unrelated to the above: the first panel's
    time-limited rows (``kriging_peaks-full100`` −1.144, ``tspn12`` −0.520, …), taken
    at a 60 s wall limit under load 37–87 on 14 cores, fail the §9 load gate
    outright; and that panel's printed tally ``better 10 worse 2 unchanged 1``, whose
    classifier scored ``nodes_on < nodes_off`` as "better" — correct for a
    terminating run, backwards for a time-limited one, where fewer nodes means the
    arm did *less* work in the same budget.

    #1111's own motivating hypothesis is **falsified**: on the adiabatic LVC MECP
    model the facet is recovered but root bound and node count are unchanged (1 node
    either way).

    **Two further defects in #1111's framing, both measured.** (a) The issue expects
    the inverse-trig rows to matter most; across all 1610 MINLPLib ``.nl`` instances
    ``sqrt`` appears in 63 and ``asin``/``acos``/``acosh`` in **zero**, so on this
    corpus the feature is a sqrt feature. (b) The first panel was ~36 % diluted — 5 of
    its 14 instances (``kriging_peaks-red*``) contain no ``sqrt`` at all, so the flag
    could not act on them and those rows were pure noise. That dilution is why its
    numbers are retracted above; the panel quoted here is its successor, drawn by
    screening every corpus instance for an actually-dropped facet.

    **The mechanism, not the constant, is what is wrong.** A fixed-offset
    reformulation (``delta = width/8``) was built and measured against this ladder and
    is **strictly worse** — about half the root-bound gain on every instance where the
    bound moves at all — and the anchor sweep behind
    :attr:`singular_tangent_kappa` shows the best static offset is problem-dependent
    by orders of magnitude, with both ends of the range degenerate. A static geometric
    anchor cannot be right for every box. What the measurements point at instead is
    placing the tangent *where the LP binds* rather than at a geometric offset — which
    is what ``MccormickLPRelaxer._separate_convex``'s Kelley loop already does for
    composite convex/concave lifts (``concave: d <= g(x0) + grad g(x0)·(x - x0)`` at
    the LP point ``x0``). The soundness argument carries over unchanged — every tangent
    of a concave ``f`` is a global overestimator — and lazy separation also stops the
    solver paying for an eager extra row at every node whether or not that node's LP
    is near the singular endpoint, which is precisely the cost the ``tspn08``
    regression above is charging.

    **That successor was built and measured — #1115, and it is the default
    placement.** See :attr:`singular_tangent_lazy`. Eager anchoring is retained only
    as the A/B control for that measurement.

    **Final disposition (#1115).** The lazy form was *not* falsified, so the #581
    removal precedent does not apply: it is sound, it never loses the bound on the
    corpus, and it buys a real bound gain at an identical node count on
    ``kriging_peaks``. It fails gate 2 only because it costs +25.6 %/+54.2 % on the
    instances it does not help. This flag therefore stays default-OFF **and stays in
    the tree**; what is missing is a trigger keyed on whether the facet binds often
    enough to pay for its rows, not a better mechanism. Flag-OFF is byte-identical to
    the pre-#1111 relaxation."""

    singular_tangent_lazy: bool = field(
        default_factory=lambda: _env_flag("DISCOPT_SINGULAR_TANGENT_LAZY", default=True)
    )
    """Place the recovered vertical-tangent facet at the LP point (#1115).

    Consulted only when :attr:`singular_tangent` is on; it selects *where* the
    recovered tangent goes, never *whether* the facet is recovered.

    ``True`` (the default) defers the facet to
    ``MccormickLPRelaxer._separate_singular_tangent``, which adds the supporting
    tangent at the current LP point and only when that point violates it.
    ``False`` restores #1111's eager behaviour: one tangent per node at a fixed
    geometric ladder anchor near the endpoint, whether or not it binds.

    Where the LP vertex sits *on* the singularity — the case the facet exists for,
    and where no finite-slope tangent is available — the touch point falls back to
    #1111's conditioning-capped ladder anchor while the violation test still decides
    whether the row goes in. Without that fallback the separator degrades to a no-op
    precisely where it is needed: on ``min 2x - sqrt(x)`` over ``[0,4]`` the LP vertex
    lands exactly at ``t=0``.

    **Measured.** The eager form is **harmful** — ``tspn08`` 135 → 191 nodes
    (+41.5 %) for a bound gain in the 11th digit — which is what motivated #1115, and
    it is retained only as the A/B control. Lazy placement removes that regression
    (``tspn08`` back to 135 nodes) and, on isolated atoms, does what it was designed
    to do: ``min 2x - sqrt(x)`` over ``[0,4]`` goes −0.7071 → **−0.12503** against a
    true optimum of −0.125, where the eager anchor reaches only −0.6557.

    **On the corpus lazy never loses the bound, and that is not enough.** Three-arm
    panel (off / eager / lazy), 300-node budget with no wall limit, each arm's firing
    asserted, 12 scorable instances: ``eager vs off: BETTER 1, WORSE 2, flat 9``;
    ``lazy vs off: BETTER 3, flat 9, worse 0``. Soundness checked on every arm of
    every run against ``minlplib.solu`` — 0 violations, including per-repetition
    asserts in the reproducibility and timing panels. The lazy gains are
    ``kriging_peaks-full050`` (−142.657 → −139.918) and ``full100`` (−348.054 →
    −342.588), ~1.6–1.9 % of gap, plus a marginal ``tspn15``; each occurs at an
    *identical node count and identical incumbent*, i.e. a better bound for the same
    tree. Eager's one BETTER cell (``tspn15``, +0.002) against two real losses leaves
    it net-negative.

    **The timing panel decides it, and it decides against graduation.** Interleaved
    off/lazy, 3 repetitions, per-arm and pooled standard deviations, load gate
    recorded per instance (2.5–5.2 on 14 cores), both arms verified to explore
    identical trees::

        eq6_1                 off  10.82+-0.12s   lazy  13.59+-0.09s   +25.6%   0 gain
        maxmin                off  33.52+-0.13s   lazy  51.68+-0.04s   +54.2%   0 gain
        kriging_peaks-full050 off  42.21+-0.21s   lazy  44.09+-0.12s    +4.5%  +1.9%
        kriging_peaks-full100 off 101.21+-0.21s   lazy 105.22+-0.22s    +4.0%  +1.6%

    Every delta is 12–200 pooled sd; none is noise. The shape disqualifies it:
    **lazy is cheap where it helps and expensive where it does not** — the two
    instances charged +25.6 % and +54.2 % are exactly the two that gain nothing,
    because they draw the most rows. Default-ON would pay the ``maxmin`` bill
    corpus-wide to collect the ``full050`` gain occasionally. Gate 1 (cert-clean)
    passes; **gate 2 (net-positive) fails**; the flag stays default-OFF. Same
    disposition as ``cut_inherit``, reached by a different route — that one was
    neutral-or-harmful, this one is helpful on a narrow class and unaffordable off it.

    Corrections to earlier readings recorded here (§11):

    * ``kriging_peaks-full200`` was reported as a third gain (−746.566 → −734.495,
      +1.6 %) and is **withdrawn**. Over 3 reps on a quiet machine it is
      nondeterministic in *both* arms: off gives nodes {301, 303} with two distinct
      bounds and zero separated rows; lazy gives {301, 303} with rows {32451, 32472,
      32583}. Two single runs of a nondeterministic instance are not a comparison.
      Pre-existing at that size, unrelated to this flag, filed separately.
    * An intermediate claim that lazy *caused* that nondeterminism is also withdrawn:
      it rested on two reps in which off agreed, and the third falsified it.
    * **The quoted bounds are load-dependent to ~3 significant figures.** Quiet,
      ``full100`` gives −350.768 → −345.634 over 12 498 rows; under the original
      panel's contention, −348.054 → −342.588 over 13 214. Separation is wall-bounded
      (every ``_separate_*`` breaks on a shared ``_deadline``; the node LP re-solve
      takes ``time_limit=_remaining()``), so row counts and the bounds they produce
      shift with machine load. The direction reproduces; the digits do not.

    Remaining gap:

    * **A coverage hole eager does not have.** The separation chain is gated on
      ``if separate:`` (``mccormick_lp.py``), forced off on yield rounds and pool-free
      re-solves. On all three ``elec*`` instances the lazy arm registered thousands of
      specs (19 236 on ``elec100``) and the separator ran **zero** times, while eager
      fired at build time throughout. Lazy is not a coverage superset of eager: it
      trades "emit a geometric guess wherever a relaxation is built" for "emit an
      exact tangent only where a separation round runs".

    Where the gains come from: both sit in ``kriging_peaks``, the family with the
    largest root gain (13–40×). On ``full010``, 12 separator invocations move the node
    LP objective 7 times but only by ~1e-4 against a bound of −5.69 — live, and far too
    small to change a branching decision. So the #1111 finding "the root win does not
    survive branching" is scoped to the **eager** anchor: where the dropped facet
    dominates the root relaxation, lazy placement does retain part of it.

    **Why this stays default-OFF rather than becoming conditional (#1119, closed
    falsified 2026-08-23).** The successor question was whether a hit-rate gate —
    keep the rows that bind in the LP optimal basis, drop the ones that do not —
    could remove the ``eq6_1``/``maxmin`` overhead while retaining the
    ``kriging_peaks`` gain. It cannot, and the measurement runs the wrong way:
    over 200 nodes the two instances that PAY bind at 1.0000 and 0.9580, the two
    that GAIN bind at 0.9173 and 0.8509, and ``eq6_1`` has **zero** non-binding
    rows — so the gate drops 0 of its 22 874 rows and saves none of the +25.6 %,
    while discarding 14.9 % of the rows on the instance the feature exists for.
    Binding is near-tautological here: a row is emitted because it is violated at
    the current LP point, so the re-solve that follows lands on it. Full record
    (including the screen showing only 8 of 96 candidate instances emit any row at
    all) in ``docs/dev/performance-plan.md`` §17; the instrument is
    ``MccormickLPRelaxer.singular_tangent_stats``.
    """

    singular_tangent_kappa: float = field(
        default_factory=lambda: _env_float("DISCOPT_SINGULAR_TANGENT_KAPPA", 100.0)
    )
    """Cap on ``|f'(t0)|`` for :attr:`singular_tangent`, as a multiple of the box's
    own slope scale (``DISCOPT_SINGULAR_TANGENT_KAPPA``, default 100).

    A measurement knob for the §5 panel, not a user-facing tuning parameter. Only
    consulted when :attr:`singular_tangent` is on.

    **The cap is right; the rationale first written here was not, and is retracted
    (§11).** The original justification was that the outward-rounding guard
    (``outward_rounding.envelope_1d_slack``) grows linearly with ``|slope|``, so an
    uncapped near-vertical tangent buys tightness with rounding slack. The linearity
    is real (``outward_rounding.py`` returns ``outward_slack(d*tmag + ...)``) but the
    magnitude is not: at ``kappa=100`` the added slack is ~1e-14 against a cut depth
    of ~0.35 — six orders of magnitude too small to be the reason for anything.

    The cap's actual justification is a measured degeneracy at the uncapped end.
    Sweeping the anchor offset ``delta`` over eight orders on the three
    ``kriging_peaks-full`` instances that move the root bound at all, the root LP
    bound tightens as the anchor approaches the singular endpoint, peaks near
    ``delta ~ 1e-5``, and then **collapses back to the flag-OFF value** as ``delta``
    shrinks further (``full020``: OFF −1113.72; gain +552 at 1/8, +1087 at 1.2e-4,
    +1098 at 1e-5, +1097 at 1e-7, +1039 at 1e-9, **+0** at 1e-12 — same shape on
    ``full010`` and ``full050``). Past the peak the tangent is numerically degenerate
    and the emitted row stops constraining anything. Without a cap the ladder takes
    its smallest rung, ``delta = 0.5*8**-20 ~ 5.5e-19``, which is inside the collapse:
    the feature would emit a row on every singular atom and buy nothing. That is what
    the cap is for, and it reproduces on an isolated atom too — ``min 3x - sqrt(x)``
    over ``[0,4]``, whose LP optimum sits at the singular end, gains **+4.9e-09** at
    ``kappa=1e12`` against **+0.083** at ``kappa=100``.

    **``kappa=100`` is not measured-optimal, and the optimum is problem-dependent.**
    On that same isolated atom the best rung is near ``kappa ~ 10`` (gain +0.619, 7x
    the default's +0.083), i.e. an anchor *further* from the endpoint; on
    ``kriging_peaks`` the peak is at a *smaller* ``delta`` than the default selects.
    The two disagree by orders of magnitude, so no single constant is right for both
    — which is the deeper reason a static geometric rule is the wrong mechanism here
    (see :attr:`singular_tangent`). Treat 100 as a serviceable midpoint that is on
    the stable side of the collapse, not as a tuned value. (The isolated-atom figure
    is a synthetic proxy and is quoted only for the *shape* of the curve; per the
    #727 RLT lesson the ``kriging_peaks`` numbers are the ones drawn from the real
    corpus.)

    This also **falsifies a mean-envelope-slack argument** considered as a
    replacement for the ladder (a fixed ``delta = width/8``, chosen because it
    minimises mean envelope slack over the box, measured 3.31x better than the
    near-corner anchor on that metric). Mean slack over the box does not predict
    bound tightness: on the same instances the near-corner anchor gives ~**2x** the
    root-bound gain of ``width/8`` (``full010`` +2975 vs +1513, ``full200`` +68769
    vs +34967). Only slack *where the relaxation binds* matters, and on this family
    the LP optimum sits at the singular endpoint. The fixed-offset reformulation was
    measured, found strictly worse, and discarded."""

    # NOTE (#581): ``DISCOPT_NODE_REDUCE`` (per-node cheap reduction: cutoff-FBBT +
    # free DBBT from node-LP reduced costs + integer RC-fixing, feeding the
    # tightened box to the children) was DEPRECATED and removed. It was a
    # default-OFF, bound-changing flag that graduated-gated net-negative (PR #685:
    # benefit 24% / regression 18% on the held-out N=20 arm — regressed ex5_3_3,
    # spring, qapw) — sound but not helpful, so it is removed rather than left in
    # default-OFF limbo. Removing the default-OFF gated branch (and its
    # ``discopt._relax.node_reduce`` module) is byte-identical to the shipped
    # default path (which never entered it).

    # --- #2441 step 0: per-heuristic switches (``Model.solve(heuristics=...)``) ----
    # Each is ``"auto"`` (the default schedule), ``"on"`` or ``"off"``, defaulting to
    # ``DISCOPT_HEUR_<NAME>`` (unset: auto; ``0``/``off``: off; ``1``/``on``: on). These
    # are opt-outs of shipped heuristics, not gates over solver math: a primal
    # heuristic only ever offers a point to the verified incumbent gate. ``"on"`` is
    # the same as ``"auto"`` for a heuristic in the default schedule; it exists so a
    # default-off heuristic added later can be forced on with the same key.
    heur_subnlp: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_SUBNLP"))
    """Sub-NLP with the integers fixed at a rounded point: ``"auto"``, ``"on"`` or ``"off"``."""
    heur_fractional_diving: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_FRACTIONAL_DIVING")
    )
    """NLP diving on the most fractional integer: ``"auto"``, ``"on"`` or ``"off"``."""
    heur_objective_diving: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_OBJECTIVE_DIVING")
    )
    """NLP diving in objective-gradient order: ``"auto"``, ``"on"`` or ``"off"``."""
    heur_rins: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_RINS"))
    """RINS sub-NLP: ``"auto"``, ``"on"`` or ``"off"``."""
    heur_rens: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_RENS"))
    """RENS: the convex route's sub-MINLP and the heuristics-first phase's RENS step
    (#2493, ``discopt.heuristics.rens``): ``"auto"``, ``"on"`` or ``"off"``."""
    heur_local_branching: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_LOCAL_BRANCHING")
    )
    """Local-branching sub-MINLP around the incumbent: ``"auto"``, ``"on"`` or ``"off"``."""
    heur_round_and_fix: str = field(
        default_factory=lambda: _env_heur_renamed(
            "DISCOPT_HEUR_ROUND_AND_FIX", "DISCOPT_HEUR_FEASIBILITY_PUMP"
        )
    )
    """Round-and-fix (named ``feasibility_pump`` before #2441 item 3, which still reads
    ``DISCOPT_HEUR_FEASIBILITY_PUMP`` with a ``DeprecationWarning``): ``"auto"``,
    ``"on"`` or ``"off"``."""
    heur_integer_local_search: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_INTEGER_LOCAL_SEARCH")
    )
    """Integer local search: ``"auto"``, ``"on"`` or ``"off"``."""
    heur_continuous_multistart: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_CONTINUOUS_MULTISTART")
    )
    """Continuous multistart (also ``continuous_multistart``): ``"auto"``, ``"on"`` or ``"off"``."""
    heur_enumerate_binary_seeds: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_ENUMERATE_BINARY_SEEDS")
    )
    """Sub-NLP from enumerated binary seeds: ``"auto"``, ``"on"`` or ``"off"``."""
    heur_integer_box_search: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_INTEGER_BOX_SEARCH")
    )
    """Integer box search / polish: ``"auto"``, ``"on"`` or ``"off"``."""
    heur_one_hot_config: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_ONE_HOT_CONFIG")
    )
    """One-hot (GDP) configuration sub-NLP, dive, fallback: ``"auto"``, ``"on"`` or ``"off"``."""
    heur_one_hot_swap: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_ONE_HOT_SWAP"))
    """One-hot swap search: ``"auto"``, ``"on"`` or ``"off"``."""
    heur_milp_feasibility_jump: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_MILP_FEASIBILITY_JUMP")
    )
    """Feasibility Jump on a pure MILP: ``"auto"``, ``"on"`` or ``"off"``. The Rust MILP
    driver's pre-root run; on the HiGHS MILP route (the default engine) forwarded as
    HiGHS's ``mip_heuristic_run_feasibility_jump``."""
    heur_milp_trivial: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_MILP_TRIVIAL"))
    """The Rust MILP driver's HiGHS trivial points (pre-root): ``"auto"``, ``"on"`` or
    ``"off"``. HiGHS has no option to disable its own, so ``"off"`` is refused
    (``ValueError``) when the pure MILP runs on the HiGHS route (the default engine);
    use ``DISCOPT_LP_ENGINE=rust`` to honour it."""
    heur_trivial: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_TRIVIAL"))
    """Trivial primal points of an MINLP (#2436: zero, lower bounds, upper bounds), in
    the native kernel's seed and as the Python tree's end-of-root fallback:
    ``"auto"``, ``"on"`` or ``"off"``. ``DISCOPT_TRIVIAL_PRIMAL=0`` also opts out."""
    heur_lp_feasibility_pump: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_LP_FEASIBILITY_PUMP")
    )
    """LP-projection feasibility pump in the native kernel's seed (#2436): ``"auto"``,
    ``"on"`` or ``"off"``. ``DISCOPT_LP_FEASIBILITY_PUMP=0`` also opts out."""
    heur_linear_shift_repair: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_LINEAR_SHIFT_REPAIR")
    )
    """Linear-shift repair of rejected points plus the sub-NLP start-point slot (#2441
    item 1): ``"auto"`` (ON since its §5 panel; see
    ``docs/dev/flag-retirement-audit.md``), ``"on"`` or ``"off"`` (the opt-out)."""
    heur_undercover: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_UNDERCOVER"))
    """Undercover (#2441 item 2): fix a smallest cover of the nonlinear variables and
    solve the sub-MIP on the Rust MILP engine. ``"auto"`` (ON since its §5 panel,
    ``docs/dev/minlp-primal-heuristics-plan.md``), ``"on"`` or ``"off"``."""
    heur_nonconvex_pump: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_NONCONVEX_PUMP")
    )
    """The nonconvex feasibility pump (D'Ambrosio et al. 2010; #2441 item 3):
    ``"auto"`` (ON since its §5 panel, ``docs/dev/minlp-primal-heuristics-plan.md``),
    ``"on"`` or ``"off"``."""
    heur_nlp_diving: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_NLP_DIVING"))
    """NLP diving, ported from SCIP's ``heur_nlpdiving.c`` (#2441 item 4), in the
    native kernel's seed: ``"auto"`` (ON since its §5 panel,
    ``docs/dev/minlp-primal-heuristics-plan.md``), ``"on"`` or ``"off"``."""
    heur_consensus_multistart: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_CONSENSUS_MULTISTART")
    )
    """Constraint-consensus multistart, ported from SCIP's ``heur_multistart.c``
    (#2441 item 6), on models without integer variables, in the native kernel's seed
    and at the Python tree's root, ahead of ``continuous_multistart``: ``"auto"``
    (ON since its §5 panel, under bar 2(a): neutral, a component SCIP runs by default;
    row in ``docs/dev/flag-retirement-audit.md``), ``"on"`` or ``"off"`` (the opt-out)."""

    heur_mpec: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_MPEC"))
    """The MPEC heuristic for binary MINLP, ported from SCIP's ``heur_mpec.c`` (#2441
    item 5), in the native kernel's seed: ``"auto"`` (ON since its §5 panel,
    ``docs/dev/minlp-primal-heuristics-plan.md``), ``"on"`` or ``"off"``."""
    heur_early_primal: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_EARLY_PRIMAL"))
    """Cheap root primal pass before the setup phases (#2471): trivial and lock points,
    Feasibility Jump, clique and shift-and-propagate dives over the linear rows, with
    a sub-NLP polish (:mod:`discopt._early_primal`). ``"auto"`` (ON since its §5
    panel, ``docs/dev/minlp-primal-heuristics-plan.md``), ``"on"`` or ``"off"``."""

    heur_dins: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_DINS"))
    """DINS, ported from SCIP's ``heur_dins.c`` (#2441 item 7): ``"auto"`` (OFF, as in
    SCIP; see :data:`DEFAULT_OFF_HEURISTICS`), ``"on"`` or ``"off"``."""
    heur_gins: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_GINS"))
    """GINS, ported from SCIP's ``heur_gins.c`` (#2441 item 7): ``"auto"`` (ON since
    its §5 panel), ``"on"`` or ``"off"``."""
    heur_alns: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_ALNS"))
    """Adaptive LNS, ported from SCIP's ``heur_alns.c`` (#2441 item 7): ``"auto"``
    (ON since its §5 panel), ``"on"`` or ``"off"``."""
    heur_linear_rounding: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_LINEAR_ROUNDING")
    )
    """Linear-row MILP rounding then sub-NLP (#2469): the integer point of the model's
    linear rows nearest the reference point, its integers fixed in a sub-NLP.
    ``"auto"`` (ON since its §5 panel, ``docs/dev/flag-retirement-audit.md``), ``"on"``
    or ``"off"``."""

    heur_nl_dive: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_NL_DIVE"))
    """Nonlinear fix-and-propagate dive then sub-NLP (#2491,
    :func:`discopt.heuristics.nl_dive`): a constraint-programming dive over the
    integers that propagates every fixing through all rows with worklist FBBT (Rust
    ``presolve/nl_dive.rs``), then solves the continuous problem on each leaf box.
    ``"auto"`` (ON since its section 5 panel, ``docs/dev/flag-retirement-audit.md``),
    ``"on"`` or ``"off"``."""

    heur_lp_dive: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_LP_DIVE"))
    """LP-guided dive with backtracking after one OBBT round (#2491,
    :func:`discopt.heuristics.lp_dive`), run by ``Model.solve`` beside the
    heuristics-first phase (:func:`discopt.solver._start_concurrent_lp_dive`), or
    after it (:func:`discopt.solver._lp_dive_point`); its point is used only when the
    phase found none. ``"auto"`` (ON since its section 5 panel, #2595, see
    ``docs/dev/flag-retirement-audit.md``), ``"on"`` or ``"off"``. Honoured whether
    given as ``tuning=``, ``heuristics=`` or ``DISCOPT_HEUR_LP_DIVE`` (#2668)."""

    heur_feasibility_nlp: str = field(
        default_factory=lambda: _env_heur("DISCOPT_HEUR_FEASIBILITY_NLP")
    )
    """The model's rows as an NLP with the objective dropped, integers fixed at the
    start's rounded values (#2491, :func:`discopt.heuristics.feasibility_nlp`), run
    first in the heuristics-first phase on a model with no integer column
    (:func:`discopt.solver._heur_first_schedule`). ``"auto"`` (ON since its section 5
    panel, 2026-12-11, ``docs/dev/flag-retirement-audit.md``), ``"on"`` or ``"off"``."""

    heur_oa_rounding: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_OA_ROUNDING"))
    """``linear_rounding`` with elastic linearizations of the nonlinear rows and the
    SOS1 sets in its MILP, up to three rounds (#2491,
    :func:`discopt.heuristics.oa_rounding`), in the heuristics-first phase.
    ``"auto"`` (ON, panel owed, ``docs/dev/flag-retirement-audit.md``), ``"on"`` or
    ``"off"``."""

    heur_locks: str = field(default_factory=lambda: _env_heur("DISCOPT_HEUR_LOCKS"))
    """SCIP's locks heuristic (#2492, :func:`discopt.heuristics.locks`): fix the
    binaries by their rounding locks with Rust FBBT after each fixing, then a
    sub-NLP, run first in the heuristics-first phase. ``"auto"`` (ON since its
    section 5 panel, 2026-12-18, ``docs/dev/flag-retirement-audit.md``), ``"on"`` or
    ``"off"`` (the opt-out)."""

    def __post_init__(self) -> None:
        for _hk in HEURISTIC_KEYS:
            _hv = getattr(self, f"heur_{_hk}")
            if _hv not in _HEUR_MODES:
                raise ValueError(f"heur_{_hk} must be one of {_HEUR_MODES}, got {_hv!r}")
        if self.rlt_quad_max < 1:
            raise ValueError(f"rlt_quad_max must be >= 1, got {self.rlt_quad_max}")
        if self.distribute_affine_products_max < 0:
            raise ValueError(
                "distribute_affine_products_max must be >= 0, got "
                f"{self.distribute_affine_products_max}"
            )
        if self.rlt_lineq_max < 0:
            raise ValueError(f"rlt_lineq_max must be >= 0, got {self.rlt_lineq_max}")
        if self.rlt_sparse_max_vars < 1:
            raise ValueError(f"rlt_sparse_max_vars must be >= 1, got {self.rlt_sparse_max_vars}")
        if self.rlt_sparse_max_terms < 1:
            raise ValueError(f"rlt_sparse_max_terms must be >= 1, got {self.rlt_sparse_max_terms}")
        if self.rlt_sparse_min_root_gain < 0:
            raise ValueError(
                f"rlt_sparse_min_root_gain must be >= 0, got {self.rlt_sparse_min_root_gain}"
            )
        if self.multilinear_rlt_max < 1:
            raise ValueError(f"multilinear_rlt_max must be >= 1, got {self.multilinear_rlt_max}")
        if self.node_nlp_stride < 1:
            raise ValueError(f"node_nlp_stride must be >= 1, got {self.node_nlp_stride}")
        if self.ils_solve_cap < 0:
            raise ValueError(f"ils_solve_cap must be >= 0 (0 = uncapped), got {self.ils_solve_cap}")
        if self.node_bound_mode not in ("lp", "milp"):
            raise ValueError(
                f"node_bound_mode must be 'lp' or 'milp', got {self.node_bound_mode!r}"
            )
        if self.relax_space not in ("auto", "lifted", "reduced", "hybrid"):
            raise ValueError(
                "relax_space must be 'auto', 'lifted', 'reduced', or 'hybrid', "
                f"got {self.relax_space!r}"
            )
        if self.psd_cost_gate_budget <= 0:
            raise ValueError(f"psd_cost_gate_budget must be > 0, got {self.psd_cost_gate_budget}")
        if self.psd_cost_gate_tau < 0:
            raise ValueError(f"psd_cost_gate_tau must be >= 0, got {self.psd_cost_gate_tau}")
        if not (self.singular_tangent_kappa > 0.0 and math.isfinite(self.singular_tangent_kappa)):
            raise ValueError(
                f"singular_tangent_kappa must be finite and > 0, got {self.singular_tangent_kappa}"
            )

    def heuristic_mode(self, name: str) -> str:
        """``"auto"``, ``"on"`` or ``"off"`` for heuristic ``name`` (#2441).

        A name outside :data:`HEURISTIC_KEYS` (an attribution-only source such as
        ``"tree"`` or ``"warm_start"``) is ``"auto"``: it has no switch.
        """
        name = DEPRECATED_HEURISTIC_KEYS.get(name, name)
        if name not in HEURISTIC_KEYS:
            return "auto"
        return str(getattr(self, f"heur_{name}"))

    def heuristic_runs(self, name: str) -> bool:
        """Whether heuristic ``name`` runs inside a solve: ``"on"``, or ``"auto"`` for
        a heuristic not in :data:`DEFAULT_OFF_HEURISTICS` (#2441)."""
        name = DEPRECATED_HEURISTIC_KEYS.get(name, name)
        mode = self.heuristic_mode(name)
        if mode == "auto":
            return name not in DEFAULT_OFF_HEURISTICS
        return mode == "on"

    def with_heuristics(self, heuristics: Mapping[str, Union[bool, str]]) -> SolverTuning:
        """A copy with the ``Model.solve(heuristics=...)`` switches applied.

        Keys are :data:`HEURISTIC_KEYS`; values ``True``/``"on"``, ``False``/``"off"``
        or ``"auto"``. An unknown key or value raises ``ValueError``, naming the
        valid ones, rather than being ignored.
        """
        if not isinstance(heuristics, Mapping):
            raise TypeError(f"heuristics must be a dict, got {type(heuristics).__name__}")
        changes = {}
        for key, val in heuristics.items():
            key = canonical_heuristic_key(key)
            if key not in HEURISTIC_KEYS:
                raise ValueError(
                    f"unknown heuristic {key!r}; valid names: {', '.join(HEURISTIC_KEYS)}"
                )
            if val is True:
                mode = "on"
            elif val is False:
                mode = "off"
            elif isinstance(val, str) and val in _HEUR_MODES:
                mode = val
            else:
                raise ValueError(
                    f"heuristics[{key!r}] must be True, False or one of {_HEUR_MODES}, got {val!r}"
                )
            changes[f"heur_{key}"] = mode
        return self.replace(**changes)

    def replace(self, **changes) -> SolverTuning:
        """Return a copy with ``changes`` applied (validated)."""
        valid = {f.name for f in fields(self)}
        bad = set(changes) - valid
        if bad:
            raise TypeError(f"unknown SolverTuning field(s): {sorted(bad)}")
        return SolverTuning(**{**{f.name: getattr(self, f.name) for f in fields(self)}, **changes})


# Published for the duration of a solve_model() call; relaxer read sites consult
# current() instead of os.environ. Default None -> current() reads env fresh.
_current: ContextVar[SolverTuning | None] = ContextVar("discopt_solver_tuning", default=None)


def current() -> SolverTuning:
    """The active :class:`SolverTuning` (a fresh env-resolved one outside a solve)."""
    active = _current.get()
    return active if active is not None else SolverTuning()


def set_current(tuning: SolverTuning | None):
    """Publish ``tuning`` (or a fresh env-resolved one) as active; returns the token."""
    return _current.set(tuning if tuning is not None else SolverTuning())


def enter_scope(tuning: SolverTuning | None):
    """Publish ``tuning`` for a solve scope, **inheriting** the active context when
    ``tuning`` is ``None``; returns the token to hand to :func:`reset_current`.

    This is the difference between "no override was requested" and "override with
    env defaults". :func:`set_current` cannot express the former — ``None`` there
    means *a fresh env-resolved instance* — so the solve boundary used to overwrite
    whatever a caller had installed with :func:`set_current`, discarding it in
    silence (issue #1117). The precedence here is explicit ``tuning=`` kwarg >
    ambient context > environment defaults, which is what a caller reading

    .. code-block:: python

        token = solver_tuning.set_current(tuning)
        try:
            m.solve()
        finally:
            solver_tuning.reset_current(token)

    already expects. Nested solves inherit the outer scope for the same reason.
    """
    active = _current.get()
    if tuning is not None:
        return _current.set(tuning)
    return _current.set(active if active is not None else SolverTuning())


def reset_current(token) -> None:
    _current.reset(token)


#: The ROLE-1 deadline (``perf_counter`` epoch) of the innermost live
#: ``solve_model``, or ``None`` outside a solve / for an uncapped one (#1371).
#:
#: Defined here rather than in ``solver.py`` so a sub-solver backend can read it
#: without importing the orchestrator (#2120): ``solver._ROLE1_DEADLINE`` is this
#: same object, and ``solve_model`` is still the only writer. A ``ContextVar`` so two
#: concurrent solves never read each other's wall (see the note at its use in
#: ``solver.py``). ``perf_counter``, not ``monotonic``.
ROLE1_DEADLINE: ContextVar[Optional[float]] = ContextVar("_ROLE1_DEADLINE", default=None)


#: The heuristics-first phase's per-completion wall cap (#2770), or ``None``.
#: ``solver._heur_first_try`` runs each phase heuristic with ``deterministic=True``
#: and its own deadline published as :data:`ROLE1_DEADLINE`, so every sub-NLP's own
#: ``max_wall_time`` is swapped for what is left of the heuristic (#2120, #2491). A
#: heuristic that completes many assignments, one sub-NLP each (the LP feasibility
#: pump), then spends its whole share on the first one that cannot be completed. Set
#: only by the phase (``DISCOPT_HEUR_FIRST_COMPLETION_CAP``), and read only through
#: :func:`phase_completion_deadline`, so a solve under ``deterministic`` never sees it.
PHASE_COMPLETION_CAP: ContextVar[Optional[float]] = ContextVar(
    "_PHASE_COMPLETION_CAP", default=None
)


@contextmanager
def phase_completion_deadline(cap: Optional[float]):
    """Narrow :data:`ROLE1_DEADLINE` to ``now + min(cap, PHASE_COMPLETION_CAP)`` for one
    completion sub-NLP, when the heuristics-first phase set a cap (#2770). Never widens
    it; a no-op outside the phase, so a solve under ``deterministic`` keeps #2120's
    contract. ``cap`` is the call site's own per-completion cap (``None``: none)."""
    phase = PHASE_COMPLETION_CAP.get()
    if phase is None:
        yield
        return
    c = phase if cap is None else min(float(cap), phase)
    until = time.perf_counter() + max(0.0, c)
    outer = ROLE1_DEADLINE.get()
    if outer is not None and outer < until:
        until = outer
    tok = ROLE1_DEADLINE.set(until)
    try:
        yield
    finally:
        ROLE1_DEADLINE.reset(tok)


def deterministic_active() -> bool:
    """Whether ``deterministic`` is on for the active scope.

    Cheap on the hot path: outside a solve scope it reads the one env var rather
    than building a whole env-resolved :class:`SolverTuning` per NLP call.
    """
    active = _current.get()
    if active is not None:
        return bool(active.deterministic)
    return _env_flag("DISCOPT_DETERMINISTIC", default=False)


#: Smallest wall a sub-solve is handed when the role-1 deadline has (nearly) run
#: out. Only reachable when role-1 *binds*, where ``deterministic`` promises nothing.
_SUBSOLVE_WALL_FLOOR_S = 1e-3


def subsolve_wall_seconds(seconds: Optional[float]) -> Optional[float]:
    """The wall clock a single sub-solve (one NLP) may run for (#2120).

    Off ``deterministic``, ``seconds`` is returned unchanged. Under
    ``deterministic`` the caller's per-solve cap is a **role-2** budget: "a fixed
    number of seconds handed to a stage" (the field docstring). That covers the
    3 s per-start cap in ``continuous_multistart``, the 30 s per-node cap and the
    4 s seed-relaxation cap. Such a cap is replaced by the ROLE-1 remainder, so the
    sub-solve still stops at the user's ``time_limit`` and can never overrun it.

    With no role-1 deadline (an uncapped solve, or a backend called outside
    ``solve_model``) the caller's cap is returned **unchanged**. There it is the
    only stall backstop left, and removing it would let one stalled NLP run without
    any bound. A deterministic solve without a ``time_limit`` therefore still
    reproduces only while no per-solve cap binds; give it a ``time_limit`` to get
    the stronger guarantee.

    Why it has to happen at the sub-solve and not at the stage: the stage deadlines
    were already routed through ``solver._role2_deadline``, but each NLP inside the
    stage was still handed ``max_wall_time=min(3.0, remaining)``, and POUNCE times
    that itself, in Rust. On a stalled CI runner one such cap bound, the NLP returned
    a different point, and the incumbent moved by ~1e-8 at an identical node count
    (#2120). Measured locally by shrinking every 3 s cap to 2 ms: the
    ``test_1513`` dispersion solve returned ``1.0717967670184763``, bit-identical to
    the value CI's coverage lane reported in run 41264123265, instead of the
    reproducible ``1.071796754113688``.
    """
    if not deterministic_active():
        return seconds
    deadline = ROLE1_DEADLINE.get()
    if deadline is None or not math.isfinite(deadline):
        return seconds
    import time

    return max(_SUBSOLVE_WALL_FLOOR_S, deadline - time.perf_counter())


def subsolve_wall_options(options: dict, key: str = "max_wall_time") -> dict:
    """:func:`subsolve_wall_seconds` applied to an options dict, **in place**.

    Under ``deterministic`` the ``key`` entry becomes the role-1 remainder (kept as
    it is when there is no role-1 deadline). A dict without ``key``, or with
    ``None`` there, is left alone: the backend's built-in wall default, if any, is
    the backend's concern. Returns ``options`` for chaining.
    """
    if options.get(key) is None or not deterministic_active():
        return options
    wall = subsolve_wall_seconds(float(options[key]))
    if wall is not None:
        options[key] = wall
    return options


#: The role-1 budget at which every role-2 sub-budget saturates (#1153).
#:
#: Not a new number. It is the reference the root OBBT grant already carries —
#: ``min(min(max(time_limit * 0.1, 2.0), 15.0), _remaining_budget())`` ceilings at
#: 15 s, i.e. at ``time_limit = 150`` — and it is the LOOSEST of the ceilings the
#: sibling root stages carry (the 0.25-fraction presolve grant ceilings at 30 s /
#: 120 s, the 0.2-fraction convexity grant at 20 s / 100 s, the 0.15-fraction NBT
#: grant at 30 s / 200 s). Taking the loosest is the conservative direction for a
#: change that moves the default path: it caps the stages written without a
#: ceiling at the point their already-ceilinged siblings stop, and nowhere tighter.
ROLE2_SATURATION_S = 150.0


def saturate_role2(seconds: float, frac: float) -> float:
    """Cap a role-2 sub-budget carved as ``frac`` of ``time_limit`` (#1153).

    ``seconds`` is what the site computed; ``frac`` is the fraction of
    ``time_limit`` it was carved from. The cap is the value that carve reaches at
    a :data:`ROLE2_SATURATION_S` role-1 budget, so the grant *saturates* instead
    of tracking the caller's budget upward forever.

    Why saturation and not merely "a fraction". A fraction is monotone in
    ``time_limit`` but not harmless: a root stage whose grant keeps growing keeps
    separating cuts, and every subsequent node LP carries them, so the per-node
    cost rises with the caller's budget and the tree the remaining budget can
    cover *shrinks*. #1153 measured the end of that: ``nvs19`` at 30 s reached
    -1098.2 over 38 403 nodes and at 60 s reached -1001.2 over 7 619 — a worse
    answer from twice the budget. Saturating the carve makes every second granted
    beyond :data:`ROLE2_SATURATION_S` go to the search.

    Default-off behind ``SolverTuning.budget_saturation`` (bound-changing,
    CLAUDE.md §5); with the flag off this returns ``seconds`` unchanged, so the
    legacy path is byte-identical.

    Sound either way: every site this guards is optional *tightening*, and a
    truncated tightening pass yields a weaker relaxation, never an invalid one.
    """
    if not current().budget_saturation:
        return float(seconds)
    return min(float(seconds), float(frac) * ROLE2_SATURATION_S)


#: The share of the REMAINING budget an optional root primal heuristic must fit
#: inside before it may start, under ``SolverTuning.heuristic_entry_share``
#: (#1153). 1.0 is the legacy rule — "it may consume everything" — which is what
#: lets a 6.4 s feasibility pump be admitted into an 8 s remainder and collapse
#: the tree from 7 nodes to 3.
HEURISTIC_ENTRY_SHARE = 0.25


def heuristic_entry_share() -> float:
    """The budget share a finder-role heuristic must fit in (#1153).

    Returns ``1.0`` — the legacy rule, byte-identical — unless
    ``SolverTuning.heuristic_entry_share`` is on.
    """
    return HEURISTIC_ENTRY_SHARE if current().heuristic_entry_share else 1.0
