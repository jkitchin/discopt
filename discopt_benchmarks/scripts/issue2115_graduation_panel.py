#!/usr/bin/env python3
"""Graduation panel for the #2115 / #2142 LP-layer flags (``--flag``):

* ``DISCOPT_NS_PROJECT`` -- exact dual projection as the last rung of the MILP
  driver's node NS bound (default; graduated 2026-11-03);
* ``DISCOPT_SUBTOL_NOISE_GLOBAL`` -- the #1595 sub-``tol`` noise test measured
  against ``‖a_j‖₁·‖y‖∞`` (the scale of ``y``'s error), not only a column's own
  terms;
* ``DISCOPT_NODE_LP_SLACK_RETRY`` (#2202) -- an undecided spatial-kernel node LP
  is re-solved once from the sign-matched slack basis;
* ``DISCOPT_LP_DUAL_REBUILD`` (#2142, retired by its panel) -- at the warm
  dual's empty-ratio-test exit, refactorize and tolerate a leaving row within
  ``1e-7(1+|bound|)`` instead of handing the LP to the cold primal. Run it with
  ``--deterministic --max-nodes N --assert-unfired-identical``: an instance on
  which ``DualRebuilds`` is 0 in the ON arm executed the same code as OFF, so
  (when neither arm reached the wall backstop) its status, objective, bound and
  node count must be bit-identical.

The CLAUDE.md §5 differential panel for a bound-changing gate: flag ON vs OFF,
requiring BOTH

  1. *cert-clean* -- no incumbent past its reference optimum, no dual bound
     crossing that optimum or its own incumbent, no certification regression
     (``gap_certified=True`` OFF must not become False ON), no objective drift
     between two arms that both certified, and every incumbent independently
     feasibility-verified against the pristine model (false-primal screen); AND
  2. *net-positive* -- measurably helpful: certified-instance count, dual bound,
     node count / wall, reported per instance and in total.

**Proving the mechanism fired (CLAUDE.md §6).** Each solve runs under
``DISCOPT_PROFILE=1`` bracketed by ``profile_reset_py``/``profile_counters_py``.
For ``DISCOPT_NS_PROJECT``, ``NodeNsProjectRescue`` on the ON arm counts node bounds
the projection produced where every other rung abstained; for
``DISCOPT_SUBTOL_NOISE_GLOBAL``, ``SubtolPivots`` OFF minus ON counts noise-driven
pivots no longer taken. The panel exits 2 (inconclusive) if the mechanism never
fired over the whole panel.

Arms run in separate processes (the flag is a Rust ``OnceLock``, read once per
process), interleaved per instance with the order alternating by index (rule 9).

Corpus: the vendored ``python/tests/data/minlplib_nl`` plus any ``--extra-dir``
(MINLPLib ``.nl`` files fetched from minlplib.org). Oracle: ``--solu`` (MINLPLib
``minlplib.solu``, ``=opt=`` lines) with ``docs/dev/data/cert-optima.json`` as
fallback.

The panel emulates the default install: ``deterministic=False`` (the route a user
gets, and the one on which the m6/m7 class reaches the MILP driver) and
``pyscipopt`` blocked (it is not a dependency; with it importable the #2069
confirmation goes to SCIP and the in-house driver barely runs).

Usage::

    python -u discopt_benchmarks/scripts/issue2115_graduation_panel.py [--flag F] \\
        --time-limit 45 --solu minlplib.solu --extra-dir <dir> --jobs 2

Exit codes: 0 = PASS (cert-clean and the projection fired), 2 = cert-clean but
never fired, 1 = any violation or zero executed assertions.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
_REPO = _SCRIPTS.parent.parent
_NL_DIR = _REPO / "python" / "tests" / "data" / "minlplib_nl"
_OPTIMA = _REPO / "docs" / "dev" / "data" / "cert-optima.json"

_TOL_REL = 1e-4
_TOL_ABS = 1e-6
#: Per-flag panel configuration. ``fired(off, on)`` counts what the flag's mechanism
#: did on one instance (summed for the anti-vacuity check, §6), ``ran(off, on)``
#: says whether the ON arm executed a different code path at all (a bound change
#: on an instance where it did not is time-limit noise), ``leak(off)`` must be 0
#: (the OFF arm honoured the flag).
_FLAGS = {
    # The HiGHS MILP configuration umbrella (graduated on the 120-row MILP population)
    # on the MINLP corpus, where the MILP engine solves OA / decomposition masters:
    # review of #2220 (a 2.2x slowdown on a convex-MINLP OA test). The counters are
    # the umbrella's LP-level members, chosen by measurement: on cvxnonsep_psig40r
    # (2026-11-15) `SubtolLadderTried`, `DualPrepRepriced` and `HighsSepaCutoffBox`
    # fire with it on and are 0 with it off, while `MilpPresolveRuns` /
    # `RootHighsPropagated` are 0 in both arms there (the OA masters skip that path).
    "DISCOPT_HIGHS_CONFIG": {
        "fired": lambda off, on: (
            on["SubtolLadderTried"] + on["DualPrepRepriced"] + on["HighsSepaCutoffBox"]
        ),
        "ran": lambda off, on: (
            on["SubtolLadderTried"] + on["DualPrepRepriced"] + on["HighsSepaCutoffBox"] > 0
        ),
        "leak": lambda off: (
            off["SubtolLadderTried"] + off["DualPrepRepriced"] + off["HighsSepaCutoffBox"]
        ),
        "show": ("SubtolLadderTried", "DualPrepRepriced"),
    },
    # highs-parity S3 (2026-11-15, graduated default-ON on the MILP population): after
    # a cost-perturbed dual, clean up on the true costs with the primal phase 2 first,
    # as HiGHS does. `DualCostPerturbPrimalCleanup` counts the clean-ups it decided;
    # any OFF is a leak. `DualCostPerturbAttempts` shows how often the perturbed route ran.
    "DISCOPT_LP_PERTURB_PRIMAL_CLEANUP": {
        "fired": lambda off, on: on["DualCostPerturbPrimalCleanup"],
        "ran": lambda off, on: on["DualCostPerturbAttempts"] > 0,
        "leak": lambda off: off["DualCostPerturbPrimalCleanup"],
        "show": ("DualCostPerturbAttempts", "DualCostPerturbPrimalCleanup"),
    },
    # HiGHS's incremental / row-wise PRICE in the primal simplex (restored 2026-11-14
    # for a re-panel under the revised bar 2). It runs on every primal pivot whose
    # reduced costs are updated from the pivot row, counted by the row-price arm used.
    "DISCOPT_LP_PRIMAL_INCR_PRICING": {
        "fired": lambda off, on: on["PrimalRowPriceSparse"] + on["PrimalRowPriceDense"],
        "ran": lambda off, on: on["PrimalRowPriceSparse"] + on["PrimalRowPriceDense"] > 0,
        "leak": lambda off: off["PrimalRowPriceSparse"] + off["PrimalRowPriceDense"],
        "show": ("PrimalRowPriceSparse", "PrimalIncrDriftReprice"),
    },
    # Primal pricing skips a fixed nonbasic column (`lb == ub`) whose reduced cost
    # has an improving sign; `PrimalFixedNotPriced` counts each such column left
    # out, so any OFF is a leak. `SubtolLadderTried` shows the #1953 hand-offs.
    "DISCOPT_LP_PRIMAL_SKIP_FIXED": {
        "fired": lambda off, on: on["PrimalFixedNotPriced"],
        "ran": lambda off, on: on["PrimalFixedNotPriced"] > 0,
        "leak": lambda off: off["PrimalFixedNotPriced"],
        "show": ("PrimalFixedNotPriced", "WarmSubtolRepair"),
    },
    # #2212: the engine's last-resort logical-basis dual. It runs only on an engine
    # entry's `Numerical` verdict, so `LpLogicalRescueAttempts` ON is where it ran and
    # any attempt OFF is a leak; `LpLogicalRescueDecided` counts the LPs it decided.
    "DISCOPT_LP_LOGICAL_DUAL_RESCUE": {
        "fired": lambda off, on: on["LpLogicalRescueDecided"],
        "ran": lambda off, on: on["LpLogicalRescueAttempts"] > 0,
        "leak": lambda off: off["LpLogicalRescueAttempts"],
        "show": ("LpLogicalRescueAttempts", "LpLogicalRescueDecided"),
    },
    # The Rust std-form LP engine's retry of a numerical breakdown on an exact
    # equilibration (`lp_std_engine.RUST_EQUIL_RETRY_STATS`, Python-side). It runs only
    # on a `numerical` exit, so `LpStdEquilRetryAttempts` ON is where it ran and any
    # attempt OFF is a leak; `LpStdEquilRetryDecided` counts the LPs it decided.
    "DISCOPT_LP_STD_EQUIL_RETRY": {
        "fired": lambda off, on: on["LpStdEquilRetryDecided"],
        "ran": lambda off, on: on["LpStdEquilRetryAttempts"] > 0,
        "leak": lambda off: off["LpStdEquilRetryAttempts"],
        "show": ("LpStdEquilRetryAttempts", "LpStdEquilRetryDecided"),
    },
    # #2684: dominated duplicate columns of a presolved HiGHS ``solve_lp_std`` pass are
    # fixed and priced (``lp_duplicate_columns.DUP_COLS_STATS``, Python-side).
    # `LpDupColsReduced` ON is where it ran; `LpDupColsLifted` counts answers it
    # returned (priced out and lifted); any reduction OFF is a leak.
    "DISCOPT_LP_DUPLICATE_COLUMNS": {
        "fired": lambda off, on: on["LpDupColsLifted"],
        "ran": lambda off, on: on["LpDupColsReduced"] > 0,
        "leak": lambda off: off["LpDupColsReduced"],
        "show": ("LpDupColsReduced", "LpDupColsLifted"),
    },
    # #2684: presolved ``HighsEngine`` LP runs switch off HiGHS's dependent-equations rule
    # (``lp_std_engine.HIGHS_LP_STATS``). `HighsLpDepEqOff` ON counts the runs it applied
    # to; any OFF is a leak. Every such run is "fired": whether it changed the answer is
    # what the ON/OFF comparison measures.
    "DISCOPT_LP_HIGHS_SKIP_DEPENDENT_EQ": {
        "fired": lambda off, on: on["HighsLpDepEqOff"],
        "ran": lambda off, on: on["HighsLpDepEqOff"] > 0,
        "leak": lambda off: off["HighsLpDepEqOff"],
        "show": ("HighsLpDepEqOff", "LpDupColsReduced"),
    },
    # #2236: a cold primal solve refused by the final audit on a bounds excursion is
    # re-optimized warm by the dual from the refused basis (``DISCOPT_LP_PRIMAL_DUAL_CLEANUP``,
    # `lp/simplex/primal.rs` + `dual.rs::bounds_refusal_dual_cleanup`). Only a rescue
    # (an audited `Optimal` replacing the `Numerical`) can change the search; OFF the
    # hook never runs, so any attempt OFF is a leak.
    "DISCOPT_LP_PRIMAL_DUAL_CLEANUP": {
        "fired": lambda off, on: on["PrimalDualCleanupRescues"],
        "ran": lambda off, on: on["PrimalDualCleanupAttempts"] > 0,
        "leak": lambda off: off["PrimalDualCleanupAttempts"],
        "show": ("PrimalDualCleanupAttempts", "PrimalDualCleanupRescues"),
    },
    "DISCOPT_NS_PROJECT": {
        "fired": lambda off, on: on["NodeNsProjectRescue"],
        "ran": lambda off, on: on["NodeNsProjectTry"] > 0,
        "leak": lambda off: off["NodeNsProjectTry"],
        "show": ("NodeNsAbstain", "NodeNsProjectRescue"),
    },
    # #2705: the basis-guided retry of a projection that failed `Singular`. It runs
    # only where the first projection failed, so any try in the OFF arm is a leak.
    "DISCOPT_NS_PROJECT_BASIS": {
        "fired": lambda off, on: on["NodeNsProjectBasisRescue"],
        "ran": lambda off, on: on["NodeNsProjectBasisTry"] > 0,
        "leak": lambda off: off["NodeNsProjectBasisTry"],
        "show": ("NodeNsAbstain", "NodeNsProjectSingular", "NodeNsProjectBasisRescue"),
    },
    # #2115 follow-up: the sub-`tol` noise test measured against `‖a_j‖₁·‖y‖∞`.
    # Its effect is a noise-driven sub-`tol` pivot (and the `Numerical` verdict
    # it ends in) NOT taken, so it fires where the OFF arm's count exceeds ON's.
    "DISCOPT_SUBTOL_NOISE_GLOBAL": {
        "fired": lambda off, on: max(0, off["SubtolPivots"] - on["SubtolPivots"]),
        "ran": lambda off, on: (
            off["SubtolPivots"] != on["SubtolPivots"]
            or off["LpVerdictNumerical"] != on["LpVerdictNumerical"]
        ),
        "leak": lambda off: 0,
        "show": ("SubtolPivots", "LpVerdictNumerical"),
    },
    # #2142 B: RETIRED by this panel (docs/dev/data/2142-flag-panel/); the build no
    # longer has the DualRebuild* counters, so a fresh run reports them missing.
    # Kept so ``--rows`` re-derives the recorded verdict.
    # The rebuild path is entered only ON (``tolerated`` is empty OFF), so
    # any ``DualRebuilds`` OFF is a leak and ``DualRebuilds`` ON is where it ran.
    "DISCOPT_LP_DUAL_REBUILD": {
        "fired": lambda off, on: on["DualRebuilds"],
        "ran": lambda off, on: on["DualRebuilds"] > 0,
        "leak": lambda off: off["DualRebuilds"],
        "show": ("DualRebuilds", "DualRebuildOptimal"),
    },
    # #2142 item 3: SCIP's branching-point rule in the native spatial kernel
    # (``spatial_clamp`` / ``spatial_midpull_reldomtrig``). RETIRED by its panel
    # (docs/dev/data/2142-branching/, performance-plan §107); the build no longer
    # has the SpatialSplit* counters. Kept so ``--rows`` re-derives the verdict.
    # Only a spatial split whose point the rule moved can change the search, so
    # ``SpatialSplitMoved`` ON is where it ran; OFF it must be 0.
    "DISCOPT_SPATIAL_BRANCH_CLAMP": {
        "fired": lambda off, on: on["SpatialSplitMoved"],
        "ran": lambda off, on: on["SpatialSplitMoved"] > 0,
        "leak": lambda off: off["SpatialSplitMoved"],
        "show": ("SpatialSplits", "SpatialSplitMoved"),
    },
    # #2142: SCIP's violation measure for the kernel's spatial score
    # (``spatial_viol_scip``, performance-plan §108). RETIRED by its panel
    # (docs/dev/data/2142-branching-var/); the build no longer has the
    # SpatialViolScip* counters. Kept so ``--rows`` re-derives the verdict.
    # Only a pick whose column
    # differs from the #1970 rule's can change the search, so
    # ``SpatialViolScipChanged`` ON is where it ran; OFF both counters must be 0.
    "DISCOPT_SPATIAL_VIOL_SCIP": {
        "fired": lambda off, on: on["SpatialViolScipChanged"],
        "ran": lambda off, on: on["SpatialViolScipChanged"] > 0,
        "leak": lambda off: off["SpatialViolScipPicks"],
        "show": ("SpatialViolScipPicks", "SpatialViolScipChanged"),
    },
    # #2142: learned dual-proof (Farkas) rows in the native spatial kernel
    # (``dual_proof_propagation``, performance-plan §112). A learned row changes the
    # search only through propagation, so ``DualProofTightenings`` /
    # ``DualProofFathoms`` ON is where it ran (a fallback LP or a stored row that
    # never tightens leaves the tree bit-identical); ``DualProofLearned`` is the
    # per-instance count of rows learned. OFF every counter must be 0.
    "DISCOPT_DUAL_PROOF_PROPAGATION": {
        "fired": lambda off, on: on["DualProofLearned"],
        "ran": lambda off, on: on["DualProofTightenings"] + on["DualProofFathoms"] > 0,
        "leak": lambda off: off["DualProofRays"],
        "show": ("DualProofLearned", "DualProofTightenings"),
    },
    # #2142 §114: exact integer-bound rounding in the spatial kernel's propagation
    # (``DISCOPT_INT_ROUND_EXACT``). RETIRED at its entry test (performance-plan §114,
    # docs/dev/data/2142-hull-empty/); the build no longer has the IntRoundExactSnaps
    # counter. Kept so ``--rows`` re-derives the verdict. It changes the search only
    # where it snaps a bound the legacy rule kept, so ``IntRoundExactSnaps`` ON is
    # where it ran; OFF it must be 0.
    "DISCOPT_INT_ROUND_EXACT": {
        "fired": lambda off, on: on["IntRoundExactSnaps"],
        "ran": lambda off, on: on["IntRoundExactSnaps"] > 0,
        "leak": lambda off: off["IntRoundExactSnaps"],
        "show": ("IntRoundExactSnaps",),
    },
    # #2142 §115: the homogenized hull of nonconvex polynomial GDP disjunct rows
    # (``DISCOPT_HULL_EXACT_PERSPECTIVE``). It acts only inside the GDP hull lowering,
    # which a ``.nl`` instance never reaches (the format carries no disjunction), so on
    # this corpus it cannot run: ``ran`` is False everywhere and
    # ``--assert-unfired-identical`` asserts every instance bit-identical ON vs OFF.
    # The GDP parity panel (issue1917_gdp_flag_panel.py) is where it fires.
    "DISCOPT_HULL_EXACT_PERSPECTIVE": {
        "fired": lambda off, on: 0,
        "ran": lambda off, on: False,
        "leak": lambda off: 0,
        "show": ("LpVerdictNumerical", "SubtolPivots"),
    },
    # #2168: the column-eliminating presolve of the native kernel's spec
    # (``DISCOPT_KERNEL_PRESOLVE``). RETIRED on its GDP parity / cstr panels
    # (docs/dev/data/2168-kernel-presolve/; code on branch archive/2168-kernel-presolve);
    # kept so ``--rows`` re-derives the corpus verdict. Its counters were
    # ``discopt.solver.KERNEL_PRESOLVE_STATS``, exported by the runner under the
    # names below (absent on a discopt without it). ``KernelPresolveApplied`` ON is where the main
    # kernel call saw a reduced spec (anything else ran OFF's code: a kernel-free
    # route, or the presolve declined); OFF the presolve must never be called.
    "DISCOPT_KERNEL_PRESOLVE": {
        "fired": lambda off, on: on["KernelPresolveEliminated"],
        "ran": lambda off, on: on["KernelPresolveApplied"] > 0,
        "leak": lambda off: off["KernelPresolveCalls"],
        "show": ("KernelPresolveApplied", "KernelPresolveEliminated"),
    },
    # #2202: re-solve an undecided spatial-kernel node LP once from the sign-matched
    # slack basis (``DISCOPT_NODE_LP_SLACK_RETRY``). It runs only where a node LP
    # ended ``Numerical``/``IterLimit``, so ``NodeLpSlackRetry`` ON is where it ran
    # and ``NodeLpSlackRetryDecided`` ON is what it changed; OFF both must be 0.
    "DISCOPT_NODE_LP_SLACK_RETRY": {
        "fired": lambda off, on: on["NodeLpSlackRetryDecided"],
        "ran": lambda off, on: on["NodeLpSlackRetryDecided"] > 0,
        "leak": lambda off: off["NodeLpSlackRetry"],
        "show": ("NodeLpSlackRetry", "NodeLpSlackRetryDecided"),
    },
    # #2211: the #956 T2' EXPAND-free re-solve of an undecided cold primal
    # (``DISCOPT_PRIMAL_EXPAND_RESET``, `lp/simplex/primal.rs`). RETIRED by this panel
    # (docs/dev/data/2211-expand-reset/); the build no longer has the ExpandReset*
    # counters. Kept so ``--rows`` re-derives the verdict. The retry ran only
    # after a cold `solve_lp_cols` ended ``Numerical``/``IterLimit``, so
    # ``ExpandResetRetries`` ON is where it ran and ``ExpandResetRescues`` ON (a
    # terminal certificate the first solve lacked) is what it changed. OFF the
    # re-solve's copy is never taken, so ``ExpandResetRetries`` OFF must be 0.
    # (``ExpandResetArmed`` is not used: no code path increments it.)
    "DISCOPT_PRIMAL_EXPAND_RESET": {
        "fired": lambda off, on: on["ExpandResetRescues"],
        "ran": lambda off, on: on["ExpandResetRescues"] > 0,
        "leak": lambda off: off["ExpandResetRetries"],
        "show": ("ExpandResetRetries", "ExpandResetRescues"),
    },
    # #2212: the cold LP path tries the dual simplex from a sign-matched logical
    # basis before the cold primal (``DISCOPT_LP_LOGICAL_DUAL_COLD``,
    # `lp/simplex/cold_dual.rs`). RETIRED by its panels (three in-repo corpus panels
    # and the QPLIB whole-solve panel, docs/dev/data/2212-cold-path/panel/: cert-clean,
    # not net-positive); the build no longer has the LogicalDualCold* counters. Kept so
    # ``--rows`` re-derives the verdict. An attempt that is not certified falls back to the
    # unchanged primal, so only a certified attempt (``OwnDecided`` + ``AugDecided``)
    # can change the search; OFF, no attempt is ever made.
    "DISCOPT_LP_LOGICAL_DUAL_COLD": {
        "fired": lambda off, on: on["LogicalDualColdOwnDecided"] + on["LogicalDualColdAugDecided"],
        "ran": lambda off, on: (
            on["LogicalDualColdOwnDecided"] + on["LogicalDualColdAugDecided"] > 0
        ),
        "leak": lambda off: off["LogicalDualColdAttempts"],
        "show": ("LogicalDualColdAttempts", "LogicalDualColdOwnDecided"),
    },
}
_CTRS = (
    # DISCOPT_HIGHS_CONFIG.
    "SubtolLadderTried",
    "DualPrepRepriced",
    "HighsSepaCutoffBox",
    # DISCOPT_LP_PERTURB_PRIMAL_CLEANUP.
    "DualCostPerturbAttempts",
    "DualCostPerturbPrimalCleanup",
    # DISCOPT_LP_PRIMAL_INCR_PRICING.
    "PrimalRowPriceSparse",
    "PrimalRowPriceDense",
    "PrimalIncrDriftReprice",
    "PrimalIncrExactRecheck",
    # DISCOPT_LP_PRIMAL_SKIP_FIXED.
    "PrimalFixedNotPriced",
    "WarmSubtolRepair",
    # #2236 DISCOPT_LP_PRIMAL_DUAL_CLEANUP.
    "PrimalDualCleanupAttempts",
    "PrimalDualCleanupPrepRefused",
    "PrimalDualCleanupRescues",
    "PrimalDualCleanupValueRejected",
    "PrimalDualCleanupProjectedAccepts",
    # #2212 DISCOPT_LP_LOGICAL_DUAL_RESCUE (and the spatial kernel's own retry).
    "LpLogicalRescueAttempts",
    "LpLogicalRescueDecided",
    "NodeLpSlackRetry",
    "NodeNsProjectTry",
    "NodeNsProjectRescue",
    "NodeNsProjectSingular",
    "NodeNsProjectBasisTry",
    "NodeNsProjectBasisRescue",
    "NodeNsAbstain",
    "SubtolPivots",
    "LpVerdictNumerical",
    "WarmSubtolRepairFailed",
    "UnboundedRejectObjective",
    "DualRebuilds",
    "DualRebuildCleared",
    "DualRebuildTolerated",
    "DualRebuildBails",
    "DualRebuildOptimal",
    "DualRebuildAuditFail",
    "SpatialSplits",
    "SpatialSplitMoved",
    "SpatialViolScipPicks",
    "SpatialViolScipChanged",
    "DualProofRays",
    "DualProofGlobalLps",
    "DualProofLearned",
    "DualProofTightenings",
    "DualProofFathoms",
    "IntRoundExactSnaps",
    "KernelPresolveCalls",
    "KernelPresolveApplied",
    "KernelPresolveEliminated",
    "NodeLpSlackRetry",
    "NodeLpSlackRetryDecided",
    "ExpandResetArmed",
    "ExpandResetRetries",
    "ExpandResetRescues",
    "LogicalDualColdAttempts",
    "LogicalDualColdOwnDecided",
    "LogicalDualColdAugDecided",
    "LogicalDualColdRefused",
    "LogicalDualColdFellBack",
    "LogicalDualColdSkippedRepeat",
    "LpStdEquilRetryAttempts",
    "LpStdEquilRetryDecided",
    # DISCOPT_LP_DUPLICATE_COLUMNS.
    "LpDupColsCalls",
    "LpDupColsReduced",
    "LpDupColsLifted",
    # DISCOPT_LP_HIGHS_SKIP_DEPENDENT_EQ.
    "HighsLpDepEqOff",
)
_FLAG = "DISCOPT_NS_PROJECT"  # set from --flag in main()

_RUNNER = """
import json, sys, time

if sys.argv[4] == "1":
    sys.modules["pyscipopt"] = None  # emulate the default install (no SCIP)
import numpy as np
import discopt
import discopt.modeling as dm
from discopt._rust import profile_counters_py, profile_reset_py
from discopt.modeling.core import ObjectiveSense

path, tl, det = sys.argv[1], float(sys.argv[2]), sys.argv[3] == "1"
max_nodes = int(sys.argv[5])
kw = {"max_nodes": max_nodes} if max_nodes > 0 else {}
if path.endswith(".qplib"):  # #2212: QPLIB instances, read natively
    from discopt.interfaces import qplib as _qplib

    model = _qplib.to_model(_qplib.read_qplib(path))
else:
    model = dm.from_nl(path)
profile_reset_py()
t0 = time.perf_counter()
res = model.solve(time_limit=tl, deterministic=det, **kw)
wall = time.perf_counter() - t0
ctrs = dict(profile_counters_py())
# #2168 (retired): the kernel presolve's counters lived in Python; absent now.
import discopt.solver as _solver
_kps = getattr(_solver, "KERNEL_PRESOLVE_STATS", None)
if _kps is not None:
    ctrs["KernelPresolveCalls"] = _kps["calls"]
    ctrs["KernelPresolveApplied"] = _kps["applied"]
    ctrs["KernelPresolveEliminated"] = _kps["eliminated"]
import discopt.solvers.lp_std_engine as _lse
_ers = getattr(_lse, "RUST_EQUIL_RETRY_STATS", None)
if _ers is not None:
    ctrs["LpStdEquilRetryAttempts"] = _ers["attempts"]
    ctrs["LpStdEquilRetryDecided"] = _ers["decided"]
import discopt.solvers.lp_duplicate_columns as _ldc
_dcs = getattr(_ldc, "DUP_COLS_STATS", None)
if _dcs is not None:
    ctrs["LpDupColsCalls"] = _dcs["calls"]
    ctrs["LpDupColsReduced"] = _dcs["reduced"]
    ctrs["LpDupColsLifted"] = _dcs["lifted"]
_hls = getattr(_lse, "HIGHS_LP_STATS", None)
if _hls is not None:
    ctrs["HighsLpDepEqOff"] = _hls["dep_eq_rule_off"]

verified = None
if res.x:
    from discopt._relax.primal_heuristics import passes_false_primal_screen
    from discopt._tape_nlp_evaluator import build_evaluator

    def _jax_evaluator():
        from discopt._relax.nlp_evaluator import cached_evaluator
        return cached_evaluator(model)

    ev = build_evaluator(model, _jax_evaluator)
    flat = []
    for v in model._variables:
        flat.extend(np.asarray(res.x[v.name], dtype=float).ravel().tolist())
    verified = bool(passes_false_primal_screen(ev, np.asarray(flat, dtype=float)))

minimize = model._objective is None or model._objective.sense == ObjectiveSense.MINIMIZE
out = {
    "module": discopt.__file__,
    "status": str(res.status),
    "objective": res.objective,
    "bound": res.bound,
    "gap_certified": bool(res.gap_certified),
    "nodes": int(res.node_count or 0),
    "wall": wall,
    "verified": verified,
    "minimize": bool(minimize),
    "undecided": (res.solver_stats or {}).get("tree/undecided_nodes"),
}
# CLAUDE.md section 8: a build without a counter reads as "never fired"; record it.
out["missing_counters"] = [k for k in CTRS if k not in ctrs]
for k in CTRS:
    out[k] = int(ctrs.get(k, 0))
print("PANELJSON " + json.dumps(out), flush=True)
""".replace("CTRS", repr(_CTRS))


def _solve_once(
    path: Path,
    flag: str,
    time_limit: float,
    deterministic: bool,
    block_scip: bool,
    max_nodes: int = 0,
) -> dict:
    """One solve with ``<--flag>=flag`` in its own process. Never swallows
    a failure (rule 7): a missing PANELJSON line raises. ``PYTHONHASHSEED`` is
    pinned so two processes with the same flag run the same search."""
    env = {**os.environ, _FLAG: flag, "DISCOPT_PROFILE": "1", "PYTHONHASHSEED": "0"}
    proc = subprocess.run(
        [
            sys.executable,
            "-u",
            "-c",
            _RUNNER,
            str(path),
            str(time_limit),
            "1" if deterministic else "0",
            "1" if block_scip else "0",
            str(max_nodes),
        ],
        capture_output=True,
        text=True,
        timeout=time_limit * 8 + 300,
        env=env,
    )
    for ln in proc.stdout.splitlines():
        if ln.startswith("PANELJSON "):
            return json.loads(ln[len("PANELJSON ") :])
    raise RuntimeError(
        f"{path.stem} [{_FLAG}={flag}] produced no result "
        f"(rc={proc.returncode}): {proc.stderr.strip()[-600:]}"
    )


def _qplib_paths(qdir: Path, n: int) -> list[Path]:
    """QPLIB instances by FILTER, never by name (CLAUDE.md §2): the same selection as
    `throughput_panel.py --corpus qplib`, so the whole-solve panel covers exactly the
    class whose root LPs that panel measured."""
    manifest = qdir / "qplib_manifest.csv"
    if not manifest.exists():
        return sorted(qdir.glob("*.qplib"))
    import pandas as pd

    df = pd.read_csv(manifest)
    q = df[(df.usable_oracle) & (df.n_integral == 0) & (df.nonconvex)].copy()
    q["lift"] = q.obj_quad_nnz + q.con_quad_nnz
    q = q[(q.nvars <= 400) & (q.lift >= 300)].sort_values("lift", ascending=False)
    names = list(q.name)[:n]
    if "QPLIB_1157" in set(q.name) and "QPLIB_1157" not in names:
        names.append("QPLIB_1157")  # #1008's gate probe
    paths = [qdir / "qplib" / f"{nm}.qplib" for nm in names]
    missing = [p for p in paths if not p.exists()]
    assert not missing, f"selected QPLIB instances not found: {missing[:3]}"
    return paths


def _load_optima(solu: str | None) -> dict[str, float]:
    optima: dict[str, float] = {}
    if _OPTIMA.exists():
        optima.update(json.loads(_OPTIMA.read_text()))
    if solu:
        for ln in Path(solu).read_text().splitlines():
            parts = ln.split()
            if len(parts) == 3 and parts[0] == "=opt=":
                optima[parts[1]] = float(parts[2])
    return optima


def _load_best(solu: str | None) -> dict[str, float]:
    """MINLPLib ``=best=`` primal values: unproven optima, but feasible objective
    values, so a valid dual bound can never pass one (a bound check, never an
    incumbent check)."""
    best: dict[str, float] = {}
    if solu:
        for ln in Path(solu).read_text().splitlines():
            parts = ln.split()
            if len(parts) == 3 and parts[0] == "=best=":
                best[parts[1]] = float(parts[2])
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flag", choices=sorted(_FLAGS), default="DISCOPT_NS_PROJECT")
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--solu", default=None)
    ap.add_argument("--extra-dir", default=None)
    ap.add_argument(
        "--qplib-dir",
        default=None,
        help="#2212: add QPLIB instances. With DIR/qplib_manifest.csv, the selection of "
        "docs/dev/data/2212-cold-path/throughput_panel.py (usable oracle, continuous, "
        "nonconvex, nvars <= 400, the --qplib-n largest by lift, plus QPLIB_1157), read "
        "from DIR/qplib/; without one, every DIR/*.qplib. Pass DIR/qplib.solu as --solu.",
    )
    ap.add_argument("--qplib-n", type=int, default=12)
    ap.add_argument(
        "--no-nl-corpus",
        action="store_true",
        help="skip the vendored minlplib_nl corpus (e.g. a QPLIB-only panel)",
    )
    ap.add_argument("--instances", default="")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument(
        "--allow-scip",
        action="store_true",
        help="let the solve import pyscipopt. Off by default: SCIP is not a dependency, "
        "and with it present the #2069 confirmation goes to SCIP and the in-house "
        "MILP driver -- where this flag acts -- barely runs (measured: m6/m7 certify "
        "in both arms, 3/3 replicates).",
    )
    ap.add_argument(
        "--deterministic",
        action="store_true",
        help="solve with deterministic=True. Off by default: on the m6/m7 class that "
        "route never reaches the MILP driver (measured: m6 spends 30 s in 861 spatial "
        "nodes), so it cannot exercise the flag.",
    )
    ap.add_argument(
        "--max-nodes",
        type=int,
        default=0,
        help="node budget per solve (0 = none); with --deterministic it makes a solve a "
        "function of the model, so --time-limit is only a backstop",
    )
    ap.add_argument(
        "--assert-unfired-identical",
        action="store_true",
        help="require status/objective/bound/nodes bit-identical OFF vs ON on every "
        "instance where the mechanism did not run and neither arm reached the wall "
        "backstop (meaningful only with --deterministic and --max-nodes)",
    )
    ap.add_argument(
        "--rows",
        default="",
        help="comma-separated .partial.jsonl files: report from these rows, solve nothing",
    )
    ap.add_argument("--out", default=str(_REPO / "reports" / "issue2115_panel.json"))
    args = ap.parse_args()
    global _FLAG
    _FLAG = args.flag
    cfg = _FLAGS[args.flag]

    optima = _load_optima(args.solu)
    best = _load_best(args.solu)
    paths = [] if args.no_nl_corpus else sorted(_NL_DIR.glob("*.nl"))
    if args.qplib_dir:
        paths += _qplib_paths(Path(args.qplib_dir), args.qplib_n)
    if args.extra_dir:
        paths += sorted(Path(args.extra_dir).glob("*.nl"))
    if args.instances:
        keep = {n.strip() for n in args.instances.split(",") if n.strip()}
        paths = [p for p in paths if p.stem in keep]

    def run(ix_path):
        i, path = ix_path
        order = ("0", "1") if i % 2 == 0 else ("1", "0")
        arms = {
            f: _solve_once(
                path,
                f,
                args.time_limit,
                args.deterministic,
                not args.allow_scip,
                args.max_nodes,
            )
            for f in order
        }
        off, on = arms["0"], arms["1"]
        row = {
            "instance": path.stem,
            "off": off,
            "on": on,
            "load1": os.getloadavg()[0],
            "time_limit": args.time_limit,
        }
        with open(str(args.out) + ".partial.jsonl", "a") as fh:  # survives a crash
            fh.write(json.dumps(row) + "\n")
        shown_off = " ".join(f"{k}={off[k]}" for k in cfg["show"])
        shown_on = " ".join(f"{k}={on[k]}" for k in cfg["show"])
        print(
            f"{path.stem:22s} OFF {off['status']:22s} b={off['bound']} n={off['nodes']} "
            f"{shown_off} | ON {on['status']:22s} b={on['bound']} "
            f"n={on['nodes']} {shown_on} fired={cfg['fired'](off, on)} "
            f"undecided {off.get('undecided')}/{on.get('undecided')} "
            f"wall {off['wall']:.1f}/{on['wall']:.1f} load {row['load1']:.2f}",
            flush=True,
        )
        return row

    if args.rows:
        # Re-derive both bars from rows already written (``.partial.jsonl``), e.g.
        # a panel run in segments; the last row per instance wins.
        by_name: dict[str, dict] = {}
        for fn in args.rows.split(","):
            for ln in Path(fn).read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    by_name[r["instance"]] = r
        rows = [by_name[n] for n in sorted(by_name)]
    else:
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            rows = list(ex.map(run, enumerate(paths)))

    checks = 0
    violations: list[str] = []
    for r in rows:
        name, off, on = r["instance"], r["off"], r["on"]
        ref = optima.get(name)
        for tag, a in (("off", off), ("on", on)):
            checks += 1
            if "/home/user/discopt/" not in a["module"] and str(_REPO) not in a["module"]:
                violations.append(f"{name}[{tag}]: loaded discopt from {a['module']}")
            # Only the counters this flag's probe reads must exist: a retired flag's
            # counters (``DualRebuild*``) are absent from later builds by design.
            missing = [k for k in a.get("missing_counters") or [] if k in cfg["show"]]
            if missing:
                violations.append(f"{name}[{tag}]: build lacks {missing}")
            if a["verified"] is False:
                violations.append(f"{name}[{tag}]: incumbent failed the false-primal screen")
            if a["verified"] is not None:
                checks += 1
            sgn = 1.0 if a["minimize"] else -1.0
            if a["objective"] is not None and a["bound"] is not None:
                checks += 1
                slack = _TOL_REL * max(1.0, abs(a["objective"])) + _TOL_ABS
                if sgn * (a["bound"] - a["objective"]) > slack:
                    violations.append(f"{name}[{tag}]: bound {a['bound']} past incumbent")
            if ref is not None and a["bound"] is not None:
                checks += 1
                slack = _TOL_REL * max(1.0, abs(ref)) + _TOL_ABS
                if sgn * (a["bound"] - ref) > slack:
                    violations.append(f"{name}[{tag}]: bound {a['bound']} past optimum {ref}")
            primal = best.get(name)
            if ref is None and primal is not None and a["bound"] is not None:
                checks += 1
                slack = _TOL_REL * max(1.0, abs(primal)) + _TOL_ABS
                if sgn * (a["bound"] - primal) > slack:
                    violations.append(f"{name}[{tag}]: bound {a['bound']} past =best= {primal}")
            if ref is not None and a["objective"] is not None:
                checks += 1
                slack = _TOL_REL * max(1.0, abs(ref)) + _TOL_ABS
                if sgn * (ref - a["objective"]) > slack:
                    violations.append(f"{name}[{tag}]: incumbent {a['objective']} past {ref}")
        checks += 1
        if off["gap_certified"] and not on["gap_certified"]:
            violations.append(f"{name}: certification lost with the flag ON")
        if off["gap_certified"] and on["gap_certified"]:
            checks += 1
            o0, o1 = off["objective"], on["objective"]
            if abs(o1 - o0) > _TOL_REL * max(1.0, abs(o0)) + _TOL_ABS:
                violations.append(f"{name}: certified objectives differ {o0} vs {o1}")

    # Bound-neutral where the mechanism never ran (CLAUDE.md section 5): the ON arm
    # executed the OFF arm's code, so a deterministic, work-terminated solve must
    # reproduce it exactly. A row where either arm reached the wall backstop is
    # machine-speed dependent and is counted apart, never silently passed.
    identical_checked, identical_skipped_wall = 0, []
    if args.assert_unfired_identical:
        for r in rows:
            name, off, on = r["instance"], r["off"], r["on"]
            if cfg["ran"](off, on):
                continue
            if max(off["wall"], on["wall"]) >= 0.95 * r.get("time_limit", args.time_limit):
                identical_skipped_wall.append(name)
                continue
            identical_checked += 1
            checks += 1
            for k in ("status", "objective", "bound", "nodes"):
                if off[k] != on[k]:
                    violations.append(
                        f"{name}: mechanism did not run but {k} differs "
                        f"(OFF {off[k]!r} vs ON {on[k]!r})"
                    )
    rescued = sum(cfg["fired"](r["off"], r["on"]) for r in rows)
    off_leak = sum(cfg["leak"](r["off"]) for r in rows)
    if off_leak:
        violations.append(f"OFF arm ran the mechanism {off_leak} times (flag not honoured)")
    fired_on = [r["instance"] for r in rows if cfg["fired"](r["off"], r["on"]) > 0]
    cert_off = sum(r["off"]["gap_certified"] for r in rows)
    cert_on = sum(r["on"]["gap_certified"] for r in rows)
    gained = [
        r["instance"] for r in rows if r["on"]["gap_certified"] and not r["off"]["gap_certified"]
    ]
    tighter, looser = [], []
    for r in rows:
        bo, bn = r["off"]["bound"], r["on"]["bound"]
        if bo is None or bn is None:
            continue
        sgn = 1.0 if r["off"]["minimize"] else -1.0
        tol = _TOL_REL * max(1.0, abs(bo)) + _TOL_ABS
        if sgn * (bn - bo) > tol:
            tighter.append(r["instance"])
        elif sgn * (bo - bn) > tol:
            looser.append(r["instance"])
    diff_rows = [r for r in rows if cfg["ran"](r["off"], r["on"])]
    # A bound/certification difference on an instance where the ON arm never ran a
    # different code path cannot be the flag's doing (time-limit noise); reported
    # apart.
    ran = {r["instance"] for r in diff_rows}
    tighter_ran = [i for i in tighter if i in ran]
    looser_ran = [i for i in looser if i in ran]
    nodes_off = sum(r["off"]["nodes"] for r in rows)
    nodes_on = sum(r["on"]["nodes"] for r in rows)
    wall_off = sum(r["off"]["wall"] for r in rows)
    wall_on = sum(r["on"]["wall"] for r in rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "flag": args.flag,
                "time_limit": args.time_limit,
                "deterministic": args.deterministic,
                "max_nodes": args.max_nodes,
                "load_at_start": os.getloadavg(),
                "unfired_identical_checked": identical_checked,
                "unfired_identical_skipped_wall": identical_skipped_wall,
                "scip_blocked": not args.allow_scip,
                "instances": len(rows),
                "executed_checks": checks,
                "violations": violations,
                "rescued": rescued,
                "fired_on": fired_on,
                "certified_off": cert_off,
                "certified_on": cert_on,
                "certification_gained": gained,
                "bounds_tighter": tighter,
                "bounds_looser": looser,
                "bounds_tighter_where_ran": tighter_ran,
                "bounds_looser_where_ran": looser_ran,
                "nodes_off": nodes_off,
                "nodes_on": nodes_on,
                "wall_off": wall_off,
                "wall_on": wall_on,
                "rows": rows,
            },
            indent=2,
        )
    )
    print(f"\ninstances           : {len(rows)}")
    print(f"executed checks     : {checks}")
    print(f"violations          : {len(violations)}")
    for v in violations:
        print("  !", v)
    print(f"mechanism fired     : {rescued} on {len(fired_on)} instance(s) {fired_on}")
    if args.assert_unfired_identical:
        print(
            f"unfired identical   : {identical_checked} checked, "
            f"{len(identical_skipped_wall)} skipped (wall backstop) {identical_skipped_wall}"
        )
    print(f"certified           : OFF {cert_off} -> ON {cert_on}  gained {gained}")
    print(f"bounds tighter      : {len(tighter)} {tighter}  (where it ran: {tighter_ran})")
    print(f"bounds looser       : {len(looser)} {looser}  (where it ran: {looser_ran})")
    print(f"nodes (all)         : OFF {nodes_off} -> ON {nodes_on}")
    print(f"wall  (all)         : OFF {wall_off:.1f}s -> ON {wall_on:.1f}s")
    if diff_rows:
        w_off = sum(r["off"]["wall"] for r in diff_rows)
        w_on = sum(r["on"]["wall"] for r in diff_rows)
        print(
            f"wall  (fired)       : OFF {w_off:.1f}s -> ON {w_on:.1f}s "
            f"over {len(diff_rows)} instance(s)"
        )
    print(f"report              : {out}")
    if checks == 0:
        print("\nVERDICT: FAIL - zero executed checks.")
        return 1
    if violations:
        print("\nVERDICT: FAIL - cert-clean violated.")
        return 1
    if rescued == 0:
        print("\nVERDICT: INCONCLUSIVE - the mechanism never fired.")
        return 2
    print("\nVERDICT: cert-clean, mechanism fired; read the benefit columns above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
