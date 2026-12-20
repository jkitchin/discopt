# Replacing the MILP driver's search core with HiGHS's design

Status: **closed 2026-11-13** as the search-core replacement (§8.1-8.4: final state, population result, stop rule); §8.5 onward is the follow-on record (LP engine, root LP, search strength), latest §8.39 (2026-12-05). Opened as a plan 2026-11-10. Owner: highs-parity D2. Supersedes the lever-by-lever approach of
`highs-parity-d2-gap-plan.md` §12.20-§12.39 for the search core.

## 1. Decision

discopt keeps **one** MILP engine. Its search core (everything between "root LP solved" and
"tree closed") is replaced, in place and in stages, by a faithful translation of HiGHS's MIP
solver design. No second solver, no parallel engine behind a flag: each stage deletes the
code it replaces in the same change.

**Why.** The ported HiGHS components are exact: on HiGHS's own inputs the separators reproduce
all 16,117 of its cuts over 270 root and node rounds of mik-250-20-75-1 (§12.39). But they run
inside a driver built differently from HiGHS (parallel node batches, a shared LP folded at
batch boundaries, a global box fixed after the root, its own pools, queue and branching), so
they are fed discopt's state. Every lever that emulated one HiGHS behaviour inside that loop
was sound and failed to transfer (§12.31-§12.39). The fix is the surrounding system, not
another lever.

**What stays discopt's** (the product, and the reason the engine is ours):

- the API: `solve_milp*` entry points, `MilpOptions` (38 fields), `MilpResult`, and the hooks
  `MilpLazyHook` (#1060 single tree), `MilpNodeHook` (#1141 fractional-node cuts),
  `MilpBoundHook`, `MilpDebugHook`, the node-callback observer, `initial_incumbent`;
- the safety layer behind certificates: Neumaier-Shcherbina safe node bounds, verified Farkas
  rays before pruning, independent incumbent verification on the original rows, the
  unresolved-floor handling of failed node LPs, deadline truncation that never certifies,
  the no-incumbent extension and stall guard; none of these exist in HiGHS as such;
- the in-house simplex as the LP engine; the MILP presolve (`milp_presolve.rs`);
- determinism.

**What is replaced:** node selection and the tree, node evaluation order, LP row management,
the global/local domains, cut pools and node separation, branching, the heuristic schedule.

**Cost accepted.** HiGHS at one thread processes nodes sequentially; stage 1 makes discopt's
node processing sequential too (equal-thread comparison unaffected). Multi-thread node
processing returns later as HiGHS's worker design (`HighsMipWorker`), not as batches.

**Limit accepted.** The LP engine is ours, so where an LP has alternative optima our simplex can
return a different vertex than HiGHS's and whole-solve traces diverge from there. Correctness
of each stage is therefore checked per node on HiGHS's dumped state (bit-exact where the LP is
not involved), and parity of the whole is checked statistically on the panel.

## 2. HiGHS MIP inventory (HiGHS 1.15.1 sources, lines `.cpp` + `.h`)

| HiGHS class | lines | discopt today | where | verified |
|---|---:|---|---|---|
| `HighsCDouble`, `HighsRandom`, hash helpers | (util) | ported | `highs_cutgen/cdouble.rs`, `random.rs` | unit + replay |
| `HighsCutGeneration` | 1,717 | ported | `core.rs` | `generateCut` dump replay, bit-exact |
| `HighsTransformedLp` | 840 | ported | `transformed_lp.rs` | TL dump replay, bit-exact |
| `HighsLpAggregator`, `HighsSeparator` | 211 | ported | `separators.rs` | replay |
| `HighsPathSeparator`, `HighsTableauSeparator` | 907 | ported | `separators.rs` | replay incl. node rounds (16,117 cuts) |
| `HighsModkSeparator`, `HighsGFkSolve` | 872 | ported | `modk.rs` | GF(k) brute-force test; **no HiGHS replay** |
| `HighsCutPool`, `HighsDynamicRowMatrix` | 1,235 | ported | `pool.rs` | pool replay |
| `HighsSeparation` | 293 | partial | `bridge.rs` (root rounds) | root only; node path uses a fresh pool per round |
| `HighsDomain` | 4,645 | ported (wiring pending) | `domain.rs`, `objective.rs`, `conflict_pool.rs` | row, cut-pool, objective and conflict-pool propagation; conflict analysis (`ConflictSet`, both entry points, reconvergence cuts); clique-table reasons explained; missing `tightenCoefficients`, `fixCol`, redundant-row recording |
| `HighsImplications` | 1,118 | partial | `vbound.rs` | variable-bound discovery/storage; missing probing implications |
| `HighsCliqueTable` | 2,582 | ported; root separation wired (#2225) | `clique.rs`, `bridge.rs` | root rounds: `extractCliques` (each side of a ranged row as its own row), `runCliqueMerging` with the extended packing rows into the pool (HiGHS writes them into the rows in presolve), `separateCliques` per round (`DISCOPT_HIGHS_SEPA_CLIQUE`, default ON); not yet in node separation, domain propagation or presolve |
| `HighsRedcostFixing` | 380 | missing (discopt's own root-only RC fixing) | `milp_driver.rs` `reduced_cost_fix` | - |
| `HighsConflictPool` | 409 | missing | - | - |
| `HighsObjectiveFunction` | 195 | missing | - | - |
| `HighsPseudocost` | 644 | discopt's own | `branching.rs` | - |
| `HighsNodeQueue` | 756 | missing (discopt `TreeManager`) | `tree_manager.rs` | - |
| `HighsSearch` | 2,288 | emulated inside the batched driver | `milp_driver.rs` (plunging, `DISCOPT_HIGHS_SEARCH`) | - |
| `HighsLpRelaxation` | 2,040 | missing (discopt cut-LP fold + ageing) | `milp_driver.rs` | - |
| `HighsMipSolver`, `HighsMipSolverData` | 4,874 | missing (discopt driver) | `milp_driver.rs` | - |
| `HighsMipWorker` | 392 | missing | - | later (threads) |
| `HighsPrimalHeuristics` | 1,953 | partial | `milp_driver.rs` (RENS/RINS, randomized rounding) | - |
| `HighsFeasibilityJump` | 139 (+extern) | missing | - | - |
| `HPresolve` (+ postsolve) | 8,594+ | partial, own design | `milp_presolve.rs` (2,071) | 93 % / 89 % of HiGHS's row/column reductions (§12.37) |
| `HighsSymmetry` | 1,936 | missing | - | off in all HiGHS comparisons so far |

Ported and replay-verified: about 5,900 HiGHS lines (cut generation, transformed LP,
separators, pool). Partial: about 8,000 (separation, domain, implications, heuristics).
Missing: about 14,700, of which the search core
proper (`HighsMipSolver(+Data)`, `HighsSearch`, `HighsNodeQueue`, `HighsLpRelaxation`,
`HighsRedcostFixing`, `HighsPseudocost`, `HighsObjectiveFunction`) is about 11,200.

## 3. The driver today, by subsystem (`milp_driver.rs` at `6753be4a`, 15,745 lines)

`solve_milp_node_search` (lines 4,259-7,646, one function):

| lines | subsystem | fate |
|---|---|---|
| 4,259-4,394 | setup, options, working matrix | kept (API) |
| 4,395-4,467 | lazy / node-hook separation state | kept, re-hosted on the new loop |
| 4,468-4,554 | caller-seeded incumbent validation | kept |
| 4,555-4,667 | sub-MIP base snapshot | stage 6 |
| 4,668-5,602 | root cut loop (GMI/c-MIR, ported HiGHS separation, root RENS, propagation) | stage 0 boundary: root stays, its end state hands over to the new search |
| 5,603-5,985 | root cut cleanup, pools seeding, search setup | stages 2-4 |
| 5,986-6,233 | search loop head: limits, batch export, plunge slots | stage 1 |
| 6,234-6,521 | parallel per-node evaluation (`solve_node`, 7,800-8,650) | stage 1 (sequential `evaluateNode`), safety layer kept |
| 6,522-6,999 | sequential reduce: tree mutations, hooks, requeues | stage 1 |
| 7,000-7,188 | node pool ageing, cut selection and fold into the shared LP | stages 2 and 4 |
| 7,189-7,646 | sub-MIP / rounding heuristics at batch boundaries, termination | stage 6; termination kept |

Plus `tree_manager.rs` (4,282: queue, node pool, pseudocost hand-off; stage 1),
`branching.rs` (1,705: stage 5).

**Flags.** 43 `DISCOPT_*` variables are read by the driver and the cut-generation port. On
this plan: test/replay diagnostics stay; switches emulating a HiGHS behaviour inside the
batched loop (`HIGHS_SEARCH`, `HIGHS_SEARCH_DOMAIN`, `HIGHS_DIVE(_BATCH)`, `HIGHS_SB_TREE`,
`HIGHS_SEP_FIRST`, `HIGHS_TREE_RCFIX`, `HIGHS_ROOT_POOL`, `HIGHS_SEPA_NODE`,
`MILP_CUT_LP(_READMIT)`, `MILP_NODE_GMI(_LAZY)`) are deleted by the stage that replaces their
subsystem; the rest are classified when their stage lands.

**Tests pinning current behaviour.** Rust: 100 in `milp_driver.rs`, 53 in `tree_manager.rs`,
29 in `branching.rs`, 21 in `highs_cutgen`. Python: 156 test files reach the MILP engine.
A stage must keep all of them green, or change a test only with a recorded reason (a test
that pins a batch-era artefact rather than behaviour).

## 4. Stages and gates

Every stage: (a) **per-node replay** against a HiGHS dump of the node state the stage
consumes, bit-exact where no LP solve is involved; (b) the **soundness panel** (62 rows,
sense-aware scoring, `p3_score_ab.py`): zero violations; (c) the old code for that subsystem
**deleted in the same change**; (d) the certified count on the 62-row panel recorded (it may
dip mid-way; the target is the end state, but a dip is explained before the next stage).

| stage | builds | replaces | needs from HiGHS dumps |
|---|---|---|---|
| 0 | baseline: 62-row panel of the current default and bundle, one thread; HiGHS node-state dump patch (search, domain, LP rows, pool) | - | new dump format |
| 1 | `HighsNodeQueue` + `HighsSearch` (install, evaluate, branch, dive, backtrack, plunge), sequential | batches, `TreeManager` selection, plunge emulation | node queue order, branching decisions |
| 2 | `HighsLpRelaxation` (rows, ageing, removal, basis handling) over our simplex | cut-LP fold, relaxed-row readmission | LP row set per node |
| 3 | global + local `HighsDomain` (complete: objective, cut-pool, conflict propagation), `HighsRedcostFixing`, node-queue global pruning | fixed global box, per-node FBBT | domain change stacks |
| 4 | `HighsSeparation` at nodes with the one global `HighsCutPool` | node GMI pool, per-round fresh pool | cutsets per separation |
| 5 | `HighsPseudocost` + HiGHS branching scores | `branching.rs` scoring | branching choice per node |
| 6 | `HighsPrimalHeuristics` schedule (RENS/RINS/rounding ported; feasibility jump, shifting, ziRound new) | batch-boundary heuristics | heuristic calls and results |
| 7 | `HighsCliqueTable`, `HighsImplications` (probing), `HighsConflictPool` | - | - |
| 8 | `HighsMipWorker` threads | - | - |

Order rationale: stages 1-4 are the system the separators need (§12.39); 5-7 follow HiGHS's
own dependency order (pseudocost feeds search, cliques feed domain and heuristics).

## 5. First steps

1. Stage 0: record the baseline panel (default, bundle, bundle + presolve; one thread) and
   write the HiGHS node-state dump patch, with a reader and a replay test skeleton.
2. Retire the three levers that did not pay (`HIGHS_SEP_FIRST`, `HIGHS_ROOT_POOL=all`,
   `HIGHS_TREE_RCFIX`) with their implementations, as the flag audit requires; their logic
   returns inside stages 2-4.
3. Stage 1 design note: the sequential loop's interface to the kept safety layer and hooks,
   before code.

## 6. Stage 1 design: the search loop before its components

Stage 1 replaces the *control* of the search (which node, when to dive, branch, backtrack,
plunge, separate, run heuristics) with HiGHS's, sequentially. The components it calls are
replaced by later stages, so stage 1 calls them through narrow interfaces, each first backed
by discopt's current implementation and later swapped for the HiGHS translation:

| interface | HiGHS call sites | stage-1 backing (today's code) | replaced by |
|---|---|---|---|
| `NodeLp::evaluate(box) -> NodeEval` (status, safe bound, point, basis, fractional columns) | `HighsSearch::evaluateNode` (LP part) | `solve_node`'s LP solve with the safety layer (NS bound, Farkas check, unresolved floor) | stage 2 (`HighsLpRelaxation`); the safety layer stays |
| `Domain` (install a node's bound changes, propagate, backtrack) | `installNode`, `localdom.propagate`, `backtrack` | node box vectors + FBBT | stage 3 (`HighsDomain` local/global) |
| `Branching::select(point) -> (col, value)` and the child estimate | `selectBranchingCandidate`, `branch` | current scorer and strong branching | stage 5 (`HighsPseudocost`) |
| `Separation::at_node()` | `separateAndStoreBasis` in `processNodes` | node separation as today | stage 4 |
| `Heuristics::before_dive()` | `runHeuristics` | sub-MIP/rounding as today | stage 6 |

**Ported faithfully in stage 1:** `HighsNodeQueue` (done, `bnb/highs_search/node_queue.rs`,
replay against `HS_DUMP_QUEUE`), `HighsSearch`'s node stack (`NodeData`: bounds, estimate,
branching decision, open subtrees, domain-stack positions), `installNode`, `evaluateNode`'s
control part, `branch`, `backtrack`, `backtrackPlunge`, `dive`, `currentNodeToQueue`,
`openNodesToQueue`, and `HighsMipSolver::run`'s node-processing loop
(`processNodes`/`evaluateNode`/`pruneNode`/`separateAndStoreBasis`/`backtrackPlunge` with its
plunge limits and node selection policy).

**Kept discopt's, re-hosted on the new loop:** the safety layer (inside `NodeLp`), the
certified dual bound (the minimum over the queue, the search's open subtrees and the
unresolved floor), the incumbent with its independent verification, lazy-constraint vetoes
(#1060: the node is re-evaluated, as HiGHS re-evaluates after `addIncumbent` rejection),
fractional-node hooks (#1141: a separation call at the node), bound and debugger hooks,
deadline handling.

**Gates.** (a) Queue replay bit-exact (`full_queue_replay` on a mik dump). (b) Search-control
replay: a `HS_DUMP_SEARCH` dump records, per node, what HiGHS's control decided given its node
evaluations (install, result, branching column and direction, backtrack target, plunge
choice); the port, fed the dumped evaluations through mock `NodeLp`/`Branching`, must take the
same decisions. (c) Soundness panel clean. (d) Deleted in the same change: batched node
evaluation, the reduce, plunge emulation (`DISCOPT_HIGHS_SEARCH`, `_SEARCH_DOMAIN`, `_DIVE`,
`_DIVE_BATCH`), and the MILP driver's use of `TreeManager` (which the spatial B&B keeps).

## 7. Progress log

**Stage 0 (2026-11-10), done.**
- Baseline (`data/highs-parity/search/stage0_baseline.{py,jsonl}`, 62 rows, 20 s,
  `RAYON_NUM_THREADS=1`, three arms interleaved, idle machine): **default 40 certified**
  (total wall 547.1 s), **bundle + search 48** (398.1 s), **bundle + search + presolve 50**
  (376.0 s); sense-aware soundness (`score_ab.py`) 505 checks, 0 violations. HiGHS at one
  thread: 59. (The "default 47" quoted in earlier notes was the base settings with randomized
  rounding and run-1 continuation on, not the shipped default.)
- Retired with their implementations: `DISCOPT_HIGHS_SEP_FIRST`, `DISCOPT_HIGHS_TREE_RCFIX`,
  `DISCOPT_HIGHS_ROOT_POOL=all` (`500f03f4`).
- `HighsNodeQueue` translated (`bnb/highs_search/node_queue.rs`). HiGHS queue dump
  (`data/highs-parity/search/hs_dump_queue.patch`, `HS_DUMP_QUEUE`) over mik-250-20-75-1,
  p0201, flugpl, fiber, sp150x300d and dcmulti: 145 queues (main search and sub-MIPs), 665
  operations, 226 pops, 776 recorded states, bounding that removes nodes (4 calls, 27 nodes),
  global pruning (3), suboptimal nodes: **0 mismatches**. Committed as the fixture
  `tests/data/highs_nodequeue_replay.txt` with `node_queue_fixture_replays_exactly`.

**Next: stage 1** (§6): the `HS_DUMP_SEARCH` dump of HiGHS's search control, the
`HighsSearch` node stack and control translation with its replay, then the switch-over of the
driver's search loop.

**Stage 1, sub-phases** (from reading `HighsSearch.cpp`: `evaluateNode`, `backtrack`,
`backtrackPlunge`, `currentNodeToQueue`, `openNodesToQueue`, `installNode`). The control is
inseparable from the local domain (`setDomainChangeStack`, `propagate`, `backtrack`,
`backtrackToGlobal`, `getReducedDomainChangeStack`, `getObjectiveLowerBound`) and from
pseudocost scores (`backtrackPlunge` queues the sibling when an ancestor's inactive-minus-active
score exceeds the sibling's score). So stage 1 uses the translated `HighsDomain`
(`highs_cutgen/domain.rs`) as its local domain from the start, extended as needed (that pulls
the local-domain half of stage 3 forward), and reads scores through a pseudocost interface.

| sub-phase | content | gate |
|---|---|---|
| 1a | `HighsNodeQueue` | queue replay, 0 mismatches (**done**) |
| 1b | `HS_DUMP_SEARCH`: per node, the inputs and outcome of each control decision (install, evaluate result and bounds, branching decision, each backtrack step with prune outcome, `backtrackPlunge` scores and plunge/queue choice, dive steps, main-loop plunge/queue selection) | dump covers all decision kinds on mik and the queue fixture's instances |
| 1c | `HighsSearch` node stack and control (`NodeData`, `installNode`, `evaluateNode` control, `branch` control, `backtrack`, `backtrackPlunge`, `backtrackUntilDepth`, `dive`, `currentNodeToQueue`, `openNodesToQueue`) with `NodeLp`, `Pseudocost` and `Domain` behind traits | replay with mocks fed from 1b: identical decisions |
| 1d | `HighsMipSolver::run`'s node processing over 1c; the driver's search loop switched to it; the safety layer and hooks re-hosted; batches, reduce and plunge emulation deleted | Rust and Python suites green; soundness panel clean; certified count recorded against stage 0 |

**Stage 1b (2026-11-11), done.** `HS_DUMP_SEARCH` (`data/highs-parity/search/hs_dump_search.patch`,
on top of the queue patch; HiGHS 1.15.1) writes the queue events and the search's control
events to one file, in order, top-level search only:

| event | when | fields |
|---|---|---|
| `MI R\|B\|E` | main loop installs a node: root, best bound, best estimate | - |
| `MS`, `ML` | separation at the installed node; plunge-limit break | - |
| `MG` | after each main-loop round | global lower and upper bound, nodes |
| `SI` | `installNode` | depth, lower bound, estimate, bound changes |
| `SE` + `SEF` | each `evaluateNode` (recursive calls too) | result, depth, node lb/estimate/LP objective, open subtrees, branching decision, cutoff, optimality limit; fractional columns |
| `SB`, `SD0`/`SD`, `SK`, `SP` | `branch`, `dive`, `backtrack`, `backtrackPlunge` | result plus the same node fields after the call |
| `SKS` | each sibling tried while backtracking | depth, decision, node lb, pruned |
| `SPQ` | `backtrackPlunge`'s plunge-or-queue choice | depth, decision, node lb, node score, sent to queue |
| `SQ C\|O` | `currentNodeToQueue` / `openNodesToQueue` per node | depth, lb, estimate, pruned |

The dump does not change the search (mik-250-20-75-1: 718 nodes with and without). Over the 58
distinct instances of the population at 20 s (`hs_dump_search_coverage.md`): 99,279 open and
32,618 pruned evaluations, 54,425 branchings, 29,981 dives, 27,646 plunges (5,912 siblings sent
to the queue), 54,000 sibling decisions (11,480 pruned), 4,297 installs from the queue. Every
decision kind and outcome is observed except a node pruned inside `openNodesToQueue`
(`SQ O` with prune = 1: 0 of 8,926), which 1c covers with a unit test instead of a replay.

**Stage 1c (2026-11-11), done.** `bnb/highs_search/search.rs` translates the control of
`HighsSearch` (`installNode`, `evaluateNode`'s bookkeeping, `branch`'s child creation with
`branchDownwards`/`branchUpwards`, `backtrack`, `backtrackPlunge`, `dive`,
`currentNodeToQueue`, `openNodesToQueue`) and of `HighsMipSolver::run`'s node processing
(`installNodes`, `processNodes`, `pruneNode`, `separateAndStoreBasis`, `runHeuristics`, the
dive and plunge loop, the round's end). Every component call goes through `SearchEnv`,
including the node queue.

Replay (`replay_search.rs`): the control runs against a mock that answers each component
call with HiGHS's recorded outcome and requires HiGHS's decision wherever the dump records
one; the queue is the translated queue. Fixture `tests/data/highs_search_replay/` (six complete
solves: bell5, bppc8-02, flugpl, gesa2, mik-250-20-75-1, p0201): **0 mismatches, no event
left unconsumed**: 272 rounds, 1,580 evaluations, 902 branchings, 819 siblings tried, 495
plunge-or-queue choices (125 to the queue), 623 strong-branching commitments, 1,043 queue
states, plus the rarer paths (current-node hand-off, plunge limit, ancestor closed by
propagation, search ended by `checkLimits`). A node pruned inside `openNodesToQueue` (never
observed) is covered by `open_nodes_to_queue_prunes_without_queueing`.

What the replay taught (each found as a mismatch, then fixed in the translation or the
dump): HiGHS's root processing drives the search object before the main loop (the replay
starts at the first install); heuristic dives run a second search object in heuristic mode
(excluded from the dump); a recursive `evaluateNode` prints one identical record per level;
the child's bound is the chosen side's strong-branching bound, not the parent's; strong
branching commits to children inside selection (`branchDownwards`/`branchUpwards`, with
`skipDepthCount` and `depthoffset -= 1`), so selection returns steps for the control to
apply; and a round can end the search through `checkLimits` before its bound update.

**Not translated in stage 1** (components or unused at one thread): LP basis storage and
recovery, symmetry, conflict analysis, worker parallelism, restarts (`mip_allow_restart` was
off in every recorded solve; HiGHS's default restarts are a later addition).

**Next: stage 1d** (§6): the production `SearchEnv` over discopt's components with the
safety layer, the driver's search loop switched to `MainLoop`, and the batched search
deleted.

**Stage 1d, broken down** (the switch-over; each piece tested before the next):

| piece | content | gate |
|---|---|---|
| 1d-1 | local domain for the control: `HighsDomain::setDomainChangeStack` and `getReducedDomainChangeStack` added to the domain translation (`highs_cutgen/domain.rs`) | install/reduce round trip on random IPs (**done**) |
| 1d-1b | the rest of the domain's propagation that a node needs: `CutpoolPropagation` (cut activities, thresholds, `markPropagateCut`, the cut section of `propagate`, `getMinCutActivity`; the pool notifies its domains through `PoolObserver`) and `ObjectivePropagation` with `HighsObjectiveFunction` (objective lower bound, clique-partition contribution trees, the cutoff row for conflict analysis). The clique partition is taken as input until the clique table is ported (stage 7); conflict pools and conflict analysis follow with stage 7 | randomized dive tests: no feasible point (cuts) and no point under the cutoff (objective) removed, infeasibility only without such points, incremental activities and objective lower bound equal to recomputation through dives and backtracks; `std::partition` order checked against libstdc++ output (**done**) |
| 1d-2 | node evaluation behind `SearchEnv::evaluate`: `bnb/milp_driver/highs_eval.rs` translates `evaluateNodeImpl`'s component part over the local domain (propagate; flush the domain's box -- structurals plus activity-implied slack ranges, `domain_lp_box` -- to the working LP; LP solve; objective-propagation lower bound; integral vertex -> incumbent and `BoundExceeding`; cutoff; reduced-cost fixing + propagation; re-evaluation when columns changed). The LP and its safety layer are one function, `node_lp`, extracted from `solve_node` (NS bound, Farkas check, point and snap verification -> a `NodeLpVerdict`), so both searches trust the same outcomes; untrusted LPs leave the node open on its inherited bound. Estimate = LP objective until stage 5 | (a) the extraction is bound-neutral: status, nodes, objective and bound bits, LP iterations identical before/after on 400 random MILPs (8,800 nodes, largest tree 931); (b) `highs_eval_agrees_with_solve_node_and_never_cuts_the_optimum`, run on every node of real searches over 160 random pure-integer and mixed MILPs: same box -> verdict and LP bound bit-identical to `solve_node` (4,197 nodes, 0 mismatches); full evaluation with a cutoff just above the reference optimum -> never prunes a box holding it, never bounds above it, never removes it from the domain (2,988 evaluations, 569 with the optimum in the box, 0 violations; 1,222 re-evaluations, 4,515 reduced-cost fixings) (**done**) |
| 1d-3 | branching behind `SearchEnv::branch`: `bnb/milp_driver/highs_branch.rs` translates `branchImpl` + `selectBranchingCandidate` (reliability strong branching with HiGHS's iteration budget, `analyzeSolution`, the child-selection rules, the all-fixed fallback) and `computeLPDegneracy` on the local domain, against a `BranchPseudocost` interface (the stage-5 `HighsPseudocost`); probes solve through `node_lp`, so a child is pruned only on a verified ray or a safe bound, and an integral probe vertex becomes an incumbent only once verified. Commitments and re-evaluations are reported as `BranchStep`s; the final branching changes the local domain. A node that can be neither branched nor resolved keeps its valid bound in an unresolved floor (HiGHS declares it infeasible). `SearchEnv::branch` now takes the parent node; node evaluation records HiGHS's pseudocost observations | `highs_search_reaches_the_certified_optimum`: a whole HiGHS-design search (translated control, queue, local domain, evaluation, branching; no separation or heuristics yet) run on the batched search's root working LP reaches its certified optimum, closes its own gap and returns a point feasible on the original rows, bounds and integrality, on 120 random integer and mixed MILPs (4,083 nodes, 2,162 branchings, 88 strong-branching commitments, 1,876 strong-branching LP iterations); search-control replay still exact (**done**) |
| 5, 7 (parallel) | `HighsPseudocost` (`bnb/highs_search/pseudocost.rs`, used by branching and evaluation); `HighsCliqueTable` (`lp/highs_cutgen/clique.rs`: storage, `addClique` with fixings and substitutions, queries, propagation, `cliquePartition` feeding `ObjectiveFunction`, extraction from rows and cuts, subsumption, merging, separation, rebuild); `HighsConflictPool` and conflict analysis in the domain. Deviations recorded in each header: clique iteration in id order (HiGHS hashes); no re-entrant domain-to-table calls (possibly fewer fixings, never wrong ones). Upstream quirk reproduced and recorded: `ConflictPoolPropagation::linkWatchedLiteral` never links into an empty watch list (`head = linkPos` sits inside `if (head != -1)`), so a conflict propagates only when queued on addition or re-marked on backtrack -- sound, misses propagation; a candidate for a deliberate fix once replay is no longer the goal | pseudocost: hand-computed formulas plus a randomized master/worker test (37,380 checks); clique table: two randomized enumeration tests (400 binary programs each: no clique, fixing, implied change, partition or separated cut removes a feasible point; ~57k implied changes checked; a deliberately loosened threshold makes them fail); conflicts: randomized enumeration test (5,147 conflicts valid on every feasible point, 1.2M point checks, propagation never removes a point) (**done**, not yet wired into the search) |
| 1d-4 | `bnb/milp_driver/highs_env.rs`: the production `SearchEnv` and `HighsMipSolver::run`'s main loop -- queue, local domain, evaluation, branching with `HighsPseudocost`; time/node/open-node limits; HiGHS's optimality limit with suboptimal nodes kept in the bound; dual bound `min(incumbent, queue, unresolved floor)`; discopt's rounding heuristic at nodes; node separation in `separateAndStoreBasis`'s slot (node-local Gomory rounds + a search-local pool, lifting the node in the dive's re-evaluation); root node seeded with the driver's root-evaluation bound. Lazy, node, bound and debug hooks are not re-hosted: those models keep the batched search | route test through the entry point (150 random MILPs: optimum, bound, infeasibility, node limits) (**done**) |
| 1d-5 | the driver runs the HiGHS-design search once from its root working LP (`DISCOPT_HIGHS_MIP_SEARCH`, default OFF until r4) | **panel 2026-11-11** (`docs/dev/data/highs-parity/search/stage1d5_panel_r{1,2}.jsonl`, 62 rows, 20 s, 1 thread, sense-aware soundness 485 + 172 checks clean): default 40; new search on the default root 34; same HiGHS root (root CMIR/RENS/pool + presolve): batched 50 vs new 46, and 48 after node separation and the root-bound seed (lost: the three `neos-36*` rows, which the batched search certifies through cuts folded into the shared LP; gained `bppc8-02`). **Sound and complete, not yet better: the flag stays OFF and the batched search stays.** Next (improvements): cuts into the search's LP (HiGHS's separation persists in the LP -- stage 2/4), sub-MIP heuristics (stage 6), per-node basis storage |
| 1d-5 fold (falsified) | fold node cuts into the search's own copy of the working LP between rounds (surplus rows, rebuilt `ScaledProblem`/domain, basis extended; `fold_candidates >= 1`, up to 20 per fold, `max(50, rows/2)` in all, no deletion) | **falsified 2026-11-11, reverted**: on the six rows where the searches disagree it certified 0/6 (3/6 without); `nexp-50-20-4-2`: 13 cuts folded doubled the per-LP cost (26 vs 12 ms per node LP, 69 vs 413 nodes in 20 s, open vs certified). The batched search's fold survives on selection by HiGHS score, ageing and deletion; a fold without them costs more than it gains |
| 1d-5 r3 | four fixes after the r2 panel, each from a measurement: (1) `fit_basis_to_box` -- a basis kept across nodes refitted by reduced-cost sign (HiGHS's bound flipping; phase-1 pivots on `jijia` 230k -> 21k, ms per node LP 2.7 -> 0.85); (2) one-pass `getReducedDomainChangeStack` (same output; a quadratic chain walk held every stack sample of a 29.9 s `neos-1425699` solve); (3) the driver's objective lattice (`TreeManager::cutoff_for`, `round_bound_up`); (4) the driver's RENS/RINS in the `runHeuristics` slot. Entry experiment that redirected the work: the batched search certifies the `neos-36*` rows with `DISCOPT_MILP_CUT_LP=0` too, so folded cuts were not the difference | **panel 2026-11-11 r3** (`stage1d5_panel_r3.jsonl`, 62 rows, 20 s, 1 thread, 665 sense-aware checks clean): HiGHS root -- **new search 51 (367 s) vs batched 50 (393 s)**; default root -- new search 35 (609 s) vs default 40 (573 s): on the default root the new search's node bounds are weaker (`jijia` bound 102 vs optimum 107), where the batched search adds node FBBT and Gomory rounds on each batch's leading nodes. The HiGHS stack (HiGHS root + presolve + new search) vs today's default: 51 vs 40 certified, 367 vs 573 s |
| 1d-5 r4 (graduation) | the stack goes default-ON; the smoke suite under the new defaults exposed defects, each root-caused on a captured instance: (1) **false cuts** -- the ported `HighsTransformedLp::untransform`, its post-substitution cleanup and `HighsLpAggregator::getCurrentAggregation` drop `|v| <= small_matrix_value` with no rhs change; on the fac2 OA master a 6e-11 coefficient on the epigraph column (3.3e8, no upper bound) made 8 of 17 root cuts cut a verified feasible point (certified 376262250 vs 331837498). Now relaxed by the column's bound, or kept when that bound is infinite (`transformed_lp::drop_with_bound`; replays keep HiGHS's semantics under a test-only switch); (2) **false presolve bound** -- `aggregate`/`doubleton_eq` deleted cancellation leftovers `<= 1e-12` without relaxing the row; on a portfol_roundlot OA master (`n_j = a_j x_j`, integers to 1e5) the bound sat 4.6e-8 above a verified point (`cancel_entry`; parallel rows/columns made sound the same way); (3) a node-limited presolved incumbent returned with `x = 0`; (4) options the route silently ignored (`node_propagation = false`, `DISCOPT_MILP_DIVE_STRIDE`) now route to the batched search; (5) two profile counters double-counted nested sub-MIPs | **panel 2026-11-11 r4** (`stage1d5_panel_r4.jsonl`, 62 rows, 20 s, 1 thread, 248 sense-aware checks clean): **graduated 51 vs legacy 40 certified, 390 vs 567 s** (+11, -b-ball). **Graduated.** Still on the batched search: the debugger (re-hosted in 1d-6), lazy/node/bound hooks, non-default branching/selection, node propagation off, dive stride. Measured regression kept on record: OA on portfol_roundlot at 12 iterations takes 108 s (two masters ~49 s each to find an exactly feasible lot vector: the presolved master leaves no equality residual to exploit, and the HiGHS search finds such points slower than the batched one) |
| 1d-6 (debugger) | the debugger (`MilpDebugHook`, which also serves `node_callback`) runs on the HiGHS-design search instead of forcing the batched one. discopt's node identity (`NodeIdent`: id, parent, branching change) is carried on `NodeData` and the queue's `OpenNode`; the translated control hands out ids where it creates children, settles both children's identities when a node branches (the sibling's decision is HiGHS's deterministic flip, so it is reported with the parent), and reports `node_created` / `node_selected` / `node_closed` through `SearchEnv` (no-ops for the replays, which stay bit-identical). `HighsEnv`'s `Debugger` makes every evaluated node a batch of one: `IterStart` + `AfterSelect` (box = local domain intersected with the parent's reported box: a node reinstalled from the queue carries only HiGHS's reduced domain-change stack), `AfterProcess` when it branches or closes (lineage, children created since, its LP bound/point), `IncumbentFound`, `Terminated`; `Stop` ends the search uncertified. A committed strong-branching child is reported selected after its `Update` step. MILP presolve still does not run with a hook (the debugger's boxes are in the model's columns) | `debug_hook_runs_on_the_highs_search_with_a_consistent_tree` (route ran, tree consistent, nodes/objective identical to the unhooked solve); Python: #2043/#2049 lineage contracts, debugger neutrality and trace invariants, `node_callback` payloads -- 184 passed on the HiGHS route (a debugged market split: 6 search runs, 131 nodes selected and processed one for one). The bound hook (`MilpBoundHook`, `lagrangian_bound=True`) followed: called once per node on an open (fractional) evaluation over the node's local box, every `bound_hook_every`-th node, `max(LP, hook)` kept, past the cutoff pruned (`bound_hook_runs_on_the_highs_search`: silent hook neutral, a valid tight hook raises bounds and explores no more; Python `test_lagrangian_bb_hook.py` 17 passed with both arms on this search). Still on the batched search: lazy and node hooks (they add rows, which needs cuts in the search's LP -- step 2) |
| 2 entry (cuts in the search's LP) | hypothesis: the rows the default stack leaves open are lost in the tree, not at the root, and HiGHS's lever there is cuts that persist in the search's LP (added at nodes, aged out when non-binding, re-added from the pool). Evidence and kill criterion before building | **measured 2026-11-11** (`data/highs-parity/search/step2_entry.txt` and scripts): HiGHS certifies 8 of our 11 open rows, in 71-2547 nodes; its root gap equals ours (mik-1 1.60 vs 1.46 %, b-ball 4.74 vs 4.46, gsvm2rl3 23.9 vs 24.7), so the difference is the tree. HiGHS with cuts aged out immediately: **b-ball 102 nodes/0.2 s -> 92k nodes/8.2 % open, gsvm2rl3 4.9 -> 23.0 %** -- exactly our regime, so persistence is the lever there; mik/neos17 still close without it (534-2974 nodes; persistence cuts nodes 4-15x), so a second factor separates us on those. The batched search's existing fold (node cuts into a shared LP) gives no edge on these rows (r3: within 0.1-0.3 points either way). **Kill criterion**: with persistent aged cuts in the search's LP, b-ball must close or fall well below 4.5 % and gsvm2rl3 must drop > 5 points at 20 s; otherwise the implementation does not capture HiGHS's lever |
| 2.1 (persistent cuts, discopt's node GMI) | the search owns its LP once a node separates (`SearchLp`: the root working LP plus managed rows `a·x - s = rhs`, every row over the base columns by substituting cut slacks, so deletion never cascades); node separation's new GMI cuts and the violated pool cuts join it as persistent rows (<= 20 per node, cap `max(100, base rows)`); rows age on the LP's row duals (HiGHS `HighsLpRelaxation.cpp:660-673`) and are deleted between rounds past `CUT_LP_AGE_LIMIT` when their slack is basic, back to the pool; basis extended/remapped, LP caches cleared. `DISCOPT_HIGHS_SEARCH_CUT_LP`, default OFF | **measured 2026-11-11, kill criterion not met** (`step21_ab.txt`, 20 s, 1 thread): b-ball 4.46 -> 3.19 % (2789 rows added, 2628 aged out; HiGHS closes it in 102 nodes), gsvm2rl3 24.69 -> 22.63 % (needed > 5 points), mik-1 1.45 -> 1.34, mik-2 0.99 -> 0.92, neos17 0.51 -> 0.59 (2149 -> 432 nodes); no bound past an oracle; the full Rust suite passes with the flag forced on. Right direction on 4 of 5 rows, but this implementation does not capture HiGHS's lever. The obvious difference: HiGHS persists the cuts of its own separators (the ported tableau/path/mod-k, `lp/highs_cutgen`, through `HighsCutPool`) over several LP rounds per node; this persists only discopt's node-local GMI. Next experiment (2.1b): the ported separators (`bridge::separate_node`) at nodes into the persistent LP, same kill criterion |
| 2.1b (persistent cuts, ported HiGHS separators) | the same persistent LP fed by the ported tableau/path/mod-k separators at nodes (`DISCOPT_HIGHS_SEPA_NODE=1`, through `node_local_gmi_bound`'s HiGHS branch: several LP rounds per node, a fresh ported pool) -- no new code | **A/B** (`step21b_ab.txt`, 20 s): b-ball 4.461 -> **0.314 %** (kill criterion met), mik-1 1.369 -> 1.077, mik-2 0.960 -> 0.755, neos17 0.426 -> 0.369; gsvm2rl3 unchanged because the ported separators return **0 cuts** at its nodes. **Correction (§11):** gsvm2rl3 was a wrong probe for this mechanism -- HiGHS's own log shows its bound move at a restart (0.151 -> 0.283 at 9.3-11.9 s, 1485 conflicts and the pool carried over), and the entry experiment's no_persist arm also emptied what a restart carries; the criterion as written is reported not met there. **§5 panel** (`step21b_panel.jsonl`, 62 rows, 20 s, 248 checks clean): graduated 51 vs cut-LP 51 certified, 397 vs 398 s, nothing gained or lost; bound better on 6 of the 11 open rows (b-ball 4.46 -> 0.31, neos17 0.49 -> 0.30, mik-1/2/3, neos-911970 3.66 -> 3.27), worse on 2 by <= 0.16 points; certified-row wall geomean x1.013. **60 s** (`step21b_60.txt`): bounds better on 7 of 11 (b-ball 0.126, mik-2 0.72 -> 0.18, mik-1 0.97 -> 0.45, mik-5 0.70 -> 0.35, neos-911970 3.62 -> 2.11), still no new certificate; enlight_hard certifies in both (23 vs 30 s). Cert-clean; bound-positive; certification-neutral. **Not graduated**: §5's bar 2 is met on bound alone, and the combination needs `DISCOPT_HIGHS_SEPA_NODE`, whose default also changes the batched search -- a decision for the owner. Open: why the ported separators find nothing at gsvm2rl3's nodes; why b-ball at 0.13 % does not close where HiGHS closes in 102 nodes |
| 2.1c (H1: ported cut pool in the search; falsified, reverted) | hypothesis: the root-pool seeding (2ef4b8d5: b-ball 0.31 -> 0.69 % at 20 s) hurts because of the ad-hoc pick (top 20 by violation/norm), and HiGHS's own `HighsCutPool` selection would make it help. Built (`91f939a4`, `DISCOPT_HIGHS_SEARCH_POOL=highs`): the root's ported `CutPool` handed to the search with its ages and LP membership (root cleanup reports dropped cuts), aged 5x after the root (`HighsMipSolver.cpp:229-235`), `separate` per node (efficacy, `minScoreFactor`, parallelism 0.1, ageing), node cuts via `addCut`, `performAging` when a node does not separate, `lpCutRemoved` on every LP row deletion | **falsified 2026-11-11** (`step21c_h1.txt`, 20000 nodes, deterministic panel mode, 1 thread). Entry experiment first: at a fixed node budget seeding hurts only b-ball (0.925 -> 1.509 %; mik-1 0.470 % -> certified, mik-2 8097 -> 6827 nodes to certify), so the 20 s loss on mik/neos17 was throughput, not bound. H1: b-ball **2.226 %** (worse than both 0.925 unseeded and 1.509 seeded; with a fresh pool 1.689), mik-1 0.484 % (seeded certifies), mik-2 certifies in 10361 nodes (seeded 6827); neos17 certifies in every arm, its root and search are not deterministic at a node budget (seeded pool 2970/2532/2470, noseed 1530-6580 nodes across repeats). The path fired (b-ball 246 pool cuts selected, 752 LP removals reported; mik-1 14537/14163). The ported pool is far more selective (b-ball 807 cut rows added vs 4730 seeded / 3422 unseeded) and the bound follows the rows: what b-ball lacks is not a better pick among pool cuts. Kill criterion (b-ball beats unseeded, mik-2/neos17 not worse) not met; code reverted. Flag off: b-ball and mik-2 bounds identical between builds (mik-2 showed one 0.745 vs 0.628 outlier on the *unchanged* default path, not reproduced in 4 reruns, so the default MILP path is not bit-deterministic under `DISCOPT_PANEL_DETERMINISTIC=1`). **P0 candidate, unreproduced:** one neos17 `noseed` run (CUT_LP=1, SEPA_NODE=1, 2ef4b8d5 + seed toggle) reported `optimal` with objective 0.1500692 and a bound above the oracle 0.1500026 (dual-gap 0.0067 %, past tolerance 1.15e-5); 7 reruns of that arm were clean |
| 2.2 (H2: cut-pool propagation in the search's domain; falsified, not merged) | hypothesis: b-ball's decisive pool lever (HiGHS `mip_pool_soft_limit=1` -> 8.3 %) is HiGHS's `CutpoolPropagation` over every pool cut in the local domain, which the search lacks. Built and measured on `worktree-agent-a5fa88ccecedd5435` @ `e2701ee4` (ported `CutpoolPropagation` attached to the search's domain, pool cuts slack-substituted with an outward rounding margin; a `shadow` instrument propagating on a synchronised copy; 360-MILP feasible-point regression test) | **falsified 2026-11-11** (`step22_h2_pool_prop.txt`, b-ball 20000/99999 nodes): no pool cut ever passes the capacity test -- the pool arm is bit-identical to off (1.509 / 0.448 %). **Lead:** the ported objective propagation (`HighsDomain::ObjectivePropagation`), also not wired into the search, is the only arm that moves b-ball: 1.509 -> 1.148 % at 20k nodes, 0.448 -> 0.261 % at 99999 (24 / 42 % of the gap; kill line was half), no bound past the optimum, 0 nodes made infeasible. The pool-propagation code is not merged (§5: a falsified gate is retired, not kept); the objective-propagation arm needs its own hypothesis and panel. Side finding: node counts on certifying instances are not reproducible under `DISCOPT_PANEL_DETERMINISTIC=1` (suspected sub-MIP wall-clock caps) |
| 2.3 (H3: objective propagation in the search's domain; falsified) | hypothesis (pre-registered in `step23_obj_prop.txt`): HiGHS's `ObjectivePropagation` on the search's local domain, against the search's lattice-aware cutoff, cuts b-ball's gap at 20000 nodes by >= 25 % with no panel row (b-ball, mik-1/2/3/5, neos17, neos-911970, gsvm2rl3) worse beyond the off arm's 2-rep noise. Built as `DISCOPT_HIGHS_SEARCH_OBJ_PROP` (default OFF) | **falsified 2026-11-11** on the default search: b-ball 4.461 -> 4.581 % (deterministic), gsvm2rl3 67.7 -> 90.7 % (node LPs ~100x slower: 150 nodes 3.96 s -> 396 s, NodeLpSolve 1.8 -> 394 s); mik-5 -45 %, mik-3 -14 %, neos17 -33 % / neos-911970 -19 % (median, within noise). No bound past an oracle. Post-hoc (not pre-registered): in the 2.1b configuration (`CUT_LP=1`, `SEPA_NODE=1`) b-ball 1.509 -> 1.148 %, reproducing e2701ee4 -- the b-ball effect depends on persistent node cuts. Open: why objective propagation's continuous tightenings make gsvm2rl3's node LPs pathological  Code not merged (§5: falsified gate retired); it lives at `worktree-agent-adac17e31404b9441` @ `a42964be` for reproduction. |
| P0 fix (suboptimal nodes in the search's bound) | **false certificate on the default route** (the HiGHS-design search is default ON since 1d-5 r4): `run()`'s final bound and `after_round`'s gap test used `if q.is_empty() { inc }`, and `NodeQueue::is_empty` counts active nodes only, so once the active queue emptied the incumbent itself was reported as the bound, ignoring the queue's suboptimal set (nodes above the optimality limit, kept for the bound). HiGHS takes `min(upper_bound, getBestLowerBound())`, suboptimal set included. Fix: `HighsEnv::dual_bound(inc) = inc.min(lift(q.best_lower_bound())).min(lift(unresolved_floor))` at both sites (`worktree-agent-a2e4aa87d2f8ea02e` @ `8f1e8112`, cherry-picked) | Found from one unreproduced neos17 run (2.1c) and reproduced in 3 of ~60 runs (objective 0.150069 certified, oracle 0.1500026: the optimum's node sat in the suboptimal set at 0.149966, below the optimality limit 0.14995 + ...); deterministic repro with a seeded incumbent at 0.15005 and sub-MIPs off. An env-gated reference-point instrument (`DISCOPT_HIGHS_SEARCH_CHECK_POINT`, `highs_env/refcheck.rs`) checked 7100 cuts, every LP change, node/queue/branching bound and domain reduction in the failing runs: only the final bound was wrong. Regression test `highs_search_bound_counts_suboptimal_nodes` (fails before: optimum -231, bound -229). **Correction (§11):** the r4 graduation panel's "248 sense-aware checks clean" was true at its tolerance (`1e-6 + 1e-4·|opt|`) but blind to this defect: the engine closes its gap with denominator `max(|inc|, 1)`, so the false bound only crosses the panel's tolerance on `|obj| < 1` rows, and none of r4's did by enough. Expect some small-objective rows to drop from "certified" to "feasible" now; the default is re-measured below |
| Step 2 combination panel (after the P0 fix) | arms: the default (with the suboptimal-set fix) vs the step-2 combination `DISCOPT_HIGHS_SEARCH_CUT_LP=1` + `DISCOPT_HIGHS_SEPA_NODE=1` + `DISCOPT_HIGHS_SEPA_CUTOFF_BOX=1` | **panel 2026-11-11** (`step2_combo_panel.jsonl` + `.summary.log`, 62 rows, 20 s, 1 thread, 248 sense-aware checks clean): **default 51 certified, the same set as r4** (the P0 fix cost no certificate); combination **50** (-bppc8-02, which it leaves at 4.04 %), 391 vs 399 s. On the 11 rows neither certifies the combination's bound is better on 7 -- gsvm2rl3 24.7 -> **7.9 %** (HiGHS 4.9), b-ball 4.46 -> **0.11 %**, mik-1/2/3/5 (1.40 -> 0.98 best), neos-911970 3.86 -> 3.49 -- and worse on neos17 (0.31 -> 0.37). Bound-positive, one certificate short: **not graduated** (§5 bar 2); the flags stay OFF. Next: why bppc8-02 loses its certificate under the combination (throughput of the larger LP, or a separator effect), then re-panel |
| Step 2 bppc8-02 + HiGHS cut-row ageing | why the combination loses bppc8-02; hypothesis (§4): the per-node cost is my cut LP's churn, and HiGHS's own `performAging` (age only rows whose slack is basic, per-node ageing only of rows already ageing, an epoch per separation round's resolve, deletion every 5th epoch above `min(epochs, 10)`) removes it | **measured 2026-11-12.** Profiles (bppc8-02, 60 s, deterministic): the combination does *fewer* pivots than the default (75k vs 82k) but each costs more -- LU 254 vs 152 us/call, pivot loop 12.8 vs 8.1 s -- because the LP carries up to 100 cut rows on a 60-row model; the `SearchLp` rebuild is not the cost. HiGHS solves bppc8-02 at the root (0.36 s, 51 LP cut rows): the instance is a root-cut gap, not a search gap. Ageing port (`b6c4bc39`; unit test `search_lp_rows_age_as_highs_performaging`): churn falls (rows added 2747 -> 1981 at 60 s) but rows stay longer, LU 254 -> ~360 us, 2594 -> 5567 nodes -- **the churn hypothesis is falsified on bppc8-02**. Interleaved panel (`step2_ageing_panel.jsonl` + `.summary.log`, 62 rows, 20 s, deterministic, 186 solves, 0 violations): default 50, combination with HiGHS ageing **48**, with the old ageing **48** (they split 2122/blend2; bounds trade places on the open rows). The rule is kept as the faithful port (no measured difference); the combination stays OFF (-2 vs default). **Mode note:** under `deterministic=True` run 1 gets the caller's limit minus the 35 % #844 reserve (12.97 of 20 s) and no wall-clock re-entry (#1116), so this panel's solves had ~13 s; the earlier combination panel ran without the deterministic flag (full 20 s). Counts across the two panels are not comparable (p0201 certifies at 17 s, so it flips with the mode, not the code). Next: bppc8-02 is root cut strength (HiGHS closes it at the root) |
| Root cut strength (entry experiment; implied integers falsified, not merged) | question: is root cut strength what keeps the open rows open? Measured per row, before building (`data/highs-parity/root-strength/`, `root_now.py` + `compare.py`): discopt's root bound after cuts on today's default stack (root only, `max_nodes=2`) against HiGHS's root bound (`p3_gap_diagnostic.jsonl`, unchanged HiGHS build) | **2026-11-12: root strength is at parity, not the gap.** discopt's root is equal or better on 47 of 62 rows (`root_vs_highs.summary.log`). Of the 8 rows HiGHS certifies and we do not, ours is better on b-ball (4.58 vs 4.74 %), neos-911970 (3.28 vs 3.69) and enlight_hard (8.1 vs 58.1), and ~0.4 points behind on mik-1/2/3/5 and 0.14 on neos17 -- the mik gap is HiGHS's restarts (with `mip_allow_restart=false` HiGHS still certifies all four, 487-1,551 nodes), and §12.27 of the gap plan already put stripped HiGHS's mik root level within reach. The big root deficits are bppc8-02 (0.16 vs 4.04 %), gsvm2rl3, issue-2446: we certify two of them and HiGHS does not certify gsvm2rl3. **bppc8-02's root, traced:** HiGHS's 495 needs presolve AND its tableau separator (knock-outs: tableau off 487, clique/path off 495; presolve off 486.5); on HiGHS's written presolved model discopt's root is also 486.5; marking the one implied-integer column `h` (bin load, dual-implied) integer there takes **discopt to 504** and HiGHS to 494; on the original model with `h` integer both reach only 487, and on HiGHS's presolved model *without sparsify* (`presolve_rule_off=16384`) with `h` integer ours is 487 -- the gain needs sparsify and implied integrality together. HiGHS with sparsify off certifies the same set (`highs_sparsify_off.jsonl`; gsvm2rl3 at the 20 s edge 19.95/20.0 s), so sparsify is not a population lever and the one row it helps we already certify: not ported. **Implied integers, built and falsified:** HiGHS's `isImpliedInteger` (primal + dual detection, with dual detection counting only original/primal-implied integers and 1e-12 integrality) in MILP presolve behind `DISCOPT_MILP_IMPLIED_INT`; exact-oracle test over 20,000 random problems (347 checked, 0 violations). Entry result: root bound 486.5 -> 487 on bppc8-02 (objective rounding only), roots elsewhere move both ways by <= 0.6 points (`root_implied_int.jsonl`), and the full bppc8-02 solve **regresses** (certified 13 s -> bound stuck at 487 after ~1,650 nodes). Retired before merge (§5); the patch with its test is `implied_int_retired.patch`. **Found on the way (not root strength; next candidate):** with `h` integer and an infinite upper bound our node LPs cost 7.9 ms vs 1.6 ms with `h <= 6614` (`bppc8-02` + `h` integer: stuck at 487 vs certified in 7,203 nodes); dual degenerate pivots 135 vs 35 per warm solve, Bland activations 92 vs 12. HiGHS solves the infinite-bound model in 470 nodes. An integer column without a finite upper bound makes our dual simplex grind; unbounded general integers are common, so this is a class, to be measured on the corpus before any fix |
| Infeasible node LPs under dual degeneracy (the "unbounded integer" slowdown, root-caused) | the side finding of the root-strength row: bppc8-02 with its load column `h` integer and unbounded spends 7.9 ms per node LP (1.6 ms with `h <= 6614`) and stalls at 487 | **2026-11-12, fixed (bound-neutral).** Traced (`DISCOPT_LP_DUAL_TRACE`, now with entering/leaving indices and a `DUALPERTURB` line): 77 % of the dual pivots sat in 15-111 warm solves that ran to the warm stall cap (7,680 pivots, every one zero-length, Bland engaged for ~7,100) and then went cold. They are **infeasible** node LPs (the down-branches `h <= 486` below the LP value 486.5, hence more of them when `h` is integer), whose objective is `h` alone, so every reduced cost is 0 and the dual simplex wanders. The #1013 cost-perturbed attempt proved each one infeasible in 29-64 pivots, but `cost_perturbed_warm_solve` discarded every non-`Optimal` perturbed status -- right for unboundedness, wrong for infeasibility, which does not depend on `c`. Fix: a perturbed `Infeasible` whose Farkas ray re-certifies on the true `(A, b, l, u)` is returned (counter `DualCostPerturbInfeasible`); anything else is rejected as before, and the B&B caller re-verifies the ray before fathoming. The infinite bound was not the defect, only the trigger. Result on the reproducer: certified in 16.1 s / 5,965 nodes (was open at 487), 1.9 ms per node LP. Tests: the two #1935/#1945 audit tests now exercise their audits with the perturbation off (with it on, the warm solve proves those fixtures infeasible before any false `Optimal` forms) and assert the default path returns a certified `Infeasible`. **Bound-neutral panel** (`data/highs-parity/dual-perturb-infeasible/`, 62 rows, deterministic, 3,000 nodes, old path twice via a temporary build switch not in the tree): 0 violations; on all 59 rows that reproduce between the two old runs the new path is identical in status, nodes, objective and bound (neos-911970, 23588, neos17 differ between old runs). Fired on 4 rows (79 verdicts); single-run walls amur 18.2/18.5 -> 12.5 s, neos17 25.1/25.3 -> 20.8 s (directional, not a timing claim) |
| Time-boxed parity bet (stopped: kill criterion not met) | the 8 rows HiGHS alone certifies (mik-250-20-75-{1,2,3,5}, neos17, neos-911970, b-ball, enlight_hard). Kill criterion, set before measuring: one concrete difference, measured to account for most of the gap on >= 3 rows, or stop the parity push at 51/59 | **2026-11-12, stopped.** (`data/highs-parity/parity-bet/`.) (1) Matched node budgets (`matched.py`): the gap is per-node search quality, not throughput -- HiGHS closes b-ball in 102 nodes, mik-2/5 in 89/71, neos17 in 428, neos-911970 in 1,370; discopt's default is still 0.45-4.46 % open after 5,000 nodes. (2) HiGHS one-at-a-time knock-outs (`knock.py`, 11 arms): none stops HiGHS on any row; node separation is the only component that costs >= 7x nodes on 5 rows (mik-1 11x, mik-3 7x, mik-5 14x, neos-911970 16x, b-ball 11x); symmetry is irrelevant even on b-ball. (3) discopt's ported node separation (the step-2 combination) at the same budgets (`matched_combo.py`) moves the per-node bound most of the way on b-ball (4.46 -> 0.13 %), neos-911970 (2.52 -> 0.29), neos17 (0.45 -> 0.03), mik-2 (1.06 -> 0.05), but barely on mik-1/3/5 (-0.2 to -0.3 points), and costs 216-370 s per 5,000 nodes on the neos rows. (4) The cost has a different cause per row (`*_combo5k.summary.log`): neos17 -- infeasible cut-LP node LPs whose Farkas ray fails certification (109 exits) go cold and the primal phase 1 runs to the iteration limit (52 LPs, 2.36M phase-1 pivots, ~90 % of the time); neos-911970 -- the warm dual itself (111 s, 6 ms per solve); mik-2 -- no pathology. b-ball's HiGHS bound snaps -1.571 -> -1.5 at node ~101, consistent with objective-integrality rounding (one row, not followed). **No single build target spans 3 rows; per the criterion the HiGHS-parity push stops at 51/59.** Open, for whoever resumes it: node separation is HiGHS's dominant per-node lever and ours is sound; what blocks it is LP-engine robustness and speed on cut-augmented LPs (neos17's uncertified rays, neos-911970's dual), and mik-1/3/5's per-node gap with node cuts on |
| Uncertified rays on the search cut LP (parity push resumed, item 1) | the owner overrode the bet's stop ("parity before we move on"); item 1 of the resumed plan is neos17's uncertified-ray grind | **2026-11-12.** 8 of 8 uncertified exits captured (`DISCOPT_LP_DUMP_UNCERTIFIED`, `data/highs-parity/noise-rows/analyze_uncertified.py`) are on **feasible** LPs (HiGHS optimal, primal infeasibility 6e-17): the leaving row is a basic column 1.0e-9 / 1.96e-9 above a bound of 0, against the loop's 1e-9 tolerance; no eligible pivot repairs it, so the ray (g0 = -3e-9..0) cannot certify and the cold primal then ran to the iteration limit. `DISCOPT_LP_DUAL_NOISE_ROWS` (default OFF; `fad2eb7c`) tolerates such a row (<= 1e-7, HiGHS's primal feasibility tolerance); the bound stays the NS bound on the duals. neos17 combo, 5,000 nodes: 369 -> 78.5 s, uncertified exits 109 -> 0. Panel (`noise_panel.jsonl`, 20 s): default 51 = 51, combination 49 -> 50 (+blend2), 0 violations. **Parity unchanged at 20 s**: neos17 under the combination is still 0.42 % open (default 0.25 %): its per-node cost (78 s / 5,000 nodes vs ~28 s default) and node count (HiGHS 428) both remain. Next on the list: b-ball (combination at 0.05 %, HiGHS closes by objective-lattice rounding), neos-911970's dual speed on the cut LP, mik-1/3/5 |
| b-ball: objective lattice through inequalities (parity push, item 2; **graduated**) | b-ball maximises `x12` with `x12 <= x_k` and `2 x_k = sum of 8 binaries`: the optimum is a half-integer, but the lattice detector resolved only columns pinned by equalities. Generality first (§2): a static census of the 240-instance MIPLIB 2017 benchmark set (`data/highs-parity/obj-lattice-interval/latdetect.py`) finds the inequality-bounded pattern on 7 instances (assign1-5-8, CMS750_4, csched007, csched008, neos-4532248-waihi, neos-911970, ns1830653), beside 8 equality-only ones | **2026-11-12.** `interval_lattice` (exact rationals only; neighbours integral, fixed or equality-pinned, plus the row's own singleton slack as its sides; the model's own bounds, not root-propagated ones, which are rounded outward and would wrongly refuse) and the `optimum_only` cutoff (largest lattice point below an off-lattice incumbent). Exact-oracle test: 2,490 lattices hold at the true optimum; the plain cutoff would have fathomed the optimum in 105 of 73,077 checks, the corrected one in none. b-ball: certified at the root in 0.3 s (default and combination; was open at 20 s). Panel: 51 -> 52, 0 violations, graduated default-ON (`DISCOPT_MILP_OBJ_LATTICE_INTERVAL=0` opts out). **Parity: 52 / 59.** |
| Dominant per-node cost (parity push, items 1-3; sub-tolerance ladder falsified, not merged) | owner: "find and fix the dominant cost". Matched budgets (`data/highs-parity/subtol-ladder/`, deterministic): the base engine, not the step-2 combination, is the slow part -- neos-911970 27 ms/node (HiGHS 7.7), enlight_hard 14 ms/node (HiGHS 5); the combination adds 30-45 % | **2026-11-12.** neos-911970 (2,000 nodes): 491k primal phase-2 pivots vs 164k dual; 2,561 of 5,695 warm solves go to the #1953 sub-tolerance repair, ~130-190 primal pivots each, and a trace shows the repaired objective equal to the dual's to 1e-12 in 2,380 of 2,730 -- every repair triggered by noise-level "suspects" (open slacks, `d_j` ~ -1e-15 times infinite room makes the plain NS bound `-inf`). Built `DISCOPT_LP_SUBTOL_LADDER`: the check also tries the cheap rigorous rungs of the driver's node-bound ladder (implied slack upper bounds, open-column dual repair). neos-911970: repairs 2,729 -> 248, primal pivots 544k -> 57k, node-LP time 58.5 -> 26.4 s. **Panel** (`ladder_panel.jsonl`, 62 rows, 20 s): cert-clean, **52 -> 51** (-bppc8-02), blend2 14.9 -> 6.9 s, neos-911970's 20 s gap 3.2 -> 4.0 %. bppc8-02 explains it: with the ladder its repairs fall 3,580 -> 456 but it needs **52 % more nodes** (4,979 -> 7,586) and each warm dual costs more (0.83 -> 1.08 ms) -- the repaired vertex is a better warm start and branching point, so the repair's pivots are an investment, not waste. Not net-positive: retired before merge (§5), patch `subtol_ladder_retired.patch`. enlight_hard's dominant cost is different: the warm dual itself (48k of 64k node-LP pivots dual-degenerate, `DualPivotLoop` 9.0 of 13.8 s) |
| Dual degeneracy: perturb every warm dual from its first pivot (falsified, not merged) | the other dominant cost (enlight_hard: 48k of 64k node-LP pivots dual-degenerate). HiGHS perturbs costs up front; ours only after a 64-pivot degenerate run. `DISCOPT_LP_DUAL_PERTURB_FIRST` routes every warm dual through the #1013 perturbed solve plus true-cost clean-up (verdict-neutral by construction) | **2026-11-12.** Fixed budgets: neos-911970 node-LP time 63.1 -> 32.6 s (2,000 nodes), enlight_hard 7.4 -> 8.9 s (iterations 123k -> 72k, but two solves each). **Panel** (`perturb_first_panel.jsonl`, 62 rows, 20 s): cert-clean, **52 -> 51** (-p0201), wall on rows both certify 143 -> 159 s, neos-911970's 20 s gap 3.2 -> 4.1 %. Retired before merge (`perturb_first_retired.patch`). **Finding across this row and the ladder row:** two independent, sound ways of halving neos-911970's node-LP cost both leave its 20 s bound *worse* (3.2 -> 4.0 / 4.1 %), because each changes which optimal vertex the tree receives and the default's vertices branch better here. Per-node LP speed is not what binds the remaining rows; search quality per node is (as the matched-node measurement said: HiGHS closes them in 71-1,370 nodes). |
| **All-in HiGHS configuration (owner decision 2026-11-12)** | owner: "I am skeptical you are retiring things that HiGHS has and maybe that work for HiGHS" / "go all in on making this work". The per-component "net-positive alone" test was biased against HiGHS components, which compound (HiGHS survives every single knock-out on the hard rows; §12.29 of the gap plan said the same). **Method from here:** the HiGHS-ported components are judged together as one configuration; none is removed for being neutral or losing alone; when the configuration underperforms on a row, its behaviour is compared with HiGHS's on that row and the deviation is fixed. Removal only for unsoundness. | **Correction (§11):** the implied-integer and perturb-first rows above were retired on a per-component test that does not apply to HiGHS components; both are **restored** as members of `DISCOPT_HIGHS_CONFIG=1` (`crates/discopt-core/src/highs_config.rs`): `DISCOPT_HIGHS_SEARCH_CUT_LP`, `DISCOPT_HIGHS_SEPA_NODE` (replace), `DISCOPT_HIGHS_SEPA_CUTOFF_BOX`, `DISCOPT_LP_DUAL_NOISE_ROWS`, `DISCOPT_MILP_IMPLIED_INT`, `DISCOPT_LP_DUAL_PERTURB_FIRST`; HiGHS's sparsify is being ported to join them. Each member's own flag still overrides. The sub-tolerance ladder stays retired: it is not a HiGHS component (HiGHS has no such repair). The default is unchanged until the configuration beats it (§5 not overridden). |
| **Presolve noise-coefficient defect (P0, default path)** | found by the sparsify port's census (its rows carry fractional coefficients): the default-ON MILP presolve divided by, pivoted on and derived bounds through coefficients at the round-off level (~1e-16) that cancellation leaves on equality rows (where `cancel_entry` must keep them). discopt certifies under tolerance semantics; those rules reason in exact arithmetic and cut off tolerance-feasible points | **2026-11-12, fixed.** Reproduced without sparsify (`presolve_never_divides_by_a_noise_coefficient`: one 1e-16-scale entry on an equality row of random integer programs): before the fix **260 unsafe outcomes in 11,695 cases** -- reduced optima above the true optimum (e.g. 0 vs -1: a false bound nothing downstream catches) and postsolved points that pass the driver's check with a misreported objective -- after: 0 (11,693 exact, 2 caught by the driver). Fix: `Work::is_noise` (`|a| <= 1e-9 x` the row's largest): `doubleton_eq` and `aggregate` refuse such a pivot, both bound propagations and the implied-free test skip such an entry, a forcing row leaves such a column free, a singleton row whose coefficient is <= 1e-9 is left alone; and `solve_presolved` now also requires the postsolved point's objective on the original costs to equal the reduced solve's, else it solves the original. **Bound-neutral panel** (`data/highs-parity/presolve-noise/bound_neutral_panel.jsonl`, 62 rows, deterministic 3,000 nodes, old behaviour twice via a temporary switch): 0 violations, identical status/nodes/objective/bound on all 60 reproducible rows, the new check never fired. |
| #2235 (multicore cost of the serial search; the #2069 confirmation routed to the batched search) | #2196 made this search the default on 1-thread panels (r1-r4 all at 1 thread). It is a port of HiGHS's default serial search (HiGHS 1.15's parallel workers are opt-in, `parallel=on`), so on a multicore machine an LP-bound tree loses the batched search's parallel node LPs. Measured on `portfol_classical050_1`'s #2069 confirmation master (641 x 1089, 4 threads): HiGHS search 1648 nodes, 211.7 s, `NodeLpSolve` 200.6 s serial, 965 dual pivots per node LP; batched (`DISCOPT_HIGHS_MIP_SEARCH=0`) 1563 nodes, 36.7 s, 380 pivots per LP. Fix: `MilpOptions::batched_search` (binding `batched_search=`, `milp_simplex.solve_milp(batched_search=)`), used only by `milp_highs._run_simplex_engine`; every other call site keeps the default route, unchanged by construction | 21 confirmation masters of the in-repo `minlplib_nl` corpus (`DISCOPT_CONVEX_ROUTE_OA_MASTER=highs`), 4 threads, 60 s, 3 interleaved reps: sum of median walls 20.2 s (HiGHS search) vs 2.3 s (batched), all certified by both, worst batched loss tls2 0.05 -> 0.12 s, `cvxnonsep_psig40r` master 2 19.2 s -> 1.2 s. `test_2059_soc_outer`'s solve without pyscipopt (CI's slow lane), interleaved: 250.2 / 257.2 s -> 73.9 / 76.0 s, same certified objective. Review round (1 thread, same masters, 3 interleaved reps): 21.5 s vs 3.5 s, batched slower on the small masters by up to 0.27 s (`cvxnonsep_psig40r` master 1, 0.20 -> 0.47 s). End to end over the 21 instances, old vs new confirmation, SCIP present at 4 and 1 threads and absent at 4: 21/21 certified in every arm, no claim withdrawn, the same engine confirmed each claim (portfol falls through to SCIP in both arms), 126 bound <= objective and feasible-point checks clean; without SCIP 279 s -> 96 s for the 21 solves. Tests: `batched_search_option_keeps_the_batched_search` (Rust), `test_2235_confirmation_batched_search.py` |
| #2235 node basis (falsified, not merged) | hypothesis: the 2.5x dual pivots per node LP above come from the missing port of HiGHS's LP basis storage and recovery (`NodeData::nodeBasis`; `backtrack` / `backtrackPlunge` / `openNodesToQueue` call `setStoredBasis` + `recoverBasis`), since after a backtrack the sibling's LP starts from the basis the closed subtree solved last. Built faithfully behind a flag, with recovery refused across a change of the search LP's rows | entry, the issue's master: pivots per node LP 965 -> 447 and 117 -> 58 ms, but the tree grew past the 5000-node probe cap (1648 -> 2705 + 1191 nodes after escalation), 217 -> 259 s. Panel (`d2_flag_panel.py`, MIPLIB-38+M, 62 rows x 3 reps, 20 s, 1 thread): cert-clean, certified 147 = 147, but nodes over the 46 rows both certify 17,953 -> 70,827 (`neos-1425699` 10,291 -> 57,842, `bell5` 1,365 -> 5,875); LP iterations per node fell on every branching row. Per site: the `openNodesToQueue` recovery alone gives the `neos-1425699` blow-up, the `backtrack`/`backtrackPlunge` recovery alone is mixed (`jijia` 1030 -> 553, `kaihu` 1666 -> 1315, `bell5` 1365 -> 3946) and still grows the issue's tree (249 s). The leaf basis the search keeps steers degenerate node LPs to more integral vertices. **Falsified as a default; not merged.** |
| #2235 follow-up (open: the serial search on multicore machines) | every in-house MILP call other than the #2069 confirmation still runs this search where its route applies: `milp_simplex.solve_milp` callers, pure LP/MILP under `DISCOPT_LP_ENGINE=rust` (CI's `Python Rust engine` lane), decomposition masters (the OA lazy master is excluded by `lazy.is_none()` and stays batched). The graduation (1d-5 r1-r4) was measured at 1 thread only. Candidate fixes: (a) port HiGHS 1.15's opt-in worker parallelism (`HighsMipSolver::run` workers, `getMaxNumWorkers = ceil(1.7 x threads)` under `parallel=on`; per-worker LP, domain, pseudocost, cut and conflict pools, synced each round) as `DISCOPT_HIGHS_MIP_WORKERS`, default OFF until its panel; (b) leave the default and record the multicore cost. A thread-count-dependent route choice is not a candidate: it would make the default tree depend on the machine | the deciding panel, not yet run: `d2_flag_panel.py --flag DISCOPT_HIGHS_MIP_SEARCH --off-value 0` on MIPLIB-38+M, 3 reps, 20 s, `--jobs 1`, at `RAYON_NUM_THREADS=4` and at the CI runner's core count, with §5's bars; the same panel with (a)'s flag in place of the route flag decides (a). Until it runs, the multicore cost stands as measured in the #2235 row |

- **2026-11-12 -- config deviation on p0201 (warm flip + noise-row Farkas cost).** HiGHS closes p0201 in 5 nodes / 0.7 s; the configuration timed out (20 s) where the default certified at 17 s. Two measured costs: (a) 162 warm-start rejections, every one dual infeasibility on boxed columns only, each sending the node LP to primal phase 1 (62k pivots). HiGHS repairs these in `correctDual` by flipping the column; `DISCOPT_LP_WARM_FLIP_BOXED` joins the configuration: rejections 171 -> 0. (b) The noise-row branch (`dual_noise_rows`) ran 2,518 times per 100 nodes at 4.2 ms each -- 10.7 of 11.5 s of `DualPivotLoop` -- because an uncertified ray first went through the full Farkas ladder including the exact-rational rung. A noise-level row whose ray does not certify is tolerated anyway, so it now uses the floating-point rungs only (`farkas_ray_certifies_cols_float`; certifying through raw/cleaned is as rigorous as before, only the exact rung is skipped): `DualPivotLoop` 11.5 s -> 1.6 s per 100 nodes. p0201 under the configuration: certified 7615 in 6.1 s / 225 nodes (flip off: 10.3 s / 103 nodes; default in the same session: not certified at run 1's 13 s, 17 s in the last panel).

- **2026-11-12 -- config deviation on blend2 (factorizations per node LP).** blend2 under the configuration ran 24,320 LU factorizations for 7,841 node LPs (3.1 per LP) against 1.05 on the default, and `LuNumeric` was 10.9 of 20 s. Perturb-first built two LUs per LP that HiGHS does not: (1) it threw away the start factor already prepared on the true costs and re-prepared the same basis on the perturbed costs, and (2) it re-prepared the perturbed optimum's basis to clean up on the true costs. HiGHS perturbs and removes the perturbation on one factor (`HEkk::cleanup` recomputes the duals). Now `PreparedDual::repriced` re-verifies the start's preconditions on the perturbed costs with the existing factor, and `with_clean_costs` re-prices the verified-optimal final basis on the true costs inside the dual loop (x_B is cost independent; a dual-infeasible re-price falls through to the old clean-up). Test `in_loop_clean_up_matches_the_two_factor_clean_up` (200 random LPs: in-loop clean fired 191, all equal to the fresh-factor clean-up at 0 pivots; re-pricing equal to a fresh prepare 200/200). Only perturb-first (a config member) uses either path, so the default is untouched. blend2: 1.19 LUs per node LP, 9,121 nodes in run 1 vs 5,454 -- still not certified (incumbent 17.73 vs the default's 7.599; next).

- **2026-11-12 -- config deviation on blend2 (implied integers in heuristics).** One member off at a time on blend2: only `DISCOPT_MILP_IMPLIED_INT=0` certifies (562 nodes, 4 s; HiGHS 67 nodes, 2.2 s). Presolve marks 24 implied integers (the `PresolveImpliedInt` counter read 0 because it was incremented before the nested search reset the counters -- §11: an earlier "0 detected" in this investigation was that broken counter; fixed). We made them full integers everywhere; HiGHS keeps them in `integral_cols` (branching, cuts, propagation, reduced-cost fixing) but not `integer_cols`, which every primal heuristic and `checkSolution` use (`HighsPrimalHeuristics.cpp:44`, `HighsMipSolverData.cpp:165`). With them rounded/fixed by the heuristics, RENS/sub-MIP/randomized rounding found nothing and 9-11 incumbent snaps were refused. Now `MilpOptions::implied_int_cols` carries presolve's list and the heuristics (RENS/RINS fixings, randomized rounding, stall re-dive, rounding, dive repair, snap, polish, seed validation) use a true-integer mask; branching, node integer feasibility, cuts, FBBT, rc-fixing, the lattice and sub-MIPs' own types keep the full mask. Soundness: implied columns are continuous in the original model, and the postsolve feasibility/objective checks still run on every result. One real bug found and fixed on the way: with implied columns the lattice holds only at an optimum (an incumbent may be off it), so the lattice is forced `optimum_only` -- without that the new test `implied_integer_columns_are_continuous_for_heuristics_only` certifies 4.5 when the optimum is 4. Measured (config, 20 s, interleaved): blend2 timeout (18.35) -> optimal 7.598985 in 466 nodes, 3.3-3.7 s; bppc8-02 14.1 s -> 7.3-7.7 s; iskar identical (0 implied); **23588 15.3 s -> 17.9-24.6 s** (137 implied columns; heuristics now succeed but sub-MIP time 0.75 -> 4.9 s) -- the next deviation to chase. Under `DISCOPT_HIGHS_CONFIG=1` the lib suite has 7 failing tests, the same 7 on the unchanged tree (golden/basis-path tests written against the default); not yet triaged.

- **2026-11-12 -- config panel after the p0201, blend2 and implied-int fixes** (62 rows, 20 s, 1 thread, `data/highs-parity/config-panel/panel_2026-11-12_r3.jsonl`): `DISCOPT_HIGHS_CONFIG=1` **52** vs default **52** (was 49 vs 52, then 50 vs 52), total wall 348.0 vs 391.2 s, 0 violations. The configuration now certifies gsvm2rl3 (15.5 s), which the default does not, and loses only 23588 (default 14.2 s; config 20 s limit). Not yet ahead of the default, so it stays opt-in (§5); 23588 is the next deviation (sub-MIP time 0.75 -> 4.9 s since implied ints stopped breaking the heuristics).

- **2026-11-12 -- 23588 under the configuration (open; one hypothesis falsified).** HiGHS: 623 nodes, 13.0 s, root with one restart ~3.9 s, finds 8090 by node evaluation at 10.4 s, then closes at the restart on the integral objective. Default: 1,551 nodes, 13.8 s. Configuration: 1,272 nodes, 18.3 s once, then four runs in a row at the 20 s limit with incumbents 8090-8113 (sub-MIP budgets are wall-clock, so this row is not node-deterministic under the config). Phase deltas config - default: node separation +1.0 s (the ported tableau separator: 17 ms per call, 665 of 789 ms), LU +0.9 s (larger node LPs from the persistent search cut rows), dual prepare +0.9 s, c-MIR +0.3 s, sub-MIP +0.3 s. **Hypothesis falsified:** `separate_node` builds a fresh `TableauSeparator` every call, while HiGHS keeps one per solve whose `numTries` throttles it (`maxTries = 5000 + 50 numCalls + lpIters/10`). Persisting the counters (temporary global, A/B interleaved) changed nothing: ~42 node calls x ~100 tries never reach the 5,000 cap within 20 s, and separation time was 784 vs 874 ms. Not built. The gap on this row is spread across phases; the deciding difference is when 8090 is found (default earlier, HiGHS at 10.4 s).

- **2026-11-12 -- re-measured: uncertified Farkas rays on cut-augmented node LPs (neos17, 5,000 nodes, deterministic, 1 thread; `data/highs-parity/noise-rows/neos17_5k_remeasure_*.summary.log`, script alongside).** The parity bet recorded the combination (`SEARCH_CUT_LP` + `SEPA_NODE` + `SEPA_CUTOFF_BOX`) at ~370 s for 5,000 nodes with 109 uncertified rays, 2.36M phase-1 pivots and 1.99M EXPAND steps. Now: **combination 35.5 s**, gap closed at 2,332 nodes (`Phase1Pivots` 42k, `ExpandMinSteps` 26k, `DualExitFarkasUncertified` 91, `LpVerdictIterLimit` 50); **configuration 46.3 s**, gap closed at 4,347 nodes, **0 uncertified rays** (3,116 noise rows tolerated); default 37.9 s, node limit (38 uncertified, 30 iteration-limit verdicts). Explanation (noise-rows row above): the "infeasible" node LPs were not infeasible -- HiGHS solves the captured LP to optimality (`testdata/neos17_cut_lp_noise_row_lp.json`) -- the warm dual simplex stalled on a leaving row infeasible only at the noise level (<= 1e-7), whose ray cannot certify, and fell back cold into phase 1. The fixes since (certified perturbed-infeasible verdicts, noise-row toleration after an uncertified ray, the cheap-Farkas rung for such rows) remove the grind; no verdict is ever returned on an uncertified ray. The remaining 30-50 iteration-limit verdicts occur in the default as well (not cut-LP specific).

- **2026-11-12 -- 23588: restarts falsified, heuristic effort ported.** (1) HiGHS without restarts is *faster* on 23588 (`mip_allow_restart=false`: 8.75 s, 1,081 nodes, vs 11.3 s with them): restarts are not the lever. (2) Entry experiment: the configuration with sub-MIPs off certifies in 12.6 s, deterministic (1,258 nodes twice), and its top-level root cut loop is 1.1 s -- the "5.8 s root" was the sub-MIPs' own root loops. (3) HiGHS bounds node heuristics by LP-iteration effort (`moreHeuristicsAllowed`, 5 %); we had only a node stride. Ported as `DISCOPT_HIGHS_HEUR_EFFORT` (config member, `highs_search/heur_effort.rs`, sub-MIPs charged as `solveSubMip` charges them). (4) Per-call trace: our sub-MIPs on 23588 are the root RENS (2.0 s, with a nested RENS of 0.64 s) and one in-tree RINS (1.3 s, nested 0.24 s) -- the same schedule and similar cost as HiGHS's two root sub-MIPs (`L` at 1.5 and 2.5 s). So the remaining 23588 gap is not heuristic effort: the config's search takes ~1,630 nodes where HiGHS takes 1,081 at a similar cost per node, and the sub-MIP incumbents do not shorten it. With the gate: 23588 17.9-18.7 s (still above the default's 13-14 s, under 20 s), blend2 3.1 s, bppc8-02 6.3 s (was 7.5).

- **2026-11-12 -- config panel r4 (after `DISCOPT_HIGHS_HEUR_EFFORT`; `data/highs-parity/config-panel/panel_2026-11-12_r4.jsonl`): `DISCOPT_HIGHS_CONFIG=1` 53 vs default 52 certified, 348.7 vs 380.2 s total wall, 0 violations.** First panel where the configuration certifies more than the default: everything the default certifies (23588 at 19.9 s, at the edge) plus gsvm2rl3 (12.9 s). Before graduation, per §5: the 23588 margin (node count, next) and a repeat run.

- **2026-11-12 -- 23588 node count: no systematic deviation (measured, nothing built).** With heuristics out of both (ours `DISCOPT_MILP_SUBMIP=0`, HiGHS `mip_heuristic_effort=0`, no restarts) the counts are 1,258 vs 1,081. Root after cuts: ours 7738.8 (42 rounds) vs HiGHS 7747.05 (30 rounds, its `2 sqrt(maxTreeSizeLog2)` cap); presolve is identical (137 x 368, 137 implied integers); HiGHS's root does not depend on clique or implied-bound cuts (`HS_NO_CLIQUE`/`HS_NO_IMPLB`: 7747.05 either way). The root LP is massively dual degenerate: at the same objective 7649.866 our vertex and HiGHS's differ in 210 of 368 columns. **The root bound and the tree are chaotic in that vertex**, same code, only the root's starting basis changed (temporary loader, reverted): root 7738.8 (cold) / 7756.7 (our own basis reloaded warm) / 7737.2 (HiGHS's LP basis); full solves 1,258 nodes 12.7 s / 1,457 nodes 13.3 s / **4,311 nodes 30.2 s**. A stronger root did not shrink the tree. With sub-MIPs on, the count ranged 1,630-2,071 across runs (wall-clock sub-MIP budgets). HiGHS's 1,081 is one draw from its own equally sensitive process. Matching it would mean matching HiGHS's simplex vertex selection (its dual simplex pricing and perturbation), which is a port of the LP engine, not a fix of the search; recorded, not attempted.

- **2026-11-12 -- GRADUATED: `DISCOPT_HIGHS_CONFIG` default-ON in the MILP engine.** Repeat panel r5 (`data/highs-parity/config-panel/panel_2026-11-12_r5.jsonl`): configuration **54 vs 52** certified, 336.5 vs 374.8 s, 0 violations (r4: 53 vs 52, 0 violations); it certifies every row the default does plus gsvm2rl3 and enlight_hard. **Scope:** the graduation was measured on MILP solves, so it is scoped to the MILP engine. `highs_config::enabled()` (the engine's members) defaults ON; the four LP-level members in `SimplexOptions::default()` -- every LP outside the engine (spatial B&B, NLP-BB, Python LP bindings) -- stay off unless `DISCOPT_HIGHS_CONFIG=1` is explicit (`highs_config::lp_default`), and the MILP driver sets them on its own options (`dual::milp_lp_members`, at `solve_milp_node_search`'s entry). **Bound-neutral check of that scoping** (`data/highs-parity/graduation/`, 58 rows, deterministic 3,000 nodes, unset vs `=1` twice): identical status/nodes/objective/bound on all 55 reproducible rows, 0 violations (3 rows wall-clock noisy between the two `=1` arms). **Suites:** `cargo test -p discopt-core --lib` 1,136 passed with the switch unset and with `=0`; `pytest -m smoke` 4,718 passed; adversarial suite 19 passed. Tests that pin the pre-graduation engine name it: `cmir::LEGACY_DEFAULTS` now also reads the switch as off (golden pivot counts, the #2163 refusal probe, which also checks its bound property under the graduated engine); the dual-simplex fixture tests use `legacy_lp_opts`/`config_lp_opts` and the #2142/#2212 fixtures are additionally pinned to HiGHS's optimum under the configuration (2142: 0.2397017272 vs 0.2397017202); the OA exit-gate control (`test_oa_exit_gate_verifies_incumbent`) runs the previous engine in a child process, because under the configuration no budget 1-13 hands the gate a verifier-rejected point (measured). Opt-out: `DISCOPT_HIGHS_CONFIG=0`, or any member's own `=0`.

- **2026-11-12 -- after graduation: the remaining HiGHS-only rows (mik-250-20-75-{1,2,3,5}, neos17, neos-911970) are one class: bound progress per node.** On the 58 rows of `p3_gap_diagnostic.jsonl`: HiGHS 55, discopt 50 (+ gsvm2rl3, which only discopt certifies). Measured on mik-250-20-75-5 (HiGHS no restarts: 588 nodes, 4.3 s), all with temporary probes, reverted:
  - **Not the primal side.** Our root bound is *stronger* than HiGHS's (-52,363 vs -59,080), and seeded with the optimal point (`DISCOPT_MILP_SEED_POINT`, presolve off, sub-MIPs off) we still need 3,267 nodes (unseeded 4,071).
  - **Node separation is HiGHS's lever and ours is weak.** HiGHS with tableau/path/mod-k off: 94,930 nodes, unsolved at 60 s; each alone off: 4,374 / 3,484 / 2,694 nodes. Ours with node separation off: 5,087 vs 3,267 (1.6x, not >160x).
  - **Falsified:** HiGHS's `computeBasicDegenerateDuals` (knock-out `HS_NO_BDD`: 588 -> 622 nodes); more node rounds (`NODE_GMI_ROUNDS` 3 -> 20: identical); more cuts per node (200 instead of 20: 5,551 nodes, worse); a greedy 0.1-parallelism pick from the search pool (6,695 nodes, worse).
  - **Found (structural deviation):** our node rounds generate as many cuts as HiGHS's (tableau 26 / path 16 per call vs HiGHS 46 / 24; `HS_TRACE` vs a per-separator trace) but **select 1 per call** (259 calls, mean 1.0) from a fresh per-node `CutPool`, and the other ~40 are discarded; HiGHS keeps every generated cut in its global pool and selects ~10 per node round (157 rounds, mean 10.2) from everything accumulated. Retaining all generated cuts in the search's pool (probe): mik-5 seeded 3,267 -> **2,560 nodes**; under the real configuration at 20 s the bound improves on mik-2/3/5, neos17, neos-911970 and worsens on mik-1, no new certificate. The faithful form is HiGHS's single global `CutPool` serving both the root and the search (node cuts added to it, `CutPool::separate` over it at every node); the earlier "2.1c" attempt seeded such a pool from the root but discarded node-generated cuts, so it did not test this. Next build target.


- **2026-11-12 -- step 2.1d, one global pool for the HiGHS search (`DISCOPT_HIGHS_SEARCH_GLOBAL_POOL`; **retired before merge**, §5: the implementation is `data/highs-parity/search/step21d_global_pool_retired.patch`, the measurement `step21d_global_pool.txt`).** Built as the previous entry named it: the search takes the root's ported `CutPool` (ages and LP membership; the root cleanup now reports dropped cuts with `lp_cut_removed`), ages it five times (`HighsMipSolver.cpp:229-235`), and each node round runs tableau/path/mod-k **into** it over the global box (`separate_node_into`), then `CutPool::separate` over the whole pool at the node point and node bounds (`select_node_cuts`, `HighsSeparation.cpp:139-158`); selected cuts become search-LP rows, every row removal is reported, a node that does not separate ages the pool. The batched path keeps per-node pools. Sound (reference-point checker with HiGHS's optimum: 266,982 separator cuts and 15,644 search cuts/rows checked, 0 violations; 16,754 node bounds, 0 bad). **Not helpful as is:** mik-5 seeded 3,267 -> 16,935 nodes (uncertified at 60 s); selection stays at **1.33 cuts per round** (HiGHS 8.85) although 41.6 cuts are generated into the pool per round. Retention was not the binding constraint; **the cut population is**: in the first root round (same LP point, same 150 cuts accepted, same best score) 3 of 11,175 pairs of our cuts are <= 0.1 parallel against HiGHS's 8,325 (median parallelism 0.385 vs 5.8e-05), so HiGHS's 0.1 filter admits ~1. The separation boxes differ on 120 of 270 upper bounds (column 0: ours 3.0, HiGHS 239.8); `DISCOPT_HIGHS_SEPA_CUTOFF_BOX=0` does not change the rate. (The earlier probe's 2,560 nodes came from its ad-hoc top-20 pick, which has no parallelism filter.) 20 s panel, 9 rows interleaved: bound better on mik-1/2/3 and neos-911970, worse on neos17, nothing certified or lost. Next: which separator input makes our root cuts parallel (box, vbounds, aggregation choice) -- the same defect likely throttles the root: on mik-5 seeded 117 of its 118 rounds selected 1 cut (temporary trace) where HiGHS's seeded root selects 29, 49, 53, 40, 49, 41, ... (`HS_DUMP_POOL`).

- **2026-11-12 -- next lever: why our cuts are parallel.** Step 2.1d shows the selection, not the retention, is the limit: `CutPool::separate` admits ~1.3 of our cuts per round (HiGHS 8.85) because ours are nearly all mutually parallel (> 0.1). At the first root round on mik-5 seeded -- same LP point as HiGHS, same 150 cuts accepted, same best score -- only 3 of 11,175 pairs of our cuts are <= 0.1 parallel against HiGHS's 8,325 (median 0.385 vs 5.8e-5), and our root takes one cut in 117 of 118 rounds. The separation box differs on 120 of 270 upper bounds (column 0: ours 3.0, HiGHS 239.8). To find: which separator input (box, variable bounds, aggregation) makes the cuts parallel (`step21d_root_pool_{parallelism,box}.py`).

- **2026-11-12 -- the parallel-cuts lead traced, and its premise qualified.** In the seeded first root round, HiGHS's cuts are sparse (first cut: columns 0-20 and 195, 22 nonzeros) and ours carry ~44 more columns (99-191). Those 44 columns are **fixed at 0 in HiGHS's global domain** in that run and open (ub 1-4) in ours: HiGHS had applied root reduced-cost fixing against the seeded incumbent before separating, while our seeded diagnostics ran with `DISCOPT_MILP_SUBMIP=0`, which also disables our root reduced-cost block (it runs when `DISCOPT_HIGHS_SEPA_PROPAGATE` or root RENS is on). So the parallelism comparison was partly a setup artifact. Checks: (a) ours seeded with `DISCOPT_HIGHS_SEPA_PROPAGATE=1` (root FBBT + reduced-cost fixing each round, 27 rounds propagated): 4,958 nodes vs 3,267 -- worse; (b) HiGHS unseeded knock-outs on mik-5: root reduced-cost fixing off 334 nodes (vs 588), node reduced-cost fixing off 1,589, both off 734 -- reduced-cost fixing is not HiGHS's lever here (separation is: >160x). **State of the six rows:** the deviation is in what our node separation produces per round under real (unseeded) conditions; the instruments built for it (per-separator counts, pool selection counts, the seeded comparison) are recorded above; the unseeded per-round cut comparison is the next measurement.

- **2026-11-12 -- mik-250-20-75-5 unseeded, graduated default (20 s; temporary per-separator trace, reverted).** Two gaps, the first the larger: (1) **separation frequency** -- 44 node separation rounds in 3,348 nodes (1.3 %) against HiGHS's 157 main-loop installs, each separated, in 588 nodes (27 %); our search plunges far longer between queue installs (seeded: 247 rounds in 3,267 nodes, 7.6 %); (2) **cuts per round** -- 2.9 selected on average (24 of 44 rounds select 1; tableau 33.9 and path 7.3 generated per round) against HiGHS's 10.2. The plunge-or-queue decisions (`nodeToQueue = nodelb > optimality limit`, `backtrackPlunge`'s ancestor-score comparison) are replayed bit-exact against HiGHS given the same inputs (`replay_search.rs`), so (1) comes from the inputs: the incumbent's arrival (HiGHS has the optimum at node 129) and the pseudocost scores. Next: per-node trace of `backtrackPlunge` decisions (SKS/SKP records) on both sides on this row to see which input makes ours keep plunging.

- **2026-11-12 -- mik-5 plunge decisions (temporary trace, reverted).** HiGHS (`HS_DUMP_SEARCH`): 169 main-loop installs (164 best-estimate), 175 `backtrackPlunge` decisions of which 62 send the node to the queue (`nodelb > optimality limit`), plunge limit hit once. Ours with sub-MIPs off (600 nodes): 212 decisions, 1 to the queue by the optimality limit, 55 by the ancestor-score switch, 6 separation rounds. The cause there is the incumbent: ours is -27,365 (optimality limit ~-27,237) while HiGHS holds the optimum -51,532 from its second root sub-MIP at 1.0 s, so almost no node clears the limit and the search plunges. With sub-MIPs on, our 20 s incumbent is -50,684 (HiGHS's optimum at 1.0 s). So on mik the primal side (how fast the optimum is found) and the per-node side (seeded: 3,267 vs 588) compound. Next, in order: (1) why our root sub-MIPs do not find -51,532 at the root as HiGHS's second `L` does (same RENS/RINS schedule, different result); (2) the per-node gap with the optimum known.

- **2026-11-12 -- in-tree sub-MIP schedule (falsified as the primal lever).** Our in-tree RENS/RINS runs at most every `SUB_MIP_BATCH_STRIDE * 64` = 1,024 nodes (backing off to 4,096); HiGHS calls RINS at every heuristic slot its effort budget allows (mik-5: RINS at nodes 108 and 129 find -50,872 and the optimum -51,532). With the stride removed under the graduated configuration (temporary switch; the HiGHS effort gate still applies), 20 s, the six rows run 2-5x more sub-MIPs but: mik-5 incumbent unchanged (-50,684), mik-3 -49,788 -> -51,906 (opt -52,242), mik-1/2 equal, neos-911970 worse (58.09 -> 60.69), no certificate; bounds worse on several rows. So the sub-MIPs run often enough; what differs is what they find. Next: run our RINS on HiGHS's node-129 neighbourhood (its incumbent and LP point from `HS_DUMP_SEARCH`) to compare the sub-MIP outcome directly.

- **2026-11-13 -- sub-MIP presolve (`DISCOPT_HIGHS_SUBMIP_PRESOLVE`, config member).** Root profiles of neos17 / neos-911970: 5.8 s of each root is 4 sub-MIP calls (HiGHS's root is done by ~1.3 s), and our sub-MIPs skipped the MILP presolve (gated to the top level) while HiGHS presolves every sub-MIP (`solveSubMip`). With it: mik-250-20-75-5's root finds the optimum -51,532 (was -39,884), its root sub-MIP time 3.0 -> 1.7 s, its 20 s bound -52,146 -> -51,961 (oracle -51,532); neos rows unchanged within noise. Panel: 53 = 53, 348.7 vs 356.9 s, 0 violations. Kept as a member (HiGHS component, sound, neutral-to-positive). Not yet ported from `solveSubMip`: the stall limit (`mip_max_stall_nodes` 12) and leaf limit (500), and presolve for seeded RINS (HiGHS passes no seed; it uses `objective_bound`).

- **2026-11-13 -- sub-MIP work limits (`DISCOPT_HIGHS_SUBMIP_LIMITS`, config member).** Ported `solveSubMip`'s 500-leaf and 12-stall-node limits (the stall check at install, `HighsMipSolver.cpp:641-650`). On neos17, neos-911970, mik-1, mik-5 (20 s) the stall rule fired 0 times and results are within noise: our sub-MIPs' ~1.45 s each is spent in their roots (5.8 s of `RootCutLoop` on neos17 is almost all inside the 4 sub-MIPs), not their trees. HiGHS's sub-MIPs also run root RENS (nesting is faithful), so the open question is the per-sub-MIP root cost. Kept as a member (faithful, sound, neutral).

- **2026-11-13 -- root time on neos17 / neos-911970 (temporary trace, reverted).** Top-level root 3.3 s / 4.4 s (HiGHS ~1.3 s / ~1.7 s), of which ~2 s is two sub-MIPs of ~1 s each (presolved RENS 331x621 / 380x418; seeded RINS over the cut LP 511x684 / 888x266, not presolved), each with a nested RENS of ~0.1 s. HiGHS's root sub-MIP on neos17 takes ~0.8 s (`L` at 1.3 s after ~0.5 s of separation), so per sub-MIP the cost is comparable; we run two at the root where HiGHS's log shows one before the tree. The larger gap on both rows is again the tree: ~1,800 / ~500 nodes in the remaining 17 s without closing, against HiGHS's 428 / 1,370 nodes to certify. All six open rows are therefore one class -- bound progress per node -- with the inputs measured so far (separation frequency 1.3 % vs 27 % of nodes, 2.9 vs 10 cuts per round on mik-5).

- **2026-11-13 -- branching inputs on mik-5 (temporary traces on both sides, reverted).** (1) LP degeneracy factor (`computeLPDegneracy`; >= 10 disables strong branching): 1.0 at every branching on both sides (HiGHS 670, ours 629) -- not the difference. (2) `minreliable` is 8 throughout ours and the strong-branch iteration budget never binds (2,341 of ~106,000). (3) **Retracted (§11):** an intermediate comparison of "strong-branch probes" counted HiGHS's `SBD` dump records (364) against our probe LPs (186) and read it as "half the strong branching"; `SBD` is `branchDownwards`/`branchUpwards` (dive/branch steps), not a probe, so that comparison was void. HiGHS's probe count is not in the dump. Our probes cluster in the first 50 branchings (158 of 186) and then nearly stop as pseudocosts become reliable, which is the expected reliability behaviour; whether HiGHS's differs needs a probe counter on its side.

- **2026-11-13 -- strong branching on mik-5, counted properly (temporary counters in HiGHS's `selectBranchingCandidate`, reverted).** HiGHS: 1,651 probe LPs over 670 selections in 588 nodes; ours: 186 over 397 branchings at the same node count. The difference is trajectory, not the reliability rule (minrel 8 on both; the port's `isReliable` matches): HiGHS's candidates are 94-100 % reliable in its first 100 selections (238 probes, then ~0.5 per selection), then reliability collapses to 3-30 % between selections 100 and 325 -- right after its in-tree RINS finds -50,872 and the optimum -51,532 (nodes 108 / 129) and the search moves to a region whose fractional columns were never sampled -- and it probes ~2.6 per selection there. Ours stays reliable after its first 50 branchings (158 probes) because its search stays in the first region, consistent with its weaker incumbent. So the strong-branching gap is downstream of the primal gap (when the optimum is found), not a separate deviation.

- **2026-11-13 -- mik-5 under the graduated default: presolve, seeds and the per-node gap.** 60 s, graduated default vs ablations: default 9,722 nodes, uncertified (bound -51,719); presolve off 6,209 uncertified; sub-MIPs off 17,380 uncertified; **presolve and sub-MIPs off: certified in 42.9 s, 4,071 nodes**; `DISCOPT_HIGHS_CONFIG=0` 20,201 uncertified. Dominated column pairs are not the cause (skipping them: 17,163 / 10,370 nodes). The presolved root has the *better* bound (-53,083 vs -53,624) but its root incumbent is -26,594 against -51,206 on the original model, with no heuristic counter differing: the root runs 150 vs 119 cut rounds, its LP points differ, and so do the rounding heuristics' results -- the same root-path sensitivity as 23588. HiGHS seeded with the optimum (`--read_solution_file`): 482 nodes, 5.5 s. **Correction (§11):** a "seeded" run of our default reported earlier in this session (12,698 nodes at 90 s) was not seeded -- `DISCOPT_MILP_SEED_POINT` is read at driver depth 0 and a presolved solve searches at depth 1, so the seed was ignored; the valid seeded comparison is presolve off: 3,267 nodes vs HiGHS's 482 (6.8x), the per-node gap. Minor finding on the way: sub-MIPs launched from a presolved top-level solve read depth 2 and are budgeted as nested (half the time left instead of a quarter, `try_rens_highs` `nested`).

- **2026-11-13 -- fix: root sub-MIPs of a presolved solve were budgeted as nested.** `try_rens_highs` decided "nested" by `MILP_DEPTH > 1` ("the top-level driver reads 1"); since the MILP presolve the top-level search runs at depth 2, so every root RENS/RINS of a presolved solve got the nested share (half the time left instead of a quarter). Now `in_sub_mip()` (launched from inside a heuristic sub-MIP), the documented intent. Panel (`data/highs-parity/submip-presolve/nested_share_panel.jsonl`, 62 rows, 20 s): 53 = 53, 329.0 vs 330.2 s, 0 violations -- neutral, kept as the intended behaviour.

- **2026-11-13 -- mik-5 bound vs nodes, both seeded with the optimum (sub-MIPs off on ours, presolve on; HiGHS `--read_solution_file`, `mip_max_nodes`).** Global dual bound at 50 / 150 / 300 / 480 nodes: HiGHS -60,336 / -59,983 / -56,169 / **-51,742** (closes at 482); ours -53,590 / -53,516 / -53,464 / -53,203. HiGHS keeps a few weak open nodes (its global bound is the weakest of them) while it plunges, mostly from best-estimate installs, and its subtrees prune; at ~480 nodes the remaining weak nodes close at once. Ours advances the global bound steadily from a stronger start but prunes subtrees far less. This again points at node-LP strength (node bounds that clear the cutoff), observed only through the trajectory so far. **Next experiment (matched boxes):** take node boxes from HiGHS's `HS_DUMP_SEARCH` (`QE`/`SI` records carry the node's bound changes), solve our node LP plus node separation on the identical box, and compare the resulting bound with HiGHS's recorded node bound -- this isolates per-node LP and separation strength from the search trajectory.

- **2026-11-13 -- matched boxes on mik-5: our node bound is weaker on HiGHS's own boxes, and in the seeded setup the gap is the root cut LP (`data/highs-parity/matched-box/`).** Instrument: HiGHS dumps every top-level node-LP solve (`NBE`, box before `resolveLp`) and every node separation (`NBS`, box, LP objective before and after `separate`) with the full local column box in `%a` (`HS_DUMP_NODEBOX`, `highs_nodebox.patch`; with the dump, 397 nodes and 47,399 LP iterations, as without). Ours: `DISCOPT_NODEBOX_FILE` (`highs_env/nodebox.rs`) evaluates each box at the start of the top-level search through the search's own `HighsEnv` (built as `run` builds it: root cut rows, seeded pool, incumbent): (a) `evaluate` (propagation, node LP, NS-safe bound, reduced-cost fixing), and for `NBS` boxes (b) `separate` then the re-`evaluate` the dive does. Both seeded with the optimum, presolve off (ours also sub-MIPs off); 270 columns in MPS order on both sides (asserted); 1,237 `NBE` + 37 `NBS` records (HiGHS separates at 37 of 397 nodes). Comparison `compare.py` (1,311 comparisons), rows `mik5_*.jsonl`, summaries `summary_mik5_*.txt`, `run.sh` regenerates all.
  - **Matching.** No HiGHS box is empty or infeasible for us; no untrusted LP. Every box has 20 columns outside our global box, all on the HiGHS-looser side: the continuous columns 0-19, upper 220-354 in HiGHS, 1-20 in ours (ours is tighter, so that only helps us). HiGHS's 102 root fixings are in its boxes, so they are in ours too; our root LP gives -53,631.7 on HiGHS's root box and on our own global box alike. HiGHS's LP stops at its objective limit (-51,532.000001, ours -51,532.0): 130 `NBE` values are only known to be at or above it. HiGHS's values are its LP objective, ours the certified bound (they differ at 1e-6 scale here). Different cut sets are part of what is measured: HiGHS's LP is the one its trajectory built (273 rows at the root, median 375); ours starts from the root's 274 rows (195 + 79 cuts).
  - **(a) vs HiGHS's node LP, our root LP on each box (`fresh`):** ours weaker on **1,189 of 1,237** boxes, equal on 48 (both at the limit), stronger on none; median shortfall **-821** (q1 -1,074, q3 -486). Root box: HiGHS -52,422.7, ours -53,631.7 (-1,209). The LP prunes 130 boxes for HiGHS and 49 for us (48 of HiGHS's 130; on its other 82 ours is a median 341 below the limit).
  - **Before vs after separation (`NBS`, `fresh`):** (a) vs HiGHS pre-separation 37 of 37 weaker, median -987; (b) vs HiGHS post 36 of 37 weaker, median -1,042. Separation gains median 155 for HiGHS, 145 for ours. **So in this setup the gap is before separation, and it is the root cut LP:** our node separation adds about as much per call.
  - **`cumulative`** (one environment, our cuts separated at HiGHS's 37 separation boxes and kept as aged rows, in HiGHS's order): `NBE` median -329, `NBS` pre -119, post -227; our separation gains 82 against HiGHS's 155 once rows accumulate (ours median 354 rows, max 489).
  - **The root gap is a setup artifact of the seeded baseline.** `DISCOPT_MILP_SUBMIP=0` also disables our root reduced-cost block (the 2026-11-12 parallel-cuts entry), so our root cuts are separated over a box without the reduced-cost fixings HiGHS's root applies against the seeded incumbent before separating. Control with `DISCOPT_HIGHS_SEPA_PROPAGATE=1` (root FBBT and reduced-cost fixing each round, 275 root rows): root box -52,368.2, **54 stronger than HiGHS**; `NBE` median shortfall **-95** (1,072 weaker, 81 equal, 84 stronger; LP prunes 93 vs 130); `NBS` pre -95, post -180; separation gain 81 vs 155. With the root matched, the node gap is about 95 before separation (the LP HiGHS carries into the node: 375 rows vs our 275) plus about 85 that our node separation adds less than HiGHS's.
  - **Open contradiction (to resolve before building):** the same `SEPA_PROPAGATE=1` seeded run took 4,958 nodes against 3,267 without it (2026-11-12), although its node LPs are much closer to HiGHS's here. So the 3,267-vs-397 node gap is not explained by node-LP strength alone. Next: the matched-box run under `SEPA_PROPAGATE=1` with the search's own trajectory (which boxes our search visits and prunes), and the separation shortfall (81 vs 155 per call) on matched boxes.
  - **Harness caveats.** At `max_nodes` 1 the driver stops before the search, so a first run evaluated nothing from the MILP: the harness fired in a later top-level driver call that solves the integrality-free relaxation (every LP point "integral", 195 rows). It now skips a call with no integer column (`NODEBOX_SKIP`) and prints `call=` and `n_int`; `compare.py` refuses two `NODEBOX_BEGIN` blocks. The harness runs before the search on environments of its own: with it active (cumulative) the seeded full solve still takes 3,267 nodes, bound -51,536.906, as without; the `run` refactor it needed (`HighsEnv::new`, `seed_pool`) without the harness gives 3,267 nodes, the count recorded before it.

- **2026-11-13 -- node separation shortfall: per-node caps measured, step 2.1d re-run in the real default and retired again.**
  - **Matched boxes (root RC fixing on, `fresh` mode):** our separation gains a median 81 vs HiGHS 155 because two per-node caps bind -- `SEARCH_CUTS_PER_NODE` (20 rows added) and `NODE_GMI_POOL_PER_NODE` (20 pool picks); every separation added exactly 20 rows (275 -> 295) where HiGHS added 59-76. Rounds (`NODE_GMI_ROUNDS` 3 -> 10) and the new-cut cap alone change nothing. Both caps lifted: gain **184** (HiGHS 155), post-separation gap -180 -> -85.
  - **In the search the lifted caps lose:** 20 s, six rows, all worse (nodes down 1.5-3.5x). At equal nodes (1,500) worse too while the total search-row cap (`search_cut_cap`, `max(100, base rows)`) stays -- later nodes find no room; with it lifted as well, better at equal nodes (mik-2 -51,066 vs -51,236) but the LP swells (mik-2: 6,188 rows added / 5,850 deleted over 19 ageing epochs, `LuNumeric` 188 of 264 s for 1,500 nodes). HiGHS keeps ~200-330 cut rows via `CutPool::separate` (~10 per round, 0.1 parallelism) and ageing per separation round.
  - **Step 2.1d (global pool) re-run in the real default** (sub-MIPs on, so root RC fixing on; patch rebased onto the current tree, `data/highs-parity/search/step21d_global_pool_retired.patch`, logs `step21d_rerun/`): the retirement reason is falsified -- the pool now selects 12.5 (mik-2) / 9.2 (mik-5) cuts per round (HiGHS 8.85; was 1.33 under `SUBMIP=0`) and the LP does not swell (`LuNumeric` flat / -23 %). But it is not net-positive: 20 s, 4 of 6 bounds better (mik-1/2/3, neos-911970), mik-5 and neos17 worse, no certificate; equal nodes (1,500) 3 better (mik-2 +115) / 3 worse (mik-5 -175, with a worse incumbent); 0 soundness failures in 28 solves. Named follow-up (global pool + total row cap lifted, since 45 % of mik-2's selections were refused by it): equal nodes mik-2 -51,099 (better), mik-5 -52,205 and neos17 0.1426 (worse), the rest within noise -- kill criterion met. **Retired again (§5 bar 2), now on real-default measurements.** What remains: separation runs at 2-4 % of nodes (HiGHS separates at every queue install, 27 %), which is the search-trajectory gap recorded above, not a separator deficit.

## 8. Close-out (2026-11-13)

The parity push stops here. This section is its final state; §7 is the record that led to it.

### 8.1 What shipped

- **One engine, HiGHS-design search core**: `DISCOPT_HIGHS_MIP_SEARCH`, `DISCOPT_MILP_PRESOLVE`
  and `DISCOPT_MILP_ROOT_CMIR=highs` graduated 2026-11-11 (stage 1d-5 r4 panel). The ported
  separators, cut pool, aged search-LP rows, node queue/plunge, heuristic-effort budget and
  sub-MIP presolve/limits run on discopt's own simplex and safety layer.
- **`DISCOPT_HIGHS_CONFIG` graduated default-ON for the MILP engine** 2026-11-12 (two panels,
  53 and 54 vs 52 certified); every member's audit row in `flag-retirement-audit.md` now leads
  with its final state (graduated; `DISCOPT_HIGHS_SEPA_NODE=add` kept as a documented
  alternative). Retired with their implementations on the way: `HIGHS_SEP_FIRST`,
  `HIGHS_TREE_RCFIX`, `HIGHS_ROOT_POOL=all`, step 2.1d's global pool (twice).
- **Final-tree validation** (`800a3b45` + this commit's docs; `data/highs-parity/closeout/`):
  62-row panel (20 s, 1 thread) graduated **53** vs `DISCOPT_HIGHS_CONFIG=0` **52** certified,
  327.3 vs 369.8 s total wall, 124 solves, **0 violations**; `pytest -m smoke` 4717 passed,
  15 skipped; adversarial suite 19 passed; `cargo test --release -p discopt-core --lib` 1141
  passed, 0 failed.

### 8.2 The 62-row panel: 53-54 vs HiGHS 59

The six HiGHS-only rows (mik-250-20-75-{1,2,3,5}, neos17, neos-911970) are one class --
bound progress per node -- driven by a path-dependent chain (degenerate LP vertex -> which cuts
-> when the incumbent arrives -> plunge length -> separation frequency). About a dozen
experiments after graduation (§7, 2026-11-12/13: restarts, heuristic effort, in-tree sub-MIP
schedule, strong-branching counts, branching inputs, plunge decisions, matched-box node LPs,
per-node separation caps, the global pool re-run) each removed a measured difference and gained
**zero** rows. No single deviation explains the rows; they are not closable by another lever.

### 8.3 Population check: the panel understates the gap

To test whether 54 vs 59 is representative, a second, independent population was fixed
**before any solve** (`data/highs-parity/population/select.py`): MIPLIB 2017 `easy-v2.test`,
minus the 62-row panel, with an `=opt=` value in `miplib2017-v31.solu`, ordered by
sha1(name), the first 120 whose `.mps.gz` is at most 1 MB. Ours (graduated default) vs highspy
1.15.1 (`threads=1`, `time_limit=20`, `mip_rel_gap=1e-4`, everything else default), 20 s, two
solves in parallel (`run.py`; `population_panel.jsonl`, `.summary.log`).

| | certified (of 112 readable) | no incumbent | total wall |
|---|---|---|---|
| discopt | **9** | 53 | 2446.8 s |
| HiGHS | **26** | 19 | 1880.1 s |

0 violations over 224 solves (certificates and bounds against the MIPLIB optima, our
incumbents' max row violation <= 1e-5). 8 rows were unreadable by **both** readers (SOS/indicator
sections, coefficients >= 1e15) and are excluded. Both certify 8; HiGHS-only 18; ours-only 1
(decomp2). On rows neither certifies HiGHS has the better incumbent on 34 vs 7 and the better
bound on 32 vs 8.

So on a population that was not used for tuning the engine certifies about a third of what
HiGHS does. The 62-row panel has been the tuning set for months and is not representative.
The 18 HiGHS-only rows fall into classes different from §8.2's:

- **Root never finishes (6 rows: neos-827175, neos-913984, drayage-25-27, neos-932721,
  neos-960392, nursesched-sprint-hidden09):** we report no dual bound after 20 s; HiGHS
  certifies five of them at the root (1 node) and drayage-25-27 in 755 nodes.
- **Bound at the optimum, no incumbent (3: 10teams, acc-tight2, neos-498623 with a 943 %
  incumbent):** HiGHS closes each at the root -- a root primal-heuristics gap.
- **Root closes in HiGHS, not in ours (3: drayage-25-32, neos-4971100-bodrog, neos-555001):**
  HiGHS needs 1 node; we have an incumbent or a bound but not both closed -- presolve/root
  strength.
- **Small HiGHS trees (2: nu25-pr12, neos-595904, 19 nodes each).**
- **Tree rows (4: swath1, aflow30a, rlp1, mik-250-20-75-4):** §8.2's class.

Two non-certificate defects surfaced too: **the time limit is not honoured** (17 of 112 solves ran
past 25 s on a 20 s limit, worst neos-4971100-bodrog 118 s, n2seq36q 68 s), and 16 solves stopped
**early** (8.6-17.7 s) with status `time_limit`.

### 8.4 Stop rule

1. **No more per-row probing of the 62-row panel.** Its six rows reopen only inside a scoped
   project with its own entry experiment and kill criterion (CLAUDE.md §4); "find the next
   deviation on mik-5" does not qualify.
2. **The 62-row panel stops being the parity measure.** Any future parity claim is scored on
   the §8.3 population (or a larger pre-registered draw by the same rule), with the panel kept
   only as the soundness and regression gate.
3. **What would reopen parity work** is one of the §8.3 classes as a project of its own, entered
   by measuring that class across the population first: root-LP throughput on the six
   no-bound rows; root primal heuristics on the bound-at-optimum rows; root presolve/strength on
   the 1-node rows. Its kill criterion: no gain in certified count on the population at 20 s.
4. **The time-limit defect is an API-contract bug, not parity work,** and is fixed on its own:
   a 6x overrun of `time_limit` breaks what the caller was promised.

### 8.5 The time-limit defect, fixed (2026-11-13)

Four causes, each measured on a population row before it was changed (after:
`data/highs-parity/population/population_panel_timefix.jsonl`, the same 112 rows, HiGHS rows
reused from the close-out run):

1. **MILP presolve ignored the deadline, and the search's clock started after it.**
   `solve_presolved` handed the search `opts` unchanged, so a 50 s presolve was followed by
   a full 20 s search (neos-4971100-bodrog: 118 s). Now one clock starts at the entry of
   `solve_milp_node_hooked` (`clock_from`): presolve stops at the caller's deadline
   (`presolve_until`: between rows, columns and rules, so every applied reduction is
   complete), and the reduced search -- or the original search when presolve declines --
   gets what is left.
2. **Presolve was slow for a reason that was not the rules' work.** 54 of 58 s on bodrog
   was the aggregator re-testing the same columns (750k implied-free tests, 615k on columns
   of > 50 rows, 6 accepted). The test reads only the problem's state, so a rejection holds
   until the next change: an epoch cache answers the repeats. Exact -- byte-identical
   reduced problems on all 88 instances tried (38 panel + 50 population, HEAD build vs this
   one) and a unit test against the uncached rule on 300 random IPs. bodrog's presolve
   1.5 s (was ~50 s); the row now **certifies** (it was HiGHS-only).
   `dominated_pairs` (28 s of one pass on n2seq36q) is still slow; with the deadline it
   no longer overruns, and its speed is presolve work, not this fix.
3. **No-incumbent solves stopped at half the budget.** Two graduated changes conflicted:
   `RUN1_CONTINUE` passes the #291 stall slice (`stall_time_s`), the no-stall-tree
   retirement passes `extend_no_incumbent_s` ("keep searching without an incumbent"), and
   the guard fired first, under a route label claiming the whole budget was searched
   (16 rows, 8.6-17.7 s). The guard now yields when the extension is offered
   (`stall_stops`); its with-incumbent role (the stall re-solve) is unchanged. And the
   #844 LP-spatial reserve (35 % of the budget) no longer applies to **linear** models:
   22 linear pure-integer solves had ended with no incumbent and the fallback supplied
   none (on reblock420 it raised `RecursionError`).
4. **A reporting-only root-bound LP ran after the search with its own 5 s cap**
   (neos-1445738: search ended at 20.1 s, the LP at 25.2 s). It now gets what is left,
   or is skipped.

| ours, 112 readable rows, 20 s | before | after |
|---|---|---|
| certified | 9 | **11** (+bodrog, +acc-tight2; none lost) |
| no incumbent | 53 | 50 |
| max wall | 118.3 s | 27.1 s |
| rows > 21 s / > 25 s | 44 / 17 | 15 / 1 |
| stopped early (< 19 s, uncertified) | 16 | 0 |
| total wall | 2447 s | 2180 s |

62-row panel on the same build (`data/highs-parity/timelimit/panel_62_after.jsonl`): 53
certified, the same 53 as the close-out run (none gained or lost), 0 violations, 308.6 s
total (was 327.3), max wall 20.2 s (was 21.4). Presolve equivalence evidence and the
probes: `data/highs-parity/timelimit/`.

0 violations over 224 solves. Incumbents gained: rococoB10-011000, 10teams, neos-932721,
neos-686190, acc-tight2. Lost: fiball (found at 39 s, past the limit, before) and
neos-555001 (an incumbent at the deadline: 2 of 3 standalone repeats find it).

**Remaining overrun, recorded not fixed:** the #1537 E incumbent repair
(`_repair_published_incumbent` -> `repair_point`) runs dense minimum-norm least squares
after the search with no budget: mkc1 ended at 22-33 s in 2 of 4 loaded runs, all of the
excess in `numpy.linalg.lstsq`. It is a certificate guard (it can withdraw a certificate),
so it is not skipped for time; the fix is a cheaper exact solve, verified against
`test_1537_invariance`.

### 8.6 Root-gap entry measurement (2026-11-13)

The §8.4 rule-3 entry experiment, on the 22 population rows where discopt reported no
dual bound at 20 s (after the §8.5 fixes; HiGHS: 2 such rows). Script and data:
`data/highs-parity/rootgap/` (`measure.py`, `rootgap.jsonl`, `rootgap.summary.log`).
Per row: the LP relaxation by HiGHS 1.15.1 (threads=1, presolve on and off) and by
discopt's LP route (Rust simplex), each capped at 60 s; and the 20 s MILP solve split into
the Python set-up before the first engine call and the engine's root phases.

Two causes, both large; neither is the cut loop or the heuristics:

1. **The simplex.** Our LP relaxation is >= 10x HiGHS's on 11 of 22 rows (12-127x) and
   does not finish in 60 s on 9 where HiGHS takes 0.7-5 s (reblock420 5.0 s, piperout-d27
   0.66 s, neos-827175 0.43 s, neos-738098 2.4 s ...). HiGHS's presolve is not the reason:
   presolve off, its times are the same. In the MILP the root LP is where the engine's
   time goes (`RootSolve` ~ `RootCutLoop` on 15 rows, one cut round, the LP stopped by the
   deadline). Sub-MIPs and MILP presolve: 0 s on 21 of 22 rows.
2. **Python set-up before the engine starts:** median 9.7 s of the 20 s budget, > 5 s on
   20 of 22 rows (piperout-d27 18.4 s, leaving the engine 1.8 s). HiGHS has no such cost.

Counterfactual from the same numbers: with HiGHS-speed LPs and today's set-up, the root
LP fits in the remaining budget on 17 of 22 rows; with no set-up and today's simplex, on
about 7. So the simplex is the larger lever and the set-up the cheaper one; both are
needed for the rows where they compound (piperout-d27, tbfp-network).

Next, per the stop rule: (a) set-up -- profile the 9.7 s on these rows and remove what is
not needed for a linear model (kill: no certified gain on the population at 20 s);
(b) simplex -- split our LP time into iteration count vs per-iteration cost against
HiGHS's `simplex_iteration_count` (recorded), before choosing what to port.

### 8.7 Simplex: first fix and the per-pivot breakdown (2026-11-13)

**Row-wise PRICE (shipped).** The dual simplex computed every pivot row as one column
dot per nonbasic column (`O(nnz(A))` per pivot) and ran the ratio test and the
reduced-cost update over all `n` columns. Now, when `ρ = e_rᵀB⁻¹` is under 10 % dense,
the pivot row is accumulated row-wise over `ρ`'s nonzeros (HiGHS's PRICE) and the ratio
test and update visit only the columns it touches. Exact by construction: with every
column's rows ascending (checked per solve), each `α_rj` gets the same terms in the same
order (`rowwise_pivot_row_is_bit_identical_to_column_dots`, 1,000+ bitwise comparisons).
Bound-neutral A/B (`data/highs-parity/rootgap/price_ab_*.jsonl`, deterministic, 300
nodes, 38 panel + 20 population instances, HEAD build vs this): status, objective, bound
and node count identical on all 56 rows that are reproducible; the other two
(neos17, neos-1067731) differ between two runs of the *baseline* itself -- deterministic
mode is not deterministic on them, a separate defect. Total wall 2996 -> 2789 s.
piperout-d27 root LP 27.3 -> 20.1 s.

**What is left in a pivot** (piperout-d27, m = 17,470, 14,749 pivots vs HiGHS 9,243, so
the iteration count is not the gap; temporary timers, reverted): LU update +
refactorization + exact recompute **10.0 s**, ftran 3.4, Devex/flips/value updates 2.0,
CHUZR (`select_leaving`, a full `O(m)` scan) 2.0, btran 1.9, PRICE 1.5, ratio test 0.2.
The refactorizations are all cap-triggered (every 48 updates); each factors a basis of
~54k nonzeros with almost no fill (factor 54.9k) in ~21 ms inside `feral`'s Markowitz
LU -- a near-triangular basis that HiGHS's INVERT handles in about a millisecond. A longer
interval saves little (48 -> 200: 19.7 -> 18.4 s). The next simplex lever is therefore
`feral`'s factor time on near-triangular bases (its repository, not this one), then
CHUZR with a maintained infeasibility list.

**Checked: feral vs HiGHS on the identical basis** (`data/highs-parity/rootgap/
factor_bench/`: the 100th refactorization's basis of piperout-d27's root dual simplex,
the C++ harness, and the 307 in-solve timings). The basis: m = 17,470, 50,762 nonzeros,
13,217 one-entry columns; singleton peeling removes 91.6 %, leaving a 1,459 x 1,459 kernel
with 5,201 nonzeros.

| factor of this basis | median | min |
|---|---|---|
| HiGHS 1.15.1 `HFactor::build` (Release, -O3), 50 reps | 2.7-2.9 ms | 2.2 ms |
| feral 0.18 via discopt's `FeralLU::new().factorize_sparse`, 600-800 reps | 17.1-18.3 ms | 14.3 ms |
| feral inside the solve, 307 factorizations | 24.5 ms | 6.8 ms |

So feral is ~6.5x HiGHS here. Stack samples of the standalone factor (45): 29 in
`markowitz_factor` (11 of them `BinaryHeap::pop`), ~9 in malloc/free, the rest
`from_sparse_columns`/`validate`, `assemble`, `remap_and_sort_l`. With a kernel this small
the time is bookkeeping, not arithmetic: the count heaps are built over all m columns and
rows and receive a push on every count change, so the singleton phase leaves ~17k+ stale
entries to pop; and the matrix is held as one `Vec` per column and per row (and the
factor's `U` as one per row), ~50k small allocations per factorization. HiGHS peels the
triangular part in a separate pass with flat count arrays and runs Markowitz on the kernel
only, with count-bucket lists. Fix in feral: build the heaps (or buckets) over the kernel
after the singleton pass; flat storage for the active submatrix.

**What it is worth here**, honestly: feral's factor is ~7.5 s of the ~20 s root LP. At
HiGHS's speed that becomes ~1.2 s, a root LP of ~14 s -- still 20x HiGHS's 0.66 s. The
rest is discopt's: refactorizing every 48 updates, rebuilding a `Vec<Vec<(usize, f64)>>`
of the basis columns for every factorization (`from_sparse_columns` + `validate` show in
the samples too), the exact recompute after each, the `O(m)` CHUZR, and ftran/btran at
~0.2/0.13 ms each. feral is one of several fixes, not the fix.

**Filed upstream:** jkitchin/feral#232 (the factor comparison above, with the basis and
harness).

**Where the root LP's time sits after row-wise PRICE** (piperout-d27, ~19 s, 14,749
pivots; temporary timers, reverted). Inside `feral`: factorization 7.03 s (307 calls),
ftran 3.4 s and btran 1.9 s (0.23 / 0.13 ms per call; HiGHS's whole iteration is ~0.07 ms),
LU updates 0.70 s -- about 13 s, two thirds. discopt's own: dense `O(m)` loops (Devex
weights, `x_B` updates) ~2 s, the CHUZR scan, PRICE 1.5 s, the per-refactor column-list
rebuild 0.73 s, the post-refactor recomputes 0.6 s. So feral is the larger share after
all: its sparse solves as much as its factor.

**CHUZR by slot (shipped, exact).** `select_leaving` read `l[basis[i]]`, `u[basis[i]]`
for every row; the loop now keeps those bounds by slot (updated at the pivot slot), the
same values in the same order. Same 14,749 pivots; root LP 19.3/19.6 -> 18.8/19.3 s in
two interleaved pairs (~2 %). The scan itself, not the gather, is what costs; removing it
needs the sparse pipeline below.

**Next on discopt's side:** a sparse pipeline -- feral's sparse-RHS entry points
(`ftran_sparse` / `btran_sparse`) with index lists, so the Devex, `x_B` and CHUZR updates
touch only the rows a pivot changes (HiGHS's design) -- and reusing the basis column
buffers across refactorizations.

### 8.8 Sparse solves in the dual loop: built, panelled, retired (2026-11-13)

Entry experiment (`data/highs-parity/rootgap/factor_bench/sparse_solve_bench.rs.txt`, the
dumped piperout-d27 basis): feral's sparse-in/sparse-out solves against its dense entry
points -- btran of a unit vector 0.197 -> 0.0079 ms (25x, 65 nonzeros out of 17,470),
ftran of an `A` column 0.082 -> 0.024 ms (3.4x); 194,800 entries compared, identical here
(feral does not promise it in general). Wired into `run_dual` behind
`DISCOPT_LP_DUAL_SPARSE_SOLVES` (the three per-pivot solves sparse; Devex and `x_B`
updates over the touched rows): piperout-d27's root LP 20.5 -> 16.1 s, same 14,749
pivots. Per-step after (s, over 14,000 pivots): btran 1.86 -> 0.70, PRICE 1.45 -> 0.76,
ftran block 3.42 -> 2.36, Devex/`x_B` 2.04 -> 1.19; update + refactorization 9.1, now over
half.

Panels: 62-row 53 = 53 certified (same set), 0 violations, 319 vs 330 s total;
112-row population 11 = 11 certified, dual bounds on 90 = 90 rows, dual gap better/worse
8/8, primal 5/10 (noise at 20 s), 0 violations over 336 solves. Cert-clean, not
net-positive: the no-bound rows still pay ~10 s of Python set-up and ~16 s of root LP, so
no row crosses the 20 s line. **Retired** (owner decision, §5): flag and wiring deleted,
`FeralLU::ftran_sparse`/`btran_sparse` kept with their test
(`sparse_solves_match_the_dense_solves_on_both_routes`). The finding stands for later: the
sparse pipeline is worth ~20 % of the root LP once the rest lets a root LP finish --
feral's factor (jkitchin/feral#232) and the Python set-up are the gating items.

### 8.9 Python set-up before the engine (2026-11-13)

The second gating item of §8.6. Three exact changes, then the structural one.

1. `_milp_aligned_lp` sliced `A[:, k]` per column and `hstack`-ed ~m pieces: now one
   array assembly, identical output (test against the old implementation), 2.0 -> 0.04 s
   on reblock420.
2. `coefficient_tightened` (#1654) scanned every row in Python and recomputed a row's
   activity terms per binary in it: now only the candidate rows, terms recomputed only
   after a rewrite; identical outputs on 20 comparisons (n2seq36q 2.7 -> 0.28 s).
3. **Linear files as matrices** (`DISCOPT_NL_LINEAR_MATRIX`, default ON, `=0` opts out).
   `model_from_repr` built one Python expression tree per row, and ~10 set-up passes
   walked them. A model whose objective and rows are all linear now takes its rows
   straight off the arena's exact quadratic decomposition as fast-API blocks
   (`add_linear_constraints(A, [x0, x1, ...])`, one block per run of equal senses, a
   `>=` row stored as the `-a x <= -rhs` the expression path stores), and only the
   objective is rebuilt as an expression. New: `VarBlock` (a block over several
   variables; Rust `add_linear_constraints_cols`), handled by every consumer of
   `_builder_linear_blocks` (export, the affine evaluator, serialization, recentring,
   copy/pickle). Found and fixed on the way: a fast-API block on a *scalar* variable lost
   its row (referenced as `x[0]`; a one-variable model solved to 0 instead of 1 --
   the #1561 check caught it).

   Bound-neutral: `extract_lp_data` gives a byte-identical standard form (A, b, c, bounds,
   constant) on all 60 instances checked (38 panel + 22 no-bound population rows). Set-up
   before the engine:

   | instance | expression rows | matrix rows |
   |---|---|---|
   | reblock420 | 10.5 s | 3.1 s |
   | piperout-d27 | 17.3 s | 10.4 s (recentring still rebuilds the model) |
   | neos-827175 | 9.0 s | 2.7 s |
   | opm2-z7-s8 | 8.3 s | 1.6 s |

   Population (112 rows, 20 s, matrix rows vs `DISCOPT_NL_LINEAR_MATRIX=0` interleaved,
   `data/highs-parity/population/population_panel_nl_matrix.jsonl`): certified 11 = 11,
   0 violations over 336 solves; **dual bounds on 95 rows vs 90** (neos-1354092,
   blp-ic98, 30n20b8, fiball, trento1 now finish their root LP; none lost); dual gap
   better on 21 rows, worse on 1; incumbents 62 vs 61 (+rococoB10-011000). The first
   movement on the no-bound class. What still blocks the rest: the root LP itself
   (§8.7, feral#232) and, on the 6 rows that trigger it, recentring's model rebuild.

   Tests: smoke 4724 passed; the 238 test files that read `.nl` (not slow) 3955 passed,
   1 failure that fails identically with the flag off (`portfol_roundlot` OA at 60 s,
   timing-dependent per its own comment). Tests that check the reader's expression
   reconstruction row by row pin `DISCOPT_NL_LINEAR_MATRIX=0` for their reload.

**Recentring on matrix models (2026-11-13).** After the reader change, the 6 population
rows that trigger recentring (piperout-d27, piperout-03, neos-1354092, dano3_5,
30n20b8, neos-1456979) spent their set-up in bookkeeping, not arithmetic: a file's rows
are one block per run of equal senses (304 on piperout-d27), and each block rebuilt an
O(n) `VarBlock`, ownership set, builder-index list and per-column shift list. Now
`VarBlock` is vectorized and caches its per-model checks, and recentring maps each
distinct block record (and its shift vector) once. The recentred model is byte-identical
to before (its standard form and shifts, 9 arrays, on piperout-d27 and dano3_5); the 317
recentring tests pass. Set-up before the engine: piperout-d27 10.4 -> 3.4 s; the other
five 1.0-2.5 s.

**Population on `2e00e2ae`** (`data/highs-parity/population/population_panel_2e00e2ae.jsonl`,
112 readable rows, 20 s, HiGHS rows reused), against the week's earlier runs:

| run | certified | dual bound | incumbent | > 25 s | early stop | max wall | total |
|---|---|---|---|---|---|---|---|
| close-out (§8.3) | 9 | 80 | 59 | 17 | 16 | 118.3 s | 2447 s |
| expression rows (§8.9 A/B) | 11 | 90 | 61 | 3 | 0 | 35.0 s | 2214 s |
| matrix rows (§8.9 A/B) | 11 | 95 | 62 | 3 | 0 | 35.3 s | 2207 s |
| `2e00e2ae` (+ recentring) | 11 | 95 | 63 | 0 | 0 | 24.3 s | 2180 s |
| HiGHS 1.15.1 | 26 | 110 | 93 | | | | 1880 s |

0 violations. The recentring speed-up changed no row's outcome: piperout-d27 and dano3_5
still have no bound at 20 s -- their set-up is now 1-3 s, so what is left is the root LP
itself (§8.7, jkitchin/feral#232).


### 8.10 Root-LP loop: buffers, direct basis assembly, sparse solves back (2026-11-13)

Three changes to the dual pivot loop, measured on piperout-d27's root LP (m = 17,470,
14,749 pivots, 307 refactors; `DISCOPT_ROOT_CUT_ROUNDS=0 DISCOPT_MILP_SUBMIP=0
DISCOPT_MILP_PRESOLVE=0`, node cap 1).

- **Pivot buffers reused** (`896c43fd`). The six per-pivot `m`/`n` work vectors were
  allocated and zero-filled every pivot (py-spy: ~1.8 s of malloc/memset in a 17.5 s root
  LP); they are now allocated once and cleaned by the entries the last pivot wrote.
- **Basis factored straight from CSC** (`896c43fd`). `FeralLU::factorize_basis` builds
  feral's `SparseColMatrix` from the basis columns' CSC slices instead of `m` small
  `(row, value)` vectors that `from_sparse_columns` re-scatters and sorts: 17.06 -> 15.61 ms
  per factor on the real basis (60 alternated reps). Unsorted rows, non-finite entries,
  the dense route and numeric-focus retention keep the list path.
  Both are bit-identical: `DISCOPT_LP_DUAL_TRACE` per-pivot traces equal the parent's on
  piperout-d27, air04 and neos-3024952-loue, and on dano3_5/mzzv11 up to the wall-clock
  deadline stop. Root LP, interleaved, 3 rounds: 17.23/17.36/17.06 -> 17.29/15.29/16.29 s.
- **Sparse solves re-wired, default on** (`DISCOPT_LP_DUAL_SPARSE_SOLVES=0` restores the
  dense solves). §8.8 retired them because the rows they sped up still missed 20 s on
  set-up; §8.9 removed that. Same design: `ρ`, `α` and the bound-flip correction through
  `FeralLU::{btran,ftran}_sparse`, Devex and `x_B` over the solve's support. Root LP
  17.2 -> 13.3 s, still 14,749 pivots and 307 refactors. feral documents these solves as
  agreeing with the dense ones to rounding, not bitwise
  (`sparse_hyper.rs`, "This is not bit-identical"); the test
  `sparse_dual_solves_agree_with_the_dense_solves_on_every_captured_lp` pins verdict and
  optimum on the five captured warm LPs, both option sets, with a counter proving the
  sparse route ran.

**Population with all three** (`data/highs-parity/population/population_panel_sparse_solves.jsonl`,
120 rows, 20 s, HiGHS rows reused from the close-out), against `2e00e2ae`: certified
11 = 11, dual bound 95 = 95, incumbent 63 = 63, > 25 s 0 = 0, total wall 2180 -> 2167 s,
**0 violations over 224 solves**. Per row: dual bound closer to the optimum on 10, further
on 5; incumbent closer on 10, further on 6; > 10% more nodes in the budget on 16 rows,
fewer on 4; certified rows' walls mostly lower (neos-3048764-nadi 7.8 -> 5.7 s). Not an
interleaved A/B: the baseline is the earlier run on `2e00e2ae` (§9 caveat). The §8.8
population had dual gap better/worse 8/8 with no node gain; this one is net-positive on
bound, primal and node throughput, so the route ships default-on with the opt-out kept.
No row crosses a status line: piperout-d27 and dano3_5 still have no bound at 20 s, and
of piperout-d27's 13.3 s root LP, 5.9 s is now the feral factor (`LuNumeric`), which
jkitchin/feral#234 roughly halves.

### 8.11 Gap 1, incumbents: HiGHS's pre-root heuristics (2026-11-14)

**Entry.** On the 31 population rows where HiGHS 1.15.1 ends with an incumbent and
discopt with none, HiGHS's log gives the source of its first incumbent on 29: feasibility
jump 12, a trivial point 6, sub-MIP 5, randomized rounding 4, central rounding / LP 2
(`data/highs-parity/heuristics/`). discopt had neither of the first two.

**Built.** `bnb/feas_jump.rs`: HiGHS's trivial heuristics and Feasibility Jump, run once
before the root LP; candidates enter through `validate_seed_incumbent`. Two things around
it were needed before the panel could judge it fairly:

- *Randomized rounding on the first root LP point whatever the incumbent* (HiGHS
  `HighsMipSolverData.cpp:2112`, `a92cc388`). discopt only ran it while there was no
  incumbent, so a weak feasibility-jump point switched it off: the first A/B had primal
  better/worse 8/14, median +24.5% (two OFF runs: +0.1%), pg5_34 5.1e-2 -> 1.0.
- *The mod-k separator honours the deadline* (`1888ee38`): one root round on reblock166
  took 22 s once an incumbent's cutoff box changed its GF(k) system.

**Panel** (120 rows, 20 s, OFF and ON interleaved on one build, OpenBLAS pinned to one
thread; `data/highs-parity/population/population_panel_preroot_heur.*`):

| | OFF | ON |
|---|---|---|
| certified | 11 | 12 (disctom 20.1 -> 10.2 s) |
| dual bound | 93 | 94 |
| incumbent | 63 | 83 (21 gained, 1 lost: neos-1112782) |
| dual gap better / worse | | 11 / 5 |
| primal gap better / worse | | 7 / 9, median +0.2% |
| > 25 s | 0 | 1 (tbfp-network 27.0 s) |

0 violations over 336 solves. Graduated default-ON (`DISCOPT_MILP_FEAS_JUMP`,
`DISCOPT_MILP_TRIVIAL_HEUR`, `=0` opts out).

**Soundness defect found on graduation.** With the heuristics on by default, the golden
`unbounded` case (`min -x0`, `x0 >= 0` integer) came back `Optimal 0`: the HiGHS search took
over the root's unbounded evaluation, closed the gap against the seed and pruned. The same
happens with a caller's `initial_incumbent` and the heuristics off (regression test
`unbounded_milp_with_a_feasible_seed_is_still_unbounded` fails on the parent), so it was
latent in the seed path. Fixed: an unbounded batch evaluation never goes to the HiGHS route,
and an `Unbounded` result carries no point and `obj = inf`. No population row is unbounded,
so no panel could have caught it.

**Measurement defect found on the way.** Two concurrent solves with numpy's 4-thread
OpenBLAS on 4 cores turned the incumbent repair's dense `lstsq`
(`validation/feasibility.py` `_min_norm_lstsq`) from ~1 s into ~19 s (neos-4393408-tinui,
mc7: 21 -> 39 s on both builds). The runner now pins BLAS threads; earlier population runs
of this week ran unpinned, so their wall columns carry that contention. The product cost
(a dense least-squares over every equality row of a MILP the engine already verified)
remains: tbfp-network's 27.0 s above is the same repair, ~3.5 s after the engine.

Open on this front: neos-498623's primal (45.6 OFF vs 160.8 ON), ns1830653 (HiGHS's
feasibility jump finds a point at 0.3 s, ours none), central rounding (8 of the 31 rows used
it), then the rest of HiGHS's heuristic set.

### 8.12 Status matrix and the unbounded-relaxation verdict (2026-11-14)

S1 of the 2026-11-14 review: `bnb::milp_driver::status_matrix`. It covers 250 random
pure-integer MILPs (2-4 integers in small boxes, 1-3 rows of mixed sense, some
infeasible by construction, some with a zero objective). Each is solved through
`solve_milp`, presolve included, in five ways: plain, without heuristics, seeded with
the enumerated optimum, seeded with the worst feasible point, and seeded with an
infeasible point. Each run is checked against brute-force enumeration for status,
objective, bound and feasibility of the point: 1,000 or more executed solves, asserted.
Hand-built cases sit alongside: all columns fixed, zero objective, an integer-infeasible
row with a bounded relaxation, and a row that presolve empties. Every case agreed with
enumeration.

One case did not. `2 x0 - 2 x1 = 1` over free integers, `min x0`: the LP relaxation is
unbounded and there is no integer point. The engine returned `Unbounded`, which
`discopt.status` documents as *certified* unboundedness, so the certificate was false.
In HiGHS the same state is `kUnboundedOrInfeasible` when no solution is held
(`HighsMipSolverData.cpp:1904`).

The fix goes past naming the case: `settle_unbounded`. For rational data (and every
`f64` is rational), an unbounded relaxation plus one integer point proves the MILP
unbounded (Meyer 1974). So a top-level `Unbounded` is re-decided by a zero-objective
solve of the same problem:

- a point found keeps `Unbounded`;
- a proof that no point exists gives `Infeasible`;
- anything else gives `NodeLimit`, with no claim.

The check has a budget of 2,000 nodes, because branching alone cannot empty
`2 x0 - 2 x1 = 1` (that takes a gcd argument). A nested sub-MIP never claims
`Unbounded` without the check. Counters: `MilpUnboundedSettle`, `MilpUnboundedDemoted`.
The case that is unbounded with integer points (`= 2`) stays `Unbounded`, seeded or not.
The cost is one bounded extra solve, paid only by models whose relaxation is unbounded.

### 8.13 Python outside the engine on file-loaded MILPs (S2, 2026-11-14)

**Measurement.** `tbfp-network` (72,747 columns) at a 20 s budget was read as
MPS → `.nl` → `from_nl`: one scalar `Variable` per column, a 72k-term objective
tree, and the rows as one matrix block. The Rust engine got 11–15 s, and the wall
was 27 s. With a 5 s budget the engine never ran at all.

Plain timers, with no profiler, attribute the rest to Python passes that each walk
all the variables or the objective tree:

| pass | time | note |
|---|---|---|
| `_milp_is_exactly_linear` | 2.6 s | run 2× outside the engine, 3× in all |
| `classify_problem` | 1.6 s | run 4× |
| `extract_lp_data` | 1.3–1.8 s | |
| `post_solve_evaluator` | 1.5 s | the affine evaluator build |
| dual recovery | 1.5 s | mostly unpacking per variable |
| `recentre` | 0.8–1.5 s | |
| box tightening | 0.7–1.0 s | |
| the two convex-route attempts | 1.1–1.3 s | |
| scaling check | 0.5–0.8 s | |
| `validate` | 0.5 s | |

**Entry experiment.** The same model built with one integer vector variable,
`add_linear_constraints` and `dm.sum(c * x)` spent about 1.5 s in Python. The
engine got 20.5 s of the 20 s budget. So the representation is the cause, not any
single pass: about 25 walkers cost 0.1–1.2 s each, and each scales with the column
count.

**Changes.**

1. `discopt._structure_memo` memoizes `_milp_is_exactly_linear` and
   `classify_problem` on the model's structure (see the module for the key). Each
   is now computed once per solve.
2. `recentre`'s planning is vectorized: 0.76 s → 0.06 s. It is checked against the
   per-variable reference on 20 random models.
3. **`discopt.modeling.from_mps` / `from_lp`** (owner decision 2026-11-14, over
   vectorizing `from_nl`, which would have changed result keys, and over patching
   the passes one at a time). They read with the in-house parsers and build one
   vector variable per column type, matrix rows and array-sum objectives;
   `model.file_columns` maps back to file order. The population worker now loads
   instances this way (`DISCOPT_PANEL_LOADER=nl` restores the old route), as HiGHS
   reads MPS natively. `tbfp-network` at 20 s: engine 20.9 s against 19.8 s, wall
   21.8 s against 26.3 s, the same incumbent, `max_viol` 0.

**Population A/B** (`data/highs-parity/population/population_panel_loader.*`):

- **Setup.** 120 rows at 20 s, one thread and BLAS pinned. `ours` (with
  `from_mps`) and `ours_nl` (the `.nl` route) are interleaved per instance; the
  HiGHS rows are reused.
- **Soundness.** 0 violations over 336 checked solves.
- **Headline counts.** Certified 12 = 12; incumbents 86 vs 85; rows with a bound
  94 vs 95.
- **Primal / dual.** Primal better/worse 20/24 (median +0.14%) and dual 20/22,
  which is run-to-run spread on unfinished searches.
- **Wall.** Total wall 2,121 vs 2,179 s. Runs past 25 s on a 20 s budget: 0 vs 2.
- **Certified rows.** On the 5 rows both arms certify, the wall geometric mean is
  0.47× (e.g. `h80x6320` 0.4 vs 4.7 s).

The loader removes the Python overrun and halves time-to-certificate where the
engine finishes. It moves no certificate: on the rows that time out, the engine,
not Python, is the bottleneck. The remaining gap to HiGHS (26 certified) is S3–S5.

### 8.14 S0 / S4 entry, presolve, and the root LP's pivot count (2026-11-15)

Data and scripts: `data/highs-parity/s3/`.

**S0: HiGHS knockouts on the 16 gap rows** (HiGHS certifies them; discopt does not).
- Setup: patched HiGHS build, 20 s, 1 thread. Every losing cell was re-run on an
  idle machine and confirmed, 36/36.
- Removing **cuts** (node cuts plus all separators) loses 11 of 15 certificates.
- **Presolve** off loses 7: aflow30a, both drayage, mik-4, neos-932721, neos-960392, swath1.
- Conflict analysis (10teams), symmetry (rlp1) and strong branching (mik-4) lose
  one each. Restarts and heuristics lose none.
- neos-498623, neos-555001, neos-827175 and neos-913984 survive every single
  knockout. nursesched-sprint-hidden09 was not certified by HiGHS here.
- S5's candidates are mostly at their kill criterion: restart loses no row,
  symmetry and conflict one each.

**S4 entry: seeded with HiGHS's optimum** (`DISCOPT_MILP_SEED_POINT`, 16/16 seeds
accepted). Against the presolve-off control that a seed file implies:
- **Primal-bound rows** (certify only when seeded): 10teams, neos-498623, neos-960392.
  This passes S4's kill criterion (at least 2).
- **Presolve blocked the bound** on neos-913984 and neos-960392: off, they certify and
  reach the optimum's bound respectively.

**Presolve fixes, exact** (`d3acf7b8`, `24fb91b2`).
- `dominated_pairs` took 15.9 of 20 s on neos-913984 (rows up to 76k long, each
  coefficient found by a row scan). It now runs on a column-major snapshot with
  hashed-row sign signatures (HiGHS's idea, re-derived as necessary conditions of
  this rule's test).
- `implied_integral` and the aggregator's implied-free test (blp-ic98 17.8 s,
  tbfp-network 5.9 s) are now answered per epoch: an exact cache, and an
  interval-bounded screen that defers to the exact test near the threshold.
- Presolve output is identical on all 112 population instances, time aside. Total
  presolve 66.5 -> 29.8 s. neos-913984 now certifies (root, 0 nodes).

**S3 entry: pivot count, not pivot cost, on the no-bound rows.**

| root LP | HiGHS iterations | discopt pivots |
|---|---|---|
| drayage-25-27 | 554 | 12,208 |
| neos-827175 | 6,839 | 106,416 |
| piperout-d27 | 10,113 | 11,104 |

- piperout-d27's root LP is now 4.6 s, against 13.3 s at §8.10.
- The new per-section timers (`DualChuzr` ... `DualRefresh`, under `DISCOPT_PROFILE`)
  split the rest.
- On drayage, 59k of 62k cut-loop pivots were dual-degenerate. One perturbed
  optimum's true-cost clean-up took 8,851 pivots, because the dual route flips boxed
  columns and grinds the ties.
- Separately, its rounds spent the budget and the deadline killed the post-loop root
  re-solve, leaving no bound although the first root LP took 2.3 s.

Two HiGHS behaviours fix these, graduated default-ON on a bundle panel
(`population_panel_s3.*`, `flag-retirement-audit.md`):
- `DISCOPT_MILP_ROOT_ROUND_BOUND`: each root round's NS bound floors the root;
- `DISCOPT_LP_PERTURB_PRIMAL_CLEANUP`: a warm primal phase 2 cleans the perturbation up.

Panel results:
- 0 violations over 336 solves;
- certified 13 -> 14 (neos-827175);
- rows with a bound 99 -> 103;
- incumbents 87 -> 85, inside the +-2 run-to-run band.

Population now (defaults): **14 certified, 103 with a bound** (HiGHS 26 / 110).

**Retraction (2026-11-15, same day).** `DISCOPT_LP_PERTURB_PRIMAL_CLEANUP` is back to
default OFF. CI's full suite caught what the population and the 74-instance MINLP
corpus panel did not cover: on portfol_roundlot (OA, `test_1263_recertification_gap`)
the flag costs the certificate. Off: `optimal` in 28.4 / 29.0 s. On: `feasible` at
120 s with incumbent 0.028402 against 0.028292. Two interleaved runs each, identical.
That is a certification regression, which section 5 forbids. `DISCOPT_MILP_ROOT_ROUND_BOUND`
stays ON. The bundle above was only ever panelled as a pair; the default is now
ROOT_ROUND_BOUND alone, a revert of one member to its pre-panel state.

**Next.**
- S4 bundle on the three primal-bound rows.
- The remaining pivot-count gap on neos-827175: 15x HiGHS's iterations even with
  the clean-up. Degeneracy and pricing, so dual steepest edge reopens under §79a's
  condition.
- piperout-d27's per-pivot cost.

**S4 primal, first look (2026-11-15).**

The three primal-bound rows and where HiGHS gets its incumbents:

| row | discopt incumbent | optimum | HiGHS log |
|---|---|---|---|
| 10teams | 976 | 924 | root sub-MIP (`L`) at 2.1 s |
| neos-498623 | 37.6 | 16.6 | `J` `R` `C`, then `L` at 4.0 s |
| neos-960392 | 0 | -238 | `z`, then `L` at 17.8 s |

Every row's final incumbent comes from HiGHS's root RENS sub-MIP: 500 leaves,
200 + nodes/20 nodes, 12-node stall, presolve on, and no time share. Ours caps it
at min(25 % of the remaining time, 2 s).

Entry check, temporary build: lifting the cap to min(50 %, 10 s) moved only
neos-498623 (37.6 -> 22.7, sub-nodes 6 -> 117). Each of the other two fails
somewhere else:
- 10teams: 26 sub-nodes and no point either way;
- neos-960392: the sub-MIP is never reached (0 sub-nodes; the dive or the 10 %
  fixing rate declines).

The time share is one factor, not the cause. Next: trace each row's RENS (fixing
rate, dive outcome, sub-MIP status) against HiGHS's `RENS` on the same root point.

### 8.15 S3 pricing and S4 heuristics, second pass (2026-11-15)

Population with all defaults now (`population_panel_dse.*`, `ours` arm): **15 certified,
104 with a bound, 87 incumbents** (HiGHS 26 / 110 / 93).

**S3, root LP: dual steepest edge.**
- Root-only, the nine rows without a bound take 1.5-5.4x HiGHS's iterations under our
  Devex pricing (`data/highs-parity/s3/nobound_lp.txt`).
- DSE from the free exact weights of the cold slack basis wins large on four
  (30_70 and reblock420 gain a bound) and loses large on three (mzzv42z loses one).
- Population: certified 15 -> 14, bounds equal, dual better/worse 32/23.
- It stays OFF. The loss rows are pivot-count regressions, not bugs: the weights were
  checked against exact ones.
- HiGHS itself starts with DSE and switches to Devex when DSE costs too much. That
  switch, and a MINLP-corpus panel, come before DSE is re-judged.

**S4, primal: per-row RENS traces** (`DISCOPT_RENS_TRACE`).
- *10teams.* Every RENS neighbourhood is integer-infeasible. HiGHS, given the same
  boxes, agrees, so our sub-MIP verdicts are correct.
  - HiGHS's adaptive fixing rate (graduated; +2 incumbents on the population) and
    its backtracking dive (built, default OFF) both fire and find nothing there.
  - What HiGHS's root 'L' does differently is not yet identified.
- *neos-960392.* The RENS sub-MIP never finishes its root inside our 2 s / 25 %
  budget. HiGHS waits 17.8 s for its 'L'.
- *neos-498623.* The sub-MIPs return points worse than the incumbent; a larger
  budget improves it (37.6 -> 22.7).

Next.
- S4: the sub-MIP time budget (HiGHS bounds sub-MIPs by nodes and leaves only) as a
  measured change, and the backtracking dive's panel.
- S3: the per-pivot cost (refactor every 48 updates, ftran 0.16 ms, CHUZR O(m)) and
  HiGHS's DSE/Devex switch.

**S4 bundle panel** (`population_panel_s4.*`: backtracking dive plus the
work-bounded sub-MIP budget).
- 0 violations; certified 15 = 15.
- Primal better/worse 12/7, but dual 5/19, incumbents 89 -> 87, certified-row
  wall 1.17x: harmful. Both flags stay OFF.
- The budget is the likely cause: longer sub-MIPs take the tree's time. HiGHS
  bounds them by its 5 % heuristic-effort share, which our root RENS ignores.
- Re-scoped to root RENS only (in-tree RENS/RINS keep the 2 s cap;
  `population_panel_rb.*`): 0 violations, certified 15 = 15, incumbents 89 -> 87,
  primal 9/9, dual 10/15, certified-row wall 1.13x. Still harmful, so the flag
  stays OFF. The next step is the effort gate itself, not a larger budget.

**DSE weight check** (HiGHS `acceptDualSteepestEdgeWeight`): re-choose a row whose
updated weight is under a quarter of the exact one.
- Built; it fires on mzzv42z (61 re-choices) without changing its 47-50k pivots.
- puriri and drayage see none.
- So DSE's regressions are not weight error. The remaining suspect is the
  perturbed solve under DSE: on mzzv42z it no longer fits half the budget.

### 8.16 #2224: branching scores before the first incumbent (2026-11-16)

Planning measurements on `e061a28`; the entry experiment and §5 panels re-run on
`65a2a7ff` (#2219 merged) plus this change, with the flag's default held OFF for the panel
build (4 cores, highspy 1.15.1). Probe scripts and per-solve output stay in the session
scratchpad; the commands are `lp_milp_panel.py worker <path> R 120 1e-4 5000`
with `DISCOPT_LP_MILP_BACKEND=rust DISCOPT_PANEL_DETERMINISTIC=1 DISCOPT_PROFILE=1`, one
fresh process per solve.

**The issue's premise is stale on the default route.** #2224 was filed against the
batched search's `Pseudocosts::update` (fixed by #2219). Since #2220 the default route is
the HiGHS-design search, whose own pseudocost (`bnb/highs_search/pseudocost.rs`) never calls
that code (`PseudocostUpdates` = 0 on all 62 panel rows on #2219's build). On `main` and on
`main`+#2219, both routes certify `enlight8` (1 node) and `blend2` (1,108 / 729 nodes); the
one panel row with no incumbent at 5,000 nodes on the default route was `enlight_hard`
(bound 36, optimum 37). #2219 on the batched route: 47 = 47 certified, 0 violations, nodes
12,233 -> 14,681 on rows certified by both. Re-checked on `65a2a7ff`: the default route's
`enlight8` (1 node), `blend2` (1,108) and `enlight_hard` (no incumbent, bound 36) are
unchanged, and 256 of the entry's 258 solves are identical to `e061a28`'s (the other two are
`neos-911970`, which hit the 120 s wall there and the node limit here).

**Which HiGHS component finds the first incumbent** (1 thread, 6 seeds + 5 permutations,
log source letter): on `enlight8` and `enlight_hard` always the tree (`B`/`T`), at node 5 to
9,582 on `enlight_hard`, and on 3 of 11 runs HiGHS itself has none at 5,000 nodes; on
`blend2` sub-MIP (`L`) or randomized rounding (`R`) at node 0; on 16 generated Lights-Out
instances the tree on 11 and the feasibility pump (`F`, not ported) on 5. So the lever on
the puzzle rows is the tree's branching, not a heuristic. Conflict analysis was already
ruled out (gap plan §12.24; parity plan P4.7).

**Weight sweep (ungated, scratch build).** The cutoff and inference terms of `getScore*`
weighted 1e-2..100 instead of `1e-4`: on `enlight*` x (original + 5 permutations) incumbents
6/12 -> 8-10/12 (best (1, 1): 10/12; HiGHS 11/12), flat from 1e-2 to 100. Ungated it is
harmful where an incumbent exists: `bell5` 1,365 -> 3,777 nodes, `neos-3610051-istra` 378 ->
812, nodes on the 47 rows certified in both 10,724 -> 13,127. Hence the gate.

**Hypothesis and entry (pre-registered kill: gains < 4 net or < 2x losses; any violation;
any node change on a solve whose gate never opened).** While the search holds no incumbent
the cost term cannot prune, so the feasibility signals (cutoff rate, inferences) should
lead; weight 1 for them only then, HiGHS's `1e-4` from the first incumbent on. Population,
by property: the 62 panel rows; 30 generated Lights-Out instances (n = 7..11, 6 seeds, HiGHS
optima); `enlight8`/`enlight_hard` x (original + 5 permutations); 3 permutations of each
panel instance whose ON run branched without an incumbent (9 instances). 129 pairs, as
first submitted (sub-MIPs included): **6 gains** (enlight8_p3, enlight_hard,
enlight_hard_p4, enlight_hard_p5, neos-2624317-amur_p2, _p3), **1 loss** (the original
`neos-2624317-amur` ends at the node limit with incumbent 23.27 instead of 3.52; first
reported as "0 losses", corrected in the PR #2229 review round), 0 violations, 0 leaks (all
83 pairs where the gate never opened are bit-identical in status, nodes, objective and
bound). Passes the kill bar (net 5 >= 4, 6 >= 2 x 1). (Same on `e061a28`.) The generated
Lights-Out class gains **nothing** gated: its ungated gains (lo9_s1/s3/s4) all had an
incumbent before branching, so they came from weighting after it. The benefit of this first
population sits in two families (enlight*, amur), which is what the review round tested.

**PR #2229 review round (2026-11-17, build `b0e72b4afb85bfbe` = this branch with the flag
default held OFF, 4 cores).** Pre-registered before running (decision rule: keep the default
ON only if, outside the enlight*/amur families, the widened population is cert-clean with
gains >= 4 and >= 2x losses; else default OFF as a documented opt-out). Paired scoring: state
= has incumbent + certified; additionally, with both arms holding an incumbent and neither
certified, a worse incumbent is a loss and a better one a gain (the amur rule).

- *Sub-MIPs.* The raised weight now applies to the top-level search only (`run(..,
  top_level)`): a sub-MIP's lack of a point says nothing about the parent's primal bound.
  Measured on the 46 rows of the first population that had fired: the amur loss and the
  `blend2_p2` node regression (487 -> 704) came from the sub-MIP part and are gone; 43 rows
  are unchanged, `enlight_hard` certifies in 2,758 nodes (was 2,546); 25 rows fire at the top
  level, the other 21 are identical to OFF. First population, top-level-only: **6 gains, 0
  losses**.
- *Widened population, selected by the property.* MIPLIB 2017 collection, `easy`, `=opt=` in
  `miplib2017-v31.solu`, n <= 10,000 and nnz <= 100,000, not in the 62-row panel (296
  candidates); screened in alphabetical order (plus a reverse-order worker added for
  throughput, recorded before any OFF/ON result of the unscreened rows) with the flag ON;
  kept if `PreIncScoreBranchings` > 0. 217 screened (8 the MPS reader refuses: coefficient
  `> 1e15`), **47 kept, none from enlight*/amur; 7 gains, 0 losses, 0 violations** (94
  sense-aware checks). Gains: `ic97_tension` (incumbent where OFF has none, node limit),
  `neos-3665875-lesum` (same, at the 120 s wall), better incumbents on `graphdraw-domain`
  (24582 -> 24480) and `graphdraw-gemcutter` (7371.5 -> 7306.5) at the node limit, and on
  `glass4`, `neos-3530905-gaula`, `neos-4333464-siret` at the wall. The four wall-bound gains
  were re-run with a 600 s backstop and all hold (`glass4` 2.500e9 -> 2.200e9 and `gaula` 167
  -> 164 at the node limit; `lesum` 4326.9 -> 4289.5 and `siret` 39.44 -> 36.61 at 600 s).
  `10teams` certifies both ways, 842 -> 148 nodes. 40 neutral, most with no incumbent in
  either arm at the wall (`acc-tight*`, `neos-37*`, `rocI-*`, ...).
- *Decision:* the rule is met (7 >= 4, 0 losses): **default ON stays**.

**§5 panel** (`d2_flag_panel.py --reps 3 --time-limit 20 --jobs 2`, top-level-only build,
arms interleaved per instance with alternating order, 1-min load 1.9-2.7 throughout, uptime
checked before): 372 sense-aware checks clean, certified 150 -> 153 (+`enlight_hard` 3/3, none
lost), 0 dual losses, no incumbent lost, median primal gap 0.00071 -> 0.00016 (amur no longer
worse); every pre-registered bar passes. Wall and nodes are **not** evidence of help and are
not cited as such: per-rep total wall ON - OFF = -6.9 / -6.7 / -6.3 s (mean -6.6, sd 0.3),
of which `enlight_hard` (20 s timeout OFF vs certified ON) is 6.4 s; without it -0.3 s
(sd 0.3), within noise. Nodes on the rows certified throughout are deterministic per rep
(18,519 -> 18,005, identical in all three reps) and move on three rows only: `flugpl` 337 ->
82 (two panel rows), `22433` 73 -> 47, `issue-2446` 63 -> 85.

**In-repo MINLP corpus** (74 rows, 20 s): 0 problems, 55 = 55 certified, 130 incumbent
feasibility checks. Counters (`DISCOPT_PROFILE=1`, flag ON, one solve per row): the HiGHS
search runs on 9 of 74 rows and the flag fires on 2 (`hda` 1 branching, `nvs14` 11; `nvs14`
certifies both ways in 56 -> 30 nodes). So this panel is soundness evidence on those two
rows and **no evidence of help or harm** elsewhere. (On `e061a28` a 3-rep re-run under load
lost `cvxnonsep_nsig30` in one ON rep at the 20 s edge; that row never reaches this search,
`HighsMipSearchRuns` = 0, and both arms certify it in 70 s.)

What remains on #2224's class: `enlight_hard_p1`/`_p3` and four 10x10 Lights-Out
instances (lo10 s1, s2, s5, s6) still have no incumbent at 5,000 nodes. HiGHS finds one on 5
of the 6 `enlight_hard` copies and proves all four Lights-Out optima (4,184-13,137 nodes); on
generated Lights-Out its first incumbent came from the feasibility pump on 5 of 16, the one
unported HiGHS primal component this measurement points to.

*Amended 2026-12-07 (#2457): re-panel on the current stack, and two defects it found.*
The slow lane's `test_2224` failed: on its fixture (`enlight8` permuted by seed 3) the
`=0` arm now certifies 27 in fewer nodes than `=1` (1,287 vs 4,314 on `34e0728`). Bisected
over #2425's commits to `effb024` (`DISCOPT_LP_DUAL_REFRESH_AT_REFACTOR` default ON; its
parent `92c0334`: 2,664 OFF vs 1,396 ON). Re-panelling found two defects, both since the
`DISCOPT_HIGHS_RESTART` graduation, fixed in `c88a82d`:

- *Instrument.* Each restarted search re-entered the driver at depth 0 and
  `profile::begin_solve` reset the per-solve counters, so the block `DISCOPT_PROFILE=1`
  prints (what `d2_flag_panel.py` parses) held only the last restarted search. `glass4`
  read `PreIncScoreBranchings` 0 while its second search branched 540 times with the raised
  weight. Bound-neutral fix: 58/58 MIPLIB-38 + M rows bit-identical (status, nodes,
  objective, bound; deterministic, 5,000 nodes, flag OFF).
- *Gate.* A restarted search starts with no point of its own but the earlier incumbent's
  value as `objective_cutoff`, so the raised weight ran through it although the flag's
  premise is "no primal bound". It now keeps HiGHS's weights under a finite cutoff.

Re-panel on `c88a82d` (4 cores, highspy 1.16.1), `d2_flag_panel.py --flag
DISCOPT_MILP_PREINC_SCORE --on-value 1 --off-value 0 --fired PreIncScoreBranchings`:

- *§5 panel* (MIPLIB-38 + M, 3 reps, 20 s): bar 1 clean (372 checks), 1b clean, certified
  177 = 177 (180 = 180 with bimodal rows), no incumbent lost, median primal gap equal,
  nodes on rows certified throughout 38,805 -> 39,360. Fires on 2 of 58 rows: `enlight8`
  81 -> 717 nodes, `flugpl` 239 -> 158, both certified either way.
- *Entry family* (`enlight8`, `enlight_hard` x original + 5 permutations, deterministic,
  5,000 nodes): certified 6 = 6 (`enlight_hard_p5` gained, `_p3` lost); ON takes more nodes
  on 3 of the 5 fired pairs certified both ways.
- *The eight rows whose gains graduated the flag* (`ic97_tension`, `neos-3665875-lesum`,
  `glass4`, `graphdraw-domain`, `graphdraw-gemcutter`, `neos-3530905-gaula`,
  `neos-4333464-siret`, `10teams`; deterministic, 5,000 nodes, 120 s): the gate never
  opens on any of them, ON = OFF bit for bit. Each now has an incumbent before the search
  branches, so the gains that graduated the flag are gone.

Verdict under the rule registered before the runs (OFF on any bar-1 problem or on measured
harm: a 1b loss, 2a down, 2d an incumbent lost, 2e higher): no panel-level harm, so the
default stays ON in this PR. That reading is too kind to the flag. Where the gate opens it
is mostly worse: `enlight8` 81 -> 717 nodes, and more nodes on 3 of the 5 fired entry-family
pairs; the one row it helps (`flugpl`) is a sub-second instance. It is not a HiGHS
component, so CLAUDE.md §5's "neutral is enough" does not cover it, and the gains it
graduated on are gone. **Recommendation: retire it** (flag and implementation, one PR, after
#2460). **Retired 2026-12-07:** the flag, the pseudocost's weight field (the scores carry
HiGHS's literal `1e-4` again) and `PreIncScoreBranchings` are deleted; `test_2224` now
checks that HiGHS's weights certify the fixture and that the variable is no longer read.

*Instrument window.* The profile reset was live from `0b77ac9` (`DISCOPT_HIGHS_RESTART`
default ON, 2026-12-06) to `c88a82d`. Records measured in that window that quote
`DISCOPT_PROFILE` counters, checked: the #2452 lurking and clique-substitution counts
(`HighsLurking*`, `HighsRestartCliqueSubst`: "fired ON 6219 applied bounds", "15
substitutions") are correct, because those counters already went through
`highs_env::LurkCounterScope`, a thread-local held across restarts and flushed once at the
end. The #2454 dive re-graduation and `DISCOPT_HIGHS_ROOT_RC_CUTOFF` quote no counters; the
#2441 pump and #2456 seed-gate counts come from the Python heuristic ledger, not the
profile. The §133/§134 "fired" counts predate `0b77ac9`. No published number needs
correcting; the PREINC_SCORE graduation records are the only ones whose counter the reset
hid, and they were measured before it.
`test_2224` now asserts the mechanism fires, is the default and stays cert-clean, not that
`=0` does worse.

### 8.17 The basis factorization: HiGHS's `HFactor`, ported (2026-12-01)

**Where the root LP's time is now** (piperout-d27, root only, 120 s, Rust engine,
`DISCOPT_PROFILE`): the root ran 114 s, 74,745 dual pivots at ~1.2 ms each. Of the
dual loop's 90.8 s: refactorization 32.4 s (1,556 calls, 20.8 ms each), FTRAN 23.2 s,
updates 12.9 s, CHUZR 6.0 s, BTRAN 4.8 s, LU update 3.7 s. Factor, solves and update are
feral's, about two thirds of the loop.

**Same basis, three factorizations.** `DISCOPT_LU_DUMP_DIR` (`linsolve.rs`,
`maybe_dump_basis`) writes every Nth basis the simplex factors; `lu_bench` replays them
through feral, and a C++ harness through HiGHS 1.15.1's `HFactor::build` (Release,
`-O3`, in the session scratchpad: no run data in the repo). On 5 piperout-d27 bases (m =
13.3-13.5k, 95% singleton-peelable, kernel 64-748): feral's in-place refactor
1.91-5.36 ms against HiGHS 0.55-1.27 ms, 3.1-5.2x. Callgrind on one: 49% in feral's
`markowitz_factor` (every singleton pivot runs through the general elimination step),
~20% memset/malloc/memcpy, 6.7% `from_sparse_columns`.

**Decision (owner, 2026-12-01): port `HFactor` into discopt** rather than restructure
feral, so factor, solves and update come from one design (`lp/hfactor/`).

**Step 1, the build: done, bit-exact.** `HFactor::setup` / `build` / `buildSimple` /
`buildKernel` / rank-deficiency handling / `buildFinish`, translated statement by
statement with `i32` indices. Checked with `hfactor_replay` against every array HiGHS
produces (L, U, their row-wise copies, pivot order and record, permuted `basic_index`,
statistics): **120 bases, 11,589,898 values, 0 mismatches** -- 85 real bases from 17
MIPLIB instances' roots and 35 derived singular variants (24 rank-deficient). One
mismatch class was found and fixed on the way: the port added the kernel's synthetic
ticks on the singular return, which HiGHS does not. Committed regression:
`lp::hfactor::tests` on 7 fixtures (`testdata/`, 268 KB), which a mutated search limit
fails. Build time on the 85 real bases (15 reps, medians): port 24.9 ms total, HiGHS
22.3 ms, feral refactor 93.8 ms; geomean port/HiGHS 1.09 (port repeat/port 1.16, the
spread), feral/port 3.42 (4.19 on the 14 bases with m >= 5000).

**Step 2, the solves: done, bit-exact.** `ftranCall`/`btranCall` with `ftranL`/`ftranU`/
`btranL`/`btranU`, the hyper-sparse `solveHyper`, `ftranFT`/`btranFT` (no-ops until
updates exist, but on the path with `HVector::tight`/`pack`) and `HVector`
(`lp/hfactor/solve.rs`). Replayed with `hfactor_solve_replay` against HiGHS's
`ftranCall`/`btranCall` on 96 nonsingular bases x 48 right-hand sides (unit vectors on
both solve paths, basis columns, random sparse vectors with and without an index list,
random 30%-dense ones): **4,608 cases, 0 differing** in count, index-list order, every
value's bits or synthetic tick. Committed: `solves_are_bit_identical_to_highs` (88
cases on two fixtures; forcing hyper-sparse FTRAN-L fails it) and
`solves_invert_the_basis` (FTRAN of every basic column gives its unit vector, BTRAN rows
of `B⁻¹` reproduce the identity against the columns: 76k entries, independent of HiGHS).

**Step 3, the Forrest-Tomlin update: done, bit-exact.** `updateFT` (`lp/hfactor/update.rs`;
`updateCFT`, HiGHS's multi-update for its parallel dual, is not ported). Replayed with
`hfactor_update_replay`: 60 updates on each of the 96 bases (random sparse entering
columns, pivot row from a seeded rule over the rows with |aq_i| >= 0.1 max), then 12
check solves after every update and the U / UR / row-eta arrays at the end: **5,760
updates, 69,120 check solves, 6,010,726 array values, 0 differing**. Committed:
`updates_are_bit_identical_to_highs` (40 updates; the UR-row relocation path is
exercised, a changed relocation size fails it) and
`updated_factor_inverts_the_updated_basis` (FTRAN of every current basis column is its
unit vector after every fifth update, 553k entries).

**Step 4, the backend: in, default OFF (`DISCOPT_LU_ENGINE=hfactor`).** A third
`Factored` arm in `FeralLU` (`lp/simplex/hfactor_lu.rs`): the slot columns are the
structural matrix, slot `s` lives at pivot row `permute[s]` (FTRAN output gathered and
BTRAN input scattered through it), and an update recomputes the two packed solves
`updateFT` needs (two extra solves per update, to remove). Entry on piperout-d27's root
(two interleaved runs per engine): 122.4 / 122.5 s (time limit, bound 7525) with feral
against 60.0 / 59.8 s (root finished, bound 8092, optimum 8124) with `hfactor`; per dual
pivot 1.26 ms against 0.27 ms (refactor 21 against 3.6 ms per call, FTRAN 0.32 against
0.041 ms). Under `=hfactor` the crate suite passes 1266 of 1277 (the failures are
listed on the flag's audit row: feral internals, two pinned trajectories, and one
ill-conditioned cold solve that returns `Numerical` where feral returns `Optimal`).

**Panels (2026-12-01; numbers on the flag's audit row).** Cert-clean on both: MINLP
corpus 0 problems / 296 solves, certified 114 = 114, wall 0.94x; MIPLIB population 0
violations / 224 solves, certified 15 -> 16, bounds 98 = 98, incumbents 89 -> 86, nodes
+19% on uncertified rows. The per-pivot gain is large where the factor dominates
(piperout-d27) and absent where it does not (trento1, 0.39 vs 0.40 ms per pivot).

**Numerical trouble and cached updates (`d0c427e`).** Diagnosed on the `bchoco06` root
LP: the update after 15 had alpha_col 2.3e-7 against alpha_row exactly 0, and because our
loops change the basis before calling `update`, the refused update left an exactly
singular basis (rank deficiency 1 with every tolerance zeroed). Raising the pivot
threshold, shrinking the pivot tolerance and disabling the 1e-14 drops were each tried
and changed nothing. HiGHS checks before committing the pivot, so both loops now do on
the `hfactor` route (`FeralLU::pivot_in_trouble`), refactorizing the current basis and
iterating again. The update now uses the packed parts of the loop's own solves. Re-panel:
population certified 15 = 15, incumbents 88 -> 89, uncertified rows dual 34/17 and primal
29/15 better/worse, 0 violations; MINLP corpus 114 = 114, wall 0.99x, 0 problems.

**Retraction.** The 60 s / bound 8092 piperout-d27 result above is one sample of a
chaotic trajectory: the same root with the cached updates (bit-identical on 12,592 of
12,595 updates) took 129k pivots and hit the 120 s limit at 7525, and with the cache
forced off reproduced 31,467 pivots. The per-pivot cost (0.25-0.27 ms against 1.26 ms)
is the stable measure.

**Next steps.** The default flip: the `bchoco06` regression on the route (it sits at a
rounding-level edge, Optimal or Numerical depending on the update's solve path), the
engine-specific crate tests, and the Python smoke and adversarial suites under
`=hfactor`.


**The default flip (2026-12-02).** `bchoco06` is handled by the failure-triggered feral
retry (`primal::engine_retry`); tests whose recorded trajectory belongs to feral pin it
per thread. The last blocker was `test_sign_envelope[equality_at_jump]` (`sign(x) == 0`
on `[-2, 2]`, feasible set `{0}`): under `hfactor` the Python tree's split points land at
-1.1e-15 instead of 0, so its tight boxes are `[-1.1e-15, 9.5e-7]` and neither the
relaxation point nor the descent vertex is 0. It is a candidate-generation gap, closed
there: a tight node box also tries its simplest point (`solver._simplest_in_box`: 0 if
the box holds it, else the multiple of the coarsest power of two it holds), accepted only
through the same strict feasibility checks, so it can add an incumbent and cannot move a
bound. The model then certifies on both engines (41 nodes `hfactor`, 79 `feral`).
`DISCOPT_LU_ENGINE` now defaults to `hfactor`; `=feral` is the opt-out.

Graduation panel on the flipped tree (`c8d0334`, `feral` vs `hfactor` set explicitly,
20 s, two solves in parallel). MIPLIB population: 0 violations over 224 solves;
certified 13 -> 15 (+neos-498623, +app1-1, none lost); incumbents 87 -> 88; bounds 98 = 98;
on uncertified rows the dual bound is better/worse on 36/13 and the incumbent on 27/16;
total wall 2121 -> 2092 s. MINLP corpus (2 reps): 0 problems, certified 114 = 114, 261
incumbent feasibility checks executed. Against HiGHS on the same population the count is
15 vs 26 (§8.3).

### 8.18 S3: dual DSE pricing graduated (2026-12-02)

`DISCOPT_LP_DUAL_DSE` defaults to `choose` (dual steepest edge with HiGHS 1.15.1's switch
to Devex) and `DISCOPT_LP_DUAL_DSE_EXACT_START` to on (exact weights at a non-slack,
non-near-optimal start). This is HiGHS's default dual pricing less the weight carry,
graduated by the owner under bar 2's clause for a faithful reference-solver component.
`=0` restores Devex and the slack-only start.

The weight carry (`DISCOPT_LP_DUAL_DSE_CARRY`) stays default off. Its cache is
thread-local, so with it on a solve's pivot path depended on the LP history of its
thread, which follows the rayon scheduler and the clock: on `test_1940`'s ex1264 lift
race the tree differed from the legacy one in 20 of 30 parallel runs (0 of 20 with it
off). `DseCarryScope` isolates each node evaluation, batched LP, deadline-bounded
heuristic and top-level solve, which removes the scheduler but not the clock. The
deterministic design carries the weights on the warm-start `Basis`, parent to child, as
HiGHS's follow its basis; that is the next S3 step.

Graduation panels (`b569e6d`'s code, Devex vs `choose` + exact start, carry off, 20 s,
two solves in parallel):

- MIPLIB population (§8.3 rule, Rust engine, 112 readable of 120): 0 violations over
  224 solves; certified 14 -> 16 (+neos-498623, +neos-960392, none lost); bounds
  98 -> 100; incumbents 89 -> 88; both-certified wall geomean 1.041 (n 14); total wall
  2091 -> 2082 s.
- MINLP corpus (74 instances, 2 reps): 0 problems, 265 incumbent feasibility checks,
  certified 114 = 114, both-certified wall geomean 1.004.
- In-repo corpus (74 instances, 60 s, fresh process per arm): certified 59 = 59, no
  objective disagreement, total wall 1146 -> 1133 s.

The recorded cost is the convex OA route (`lp_nlp_bb`): fixed NLPs up on 8 of 21
instances and down on 2; worst is `test_2302`'s gate-sizing, 8 -> 53 NLPs, both
certified (#2415).

**Resolved by pricing the OA master with Devex (#2415).** The whole cost was the
master's LP: with only the master pinned to Devex (`dual_pricing="devex"` on the
in-house lazy entry, `DISCOPT_OA_MASTER_DUAL_PRICING`, default `devex`; `=default`
follows the engine) the gate-sizing model spends 8 NLPs, the same as Devex everywhere.
Panel (2026-12-03, on `a3f1db4` plus the change, the 22 in-repo instances that route to
`lp_nlp_bb`, 60 s, 3 arms interleaved per instance in fresh processes, 2 reps, 2 in
parallel): engine DSE / master on Devex / Devex everywhere certified 44 / 44 / 44, no
objective disagreement, 132 bound checks with 0 above the reference; on the 20 rows
where the route certifies, fixed NLPs per rep 335 / 303 / 303, and the master arm
equals Devex everywhere on every row (fewer than DSE on 8, more on 2: fac2 20 -> 24,
nvs12 11 -> 13); wall per rep 21.9 / 20.0 / 19.8 s. cvxnonsep_psig30 and _nsig30 are
abandoned by the #1066 guard at 30 s in every arm and certified by the fallback; their
NLP count is not reported when the fallback's result wins the merge.

### 8.19 Root LP: presolve cost, primal clean-up, cold dual (2026-12-03)

Three measured changes to the Rust engine's LP and MILP root, on this branch.

**Presolve dominated columns.** `col_range` re-summed whole rows per candidate pair. A
range cache (invalidated after an accepted domination) and a deferred span computation
(`DomSpan`) leave the output byte-identical to the old code on 31 instances (presolve
dump and log). Presolve time: nsrand-ipx 38.8 -> 3.3 s, blp-ic98 57.8 -> 1.8 s,
n2seq36q 59.6 -> 0.6 s. What remains on nsrand-ipx is `col_range` on accepted
dominations; activity-based bounds would remove it but are not bit-exact, so they need a
panel.

**`DISCOPT_LP_PERTURB_PRIMAL_CLEANUP` graduated** (default ON; measurements in its audit
row). The cut loop's warm re-solves had stalled in the dual clean-up of a perturbed
optimum (a 22.5k-pivot zero-step run on drayage-25-32's root).

**`DISCOPT_LP_STD_COLD_DUAL` graduated** (default ON; audit row). The pure-LP route on the
Rust engine solves by the dual from the slack/logical basis, as HiGHS does, before the
cold primal. 50 MIPLIB LP relaxations at 60 s: decided 47 -> 49, objectives agree on all
47 both-solved LPs, wall geomean ON/OFF 0.49 (trento1 77 -> 5.8 s, air04 67 -> 1.8 s).
The first panel found neos-799711 undecided; the cause was `cold_dual_csc` running the
dual on the unscaled matrix (entries 5.8e-4..1e8) until its factorization broke. HiGHS-
style recovery (backtrack to the last nonsingular basis, taboo rows, a pivot floor that
grows with the update count, the whole budget for the perturbed run) was built and
measured first: it fired (8 backtracks, 413 taboos) and still decided nothing in 300 s,
and once the LP was equilibrated none of it fired, so it was not kept. Equilibrated, the
dual decides neos-799711 in ~63 s against HiGHS's 22.6 s unpresolved (5.5 s presolved);
per-pivot cost and LP presolve are the remaining gap.

### 8.20 Dual simplex per-pivot cost, bit-identical part (2026-12-03)

Measured on neos-799711's LP relaxation (Rust engine, unpresolved; 44,756 dual pivots)
against HiGHS's own phase timers (highspy, `highs_analysis_level=14`; 53,124 iterations
in 24.9 s):

| Phase | HiGHS | discopt before |
|---|---|---|
| CHUZR | 0.33 s | 5.9 s |
| INVERT | 0.57 s (196 builds) | 6.8 s (931 builds, 7.3 ms each) |
| Recompute (x_B, duals) | 0.63 s | 4.1 s (1,863 calls) |
| BTRAN | 3.9 s | 4.5 s |
| FTRAN | 3.0 s | 2.3 s |
| PRICE | 2.3 s | 3.4 s |
| CHUZC (ratio test) | 2.0 s | 2.9 s |

Changes, all bound-neutral (same pivots, same objective bits):

- **Factor adapter (`hfactor_lu.rs`).** The FT-update packed solves reuse their buffers
  (`PackedSolve::recapture`, spare slots for the FTRAN and BTRAN caches); a sparse solve
  clears its work vector through the index list instead of a dense `fill`; FTRANs whose
  caller does not need sorted output (the three in `run_dual`: alpha column, DSE tau,
  bound flips) skip the sort; a refactor builds the column matrix straight from the
  basis columns and reuses the previous factor's work vectors.
- **Incremental CHUZR (`LeavingRows`, `dual.rs`).** The primal-infeasible rows are kept
  as a list: slots touched by an update are appended, rows no longer violated drop out
  at the next choice, and every wholesale `x_B` recompute rebuilds it by full scan. The
  tie rule (larger score, then lower slot) makes the choice independent of list order,
  so it is the same row `select_leaving_slots` picks; `leaving_rows_matches_full_scan`
  checks this on random update sequences and checks that a dropped touch is caught.

neos-799711, interleaved A/B (2 runs each, load < 2.5): pivot loop 63.3/61.6 s ->
46.9/42.8 s, CHUZR 6.4 -> 1.9 s, 44,756 pivots and objective bits identical.
Bound-neutral panel, base vs new, interleaved, Rust engine, 120 s, the 50 MIPLIB LP
relaxations of 8.19: status, dual pivot count and objective bits identical on all 49
that finish in both arms; the 50th, neos-799711, finished in the new build (58 s) and hit
the limit in the base build. Wall new/base geomean 0.84 over the 36 LPs above 1 s base,
not a clean timing (the smoke suite ran alongside for the first half).

Tried and not kept: a separate running FTRAN density per solve kind (alpha, tau, flips)
in place of the shared one. Alpha FTRAN 2.6 -> 2.0 s, pivot loop unchanged within spread.

**HFactor set up once per LP (`HFactor::setup_reuse`).** HiGHS calls `setup` once and
builds every basis on the same buffers; we called it on every refactor, sizing and
zeroing every work array from the new basis matrix. Split timers (`LuHfSetup`,
`LuHfBuild`) on neos-799711: setup 1.71 s and build 4.52 s of 7.89 s over 959 builds.
A build initialises everything it reads, so a refactor now keeps the previous factor's
`HFactor`, basis-matrix buffers and permutation and refreshes only the thresholds and the
matrix-sized basis buffers. `setup_reuse_after_updates_matches_highs` checks the reused
factor against HiGHS's dumps bit for bit, after updates and after a singular build.
Interleaved A/B against the previous commit, 3 runs each: refactor 7.23 s (sd 0.39) ->
4.95 s (sd 0.19), setup 1.71 -> 0.20 s, pivot loop 45.1 -> 40.9 s; 44,756 pivots and
objective bits identical in all six runs.
Same bound-neutral panel as above (previous commit vs this one, 120 s): status, pivots
and objective bits identical on all 50 LPs.

**`DISCOPT_LP_DUAL_REFRESH_AT_REFACTOR` graduated (default ON).** The loop recomputed
`x_B` and the reduced costs every 32 pivots and again at every refactorization (every
48 updates), so half its refreshes were the periodic ones; HiGHS recomputes only at
`reinvert`. On neos-799711: refreshes 1,863 -> 931, refresh 4.0 -> 2.0 s, pivot loop
42.9 -> 40.7 s. The path changes, so it went through the section-5 panels (numbers in its
audit row): cert-clean on the 50 LPs, the MIPLIB population and the MINLP corpus, and
neutral on all three (the periodic refresh only costs where refactors are frequent and
expensive, as on neos-799711). Graduated as HiGHS's own recompute schedule.

Remaining gap, in order of measured size: the refactor itself (HiGHS builds 196 times at
2.9 ms; we build 931 times at 5.3 ms, 4.1 ms of it the build proper and ~1.2 ms
gathering the basis columns; raising the refactor cap above ~100 was falsified in #1008
and again here), and
PRICE and CHUZC at ~1.4x.

### 8.21 LP presolve for the pure-LP route (2026-12-03)

HiGHS solves the neos-799711 LP relaxation in 22.6 s unpresolved and 5.5 s presolved; our
pure-LP route had no LP presolve. Entry measurements, in order:

1. The MILP presolve (`bnb::milp_presolve`) on all 50 LP relaxations: every reduced LP
   has the original's objective (with the offset). Engine 160.7 -> 124.3 s, most of it
   neos-799711 (43.6 -> 10.5 s, 59,218x41,998 -> 18,387x15,799).
2. Its postsolve is primal only. A basis rebuilt from the postsolved point on
   neos-799711 was dual infeasible, and the original re-solve took the full cold 34,904
   pivots. So the reduction pays only with a dual and basis postsolve.
3. Five rules with a known dual postsolve (fixed/empty columns, empty/singleton rows,
   doubleton equations, implied-free substitution) carry most of it: 25,758x21,089,
   engine 16.8 s.

Built `lp/simplex/lp_presolve.rs`: those rules plus a postsolve stack that recovers `x`,
`y`, `z` and the basis (undoing a substitution with `x_s` basic sets `y_r = z'_s / a_rs`
and leaves every other `z` unchanged, so `z` stays exact incrementally). The answer is
always the warm solve of the given LP from the postsolved basis, so a wrong reduction
costs pivots, not correctness. Two bugs found on the way: round-off reduced costs (1e-16)
picked the side of 160 singleton rows (fixed with a 1e-9 dual tolerance on postsolve
decisions), and a quadratic fill-in count (presolve 9.6 -> 0.07 s on neos-799711; 21 s ->
0.26 s on blp-ic98). The postsolved start needs 0 cleanup pivots on 43 of 50 LPs and on
600 of 600 random LPs in the unit test.

Panel (audit row `DISCOPT_LP_PRESOLVE`): cert-clean, harmful, kept OFF. neos-799711 goes
44.2 -> 65.8 s: its reduced LP still takes ~26k dual pivots (HiGHS's presolved model is
smaller), and the cleanup's sub-tolerance repair (#1595, #1953) walks 22,082 primal pivots
from the postsolved vertex. The cleanup must run with the cold route's options: without
`subtol_ladder`, mzzv11's cleanup ran 3,715 pivots on rounding-level reduced costs
(1e-14..8e-13) of open slacks, with it 0.

Next, by measured size: the #1953 suspects on neos-799711 (they cost the presolved route
22k pivots and the unpresolved one 1.7k, and leave both uncertified), then more of
HiGHS's rules with dual postsolve (forcing and redundant rows, parallel rows and columns,
dominated columns) to get the reduced LP toward HiGHS's.

### 8.22 #1953 on neos-799711: fixed columns in primal pricing, exact correction cap (2026-12-03)

**Retraction of 8.21.** 8.21 put the presolved cleanup's 22,082 primal pivots (and the
unpresolved route's 1,663) on the #1953 sub-tolerance suspects. Measured, that is wrong.
The suspects do hand the dual's vertex to the primal: the NS bound from its `y` abstains,
so `subtol_suspects_matter` is true. But the primal entered no suspect. No candidate
cleared the impact floor, and `SubtolStepTests` counted only 148. The dual's vertex was
optimal and dual feasible: worst wrong-signed reduced cost 7e-12 against `tol = 1e-9` on
columns that can move. HiGHS reports the same objective, -11228065.1538.

**Cause: primal pricing priced fixed columns.** Phase 2 treated a nonbasic column with
`lb == ub` as improving whenever its reduced cost had the wrong sign for its label. Its
first entries were artificials pinned to `[0, 0]` and `[0, 0]` equation slacks, with
`|d_j|` up to 44. A fixed column's step is zero, but with degenerate basics the ratio
test makes it basic, `y` changes, and the vertex the dual certified prices as
non-optimal on columns that can move. Recovering took 22,053 pivots to the same
objective. HiGHS gives such a column `nonbasicMove = 0` and never prices it.

Fix: `DISCOPT_LP_PRIMAL_SKIP_FIXED`, default ON, `=0` restores the old pricing. Counter:
`PrimalFixedNotPriced`. Regression test: `warm_primal_does_not_price_fixed_columns`, 1
pivot before and 0 after. Rust level on neos-799711:
- presolved route: cleanup 22,053 -> 0 pivots, 66.8 -> 29.7 s;
- unpresolved route: dual iterations 42,613 -> 32,625.

**Why it stayed uncertified.** Over the FBBT box, 21 open zero-cost columns carry
reduced costs about 1e-16 on their open side. The LP has zero-cost recession directions,
so every optimal dual has those reduced costs exactly zero. No sign-safe margin is
possible, which explains why a float shift with a margin cascades (21 -> 493 columns in
16 rounds without converging). The exact correction (`exact_ns_bound`) is the right
tool, but it stopped at 259 columns against `EXACT_MAX_COLUMNS = 256`. That cap dates
from the dense elimination. Since P2.5 the elimination is bounded by its work counters.

With the cap at 512 the correction converges: 48 rounds, bound 1.7e-6 below the
objective (threshold 0.011). It took 5.65 s. Most of that was recomputing every open
column's exact reduced cost each round, re-testing all 18k for the open side, and
building a `Fraction` for each zero of the dense block. Each round changes `y` on its
pivot rows only, so all three are now incremental. The bound is bit-identical and the
time is 1.07 s, 0.27 s of it the float QR. The cap is now 1024. Regression test:
`test_exact_dual_correction_past_256_columns` (300 recession blocks), which fails at 256.

**50-LP panel** (Python route, `DISCOPT_LP_ENGINE=rust`, interleaved, skip-fixed ON vs
OFF, both arms with the new correction):
- cert-clean: every objective agrees, and no status or certificate regresses;
- certified 50 vs 49. neos-799711 is `optimal` ON and `feasible` OFF: after the old
  1,663-pivot hand-off the primal's `y` is not one the correction fixes within its limits;
- the flag fired on 10 instances;
- engine 155.1 vs 154.9 s in total, geometric mean ON/OFF 0.942 over the 23 instances
  above 0.5 s. supportcase25 0.72 -> 0.21 s, trento1 6.1 -> 5.6 s, dano3_5 28.2 ->
  26.1 s, neos-738098 5.4 -> 6.8 s (one run each).

**74-instance MINLP panel** (`issue2115_graduation_panel.py --flag
DISCOPT_LP_PRIMAL_SKIP_FIXED`, 30 s per instance, interleaved):
- cert-clean: 748 executed checks, 0 violations; certified 56 vs 56;
- the flag fired on 63 instances;
- nodes 7,792 vs 7,766 in total, wall 699.5 vs 693.7 s;
- bounds tighter on 4 time-limited instances (contvar, hda, nvs05, tspn10), looser on
  one (tspn12, also time-limited at 30 s on both arms).

Both bars pass, and the change is a faithful port of HiGHS's `nonbasicMove = 0`
rule, so the flag graduates default ON.

**Test pins the change moved.** Each now pins the decided outcome against a
certificate instead of the old non-decision:
- `full_basis_on_slackless_equality_rows_p1_0`: the P1.0 deficient basis no longer
  arises on any `build_stall_lp(k, e)` for k in 3..9, e in 0..12. Phase 2 used to price
  the `[0, 0]` artificials back into the basis. The test forces legacy pricing (a
  test-only thread-local override) to keep pinning the expel pass, and pins that the
  default emits a full real basis without it.
- `cut_augmented_numerical_is_decided_by_the_logical_basis_dual_2163`: the cold primal
  and the scaled retries now decide both fixtures before the logical-basis dual is
  reached. Each decision must be certified by the NS bound from its own dual. It agrees
  with HiGHS to 1e-6 relative, not 1e-7: our 22.3681628005 has NS bound 22.3681627973,
  and HiGHS's 22.3681652852 is 2.5e-6 above that rigorous bound. The logical-basis dual
  stays pinned directly by `logical_basis_dual_certificates_hold_on_the_original_lp_2163`.
- `scaled_numerical_is_recovered_by_the_unscaled_retry_2163`: the infeasible fixture may
  be decided `Infeasible` only with a verified Farkas ray.
- `captured_cstr_bigm_node_lp_stays_undecided_2142`: the legacy route may now return
  `Optimal`, but only at HiGHS's objective (0.23970171885 vs 0.23970172015); never
  `Infeasible`.
- `presolve_repair_finds_a_completion_only_the_tolerance_admits`: an `Optimal` exact
  solve must be row-feasible at the verify tolerance (measured x = [848, 848/78000]).

### 8.23 LP presolve panel re-run after 8.22 (2026-12-03)

Same panel as 8.21: 50 MIPLIB LP relaxations, Python route, `DISCOPT_LP_ENGINE=rust`,
`DISCOPT_LP_PRESOLVE` ON/OFF interleaved, 300 s, commit 104cec2.
- Taken on 21 instances, and the cleanup took 0 pivots on all 21 (neos-799711: 22,082
  before 8.22).
- Engine time 146.5 s ON vs 155.2 s OFF, geometric mean ON/OFF 0.971 over 24 instances
  above 0.5 s. neos-799711 27.9 vs 37.8 s (25,761 vs 44,756 dual pivots). mzzv11 is still
  slower ON (6.1 vs 3.2 s, reduced-form pivot variance).
- Objectives agree on all 50. Certified 49 ON vs 50 OFF: neos-799711 is `feasible` ON
  and `optimal` OFF. That fails bar 1, so the flag stays OFF.

**Why neos-799711 loses its certificate.** The postsolved dual is a different optimal
vertex: `y` differs from the unpresolved one on 290 of 59,218 rows. Over the FBBT box it
has 47 wrong-signed reduced costs, all round-off (at most 4e-15), against 21. The exact
correction (8.22) makes those exactly zero, which disturbs the next column along each
zero-cost recession chain, so the set grows by a few columns per round. Traced with no
limits:

| dual | rounds | columns | time | bound |
|---|---|---|---|---|
| unpresolved | 48 | 314 | 1.2 s | -11228065.153798556 |
| postsolved | 160 | 1,945 | 90.6 s | -11228065.153826997 |

Both bounds are within the 0.011 threshold. At the shipped limits (64 rounds, 1,024
columns) the postsolved correction stops at 1,028 columns, and at 4,096 columns it runs
out of rounds with 11 columns still wrong.

Raising the limits would certify it at 90 s, which is not a fix. The cascade is the
defect: each round closes one link of every chain. Next: make the correction close a
whole chain per elimination (take the open zero-cost columns reachable from the wrong
set through shared rows into `S` up front), measured on both duals.

### 8.24 Exact dual correction without the cascade (2026-12-03)

8.23 found the exact correction re-solving every column it had already zeroed, each
round. Zeroing a wrong column moves `y` on its pivot row, which disturbs the next column
of its zero-cost recession chain; the next round then solved the new column together
with the whole held set, so a round cost grew with the chain.

Entry experiment, rejected first: take, up front, every near-zero open column reachable
from the wrong set through shared rows. Almost every open column is near zero (17,977 of
18,061 on neos-799711; they are basic), so the closure is 735 columns on the unpresolved
dual and 6,873 on the postsolved one, far more than the correction needs.

What works: each round solves only its new wrong columns, through rows that no other held
column touches, so the held columns stay exactly zero without being re-solved. When a wrong
column has no such row, the held columns on its rows join the system, ring by ring. The
round cap was 64; rounds now cost about their own system and their number follows the
chain length, so the cap is 512, and the float pivot choice gets its own work count
(`EXACT_MAX_QR_WORK`, rows x cols^2 summed, 1e10, ~3 s). Validity is unchanged: the bound
is still summed exactly from the corrected `y`.

| neos-799711 dual | before: rounds / largest system / time | after |
|---|---|---|
| unpresolved | 48 / 314 / 1.2 s | 48 / 131 / 0.44 s |
| postsolved | 160 / 1,945 / 90.6 s (uncertified at the limits) | 160 / 404 / 0.78 s |

Bounds: -11228065.153798528 (was ...556) and -11228065.153827868, both within the
0.011 threshold. Regression test `test_exact_dual_correction_follows_a_long_recession_chain`
(a 200-link chain): fails on the old code at the round cap, and with only the cap raised
on its system size (200 columns, where the new code needs at most 4).

LP presolve panel (8.21 setup, both arms with this correction): certified 50 vs 50,
objectives equal on 50; neos-799711 `optimal` ON (28.4 s engine) and OFF (40.5 s). Engine
144.0 vs 152.2 s in total, geomean 1.008 over 23 instances above 0.5 s; mzzv11 6.2 vs
2.6 s and piperout-d27 4.1 vs 3.4 s slower, neos-738098, neos-1067731 and mzzv42z faster.
The OFF arm's statuses and certificates match the 8.23 run on all 50.

### 8.25 The mzzv11 and piperout-d27 slowdowns under LP presolve (2026-12-03)

8.24's panel had two instances slower with `DISCOPT_LP_PRESOLVE`: mzzv11 6.2 vs 2.6 s and
piperout-d27 4.1 vs 3.4 s.

**mzzv11 is order variance, not presolve.** On the captured binding input, both arms
replay deterministically (9,349 vs 15,665 dual pivots). The same LP in the MPS form of
`lp_presolve_pyform` gives the opposite ordering (13,379 unpresolved, 10,625 presolved).
Over 10 random row and column orders of the captured LP (seed 0 = the original order):

| arm | pivots median (min..max) | time median, geomean, sd |
|---|---|---|
| OFF | 13,827 (9,349..35,179) | 6.61 s, 7.04 s, 5.11 s |
| ON | 11,759 (8,312..16,281) | 5.55 s, 5.34 s, 1.38 s |

ON takes fewer pivots on 7 of 10 orders. The original order is OFF's best of the 10, so
the panel's 2.4x is that draw. Presolve also narrows the spread.

**piperout-d27 was presolve overhead.** Over 8 orders ON takes 6-8% fewer pivots on
every one, but presolve itself took 0.37 s of a ~3.4 s solve. Each of its 4 passes cost
~0.1 s while passes 3 and 4 found 6 substitutions and nothing. Counted per pass:
`implied_free` scanned 2.4M rows and 133M row entries looking up the candidate's
coefficient, because a column is proposed by every equation row it is in and was
re-tested each time. Its answer does not depend on the proposing row and changes only
with a reduction (every reduction records an op), so it is now cached per column keyed by
`ops.len()`. Bound-neutral: the presolved LP, stats, op stack and offset are
bit-identical (checksums on piperout-d27, mzzv11, neos-799711, fiball, bod; unit test
`implied_free_cache_leaves_presolve_identical` over 600 random LPs, cache bypassed vs
on). Presolve time: piperout-d27 0.374 -> 0.114 s, bod 0.486 -> 0.209 s, fiball 0.042 ->
0.031 s.

Panel after the change (8.21 setup): certified 50 vs 50, objectives equal, no dual pivot
count changed on any instance in either arm against the 8.24 run. Engine 138.5 s ON vs
146.9 s OFF; geomean 1.0 over 21 instances above 0.5 s. piperout-d27 3.06 vs 3.52 s,
neos-799711 27.2 vs 36.8 s, mzzv11 6.2 vs 3.2 s (its original-order draw, above).

### 8.26 `DISCOPT_LP_PRESOLVE` graduated to default ON (2026-12-03)

On the 8.25 panel (cert-clean, engine 138.5 vs 146.9 s, no slowdown attributable to
presolve) the flag graduates under bar 2's clause for a faithful reference-solver
component: HiGHS presolves by default, and these are its rules with dual postsolve. `=0`
solves the given LP directly; the legacy path is intact. Only the pure-LP route reaches
it (`solve_lp(cold_dual=True)` from `solver._solve_lp_simplex`, no start basis); the
MILP, MINLP, OBBT and engine-wrapper callers of the binding never set `cold_dual`, so
the LP-relaxation panel is the population it changes.

Re-run on the merge with main plus the 8.29 fix (`836597c`, same 50 LPs, ON/OFF
interleaved, 300 s): taken on 21, certified 50 vs 50, objectives agree on all 50, no
crash; engine 122.4 vs 132.2 s, geometric mean ON/OFF 0.98 over 19 instances above
0.5 s.

### 8.27 Side effects found by the full suite after 8.26 (2026-12-04)

The non-slow suite after the graduation had 7 failures. Three are environment only
(`sympy` is not installed here; CI installs it). The other four come from flags
graduated earlier in this work, not from presolve.

**A certification regression, fixed.** `test_badly_scaled_relaxation_lp_is_certified`
(feral LU) ended `feasible`, NS bound 1.2e-4 below an objective of 3e-9, after
`DISCOPT_LP_PRIMAL_SKIP_FIXED` graduated. The cold solve breaks down and the
equilibrated retry runs in both arms. With the flag on, the equilibrated solve ends at
a basis whose mapped dual (`y = R y'`) has a reduced cost of -1.8e-8 on a column at 0
with an FBBT side of 5,943: 1.09e-4 of the 1.21e-4 gap. The basis itself is optimal: a
fresh sparse LU of it with refinement certifies at gap 1e-12. The error is the scaled
solve's tolerance carried back through the factors, so the fix is HiGHS's unscaled
clean-up: after an optimal equilibrated solve, `RustEngine` re-solves the original LP
warm from that basis (1 pivot here; 1-2 on all three arms measured) and returns it if
optimal, else the mapped answer as before. `solve_lp_std` re-verifies either.

Falsified on the way, recorded so it is not retried: extending the exact dual
correction to zero finite-sided columns whose loss at `x` is large does not fix this
case. Zeroing column 220's reduced cost moved the same 1.09e-4 to column 35 through
their shared row, and the chain ended on column 232, basic at 5.9e6 inside its box and
linearly dependent on the zeroed set, where no zero-reduced-cost correction can remove
it. A sign-feasible dual needs a re-solve, not a linear correction.

**Test premises moved by graduated engine changes, re-pinned with measurements.**
- `test_2354_presolve_repair[repair]`: with `DISCOPT_LP_PERTURB_PRIMAL_CLEANUP` on, the
  reduced search's point passes the original-row check and no repair runs (counters
  0/0; 1/1 with it off). The repair arm pins it off, like the two MILP flags it already
  pins.
- `test_issue362...legacy_baseline`: with skip-fixed on, the engine's own warm solve
  decides the vendored node LP (safe bound 5.470728084009 vs LP optimum
  5.470728084011, flag 0). The legacy test pins `DISCOPT_LP_PRIMAL_SKIP_FIXED=0`; a new
  test holds the default to a sound, decided bound.
- `test_2142` pin: skip-fixed decides 8 of the 12 cstr big-M node LPs (was 3), each
  optimal at HiGHS's objective on an audited point with a full row dual. The strict
  xfail bar (10 of 12) still fails, so it stays.

### 8.28 MILP search strength: entry measurement at `cc4c2e5` (2026-12-04)

The §8.3 population (same 120 names, `sel_stem` order), discopt at `cc4c2e5` (Rust
engine) against highspy **1.16.1** (`threads=1`, `mip_rel_gap=1e-4`), 20 s, two solves in
parallel, arm order alternating. 111 rows readable by both. **0 violations** over 112
checked discopt solves. Certified **17 vs 32**; no incumbent 23 vs 13; total wall 2022 vs
1808 s; no discopt solve past 25 s. HiGHS 1.16.1 certifies 32 where 1.15.1 certified 26,
so the target moved. Only-discopt: disctom, decomp2. Only-HiGHS: 17.

**Root bound, one node each** (discopt `max_nodes=1`, HiGHS `mip_max_nodes=1`, 60 s),
gap to the optimum. Equal on 8 of the 17 (swath1, neos18, aflow30a, rlp1, pigeon-08,
oglio, neos-960392; mkc1 ours better): those are tree or primal rows. HiGHS stronger on
9. Splitting those with HiGHS's LP relaxation and its root with presolve off, then
tracing our own root cut loop's LP per round:

| row | LP | HiGHS root, presolve off | HiGHS root | ours, end of root cut loop (rounds) |
|---|---|---|---|---|
| drayage-25-32 | 0.644 | 0.032 | 0.0007 | 0.049 (24) |
| neos-932721 | 0.954 | 0 | 0 | 0.732 (6) |
| neos-555001 | 0.248 | 0 | 0 | 0.043 (15) |
| drayage-25-27 | 0.738 | 0.015 | 0.007 | 0.106 (19) |
| piperout-d27 | 0.128 | 0 | 0 | 0.074 (3) |
| neos-595904 | 0.092 | 0.002 | 0.001 | 0.051 (34) |
| nursesched-sprint02 | 0.062 | 0 | 0 | 0.017 (5) |
| mik-250-20-75-4 | 0.179 | 0.028 | 0.022 | 0.029 (28) |
| nu25-pr12 | 0.021 | 0.003 | 0.002 | 0.0035 (42) |

What this says:
- **Presolve is not the gap.** HiGHS with presolve off closes nearly all of each row.
- ~~**The root cut loop is the gap on 7 rows.** neos-555001: the LP reaches 1,158,619 by
  round 3 and does not move again for 11 rounds while 300+ more cuts are appended, so
  the cuts appended are not cutting the point.~~ **Retracted in §8.29**: the cuts do cut
  the point, and neos-555001's gap is integral-row side rounding, not the cut loop.
- **Not every HiGHS root close is cuts.** neos-932721: HiGHS's cuts take the bound to
  36,259 (of 52,030); a sub-MIP (`L`) then finds the optimum and the bound meets it.
- **The per-round NS bound abstains on most cut rounds** (neos-555001 14/15, nu25-pr12
  42/42; the cut rows' open slack columns). The round bound uses bare
  `ns_safe_bound_csc`, without the node ladder (`node_ns_bound`: repair, projection,
  FBBT box). In a full solve the root node certifies the cut LP through that ladder, so
  this costs only when a deadline stops the solve before the root node. (**Incomplete,
  §8.29**: on the HiGHS-design search route a round bound that *was* seeded is dropped
  too.)

### 8.29 Corrections to 8.28 (2026-12-04)

A second look at 8.28's root-gap rows (per-round traces of our root loop, and HiGHS
1.15.1 built from source with prints in `HighsMipSolverData`, `presolve=off`,
`mip_max_nodes=1`) falsified two of its conclusions.

**neos-555001 is not a cut-loop stall.** Every cut our root loop appended was violated at
the LP point it was separated from (efficacy 2e-3 to 0.8, 14 rounds, 16 to 73 cuts each),
and every later LP satisfied every earlier cut row (worst slack -3e-13). The LP value stays
at 1,158,619.2 from round 3 because it moves along a degenerate face (fractional integers
400 -> 679). HiGHS's first root LP, with 0 cuts and 0 column-bound changes, is 962,625,
against the plain LP relaxation 910,619.2. Its root LP differs from the model in 107 row
lower bounds and nothing else (`7.6485 -> 8`, `3.53 -> 4`, ...): `runSetup`
(`HighsMipSolverData.cpp:964-971`) rounds each side of a row whose columns are all integer
with integral coefficients, `ceil(lower - feastol)` / `floor(upper + feastol)`, with
presolve off too. discopt applies that rounding only to the separators' view
(`lp/highs_cutgen/bridge.rs:253-262`), never to the LP. Both cut loops add the same
248,000 (ours 910,619.2 -> 1,158,619.2; HiGHS 962,625 -> 1,210,625); the missing 52,000
is the rounding. Reproduced: the model with those 107 sides rounded (matrix and costs
identical, every side tightened inward) solves `optimal` at 1,210,625 in 1 node and 2.2 s
at 20 s, against `feasible`, bound 1,158,619.2, 220 nodes, 20.5 s on the original. Over
the 112 readable population models, 2 have such a row with a fractional side
(neos-555001, neos-738098; 6 with gcd scaling), so the expected population gain is about
one certificate. It is a follow-up (faithful port of a HiGHS default, bound-changing, §5).

**How our top-level root loop ends on the 9 rows** (root-only runs):

| row | exit | round |
|---|---|---|
| drayage-25-32, drayage-25-27 | 1,500 total-cut cap | 24, 19 |
| neos-932721, nursesched-sprint02, piperout-d27, neos-595904 | root-cut time budget | 6, 5, 3, 32 |
| mik-250-20-75-4, nu25-pr12, neos-555001 | HiGHS stall rule | 27, 41, 14 |

The budget is `0.5 * min(0.5 * remaining, 10 s)`, at most 5 s whatever the time limit
(`solver.py`, `_SIMPLEX_MILP_BUDGET_CAP_S`). neos-932721 was still climbing when stopped
(2534 -> 3573 -> 13,944 over its last rounds); HiGHS 1.15.1 with presolve off spends 4-24 s
at its own root on these rows. So 8.28's "the root cut loop is the gap on 7 rows" is
retracted: on 6 rows the loop is cut short by its own budget or cap, which is a
measurement to make (lift each, panel against base) before any change. Caveat: those
HiGHS traces are 1.15.1, 8.28's table is 1.16.1; on drayage-25-27 the two disagree
(1.15.1 presolve off ends its root at 81,441, which does not match 8.28's 0.015), so that
row of 8.28's table is unconfirmed.

**A proved root bound is dropped on the HiGHS-design search route** (defect, fixed in
`29702ed`). On neos-3703351-marne at 20 s the root loop seeds the tree's root
bound with 317,056.2104 (its NS bound, 3 rounds, 0.68 s), and the solve returns no bound.
The search takes its root bound from the root node's own LP, which is `-inf` when that
LP hits the deadline, and the result never consults the seeded floor. The fix hands the
search `max(root node bound, tree global lower bound)`; the regression test
`a_seeded_root_bound_survives_an_untrusted_root_evaluation` fails without it (bound
`-inf`) and passes with it.

Panel (merged head with the fix vs the same head with it removed, 120 rows, 20 s, two
solves in parallel, arm order alternating, each solve checked against the md5 of its
build): 0 soundness problems on either arm (no bound past `.solu`, no false certificate,
no incumbent violation), 17 vs 17 certified, 8 rows unreadable by the MPS reader on both.
32 rows' bounds differ between arms, but the same build against itself on those 32 rows
moves 15 of them (up to 9.2 % relative), and a repeat of the 10 rows that held still
under that noise run reverses or erases every move but one (piperout-d27 8,074 / 8,024
became 8,024 / 8,074). The one that reproduces is marne: no bound before (3 of 3 runs),
317,056.2103854 after (2 of 2), optimum 317,056.210386. The fix changes no other row
beyond run-to-run spread.

**The per-round NS ladder is not worth building now.** Of the 8 population rows with no
bound at 20 s, 7 never finish their first root LP (`IterLimit` at 17-19 s: mzzv11,
dano3_5, tbfp-network, neos-799711, 30_70_45_095_98, mzzv42z, neos-3216931-puriri), so
no round bound exists to certify; the eighth is marne, the dropped seed above.

### 8.30 The MINLP root LP's cold primal, and a retired cold-dual route (2026-12-04)

PR #2425's CI timed out in `test_row_filter_loose_bound`'s `DISCOPT_RELAX_ROW_FILTER=0`
arm (162 s locally; 30 s on main). `DISCOPT_LP_PRIMAL_SKIP_FIXED` (8.22) makes that arm's
first certified bound on hda's root usable (-1,875,149.7 against -219,529,105 on main), so
the separation loop runs 7 rounds and 14 LPs instead of 1 round and 2. The default path
is not slower (24.9 s against 30 s on main, same bound).

Each LP is the cost, and it is the same on main: `solve_lp_warm_std`'s cold solve runs
the primal from scratch on a 3,076 x 1,147 relaxation with entries 2e-16..6.3e10, 50k-178k
phase-1 pivots and 6-26 s per LP, and 12 of the 14 end undecided. HiGHS (presolve off)
solves the caller-equilibrated form in 1,348 iterations and 0.03 s; the pure-LP route's
equilibrated cold dual (8.19) solves the unscaled form in 1,379 pivots and 0.08 s.

**Built and retired: `DISCOPT_LP_WARM_STD_COLD_DUAL`.** It sent those cold solves through
the cold dual (then an unscaled warm clean-up, as in 8.27). hda's root: 162 -> 1.04 s with
the filter off, 24.9 -> 1.04 s by default. The certified root bound became 0.1 looser
(-7062.846 -> -7062.946; optimum -5964.534). The loss is one column, nonbasic at its lower
bound with reduced cost -1.1e-11 (wrong-signed noise against coefficients to 6.3e10) and
an implied upper side of 9.0e9: 0.0995 of the 0.0997. Neither a re-solve from that basis at
tolerance 1e-12 (6 pivots, objective now exact, bound unchanged), nor the #2115 exact
projection (-7062.957), nor the #1953 exact correction (abstains, 4 open columns) recovered
it; extending the correction to finite-sided columns was falsified in 8.27.

Panel (`flag_onoff_corpus_panel.py`, 74 vendored `.nl`, 20 s, interleaved, 2 in parallel):
fired on 39 instances (cold-dual calls counted per solve); 0 problems over 132 incumbent
checks; certified 57 = 57; total wall 450.9 vs 451.0 s. Two further interleaved reps of the
moved rows reproduced every move: looser on nvs05 (5.089 -> 4.031), tspn10, bchoco07/08 and
ex14_1_9, tighter on tspn08 (258.4 -> 264.8). Bar 1 forbids a looser bound, and bar 2 found
nothing to trade for it, so the flag and its code were deleted (audit row kept as
**removed**). The test's opt-out arms now run `separate=False`: an opt-out must not break
the root LP's certified bound, which is what they assert (25.3 s here).

**Open gap.** A cold route for the MINLP relaxation's LPs that is as fast as the cold dual
and certifies bounds as tight as today's. The bound is the obstacle, not the vertex: the
cold dual reaches the optimum, but at a vertex whose duals carry noise that NS multiplies by
implied boxes of 1e9 and more.

### 8.31 The open gap of 8.30: a cold dual plus a local dual repair, graduated (2026-12-04, #2427)

**Reframe.** 8.30's "hda root -7062.846 by default" does not come from the first root LP.
Traced through `MilpRelaxationModel.solve`: on that LP the cold primal and the equilibrated
retry both end without an answer (6.7 s, 17.5 s), and `solve_milp`'s fallback certifies
-6.0e8. The -7062.8463598416 comes from the next cut round, warm-started from that
fallback's basis. The retired cold dual stops at a vertex 2e-4 worse in objective
(-7062.846159 against -7062.846360): the reduced cost -1.1e-11 on the 9e9-wide column is
real at that basis (refining `B'y = c_B` in extended precision leaves it unchanged; the
basis condition is ~1e21), inside the pricing tolerance, and the next round keeps that
vertex.

**Falsified on the way.** A re-solve from the cold dual's basis at pricing tolerance
1e-15 reaches the optimum (-7062.846359, 8 pivots) but certifies -7062.846416: the loss
moves to a slack whose dual is 3.6e-14 against a 1.6e9 box, and zeroing it moves the loss
to the next wide column in its row. Column scaling by the implied width does not change
the warm solve's pricing (the warm CSC path equilibrates).

**`_ns_dual_repair`.** The NS bound is valid for any multiplier, so it can be maximized
locally: a small LP over the rows linked to near-zero reduced costs (below 1e-6) through
columns wider than 1e6, solved on the in-house simplex, with every candidate re-checked by
`_safe_lp_lower_bound`. On hda's root LP: -7062.945890 -> -7062.8463597884 (38+43 rows,
0.02-0.06 s), 5.3e-8 tighter than today's bound.

**`DISCOPT_LP_COLD_DUAL_REPAIR`, and three panels.** All three: 74 vendored `.nl`, 20 s,
ON/OFF interleaved, 2 in parallel.

| Version | Problems | Certified | Wall off/on (s) | Looser bounds |
|---|---|---|---|---|
| cold dual on every cold solve, repair on every solve with a gap | 0 | 57 = 57 | 459.5 / 460.9 | nvs05 5.089 -> 4.031, tspn10, ex14_1_9 (as in 8.30) |
| primal capped at 2,000 pivots, then the cold dual; repair above 1e-6 | 0 | 57 = 57 | 453.2 / 455.6 | hda -6995.665 -> -7035.540, nvs05 5.089 -> 4.319 |
| cap only the cold primal; repair only the cold dual's lineage | 0 | 57 = 57 | 456.3 / 457.0 | none |

8.30's nvs05 reading was wrong. Per LP the flag is tighter there (its 436-row root LP
certifies 0.68266 against -0.358 by default). The loss was speed: at a fixed node budget
(`max_nodes`, `deterministic=True`) the first version was 25% slower, since the cold dual
replaced cold solves the primal finishes in 0.02 s and took 36 quick `numerical` exits from
the existing equilibrated retry. The second version's hda loss came from capping the #928
deadline route (the dual from the slack basis), whose diversion then failed. The third
version leaves both routes alone: nvs05 at 60 nodes is bit-identical, 22.3 vs 21.9 s.

**What the clean panel proves: little.** A probe counting diversions and repairs per
instance (same 74, 20 s) found 0 of each. Every `Model.solve` passes a deadline (default
3,600 s), so its cold LPs take the #928 dual start and never reach the capped primal. The
flag changes deadline-free calls only: direct `MccormickLPRelaxer.solve_at_node` and
root-LP calls, which include the claim-baseline gate (passes, `MAX_UNREPRODUCED_ROOT_LP`
unchanged) and tests such as `test_row_filter_loose_bound`. hda's root there: 25.8 s /
-7062.8463598416 -> 2.6 s / -7062.8463597884.

**Graduated default ON by owner decision (2026-12-04).** It is cert-clean and neutral on
full solves, and it fixes the one class it touches. Neither bar-2 reason for graduating a
neutral flag (a reference-solver component, a prerequisite) applies, so this is recorded
as an owner exception. `=0` restores the previous route.

### 8.32 Integral-row side rounding in the root LP, graduated (2026-12-04)

8.29 found that neos-555001's root gap is HiGHS's integral-row side rounding
(`runSetup`, `HighsMipSolverData.cpp:964-971`), which discopt applied to the separators'
view only. `DISCOPT_MILP_ROW_SIDE_ROUND` (`round_integral_row_sides`, called from
`root_box`) applies it to the model every search solves: a row whose columns are all
integer with integral coefficients (fractionality <= 1e-9) gets `ceil(lower - feastol)` /
`floor(upper + feastol)`. In the driver's standard form that is a tightening of the row's
slack box. Two departures from HiGHS, both stricter: a side only moves inward (a lower side
of `3 + 5e-7` stays, HiGHS relaxes it to 3), and the new slack bound is nudged until the
side it implies is no tighter than the integer. Equality rows, rows with several slacks and
#2223 relaxable rows are left alone.

**Firing.** With `DISCOPT_PROFILE=1`, 5 s per model: it rounds at least one side on 66 of
the 112 readable population models, not only the 2 whose input rows have a fractional side
(8.29). The rest are presolved models and sub-MIPs, which HiGHS also rounds, since it runs
`runSetup` on the presolved model of every MIP solver.

**Panel** (the 8.3 population, 120 rows, 112 readable, 20 s, ON/OFF interleaved, 2 in
parallel, Rust engine): 0 problems over 224 checked solves.

| | certified | total wall (s) | no incumbent |
|---|---|---|---|
| OFF | 17 | 2074.3 | 22 |
| ON | 19 | 2043.4 | 22 |

- Gained: neos-555001 (1 node, 2.5 s, at the optimum 1,210,625; OFF stops at 1,158,619.2
  after ~210 nodes) and nu25-pr12 (57 nodes, ~13.8 s). Both reproduce 3/3. None lost.
- The 17 rows both arms certify are unchanged: 194 = 194 nodes, 105.0 = 105.0 s.
- Time-limited bounds, repeated twice more where the panel moved them: prod1 better 3/3
  (-61 vs -63), supportcase17 looser 3/3 (227-252 vs 290; optimum 1,330). piperout-03,
  neos18 and blp-ic98 were noise (equal or swapping on repeats).
- supportcase17 is a search-path effect, not a weaker relaxation: the root bound is equal
  (3.0), and at a fixed 1,000 nodes ON is 63 vs OFF 62 (sub-MIPs off: 87 vs 36). The
  20 s loss comes with a different incumbent sequence and node mix.

**Graduated default ON** (cert-clean, +2 certified, a faithful HiGHS default; §5 bar 2).
`=0` restores the previous root. neos-738098, the other population model with a
fractional integral side, is unchanged: it times out in both arms with the same bound
(-1,099, 2 nodes).

### 8.33 The root cut loop's limits: time binds, the cut cap does not (2026-12-04)

8.29 found six population rows whose top-level root loop ends on a limit, not on the
stall rule: drayage-25-32 and drayage-25-27 on the 1,500-cut total cap, neos-932721,
nursesched-sprint02, piperout-d27 and neos-595904 on the root-cut time budget,
`root_cut_time_s = 0.5 * min(0.5 * remaining, 10 s)` (`_milp_root_cut_budget`,
`_SIMPLEX_MILP_BUDGET_CAP_S`), at most 5 s whatever the time limit. Measured here by
patching `_milp_root_cut_budget` in the solve's process (no solver change), at `317075b`
(row-side rounding on), 20 s, arms interleaved, Rust engine.

**Entry, the six rows** (base / T: 12 s root / C: 6,000-cut cap / TC: both):

| row | base | T | C | TC |
|---|---|---|---|---|
| neos-932721 | bound 25,369 | **certified 52,030, 14.6 s** | = base | = T |
| nursesched-sprint02 | 57 | 58 | 57 | 58 |
| piperout-d27 | 8,074 | 8,092 | 8,074 | 8,092 |
| neos-595904 | 61,595 | 61,699 | 61,595 | 61,880 |
| drayage-25-27 | 97,001 | 97,001 | 95,415 | 99,876 |
| drayage-25-32 | 88,256 | = | = | = |

The cap is not the lever: lifting it alone does nothing on the two rows that reach it.

**Population, base vs R** (R: the root loop gets the whole engine slice,
`root_cut_time_s = max(0.5, engine_budget)`, i.e. 10 s at 20 s; 120 rows, 112 readable):
0 problems over 224 checked solves; certified 19 -> 21 (+neos-932721, +neos-960392), none
lost; total wall 2043.7 -> 2038.6 s; bound better on 22 uncertified rows, worse on 6;
incumbent lost on nsrand-ipx and neos6, gained on ns2071214 and neos-686190. Repeated twice
more on the movers: neos-932721 certifies 3/3 (~14 s); neos-960392 2/3, at the limit
(20.5-20.7 s); nursesched-sprint02 reaches the optimum's bound 58 3/3 and certifies 1/3;
nsrand-ipx loses its incumbent 2/3; the 19 rows both arms certify take 122.6 -> 133.9 s,
reproducibly on neos-913984 (11-12 -> 17.5-17.8 s) and decomp2 (9.1-9.5 -> 13 s).

**Two costs, each a defect a longer root exposes, not a trade-off of cutting harder:**

1. *neos6 loses its bound* (base: 83, the optimum, 2/3; R: none, 3/3). Under R the loop
   spends the whole slice, all 18 rounds abstain from the NS round bound
   (`RootRoundBoundAbstain` 18, `Seeded` 0), the root node's LP then stops at its iteration
   limit, and nothing is certified. Base stops at 4.8 s with 2 rounds seeded. This is
   8.28's per-round ladder gap (the round bound is bare `ns_safe_bound_csc`, without the
   node ladder), which 8.29 judged not worth building while only marne needed it.
2. *Rows that close at the root pay for the extra rounds.* neos-913984 closes at the root
   in both arms (search loop < 1 ms); its root loop takes 7.5 s (base) vs 13.2 s (R),
   decomp2 5.8 vs 9.0 s. The loop has no incumbent to close a gap against: the root RENS
   that supplies it runs after the loop, so the loop runs to its budget.

**Not changed.** R is cert-clean and net helpful, but both costs are fixable and would
also be paid by any longer root. Next, in order: certify the root rounds through the node
ladder (cost 1), then move the root heuristic ahead of the late rounds as HiGHS's
`evaluateRootNode` does (cost 2), then panel R again.

**Retracted (8.35):** cost 2's diagnosis above is wrong on both counts. HiGHS runs RENS
*after* its separation loop too (`HighsMipSolverData.cpp:2398`). And neos-913984 and
decomp2 do have an incumbent during the loop: feasibility jump finds the optimum before the
root, and the first round's certified bound already equals it. The loop ran on because it
has no closed-gap exit; HiGHS's has one.

### 8.34 Root rounds certified through the node ladder, graduated (2026-12-04)

The first cost of a longer root (8.33): a root separation round's bound is the bare NS
bound (`ns_safe_bound_csc`), which abstains when an open cut slack or surplus carries a
reduced cost that is rounding noise of the wrong sign; a tree node's bound goes through a
ladder (open-column repair, #2115 projection, the FBBT box, the incumbent cutoff,
`node_ns_bound`). The ladder now takes its inputs as `NsData`, so the node path calls it
unchanged and the root loop calls it where the bare bound abstains
(`DISCOPT_MILP_ROOT_ROUND_LADDER`, counter `RootRoundBoundLadder`).

**Entry.** neos6 under 8.33's longer root (R), 20 s: without the ladder 18 of 18 rounds
abstain and the solve ends with no bound; with it all 19 rounds certify (through the
open-column repair; the FBBT and projection steps never fired) and the bound is 83, the
optimum.

**Panel** (the 8.3 population, 120 rows, 112 readable, 20 s, three arms in rotating
order, 2 in parallel, at `e24bacc`, row-side rounding on):

| arm | certified | total wall (s) | no incumbent | no bound |
|---|---|---|---|---|
| base (ladder off) | 19 | 2041.8 | 22 | 7 |
| L (ladder on) | 19 | 2043.4 | 22 | 7 |
| RL (ladder on, root gets the whole engine slice) | 21 | 2048.3 | 23 | 7 |

0 problems over 336 checked solves. L vs base: no certificate gained or lost, the rows both
certify take 252 vs 253 nodes and 122.4 vs 123.2 s. Bounds on uncertified rows moved on 19
(6 better, 13 worse, nearly all by under 1 % of the gap). The ladder can only raise a root
floor, so those moves are path and timing: at a fixed 200 nodes on the four models where
it fires most (gen-ip054, neos-480878, neos-3046615-murg, pk1), bounds and node counts are
identical and the walls agree within run-to-run spread, twice each. A firing probe
(`DISCOPT_PROFILE=1`, 5 s) counts ladder-certified rounds on 55 of 112 models.

**Graduated default ON**: cert-clean, neutral at today's budget, and a stated
prerequisite of the longer root (§5 bar 2, reason b). `=0` restores the bare round bound.

**RL vs base**: +neos-932721, +neos-960392, none lost; neos6 keeps its bound (83). Cost 2
of 8.33 is untouched, as expected: neos6 and blp-ic98 end with no incumbent, and the rows
both arms certify take 122.4 -> 130.0 s. Next: cost 2, re-diagnosed in 8.35.

### 8.35 The root cut loop ends when the gap closes (2026-12-05)

8.33's cost 2 (rows that close at the root pay for every extra round) was misdiagnosed
there as a heuristic-ordering issue; see the retraction under 8.33. A temporary per-round
trace (reverted) on the two reproducible rows:

- neos-913984: round 0's LP is 1,000 and the incumbent (feasibility jump, pre-root) is
  1,000 at 0.47 s; the loop runs 5 more rounds, to 4.74 s.
- decomp2: closed at round 1 (-160 = -160, 0.33 s), still separating at 3.94 s.

HiGHS 1.16.1 on neos-913984: feasibility jump finds 1,000 at 0.7 s, the first root LP is
1,000, zero separation rounds, 1 node, 4.4 s. Its root loop calls `checkLimits()` (which
returns once the gap is within `mip_rel_gap`) at the head of every round
(`HighsMipSolverData.cpp:2172`), and `evaluateRootLp` prunes the root once its bound
passes `optimality_limit`. discopt's loop seeds a certified round bound every round
(`DISCOPT_MILP_ROOT_ROUND_BOUND`, 8.34's ladder) and never compares it with the incumbent.

`DISCOPT_MILP_ROOT_GAP_EXIT` (counter `RootGapExit`) ends the loop right after a round's
bound is seeded when `gap_closed(tm, opts)` holds: the tree's own criterion, on the
certified global bound, so the loop stops exactly when the tree would certify. It changes
no bound, only how many cuts the root appends after the gap has closed.

Entry, 20 s, exit off / on: neos-913984 11.0 -> 2.7 s, decomp2 7.1 -> 2.3 s, both
certified at the same optimum, 1 node each.

Population panel (`pop_panel_ge.py`, 120 rows, 112 readable, 20 s, 336 solves, max load
3.95 on 4 cores). Arms: base, G (exit on), RG (exit on, plus 8.33's longer root: the root
gets the whole engine slice).

| | base | G | RG |
|---|---|---|---|
| problems | 0 | 0 | 0 |
| certified | 19 | 19 | 21 |
| total wall (s) | 2057.7 | 2031.1 | 2035.5 |
| rows both certify with base: wall (s) | 129.5 | 103.2 | 108.4 |
| same rows: nodes | 253 | 239 | 253 |
| no incumbent | 25 | 24 | 25 |
| no bound | 7 | 7 | 7 |

G vs base: no certification gained or lost; acc-tight2 7.3 -> 1.1 s, disctom 5.5 -> 1.5 s,
neos-913984 12.0 -> 4.9 s, decomp2 9.8 -> 4.4 s, nexp-150-20-1-5 4.2 -> 2.8 s. Final bounds
on the uncertified rows: 15 better, 15 worse (search-path noise, as the exit changes the
cut set the tree starts from). Incumbent gained on neos6, none lost. Cert-clean and
helpful: **graduated default ON** (`=0` opts out).

RG vs base: +neos-932721, +neos-960392 certified, none lost; both-certified wall 129.5 ->
108.4 s, so the gap exit removes 8.33's cost 2 (122.4 -> 130.0 s there; here the longer
root is cheaper than base on those rows). Bounds 23 better / 12 worse. Incumbent lost on
nsrand-ipx, gained on ns2071214. Next: the longer root itself (8.36).

### 8.36 The longer root, kept for solves that have an incumbent (2026-12-05)

8.35's RG arm (the root may use the engine's whole slice instead of half) against G (the
gap exit alone): +neos-932721, +neos-960392 certified, none lost; uncertified bounds 25
better / 8 worse; both-certified wall 103.2 -> 108.4 s (all nu25-pr12). It lost the
incumbent on nsrand-ipx and neos6. Repeated twice each at 20 s: both losses reproduce
(RG ends with no feasible point, G finds one every run), while RG's bound on nsrand-ipx
is better (50149-50158 vs 50056-50058). The extra root time is taken from the primal
search on models that have no feasible point yet.

Hypothesis: give the root the whole slice only once an incumbent exists. Entry
experiment (a temporary per-round check, top-level solves only), 10 movers, 20 s:

| instance | G | RG | RG + half cap without incumbent |
|---|---|---|---|
| neos6 | incumbent | none | incumbent |
| neos-932721 | open | certified | certified |
| rococoB10-011000 bound | 11729 | 12303 | 12213 |
| nursesched-sprint-hidden09 bound | 239 | 302 | 298 |

neos-960392's RG certification did not repeat (noise in 8.35), and ns2071214's
incumbent gain needs the whole slice with no incumbent, so the cap gives it up.

Implementation: `MilpOptions::root_cut_noinc_time_s` (Rust; checked at the head of
each root round, top-level solves only, counter `RootNoIncumbentStop`), set by the
pure-MILP route under `DISCOPT_MILP_ROOT_FULL_SLICE` together with the whole-slice
`root_cut_time_s`. Firing probe, neos6 20 s: off 12 rounds, objective 114; on, one stop
for want of an incumbent, 21 rounds, objective 99.

Population panel (`pop_panel_fs.py`, 112 readable rows, 20 s, 224 solves, max load 4.71
on 4 cores), flag 0 vs 1:

| | off | on |
|---|---|---|
| problems | 0 | 0 |
| certified | 20 | 19 |
| total wall (s) | 2043.3 | 2041.7 |
| rows both certify: wall (s) / nodes | 110.3 / 253 | 111.6 / 253 |
| mean / median dual gap, 85 rows neither certifies | 0.2106 / 0.0689 | 0.2011 / 0.0667 |
| no incumbent | 24 | 25 |

Bounds on those 85 rows: 20 better, 13 worse. The gains are large and repeat in all
three runs (neos-932721 0.63 -> 0.10, nursesched-sprint-hidden09 0.29 -> 0.16,
rococoB10-011000 0.39 -> 0.36); the largest loss is prod1 0.089 -> 0.107. Primal gap
8 better / 9 worse. The certification (neos-960392, off only) and the incumbent (neos6,
on lost it) were repeated twice each on an idle machine: neos-960392 certified in
neither arm, and neos6 lost its incumbent once with the flag off and never with it on.
Both are run-to-run noise (neos-960392 had already flipped in 8.35's RG and this
section's entry). Cert-clean, helpful on the dual bound, not harmful: **graduated
default ON** (`=0` restores the half share throughout).

The 8.33 plan's root-loop work ends here: row sides (8.32), the round-bound ladder
(8.34), the gap exit (8.35) and the root budget (8.36). Next: the first root LP's speed
(7 rows with no bound at 20 s), then the tree's primal search.

### 8.37 The no-bound rows: pivot count is at parity, PRICE and the ratio test are not (2026-12-05)

Seven population rows end with no bound at 20 s (8.36 panel): mzzv11, dano3_5,
tbfp-network, neos-799711, 30_70_45_095_98, mzzv42z, neos-3216931-puriri. HiGHS (MIP,
1 thread, 20 s) has a bound on five of them; on mzzv11 and mzzv42z its presolve takes
the whole 20 s too.

**Retraction (same day).** A first comparison put our root at 1.5-2.7x HiGHS's dual
iterations. It compared our whole root (cut rounds included) with HiGHS's single LP.
On the same LP relaxation (pure-LP route, Rust engine, steepest edge) the counts are
at parity:

| LP relaxation | ours, pivots | HiGHS, iterations (DSE, no presolve) |
|---|---|---|
| neos-3216931-puriri | 13,688 | 11,105 |
| tbfp-network | 8,744 | 10,838 |
| 30_70_45_095_98 | 18,466 | 28,856 |

Inside the MILP the counts move by up to 2x with small changes to the LP (puriri's root:
28,978 with our presolve, 17,003 without, though it removes only 66 rows and 11
columns), within the spread such counts show; HiGHS's MIP root LP on puriri took 22,923
iterations after a presolve that removes 2,330 rows and 698 columns. Ruled out on the
way: the six HiGHS-configuration LP members (each knocked out, pivots unchanged),
sparsify (28,978 -> 27,414), scaling (puriri's matrix range is 3, tbfp's and 30_70's 1).

**Per-pivot cost** (puriri's LP, ours 6.79 s for 13,688 pivots, HiGHS 2.71 s for 11,105,
`highs_analysis_level=14`): PRICE 3.2x, the ratio test 2.8x, refactorization 4.3x per
LP, BTRAN 1.9x, CHUZR 1.6x; FTRAN is faster here (0.7x). On tbfp-network the ratio test
was 8.2 s of an 11.9 s dual loop.

Two causes, both against HiGHS 1.15.1:

- **PRICE switched to the column dots at 10 % density of ρ.** HiGHS's default
  (`RowSwitchColSwitch`, `HEkk::choosePriceTechnique`) prices row-wise up to 75 %, and
  its row-wise PRICE stops keeping the index of touched columns past 10 % of the columns
  and finishes dense (`priceByRowWithSwitch`, `kHyperPriceDensity`). Ported both rules.
- **The ratio test sorted every eligible candidate.** The bound-flipping walk visits 1.6
  breakpoints per pivot on tbfp-network out of 17,000 candidates (dano3_5: 1.03 of
  4,800), and the full sort was most of the ratio time. `bfrt_walk` now takes the
  breakpoints from a heap keyed by (ratio, position), which yields exactly the stable
  sort's prefix (`bfrt_walk_matches_the_full_sort`: 2,000 random candidate sets with
  forced ties and infinite gaps). A NaN ratio, on which the old sort could panic, now
  orders last.

Both changes keep the pivot path: every α entry gets the same terms in the same order,
and the walk sees the same breakpoints. Interleaved A/B on the LP relaxations, 2 runs
each, identical status, pivots and objective bits:

| LP | dual loop, before (s) | after (s) | ratio test, before -> after (s) |
|---|---|---|---|
| tbfp-network | 11.1 / 12.0 | 6.4 / 8.1 | 7.7 -> 3.5 |
| dano3_5 | 28.0 / 25.4 | 21.6 / 20.6 | 8.8 -> 4.7 |
| neos-3216931-puriri | 6.7 / 6.8 | 5.6 / 6.2 | 0.67 -> 0.47 |
| 30_70_45_095_98 | 12.7 / 13.0 | 12.9 / 11.9 | 1.4 -> 1.1 |

Bound-neutral panels, interleaved, base vs new build (each run asserts which build it
loaded):

- The 50 LP relaxations of 8.19, 120 s: status, dual pivots and objective bits identical
  on 50 of 50. Dual loop over the 17 LPs above 1 s: 124.1 -> 114.3 s, geomean 0.92 (one
  run each; tbfp-network 11.2 -> 6.7 s, dano3_5 25.8 -> 21.8 s).
- 30 MIPLIB population MILPs (the 19 certified rows plus 11 that branch),
  `deterministic=True`, 300 nodes: status, nodes, objective and bound bits and dual
  pivots identical on 29. The 30th, drayage-25-32, is not deterministic in the base build
  itself: three base runs gave the same bound and 299 nodes but different incumbents and
  63,502 / 128,938 / 121,887 dual pivots. Its bound was identical in every run of both
  builds. Filed as a separate defect.
- `cargo test -p discopt-core` 1,345 passed; `pytest -m smoke` 4,866 passed; adversarial
  19 passed.

Remaining per-pivot gap on puriri's LP, in order: refactorization (4.3x per LP), PRICE
and the ratio test (still ~2x on tbfp-network's dense rows), BTRAN 1.9x. Then presolve
strength (HiGHS removes 2,330 of puriri's 5,989 rows; ours 66).

### 8.38 Presolve probing edits the presolved problem (2026-12-05)

**Why.** HiGHS removes over twice as many rows as our MILP presolve on 11 of the 111
readable population rows (neos-3216931-puriri 2,330 vs 66, reblock420 10,403 vs 0,
neos-738098 12,096 vs 294). Turning HiGHS's rules off one at a time on those 11
(`presolve_rule_off`, presolve only) ranks them: probing keeps +25,878 rows and +13,698
columns, the aggregator +6,119 / +7,777, parallel rows/columns +378 / +2,085, dual-fixing
probing +594 / +600, sparsify +723 / +409; enumeration is net negative (-1,146 / -612).
Across all 111 rows our presolve already removes more rows in total (321,170 vs 196,313),
so the gap is concentrated, not general.

**What.** `DISCOPT_MILP_PRESOLVE_PROBING` (`milp_presolve.rs` `Work::probing`): once the
fast rules stall, HiGHS's presolve probing schedule (the existing
`Prober::presolve_probing` port, `extractCliques` first) runs on the alive rows, and
`finaliseProbing`'s edits are applied: bounds and fixings, the substitutions of
`applyConflictGraphSubstitutions` (probing's `substcol = offset + scale * staycol`, now
recorded in `Implications`, and the clique table's `x_s = x_r` / `1 - x_r`), clique
extensions, and the rows clique merging subsumed. One deviation: HiGHS deletes a row
whenever the table drops its clique, which is sound for HiGHS because its search keeps
the table. Ours rebuilds the table from the reduced rows, so a row goes only when another
alive clique row contains all its literals and its lower side is redundant. Not ported
yet: `liftingForProbing`, dual-fixing probing (not in the 1.15.1 source).

**Soundness.** `presolve_probing_preserves_the_optimum`: 4,000 random pure-binary clique
programs, optimum and postsolve feasibility by enumeration against the original, on 6
seeds; every reduction kind fires.

**Effect on the gap rows** (rows removed, off -> on, top-level presolve): puriri 66 ->
1,883, reblock420 0 -> 7,462, neos-738098 294 -> 2,835, mzzv42z 156 -> 1,080, mzzv11 753
-> 1,523, piperout-d27 4,211 -> 5,721; root bounds at one node piperout-03 72,918 ->
74,832, piperout-d27 7,197 -> 7,264. Cost: presolve 0.45 -> 4.2 s on nursesched-sprint02,
about 4 s on reblock420.

**Panel** (§8.3 population, Rust engine, 20 s, gap 1e-4, 3 in parallel, arm order
alternating, fresh process per solve; 112 readable rows):

| | off | on |
|---|---|---|
| problems (224 solves, certificates and bounds vs `=opt=`, incumbents re-checked) | 0 | 0 |
| certified | 19 | 20 (+piperout-03, +neos-932721, -app1-1) |
| incumbents | 87 | 89 (+piperout-03, +neos-595904) |
| bounds | 106 | 105 (-reblock420) |
| mean / median dual gap, 91 rows neither certifies | 0.2559 / 0.0764 | 0.2557 / 0.0747 |
| total wall | 2066.4 s | 2066.9 s |

Largest gap gains nursesched-sprint-hidden09 -0.175, reblock166 -0.065; the only loss
above 0.05 is reblock420, whose off-arm bound came from a root LP finishing just under the
deadline: rerun alone, neither arm has a bound (root LP 18.1 s off, 13.7 s on plus 4.1 s
of presolve). **Graduated default ON**: cert-clean, neutral to positive, a faithful port
of a component HiGHS runs by default (bar 2). `=0` opts out.

Next presolve rules, by the ranking above: the aggregator's remaining gap (neos-799711,
piperout, mzzv), parallel columns, `liftingForProbing`, then the small ones (zero-cost
singletons, column stuffing, dependent free columns).

### 8.39 Dual-fix probing graduates; dual-implied equations (2026-12-05)

**Dual-fix probing** (`DISCOPT_MILP_PRESOLVE_DUAL_FIX_PROBING`, HiGHS 1.16
`kPresolveRuleDualFixProbing`). It fires on real instances (mzzv42z: 4,244 dual fixings, 42
conclusions) but barely changes presolved size (mzzv42z 1,080 / 1,569 removed both arms;
puriri rows 1,883 -> 1,887). HiGHS agrees: on mzzv42z its own probing step deletes 471 rows
/ 1,302 columns with the rule and 472 / 1,233 without, so the +725 rows in the rule-off
ranking above is mostly downstream drift, not the rule. Panel (§8.3 population, as in 8.38,
112 readable rows, 224 solves): 0 problems; certified 19 -> 20; incumbents 89 = 89; bounds
better on 16, worse on 11; mean gap 0.4864 -> 0.4843 (gap here is
`|obj - bound| / max(|obj|, |bound|)`, 1 without both, over all 112 rows, so not comparable
with 8.38's figure); wall 2,097 -> 2,098 s. **Graduated default ON** (bar 2,
faithful-component clause). `=0` opts out.

**Where HiGHS still out-reduces us (neos-799711).** HiGHS presolve on our presolved problem
removes 3,069 more rows; switching off one rule at a time, almost all of it (2,930 rows)
goes with dominated columns, forcing columns or weakly dominated columns (they share
`detectDominatedCol`); the aggregator accounts for 25, parallel 62, probing 37. HiGHS's
dual constraints come from columns whose bounds are *implied* by the rows
(`isStrictlyImpliedForDual`); ours used only infinite bounds.

**Dual-implied equations** (`DISCOPT_MILP_PRESOLVE_DUAL_IMPLIED_EQ`, default OFF): (1) when
the fast rules stall, an inequality row whose dual sign is implied by one continuous
column's dual constraint (that column's bound infinite or implied by one row and declared
bounds) and the other rows' sign bounds becomes an equation, which feeds the doubleton and
aggregator rules; (2) `dominated_cols` takes dual constraints from implied-bound columns
too. Argument and taint rule in `Work::dual_implied_equations`'s doc. Brute-force test
(20,000 programs with one continuous column, exact optimum per integer point): ~490
conversions, dominated fixings ~1,160 -> ~1,700, seeds 77/1/2/3; loosening either test
fails it. neos-799711 root presolve (`examples/milp_presolve_size.rs`): 18,142 -> 17,058
rows, 15,709 -> 14,283 columns; HiGHS reaches 12,479 / 11,599. Still owed: its §5 panel,
and the dominated-column gap HiGHS keeps beyond this (forcing columns are not ported).


**Repeated presolve probing** (`DISCOPT_MILP_PRESOLVE_PROBING_REPEAT`, default OFF). HiGHS
on our presolved mzzv42z still removed 2,536 rows / 2,702 columns more, nearly all by
probing: HiGHS probes again (`HPresolve.cpp` 4311-4318) while the last `runProbing` call
shrank the problem by more than 1% or stopped on its deletion limit, with
`probingContingent`, `numProbed`, `numProbes[col]` (the score divisor) and
`probingNumDelCol` persisting between calls. Ported as `ProbingCarry`; we probed once.
Root presolve, off -> on (`examples/milp_presolve_size.rs`, timed under panel load):
mzzv42z 9,380x10,148 -> 8,003x9,122 (HiGHS on the original: 6,291x7,015; an earlier
"8,228x9,004" here was wrong and is retracted), mzzv11
7,977x8,225 -> 6,115x6,915, piperout-d27 11,817x8,525 -> 9,305x7,093; reblock420 and
neos-799711 unchanged. Presolve time 1.1-3x (mzzv42z 4.5 -> 14.6 s); the on arm hits the
20-pass cap on three of them. Brute-force test: 729 of 4,000 programs probed more than once,
optimum and postsolve checked. Still owed: its §5 panel.

**Root feasibility pump graduates** (`DISCOPT_MILP_FEASIBILITY_PUMP`, #2231, now default
ON). §5 panel over the population, 112 pairs at 20 s, `=0` vs `=1`: 0 problems; certified
19 -> 20 (neos-498623); incumbents 88 -> 89 (ns2071214 gains one, none lost); incumbent
values better on 9, worse on 5; bounds better 13 / worse 16, inside the run spread (the
dual-fix probing panel's was 16 / 11); mean gap 0.488 -> 0.484; total wall 2,112 -> 2,134 s.
Cert-clean, not harmful, and a HiGHS default, so it graduates under bar 2(a). Open as an
improvement: HiGHS's pump cost signs are the reverse of the textbook pump's.

*#2231's entry experiment, regression test and #2224 residue (2026-12-06, after the
graduation).* The issue's step 1 (pump ON vs OFF *inside HiGHS*) and step 4 (a regression
test) were not done before the port; they are recorded here. Discopt measurements on
`e6bfb5e` (Rust engine, `DISCOPT_LP_ENGINE=rust`); 4 cores shared with other jobs, load
noted where it mattered.

- *Patched HiGHS.* highspy 1.16.1 sdist, `HighsMipSolverData::evaluateRootNode` changed so
  that `heuristics.feasibilityPump(worker)` is skipped when `HIGHS_SKIP_FEASIBILITY_PUMP=1`,
  with a stderr marker (`root feasibility pump RAN` / `SKIPPED`) at the call site either way;
  one wheel serves both arms, installed with `pip install --target` outside site-packages.
  Verified: every child asserts `highspy.__file__` is the patched build; on every solve that
  reached the call site, the ON arm printed `RAN` and never `SKIPPED`, the OFF arm the
  reverse, and no OFF log has an `F` row.
- *Pre-registered population and kill criterion* (written into
  `discopt_benchmarks/scripts/highs_pump_entry_experiment.py` before any solve): MIPLIB 2017
  `easy-v2.test` with `=opt=` in `miplib2017-v31.solu`, `.mps.gz` <= 1 MB, ordered by
  sha1(name), first 120 that HiGHS reads with <= 10,000 columns (232 names examined).
  `threads=1`, `time_limit=20`, `mip_rel_gap=1e-4`, arms interleaved with alternating order,
  two solves at once. Kill: the pump (`F`) is the first-incumbent source on < 5% of the
  population AND OFF loses no certificate and no incumbent, then the pump is "not decisive
  on a general population".
- *Result: the kill criterion is met.* The pump is the first-incumbent source on **0 of
  120**. HiGHS reached the pump at all (root ended without a point) on 8 of 120 in each arm
  (`enlight8`, `enlight_hard`, `csched008`, `csched010`, `neos-831188`, `ns1208400`,
  `neos-3703351-marne`, `neos-5075914-elvire`) and it found nothing on any of them. First
  sources with the pump ON: `J` 50, `L` 21, `R` 16, none 11, `S` 6, `z` 6, `C` 4, `u` 3,
  `T`/`H`/`B` 1 each; OFF is the same but for one row. Certified 39 ON / 40 OFF, incumbents
  110 / 111: OFF loses nothing. The two OFF gains were re-run: `neos-820879` (OFF certified
  at 19.4 s) does not reproduce, a 20 s edge; `neos-3703351-marne` does (OFF finds a sub-MIP
  incumbent at 14.7 / 15.7 s, ON has none in either run, the pump's root time crowds it
  out). The first 9 rows ran at load 5-7 (my own extra probes, stopped); their re-run at load
  2.2 gave the same first sources, both arms moving together where anything moved
  (`reblock420`: no incumbent under load, `z` at 11-13 s in both arms after; `swath1`
  certified in both). 439 executed checks. Command: `HS_SITE=<dir> python
  highs_pump_entry_experiment.py select|run|summary ...`.
- *Where HiGHS's pump does decide.* On generated Lights-Out (n x n, target `A x0 mod 2`, `x0`
  from `default_rng(seed)`, n = 7..11, seeds 1..6; a reconstruction, see below) the pump is
  the first source on 7 of 30 (`lo9` s1, s2, s3, s5, s6; `lo11` s1, s6), certified 25 ON /
  23 OFF, incumbents 30 / 29. The class the pump decides is this puzzle class, not MIPLIB.
- *Discopt's pump finds little on the same classes.* Over the screen below it ran on 43 of
  86 instances and returned a point on one; on the `lo9` rows where HiGHS's pump wins,
  discopt has an incumbent before the pump is reached. On the §5 panel's population, the
  port's own probe (23 instances with no root incumbent, 20 s) found one (`ns2071214`, the
  panel's one gained incumbent), which a deterministic root-only re-run here does not
  reproduce (4 rounds, nothing).
- *Regression test* `python/tests/test_2231_feasibility_pump.py` (slow, correctness).
  Selected by the property "the pump returns the first incumbent and `=0` has none at the
  same deterministic budget": screened the six in-repo `.mps.gz` fixtures and Lights-Out
  n = 8, 9 x seeds 1..6 (200 nodes), Lights-Out n = 9..13 x seeds 7..16 (root only), and 18
  planted equality binary programs (50 nodes). One instance qualifies, 10x10 Lights-Out
  seed 13: the pump returns 59 (the optimum; the 10x10 puzzle has one solution) after 42
  rounds at the root; with `=0` there is no incumbent at 1, 20, 100, 1,000 or 5,000 nodes
  (HiGHS proves 59 in 3,898-5,782 nodes, first incumbent from the tree, not its pump).
  The test checks the counters, the point against rows recomputed from the generator, and
  the `=0` arm (111 executed assertions), plus garbage refusal. 5.9 s, hence `slow`.
- *#2224 residue.* The `enlight_hard` permutations are reproducible: permuting columns then
  rows with `default_rng(seed)` regenerates the committed fixture `enlight8_perm3.mps.gz`
  bit for bit. The generator of the four "lo10 s1, s2, s5, s6" instances was never committed
  and is not recoverable; the rows below use the reconstruction above, so they are the same
  class, not the same instances. Rust engine, pump ON / OFF:

  | instance | 5,000 nodes, deterministic | 20 s | pump |
  |---|---|---|---|
  | `enlight_hard_p1` | no incumbent, bound 36 (both) | no incumbent (both) | 31 rounds, nothing |
  | `enlight_hard_p3` | certified 37 in 2,493 nodes (both) | same (both) | 40 rounds, nothing |
  | `lo10` s1 | certified 50, 1,248 nodes (both) | same | 41 rounds, nothing |
  | `lo10` s2 | 51 (optimum), bound 43 (both) | 51, bound 44 (both) | 42 rounds, nothing |
  | `lo10` s3 | certified 50, 2,264 nodes (both) | same | 32 rounds, nothing |
  | `lo10` s4 | no incumbent, bound 41 (both) | no incumbent (both) | 66 rounds, nothing |
  | `lo10` s5 | no incumbent, bound 35 (both) | no incumbent (both) | 38 rounds, nothing |
  | `lo10` s6 | certified 53, 2,732 nodes (both) | same | 49 rounds, nothing |

  The deterministic runs are identical ON and OFF (status, objective, bound, nodes): the pump
  runs on every row and finds nothing, so it does not close the #2224 residue. `enlight_hard_p3`
  now certifies on this build either way (it had no incumbent at 5,000 nodes after #2229).
  HiGHS (patched, 20 s) proves all eight in either arm except `lo10` s2 OFF; its first
  incumbent on them is the tree (`B`/`T`), never the pump.

So #2231's own "done when" is met on its second branch: the entry experiment shows the
pump is not decisive on a general population (0 of 120 first incumbents in HiGHS itself).
The port stays default ON on its §5 panel (a faithful HiGHS default, neutral, bar 2(a)); the
regression test pins the one measured case where it supplies the incumbent.

**Zero-cost singletons** (`DISCOPT_MILP_PRESOLVE_ZERO_COST_SINGLETON`, default OFF).
HiGHS's `zeroCostSingleton`: a continuous zero-cost column alone in a row with both sides
finite is projected into the row's sides (exact for a continuous column), recovered in
postsolve. HiGHS credited it with 214 rows / 176 columns on our presolved neos-799711; ours
removes 59 columns there in the full root presolve, and nothing on mzzv11 or
piperout-d27. On the dumped reduced neos-799711 (14,446x11,414), HiGHS with only this rule
on removes 97 columns, and so does ours; with our other rules after it ours reaches
14,101x11,182, below HiGHS's full presolve on the same file (14,232x11,238). On that file
and on the reduced mzzv42z, HiGHS's other rules alone (aggregator, parallel, free-column
substitution, and the rest) remove nothing (`presolve_rule_off` set to all but one rule;
the parallel pairs were also counted directly: none). Their credit in the leave-one-out
attribution is downstream of probing and this rule. Brute-force test: 20,000 programs,
2,307 removals; admitting a column with cost fails it. Still owed: its §5 panel.

*Panel and a soundness bug (2026-12-05/06).* Its first §5 panel (B2 vs ZC1, 112 pairs,
20 s, Rust engine) was **not cert-clean**: false certificates on neos-1067731 (certified
10,019,167, optimum 1,025,102) and supportcase25 (131,623.7 vs 0.0483), and a bound past
the optimum on neos-4971100-bodrog. The rule itself was right: the reduced supportcase25
dumped from the root presolve solves to bound 0.0421 <= 0.0483. The bug was in the driver's
rebuild (`solve_presolved`), which intersected each reduced row's slack range with the
*original* slack's bounds. That is a no-op while a row equals its original minus its shift,
which every rule before this one kept. Projecting a column out widens the row's sides, and
the intersection put the projected column's row back on the other columns. The brute-force
test checked `presolve_impl` alone and never the rebuild, so it could not see it. Fix:
`Presolved::row_rewritten` marks rows a rule rewrote past their shift (this projection,
coefficient strengthening, clique extensions), and the rebuild takes a side of such a row as
is when it moved past the original slack's bound by more than the 1e-9 rounding allowance;
every other side keeps the old intersection, which then only undoes that allowance. On the
default path (both flags off, clique extensions on) this changes the rebuild on 2 of 110
parsed instances of the 120-instance population (counter `MilpPresolveRewrittenRowKept`,
5 s solves): ns2071214 (1 row) and gmu-35-40 (5 rows over its presolve calls), both sound
before and after (gmu-35-40 bound -2,406,885 vs -2,406,889 in the earlier B2 arm, optimum
-2,406,733). A first version that skipped the intersection on every rewritten row changed
20 instances, nearly all by the 1e-9 allowance alone, and was replaced. Regression test `zero_cost_singleton_rows_keep_the_driver_optimum` (600 driver solves
with ranged rows, 335 certified optima, 278 with the rule firing) fails without the fix
(`optimum changed: 3 vs -3`). After it, all three instances are sound (bounds 0.0419,
747,948 and 0.0 against optima 0.0483, 1,025,102 and -1.2e-7). The flag stays OFF until a
re-run panel passes.

**Where mzzv42z's presolve gap is (all five flags on).** Ours: 8,003x9,122; HiGHS on the
original: 6,291x7,015; mzzv11 6,115x6,915 vs 5,511x5,751. HiGHS's full presolve on our
reduced mzzv42z reaches 6,222x7,072. Leave-one-out there: probing +1,712 rows / +2,043
columns, aggregator +313 / +173, everything else under 62 rows. But single rules on our
reduced problem do little: probing alone 7,950x9,094, the aggregator alone 8,002x9,120;
probing with the aggregator 6,285x7,064. So the gap is probing whose conclusions the
aggregator applies, not a rule we lack. HiGHS run twice on its own output moves little
(mzzv42z 6,291x7,015 -> 6,204x7,005), so a fresh contingent does not explain it either: our
probing finds fewer substitutions than HiGHS's on the same rows.

HiGHS's dev log on our reduced mzzv42z (`log_dev_level=1`) shows why the pair matters:
with probing alone, the dominated-columns step before probing fixes 0 columns and the
first probing call stops after 1,239 evaluations (51 rows, 23 columns deleted). With the
aggregator also on (it removes 1 row / 2 columns first), dominated columns fixes 1 column,
and the first probing call runs 5,834 evaluations (617 rows, 949 columns), the second
5,815 (361 / 774). A near-identical problem moves probing's stopping point by 5x.
Our own presolve re-run on the same file stops on the probing contingent (1,000 plus bound
changes) after 1,015 of 8,883 binaries, as HiGHS alone does (1,239). But that is not what
limits our full root presolve: there the first call stops on the deletion limit after 6,600
probes and the later calls try every candidate, and raising the base contingent to 5,000 or
20,000 changes no size on mzzv42z, mzzv11, piperout-d27, neos-3216931-puriri or reblock420.
(An earlier version of this note said the gap was the probing budget; that is retracted.)
Open: why HiGHS's probing, once past the budget, finds substitutions and fixings on rows
where our exhaustive later calls find none. A bit-exact replay of one probing call on the
dumped file against HiGHS is the next instrument.


**Three presolve rules graduate** (2026-12-05): forcing columns, dual-implied equations and
repeated probing, now default ON (`=0` opt-outs kept). One §5 panel, each flag against a
shared all-off baseline, 112 pairs at 20 s, 448 solves, 0 problems. Each certified 17 -> 18.
Mean gap 0.499 -> 0.487 / 0.493 / 0.493; wall within 1%. Incumbents 89 -> 88 / 89 / 88 (the
lost ones, ns2071214 and piperout-03, offset by certifications gained elsewhere). Cert-clean,
not harmful, HiGHS defaults: bar 2(a).

**Strengthen inequalities** (`DISCOPT_MILP_PRESOLVE_STRENGTHEN_INEQ`, default OFF): HiGHS's
`strengthenInequalities`, ported line by line with `CDouble`. Test: every integer point of
the box keeps its feasibility on 20,000 random rows (290,550 points); 4,000 programs keep
the optimum through the whole presolve. Still owed: its §5 panel.

HiGHS presolve components still to port: lifting for probing, variable-bound
extraction and aggregation, column stuffing, dependent equations, dependent free columns,
Fourier-Motzkin, weakly dominated columns, free-column substitution on dual-implied
inequality rows.

**Enumeration** (`DISCOPT_MILP_PRESOLVE_ENUMERATION`, default OFF): HiGHS's
`enumerateSolutions`, run before each presolve probing call on the same domain and clique
table, so probing's finalisation applies both (HiGHS finalises each separately). The row
signatures HiGHS uses to skip overlap tests are dropped; per its own comment they never
change which rows are removed. Test: 4,000 random clique programs keep the optimum and the
postsolve; always adding the row clique fails it. Still owed: its §5 panel.

**Column stuffing** (`DISCOPT_MILP_PRESOLVE_COL_STUFFING`, default OFF): HiGHS's
`singletonColStuffing`, line by line, without HiGHS's presolve clique-table elimination
(discopt's presolve keeps none). Test: 20,000 programs, 14,200 optima checked through
postsolve, 2,254 fixings. Still owed: its §5 panel.

**Dependent equations** (`DISCOPT_MILP_PRESOLVE_DEPENDENT_EQ`, default OFF): HiGHS's
`removeDependentEquations`. The alive equations, ordered by (length, row) as HiGHS's
`equations` set is, become the columns of a matrix whose rows are the problem's columns
plus one row of right-hand sides; the HFactor port's `build` reports the rank deficiency
and the equations it left without a pivot, and those rows go. The right-hand-side row is
what makes it sound: an inconsistent equation is independent. Runs once, when the passes
and probing stall, as in HiGHS. No wall-clock cut-off (HiGHS has one, at
`max(1, min(0.01 time_limit, 100))` s; the HFactor port has none). Test: 4,000 random
systems with planted dependent and inconsistent equations keep their 464,753 enumerated
integer points exactly (6,074 removals) and 2,136 presolve optima; dropping the
right-hand-side row fails it. Still owed: its §5 panel.

*Correction (2026-12-05, same day).* The paragraph above and the audit row first called
this "a faithful HiGHS default". It is not one for a MIP: HiGHS 1.16 initialises
`dependentEquationsCalled = mipsolver != nullptr` (`HPresolve::presolve`), so its MIP
presolve never calls `removeDependentEquations`; only LP presolve does. In the MILP
presolve the rule is therefore an addition beyond HiGHS and graduates only on a measured
benefit (§5 bar 2, without reason (a)). The HiGHS LP default it ports belongs in the
pure-LP route's presolve (`lp/simplex/lp_presolve.rs`), which does not have it yet.

**Fourier-Motzkin** (`DISCOPT_MILP_PRESOLVE_FOURIER_MOTZKIN`, default OFF): HiGHS 1.16's
`fourierMotzkin`, which its MIP presolve runs once per presolve
(`tryFourierMotzkin = mipsolver != nullptr`), with its default
`presolve_fm_obj_reformulation = false`, so only zero-cost columns qualify. Candidates:
continuous, zero cost, in no equation, coefficients in `[1e-3, 1e3]`; scored by nonzero
and row reduction (HiGHS's `checkNonZeros`, finite bounds counted as singleton rows) in
HiGHS's indexed max-heap, kept only if the elimination does not add nonzeros. Each
`(I+, I-)` pair gives a row scaled by `s = |a+||a-| / (|a+| + |a-|)`, summed in `CDouble`;
rows redundant on the column bounds and rows Cernikov's rule marks implied are dropped.
Postsolve picks the column in the interval its stored rows leave it. This is the first
rule that adds rows: the driver's rebuild (`solve_presolved`) gives each added row a fresh
slack on `[-up, -lo]`. Departures: candidate ties keep column order (HiGHS's `pdqsort`
is unstable); implied bounds sourced by an eliminated row are forgotten. Placement: once
after our first pass, where HiGHS runs it after its first fast loop. Tests: 6,000 programs
keep the projection on 37,421 integer points (2,088 eliminations) and 3,009 presolve
optima; 1,000 driver solves certify 837 optima with 73 added rows. Still owed: its §5
panel.


**Variable-bound aggregation** (`DISCOPT_MILP_PRESOLVE_VAR_BOUND_AGG`, default OFF):
HiGHS 1.16's `extractVarBounds` + `aggregateVarBounds` (`HPresolveVarBndAggregation.cpp`),
on by default in its MIP presolve, run at the end of each probing call as HiGHS does in
`finaliseProbing`. A row with exactly one unfixed binary `x` gives its other columns
variable bounds (`y >= coef x + constant` from a finite lower side, `<=` from an upper
one), MIR-strengthened for integer `y`, the tighter kept per `(y, x)`; a two-entry
one-sided row is the bound's origin. Per non-binary `y`, the bounds are tightened to the
largest `minValue` (`tightenVlb`/`tightenVub`), standardized to `y >= lb + a l` with the
activating literal `l`, and covered by cliques (`CliqueTable::clique_cover`, a port of
`cliqueCover` with `extendClique<Sort = true>`: candidates re-sorted by clique count before
each pick, earlier literals appended, cliques whose members all appear elsewhere dropped).
Each clique of two or more becomes `y >= lb + sum a_i l_i` (or `y <= ub - sum a_i l_i`),
which replaces its members' origin rows. Departures: bounds are extracted from the rows as
they stand at that point, against the column bounds (HiGHS extracts during row presolve,
against implied column bounds, and probing adds bounds with no row); literal order is
extraction order (HiGHS's is hash-tree order); and the merged row is added as a new row
with every origin row removed, where HiGHS rewrites one origin row in place, because a
reused row keeps its original slack's bounds in the driver. Tests: 12,000 random models
of one non-binary column (integer or continuous) and three or four binaries keep the
feasible set at 1.2M points (binary points times a quarter grid of `y`), with 816 merged
rows written and 1,609 rows removed, and 6,545 presolve optima unchanged with feasible
postsolved points; dropping the complemented literal's right-hand-side shift, and merging
all literals of a side without the clique cover, each fail. Still owed: its §5 panel.

*Fixed in passing (2026-12-06):* the presolve loop's `problemSizeReduction` took
`a - b` on `usize`, which underflows when Fourier-Motzkin leaves more rows than the pass
began with: a debug build panicked (`fourier_motzkin_rows_keep_the_driver_optimum` failed
in debug), a release build wrapped to a huge percentage and so never triggered sparsify
after such a pass. It is now the signed percentage HiGHS computes. Only runs with
Fourier-Motzkin on can differ, so the FM1 arm of the 2026-12-06 combined panel measured
the pre-fix behaviour.

**Dependent equations in the LP presolve** (`DISCOPT_LP_PRESOLVE_DEPENDENT_EQ`, default
OFF): the HiGHS LP default noted as missing above, now in `lp/simplex/lp_presolve.rs`
(`Work::dependent_equations`, the MILP port's factorization with the right-hand side as an
extra row), once, when the passes first stall. A removed equation's logical is basic with a
zero dual in postsolve (`Op::Dependent`), so the basis stays square and the start optimal.
Tests: 1,500 LPs with planted dependent and inconsistent equations, 375 removals; the
reduced LP's status and objective equal the cold solve's on every presolved LP, the route
matches on 982 optima, and all 982 postsolved starts are optimal as given. Dropping the
right-hand-side row fails it. Still owed: its §5 panel.

*A bug in the default LP presolve, found by that test (2026-12-06).* The existing
random-LP test checked only the route's final answer, which re-solves the original LP warm
from the postsolved basis and so corrects a wrong reduced LP. Checking the reduced LP
directly found one: `substitute` dropped only exact zeros, and a cancellation left
`-3.3e-16 x_3 = -4.4e-16` as the reduced LP's only row; the solve took it at face value
(`x_3 = 4/3`) and the reduced optimum was -32.33 against the original's -32.5. The
`DISCOPT_LP_PRESOLVE` route's reported answers were not wrong (the warm re-solve of the
original decides them), but its start was. Fixed with the MILP presolve's `cancel_entry`
rule (a residue `|v| <= 1e-12` on a bounded column is dropped and the row relaxed by its
reach; here equations too, which become that narrow range). Both random-LP tests now
assert the reduced LP's status and objective. The 50-instance LP presolve panel was not
re-run for this; the change touches only rows with such residues.

**Lifting for probing** (`DISCOPT_MILP_PRESOLVE_LIFTING_FOR_PROBING`, default OFF; ON is level 1):
HiGHS 1.16's `liftingForProbing` (Achterberg et al. 2019), off by default in HiGHS
(`mip_lifting_for_probing = -1`), with its `0` (no fill-in) and `1` (fill-in) modes. Each
feasible probe `l = 1` records the one-sided rows its bound changes left redundant, with
the surplus `d` (`Domain::lifting_rows_after`, the rows HiGHS's `updateRedundantRows`
records); a row then takes `l` with coefficient `-d` (`>=` side) or `+|d|` (`<=` side),
several literals of one clique together (`computeMaximalCliques`), the clique of largest
coefficient change per row, rows ranked by HiGHS's score and lifted up to
`max(10 rows, nnz / 100)` fill-in. HiGHS's gates kept: at least 2% continuous columns, at
most `max(100000, 10 rows)` opportunities, and only when presolve has deleted nothing so
far and probing lifted nothing. Departures: a probe that reached a dual-fix zero-cost
fixing records nothing (HiGHS records at that moment from activities not reproduced
here); rows go in index order (HiGHS: hash order; the ranking decides either way); the
lifted row is added new with the original removed (fresh driver slack).

*A HiGHS soundness bug, not ported.* HiGHS also removes a row when both probes of one
column left it redundant (`isredundant` in `liftingForProbing`). A probe can leave a row
redundant through that row's own propagation: `-4 x0 - 4 x1 <= -2` is redundant under
`x0 = 1`, and under `x0 = 0` after propagating it fixed `x1 = 1`; removing it admits
`x0 = x1 = 0`. The brute-force test failed on this at once with the removal ported. The
lifting itself is sound (the lifted row implies the original, and every feasible point
with `l = 1` lies in the probe's propagated domain), so such rows are lifted instead.
Tests: 6,000 models of three or four binaries and a continuous column keep the feasible
set at 787k points (2,322 lifted rows) and 4,443 presolve optima; dropping the
complemented literal's side shift, and lifting all candidates without the clique check,
each fail. Graduates only on a measured benefit (HiGHS ships it off).

**Clique-row normalisation** (`DISCOPT_MILP_PRESOLVE_NORMALISE_CLIQUE_ROWS`, default
OFF): HiGHS 1.16's `normaliseCliqueRows`, which its `prepareProbing` runs on the first
probing call (a MIP default), so that clique extraction and merging see such rows as the
cliques they are. An all-binary row with an integral scale of at most 1e3 (dynamism at
most 1e5) and one non-redundant side (or an equation) is complemented to positive weights
with its right-hand side rounded down; literals heavier than it are fixed to 0; if the two
lightest remaining weights exceed it, the row becomes `sum l_j <= 1` (an equation only
when every weight equals the right-hand side). Departures: weight ties keep row order
(HiGHS's `pdqsort` is unstable); the new row is added fresh with the original removed.
Tests: 6,000 models keep the integer solution set at 338k points (1,872 rows normalised,
14,123 fixings) and 3,252 presolve optima; dropping the pair check, and the equation's
equal-weights check, each fail. Still owed: its §5 panel.

**Nearly-parallel rows** (`DISCOPT_MILP_PRESOLVE_PARALLEL_EQ_ADD`, default OFF): the
case of HiGHS 1.16's `detectParallelRowsAndCols` that the parallel-rows rule here
lacked. Two rows parallel on their non-singleton columns, one an equation, at least
one with singleton columns: the equation times the ratio is subtracted from the other
row (`equalityRowAddition`), which keeps only singletons and so becomes a singleton
row, a doubleton equation or a row of singletons for the rules that follow. HiGHS's
singleton-count conditions are kept. Departures: HiGHS drops a common coefficient
within `1e-9` absolute of parallel; here the closeness test is the parallel-rows one
and any remaining difference widens the sides by its reach (or stays as an entry on an
unbounded column); each row takes part in one addition per call. Tests: 1.1M integer
points keep the solution set (1,643 additions), 2,416 presolve optima; two mutations
fail. Still owed: its §5 panel.

**scaleMIP** (`DISCOPT_MILP_PRESOLVE_SCALE_MIP`, default OFF): HiGHS 1.16 scales the
reduced MIP on its way out of presolve. Rows with a continuous column are multiplied by
the power of 2 nearest `1 / max |a|` over their continuous entries (negated for a row
with no upper side), then continuous columns by the power of 2 nearest `1 / max |a|`
over their scaled entries. Integer and implied-integer columns are never scaled. Here
the driver rebuilds each kept row on its original slack, so `Presolved::row_scale`
scales that row's right-hand side and the original slack's bounds; `Presolved::col_scale`
maps the initial incumbent in, and `PostOp::Scale` maps the solution out. Tests:
309k row checks at random points, and 745 certified optima through the driver. The
driver test first failed at 1e-6 on an instance where the *unpresolved* solve's point
violates `-x0 + 0.026 x4 + 0.026 x5 >= 0` by 1.3e-7 (inside the LP tolerance) and gains
1.4e-5 on the objective, scaling on and off alike: the small-coefficient row is the case
scaleMIP is for, and the objective comparison is now 1e-4 with the rows held to 1e-6.
Same edit: the probing-repeat `pct` in `presolve_impl` used unsigned `a - b`, which
underflows once probing leaves more rows than it found (var-bound aggregation writes
clique rows); now signed, as the Fourier-Motzkin one was. Still owed: its §5 panel.

**Dominated-column fixing** (`DISCOPT_MILP_PRESOLVE_DOMCOL_FIX`, default OFF): HiGHS
1.16's `dominatedColumns` fixes the dominated column `x_k = K` not only when the
dominating bound `J` is infinite (ported earlier) but also when `J` is implied by the
rows or `x_j = J` and `x_k != K` share a clique; on those routes it also takes pairs of
different types, except an integer column dominating a continuous one. It also runs once
more after probing has found cliques (`domcolAfterProbing`). Here the last probing
call's clique table is kept on `Work` and used only while no domination has relaxed a
row since it was built (a relaxation enlarges the set the cliques were proven on). The
first version missed HiGHS's integer-over-continuous guard, because the rule here had
only taken same-type pairs before; its test caught it at once (an integer `x0` with an
implied upper bound fixed a continuous `x5` at 0.5, optimum -2 -> -1). Whole-presolve
runs on small models settle clique pairs by probing or dual fixing first (4 clique
fixes in 3,716 models), so the clique route has its own test (2,081 fixes, 3,000
optima unchanged). `removeDependentFreeCols` needs no port: HiGHS 1.16 returns before
its body, which is commented out ("the postsolve step does not work properly").
`initialRowAndColPresolve` is a full row sweep then a full column sweep, which the pass
here already does. Still owed: its §5 panel.

**Single-row MIP steps** (`DISCOPT_MILP_PRESOLVE_INT_ROWS`, default OFF): the MIP block
of HiGHS 1.16's `rowPresolve` had no counterpart here. Ported: simple probing on an
equation (Achterberg et al. 2020 §3.6), integral scaling of all-integer rows with
rounded sides, and Chvatal-Gomory strengthening (§3.4). Departures: activity bounds
from the column bounds only (HiGHS includes implied bounds); coefficient rounding
residues widen the sides by their range over the box, and a rounded row replaces the
original only when it provably implies it (HiGHS widens by `u_j` times the residue or
asks the rounding to exceed it). Tests: 119k grid points checked both ways, 857
equations probed, 3,259 rows scaled, 852 CG rows, 3,163 presolve optima; four mutations
fail. The rest of the block (the equation column transforms) is
`DISCOPT_MILP_PRESOLVE_EQ_GCD`, below. Still owed: its §5 panel.

**Equation column transforms** (`DISCOPT_MILP_PRESOLVE_EQ_GCD`, default OFF): the last
steps of the same `rowPresolve` block. On an equation integral in all but at most one
column (integral scale `t <= 1e3`): a lone continuous column is scaled into an implied
integer `x = z / |t a|`, and in an all-integer equation the one column coprime to the
others' gcd `d` is substituted by `x_1 = d z + b` (`b = a_1^-1 rhs mod d`), or fixed when
the rounded bounds of `z` meet. New machinery: an affine column transform
(`Work::transform_col`, HiGHS `transformColumn`) with `PostOp::Affine`, the composed map in
`Presolved::col_scale` / `col_offset`, and the driver's incumbent map through it.
Departures: HiGHS then rescales the stored row by `t / d` (exact up to rounding; not
done), and re-presolves a changed row (here each row once). The driver test found a
pre-existing hole: `cancel_entry` kept round-off residues (`|v| <= 1e-12`) on
equalities, which the search's propagation then divides by (`5.6e-17 x_0 = 0` fixed `x_0 =
0`; 4.0 certified against a true 3.333). Such entries are now dropped from equalities as
from inequalities, the row widened by the term's reach and marked rewritten. Tests: 5.2M
grid points both ways, 1,886 transforms, 1,805 fixings, 1,048 implied integers, 2,278
presolve optima, 1,170 driver optima (581 seeded); three mutations fail. Still owed: its
§5 panel.

**Panel and graduation (2026-12-06).** One shared §5 panel over the population (112
pairs at 20 s; each flag `=1` against one baseline with zero-cost singletons, inequality
strengthening, Fourier-Motzkin, dependent equations, enumeration and column stuffing all
off; 0 problems: no false bound, no bound past a reference optimum):

| flag | certified | incumbents | mean gap | wall (s) |
|---|---|---|---|---|
| baseline | 20 | 90 | 0.470 | 2,119 |
| ZERO_COST_SINGLETON | 18 | 88 | 0.491 | 2,114 |
| STRENGTHEN_INEQ | 19 | 90 | 0.463 | 2,129 |
| FOURIER_MOTZKIN | 20 | 89 | 0.483 | 2,108 |
| DEPENDENT_EQ | 16 | 88 | 0.499 | 2,154 |
| ENUMERATION | 20 | 89 | 0.493 | 2,108 |
| COL_STUFFING | 20 | 90 | 0.476 | 2,111 |

Every certification the five HiGHS MIP defaults lost was one the baseline made at the
limit (piperout-03 at 22.4 s, neos-498623 at 20.6 s, neos-827175 at 20.5 s), and
inequality strengthening gained app1-1 at 15.7 s: not harmful, so zero-cost singletons,
inequality strengthening, Fourier-Motzkin, enumeration and column stuffing graduate
default ON (bar 2(a)). Dependent equations lost decisively (disctom at a baseline 1.7 s,
acc-tight2 at 1.8 s, 10teams at 6.2 s) and is not a HiGHS MIP default, so it is retired:
flag and `Work::dependent_equations` deleted (the pure-LP presolve's
`DISCOPT_LP_PRESOLVE_DEPENDENT_EQ` is separate and stays). Command: the population panel
driver with arms B2, SI1, ZC1, FM1, DQ1, EN1, CS1 (run data in the scratchpad, not the
repo).

**Second panel and graduation (2026-12-06).** The eight remaining presolve flags, each
`=1` against the new defaults (112 pairs at 20 s, 1,008 solves, 0 problems):

| flag | certified | incumbents | mean gap | wall (s) |
|---|---|---|---|---|
| baseline | 21 | 91 | 0.449 | 2,041 |
| VAR_BOUND_AGG | 21 | 93 | 0.448 | 2,141 |
| LIFTING_FOR_PROBING | 21 | 91 | 0.455 | 2,045 |
| NORMALISE_CLIQUE_ROWS | 20 | 90 | 0.461 | 2,034 |
| PARALLEL_EQ_ADD | 20 | 92 | 0.455 | 2,137 |
| SCALE_MIP | 21 | 92 | 0.446 | 2,151 |
| DOMCOL_FIX | 19 | 91 | 0.450 | 2,055 |
| INT_ROWS | 21 | 91 | 0.444 | 2,040 |
| EQ_GCD | 21 | 91 | 0.449 | 2,049 |

Losses at the limit: piperout-03 (normalised clique rows; baseline 21.6 s) and
neos-595904 (parallel-equation addition, dominated-column fixing; baseline 21.7 s). One
real loss: dominated-column fixing takes nu25-pr12 from 11.8 s / 49 nodes to 31.9 s /
244 nodes (re-measured at 40 s). The seven HiGHS MIP defaults graduate default ON (bar
2(a)), with the nu25-pr12 cost recorded on the flag. Lifting for probing is off in HiGHS
and showed no benefit, so it stays off as a documented opt-in. Turning the flags on in
the unit tests found two bugs, fixed in the graduating change: simple probing (INT_ROWS)
pinned a round-off-coefficient column to a bound (-8 reported against a true -11), and
`transform_col` (EQ_GCD) transformed a row twice when `col_rows` listed it twice (a
feasible program called infeasible). Command: the population panel driver with arms B4,
VB1, LF1, NC1, PE1, SM1, DF1, IR1, EG1.

**Confirmation panel (2026-12-06, after the two fixes).** The new defaults against all
seven graduated flags off, same population and protocol (112 pairs, 0 problems):
certified 20 -> 19 (nu25-pr12, the dominated-column-fixing cost recorded above),
incumbents 89 -> 91, mean gap 0.477 -> 0.464, wall 2,054 -> 2,183 s. On the 19 rows both
arms certify, 135.8 -> 139.0 s; the largest moves are neos-913984 6.1 -> 9.2 s and
neos-498623 20.6 -> 18.3 s. Arms B7 and BN of the population panel driver.

### 8.40 Bound-exceeding conflicts: 87 -> 102 of 114 certified (2026-12-06)

The Rust engine's HiGHS-design search made no conflicts on the mik rows (0 on
mik-250-20-75-2, where HiGHS 1.16 made 3,788 in 666 nodes). It ran conflict analysis
on infeasible domains and Farkas-infeasible LPs only. HiGHS's
`addBoundExceedingConflict` was missing (`computeDualProof`: the node LP's row duals
aggregated with the objective row `c.x <= cutoff` into a globally valid proof row).
So were all the conflict calls `selectBranchingCandidate` makes on its local domain:
infeasible probes and `analyzeSolution` checks, strong-branching Farkas and
bound-exceeding children, and the node evaluated after a commitment. Both are ported
(`bound_proof_row`, `ConflictCtx`, `BranchPseudocost::conflict`) under
`DISCOPT_HIGHS_BOUND_CONFLICT`, which is now graduated default ON.

Panel: `lp_milp_panel.py run --arms R --rounds 3 --time-limit 20`, MIPLIB-38, Rust
engine, against the `6b9b846` baseline (87/114).

| build | certified | incorrect | total wall |
|---|---|---|---|
| `6b9b846` baseline | 87 | 0 | 751 s |
| + node-evaluation sites (flag ON) | 102 | 0 | 638 s |
| + branching sites, defaults (`152a9ef`) | 102 | 0 | 649 s |

The newly certified rows are mik-250-20-75-1/2/3/5 and neos17 (3 of 3 each, objectives
equal to the `.solu` optima). No row was lost. The branching sites are neutral on this
panel and are kept as the HiGHS default they port.

Still open at 20 s: neos-911970, neos-2624317-amur, gsvm2rl3, neos-3118745-obra.
HiGHS 1.16 (1 thread, 20 s) certifies all but amur, at 7.8 s, 19.1 s and 17.2 s.

* **neos-911970.** Our root bound (52.17) matches HiGHS's without restart (52.31). The
  difference is the tree. Seeded with the optimum, HiGHS needs 3,347 nodes and 10.4 s;
  we do not certify in 60 s (7,205 nodes, bound 54.21). We spend about 80-120 LP
  iterations per node where HiGHS spends about 35. Per-iteration cost is not the gap.
* **gsvm2rl3.** We evaluate as many nodes as HiGHS (5,826 vs 6,285) with fewer
  iterations, but end at incumbent 0.497 against the 0.3365 optimum.
* **neos-3118745-obra.** We evaluate twice HiGHS's nodes but end at incumbent 256-257
  against the 255 optimum. The objective is integral, so a 255 incumbent certifies
  against our 254 bound.

### 8.41 Node-LP iterations are a tree effect; symmetry graduates (2026-12-06)

On neos-911970 the search spent about 167 node-LP pivots per node (291,873 top-level
iterations over 1,292 nodes, strong branching 71,769, separation 4,098) against HiGHS's
about 17 (77,761 total, of which strong branching 29,050, separation 12,857 and
heuristics 10,412, over 1,526 nodes). The hypothesis that our dual simplex is slower per
re-solve was falsified directly. 301 node LPs were dumped from our search (matrix, box,
start basis, our pivot count) and re-solved in HiGHS 1.16.1 from the same start basis
(presolve off, simplex). HiGHS took 136.2 pivots per LP and we took 111.5. The gap lies
in which LPs the tree asks for, not in the engine.

- **Node basis storage** (`DISCOPT_HIGHS_NODE_BASIS`, default ON since #2700). A backtrack or
  queue pick starts from the parent's stored basis. On the three open rows it cut
  jump-LP pivots per evaluation (neos-911970 178 -> 143, obra 30 -> 24, gsvm2rl3
  31 -> 19), but no outcome improved.
- **What HiGHS's own run of neos-911970 does.** HiGHS (default settings, 4 threads)
  detects symmetry (13 generators). It restarts twice at the root, which raises the
  root bound from 52.12 to 53.00, and it finishes in 275 nodes and 4.6 s.
- **Symmetry graduates.** `DISCOPT_MILP_SYM_ORBITAL` with `DISCOPT_MILP_ORBITOPAL` was
  panelled: MIPLIB-38, R arm, 3 rounds, 20 s.

  | measure | before | after |
  |---|---|---|
  | `incorrect_count` | - | 0 |
  | certified | 102 | 102 |
  | wall | 649 s | 624 s |
  | neos-911970 bound | 52.51 | 54.70 |
  | neos-911970 incumbent | 55.62 | 54.76 (the optimum) |
  | neos-911970 bound at 60 s | - | 54.736 (still uncertified) |
  | p0201 nodes | 52 | 40 |
  | obra incumbent (uncertified in both) | 256 | 266 |

  HiGHS runs both by default, so both graduated (bar 2, reference component).
- **Open rows and the 4-thread reference.** With 4 threads, HiGHS does not solve
  gsvm2rl3 or neos-3118745-obra within 30 s either. On both it restarts the search
  repeatedly, and on obra it finds 9 full orbitopes. Root and in-search restarts
  (`performRestart`: re-presolve the LP's rows and cuts over the global domain once at
  least 10% of integer columns are inactive) are the remaining HiGHS component that
  all three open rows exercise and that discopt does not have.

**Global orbital fixing (2026-12-06, same day).** Only 86 orbital fixings happened in
a 20 s neos-911970 run. Root reduced-cost fixing had left 96 columns in orbits with
unequal bounds in the starting box, and the "broken" check drops every generator that
moves one. HiGHS instead runs `globalOrbits->orbitalFixing` on the global domain.
That shrinks each orbit to the intersection of its bounds, which is valid for every
improving point, and keeps the generators.

Ported, at the search's root after probing:

| measure | before | after |
|---|---|---|
| broken columns | 96 | 0 |
| node orbital fixings | 86 | 2,241 |
| 60 s run | not certified | certified at 22.2 s, 1,615 nodes |

MIPLIB-38 panel (R arm, 3 rounds, 20 s) against the symmetry panel above:

| measure | before | after |
|---|---|---|
| `incorrect_count` | - | 0 |
| certified | 102 | 102 |
| neos-911970 bound | 54.700 | 54.725 |

No other row moved beyond run-to-run spread. Applying the same reductions in
strong-branching children (`DISCOPT_HIGHS_SYM_SB_CHILDREN`, HiGHS's `strongBranch`)
was neutral on neos-911970 and obra, and stays OFF with its audit row.

**Retractions (2026-12-06, later the same day; CLAUDE.md rule 11).** A review with HiGHS
components toggled one at a time falsified three statements in this section.

1. *"The gap lies in which LPs the tree asks for, not in the engine."* Wrong about where
   the cost is. The per-node pivot gap is in the start basis. Our `fit_basis_to_box`
   placed degenerate boxed columns by the roundoff sign of a recomputed reduced cost.
   HiGHS re-solving our dumped node LPs from our start bases took 139.3 pivots per LP,
   and 51.9 with only those columns moved to lower. HiGHS's rule
   (`DISCOPT_HIGHS_BASIS_FIT_MOVE`) certifies neos-911970 in 10.6 s, against not
   certified at 20 s.
2. *"Restarts are the remaining HiGHS component the open rows exercise."* Not
   supported. With 1 thread:
   - neos-911970 is faster without restarts (198 nodes, 4.0 s, against 1,526 nodes,
     7.7 s);
   - gsvm2rl3 performs no restart at all.
3. *"HiGHS certifies gsvm2rl3 and obra in 17-19 s."* That figure is one 1-thread
   run on seed 0. On seeds 1 and 2, and with default threads, HiGHS fails both at
   20-25 s on this machine.

In addition, gsvm2rl3 is a regression of ours, not a missing component. It certified
3/3 at `a769233`, and on the current head `DISCOPT_MILP_PRESOLVE_SCALE_MIP=0` certifies
it in 5.2 s and 233 nodes (default: 0.497 / 0.223 at 20 s). The flag's graduation panel
did not include this row.

**`DISCOPT_HIGHS_BASIS_FIT_MOVE` graduates.** MIPLIB-38 panel (R arm, 3 rounds, 20 s),
flag on against the then default:

| measure | before | after |
|---|---|---|
| `incorrect_count` | - | 0 |
| certified | 102 | 105 |
| neos-911970 | 0/3 | 3/3, 10.1 s |
| summed median wall | 211 s | 209 s |

No row lost a certification. Three certified rows run slower: blend2, iskar and
enlight_hard.

### 8.42 gsvm2rl3 is not a scaling regression (2026-12-06)

**Retraction of §8.41's "gsvm2rl3 is a regression of ours".** The 5.2 s certification
with `DISCOPT_MILP_PRESOLVE_SCALE_MIP=0` is a lucky pivot path, not a property of the
unscaled model. Measured on the instance and 4 random row/column permutations of it
(same model, numpy `default_rng(1..4)`), R arm, 20 s, scaling on and off:

| instance | scale on: bound at 20 s | scale off: bound at 20 s |
|---|---|---|
| original | 0.243 | certified, 4.7 s |
| perm 1 | 0.276 | 0.237 |
| perm 2 | 0.236 | 0.260 |
| perm 3 | 0.244 | 0.233 |
| perm 4 | 0.272 | 0.249 |

(Optimum 0.33653.) On every permutation both arms fail. Scaling is also what HiGHS
does here: its MIP presolve returns `kReduced` on gsvm2rl3 and the presolved matrix's
largest coefficient falls from 102.7 to 25 (`HPresolve::scaleMIP`, which runs even with
presolve off), so the default matches the reference. Splitting the scaling showed the
root-bound loss comes from coefficient magnitude in both rows and columns; negating `>=`
rows changes nothing (root 0.179 with and without it).

Primal is not the limit either. Seeded with the optimum, the 4 permutations reach only
0.179 to 0.263 at 20 s. The row is bound-limited. Per node we track HiGHS (HiGHS 0.229
at 3,305 nodes; we 0.24 to 0.27 at 4,000 to 5,800), but HiGHS's tree runs about 600
nodes/s and ours 220 to 290. Our node LP costs about 2 ms: 5.9 s of 11.6 s is pivoting
(about 20 pivots per node at about 50 us each), and 3.2 s is exact DSE weights at the
start of each solve. The existing `DISCOPT_LP_DUAL_DSE_CARRY` hits 85% and cuts the
weight time to 0.6 s, but its updated weights price worse than fresh ones (pivot loop
5.9 -> 7.4 s), so node-LP time falls only 11.6 -> 11.0 s. The lever on this row is
per-pivot cost and tree throughput, not presolve.

### 8.43 Sub-MIP heuristic effort; obra is primal-only (2026-12-06)

**`DISCOPT_HIGHS_SUBMIP_EFFORT` (default ON, faithful port).** `solveSubMip` sets
`mip_heuristic_effort = 0.8` for every heuristic sub-MIP; ours inherited the top level's
0.05. MIPLIB-38 panel (R arm, 3 rounds, 20 s) against the `BASIS_FIT_MOVE` panel:
`incorrect_count` 0, certified 105 -> 105, summed median wall 208.9 -> 211.8 s, no row
changed certification count or median wall by more than 25 %. Neutral; kept on as a
faithful reference-solver component (§5 bar 2(a)). On obra (4 row/column orderings,
20 s) the incumbent was 263/256/263/261 against 263/256/267/262 with `=0`.

**obra is purely primal.** Root reduced-cost fixing against HiGHS's first incumbent
(263, objective integral, cutoff 262) fixes 60 of 1,131 columns, HiGHS's 5.3 % restart
trigger; on that model our bound reaches the optimum 255 on all 4 orderings, with
incumbents 256-271. Seeded with 263, we stay at 263 for 20 s while HiGHS's sub-MIPs
reach 256 in about a second. Falsified on the way:
- running RINS at every plunge start under the effort gate instead of the 1,024-node
  stride: nodes fall from about 9,000 to about 2,000 and no ordering reaches 255;
- symmetry off: 256-270, no better.
Open: our sub-MIPs cost about 430 us per LP iteration (6 ms per node) against about 50 us
at the top level, so the LP-iteration effort gate buys far less search than HiGHS's; and
HiGHS's root restart (`performRestart`), which every HiGHS run that finds 255 passes
through, is not ported.

**`DISCOPT_HIGHS_SUBMIP_CUTOFF` (default ON, faithful port).** HiGHS's `solveSubMip`
passes the caller's upper limit as `objective_bound` and no start point; ours seeded RINS
sub-MIPs with the incumbent, and a seeded solve skips presolve. Entry evidence: on obra
seeded with 263, three dumped RINS neighbourhoods hold 258, 256 and 255 (HiGHS to
optimality), and our solver run on one of them standalone finds 256 in 199 nodes, while
the seeded sub-MIPs returned nothing below 263. New `MilpOptions::objective_cutoff`; the
HiGHS-design search prunes on it and keeps it when it accepts a worse point (HiGHS's
`upper_limit`). MIPLIB-38 panel against the sub-MIP-effort panel: `incorrect_count` 0,
certified 105 -> 105, summed median wall 211.8 -> 205.2 s; only blend2 moved by more
than 25 % (4.8 -> 6.3 s, certified in all rounds). On obra it does not close the row:
4 orderings 256/260/264/262 against 263/256/263/261, and seeded with 263 the RINS
sub-MIPs still find nothing below it within their 199-508 nodes. Why the in-RINS solve
misses what the standalone solve finds is open.

### 8.44 HiGHS's sub-MIP schedule is an opt-in until sub-MIPs are cheaper (2026-12-06)

**Rows still open.** neos-2624317-amur, gsvm2rl3 and neos-3118745-obra (0/3 each; 105 of
114). HiGHS is not reliable on them on this machine either:
- obra: default threads, 256 with bound 254 at 30 s; 1 thread, 255 certified in 20 s.
- amur: certified in 2 of 9 runs at 20 s across seeds 0-2, restarts on/off and 1 or 4
  threads, and found 3.52 in 8.
- Our obra at 60 s finds 255 at node 25,951 and certifies at once (46 s). It is
  primal-only, as §8.43 says.

**`DISCOPT_HIGHS_SUBMIP_SCHEDULE` (default OFF, documented opt-in).** HiGHS runs
RENS/RINS at every plunge start its effort gate admits. Ours also waited 1,024-4,096
nodes between attempts within a cumulative node budget, so on amur the gate admitted 137
plunges and 15 sub-MIPs ran (HiGHS: 52, and 3.52). §8.43 falsified this schedule on obra
before the cutoff change; retested with it, MIPLIB-38 (R arm, 3 rounds, 20 s):

| measure | stride schedule | HiGHS schedule |
|---|---|---|
| `incorrect_count` | 0 | 0 |
| certified | 105 | 105 |
| summed median wall | 205.2 s | 212.7 s |
| neos-911970 | 8.4 s | 14.5 s |
| amur incumbent | 14.75 | 10.88 |
| obra incumbent | 256 | 258 |
| gsvm2rl3 incumbent | 0.372 | 0.409 |

The cause is sub-MIP cost, not the schedule. On obra:
- our sub-MIPs average about 180 ms per call, HiGHS's 30 ms (282 calls, 8.55 s, with
  1 thread);
- the sub-MIPs' root cut loops take 8.6 of the 20 s, and two-thirds of a depth-1
  sub-MIP's time is in its nested sub-MIPs;
- with zero sub-MIP cut rounds each call still costs about 110 ms, and no incumbent
  improves.

HiGHS run on our dumped RINS neighbourhoods with its own sub-MIP settings is no faster
(0.9-2.9 s for 200 nodes, finding 258-264). So its cheap sub-MIPs come from smaller or
easier neighbourhoods than ours, not from a faster sub-search. That difference is the
next thing to find.

**`DISCOPT_HIGHS_SUBMIP_NODE_CHARGE` (default ON, faithful port).** HiGHS's
`solveSubMip` adds `max(1, adjustmentfactor * node_count)` of a nested sub-MIP to the
enclosing sub-MIP's `num_nodes`, so nested work counts against its `200 + nodes/20`
limit. Ported. One run each at 20 s: obra 262 -> 261, amur 7.49 -> 10.88, gsvm2rl3 no
change. Neutral; a reference-solver component (§5 bar 2(a)).

### 8.45 HiGHS's restart is ported and harmful as it stands (2026-12-06)

`DISCOPT_HIGHS_RESTART` (default OFF) ports `performRestart`:
- the root trigger (`evaluateRootNode`: >= 2.5 % of the integer columns inactive, any on the first restart);
- the in-tree trigger (`checkRestart` with one worker: the huge-tree estimate held at 10 consecutive checks, scaled by `(1 - inactive)^2` and `1.5^treeRestarts`);
- `appendCutsToModel`: every LP row past the model's becomes a model row over the structurals, its slack substituted out through the rows that define the slacks it references; a cut the incumbent violates is dropped.

The driver (`search_with_restarts`) presolves again on the search's global box with the incumbent's value as the objective cutoff and searches from a fresh root. The merged bound is the restarted bound capped by the incumbent.

Panel (MIPLIB-38, R arm, 3 rounds, 20 s, `2bf475d` ON vs the `23b8d25` cutoff panel):
- `incorrect_count=0`;
- certified 105 -> 96, summed median wall 205.2 -> 236.5 s;
- lost: mik-250-20-75-1, mik-250-20-75-5 and neos-911970 (all three rounds each);
- gained none; blend2 6.3 -> 1.8 s.

On the three open rows (one run each), amur ends at 10.88 (OFF 14.75), obra at 262/255 (OFF 256/254), gsvm2rl3 at 0.483/0.251 (OFF 0.372/0.238). The first version, which carried no cuts, made amur worse (25.0): a restart with nothing carried only throws the tree away.

Why it loses, measured with `DISCOPT_MILP_PRESOLVE_LOG=1`:
- neos-911970 restarts three times at the root (92, 42, 26 columns fixed; 183, 100, 68 cuts carried) and its last search reaches 109 nodes in the remaining time, where the unrestarted search certifies at 463 nodes in 8.4 s.
- mik-250-20-75-5 restarts once (87 fixed, 81 cuts) and its bound ends at -51971 against -51537.

Two pieces of HiGHS's restart are not ported, and both bear on that cost:
- the restarted root's separation is capped at the first root's rounds (`if (stall != -1) maxSepaRounds = min(maxSepaRounds, nseparounds)`), where ours re-runs the whole root cut loop (8.6 s of 20 s on the hard rows, §8.44);
- pseudocosts carry over (`HighsPseudocostInitialization`), where ours restart cold, so reliability branching pays its strong-branching warm-up again.

The flag stays OFF (measurably harmful). Re-run the panel once both are ported.


### 8.46 The rest of HiGHS's restart certifies MIPLIB-38 114/114 (2026-12-06)

§8.45's port left out three parts of `performRestart`. All three are now in (`9ce1a0e`):
- **Cuts go to the pool, not the model.** HiGHS presolves with the carried cuts as rows (`appendCutsToModel`; `HPresolve` uses them for bound tightening but not to call a column implied free) and then moves the surviving cut rows into the cut pool (`HPresolve::moveCutsToPool`). The restarted model has the model's rows only; HiGHS's own log on mik-250-20-75-5 shows 75 rows after each of its three restarts. Ours had kept every carried cut as a permanent model row. `solve_presolved` now strips the cut rows (input rows from `RESTART_CUT_ROWS_FROM` on) from the reduced form before the rebuild, and the root seeds them into its separation pool (`RootSeparation::seed_cuts`, `addCut` with `propagate` on).
- **Pseudocosts carry over.** `HighsPseudocostInitialization(pscost, mip_pscost_minreliable)` of the stopped search seeds the restarted one (`Pseudocost::with_initialization`), mapped through the restart presolve's `keep_cols`.
- **The root round cap.** Before a root restart HiGHS sets `maxSepaRounds = min(maxSepaRounds, nseparounds)`, and the cap stays for later restarts. Ours caps the restarted solve's `cut_rounds` at the top-level root's round count (`TOP_ROOT_SEPA_ROUNDS`).

Panel (MIPLIB-38, R arm, 3 rounds, 20 s, `9ce1a0e` ON vs the `23b8d25` cutoff panel):
- `incorrect_count=0`;
- certified 105 -> 114;
- summed median wall 205.2 -> 174.5 s;
- no row lost a certification.

The three rows no configuration had certified now certify in all three rounds:

| row | value | time |
|---|---|---|
| neos-2624317-amur | 3.5224 | 16.0 s (HiGHS: 3.52 after its in-tree restart) |
| gsvm2rl3 | 0.336528 | 9.3 s |
| neos-3118745-obra | 255 | 14.2 s |

Faster: neos17 12.6 -> 8.4 s, mik-250-20-75-2 11.6 -> 6.7 s, blend2 6.3 -> 2.5 s. Slower but still certified: neos-911970 8.4 -> 18.2 s (one root restart; 3,613 nodes against 463).

`DISCOPT_HIGHS_RESTART` graduated default ON (`=0` opts out).

What §8.45 measured is the cost of the missing pieces:
- with the cuts as model rows, every node LP carried them;
- with a cold pseudocost, branching repaid its warm-up.

The root basis is still not carried.

### 8.47 A restart whose presolve reduces nothing kept its cuts as model rows (2026-12-06)

§8.46's cut stripping ran after `solve_presolved`'s "presolve reduced nothing" test. A restart whose presolve removed nothing therefore returned `None`, and `search_with_restarts` searched the model with every carried cut as a model row; each later restart appended its cuts on top. HiGHS runs `moveCutsToPool` on every restart (`HPresolve::run`, `if (numRestarts != 0)`), whatever else presolve did. The stripping now runs before that test.

Measured on the 4-row, 30-binary market split of `test_issue_1066_milp_cut_budget` (`max_nodes = 60000`, probe 5,000 nodes then strong 55,001):
- before: six tree restarts in the strong solve, restart presolve inputs 4 -> 19 -> 36 -> ... -> 95 rows, carried cuts pooled 27 of 123;
- after: the same six restarts at nearly the same node counts, every restart presolve input is 4 rows plus that restart's cuts, all carried cuts pooled (131 of 131);
- wall, interleaved, 3 rounds, load 4.8-6.3 on 4 cores: main 7.89 / 6.19 / 5.92 s, before 13.12 / 12.49 / 12.53 s, after 6.38 / 5.85 / 6.08 s;
- node counts are equal in all three arms (59,999).

HiGHS 1.16.1 on the same model (`mip_max_nodes = 55001`, one thread) restarts six times in the tree, at nodes 1,067, 2,675, 5,480, 9,780, 16,705 and 28,456, and logs "Model after restart has 4 rows" each time. Ours restarts after 1,394, 1,797, 3,494, 4,881, 8,577 and 14,818 nodes of each restarted search, so the restart frequency was not the cause.

The new counter `HighsRestartModelRowsMax` is the most model rows any restarted search started from; `test_highs_restart.py::test_restarted_model_keeps_its_rows_and_pools_every_carried_cut` pins it at the model's 4 rows. This is bound-changing on default settings wherever a restart's presolve reduced nothing: such a search now has the cuts in its pool instead of its rows. Not re-run on MIPLIB-38 here.

Carried pseudocosts are not rescaled by `col_scale`: HiGHS's `HighsPseudocostInitialization` copies them by original column index with no factor.
