# MINLP primal heuristics: build, validation and usage plan

Status: plan, 2026-12-06; tracked in #2441. Design reference:
`.crucible/wiki/methods/minlp-primal-heuristics.org` (SCIP 10.0.2 and Couenne
file:line citations, literature, discopt status per heuristic).

## Why, and what this plan does not require

#2431 measured 49 MINLPLib instances at 30 s: SCIP finds a feasible point on
49/49, discopt on 6-7/49. The heuristics below are the components SCIP and
Couenne use to find those points. They are built because they are
reference-solver components (CLAUDE.md "Port the idea"; §5 bar 2(a)), not because
a prior discopt measurement ranked them. The order below is a judgement; the
SCIP attribution run in step 0 may reorder it but does not gate it.

What *is* required is that each one is provably correct, cannot harm a
certificate, and can be used on its own. That is the rest of this document.

## Build order (one PR each)

0. Infrastructure: public API, result type, attribution, harnesses (below).
1. Rejected-point reuse: linear-shift repair (`cons_nonlinear.c`
   `proposeFeasibleSolution`) plus a shared sub-NLP start-point slot
   (`SCIPupdateStartpointHeurSubNlp`).
2. Undercover (`heur_undercover.c`), covering MIP and sub-MIP on the Rust MILP
   engine.
3. Nonconvex feasibility pump (D'Ambrosio et al. 2010; PADM penalty variant,
   Geissler et al. 2017). The current `feasibility_pump` is renamed to what it is
   (round-and-fix) with a deprecation alias.
4. NLP diving: propagation between steps, one-level backtracking, cover-first
   order (`heur_nlpdiving.c`).
5. MPEC heuristic for binary MINLP (`heur_mpec.c`).
6. Constraint-consensus multistart with clustering (`heur_multistart.c`).
7. DINS, GINS, crossover; then an ALNS bandit (`heur_alns.c`) over all LNS arms.

Out: fix-and-infer (SCIP disables it on nonlinear models). Shift-and-propagate was
out on the same grounds; #2471 added it to the early primal pass over the model's linear
rows only, where its contribution is measured (below, "#2471").

## Where each heuristic lives: Rust or Python

Heuristics exist in both languages today:

- **Rust, pure MILP.** `crates/discopt-core/src/bnb/milp_driver.rs` (RENS/RINS,
  randomised and central rounding, diving) and `bnb/feas_jump.rs` (HiGHS trivial
  points, Feasibility Jump), mostly HiGHS translations that run inside the Rust
  MILP search.
- **Python, MINLP.** `python/discopt/_relax/primal_heuristics.py` (sub-NLP,
  diving, RINS, RENS, local branching, multistart, round-and-fix pump, integer box
  search): each one fixes or restricts something, solves an NLP through POUNCE,
  and verifies the point, all of which is reached from Python.
- **The bridge.** The native spatial kernel calls a Python heuristic at a node
  through `PrimalHook` (`bnb/spatial_tree.rs`, #1522) and counts
  `n_primal_hook_calls` / `n_primal_hook_improvements`.

RINS and RENS on both sides are not duplicates: one builds a sub-MIP, the other a
sub-NLP or sub-MINLP.

The split is kept, by this rule:

1. **Rust: inner loops whose cost scales with nodes or iterations.** Rounding,
   propagation, Feasibility Jump, the shift arithmetic of a repair, consensus
   steps, covering problems. Every sub-MIP goes to the Rust MILP engine, which then
   applies its own Rust heuristics to that sub-MIP.
2. **Python: orchestration around NLP solves.** What to fix, when to call the
   sub-NLP, budgets, and assembling the result. A Python heuristic makes a few NLP
   calls, each far more expensive than the Python around it.
3. **Moving Python to Rust needs a measurement:** a profile on the native kernel
   route showing the hook crossing or the Python orchestration as a real share of
   the solve. Without one the code stays where it is.

What is unified is the **interface**, not the location: step 0's
`discopt.heuristics`, `HeuristicResult`, `heuristics=` keys and attribution cover
heuristics in both languages, and every point from either side goes through the
same `verify_point` gate before it is accepted.

Placement of the seven new heuristics:

- Rejected-point reuse :: Python decides and keeps the start-point slot; Rust
  computes the linear shift over the sparse Jacobian.
- Undercover :: Python orchestrates; Rust solves the covering MIP and the sub-MIP.
- Nonconvex feasibility pump :: Python alternates the projections; Rust solves
  the MILP projection; POUNCE the NLP projection.
- NLP diving :: Python runs the dive; Rust FBBT propagates between steps.
- MPEC :: Python only (a sequence of NLPs).
- Consensus multistart :: Python driver; the consensus step is a Rust or
  vectorised numpy kernel.
- DINS, GINS, crossover, ALNS :: Python, on the existing MINLP neighbourhoods.

## Step 0: infrastructure every heuristic uses

**Status (2026-12-06): built.** What exists, and where:

- `discopt.heuristics` (`python/discopt/heuristics.py`): `subnlp`,
  `fractional_diving`, `objective_diving`, `rins`, `local_branching`,
  `feasibility_pump`, `integer_local_search`, `continuous_multistart`,
  `feasibility_jump`, `trivial_points`, all with the common signature, all
  returning `HeuristicResult` through one `verify_point` gate (`_finish`).
  `available()` lists them. The last two call the Rust code the MILP driver
  runs (`feas_jump::feasibility_jump_rows` / `trivial_points_rows`) on a model's
  own rows; on a model that is not an LP/MILP they decline, so "the
  linearisation" variant is left to the heuristic that needs it (undercover).
- Attribution: `discopt._heuristic_ledger`. `@attributed(key)` on each
  `_relax.primal_heuristics` entry point counts `calls`/`wall`/`found` on every
  route; `_inject_incumbent(..., source=)` counts `offered`/`rejected`/
  `improvements` on the Python B&B; the native kernel's primal hook and the Rust
  MILP driver's pre-root heuristics (`PreRootHeurStats`, per-thread totals read
  as a difference across the solve) report into the same record.
  `Model.solve` publishes it as `solver_stats["heuristics"]`, with
  `incumbent_source` and `time_to_first_feasible`.
- Control: `Model.solve(heuristics={key: True | False | "auto"})`,
  `SolverTuning.heur_<key>`, `DISCOPT_HEUR_<KEY>`; keys in
  `solver_tuning.HEURISTIC_KEYS`. The switch travels as the ambient tuning, not
  as `tuning=`, because an explicit `tuning=` routes a solve off the native
  kernel; switching a heuristic must not change the route.
- Harnesses: `scripts/heuristic_panel.py` (SCIP `checkSol` on SCIP's own read
  of the `.nl` as the independent oracle) and
  `scripts/scip_heuristic_reference.py` (`--attribution`, `--heuristic NAME`).

The section below is the specification it was built to.

Today the heuristics live in the private `discopt._relax.primal_heuristics`
(the `primal_heuristics.ipynb` notebook imports from there), each has its own
signature and return shape, and a `SolveResult` does not say which heuristic
found the incumbent. Step 0 fixes all three before any new heuristic lands.

- **Public module `discopt.heuristics`.** One function per heuristic with a common
  signature: `heuristic(model, *, start=None, incumbent=None, time_limit=...,
  deterministic=False, seed=0, **options) -> HeuristicResult`. Existing
  heuristics (sub-NLP, diving, RINS, RENS, local branching, multistart, pump) are
  exposed through it as thin wrappers; the private functions keep working.
  The Rust MILP heuristics (Feasibility Jump, trivial points, rounding, RENS/RINS
  sub-MIPs) are exposed the same way through the Python bindings, applied to a
  model's MILP (or to the linearisation, where that is what the solve runs them
  on), so `heuristics.feasibility_jump(m)` and `heuristics.undercover(m)` have the
  same shape.
- **`HeuristicResult`:** `x` (dict by variable, plus flat), `objective`,
  `status` (`found` / `not_found` / `infeasible_proven` only where the
  heuristic actually proves it / `time_limit` / `declined` with a reason),
  `verified` (always the outcome of `validation.feasibility.verify_point` on
  the *declared* model; a point that fails is never returned as `found`),
  `stats` (time, NLP/MILP solves, sub-problem sizes, cover size, cycles, ...).
- **Attribution in `SolveResult.solver_stats["heuristics"]`:** per heuristic,
  calls, wall time, points found, points rejected by verification, incumbent
  improvements, and `incumbent_source` (the heuristic that produced the final
  incumbent) plus the time of the first feasible point. Rust heuristics report
  into the same record. The spatial tree already counts primal-hook calls and
  improvements; the MILP driver has only an on/off `heuristics` option and no
  per-heuristic counters, so step 0 adds them there and returns both through the
  bindings, so the attribution covers both languages. This is both a user
  feature and the instrument for every panel below.
- **In-solve control:** `Model.solve(heuristics=...)` taking a dict
  `{"undercover": True | False | "auto", ...}`, mirrored as `SolverTuning`
  fields, with a `DISCOPT_HEUR_<NAME>` env flag per heuristic for the §5
  A/B. `"auto"` means the default schedule. Unknown names raise.
- **Harnesses** (scripts, committed; output stays in the scratchpad):
  - `scripts/heuristic_panel.py <heuristic> names.txt out.jsonl`: runs one
    heuristic *standalone* on each instance (subprocess, per-item flush,
    asserts `discopt.__file__` and prints an executed count, exits non-zero on
    zero), and independently re-verifies every returned point (below).
  - `scripts/scip_heuristic_reference.py`: SCIP 10 on the same instances with
    every heuristic disabled except the one under test (`heuristics/<name>/freq`
    and the emphasis settings), plus the default-SCIP attribution run (which
    heuristic found SCIP's first and best solution, from its statistics). This
    gives each discopt heuristic a like-for-like reference success set.

## Validation: four layers per heuristic

Each heuristic PR carries all four. Layers 1-3 are tests in the PR; layer 4 is
the §5 graduation panel.

### Layer 1: soundness (non-negotiable)

A heuristic can only ever add an incumbent, so the risk is a false incumbent,
which would make every downstream bound and "optimal" claim wrong.

- Every point leaves the heuristic only through `verify_point` on the declared
  model (the pre-presolve evaluator snapshot, as `Model.solve` uses), and enters
  a solve only through `_screen_heuristic_incumbent` (user callbacks and lazy
  constraints honoured). No heuristic touches a bound, a cut or a node.
- **Independent oracle.** The panel script re-verifies each returned point with
  a second evaluator that does not share code with the heuristic's: the `.nl`
  re-read and evaluated row by row (and, for QPLIB, the reader's own
  quadratic form). A disagreement with `verified=True` is a failure.
- **Adversarial tests:** a heuristic whose internal sub-problem is wrong (a
  monkeypatched sub-NLP that returns an infeasible point; a sub-MIP that drops a
  row) must return `not_found`, never `found`. Points at tolerance edges,
  integer columns at x.5, NaN/inf from the evaluator.

### Layer 2: the algorithm does what the paper says

Correctness of the method itself, on instances small enough to check by hand or
by enumeration. Each heuristic defines its invariants; the first ones:

- **Linear-shift repair:** only variables that appear linearly in the violated
  rows move; a point whose violation is linear-repairable is repaired exactly
  (constructed cases); a point that is not is passed to the start-point slot,
  and the slot keeps the lower-violation point (SCIP's rule).
- **Undercover:** the computed cover is a valid cover. Check it two ways: walk
  the DAG with the cover fixed and assert every remaining row is linear, and
  check numerically that the Hessian of every row is zero on the sub-MIP's
  columns at random points. The cover is minimal on small enumerable cases.
  The sub-MIP is a restriction: every feasible point of it is feasible for the
  original (sampled).
- **Feasibility pump:** distance to the integer set is non-increasing between
  restarts; cycling is detected and perturbed; the paper's own small examples
  reproduce their reported behaviour.
- **NLP diving:** each dive step fixes one variable and stays inside the node
  box; backtracking explores the other side exactly once.
- **MPEC:** the regularised sequence converges to binaries on the
  complementarity examples in Schewe et al.
- **Consensus multistart:** each consensus step does not increase the maximum
  violation; clustering keeps one start per basin on separable test functions.
- **LNS arms:** each neighbourhood fixes exactly the set its definition names
  (DINS distance rule, GINS graph distance, crossover agreement set).

Each invariant test fails on the obvious wrong implementation (stated in the
test's docstring), so it is not vacuous.

### Layer 3: it finds points on the class it targets

- **Fixtures** are chosen from the step-0 SCIP attribution: corpus instances
  where SCIP's incumbent comes from that heuristic. At least one becomes a
  regression test: it fails before the PR (no feasible point within a
  deterministic work budget, `max_nodes` + `deterministic=True`) and passes
  after.
- **Standalone panel vs. SCIP alone:** `heuristic_panel.py` against
  `scip_heuristic_reference.py` on the class the heuristic targets (QPLIB
  bilinear and MIQCP for undercover; binary MINLP for MPEC; and so on). This is
  a success-set comparison, not a bit-exact replay. A large shortfall against
  SCIP's same heuristic is a bug to explain before merging, not a number to
  record.

### Layer 4: §5 graduation panel in the solve

Default-off flag until the corpus panel (in-repo corpus plus the #2431
49-instance set) passes both bars:

- **Bar 1, cert-clean:** `incorrect_count = 0`, no bound above its reference
  optimum, no certification regression, every incumbent independently verified.
  A heuristic is bound-neutral by construction, so a certified objective or
  bound that changes for any reason other than a better incumbent is a bug.
- **Bar 2, not harmful:** the measured risk is time taken from the tree. Report
  instances with a feasible point at 30 s, time to first feasible, primal
  integral, and node count and wall against the run-to-run spread. A cert-clean
  heuristic that is neutral still graduates under bar 2(a), since each is on in
  SCIP's default; one that measurably costs certified instances stays off and is
  documented in `flag-retirement-audit.md`.

A row is added to `docs/dev/flag-retirement-audit.md` in the PR that adds each
flag.

## How a user uses them

- **Inside a solve:** nothing to do once graduated. To switch one off or force
  one on: `m.solve(heuristics={"undercover": False})`. To see what ran:
  `r.solver_stats["heuristics"]`, including `incumbent_source`.
- **Standalone, to get a feasible point without a full solve:**

  ```python
  from discopt import heuristics
  h = heuristics.undercover(m, time_limit=10)
  if h.status == "found":          # h.verified is True whenever status is "found"
      r = m.solve(initial_solution=h.x)
  ```

- **Composing:** a `HeuristicResult.x` is accepted as `start=` or `incumbent=`
  by any other heuristic (RINS from an undercover point, sub-NLP from a pump
  point), and as `initial_solution=` by `Model.solve`.
- **Docs:** `docs/notebooks/primal_heuristics.ipynb` is rewritten against the
  public module, one section per heuristic with `{cite:p}` citations, and is
  extended in each heuristic's PR.

## Done means

Each heuristic is done when its PR has layers 1-3 passing, a regression fixture,
the public function and `heuristics=` key, attribution stats, a notebook
section, and a recorded layer-4 panel with its graduation decision. The plan is
done when all seven are graduated, retired with a recorded measurement, or kept
as documented opt-outs, and the #2431 49-instance count is re-measured.

## Status and measurements

### Item 1: linear-shift repair and the start-point slot (graduated 2026-12-06)

What landed:
- `crates/discopt-core/src/bnb/linear_shift.rs` holds the shift.
- `discopt.heuristics.linear_shift_repair` is the standalone function.
- `primal_heuristics.StartpointSlot` keeps one start point per solve.
- `complete_dependent_columns` recomputes a factorable lift's aux columns.
- ~~The key is `heuristics={"linear_shift_repair": ...}`, with the env flag
  `DISCOPT_HEUR_LINEAR_SHIFT_REPAIR`; `off` is the opt-out.~~ (retired 2026-12-30; see the note below)

  _Retired 2026-12-30: the native kernel seed stage, the only caller of this heuristic's in-solve entry point, was deleted in cc69dab7c, so `heuristics={"linear_shift_repair": ...}` was accepted and did nothing. The key, its env flag and the entry point are deleted and the key now raises (`solver_tuning.RETIRED_HEURISTIC_KEYS`); the standalone `discopt.heuristics.linear_shift_repair` stays. The measurements below are the record._

In a solve it runs once, in the native kernel's seed stage, on the NLP relaxation
point. A complete repair is a seed candidate, and the seed verifies it. A partial
repair goes to the slot and becomes the base the seed's sub-NLPs start from.

**Entry experiment (measured before the wiring).** On default 30 s solves of the
74-instance in-repo corpus, 57 points were rejected at heuristic gates (sub-NLP 52,
pump 4, one-hot dive 1); the shift repaired 0 of them. Rounded NLP relaxation points
on the same corpus: 34 already feasible, 1 repaired (st_miqp2, to its optimum 2.0),
39 not repairable. The native hook's node LP points: 0 of 37 repaired. So on the
corpus the class is the relaxation point, not the rejected points.

On 47 of the #2431 set (49 instances where discopt finds no point in 30 s and SCIP
finds one; the other two crashed mid-edit and were not re-run), the rounded
relaxation point was:
- already feasible on 5 (autocorr);
- repaired on 1 (autocorr_bern35-18);
- feasible after a partial repair on 1 (ghg_3veh);
- partly repaired and still infeasible on 39, most with hundreds of violated rows.

The 30 s solve had found a point on only 3 of them (bern35-18, bern50-13,
crossdock_15x7).

**A falsified assumption, fixed in this PR.** The first wiring ran the shift on the
kernel's model. That model is the factorable lift, and every aux-definition row a
rounded integer moves was violated with no shiftable column (autocorr_bern35-26:
6426 of 8279 rows). The shift now runs on the source model's columns, and the aux
columns are recomputed from their defining rows.

**Layer 1.** `scripts/heuristic_panel.py linear_shift_repair` checked every found
point with SCIP's `checkSol`:
- in-repo corpus: 18 found, 18 checked, 0 disagreements; rows were actually
  repaired on 6, and the other 12 were feasible after snapping;
- #2431 set: 6 found, 6 checked, 0 disagreements.

**Layer 3.** SCIP run with only `trysol` enabled
(`scip_heuristic_reference.py --heuristic trysol`) found a first solution on 7
corpus instances: alan, ex14_1_9, fac2, nvs15, prolog, st_miqp4 and st_testgr3.
discopt's standalone shift found 4 of them. On the #2431 set SCIP's trysol found 2
(supplychainr1_022020, unitcommit2), against discopt's 6 (autocorr).

The sets differ because the starting points differ: SCIP repairs the LP solutions
its enforcement rejects, discopt the rounded NLP relaxation point. SCIP's trysol
count is also inflated relative to discopt's. Its `.nl` reader moves a nonlinear
objective into an epigraph row, `f(x) - nlobjvar <= 0`, that the shift then repairs.
discopt keeps the objective out of the rows.

**Layer 4 (§5 panel).** Measured on commit `81fc482` plus the uncommitted
graduation edits: the in-repo corpus plus the #2431 set, 122 instances (`beuster`
is in both lists, counted once). ON vs OFF, 30 s, interleaved per instance, run
two at a time on a 4-core machine under heavy load (load average up to 14).
- **Bar 1:** cert-clean over 244 runs.
  - Every incumbent passes `verify_point` on a fresh model.
  - No bound past a `minlplib.solu` optimum, no false optimal.
  - Certified 59 vs 59, none lost.
- **Bar 2:**
  - Incumbents gained on 4 autocorr instances, credited to the shift:
    bern35-26, bern45-23, bern45-34 and bern55-28.
  - The shift ran on 76 instances, and its point was adopted on 12.
  - Where both arms have an incumbent: 67 the same, 1 better (cvxnonsep_psig30),
    1 marginally worse (autocorr_bern35-18, -30975.62 vs -30976.00).
  - Wall 2130 vs 2122 s in total; per-instance difference +0.06 s mean, 0.81 s sd.
- **Load artifacts:** the panel also showed blend480 and crossdock_15x7 gaining an
  incumbent and bchoco06 and casctanks losing one, with the shift finding nothing
  on any of the four. Re-run twice per arm at low load, each arm gave the same
  outcome on all four, so this was the load.
- **Key off vs `origin/main`:** node count and objective were identical on 72 of
  74 corpus instances (`max_nodes=100`, `deterministic=True`). The other two,
  tspn08 and heatexch_gen3, also vary between runs of `origin/main` itself (tspn08
  87–93 nodes, heatexch_gen3 3–7).

Decision: **graduated** (default ON). It is sound and helpful, and it is a component
SCIP runs by default.

Open, recorded for #2431 rather than fixed here: on autocorr_bern35-26 the seed
stage starts 18.8 s into a 30 s solve, and the relaxation NLP on the lift takes
another 10 s. On the source model the same relaxation solves in 0.7 s
(bern35-18). The shift's point therefore arrives at 28.5 s.

### Item 2: Undercover (graduated 2026-12-06)

What landed:
- `python/discopt/_relax/undercover.py`, written from Berthold and Gleixner (Math. Program. 144, 2014; no SCIP source translated). It has four parts:
  - **The covering MIP** is read from the expression DAG and solved on the Rust MILP engine.
  - **Fix-and-propagate** fixes the cover one column at a time. The Rust interval FBBT (`fbbt_until` on a per-box `ModelRepr`) runs after each fixing. A refuted value is replaced by the other rounding, then by a box bound (one backtracking level).
  - **The exact sub-MIP** is solved on the Rust engine. A cover that fixes every column makes the propagated fixing itself the candidate.
  - **A post-NLP** is solved from the sub-MIP's integers.
- `discopt.heuristics.undercover` is the standalone function. Its fixing alternatives are the start point, then `incumbent=`.
- In the solve, the native kernel's seed stage offers its candidates after the linear-shift repair. It runs on the source model, with lift completion, and has one fixing alternative: the relaxation point, since no incumbent exists yet.

Measurements (commit `9989795`; `bd210ad` gives identical results on 7 instances checked; 30 s per instance, scripts in the scratchpad, not the repo):
- **Layer 1 (SCIP `checkSol` oracle, `scripts/heuristic_panel.py undercover`):**
  - In-repo corpus: 53 of 74 found, 53 checked, 0 disagreements.
  - #2431 49-instance set: 7 of 49 found, 7 checked, 0 disagreements.
  - Before fix-and-propagate the corpus count was 22. tspn05, tspn08, tspn10 and tspn12 failed there on degree rows that only the fixed binaries reach. Before the all-fixed-cover change, nvs12 and nvs13 declined.
- **Layer 3 (SCIP running undercover alone, `scripts/scip_heuristic_reference.py --heuristic undercover`):**
  - SCIP's undercover found 7 of 74 on the corpus and 9 of 49 on the 49-instance set.
  - Every corpus instance SCIP's undercover finds, ours finds too, except **casctanks**. There our fixing is refuted by propagation in 0.6 s. The cover is 140 of 300 candidate columns; SCIP allows 6 backtracks.
  - Not like for like: SCIP runs undercover inside its tree, and we run the standalone heuristic.
- **Layer 4 (§5 panel):** 122 instances (the in-repo corpus plus the #2431 set), ON vs OFF, interleaved per instance, two at a time.
  - **Coverage.** 240 runs had a result. autocorr_bern45-34 and autocorr_bern55-28 hit the harness's 300 s process timeout in **both** arms.
  - **Cert-clean.** No bound past a known optimum, no false optimal, no unverified incumbent.
  - **Certification.** 60 certified ON vs 59 OFF (tspn10 gained, none lost).
  - **Incumbents.** One gained (qapw), none lost.
  - **When it fired.** Undercover ran on 63 instances, and its point improved the incumbent on 25. It was the final incumbent's source on 7: tspn05, tspn08, st_e13, st_e38, nvs09, sfacloc2_3_95 and crossdock_15x7.
  - **Better incumbents ON:** autocorr_bern35-26, crossdock_15x7, sfacloc2_3_95 and tspn10.
  - **Worse incumbents ON:** autocorr_bern45-23, blend480 and heatexch_gen2.
    - On autocorr_bern45-23 and heatexch_gen2, undercover was never called.
    - On blend480 it ran 0.12 s and found nothing. Two interleaved low-load re-runs gave −0.31 and −0.86 OFF, and −0.86 and −1.81 ON. That is run-to-run spread, not the heuristic.
  - **Wall.** 2248.6 s ON vs 2243.9 s OFF, a mean per-instance difference of +0.04 s (sd 4.25).

Open, recorded for graduation follow-up rather than fixed here:
- **Deterministic budget (resolved in the PR).** The in-solve budget is the seed stage's `min(3 s, remaining)` slice, routed through `solver._role2_budget` (#912/#1187). Under `deterministic=True` the 3 s carve is dropped for the role-1 time left. The sub-MIP's node cap (`max_nodes`) and the FBBT iteration cap then decide the work (the covering MIP has no cap of its own; it is small, one binary per nonlinear column), and the wall clock stops it only when the caller's `time_limit` binds. The FBBT `time_limit_ms` uses `_root_presolve.fbbt_budget_ms`, the same conversion root FBBT uses (review of #2449; the `test_912`/`test_1153` ratchets caught the first spelling).
- **Backtracking depth.** casctanks is the one corpus instance SCIP's undercover finds and ours does not. Deeper backtracking (SCIP's `maxbacktracks`) is the next step there.

### Item 3: nonconvex feasibility pump (graduated 2026-12-07)

What landed:
- `python/discopt/_relax/nonconvex_pump.py` is written from D'Ambrosio, Frangioni, Liberti and Lodi (SEA 2010, LNCS 6049; no source code exists to translate). It alternates two projections:
  - **(P1), the NLP projection,** is the 2-norm distance to the last integer point over every row of the model, with integrality dropped. It is solved on POUNCE through a wrapper that replaces only the objective and its Hessian.
  - **(P2), the MILP projection,** is the 1-norm distance to the last NLP point over the McCormick relaxation, with the integers integral, on the Rust MILP engine. A binary's distance term is linear; a general integer gets an auxiliary column.
  - **(P1fix)** fixes every MILP point's integers and solves the rest (`subnlp`). The pump stops at the first verified point.
  - **Differences from the paper.**
    - The paper's (P2) uses OA cuts of the rows it can certify convex, so it ignores every nonconvex row. Ours uses the McCormick relaxation, which is valid for all rows.
    - The paper solves (P1) with a multistart; ours makes one local solve.
    - The paper prevents cycling with a tabu list enforced through a CPLEX callback. Ours uses a no-good cut plus a perturbation, described next.
- **Cycles and restarts.** Every MILP point is remembered. A repeat is a *cycle*: its binary part is excluded by a no-good cut and the point is perturbed by the Fischetti et al. flip rule; general integers step by one. A projection that comes no closer to the integer set is a *stall*, and the pump restarts, cutting that assignment. An integral NLP point is not trusted either: a local projection can end integral but infeasible (heatexch_gen1/2 did on the first panel). It goes through (P1fix), and when that fails it is cut and the pump goes on.
- **Instruments.** `PumpStats.trace` records, per iteration, the two distances and the event that restarted the pump. `assignments`, `excluded` and `perturbed` support the cycling invariants.
- **Rename.** The old `feasibility_pump` is renamed `round_and_fix`, which is what it does: it never projects. The old name remains a deprecated alias for the function, the public heuristic, the `heuristics=` key and `DISCOPT_HEUR_FEASIBILITY_PUMP`, each raising a `DeprecationWarning`.
- **In the solve,** the native kernel's seed stage offers the pump's candidates after Undercover, on the source model with lift completion. It has a `min(3 s, remaining)` role-2 budget. Under `deterministic=True` that budget is the root's remaining time (`_role2_budget` returns the role-1 time left since #1371), not `None`. The pump's work is bounded by counts: `MAX_ITERATIONS` (50) and a 500-node / 5% gap cap per MILP projection (`MILP_PROJECTION_MAX_NODES`, `MILP_PROJECTION_GAP`). The clock can only end it early. (An earlier version of this line said the budget is `None` under `deterministic`; that was wrong, and the review of jkitchin/discopt#2453 caught it.)
- **Projection cap, measured.** With the engine defaults, the projections' node counts over 122 instances had a median of 2, a p90 of 282 and a maximum of 1480, and 81 of 373 projections were cut off by the wall. With the cap, the standalone pump found 77 instances instead of 74. It lost autocorr_bern35-26 and gained crossdock_15x7, crudeoil_li01, crudeoil_pooling_ct4 and p_ball_30b_5p_3d_h. p90 nodes fell from 287 to 83, and total wall went from 1531 s to 1556 s.
- **The pump does not close the seed's fallback gates.** The LP pump (#2436) and the seed integer local search run only while `_seed_yielded == 0`. The pump's points are not counted there, so it adds a source without suppressing those two. Linear-shift repair and Undercover still count; #2456 measured whether they should (below).

Measurements (30 s per instance; scripts and output in the scratchpad, not the repo; standalone panels on `56bb165`, the §5 panel on `2f5ed13`, which supersedes the `fdd2de0` panel; see below):
- **Layer 1 (SCIP `checkSol` oracle, `scripts/heuristic_panel.py`):**

  | set | nonconvex_pump | round_and_fix | disagreements |
  |---|---|---|---|
  | in-repo corpus (74) | 52 found | 49 found | 0 |
  | #2431 set (49) | 22 found | 11 found | 0 |

  - The pump declines when there is no integer column (12 on the corpus).
  - On the 49 set, 15 instances decline because the relaxation build was aborted at the deadline.
  - The pump finds 14 corpus instances that round-and-fix misses, among them casctanks, fac2, nvs03, nvs05 and tanksize.
- **Layer 2 (the paper's invariants, `test_2441_nonconvex_pump.py`):**
  - Between restarts, the distance strictly decreases.
  - A cycle is detected exactly when the MILP point repeats a visited point, and each one is perturbed.
  - A cut assignment never returns.
  - The distance objective matches finite differences.
  - The L1 objective is exact on a binary's two values.
- **Paper's own examples.**
  - Table 1 of the paper lists 39 in-repo corpus instances on which its pump found a point. Ours finds 38; it misses tls2, which ends at the iteration cap. The 36 instances under 0.3 s are pinned in the test.
  - The paper's Table 3 (numerical problems) lists nvs05, 4stufen and beuster. Ours finds nvs05; the other two hit the time limit.
- **Layer 3 (SCIP `feaspump` alone, `scripts/scip_heuristic_reference.py --heuristic feaspump`; SCIP's pump is the MIP pump on the LP relaxation):**
  - Corpus: SCIP's pump found 7. Ours finds all 7, plus 45 it does not.
  - 49 set: SCIP's pump found 4; ours finds 1 of them (qapw) plus 21 it does not. It misses carton7 (deadline) and crudeoil_lee2_05/09, where the relaxation build was aborted at the deadline (#2436 measured one NLP relaxation solve there at over 10 s).
- **Layer 4 (§5 panel, on `2f5ed13`):** 122 instances (the in-repo corpus plus the #2431 set), ON vs OFF, interleaved per instance, two at a time. This reruns the `fdd2de0` panel after two in-solve changes from the PR review: the projection node cap, and the pump's points no longer closing the seed's fallback gates.
  - **Coverage.** 240 runs had a result. autocorr_bern45-34 and autocorr_bern55-28 hit the harness's 300 s process timeout in **both** arms, as in item 2's panel and the first run of this one.
  - **Cert-clean.** No bound past a known optimum, no false optimal, no unverified incumbent.
  - **Certification.** 1 gained (tspn10), none lost.
  - **Incumbents.** 8 gained: blend146, casctanks, crudeoil_lee1_06, crudeoil_lee2_05, crudeoil_pooling_ct2, crudeoil_pooling_ct4, kport40 and unitcommit2. None lost.
  - **When it fired.** The pump ran on 64 instances, improved the incumbent on 21, and was the final incumbent's source on 14. These counts come after the ledger fix in the same PR. The first panel's "60 / 18 / 13" were lower bounds: a heuristic called inside a nested `Model.solve` (kport40's route) had its record replaced by the outer MILP engine's totals.
  - **Better incumbents ON:** crudeoil_pooling_ct1, sfacloc2_3_95 and tspn10.
  - **Worse incumbents ON:**
    - **autocorr_bern45-23 and autocorr_bern35-26 are spread.** Both arms take their incumbent from linear-shift repair. In two interleaved reruns per arm, run alone, the ON values fall between the OFF values (45-23: ON −84768.6 / −84765.2, OFF −84770.5 / −84717.9).
    - **supplychainr1_022020 depends on load** (4.25e6 ON vs 3.66e6 OFF in the panel). Run alone, ON reaches 3.66e6 in 2 of 2 runs, the same as OFF. The OFF incumbent is the LP pump's seed point; the ledger reports it as `tree`, see #2456. The seed window is a fixed 12 s (`_NATIVE_SEED_HEURISTIC_S`), and the LP pump gets half of what is left after the earlier sources. The likely cause, not instrumented in the panel: with two solves on four cores, the ON arm's pump (0.75 s) and a slower root (first feasible at 17.6 s vs 16.1 s alone) leave the LP pump too little of the window.
    - **Retraction.** The first panel's reading, "from the pump's point the tree does not reach the point the OFF tree finds", was wrong. #2143's root-pump skip was ruled out as well: the result was the same with `DISCOPT_ROOT_PUMP_SKIP_WITH_INCUMBENT=0`, 4/4 runs per arm. The cause was the pump's yield closing the LP pump's `_seed_yielded == 0` gate, which is fixed. `test_the_pumps_points_do_not_close_the_seeds_fallback_gates` pins it.
  - **Wall.** 2188.2 s ON vs 2180.3 s OFF, a mean per-instance difference of +0.07 s (sd 3.4).
  - **Verdict.** Both bars pass (cert-clean; helpful on incumbents, neutral on wall). The pump graduated default ON in the same PR; `off` / `DISCOPT_HEUR_NONCONVEX_PUMP=0` opts out.
  - **First panel (`fdd2de0`, superseded).** 10 incumbents gained, 1 lost (oil, spread), tspn10 certified, wall −0.01 s (sd 1.21).

**#2456: seed gates and seed attribution (fixed in the same PR).**
- **Attribution.** Six native-seed sources yielded without naming themselves: the enumeration and rounding sub-NLPs, the GDP-config sub-NLP, the LP pump, the seed ILS and the continuous multistart. The consumer therefore never recorded their offers, and their points were reported as `tree`, which is how supplychainr1's LP-pump point was mislabelled. Each now yields through `_seed_emit`. `test_every_seed_candidate_carries_its_source` pins it; without the fix it fails on the 0- and 4-integer models.
  - **Bound-neutral.** The ledger is write-only in the solve. On the 56 instances certified in under 10 s, status, objective and node count are identical to the untagged build, except tspn05 (17/19 nodes) and tspn08 (89–99 nodes). Three interleaved runs each show both varying run to run on the old build as well.
- **Gates.** Over the 123 instances at 30 s, linear-shift never closed the LP-pump or ILS gate alone. Undercover closed one on 7: crossdock_15x7, nvs13, nvs21, sfacloc2_3_95, tspn08, tspn10 and tspn12.
  - Exempting Undercover there (two interleaved runs per arm) changed no incumbent and no certification. The LP pump found a point on the four sfacloc/tspn instances, and the ILS ran on the other three, but neither beat the existing incumbent.
  - The costs were node-count churn (crossdock_15x7 6→3, nvs13 19→23, nvs21 13→7) and wall (nvs21 0.6→1.1 s).
  - The issue's kill criterion held, so the gate stays as it is for these two, with the measurement recorded at the gate. The pump keeps its exemption, on the supplychainr1 loss.
  - A quality gate ("is the best seed point good enough?") would duplicate the consumer's existing rule, which closes the generator when a point attains the root bound.

Open, recorded for follow-up rather than fixed here:
- **Relaxation build at the deadline.** 15 instances on the 49 set decline because `build_milp_relaxation` is aborted at the pump's deadline. Building the relaxation once per solve and sharing it with the LP pump would remove that cost.
- **General-integer cycling.** No-good cuts cover binaries only. A pure general-integer model cycles until the perturbation escapes or the iteration cap. The paper's tabu list (rejecting tabu assignments inside the MILP search) would need a MILP-engine callback.

### Item 4: NLP diving (graduated 2026-12-08)

What landed:
- `python/discopt/_relax/nlp_diving.py` is a derived work of SCIP 10.0.2 `heur_nlpdiving.c` (Apache-2.0, `THIRD_PARTY_NOTICES.md`). It is a port of the dive loop, not of SCIP's data structures:
  - **Probing tree.** A stack of boxes, with one bound change per depth.
  - **Propagation.** `SCIPpropagateProbing` becomes discopt's Rust interval FBBT, Undercover's `_BoxPropagator`. It gained `trial_bounds` (one bound, not a fixing) and `reset` (a backtrack target). Undercover's `trial` is now `trial_bounds(j, v, v)`, with unchanged behaviour.
  - **Probing LP.** It is the McCormick relaxation over the root box, with its structural column bounds narrowed to the dive's box. That is still a relaxation of the smaller box. It is solved cold on the Rust simplex.
  - **What is ported verbatim.** SCIP's defaults: `varselrule 'd'` with the `'f'` fallback, `fixquot 0.2`, `maxfeasnlps 10`, one-level backtracking with `fixquot` halving, `prefercover`, the roundable shortcut, and the NLP iteration budget (310 on a first call). Also the scores of `chooseDoubleVar` and `chooseFracVar`, including SCIP's `bestcandmayround` update and the random tie at a fractionality of 0.01.
  - **Changes from SCIP.**
    - Locks are structural: a column a row holds nonlinearly is locked both ways.
    - The cover is Undercover's.
    - The sub-MIP (`solvesubmip`, off in SCIP's defaults) is not ported.
- **An integral NLP point is re-solved before it is offered.** Its integers are fixed and the continuous columns solved (`subnlp`), and the snapped point is offered only when that fails. SCIP keeps the NLP's values (integral within its feastol); discopt's gate snaps the integers.
  - The first standalone panel measured the snap moving an equality with ~1e4 terms by 6.4e-6 (nvs01) and 2.9e-5 (nvs05). `verify_point`, which scales its tolerance, accepted both; SCIP's absolute `checkSol` rejected both: **2 layer-1 disagreements**.
  - Fixed, they are 0. `test_integral_points_pass_scips_absolute_check` is the regression fixture: it fails on the snapped point and passes after the fix.
  - Offering only the re-solved point matters: on nvs05 the snapped point is 3e-9 cheaper, so a best-objective consumer would have taken it.
- **In the solve,** the native kernel's seed offers the dive's candidates after the LP feasibility pump (the panel below explains why not earlier), on the source model with lift completion. The dive gets a `min(3 s, remaining)` role-2 budget, and SCIP's iteration budget and depth rule bound it by counts as well. Like the pump, it does not count toward `_seed_yielded`. ~~The key is `heuristics={"nlp_diving": ...}` / `DISCOPT_HEUR_NLP_DIVING`, default ON since the panel below; `off` / `=0` opts out.~~ (retired 2026-12-30; see the note below)

  _Retired 2026-12-30: the native kernel seed stage, the only caller of this heuristic's in-solve entry point, was deleted in cc69dab7c, so `heuristics={"nlp_diving": ...}` was accepted and did nothing. The key, its env flag and the entry point are deleted and the key now raises (`solver_tuning.RETIRED_HEURISTIC_KEYS`); the standalone `discopt.heuristics.nlp_diving` stays. The measurements below are the record._

Measurements (30 s per instance; output in the scratchpad, not the repo; standalone on `031cac0`, with the warm probing LP):
- **Layer 1 (SCIP `checkSol` oracle):**

  | set | nlp_diving | fractional_diving | disagreements |
  |---|---|---|---|
  | in-repo corpus (74) | 49 found | 39 found | 0 |
  | #2431 set (49) | 6 found | 3 found | 0 |

  - The dive declines on the 12 corpus instances with no integer column. Of the 13 others that find nothing, 6 end in a cutoff with no backtrack left, 5 have no feasible NLP relaxation, 1 hits the iteration limit and 1 the deadline.
  - It finds 11 corpus instances that fractional diving misses: ex1225, ex1226, fac2, m3, nvs01, nvs02, nvs05, nvs07, nvs14, st_testgr3 and tanksize.
  - Fractional diving finds one it misses: cvxnonsep_nsig30 (below).
  - On the 38 found by both, the dive is better on 8 and worse on 8.
  - Total standalone wall is 118 s vs 71 s on the corpus, and 960 s vs 724 s on the 49 set.
  - On the 49 set, 21 dives end in a cutoff and 19 at the deadline. Building the McCormick relaxation is the cost there: 12.7 s on p_ball_30b_5p_3d_h.
- **Probing LP warm start (`031cac0`).** On `635b5d3` each step solved the probing LP cold, at 0.50 s per step on p_ball_30b_5p_3d_h, and the dive hit the 30 s deadline. It now starts from the previous basis with SCIP's 100-pivot cap, and the same dive ends in 10 s. `test_warm_probing_lp_matches_a_cold_solve` checks that the warm optimum equals a cold solve's.
- **Layer 2 (SCIP's invariants, `test_2441_nlp_diving.py`):**
  - Every bound change names one integer column and a side inside the node box.
  - Each step changes one column; a backtrack's retry is one more.
  - Backtracking imposes the complementary side of the remembered change on the same column, once. nvs03 refutes `lb = 5`, backtracks, takes `ub = 4` and finds its point.
  - The selection scores match SCIP's formulas by hand.
  - Model bounds are restored.
- **Layer 3 (SCIP `nlpdiving` alone, `scripts/scip_heuristic_reference.py --heuristic nlpdiving`):**
  - Corpus: SCIP called it on 19 instances and it found a point on 7 (contvar, cvxnonsep_nsig30, flay03m, m3, nvs05, tspn08, tspn12). Ours finds 6 of the 7, plus 43 more.
  - The miss, cvxnonsep_nsig30, is the iteration budget. Our dive takes 23 NLP solves and 317 POUNCE iterations, against SCIP's first-call budget of 310, so the last solve gets the minimum 10 iterations and stops short. With any budget of at least 317 the same dive finds 130.65; SCIP finds it in one call with Ipopt. The default stays SCIP's: the budget is the port's, and raising it to pass one instance is what CLAUDE.md §2 rules out.
  - 49 set: SCIP called it on 26 instances and found a point on 2. Ours finds neither, plus 6 SCIP does not.
    - **chp_shorttermplan2b** ends in a cutoff after 5 NLP solves (310 iterations). SCIP needed 4 calls, at tree nodes.
    - **p_ball_30b_5p_3d_h** ends in a cutoff at depth 144 after one backtrack: column 481 is refuted at both 0 and 1. The earlier fixings, mostly binaries rounded to 0, had already made an assignment row infeasible. Interval FBBT does not see that until the row has one free column left; SCIP's set-partitioning and clique propagation sees it earlier.
    - Both are differences in propagation strength and in where the dive starts (SCIP dives from a tree node, ours from the root). Neither is a defect of the port.
- **Layer 4 (§5 panel).** ON vs OFF inside `Model.solve(time_limit=30)` on 120 instances (the in-repo corpus plus the #2431 set), interleaved per instance, 2 in parallel. autocorr_bern45-34 and autocorr_bern55-28 return no result in either arm.
  - **First panel, on `031cac0`, with the dive ahead of the LP pump.** Cert-clean: no bound past its optimum, no false optimal, every incumbent verified. No certificate gained or lost.
    - It showed 4 incumbents lost (crudeoil_lee3_05, crudeoil_pooling_ct2, crudeoil_pooling_ct4, qapw) and 6 worse. Each was rerun alone, 2 runs per arm, interleaved. On crudeoil_lee3_05, crudeoil_pooling_ct4 and qapw, ON and OFF are equal in all 4 runs; on crudeoil_pooling_ct2 one ON run is worse (9000 vs 8878.5), and the dive did not run in it. Those are spread.
    - **supplychainr1_022020 was a real regression:** 4277282 ON vs 3661847 OFF in 2 of 2 runs alone. The dive ran about 2 s and found nothing. That time came out of the fixed 12 s seed window ahead of the LP feasibility pump, whose budget is half of what is left. The pump then stopped short of the point it finds with OFF.
    - **The fix (`b1fc8cb`):** the dive runs after the LP pump, which is also where SCIP runs it (after the LP plunge). Run alone, supplychainr1_022020 then gives 3661847 ON, from the LP pump, as OFF does.
  - **Graduation panel, on `b1fc8cb`.** Cert-clean over 240 runs. Certificates: none gained, none lost.
    - Incumbents: none gained. One lost, crudeoil_pooling_ct4: OFF found 13149 at 22.8 s, from the nonconvex pump. The dive did not run in the ON arm, so that arm executed OFF's code. In the 4 runs alone above, neither arm found a point there. It is spread.
    - Objective differences: better on 1 (autocorr_bern45-23) and worse on 1 (autocorr_bern35-26), both from `linear_shift_repair` in both arms. They are spread.
    - The dive ran on 44 instances and improved the incumbent on 3: nvs04, nvs08 and nvs21. It gave the final incumbent on nvs04 and nvs08.
    - Wall: 2226.4 s ON vs 2222.6 s OFF; mean +0.03 s per instance, sd 0.79.
  - **Decision: graduated, default ON, under bar 2(a).** The dive is cert-clean and neutral, and SCIP runs `nlpdiving` by default (`HEUR_FREQ` 10). ~~`heuristics={"nlp_diving": False}` / `DISCOPT_HEUR_NLP_DIVING=0` opts out.~~ The key was retired 2026-12-30 (see the "Retired 2026-12-30" note above): the dict key now raises, and `DISCOPT_HEUR_NLP_DIVING=0` warns and does nothing.

### Item 5: MPEC heuristic (graduated 2026-12-08)

What landed:
- `python/discopt/_relax/mpec_heuristic.py` is a derived work of SCIP 10.0.2 `heur_mpec.c` (Schewe and Schmidt 2019; Apache-2.0, `THIRD_PARTY_NOTICES.md`).
  - **The method.** Each binary's integrality is written as the complementarity `z(1-z) = 0` and relaxed to the Scholtes row `z - z^2 <= theta`. A sequence of NLPs drives `theta` down by `sigma`.
  - **The regularized NLP.** It is a wrapper evaluator (`_ScholtesEvaluator`) over the model's own evaluator. It appends an objective-cutoff row and one Scholtes row per unfixed binary, with exact Jacobian and Hessian entries (finite-difference checked). It is solved by POUNCE through `constraint_bounds`.
  - **What is ported verbatim.**
    - SCIP's defaults: `inittheta 0.125`, `sigma 0.5`, `maxiter 100`, `maxnlpiter 500`, `mingapleft 0.05`, `subnlptrigger 1e-3`, `maxnlpcost 1e8`, `minimprove 0.01`, and the NLP feasibility tolerance divided by 10.
    - The state machine:
      - a feasible, binary-integral point is offered and the run stops;
      - a feasible point becomes the next start, `theta` shrinks and fixings are released;
      - "infeasible with the regularization satisfied" stops the run;
      - otherwise the violated binaries are re-initialised at the opposite rounding, and on the next failure they are fixed there;
      - the sub-NLP runs once, when the largest binary violation falls below `subnlptrigger` or the cost budget is spent.
    - The cutoff row, `min(UB - 1e-6, (1-minimprove)UB + minimprove LB)`.
    - The decline rules: general integers, no binaries, SOS.
    - The cost estimate, `iterations * cost_per_iteration * n_binaries`, with expressions counted in SCIP's canonical form (below).
  - **Changes from SCIP.**
    - **The start point** is the NLP relaxation, not SCIP's LP solution. The native kernel's seed has no LP solution at the point the heuristic runs.
    - **An integral NLP point is polished.** As in item 4, its binaries are fixed and the continuous columns solved before it is offered.
    - **Status mapping.** Ipopt statuses are mapped the way SCIP's `nlpi_ipopt.cpp` maps them. A POUNCE "maximum iterations" result counts as feasible only when the point passes `verify_point`.
    - **It runs once,** in the seed. SCIP calls it every 50 nodes (`HEUR_FREQ 50`, after the LP).
- **In the solve,** the native kernel's seed offers MPEC's candidates after NLP diving, on the source model with lift completion. It gets a `min(3 s, remaining)` role-2 budget. Like the other seed heuristics, it does not count toward `_seed_yielded`. ~~The key is `heuristics={"mpec": ...}` / `DISCOPT_HEUR_MPEC`, default ON since the panel below; `off` / `=0` opts out.~~ (retired 2026-12-30; see the note below)

  _Retired 2026-12-30: the native kernel seed stage, the only caller of this heuristic's in-solve entry point, was deleted in cc69dab7c, so `heuristics={"mpec": ...}` was accepted and did nothing. The key, its env flag and the entry point are deleted and the key now raises (`solver_tuning.RETIRED_HEURISTIC_KEYS`); the standalone `discopt.heuristics.mpec` stays. The measurements below are the record._
- **The public entry point** is `discopt.heuristics.mpec(model, start=, incumbent=, time_limit=, **options)`. Its options are SCIP's parameters, and an unknown option raises `TypeError`.

**Entry experiment (§4).**
- **Hypothesis.** The port finds verified points on binary MINLPs, including some the existing heuristics miss.
- **Kill criterion.** Stop on any SCIP `checkSol` disagreement, or if the port finds fewer than half of what SCIP's `mpec` alone finds on the corpus.
- **Result: passed.** On the first standalone run (30 s per instance), MPEC found:
  - 27 of 37 binary-only corpus instances;
  - 11 of 46 binary-only instances on the 49 set;
  - with 0 disagreements.
- For comparison, the other standalone heuristics on the same instances (corpus / 49 set): Undercover 21/7, nonconvex pump 28/21, NLP diving 26/6, fractional diving 21/3.
- MPEC alone finds autocorr_bern45-23. Only MPEC and Undercover find heatexch_gen2 and autocorr_bern35-26.

Measurements (30 s per instance; output in the scratchpad, not the repo):
- **Layer 1 (SCIP `checkSol` oracle), standalone on `f900fa9`:**

  | set | found | not found | time limit | declined | disagreements |
  |---|---|---|---|---|---|
  | in-repo corpus (74) | 27 | 9 | 1 | 37 (12 have no binary, 25 have a general integer) | 0 |
  | #2431 set (49) | 11 | 16 | 19 | 3 | 0 |

  - Total standalone wall is 121 s on the corpus and 873 s on the 49 set; the longest single run is 34.4 s.
  - On the 49 set's failures, the stops are:
    - the cost budget: 15;
    - the deadline: 12, mostly the NLP-relaxation start using the whole 30 s;
    - an NLP that is neither solved nor feasible: 4;
    - infeasible with the regularization satisfied: 3;
    - a fixing that did not resolve the violation: 1.
  - ghg_3veh, found on the first run, is lost on `f900fa9`. This is the cost-estimate change, not spread:
    - the old literal count (8016 per iteration) spent the budget after one NLP and triggered the sub-NLP, which found the point;
    - the canonical count (5283) leaves budget, so the run takes a second NLP, which returns neither solved nor feasible, and SCIP's state machine stops there.
- **Layer 2 (Schewe and Schmidt's invariants, `test_2441_mpec.py`):**
  - Every regularized NLP carries one Scholtes row per unfixed binary, at the current `theta`.
  - `theta` follows `inittheta * sigma^k`.
  - A converged point lies inside the Scholtes set.
  - A scripted backend drives each branch of the state machine: re-init, fix, release after a feasible fixed solve, stop on infeasible with the regularization satisfied, stop on an unknown status, the cost-budget sub-NLP trigger, and an integral point offered.
  - Fixed binaries are not regularized, and the model is not modified.
- **Layer 3 (SCIP `mpec` alone, `scripts/scip_heuristic_reference.py --heuristic mpec`):**
  - **Corpus: SCIP 25 of 37, ours 27; both find 20.**
    - Ours only: ex1221, ex1222, ex1226, heatexch_gen2, st_miqp1, st_miqp5 and st_test1. SCIP did not call MPEC on most of these; on heatexch_gen2 it failed in 11 calls.
    - SCIP only:
      - **4stufen:** our NLP-relaxation start evaluates to NaN (POUNCE `Invalid_Number`).
      - **hda:** ours is locally infeasible from the relaxation start. SCIP found its point on its first call, from the LP solution.
      - **clay0303hfsg** (9 calls), **heatexch_gen1** (6 calls) and **casctanks:** SCIP found these at tree nodes, on repeated calls.
  - **49 set: SCIP 9 of 46, ours 11; both find 5** (chp_shorttermplan2b, ghg_3veh, oil, sfacloc2_3_95, unitcommit2).
    - Ours only: four autocorr instances, nuclear14a and transswitch0039r.
    - SCIP only: blend146, crudeoil_lee1_06, p_ball_30b_5p_2d_h and p_ball_30b_5p_3d_h. On the two p_ball instances, the cost budget is spent after about 100 POUNCE iterations; Ipopt takes fewer iterations per NLP there.
  - The differences are the start point (LP solution vs NLP relaxation), the NLP solver (Ipopt vs POUNCE) and SCIP's repeated in-tree calls. None is a defect of the port. The budget stays SCIP's, as in item 4.
- **Two fixes from the standalone panels:**
  - **The sub-NLP's time.** waterno2_18 ran 125.9 s at a 30 s limit: the sub-NLP's bound refutation (FBBT) ran to the solve's deadline rather than the time left. MPEC now calls the sub-NLP with `bound_refutation=True` inside its own budget, and the run ends at 34.6 s. The regression test is `test_the_subnlp_refutation_stays_inside_the_time_left`.
  - **The cost estimate.** The first version counted the literal binary expression tree. SCIP counts the canonical form: constants are not nodes, a sum is one node, and negation and scalar products fold. The estimate for p_ball_30b_5p_3d_h falls from 21353 to 11903 per iteration. The regression test pins `(2 - x/(0.5+0.5z))^2` at 6 nodes.
- **Layer 4 (§5 panel), on `1b961a8` (item 4's graduated dive merged in).** ON vs OFF inside `Model.solve(time_limit=30)` on 122 instances (the in-repo corpus plus the #2431 set), interleaved per instance, 2 in parallel. autocorr_bern45-34 and autocorr_bern55-28 have no ON result: both ON runs hit the 300 s process timeout in the minutes after a container restart, while OFF finished. Rerun alone in parallel, autocorr_bern45-34 finishes in 34 s in both arms with the same incumbent (0.0, from `linear_shift_repair`), and MPEC is not called in either. The timeouts were load.
  - Cert-clean over 240 runs: no bound past its optimum, no false optimal, every incumbent verified. Certificates: none gained, none lost.
  - Incumbents: none gained. One lost, blend146: OFF found 29.104 at 15.8 s, from the tree. MPEC did not run in that ON arm, so the arm executed OFF's code. Rerun alone, 2 runs per arm, interleaved, both arms find 29.104 in all 4 runs. It is spread.
  - Objective differences: better on 1 (autocorr_bern45-23, from `linear_shift_repair` in both arms), worse on none.
  - MPEC ran on 31 instances and improved the incumbent on none. Inside the solve the seed's earlier sources already hold a point on the instances where it finds one.
  - Wall: 2243.6 s ON vs 2241.9 s OFF; mean +0.01 s per instance, sd 2.24.
  - **Decision: graduated, default ON, under bar 2(a).** It is cert-clean and neutral, and SCIP runs `heur_mpec` by default (`HEUR_FREQ 50`). It adopted no incumbent here because it runs once in the seed; SCIP's repeated in-tree calls are where its standalone advantage (layer 3) would show, and that placement is the change that would make it pay. ~~`heuristics={"mpec": False}` / `DISCOPT_HEUR_MPEC=0` opts out.~~ The key was retired 2026-12-30 (see the "Retired 2026-12-30" note above): the dict key now raises, and `DISCOPT_HEUR_MPEC=0` warns and does nothing.

### Item 6: constraint-consensus multistart (graduated 2026-12-08)

What landed:
- `python/discopt/_relax/consensus_multistart.py` is a derived work of SCIP 10.0.2 `heur_multistart.c` (Apache-2.0, `THIRD_PARTY_NOTICES.md`). It ports SCIP's four steps onto discopt's NLP evaluator and sub-NLP heuristic:
  - **Sample** `nrndpoints` (100) points in the box, `maxboundsize` (2e4) standing in for an infinite bound, with SCIP's objective filter (`f(x) <= 0.95 f*`) when an incumbent is given.
  - **Constraint consensus** (Chinneck 2004): each violated row proposes `-v_i / ||grad g_i||^2 * grad g_i`, the point moves by the sum divided by the number of violated differentiable rows and is clipped to the box. SCIP's stopping rules are ported verbatim: `maxiter` 300; every `minimpriter` (10) steps, stop when `minfeas <= -1e4` or it improved by less than `minimprfac` (0.05) relatively; a vanishing gradient ends the point; the gradient-cost limit `gradlimit` (5e6, a linear column costs 1 and an expression node 3) ends the loop over points.
  - **Filter and cluster**: sort by `minfeas`, cut at the first infeasible point at or below 1.05 times the shifted geometric mean (or `-1e4`); greedy clusters by SCIP's relative distance, `maxreldist` 0.15, at most `maxncluster` 3.
  - **One sub-NLP per cluster mean** (`subnlp`, integers rounded and fixed).
  - **Changes from SCIP.** numpy's generator with SCIP's seed 131 (not SCIP's points); the objective is a function, not an epigraph row the consensus also pushes; one sparse Jacobian per step instead of one expression gradient per violated row (same step; the gradient budget is still charged per violated row); nearest rounding of the cluster mean (SCIP's fallback when lock rounding fails); a wall-clock deadline on top of SCIP's work limits; the standalone call first tightens the box with discopt's Rust FBBT (SCIP samples the root's propagated box; in the solve the presolved box is passed in).
- **Where it runs.** SCIP runs it once at the root (`HEUR_FREQ 0`) and, with `onlynlps = TRUE`, only on problems without integer variables. discopt runs it in the same class: in the native kernel's seed (pure-continuous branch) and at the Python tree's root, in both places ahead of the stratified `continuous_multistart`, which still runs. The seed gives it a `min(4 s, remaining)` role-2 budget; its work is bounded by SCIP's counts as well (at most 100 points, 300 steps each, the gradient-cost limit and three sub-NLPs). `only_nlps=False` runs it on integer models standalone.
- The key is `heuristics={"consensus_multistart": ...}` / `DISCOPT_HEUR_CONSENSUS_MULTISTART`. It was added default OFF and graduated default ON after the panel below; `off` / `=0` opts out.

**Entry experiment (§4), on `0ed53a3`'s module before the solve wiring.** Pure-continuous nonconvex instances: 60 drawn from MINLPLib's `instancedata.csv` (no integers, `convex=False`, 2-300 columns, a primal bound, `.nl` available; `random.seed(2441)`) plus the in-repo corpus's 12 continuous instances, 70 after overlap. Each instance in its own process, three arms in turn, 12 s each (the seed window): A = `continuous_multistart` as the seed calls it (`min(64, max(16, 2n))` stratified starts), B = `consensus_multistart` with SCIP's defaults, B0 = B without the consensus (`max_iter=0`). Every point checked by `verify_point`.
- **Hypothesis**, written before the run: B finds a verified point as often as A with far fewer NLP solves, and a better point on some instances. **Kill criterion:** B finds fewer instances than A *and* is strictly better (rel 1e-4) on fewer than 3; it is then recorded and not wired ahead of A.

  | arm | found | at the MINLPLib reference | NLP solves (total / median) | wall (total / median) |
  |---|---|---|---|---|
  | A `continuous_multistart` | 66/70 | 60 | 2107 / 20 | 216.5 s / 0.68 s |
  | B `consensus_multistart` | 55/70 | 45 | 147 / 3 | 30.3 s / 0.26 s |
  | B0 (no consensus) | 53/70 | 45 | 153 / 3 | 7.8 s / 0.04 s |

  - **As a replacement it is falsified**: A is strictly better on 22 instances, B on 3. 15 of B's misses end with no useful point: every sample stays at `minfeas <= -1e4`, because a column with an infinite or very wide bound is sampled across 2e4 (haverly, water, launch, wastewater*, ...). The stratified sampler of A clips such boxes far tighter.
  - **As a complement it meets the bar exactly**: strictly better than A on 3 (powerflow0014p, powerflow0039p, qp3). On both powerflow instances A spent the whole 12 s on 4-6 starts without a point; B found the best known point (8082.58169, 41869.0515) in 0.2 s and 1.1 s. On qp3 B reached the optimum 0.000809 where A stopped at 0.001065 after 64 starts. B's wall never exceeded 3.1 s (polygon25).
  - **The consensus itself** (Chinneck's claim) holds on discopt's rows: it raised the median `minfeas` of the samples on 63 of 70 instances, the samples satisfying every row went from 512 to 2204 of 6286, and the instances with at least one such sample from 9 to 28. It does **not** carry the sub-NLP result: B vs B0 is better on 5, worse on 4, and B0 finds the same three points A misses. The gain over A comes from SCIP's design as a whole (cluster means of many cheap samples, few NLPs), not from the consensus step alone.
  - Decision: wired as a complement, ahead of `continuous_multistart` (cheap, and on the powerflow instances A's starts consume the window), default OFF pending layer 4 (since graduated; see layer 4).

Measurements (30 s per instance; output in the scratchpad, not the repo; standalone on `85c155d`):
- **Layer 1 (SCIP `checkSol` oracle, `scripts/heuristic_panel.py`, which gained `--option KEY=VALUE`):**

  | set | consensus_multistart | `only_nlps=False` | disagreements |
  |---|---|---|---|
  | pure-continuous set (69 SCIP reads; ann_fermentation_tanh has `tanh`, which SCIP's `.nl` reader rejects) | 54 found | - | 0 |
  | in-repo corpus (74) | 6 found, 62 declined (integers) | 48 found | 0 |
  | #2431 set (49) | 49 declined (all have integers) | 0 found | 0 |

  - Every miss on the continuous set is "no useful point" (15), above.
  - Total standalone wall: 26.2 s on the 69, 2.8 s on the corpus.
- **Layer 2 (the paper's and SCIP's invariants, `test_2441_consensus_multistart.py`):**
  - One step lands a point exactly on a single violated linear row (the feasibility vector is exact for linear rows), and a step is the average of the violated rows' projections, hand-computed; the rhs side moves against the gradient, the lhs side along it.
  - On a feasible linear system the consensus reaches a feasible point; points never leave the box.
  - A vanishing gradient ends the point after charging its row; a point still at `-1e4` after 10 steps is abandoned after exactly 11 moves; the gradient limit stops the loop over points.
  - Sampling respects the box, rounds integers and replaces infinite bounds; the objective filter and the `3 n` draw cap; the geometric-mean filter, SCIP's relative distance and the greedy clusters match hand computation; at most `maxncluster` sub-NLPs; runs are deterministic.
  - On a nonconvex model the consensus raises the number of samples satisfying every row.
- **Layer 3 (SCIP `multistart` alone, `scripts/scip_heuristic_reference.py --heuristic multistart --freq 0`, SCIP's root-only default):** on the 69, SCIP's multistart found a point on 47 and was SCIP's first solution there (SCIP found another way, or never called it, on the rest: it was not called on 9). Ours finds 54: 43 of SCIP's 47 plus 11 more (7 of them where SCIP never called multistart). It misses 4 SCIP finds: ex7_3_1, ex8_5_3, haverly and prolog, all "no useful point" on the FBBT box; SCIP samples a box its presolve has tightened further. Inside the solve, with the presolved box, ours finds haverly and ex8_5_3 (3 points each). At the MINLPLib reference: ours 45, SCIP's first multistart point 34. Median wall 0.26 s vs SCIP's 0.07 s.
- **Regression fixture.** `test_regression_powerflow0014p_finds_the_best_known_point` (MINLPLib `powerflow0014p`, vendored under `python/tests/data/issue_2441/`): the heuristic reaches the best known 8082.58169 with at most 3 sub-NLPs; `continuous_multistart` found nothing there in 12 s. Before this change the function did not exist.
- **Layer 4 (§5 panel), on `1b961a8` (this branch merged onto item 4's graduated `nlp_diving`, so the in-solve wiring is measured on top of it).** ON vs OFF, 30 s, every instance in its own process, at most two solves at a time: 178 instances (the in-repo corpus, the #2431 set and the pure-continuous set), 356 runs. autocorr_bern45-34 and autocorr_bern55-28 time out in both arms.
  - **Cert-clean**: no incorrect status, no bound above its reference, no incumbent failing verification. Certification gained 0, lost 0.
  - **Incumbents**: gained 1 (crudeoil_lee3_05), lost 1 (crudeoil_pooling_ct4). Both have integers, so the heuristic never ran on them (`onlynlps`); in both the point that differs comes from `nonconvex_pump` at about 20 s: load and run-to-run spread, not this change. Better ON on 1 (autocorr_bern35-26), worse ON on 1 (autocorr_bern45-23, a `linear_shift_repair` point, the spread recorded under item 3). The heuristic does not run on any of these four.
  - **Where it ran**: it fired on 59 instances, found a verified point on 48, its point was adopted as an incumbent on 21, and it is the final incumbent's source on 4 (st_phex, st_e11, ex6_2_12, st_m1; same objective as OFF). On powerflow0014p, powerflow0039p and qp3, the entry experiment's three, both arms end at the same incumbent from `native_nlp_primal`: the in-solve route already reaches the point that standalone `continuous_multistart` missed.
  - **Wall**: 2914.6 s ON vs 2892.6 s OFF in all; mean per-instance difference +0.12 s (sd 0.56), +0.25 s (sd 0.47) on the 59 where it fired. Time to first feasible on those 59: median +0.007 s.
  - **Decision: graduated, default ON, under bar 2(a).** It is cert-clean and neutral (no incumbent or certificate moves that it caused, wall within spread), and SCIP runs `multistart` by default (`heuristics/multistart/freq` = 0, root only, `onlynlps` TRUE; checked on SCIP 10.0.2). `heuristics={"consensus_multistart": False}` / `DISCOPT_HEUR_CONSENSUS_MULTISTART=0` opts out. The crudeoil pair was not rerun in isolation; the evidence that it is noise is that the heuristic is not called on models with integers.

Open, recorded for follow-up rather than fixed here:
- **Wide boxes.** SCIP's `maxboundsize` (2e4) and `MINFEAS` (-1e4) together discard every sample on a model whose box is wide; that is 15 of the 69 continuous instances. A sampling box tied to the model's scale is the obvious change, but it is a change to SCIP's design and needs its own measurement against the faithful port recorded here.

### #2471: early primal pass before setup (graduated 2026-12-08)

What landed:
- `python/discopt/_early_primal.py` runs before `solve_model`, so before the classification, presolve and relaxation builds that use the whole limit on the #2469 set before any finder runs. Its budget is `min(5 s, 10% of the limit)`, and at most half of what is left. Candidates over the model's linear rows: the zero, lower and upper points, a lock point, Feasibility Jump (the HiGHS port), and two new Rust fix-and-propagate dives over the HiGHS `Domain` port (`crates/discopt-core/src/bnb/fix_propagate.rs`, `_rust.fix_and_propagate_rows`): a clique dive and shift-and-propagate (Berthold and Hendel 2015). When none verifies, each is polished by a sub-NLP with the integers fixed.
- Every point goes through `verify_point` on the declared model before it counts. A verified point seeds the native kernel, is injected at the end of the Python tree's root, and is adopted when the route returns no incumbent, under the #1440 rules: never over an infeasibility proof, and the status is never upgraded.
- The pass declines on a model whose rows and objective are all linear (the MILP engine runs its own trivial points and Feasibility Jump) and on a continuous model with no nonlinear row.
- Standalone as `discopt.heuristics.early_primal`.
- **Pump.** The issue also asked for a bounded feasibility pump. It is not in this pass: the LP pump (#2436) and the nonconvex pump (#2441 item 3) already run in the native kernel's seed stage, and both need the relaxation build this pass runs ahead of. An early pump was not measured.

Found while building it, fixed in the same PR:
- **Deep models.** The pass runs before `solve_model`'s deep-recursion guard; pedigree_ex1058 raised `RecursionError` in `_poly_expand`. The pass now gets the same headroom (`_run_with_deep_recursion` above `_DEEP_SOLVE_DEPTH_GATE`), and the recursive `_collect_square_sum` became iterative (bit-identical on the reference walk, pinned in the test).
- **Budget overrun.** The polish's sub-NLP ran its node-FBBT refutation with no deadline: 78 s inside a 3 s budget on waste, 102 s on waterno2_24. It now passes `bound_refutation=True` (the #2431 kernel-seed precedent) and takes half of what is left, since the refutation and the NLP each run up to `time_budget`. On the 22 slowest instances the pass then stayed within 3.14 s.
- **Models outside the panel's population.** Turning the default ON failed 20 smoke tests the corpus panel could not reach. A model with no variables (#1385) crashed `linear_rows`, and models with no Rust repr (an opaque `CustomCall`, an ndarray subscript) raised from `model_to_repr`. The pass now declines on both, the way `_arena_tape.prepare_arena_tape` declines an unrepresentable model. The non-slow suite found a third: with no NLP backend installed (POUNCE and cyipopt both absent) the polish's `subnlp` raised `ImportError` and crashed the solve; the pass now skips the polish there and keeps its candidates. None of the three reaches a panel instance (each is a `.nl` model with a repr, run with POUNCE), so the panel on `0c24169` stands for the final commit. The #2421 routing tests reach their no-seed path by stubbing the kernel seed and the probe hook, and now switch the pass off too, since it is a third seed source.
- **MILPs with vectorized rows (found by CI on the PR).** The row scan cannot read an array-valued linear row (`A @ x <= b`), so the pass's LP/MILP decline took the NN big-M oracles of `test_nn_lp_bigm` and `test_relu_icnn` for MINLPs and polished them with sub-NLPs. Every polish failed, at 0.75 s per solve, on models the MILP route solves in 0.4 s; the two tests ran 29 s and 44 s against 6 s and 9 s OFF. The decline now follows `classify_problem`, as the solve's routing does, and the two tests run 3.9 s and 7.1 s ON vs 4.5 s and 7.4 s OFF. Two hypotheses were falsified on the way and dropped: that the failed fixings are LP-infeasible over the linear rows (an LP check would refute them; all 8 were feasible, in 2 to 7 ms), and that polishing each integer fixing once would recover the time (it halved the overhead, but over the 41 panel instances whose point came from a polish it would have lost heatexch_gen1, and once the misclassification was fixed it had nothing left to fix).
- **Evaluator build.** When `Model.solve` passes no verification snapshot (or standalone), the pass builds its own evaluator, which is not interruptible (telecomsp_metro: 3.0 s of a 3 s budget). The pass now stops after a build that used its budget. `linear_rows`' objective quadratic form is read before the first deadline check as well. **Retracted (2026-12-08):** an earlier version of this bullet said that read is small on every panel instance. It is not: on pb351535 (an MIQP with a dense objective) `objective_quadratic_form` takes 1.7 s standalone, and `linear_rows` takes 1.6 to 2.8 s of the 3 s budget inside a solve. The pass still finds its clique point there in 2.1 s, but the read is not interruptible and is charged to the budget.
- **Set-up charged to the pass's budget (found re-running the panel on the merged head).** `Model.solve` set the pass's deadline and then sized the model's deepest body (`_max_expr_node_count`, for the recursion headroom), and the pass then called `classify_problem` for its LP / QP / MILP decline. Both are memoised and computed by the solve anyway, but their first calls are slow on a large model, and they ran on the pass's clock: on pb351535, 0.9 s and 2.0 s of a 3 s budget. The pass then found nothing on the pb302*/pb351* MIQPs, where it had found a point before. The solve now computes both before it sets the deadline; the total wall is unchanged, since the later calls are cache hits (pb302055: classification 3.0 s in the pass ON, the same 2.9 s in `Model.solve` OFF). pb351535 then gets its full 3.0 s and finds its clique point in 2.1 s. The regression test makes both first calls slow and asserts the pass starts with its whole budget.
- **`deterministic`.** The pass's polish runs to its own wall budget, and the pass runs before `solve_model` publishes `deterministic`, so the role-2 helpers (`_role2_deadline_inf`) cannot make it inert. Under `deterministic=True` / `DISCOPT_DETERMINISTIC` it does not run, rather than make the tree a function of machine speed; #912's inventory records its deadline as a residual gate (27 → 28). Running it there needs its candidates and polish budgeted by operation counts.
- **Known limit, not fixed.** On telecomsp_metro the polish's NLP ran 9.9 s with `max_wall_time=1`: POUNCE reports `TIME_LIMIT` at iteration 0, so its first KKT setup (4284 columns, 271k Jacobian nonzeros) is not interruptible. The solve still ends at its limit (30.3 s), and neither arm finds a point there. Every sub-NLP caller has the same exposure.

Measurements (30 s per instance; scripts and output in the scratchpad, not the repo):
- **Entry experiment (before building).** Over the 181 instances with no point at 30 s, the candidates alone found a verified point on 76. By family (an instance can count for several): Feasibility Jump 38, trivial 36, clique 36, shift 35, lock 27. First to find: trivial 36, Feasibility Jump 28, clique 12. Shift found on 35 but was never first or the only source.
- **§5 panel, on `0c24169`.** 273 instances (the 74-file in-repo corpus, the 181-instance no-point set and 19 more from the #2431 set), ON vs OFF interleaved per instance, three at a time, every incumbent re-verified on a fresh parse.
  - **Cert-clean** over 546 runs: no bound past a known optimum, no false optimal, no unverified incumbent, no certification lost. Certified 60 = 60.
  - **Incumbents** 88 → 145: 57 gained, 0 lost. On the no-point set 8 → 61, against the issue's kill line of 15.
  - **Objective.** Same on 85, better ON on 2 (autocorr_bern35-26, autocorr_bern45-23), worse on 1 (heatexch_gen2, 699070 vs 652339): the pass found nothing there, so the difference is the tree's run-to-run spread with up to 3 s less time.
  - **Time to first incumbent**, median: 1.47 s → 0.72 s over all instances with a point; 1.47 s → 0.18 s on the 54 with a point in both arms.
  - **Solve wall** +0.13 s mean per instance (sd 1.67); total 6823 s OFF, 6857 s ON. Pass wall median 0.74 s, p90 3.03 s, max 13.4 s (telecomsp_metro, above).
  - **Where the seed went.** The pass found a point on 121; the result adopted it on 47, the native kernel was seeded on 28, the tree injected it on 3.
  - **Verdict.** Both bars pass (cert-clean; helpful on incumbents, neutral on wall). The pass graduated default ON in the same PR; `heuristics={"early_primal": False}` / `DISCOPT_HEUR_EARLY_PRIMAL=off` opts out.
  - **Retraction.** The first panel on this branch (before the two fixes above) reported "wall mean +1.34 s, sd 7.29". That figure is not a measurement of the pass: the harness's wall included its own fresh re-parse and verify, which only an arm with an incumbent pays (about 30 s on densitymod), and it included the two overruns fixed above. The panel above records the solve's wall separately.
- **Re-run on the merged head (`a174c02`), the 181-instance no-point set.** Since `0c24169`, NLP diving, MPEC and consensus multistart joined the kernel seed default ON and #2473 uncapped the kernel's node budget, so the OFF arm is stronger. Same protocol (30 s, ON vs OFF interleaved, three at a time, every incumbent re-verified on a fresh parse).
  - **Cert-clean** over 362 runs: 0 problems; neither arm certified any of the 181.
  - **Incumbents** 11 → 61: 51 gained, 1 lost, against the kill line of 15.
  - **The loss, gabriel01, is spread, not the pass.** OFF found its point (22.394, from the tree at about 10 s) in 5 of 6 runs; ON found none in its panel run or two repeats, nor at 33 s or 40 s limits. The pass finds nothing there. With the pass reached but returning at once (no work), the solve found the point 1 time in 3, and in the `0c24169` panel gabriel01 was one of the pass's gains. The tree's find on this instance depends on timing.
  - **Objective** where both arms have a point (10): the same on 8, better ON on 1 (transswitch0014r, 8197 vs 8366), worse ON on 1 (nuclear25b, -1.0538 vs -1.0844, where the pass found nothing and the tree ran with up to 3 s less).
  - **Time to first incumbent**, median: 18.1 s OFF (n=7) vs 2.5 s ON (n=59).
  - **Solve wall** ON − OFF: mean +0.35 s per instance, median +0.04 s, sd 2.08; total 5682 s OFF, 5745 s ON. It splits by whether the pass found a point. Where it found none (126), −0.05 s mean. Where it found one (55), +1.26 s mean, and that is the cost of having an incumbent, not of the pass. `Model.solve`'s post-route incumbent repair (#1537, through `AffineEvaluator.try_build`, #1743) walks the whole objective twice to decide its degree, after the limit: on pb302055 the post-route phase took 6.9 s OFF (no incumbent) and 13.8 s ON (pass's point adopted), on pb351575 5.6 s and 10.5 s. The OFF arm pays the same whenever its own search finds a point. That walk is not budgeted and not memoised; it is a follow-up outside this pass.
  - **Where the seed went.** The pass found a point on 55; the result adopted it on 46, the native kernel was seeded on 6, the tree injected it on 1.
  - **Compared with `e37c05b`** (the same set, before the budget fix above): 10 → 51 there, 41 gained and 0 lost. Here 12 instances joined the gained set and 2 left it (net +10). On 11 of the 12 the pass itself now finds the point and found none on `e37c05b`: the six pb302*/pb351* MIQPs, chp_shorttermplan2a, eg_disc_s, optmass, pooling_sppb5tp and pooling_sppc3tp. The twelfth, watertreatnd_flow, got its point from another source. Of the 2 that left, transswitch0014r has a point in both arms now (better ON), and supplychainp1_053050 has none in either.
  - **Verdict.** Unchanged: both bars still pass on the merged head (cert-clean; well above the kill line on incumbents; neutral on wall except the incumbent repair's cost above).
- **Ablation.** The pass alone (standalone, its own evaluator, 3 s budget) on the 121 instances where it found a point in the panel, full and with one family removed (484 runs, 0 failures, every point re-verified on a fresh parse). The full pass found 115.
  - Without Feasibility Jump: 8 lost (crossdock_15x8, ex1225, gasprod_sarawak81, p_ball_10b_5p_4d_h, pooling_sppa9pq, pooling_sppa9stp, pooling_sppa9tp, supplychainp1_053050).
  - Without the clique dive: 2 lost (product, qapw). It is the source on 31.
  - Without shift-and-propagate: 0 lost. It is the source on 3, and another candidate covers each. It stays under CLAUDE.md §5 bar 2(a): SCIP runs `shiftandpropagate` by default (SCIP is the reference this plan tracks), and this is that component, written from the paper. Its cost is one Rust dive over rows the clique dive has already propagated, plus its polish (second in `_POLISH_ORDER`), which runs only when no candidate verified as is. Its marginal value on this population is zero, recorded so the next reader does not take it for measured. What would change that: a population where the dive is measurably harmful (it delays a polish that would have found the point), which would retire it; or one where it is the only source, which would make it helpful.
  - Sources of the full pass: zero point 37, clique + polish 21, Feasibility Jump 18, lock + polish 10, clique 10, Feasibility Jump + polish 6, lower 5, shift 3, lower + polish 3, lock 1, upper + polish 1.
### #2493: binary-product rows, the model's starting point and a last-resort MILP in the early pass

What landed (`python/discopt/_early_primal.py`, on top of #2471):
- **Binary-product rows.** A row whose quadratic terms all multiply two binary columns is linearized exactly and joins the rows Feasibility Jump, the dives and the MILP read: one auxiliary column `y` in `[0, 1]` per distinct product `x_i x_j`, with `y <= x_i`, `y <= x_j`, `y >= x_i + x_j - 1`, and `x_i x_i = x_i`. At a binary point the product rows force `y = x_i x_j`, so the linearized row holds exactly when the model's row does (pinned over every assignment in `test_2493_early_primal_rows.py`). SCIP's nonlinear handler does the same reformulation in presolve by default (`constraints/nonlinear/reformbinprods`). Here it only widens the rows the heuristics see. The scan runs after the linear rows, so it can never cut them short, and it stops at half of the time left.
- **The model's declared starting point** (`Model._initial_point`, a `.nl` file's `x` segment or `set_initial_point`) is the first candidate and the last polish. It is not a warm start (#1225's reason for keeping one out of the solve still holds); it becomes an incumbent only if `verify_point` accepts it, as SCIP tries a solution it is handed.
- **Last-resort MILP point.** When no candidate and no polish verifies, HiGHS solves a MILP over the same rows with their integrality, minimising the objective's linear part, and stops at its first incumbent (`mip_max_improving_sols = 1`). Its point is verified, and polished when it does not verify. It runs last, so the pass is unchanged wherever it already found a point, and it is skipped without `highspy`.

Diagnosis of the four instances (each candidate verified on the declared model):
- **arki0011** (continuous, 19314 columns): the file's start point verifies as is at -224086.46, the best known value. SCIP's first point, "other solutions" at 0.0 s, is that point. discopt's route (a single local NLP) timed out with no point.
- **telecomsp_metro**: all 3528 nonlinear rows are quadratic in binaries. The pass read only the 1550 linear rows, and its integer points violated the rest (the polishes ran 15 to 20 s and failed). Over the linearized rows (88200 products), Feasibility Jump finds a verified point in 0.7 s and shift-and-propagate one in 0.6 s.
- **crudeoil_lee2_09**: over its linear rows the dives propagate to infeasibility in 0.01 s, also when started from the LP optimum or the file's start point, and Feasibility Jump finds nothing in 5 s. A prototype linear-row feasibility pump found nothing in 20 s. HiGHS's first incumbent of the linear-rows MILP (1.4 s standalone) verifies as is at 90.0, so the nonlinear rows were never the obstacle. With a zero objective the first incumbent violated a nonlinear row, so the objective's linear part is kept. Before the MILP candidate, the merged head found this point in about half the runs, in both arms: `nonconvex_pump`, in the heuristics-first phase, found it at 9.08 s of a 9.00 s phase or not at all. Standalone that pump spends 19.6 s of 20 s in one POUNCE solve of the relaxed NLP (its starting point), the cost #2436 recorded on the `crudeoil_lee*` family. In the solve, the pass now finds it in 1.7 s, in 3 of 3 runs, and the route is `native-spatial` in each (the kernel is seeded).
- **gabriel02** (pooling MIQCP; the binaries enter linearly, the balance rows are bilinear in continuous columns): not fixed. The integer assignment is the obstacle, not the polish. With the integers of MINLPLib's best known point fixed and the continuous part zeroed, the sub-NLP reaches a verified 30.59, but no integer point the pass can build is polishable. Tried and recorded as negative results:
  - the first incumbent of the linear-rows MILP;
  - the first one to three incumbents of the McCormick-relaxation MILP (0.5 to 1.5 s each);
  - the McCormick-LP pump of #2436 (32 polishes in 10 s);
  - 60 rounds of linear-rows MILP plus a no-good cut on the binaries (61 s, no polishable assignment).

  A linear-row feasibility pump (HiGHS, objective-only re-solves) found one at 14.6 s, far past the pass's budget. SCIP's first point there comes from ALNS sub-MIPs at 17 s: a tree-search heuristic, not a root one.
  - **The assignments are infeasible, not merely hard to polish.** With the first linear-rows MILP assignment's 71 integers fixed, discopt's global solve returns `infeasible` (60 s limit). The polishes end in POUNCE `ERROR` or `ITERATION_LIMIT`, never in a refutation; starting them from zero, from the midpoint or from the MILP's continuous values changes nothing (24 polishes over 8 assignments).
  - **No registered standalone heuristic finds a point in 20 s:** `nlp_diving`, `fractional_diving`, `objective_diving`, `undercover`, `round_and_fix`, `integer_local_search`, `linear_rounding` or `nonconvex_pump` (`alns` and `rins` need an incumbent).
  - **RENS does find one, but only through tree search.** The NLP relaxation solves in 0.34 s with 21 of 71 integers fractional. Fixing the other 50, discopt's own solve of the sub-MINLP ends `optimal` at 30.87 (verified on the original model, best known 39.61) with a 30 s limit, and has no point at limits of 3, 6 or 10 s. 40 rounds of the MILP candidate with no-good cuts inside the same RENS box found no polishable assignment. A RENS-at-root heuristic with a sub-MINLP (SCIP's `heur_rens`, root only, on by default) is the faithful next step for this class, but its sub-solve cost does not fit a pre-setup pass; it belongs in the tree's root heuristics.

Measurements (30 s per instance; output in the scratchpad, not the repo):
- **§5 panel** with `flag_onoff_corpus_panel.py`, its arms switched by package rather than flag. OFF imported a copy of the tree with main's `_early_primal.py`, ON the branch with all three changes. Every child recorded `discopt.__file__` and a marker unique to the change; on all 78 rows the marker was absent OFF and present ON. The in-repo corpus (74) plus the four instances; arms interleaved, two solves at a time, load gate 3.5.
  - **Cert-clean**: 0 instances with a problem, 0 errors, 141 incumbent feasibility checks executed. Certified 59 OFF, 60 ON: tspn10 gained, none lost.
  - **tspn10 is spread.** Both versions of the pass give it the same seed (`clique+subnlp`, 386.36), and OFF re-run alone certified it twice (22.2 s, 20.3 s); the panel's OFF run stopped at the limit under load. The same holds for the node-count differences among instances certified in both arms (cvxnonsep_nsig30 3211/3463, cvxnonsep_psig30 3939/4313, tspn05 17/19, tspn08 97/107): every one gets the same seed from both versions of the pass. cvxnonsep_psig30's start point verifies (30030) but is worse than the lower-bound point (300), so the seed is unchanged.
  - **Incumbents**: gained 3, lost 0. The three are arki0011 (-224086.46, the best known value), crudeoil_lee2_09 (90.0; the optimum is 101.17) and telecomsp_metro (186808000; the best known value is 8176400). Where both arms have one (69), the objective is the same on 68; tspn10 differs only because ON certified.
  - **Wall** ON - OFF: mean -0.01 s per instance, median +0.01 s, sd 0.95; total 730 s OFF, 729 s ON. arki0011 ran 34.1 s ON vs 31.5 s OFF; this matches the post-route incumbent repair, which runs whenever a solve has a point (recorded under #2471). The breakdown was not measured here.
  - **The other large wall differences are load.** chance (0.3 s OFF, 1.6 s ON), nvs10 (0.4 s, 1.6 s) and wallfix (36.1 s, 38.5 s) get the same pass in both versions, except that nvs10's declared start point (-102.4) now beats the zero point. Interleaved, one process at a time, three repetitions each: chance 0.3 s in all six runs; nvs10 0.4 to 0.7 s OFF and 0.4 s ON, with the same certified objective. On tanksize, where no candidate verifies, the MILP candidate runs and finds nothing, and the pass takes 1.45 s instead of 1.09 s (median of 3, standalone): the cost of the last resort where it fails, within the pass's budget.
  - **Verdict.** Both bars pass: cert-clean, and helpful (three incumbents gained, nothing lost, wall within spread). It ships default ON inside the graduated `early_primal` key, which already opts out (`heuristics={"early_primal": False}`).
  - An earlier panel on the branch, before the MILP candidate, gave the same verdict with two gains (arki0011, telecomsp_metro), wall +0.07 s mean (sd 0.85).
- **#2493's own bar** ("a verified point on a clear majority" of its four) is met: 3 of 4 in the panel and in repeat runs. gabriel02, above, is fixed by RENS in the heuristics-first phase, below: 4 of 4.

**RENS as a heuristics-first step, aimed at gabriel02: entry experiment (2026-12-10; its "not built" decision is retracted below).** On gabriel02, a cheap RENS variant finds a verified point (21.66) in 0.86 s. That variant takes the shared NLP-relaxation start, fixes the integers that are integral there, restricts the fractional ones to {floor, ceil}, then runs `linear_rounding` inside that box.
- **Hypothesis, stated before measuring:** this step, added to `_HEUR_FIRST_SCHEDULE`, finds points the phase misses on a class, not just on gabriel02.
- **Kill criterion, set in advance:** the step must find a verified point where the phase finds none on at least 5 population instances besides gabriel02.
- **Population:** the 207 instances of #2469's lists, 178 of them with integers. Both arms ran per instance at 30 s:
  - the phase arm ran `_heur_first_point`;
  - the RENS arm ran the step inside the phase's budget, with SCIP's `minfixingrate` 0.5 gate;
  - every RENS point was re-verified on a freshly read model.
- **Result: the criterion fails.**
  - The phase found 102 points and RENS found 18, 16 of them on the same instances. The 2 RENS-only instances are gabriel02 and deb8: 1 besides gabriel02.
  - The fixing-rate gate turned away 143 of the 178.
  - RENS wall time was 1.36 s median where it ran.
- **Exploratory, post hoc:** the same step without the gate, on those 143 instances.
  - It found 68 points at a median of 5.1 s per instance, more than half the phase's 9 s budget.
  - Only 2 were not found by the phase: crudeoil_lee3_05 and crudeoil_pooling_ct2. This branch's early pass already finds crudeoil_pooling_ct2 (`milp+subnlp`, 10209.05, 1.2 s).
- **Total:** beyond what this branch already finds, RENS adds deb8 and crudeoil_lee3_05, and gabriel02. That is short of the bar even with the post-hoc arm counted, and the ungated version is costly.
- **Decision, retracted the same day (see "RENS in the heuristics-first phase" below):** the step is not built. SCIP's sub-MINLP RENS in the tree's root heuristics, recorded above, remains the faithful route for gabriel02's class. The entry experiment's scripts and output stay in the scratchpad.

**The gain is the class's, not the four instances' (2026-12-10).** The §5 panel's three gains were all on #2493's own instances, so it could not tell a class fix from an instance fix. A second measurement ran the early pass alone over the 207-instance #2469 population.
- **Set-up:** 3 s deadline, the budget at a 30 s limit. Three arms, each a frozen package copy with its marker verified on every row:
  - main;
  - this branch;
  - this branch plus the binary × bounded change below.
  - The arms ran back to back per instance, in an order rotated by name, two instances at a time.
- **206 instances completed.** pedigree_ex1058 raised `RecursionError` in the sub-NLP polish in all three arms, main included. This comes from the probe: it calls `run` without the extra recursion headroom `Model.solve` gives a deep model. The 20 s solve of it ends `time_limit` without raising on main and on the branch.
- **Result:**
  - main finds a point on 65 instances, the branch on 81.
  - **Gained, confirmed on re-runs (16), and their sources:**
    - the declared start: arki0011, elec100, elec200;
    - the last-resort MILP: crudeoil_lee1_06 to _10, crudeoil_lee2_05, crudeoil_lee2_07, crudeoil_pooling_ct2, mpbp_06;
    - Feasibility Jump over the linearized binary-product rows: sonet23v4, sonet24v5, sonet25v6;
    - shift-and-propagate plus a polish: ghg_3veh, which main misses in 3 of 3 re-runs.
  - **Lost: 0.** The one apparent loss, eg_disc_s, was load: it was found in 3 of 3 unloaded re-runs of each arm.
  - **Excluded:** unitcommit2 was also counted as a gain, but main finds it in 3 of 3 unloaded re-runs, so it is not counted.
  - 15 of the 16 gains are outside #2493's four.
- **Wall time** of the pass, branch minus main: mean +0.18 s, sd 0.60, median +0.06 s. That is the cost of the new candidates where nothing verifies, within the 3 s budget.

**Binary × bounded products: falsified, reverted (2026-12-10).**
- **Hypothesis:** extending the linearization to rows whose products multiply a binary by a bounded integer or continuous column finds points the pass misses. Each such product gets an exact four-row tie: `L z <= y <= U z`, `x - U(1-z) <= y <= x - L(1-z)`. SCIP's `reformbinprods` covers the same case.
- **Kill criterion, set in advance:** new points on at least 3 population instances, none lost.
- **Result:** 26 of the 206 instances have such rows. The change found a point on none of them that the branch misses. The only apparent gain, eg_disc_s, was load, as above.
- Where both arms found a point, the objective changed on 2 of 80 (chp_shorttermplan2a worse, ghg_3veh better). Wall time was unchanged (mean -0.02 s, sd 0.47).
- **Decision:** reverted. The tie rows were checked exact over a grid of assignments before the measurement, so the negative result is about usefulness, not soundness. On these instances, rows that are linear given the binaries do not seem to be what blocks a first point.

**RENS in the heuristics-first phase: graduated, default ON (2026-12-10).** This retracts the "not built" decision above.
- **Why the bar changed.** The kill criterion of the entry experiment (at least 5 RENS-only points besides gabriel02) was this work's own, and stricter than §5 of `CLAUDE.md`. §5 bar 2 graduates a cert-clean, neutral component when it is a faithful port of something the reference solver runs by default. SCIP runs `heur_rens` at the root by default. The entry experiment had already answered the question the bar asks: RENS-only points are rare (1 besides gabriel02). It had not asked whether the step does harm. The decision is re-taken on that question, below.
- **What ships:** `discopt.heuristics.rens`, keyed `rens`, so `heuristics={"rens": False}` and `DISCOPT_HEUR_RENS=0` turn it off together with the convex route's RENS.
  - It fixes the integer columns that are integral in the relaxation start (within 1e-6) and restricts the fractional ones to `{floor, ceil}`. It declines below SCIP's `minfixingrate` 0.5.
  - It searches that box with `linear_rounding`.
  - Where it differs from SCIP: SCIP solves the neighbourhood as a sub-MIP. A sub-MINLP was measured on gabriel02 and found nothing at 3, 6 or 10 s, so linear rounding stands in for the sub-solver's own heuristics.
  - The phase runs it right after `linear_rounding`, with a 0.2 share. It runs only when the shared start is the NLP relaxation's solution, not the midpoint fallback.
- **gabriel02 in a real solve:** `Model.solve(time_limit=30)` gets a first point from RENS at 3.0 s (21.66; best known 39.61). It verifies on a freshly read model. Before, the solve had no point; SCIP's first came at 17 s.
- **Population** (the phase alone, 30 s limit; arms are frozen package copies, marker checked on every row; interleaved, two at a time; all points re-verified on a fresh model):
  - 178 instances with integers: 99 points without RENS, 101 with.
  - RENS was the finder on gabriel02 (new) and gabriel01, where its point 31.05 beats the pump's 22.39 (a maximization). It declined on 16 and ran without a point on 10.
  - 99 → 101 is four gains (gabriel02, milinfract, crudeoil_lee3_07, p_ball_10b_5p_4d_h) and two losses (mpbp_30, mpbp_46). gabriel02 is RENS's own. **The other five flips are noise:**
    - mpbp_30 (lost) and milinfract (gained) come from heuristics that run before RENS. Unloaded re-runs, three per arm, match: milinfract is found 3 of 3 in both arms; mpbp_30 is found 3 of 3 without RENS and 2 of 3 with it, the miss coming from `linear_rounding`, which runs before RENS.
    - On mpbp_46 (lost) and crudeoil_lee3_07 (gained), RENS did not run in the re-runs. mpbp_46's pump point lands at the 9 s phase edge once in three runs without RENS and never with it, on identical paths; crudeoil_lee3_07 is missed in all six runs.
    - p_ball_10b_5p_4d_h (gained) is found 3 of 3 in both arms; RENS declined at once.
  - Phase wall time, with minus without: mean -0.03 s, sd 0.52.
- **§5 panel** (in-repo corpus plus #2493's four, 30 s, interleaved, two jobs, load gate 3.5; marker checked on all 78 rows):
  - **Cert-clean:** 0 problems, 0 errors, 145 incumbent feasibility checks; certified 59 in both arms.
  - **Incumbents:** gabriel02 gained, nothing lost; the objective is identical wherever both arms have a point.
  - **Wall** with minus without: mean +0.13 s, sd 0.72; totals 736 s and 746 s. The largest difference, wallfix (34.7 s, 40.7 s), is load: the phase does not run on it, and three unloaded interleaved solves per arm take 40.0 to 43.3 s without RENS and 40.0 to 40.8 s with it. Both overrun the 30 s limit; the overrun is fixed on this branch by the node-NLP retry budget below.
  - The node differences on cvxnonsep_nsig30 (3463, 3587) and psig30 (4313, 3811) are of the size this panel showed between runs before RENS existed.
- **Verdict:** cert-clean, not harmful, and a faithful port of a SCIP default with one documented difference in the sub-search. Net of noise, RENS adds gabriel02's point and a better first point on gabriel01. It graduates under bar 2, and it fixes the last of #2493's four.

**wallfix's time-limit overrun: a node NLP's retries now share the node's budget (2026-12-11, 4fc40bf).** Found while measuring the RENS panel above. The cause is not a primal heuristic but `solver._solve_node_nlp_pounce`.
- **Cause:** a failed node NLP is retried from the box midpoint and an off-center point (and a convex node is polished). Each attempt was handed the node's whole `max_wall_time`, and the retry deadline only decided whether a retry *started*.
  - Traced on wallfix: one node started at 5.7 s with a 24.3 s cap, the time left. Its three attempts took 2.7, 14.5 and 13.0 s, 30.1 s in all, and the solve returned at 35.8 s.
  - The size of the overrun depends on how long the failing attempts happen to run. Before the fix, 30 s solves of wallfix took 35.8 s (the traced run), 33.6 s (the panel below), 37.0, 40.4 and 40.6 s (unloaded, merged tree), and 40.0 to 43.3 s (unloaded, before `main` was merged in).
- **Fix:** each attempt gets what is left of the node's budget.
  - Under `deterministic` with a solve deadline, `nlp_pounce.solve_nlp` replaces every cap with the role-1 remainder (#2120), so deterministic solves are unchanged; `test_node_nlp_retry_budget` checks that at the `subsolve_wall_options` boundary.
  - Sound for the same reason the retry deadline is: a shortened attempt only fails earlier, and a failed node stays open at its inherited parent bound.
- **Measured:** wallfix returns at 30.0 s in three of three interleaved unloaded solves, against 37.0 to 40.6 s without the fix. An instrumented solve counts 18 shortened attempt caps.
- **§5 panel** (in-repo corpus plus #2493's four, 30 s, interleaved; arms frozen from the merged tree, marker checked on all 78 rows):
  - 0 errors, 146 incumbent feasibility checks; incumbents gained 0, lost 0.
  - Wall, with minus without: mean +0.01 s, sd 0.98; wallfix 33.6 s → 30.1 s.
  - **tspn10** certified without the fix and not with it. An instrumented solve shows the fix never fires there (1 node NLP, 1 attempt, 0 shortened caps), so both arms run the same code. It certifies near the limit (about 24 s) and flipped between arms in every panel above. Re-runs: certified 1 of 3 without the fix, 0 of 3 with it.
  - **gabriel02's final objective** differed (22.11 without, 21.66 with). It is noise: all six re-runs end at 22.11.
- **Verdict:** cert-clean and not harmful; ships unflagged as a bug fix (a `time_limit` overrun, not a change of search).

### Item 7: DINS, GINS, crossover and ALNS (GINS and ALNS graduated 2026-12-08; DINS opt-in)

What landed:
- **`python/discopt/_relax/lns.py`** is a derived work of eight SCIP 10.0.2 files:
  - `heur_dins.c`, `heur_gins.c`, `heur_crossover.c` and `heur_alns.c`;
  - `bandit_exp3ix.c`, `bandit_exp3.c`, `bandit_ucb.c` and `bandit_epsgreedy.c`.

  They are Apache-2.0; see `THIRD_PARTY_NOTICES.md`. What is ported verbatim, with SCIP's default values:
  - the neighbourhood rules: DINS's agreement and `delta` flags, the general-integer re-bound and the Hamming row; GINS's graph distance, potential and rolling horizon; crossover's `nusedsols` tuples;
  - the node budgets (`nodesofs`, `nodesquot`, setup charge), the waiting rules and GINS's failure back-off;
  - ALNS's fixing-rate control, its reward and the four bandit updates.

  The sub-MIP becomes a sub-MINLP, the same model with its box restricted, solved by discopt's own tree. That sub-problem gets a node limit, a wall slice, a `f(x) <= cutoff` row at SCIP's `minimprove` share of the gap, and the LNS switched off inside it. The module docstring lists the other changes. ALNS's arms are RENS, RINS, local branching, crossover, DINS and GINS.
- **`discopt.heuristics`** gains `dins`, `gins`, `crossover` and `alns`. Each takes the shared signature plus `incumbent=` and `pool=`, and unknown options raise.
- **In the solve,** the keys `dins`, `gins` and `alns` (`DISCOPT_HEUR_<NAME>`) run at SCIP's node frequencies once the tree holds an incumbent:
  - GINS: frequency 10, offset 8.
  - ALNS: frequency 20.
  - DINS: frequency 15, because SCIP's is -1 (off).

  They are wired in two places:
  - **Native kernel.** A new Rust hook, `LnsHook` in `bnb/spatial_tree.rs` (`lns_hook`/`lns_hook_every` on `solve_spatial_tree_py`), hands Python the node count, the node's point, the incumbent and the global bound. A point it returns is adopted only on strict improvement. The sub-MINLP is a nested native tree with the integer box restricted, the Hamming row appended and `initial_incumbent` set to the cutoff. Points are verified by `_native_kernel_verify_point`. Test: `lns_hook_runs_on_schedule_and_is_adopted_only_on_improvement`.
  - **Python tree.** The LNS runs as step (4) of the adaptive LNS layer (#267), after local branching.

  Common to both:
  - Each call gets a `_role2_budget(min(2 s, remaining))` slice.
  - The sub-solve's effort is charged to SCIP's node budgets as `max(sub-tree nodes, sub wall / host-tree wall per node)`. A discopt sub-node is not one SCIP node; under `deterministic` only nodes are charged.
  - Every call and every adopted point is attributed in `solver_stats["heuristics"]`.
- **Defaults since the panel below:** `gins` and `alns` are ON, and `dins` is OFF, as in SCIP. `off` / `=0` opts out; `on` / `=1` opts in.
- **Crossover is a standalone function and an ALNS arm, with no in-solve key.** Its entry experiment failed the kill criterion (below).
- `scripts/heuristic_panel.py --incumbent-solve S` gives an improvement heuristic the incumbent of an S-second default solve, plus that solve's verified points as `pool`.

Measurements (30 s per instance unless stated; output in the scratchpad, not the repo):
- **Entry experiment (CLAUDE.md §4), run before the in-solve wiring.**
  - Population: the 23 gap instances, 8 from the in-repo corpus and 15 from the #2431 set, where a 30 s default solve ends with a gap.
  - Each arm was run once from the solve's final incumbent, with every point `verify_point` accepted during the solve as the pool. DINS, GINS and crossover got a 10 s sub-MINLP with 5000 nodes and SCIP's 1 % cutoff; ALNS got 4 steps of 8 s.
  - Kill criterion, recorded after 2 of 23 results: an arm with fewer than 2 instances showing a verified strict improvement is not shipped in-solve. ALNS must also improve at least as many instances as its best single arm.
  - Result: 21 instances had an incumbent (2 had none).

    | Arm | Instances improved | Which |
    |---|---|---|
    | DINS | 2 | blend146, kport40 |
    | GINS | 3 | blend146, blend531, contvar |
    | crossover | 1 | sfacloc2_3_95 |
    | ALNS | 5 | 4stufen, blend146, kport40, sfacloc2_3_95, supplychainr1_022020 |

    For comparison, RENS improved 4 and RINS 2 as sub-MINLPs.
  - **Crossover is killed as an in-solve key.** Its pool rarely holds 3 solutions that agree on two thirds of the integers: it declined on 20 of 21. It stays a standalone function and an ALNS arm.
  - DINS, GINS and ALNS passed.
- **Cost inside the tree, measured on 4stufen** (native kernel, 30 s, load about 9).
  - With all three keys ON the tree processes 285 nodes against 16656–22022 in the four OFF runs, with the same incumbent and bound.
  - A no-op hook (installed, never solving) leaves the node count at OFF's level: 22973 and 15634 against 19974 and 16656. So the hook itself costs nothing; the sub-solves are the cost.
  - DINS takes seven 2 s calls early. SCIP's budget is `nodesofs` 5000 nodes, and the sub-tree's nodes (about 2.3 ms) are cheaper than the host tree's early ones (13–18 ms), so the node-equivalent charge does not bind before about 5000 sub-nodes. That is SCIP's default, and SCIP runs DINS off.
- **Layer 1 (SCIP `checkSol` oracle, `scripts/heuristic_panel.py --incumbent-solve`)**, 10 s per heuristic.

  | Panel | Instances | Points found | SCIP-checked | Disagreements |
  |---|---|---|---|---|
  | 10 s incumbent solve: corpus integer instances | 62 | gins 1 | 1 | 0 |
  | 10 s incumbent solve: #2431 set | 49 | crossover 1, alns 1 | 2 | 0 |
  | 30 s incumbent solve: #2431 gap instances | 15 | gins 3, dins 1, crossover 1, alns 1 | 6 | 0 |

  On the 49 set a 10 s solve finds no incumbent on 43 instances, hence the 30 s re-run. Most standalone calls decline by SCIP's own rules: GINS finds no neighbourhood with positive potential, DINS's fixing rate is below 0.3 or every integer would be fixed, and crossover has fewer than 3 pool points.
- **Layer 3 (SCIP reference, `scripts/scip_heuristic_reference.py --attribution`, 30 s, default SCIP)**, on the 62 corpus and 49 set integer instances.
  - ALNS gives SCIP's best incumbent on 10 corpus and 17 #2431 instances.
  - Crossover does so on 6 of the #2431 set (blend146, blend480, blend531, crudeoil_li01, p_ball_30b_5p_2d_h, p_ball_30b_5p_3d_h), and GINS on 3 (blend146, crudeoil_pooling_ct1, crudeoil_pooling_ct4).
  - DINS is never called: it is off in SCIP.
  - SCIP's in-tree crossover gains where our entry experiment's crossover declined, because SCIP's pool is fuller: it keeps every heuristic's solutions.
- **Layer 4 (§5 panel).**
  - Setup: ON vs OFF inside `Model.solve(time_limit=30)`, on `5b00d85` (`7f2ec4a` adds type annotations only). One arm per key, interleaved per instance (off, gins, alns, dins), 2 in parallel.
  - Population: the 110 integer instances of the in-repo corpus plus the #2431 set. The 12 continuous ones are left out because the keys act only on models with integers. autocorr_bern45-34 and autocorr_bern55-28 return no result in any arm.
  - Cert-clean over 432 runs: no bound past its optimum, no false optimal, every incumbent verified. No certificate gained or lost by any key.

  | Key | Fired on | Adopted on | Better / worse | Wall ON-OFF, mean (sd) |
  |---|---|---|---|---|
  | `alns` | 17 | 5 (blend146, blend531, qapw, sfacloc2_3_95, supplychainr1_022020) | 7 / 1 | 0.00 s (3.97) |
  | `dins` | 8 | 3 (kport40, supplychainr1_022020, tspn10) | 5 / 2 | -0.06 s (1.67) |
  | `gins` | 3 | 1 (blend146) | 4 / 3 | -0.09 s (3.18) |

  - **Every worse row and every lost incumbent was re-run alone,** 2 runs per arm, interleaved. Each is spread:
    - casctanks: OFF itself gives 9.2076 and 9.1635.
    - blend480: gins and dins are worse in 1 of 2 runs, and the LNS made no call in either.
    - qapw: gins and dins equal OFF.
    - crudeoil_lee1_08: OFF itself loses its incumbent in 1 of 2 runs.
    - crudeoil_pooling_ct2: no arm finds a point in 7 of 8 runs.
    - unitcommit2's gain: all arms equal.
  - **The gains re-run alone** (2 runs per arm):
    - ALNS is better than OFF on all 5 of its adoptions in 2 of 2 runs: blend146 40.78 vs 29.10, blend531 12.93 vs 6.98, kport40 40.67/40.16 vs 40.76, sfacloc2_3_95 16.15 vs 16.46, supplychainr1_022020 2.18e6/2.21e6 vs 3.66e6. qapw is 495710 vs 526964 in 2 of 2 runs.
    - GINS is better on blend146 (33.77) in 2 of 2.
    - DINS is better on supplychainr1_022020 (2.64e6/2.37e6) in 2 of 2, but not on kport40.
  - **Combined panel** (`dins`, `gins` and `alns` all ON vs OFF, 108 instances, 216 runs, on the same commit): cert-clean.
    - Better on 8 (autocorr_bern35-26, blend146, blend480, blend531, crudeoil_pooling_ct1, qapw, sfacloc2_3_95, supplychainr1_022020); worse on none.
    - Incumbents: 3 gained (crudeoil_lee3_05, super3t, unitcommit2), none lost. Certificates: none gained, none lost.
    - Wall +0.08 s mean (sd 1.41), 2093.8 s vs 2084.6 s.
    - The one instance certified in both arms that is slower by more than 1.5x is tanksize: 7.7 s vs 3.4 s, both at 395 nodes. Those are the LNS calls' wall.
  - **Decision.**
    - **ALNS graduates** (default ON): it is measurably helpful, and SCIP runs it by default (`HEUR_FREQ` 20).
    - **GINS graduates** under bar 2(a): it is cert-clean and neutral-to-helpful, and SCIP runs it by default (`HEUR_FREQ` 10).
    - **DINS is kept as a documented opt-in** (`heuristics={"dins": True}` / `DISCOPT_HEUR_DINS=1`). SCIP ships it off (`HEUR_FREQ` -1). Its neighbourhood runs by default as an ALNS arm. Alone, its one confirmed gain (supplychainr1_022020) is matched by ALNS. A panel where the `dins` key improves on ALNS would change that.
    - `off` / `=0` opts out of GINS and ALNS.
- **Re-run on the merged head (`27bf032`, PR #2475 review).** The panels above ran before three changes that decide when the LNS runs: #2473 removed the native kernel's default `max_nodes` cap, items 5 and 6 joined the seed default ON, and #2474 put the early primal pass default ON. Same population (108 integer instances), 30 s, interleaved, 2 in parallel.
  - **Shipped configuration (GINS and ALNS ON, DINS OFF) vs all three OFF.** Cert-clean: every incumbent verified, no bound past its optimum. Certified 50 = 50, none gained or lost.
    - Better on 5: autocorr_bern35-26, blend146 (41.19 vs 29.10), heatexch_gen2, sfacloc2_3_95, supplychainr1_022020 (3.23e6 vs 4.28e6). Worse on 1 (autocorr_bern45-23). Incumbents: none gained, 2 lost (crudeoil_lee2_05, unitcommit2).
    - Wall 1922.5 s vs 1918.5 s, mean +0.04 s per instance (sd 0.53).
    - ALNS fired on 15 instances and improved the incumbent on 3; GINS fired on 1 and improved it there.
  - **All three ON vs OFF.** Cert-clean. Better on 4 (blend146, kport40, supplychainr1_022020, unitcommit2), worse on 2 (both autocorr). One incumbent lost (crudeoil_lee2_05) and one certificate lost: tspn10, where DINS spent 7 s in three sub-solves and the tree stopped at 399 nodes instead of certifying at 531. Wall +0.17 s (sd 0.96). DINS stays OFF by default, so this does not reach the default.
  - **Every flagged row re-run alone**, 2 runs per arm, OFF / GINS+ALNS / all three:
    - tspn10: OFF does not certify alone either (0 of 2); GINS+ALNS certifies in 1 of 2; all three in 0 of 2. The panel's OFF certificate was at the 30 s edge.
    - crudeoil_lee2_05: every arm finds 90.0 in every run, from the nonconvex pump.
    - unitcommit2: GINS+ALNS finds 641815.93 in 2 of 2; OFF in 1 of 2. The LNS makes no call (3 nodes); the point comes from the early primal pass or the tree at about 2.2 s.
    - autocorr_bern35-26 and bern45-23: the tree stops at 1 node, the LNS makes no call, and the incumbent comes from linear-shift repair in every arm. The arms overlap (bern45-23 OFF -83547.1 twice, GINS+ALNS -83267.8 / -83471.7, all -81768.8 / -83267.8).
    - The gains hold: blend146 40.78 (GINS+ALNS) and 41.19 (all) vs 29.10 OFF, and supplychainr1_022020 2.21e6 vs 4.28e6, in 2 of 2 runs each, the point from ALNS.
  - **The decision stands:** GINS and ALNS default ON, DINS a documented opt-in. The tspn10 row is one more measured reason DINS stays off: its early calls take tree time.

### Integer neighbourhood search (standalone only, 2026-12-23)

`discopt.heuristics.integer_neighborhood`, `_relax/integer_neighborhood.py`. The question was whether an outer loop over nearby integer assignments that never repeats one improves incumbents.

- **Falsified first: several continuous basins per assignment.** POUNCE's `flooding` never won against plain multistart on 59 instances once its two bugs were fixed (POUNCE pull request 1424), and multistart inside the loop gained nothing (better 6, worse 5). Each assignment gets one completion.
- **Entry experiment.** 60 nonconvex MINLPLib models a 10 s solve left short of the best known value, 15 s per method from the same incumbent, every point verified. Mean gap closed: MILP then swaps 62 %, MILP alone 48 %, swaps alone 44 %, `integer_local_search` 42 %, local branching 17 %, ALNS 6 %. Against the best of the last three: better 33, worse 13. Without the exclusion rows the MILP cycled on 27 of 60. The combination was picked after seeing these 60 models, hence the fresh sample below.
- **Two placement findings.**
  - A budget in tree nodes gave it almost nothing, because these models finish a handful of nodes: one call of 0.04 s in a 30 s solve of gasnet. Timed solves charge it in seconds against the whole solve, root included.
  - In the Python tree the LNS layer starts after the root and needs a tree incumbent, so 8 of 20 sampled solves never called it. It now has a checkpoint at the top of the loop, and starts from the point `Model.solve` holds when the tree has none.
- **In-solve panel** on `33c3ba3`, 30 s, both arms back to back in alternating order, 3 in parallel on 4 cores. The fresh sample is 87 nonconvex models with at least 4 integers, at most 1000 columns and at most 2 per name family, drawn at random (seed 20261223) from those not used in any earlier step.

  | sample | called | better / worse / same | mean gap to best known, OFF / ON | certified OFF / ON | wall, ON - OFF |
  |---|---|---|---|---|---|
  | fresh, 87 | 38 | 19 / 8 / 55 (p = 0.052) | 19.9 % / 19.4 % | 19 / 19 | +0.16 s |
  | the 60 above | 45 | 24 / 5 / 29 (p = 0.001) | 30.1 % / 23.8 % | 5 / 4 | +0.35 s |

  - No incumbent failed `verify_point` and no bound passed the best known value, in any run of either arm. The remaining fresh models had no point in one or both arms.
  - Two of the fresh differences (crossdock_15x8, sonetgr17) are on models where the search made no call: run-to-run spread.
- **Repeats.** All 28 fresh models that differed, wins included, and 6 models from the 60 that got worse or lost a certificate, two more runs per arm.
  - Fresh: ON better in both runs on 12 (blend852, carton7, carton9, casctanks, fin2bb, genpooling_meyer10, genpooling_meyer15, mpbp_06, multiplants_mtg6, nuclearvc, sepasequ_convent, sfacloc2_4_90), worse in both on none, 16 overlap. casctanks and sepasequ_convent reach the best known value. fin2bb is certified in 2 of 3 runs with it and in none without.
  - tspn10 is certified in 3 of 3 runs without it and 2 of 3 with it, at the 30 s edge.
  - The losses that recur, though not in every run, are on models that finish about 3 nodes: var_con5, var_con10, heatexch_spec2, heatexch_spec3.
- **In-repo corpus panel: cert-clean, but it slows solves that finish. Stays OFF.** `minlplib_nl/` and `minlplib/`, 132 models, 30 s, two rounds per arm, same procedure and solver code.
  - Soundness: 528 solves, 1017 checks (points verified, objectives and bounds against the reference; 5 models have no reference), no violation. Certified 112 = 112 and 113 = 113. In round 2 tspn10 was lost at the 30 s edge and cvxnonsep_nsig30, where the search made no call, was gained.
  - It was called on 25 models and improved the point on 12. Better in both rounds on 3 (carton7, casctanks, contvar), and worse in both on 1, hda. The search never starts on hda: its checkpoint takes 0.01 s, and a further OFF run gave -4038 against -4513 with it on, so that row is spread from the concurrent LP dive's timing.
  - **Wall, models certified in all four runs.** Where it was called (14 models) every one is slower: 140.8 s to 173.5 s in total, +2.3 s each (+23 %), against 0.85 s sd between the two OFF rounds. Where it was not called (98 models) the difference is -0.03 s. Over all 112: +10 %. None of the 14 has a better final objective, since OFF already certifies them; the node count barely moves.
  - The cost is the first call: 30 % of the time spent so far, made on solves of 5 to 16 s that were about to finish.
- **One attempt at an automatic rule (`lns.BoundSpeed`, commit 4839649). It helps, but does not graduate the search.** The search does not start while the dual bound's speed over the last second or more puts the gap closed before the deadline and within 3x the time spent so far; in the native kernel it also waits until that speed is known. The rule was chosen by replaying recorded checkpoints of the 99 models the panels ran the search on: 3 of 16 finishers started instead of 16, and 34 of 35 consistent winners kept. The pass conditions were set before the confirmation runs: no violation or repeatable lost certificate, no slowdown of finishing solves beyond spread, wins kept. 30 s, on/off back to back, 704 solves, 0 of 1362 checks violated.
  - **Fresh models (73, in no earlier step; two rounds): fails.** Certified 47 = 47 in both rounds. The search was still called on 8 models that certify in every run, and in all 12 rounds where it was called the solve was slower, by 2.7 s on average. No model gained a better final point in both rounds; of the 27 it was called on, 26 ended the same and 1 was mixed.
  - In-repo corpus (132, one round): called on 2 models that certify in both arms instead of 14, +3.7 s in total; the other 111 differ by 0.01 s each. Better on 4 (4stufen, carton7, casctanks, contvar), worse on 0. tspn10 lost its certificate at the 30 s edge, as it had in an earlier panel round.
  - Hard models of the earlier panels (74, one round, so selected in the search's favour): better on 32, worse on 13, same on 29. Of the 13 winners replicated earlier, 10 won again.
- **Decision: standalone only, the `crossover` precedent.** In the tree it fails bar 2 (finishing solves slower, no repeated gain on fresh models), and CLAUDE.md section 5 retires a gate measured as harmful. The in-tree schedule, the solver-loop checkpoint, `lns.BoundSpeed` and the `DISCOPT_HEUR_INTEGER_NEIGHBORHOOD` gate were removed before merging; the in-tree results above describe that code (last at commit 316a6bf). `discopt.heuristics.integer_neighborhood` stays, which is the form the entry experiment measured. The remaining in-tree cost was on solves whose bound is slow when the search starts and closes later, which the bound's speed cannot show; a second attempt needs a different signal and fresh models.

### #2441 closing measurement: the #2431 49-instance count

#2431 measured, at 30 s, a feasible point on 49/49 instances for SCIP and 6-7/49 for discopt. Re-measured on `27bf032` (all seven items and #2474 merged), at 30 s, the default solve against the same solve with every #2441 key off (`linear_shift_repair`, `undercover`, `nonconvex_pump`, `nlp_diving`, `mpec`, `consensus_multistart`, `dins`, `gins`, `alns`; #2474's early primal pass left at its default ON). Each point is re-verified with `verify_point` on a fresh model.

| | Feasible point | Certified |
|---|---|---|
| All #2441 keys OFF | 10/49 | 0 |
| Default | **17/49** | 0 |

- Gained a point (7): blend146, crudeoil_lee1_06, crudeoil_pooling_ct1, crudeoil_pooling_ct2, crudeoil_pooling_ct4, kport40, unitcommit2. None lost.
- Better objective where both have one (5): autocorr_bern35-26, autocorr_bern45-23, crossdock_15x7, sfacloc2_3_95 (16.15 vs 26.05), supplychainr1_022020 (2.21e6 vs 3.66e6). None worse.
- Wall 1496.9 s vs 1495.9 s (mean +0.02 s, sd 0.50). No incumbent fails verification.
- Single runs; the panels above give the run-to-run spread on these instances. The gap to SCIP's 49/49 remains: 32 of the 49 end with no point at 30 s.
