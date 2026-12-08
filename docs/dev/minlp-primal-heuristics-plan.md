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
- The key is `heuristics={"linear_shift_repair": ...}`, with the env flag
  `DISCOPT_HEUR_LINEAR_SHIFT_REPAIR`; `off` is the opt-out.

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
- **Ablation.** The pass alone (standalone, its own evaluator, 3 s budget) on the 121 instances where it found a point in the panel, full and with one family removed (484 runs, 0 failures, every point re-verified on a fresh parse). The full pass found 115.
  - Without Feasibility Jump: 8 lost (crossdock_15x8, ex1225, gasprod_sarawak81, p_ball_10b_5p_4d_h, pooling_sppa9pq, pooling_sppa9stp, pooling_sppa9tp, supplychainp1_053050).
  - Without the clique dive: 2 lost (product, qapw). It is the source on 31.
  - Without shift-and-propagate: 0 lost. It is the source on 3, and another candidate covers each. It stays: it costs one Rust dive over rows the clique dive already propagates, and it is SCIP's component; its marginal value on this population is zero, recorded here so the next reader does not take it for measured.
  - Sources of the full pass: zero point 37, clique + polish 21, Feasibility Jump 18, lock + polish 10, clique 10, Feasibility Jump + polish 6, lower 5, shift 3, lower + polish 3, lock 1, upper + polish 1.
