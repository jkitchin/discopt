# MINLP primal heuristics: build, validation and usage plan

Status: plan, 2026-12-06. Design reference:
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

Out: shift-and-propagate and fix-and-infer (SCIP disables both on nonlinear
models).

## Step 0: infrastructure every heuristic uses

Today the heuristics live in the private `discopt._relax.primal_heuristics`
(the `primal_heuristics.ipynb` notebook imports from there), each has its own
signature and return shape, and a `SolveResult` does not say which heuristic
found the incumbent. Step 0 fixes all three before any new heuristic lands.

- **Public module `discopt.heuristics`.** One function per heuristic with a common
  signature: `heuristic(model, *, start=None, incumbent=None, time_limit=...,
  deterministic=False, seed=0, **options) -> HeuristicResult`. Existing
  heuristics (sub-NLP, diving, RINS, RENS, local branching, multistart, pump) are
  exposed through it as thin wrappers; the private functions keep working.
- **`HeuristicResult`:** `x` (dict by variable, plus flat), `objective`,
  `status` (`found` / `not_found` / `infeasible_proven` only where the
  heuristic actually proves it / `time_limit` / `declined` with a reason),
  `verified` (always the outcome of `validation.feasibility.verify_point` on
  the *declared* model; a point that fails is never returned as `found`),
  `stats` (time, NLP/MILP solves, sub-problem sizes, cover size, cycles, ...).
- **Attribution in `SolveResult.solver_stats["heuristics"]`:** per heuristic,
  calls, wall time, points found, points rejected by verification, incumbent
  improvements, and `incumbent_source` (the heuristic that produced the final
  incumbent) plus the time of the first feasible point. This is both a user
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
