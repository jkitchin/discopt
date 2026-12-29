# discopt solve routing — how a problem flows through the solver

Reference map of how `Model.solve()` classifies and dispatches a problem, and how
the two B&B engines in Python (spatial McCormick, NLP-BB) work internally. It names
functions, not lines: grep for them. The user's view of the first stage is "How the
default engine is chosen" in `docs/global_optimization.md`.

Four layers:
1. **The Rust solver**: asked first, and for most models the whole story.
2. **Trunk**: entry → selectors → reformulations → classification → per-class dispatch.
3. **Subtree A**: the spatial Branch-and-Bound engines: the native kernel, then the tree in Python.
4. **Subtree B**: `_solve_nlp_bb` (nonlinear Branch-and-Bound).

A recurring **soundness invariant** runs through all of it: every *fast* path
(convex QP/MIQP/NLP, MILP simplex, integer-bilinear→MILP) is gated by a
convexity/structure check, and anything not provably safe **falls through to the
spatial B&B**, which is the sound default. A node bound is only used to
certify optimality (`gap_certified=True`) when it is a *valid* bound; otherwise the
result degrades to `feasible`/`time_limit` with `gap_certified=False`.

---

## 0. The Rust solver, class by class (`Model.solve` in `modeling/core.py`)

`Model.solve` offers the model to `crates/discopt-solver` (`_solve_by_crate` in
`solver.py`) before the convex kernel, before every pre-solve phase and before
`solve_model`. `_CRATE_CLASSES` lists the classes in the order they are asked:

| Class | Models | Switch (`=0` turns it off) | `algorithm_route` |
|---|---|---|---|
| `lp` | LP | `DISCOPT_LP_CRATE` | `rust-lp: discopt-solver, simplex to a vertex` |
| `linear` | MILP | `DISCOPT_LINEAR_CRATE` | `rust-linear: discopt-solver MILP engine` |
| `convex` | with integers, proved convex | `DISCOPT_CONVEX_CRATE` | `rust-convex: discopt-solver LP/NLP branch and bound` |
| `continuous` | continuous, proved convex | `DISCOPT_CONTINUOUS_CRATE` | `rust-convex: discopt-solver, one local solve proved by its multipliers` |
| `geometric` | continuous geometric programs | `DISCOPT_GEOMETRIC_CRATE` | `rust-geometric: discopt-solver, in the logarithms of the variables` |
| `logic` | indicators, either-or, SOS, formulas, complementarity | `DISCOPT_LOGIC_CRATE` | `rust-logic: discopt-solver, on the rows the logic stands for` |
| `spatial` | any other nonlinear model | `DISCOPT_SPATIAL_CRATE` | `rust-spatial: discopt-solver` |

One step goes before all of them: the Shor relaxation of an all-quadratic nonconvex continuous model
(`solve_by_relaxation` in `_lagrangian_certificate.py`, `DISCOPT_SHOR_CERTIFICATE`, default on), with the
route `lagrangian-convex: ...` where it settles the model.

A class steps aside (`_crate_declines`) when

- an option outside `_CRATE_HONOURS` (`time_limit`, `gap_tolerance`, `abs_gap_tolerance`,
  `max_nodes`, `initial_point`, `warm_start`, `debug`, `threads`) differs from its default: it belongs to
  one of the engines below. That includes `solver=`, `deterministic` and a tuning. The
  classes with a tree (`_CRATE_TREES`: `linear`, `convex`, `logic`, `spatial`) take the four
  callbacks, but two of them go to a route of their own on a MILP, on the same engine:
  `lazy_constraints` alone to `_solve_milp_lazy_native`, which repairs the points it breaks, and a
  `cut_callback` alone that has a `native_milp_spec` (the ReLU separator, #2157) to
  `_solve_milp_simplex(relu_cuts=...)`, which needs no Python at a node. A
  `gdp_method` of `_CRATE_GDP_METHODS` (`"big-m"`, `"hull"`, `"mbigm"`, `"auto"`) writes the rows of the
  `logic` class and changes nothing for a model without declared logic; any other names an engine below;
- a `DISCOPT_*` variable of the engine that it stands in for is set, whatever its value (the
  `yields_to` prefixes of the class);
- the model has something with no Rust form: a `dm.custom` or `dm.external` body, a
  complementarity pair lowered natively (`solve_mpec(method="native")`, for the tree in Python), a
  model lowered with `gdp_method="simplex"`; or it is continuous and has declared blocks (`set_block`).

`threads` above 1 is the number of the crate's MILP engine. 1 is the default of `Model.solve` and asks for
nothing: the engine takes `DISCOPT_MILP_THREADS`, or one per CPU up to four. A spatial search is serial.

`node_callback` is a listener of the search, like the debugger (`discopt_core::debug`, `src/nodes.rs` of the
crate), so the crate does the same with it as without. The crate often searches another form of the
model. Whatever rewrites a model says how the form's points and bounds read for the one before
(`debug::stands_for`), and a search of a model that nobody spoke for (a help to find a point, one case of the
model) is not reported. **A new rewriting in the crate must register itself**: without it the callback hears
nothing, and `nodes_tests.rs` fails if a search of the corpus models is not registered. With a callback `Model.solve` still
leaves out the Shor certificate, presolve-apply and the recentring before the crate is asked. When the crate leaves a
model open, the engine below calls the callback too, with `node_count` from the start and values in the sense
of the model, as every engine gives them to it (`_tell_node_callback` for the two search loops in Python). Its time
counts as the solve's: only a debugger holds the clock (`clock::holdable`).

`incumbent_callback` and `lazy_constraints` say which points are solutions (`on_point`, `src/verdict.rs` of the
crate). The search begins as it is without them, and they are asked about each point that would be the best
one, so a callback that keeps every point leaves the search as it is. After a row the model has one more
constraint, and the search begins anew from the best point that was kept, with its bound. After a refusal
without a row that would not do: the crate leaves out points that are as good as another one (symmetries,
bounds from the objective alone, points found beside the search), and the other one was just refused. From
then on it uses only methods that leave out no point (`every_point` in `src/lib.rs`), and they ask before a point
counts (`SolveOptions::judge`). **A new method of the crate that may drop an equally good solution must not be
called from there.** A linear model with rows is searched that way from the start: the rows go into the tree.
The MILP engine takes the refused values of the integers out by a row or a split (`take_out` in `milp_driver.rs`).
If the model has continuous variables, others of their values were not asked about: the bound stays open at
that node, and the result is `feasible` unless a point as good is kept (`rust/left_out`). The spatial tree
splits the integers of a refused point first, and gives that choice of them a few nodes more before it
closes it so (`Judged` in `spatial_solve.rs`): what the caller has against a point is often in its integers, and
no split of the other variables would end then. The Python tree leaves out the same or more, so it is not
asked after that. `solver_stats["rust/refused_points"]` counts the refusals. Rows of `lazy_constraints` that the
point keeps refuse it as well, as on every engine, but no bound better than its value is proven then
(`Verdict::Doubt`).
A callback that raises ends the solve with `FeasibilityCallbackError`. LPs and continuous convex models
with one of the two go to Subtree A (#1500).

`cut_callback` writes rows for the relaxations (`on_cut`, `src/cuts.rs` of the crate; the rounds at a node are
`caller_cuts.rs` of discopt-core). A search asks at each open node, with the node's point and box in the
columns of the model as given, and again while the rows move that point: at most 30 rounds at the root and 3
below it. A row that the solve has is written again wherever a point breaks it, in each of its searches, so
the caller is asked about a point that keeps all of them. The rows say something about every solution, so they also hold
for a form of the model that keeps one best solution of each kind (`debug::stands_for`): the columns that
the form took out are read back from the point. A search in the logarithms of the variables, and one that
nobody spoke for, are not asked. A linear model with a cutter goes to the tree with node hooks, without
the presolve in the design of HiGHS, and a convex one starts without the plain start. An empty callback
leaves a nonconvex search as it is.

A row is the caller's word. Each one is checked against the points that the solve has verified, and each new point
against the rows (`CutReport`). A row that leaves one out ends the solve with `CutValidationError`. A point may miss a
row of the model by a tolerance, so it is first moved onto the rows (`PointCheck::settled`): `(x - y)^2 <= 0` passes
at `x - y = 1e-4`, which says nothing against `x <= y`.

After the search the rows that a relaxation was given are looked at (`cut_proofs.rs`): is there a solution that
breaks one and is better than the bound of the answer, by more than 1e-5 relative? Bound propagation is asked first,
then the model for any better solution, and then the model once for each row. A solution ends the solve with the
same error. None is a proof that the bound does not rest on the row (`CutReport::proved`,
`solver_stats["cut_validation/proven"]`). This takes at most a quarter of the time of the search, or half a second if that
is more, and what is still open then is `unproven`, as is a row that is not kept any more (`KEPT_ROWS`) unless there is no better
solution at all. A model that is infeasible with rows is solved once more without them before
that, for at most twice the time so far, or 1 s if that is more. With `deterministic` all of these are counted in
work and nodes (`Spent`, `Look` in `cuts.rs`), so the same rows are proved on every machine. **With one of the two callbacks above a row may
take a point that they would refuse**, so such a solve uses only methods that leave out no point from the
start (`solve_judged`).

**If a row is still open, the solve certifies nothing** (`discopt/_cut_trust.py`): `optimal` becomes `feasible`,
`infeasible` becomes `unknown`, `gap_certified` and `bound_valid` are off, `root_bound` goes, and a warning says so.
`Model.solve(trust_cuts=True)` is the caller's word for the rows and keeps the result. This is settled once, on the
finished result at the entry that the caller called, since later steps close gaps and carry the crate's bound to
the engines below. The count of open rows goes with the callback through all of them (`note_unproven_cuts`). The
Python tree of `solver="bb"` looks for no proof, so each of its cuts is open. The ReLU separator says
`cuts_are_theorems` of itself and needs no word; an object of the caller's with a `native_milp_spec` does.

The result is checked like one of any other route: the point on the declared model, the bound
against its objective. The crate gives a bound only where it proved one, so `bound_valid` is on however the search
ended (`_rust_result`). `_crate_left_open` says when the engines below go on: after `unknown`; after
`feasible`, for a class other than `spatial`; and after a spatial search that ended before its time
with a point and no bound. The point and bound of the crate are kept where they are the better ones.
A spatial search that has both is not followed by a second one of the same kind.

`solver="rust"` (`_solve_rust`, called from `solve_model`) runs the same crate on the whole model with no engine
behind it; its route begins with `rust: discopt-solver`.

What follows is for the models and options that the crate does not take.

---

## 1. Trunk — classification & dispatch

```
Model.solve(...)                                          [modeling/core.py]
  │
  ├─ stream=True ──► NotImplementedError: no backend yields SolveUpdate
  │
  ├─ §0: the Rust solver ──► answer, or go on
  │
  ├─ CONVEX KERNEL (solver=None, no lazy/incumbent callback, big-M): try_convex_solve
  │     defers to the convex-MINLP auto-route below when that one would take the model
  │     (_convex_route_preempts_kernel)
  │
  ├─ cheap root point pass, declared-box FBBT
  ▼
solve_model(...)                                          [solver.py]
  │
  ├─ solver="pounce" ──► _solve_pounce_route  (#1533; before ALL presolve/reformulation)
  │     refuses int/bin vars, GDP/logical constraints, feasibility callbacks
  │     LP  ──► convex_ipm_pounce.solve_lp  (POUNCE lp-ipm)  → "optimal"
  │     QP  ──► certify_psd (exact rational LDLᵀ) ──► convex_ipm_pounce.solve_qp
  │           (POUNCE qp-ipm) → "optimal";  not proved PSD ──► NLP arm
  │     else──► _solve_continuous(tighten_bounds=False)  (filter line-search IPM, once)
  │           → "local_optimal" / "local_limit" / "local_infeasible", never a bound
  │
  ├─ EXPLICIT SOLVER SELECTOR
  │     solver="rust"      ──► _solve_rust     (§0, and no other engine)
  │     solver="scip"      ──► _solve_scip     (whole model to SCIP; never certified here)
  │     solver="gurobi"    ──► Gurobi          (LP … MIQCP only)
  │     solver="mip-nlp"   ──► MIP-NLP facade  (mip_nlp_method: oa / ecp / fp / goa / lp_nlp_bb)
  │     solver="amp"       ──► solve_amp       (Adaptive Multivariate Partitioning)
  │     solver="gp"        ──► GP detect → log-space convex reformulation → solve
  │     solver="gp-minlp"  ──► GP-MINLP detect → y-space node relaxations + integer B&B
  │     solver="sgo"       ──► signomial global optimizer
  │     solver="direct" / "surrogate" ──► derivative-free search, no certificate
  │     solver="bb"        ──► force B&B (skip the crate and the GP / convex auto-routes)
  │     solver=None        ──► CONVEX-MINLP AUTO-ROUTE (#1059; DISCOPT_CONVEX_MINLP_ROUTE, default ON,
  │                             opt-out =0): class ∈ {MIQP, MIQCP, MIQCQP, MINLP} AND certified
  │                             convex at the root AND no option the MIP-NLP family ignores
  │                             (nlp_bb, node_callback, ...) ──► solver="mip-nlp",
  │                             mip_nlp_method="lp_nlp_bb" (in-house simplex master;
  │                             DISCOPT_CONVEX_ROUTE_OA_MASTER=highs and
  │                             DISCOPT_CONVEX_ROUTE_METHOD=oa are opt-ins); else fall through
  │
  ├─ GDP INTERCEPT (model has disjunctions / logic)          [two-axis contract → §4]
  │     gdp_method="oa"    ──► deprecated: warns, and reformulates as big-m
  │     native gdp_method (loa / gloa / ric / enumerate / lbb / ldsda) ──► logic-based loops
  │     gdp_method="big-m"/"hull"/"mbigm"/… ──► reformulate_gdp → standard MINLP (continue)
  │     NB: native gdp_method + solver="mip-nlp" ──► ValueError (contradictory; §4)
  │
  ├─ PRE-DISPATCH REWRITES  (sequential; each may replace `model`)
  │     1. factorable_reformulate   (clear sign-definite denominators / lift factorable terms)
  │     2. integer-bilinear: has_nonconvex_integer_bilinear?
  │           └─ reformulate_integer_bilinear; ADOPT only if result is a *pure MILP*
  │              (classify==MILP AND no residual nonlinear terms; #289 unbounded-factor abort)
  │
  ├─ _pure_continuous?  +  convexity classification (eigenvalue-sound, sense-aware, memoized)
  ▼
classify_problem(model)                                   [_relax/problem_classifier.py]
  │   decision = f( obj degree {linear|quadratic|higher}, row degrees, has int/bin? )
  │   → LP / QP / QCP / QCQP / MILP / MIQP / MIQCP / MIQCQP / NLP / MINLP
  │
  ├─ LP    default ───────────────────► _solve_lp         (Rust simplex; route "rust-lp: discopt LP solve")
  │        that gives no answer ──────► _solve_lp_highs   (verified HiGHS route; the note
  │                                                        "[engine fallback: …]" is in algorithm_route)
  │        DISCOPT_LP_ENGINE=highs, milp_backend="highs" or highs_options ► _solve_lp_highs
  │        milp_backend="native" ─────► _solve_lp         (route "native-lp", #1535)
  │        lazy_constraints / incumbent_callback ► Subtree A (#1500)
  │
  ├─ QP    convex?     ──► _solve_qp     (POUNCE; route "convex-qp")
  │        indefinite? ──► force_spatial ─────────────────┐ (→ Subtree A)
  │
  ├─ MILP  default ──────────────────► _solve_milp_simplex (monolithic Rust MILP engine; route "native-milp")
  │        that gives no answer ─────► _solve_milp_highs   (verified HiGHS route, noted as for an LP)
  │        DISCOPT_LP_ENGINE=highs, milp_backend="highs" or highs_options ► _solve_milp_highs
  │        milp_backend="native" (#1535) ► _solve_milp_simplex, no fallback; honours strategy,
  │                                   max_nodes, node_callback, branching_rule (pseudocost |
  │                                   most_fractional | least_fractional | strong), milp_cuts
  │        node_callback ─────────────► _solve_milp_simplex (HiGHS shows no nodes)
  │        lazy_constraints alone ────► LP branch-and-cut (_solve_milp_lazy_native; route "native-milp-lazy")
  │        cut_callback with a native_milp_spec ► _solve_milp_simplex(relu_cuts=...) (#2157)
  │        incumbent_callback / cut_callback (only where the Rust solver of §0
  │        steps aside), or any of the three with milp_backend="native"
  │                                   ► Subtree A (#748, #1535: no MILP engine screens them).
  │                                   nlp_bb=True + cut_callback raises.
  │
  ├─ MIQP  convexity check (eigenvalue):
  │          convex    ──► normally never reached: the convex-MINLP auto-route above already
  │                         sent it to mip-nlp/lp_nlp_bb. Reached only when that route refused
  │                         (opt-out =0, or a caller option it ignores) ──► _solve_miqp_bb
  │                         (self-hosted B&B, POUNCE node QPs; #359)
  │          nonconvex ──► fall through (→ Subtree A)   (a convex MIQP solver would false-certify)
  │
  └─ NLP / MINLP cascade:                          (ipm/sparse_ipm nlp_solver → POUNCE here)
        ├─ CONVEX NLP fast path (pure_continuous & convex): _solve_continuous
        │     optimal ──► return
        │     not-certified → nonsmooth(abs/min/max) ──► Subtree A (exact piecewise)
        │                     clearable denominator   ──► clear + Subtree A
        │                     else                    ──► return unconverged
        ├─ skip_convex_check on a continuous model ──► _solve_continuous: one LOCAL solve
        │     (route "local-nlp", no bound)
        ├─ CONVEX MINLP (nlp_bb=None & convex & no lazy/incumbent/cut callback) ──► Subtree B
        │     (_solve_nlp_bb). As for convex MIQP, only reached when the auto-route above refused.
        ├─ nlp_bb=True with integers ──► Subtree B (heuristic, no bound, if nonconvex)
        └─ NONCONVEX NLP / MINLP, forced-spatial QP·MIQP   ──► Subtree A
```

| Decision | Criterion | Options |
|---|---|---|
| Rust solver | class switches, options, variables, coverage | the seven classes of §0, or go on |
| solver selector | explicit `solver=` | rust / scip / gurobi / mip-nlp / amp / gp / gp-minlp / sgo / direct / surrogate / bb / pounce |
| GDP intercept | disjunctions + `gdp_method` | native loops / big-m / hull / mbigm / … |
| reformulations | structural detectors | factorable clear/lift; integer-bilinear→MILP (only if *pure*) |
| classify_problem | obj degree × row degrees × has-int | LP … MIQCQP / NLP / MINLP |
| QP·MIQP convexity | eigenvalue test | convex→fast solver; indefinite→spatial (avoids false-optimal) |
| LP / MILP engine | `milp_backend=` keyword (`highs`/`native`, wins), else `DISCOPT_LP_MILP_BACKEND` / `DISCOPT_LP_BACKEND`, else `DISCOPT_LP_ENGINE` (`auto`, `highs`, `rust`) | in-house Rust engine; HiGHS as the fallback of `auto` or on request |
| NLP·MINLP convexity | eigenvalue, memoized | convex→single-NLP or NLP-BB; nonconvex→spatial |
| convex-MINLP auto-route | `solver=None`, class MIQP/MIQCP/MIQCQP/MINLP, root-certified convex, `DISCOPT_CONVEX_MINLP_ROUTE` (default on) | mip-nlp/lp_nlp_bb (simplex master); refused → NLP-BB / MIQP-BB below |
| `nlp_bb` | None(auto) / True / False | auto: convex MINLP → auto-route, NLP-BB only if that refuses; True forces NLP-BB (and blocks the auto-route); False forces spatial |

---

## 2. Subtree A: spatial Branch-and-Bound

Reached for nonconvex NLP/MINLP, indefinite QP/MIQP, `nlp_bb=False` and forced-spatial models.
The sound engine behind the Rust solver: each node is bounded by a **valid outer relaxation**.

`_try_native_spatial_kernel` is asked first (route `native-spatial`; `DISCOPT_NATIVE_SPATIAL_KERNEL=0`
opts out): one tree in Rust, with the McCormick LPs on the in-house simplex. It takes no callback, start
point, debugger or tuning and no RLT or strategy option, so `_native_kernel_bypass_reasons` sends a
solve with one of those to the tree in Python (route `spatial-bb`). A model with an operator that the
kernel does not cover goes there too. The rest of this section is that tree.

### Root setup (one-time)
```
extract var info ─► root FBBT presolve ─► root infeasible? ─► return INFEASIBLE
   │
   ├─ root OBBT range reduction        [obbt_tighten_root]   gated: has-continuous,
   │     n_vars ≤ 500, NOT known-convex, budget = min(0.1·time_limit, 15s), 3 rounds
   │
   ├─ alphaBB eligibility:  n_vars ≤ 50 & not-convex & evaluator has _obj_fn  → _use_alphabb
   │
   └─ choose per-node BOUND MODE  _mc_mode:
        "auto" ─► nonconvex with an objective ─► "lp";  else "none"
        "lp"  ─► build MccormickLPRelaxer( psd_cuts, rlt_cuts, rlt_level1 )
        │          RLT resolution:  rlt switch → rlt_level1 (build-time, root bound)
        │                                      + rlt_cuts   (per-node separation)
        │                           auto: engage level1 when n_vars ≤ _AUTO_RLT_LEVEL1_MAX_VARS
        │          no relaxable nonlinearity, or nothing to branch on ─► drop relaxer ─► "none"
        │          cuts="auto" & no explicit psd/rlt ─► _apply_auto_cut_policy (RLT vs PSD by structure)
        │          spatial-integer cols ─► tree.set_spatial_integer_cols  (nonlinear-term integers, #194/#202)
        "none"─► alphaBB / interval floor   (rigorous, weak)
   + root cut pool: PSD/RLT separated ONCE, inherited (warm) at every node
```

### Node loop (per batch/iteration)
```
deadline = t_start + time_limit
while open nodes and not finished:
  export batch from Rust tree  (size = batch_size)
  for each node in batch:
     ├─ deadline passed? ─► skip (bound = -inf, decertify gap), exit at next batch top
     ├─ NODE BOUND (one of):
     │     McCormick LP relaxer.solve_at_node   (Rust simplex;
     │        rebuilds the lifted LP at the box + inherited cuts + on-demand separation)
     │     node NLP                              (root multistart / warm-started child)
     │     alphaBB / interval floor              (_mc_mode="none")
     │     relaxation infeasible ─► RIGOROUS FATHOM (sentinel; subtree pruned soundly)
     ├─ per-node OBBT  (iteration>0, budget, incumbent cutoff)   range reduction on branched nodes
     ├─ cut separation (capped rounds): multilinear / edge-concave / PSD / RLT
     ▼
  PRIMAL HEURISTICS:
     iteration 0  ─► feasibility_pump, fractional_diving        (find first incumbent)
     iteration>0 & gap-open & not-convex ─► LNS layer:
        node-diving (diversify) · RINS (improve) · local-branching (improve, escalating k)
        (sound: re-verify feasible, inject only on strict improvement; dual bound untouched)
  BRANCHING:
     objective-gating priority (_select_priority_branch_var)
     + pseudocost; strong branching (_strong_branch_lp) for unreliable
       pseudocosts below tree.reliability_threshold()
  import results to tree · node_callback · check termination
TERMINATION: tree finished | gap converged | deadline | node cap
  ─► dual recovery at incumbent ─► gap certification (gap_certified only if bound valid)
```

| Per-node decision | Criterion | Options |
|---|---|---|
| bound mode | relaxable nonlinearity? convex? | lp (McCormick) / none (alphaBB) |
| cuts | `cuts`, `psd_cuts`, `rlt_cuts`, `rlt` | RLT level-1 + per-node / PSD / multilinear / edge-concave / auto-policy |
| per-node OBBT | iteration>0, budget, incumbent cutoff | on / skipped |
| branching | (built-in) | pseudocost + priority + strong branching |
| primal | iteration, gap-open, convexity | feasibility_pump+diving (root) · node-diving/RINS/local-branching (LNS) |

---

## 3. Subtree B — `_solve_nlp_bb` (nonlinear Branch-and-Bound)

Reached for `nlp_bb=True` on a model with integers, and for a convex MINLP under `nlp_bb=None` only when the convex-MINLP auto-route to mip-nlp/lp_nlp_bb refused it (§1). Each node solves the original
**NLP with discrete vars bound-fixed** instead of a McCormick relaxation. For a
*convex* MINLP the converged node NLP objective is a valid lower bound (certifies
gap); for nonconvex it runs in heuristic mode (`gap_certified=False`).

### Setup
```
tree.initialize · evaluator = cached_evaluator(model) · infer constraint bounds
warm-start: initial_point feasible? ─► tree.inject_incumbent
_use_pounce_batch = (nlp_solver="pounce" and n_vars ≥ _POUNCE_BATCH_MIN_VARS)
```

### Node loop
```
iteration = 0
while True:
  elapsed ≥ time_limit? ─► break          (deadline)
  export batch from tree
  per-node FBBT infeasibility precheck · optional in-tree presolve (stride)
  ├─ NODE NLP SOLVE:
  │     _use_pounce_batch & n_batch>1 ─► _solve_batch_pounce   (batched KKT, GIL-amortized)
  │     else (serial)                 ─► _solve_node_nlp       (root: multistart; child: warm-start)
  │     node objective = bound (valid for convex ⇒ certifies; heuristic for nonconvex)
  ├─ ROOT PRIMAL (iteration 0):
  │     RENS (primary)        [gated: ≤ max_free=24 fractional integers; else bail]
  │       sub-MINLP fixed to the relaxation's integer rounding, solved exactly (rens=False sub-solve)
  │     feasibility_pump ─► fractional_diving         (fallbacks when RENS bails / no incumbent)
  ├─ import results to tree · node_callback
  ├─ LNS IMPROVEMENT LAYER  (#321; iteration>0, has integers, gap-open):
  │     RINS (between incumbent & node relaxation) · local-branching (Hamming-ball sub-MIP, k∈{2,5,10})
  │     recursion guard: _lns_enabled (the local-branching sub-solve passes False; never nests)
  │     sound: re-verify integer+constraint feasible, inject only on strict improvement
  └─ termination: tree.is_finished() | gap converged | deadline
  iteration += 1
─► dual recovery at incumbent ─► gap certification
```

| `_solve_nlp_bb` decision | Criterion | Options |
|---|---|---|
| node solve path | `nlp_solver="pounce"` & n_vars≥threshold & batch>1 | `_solve_batch_pounce` / serial `_solve_node_nlp` |
| node NLP start | iteration | root multistart / warm-start from parent |
| root primal | RENS gate (≤24 fractional ints) | RENS / feasibility_pump / fractional_diving |
| LNS improvers | iteration>0, integers, gap-open, `_lns_enabled` | RINS + local-branching / skipped |
| bound validity | convexity | valid (certifies) / heuristic (`gap_certified=False`) |

> Note (perf, 2026-06): on the syn/rsyn/clay families that take this path, the LNS
> improvers (#321) close the gap where the incumbent is near a good basin
> (clay0204m 43%→12%) but cannot escape far basins (syn40m) — there the heuristics
> return worse points than the B&B's own node incumbent, so the residual gap is a
> global-*search* problem, not a primal one. See `performance-plan.md`.

---

## 4. Two-axis solver API contract (locked, #323)

The solver API has **two orthogonal axes**. They answer different questions and
must never be aliased together. This contract was agreed while reviewing #319/#320
and locked by #323 so later work does not drift; the enforcement below ships and is
tested — do not weaken it without re-litigating the contract.

**Axis 1 — `gdp_method`: *how a disjunctive model is handled.*** Either reformulate
the disjunctions into an algebraic MIP/MINLP, or solve the disjunctive form
*natively* via a logic-based method.

| `gdp_method` | Meaning | Kind |
|---|---|---|
| `big-m`, `hull`, `mbigm`, `auto`, `simplex`, `binary_multiplication` | reformulate disjunctions → algebraic MIP/MINLP | reformulation |
| `loa` | logic-based OA, solved natively on the disjunctive form (`solve_gdpopt_loa`) | native disjunctive |
| `gloa` | global logic-based OA (#1775 G4.3): LOA with a MILP-relaxation master of every row and global subproblems, so its bound needs no convexity certificate (`solve_gdpopt_loa(algorithm="gloa")`) | native disjunctive |
| `ric` | relaxation with integer cuts (#1775 G4.2): the lowered model's linear rows plus no-goods as the master, global subproblems, a no-good only on a certificate (`solve_gdpopt_loa(algorithm="ric")`) | native disjunctive |
| `enumerate` | every configuration solved globally (#1775 G4.2); refuses above `max_configurations` (default 10⁴) instead of truncating; the LB is the min over configurations, published once all have one | native disjunctive |
| `lbb` | logic-based branch and bound (#1775 G4.4 stage 1): best-first over disjunctions; a node is the work model with its partial selection applied, solved by discopt under a per-node budget, so a certified node solve closes its subtree; logic propagation prunes refuted children | native disjunctive |
| `ldsda` | logic-based discrete-steepest descent (#1775 G4.5): a **local** neighbor/line search over external variables (`exactly(1)` groups of Booleans); each point's Booleans are pinned and the rest solved — by the local NLP when the logic decides every disjunction, else by discopt; no bound, never `optimal` | native disjunctive (local) |
| `oa` | *deprecated* — was "OA solver + big-M reform"; now warns and reforms as `big-m` | deprecated |

The native set is `solver.NATIVE_GDP_METHODS`; the subset that runs is
`IMPLEMENTED_NATIVE_GDP_METHODS`. Native methods share one loop
(`discopt.gdp.algorithms.GDPAlgorithm`: deadline into every subsolve, the
§5.4 status rules of #1775 — never `optimal` with a configuration unresolved or
an LB the method cannot certify) and take their options through **`gdp_options`**,
a mapping with Pyomo GDPopt's key names (`iterlim`, `init_algorithm`,
`set_cover_iterlim`, `OA_penalty_factor`, `max_slack`, `integer_tolerance`,
`check_sat`, `direction_norm`, `subproblem_presolve`). An unknown key, a key the
chosen method does not read yet, and any `gdp_options` with a reformulation method
raise `ValueError` at entry. `loa` (#1775 G4.1, `discopt.gdp.algorithms.loa.LOA`) reads `iterlim` (default: `max_nodes`), `init_algorithm` (default `no_init`), `set_cover_iterlim` and discopt's own `subproblem`: `"global"` (the default) certifies each configuration's reduced subproblem with discopt and falls back to the local NLP step when that proves nothing; `"nlp"` is the pre-G4.1 loop (fixed-integer NLP on the big-M lowering). Measured on the `gdp_parity` panel at 60 s: `nlp` 8 solved, `global` 12, 0 incorrect. `loa`, `gloa`, `ric` and `ldsda` also read discopt's own `subproblem_time_limit` (#1984): each global subproblem's wall budget in seconds, default a tenth of the run within [1 s, 30 s] (#1153, LBB's node budget). Before #1984 LOA's global subproblem had no cap, and one nested `Model.solve` took 849 s of a 3600 s run. A subproblem stopped by the cap is uncertified, never excluded as resolved. LOA logs one INFO line per iteration to the `discopt.solvers.gdpopt_loa` logger (master bound, selected disjuncts, subproblem outcome and time, bound and incumbent in model units). `gloa` (#1775 G4.3, `discopt.gdp.algorithms.gloa.GLOA`) reads `iterlim`, `init_algorithm` and `set_cover_iterlim`; its subproblems are always global, so it reads no `subproblem` key. `ric` (#1775 G4.2) reads the same three keys; `enumerate` reads only discopt's own `max_configurations` (an integer ≥ 1). `lbb` (#1775 G4.4, `discopt.gdp.algorithms.lbb.LBB`) reads `iterlim` (a node limit) and `check_sat` (a bool; default on here, since logic propagation is exact and replaces Pyomo's z3 check). `ldsda` (#1775 G4.5, `discopt.gdp.algorithms.ldsda.LDSDA`) reads Pyomo's `starting_point`, `logical_constraint_list` and `disjunction_list` (the *names* of `exactly(1)` logical constraints and root disjunctions; Pyomo takes the components), `direction_norm` (`"L2"` or `"Linf"`), `iterlim`, `check_sat`, and `subproblem` (`"local"`, the default, or `"global"`). With no lists, every root exactly-one disjunction is an external variable; with no `starting_point`, each group takes its first value the logic does not refute.

**Reformulation details added by #1917** (2026-10-31). They change none of the
contract above.

- **`hull`, a row whose `g(0)` is not finite** (`log x`, `1/x`). It used to raise
  `HullPerspectiveOriginError`, because the eps-perspective needs `g(0)`. It is now
  lowered by the eps-free lifted perspective whenever `g` is bounded on its
  disjunct's own box: `v - y t = 0`, `t` in that box, row `y g(t) <sense> y rhs`
  (`_relax/gdp_reformulate.py` `_origin_free_hull_row`). The refusal stands when
  `g` is unbounded there. Every row whose `g(0)` is finite keeps the
  eps-perspective, byte for byte.
- **Graduated by their §5 panels** (default ON; `=0` restores the legacy route;
  data in `docs/dev/data/1917-flag-panel/`):
  - `DISCOPT_GDP_ENUMERATE_CUTOFF` (`enumerate`): each configuration bounded
    against the incumbent.
  - `DISCOPT_GDP_BOUND_PRETRANSFORM` (big-m / mbigm): the univariate rows of a
    SELECT_ONE disjunction become `sum_k L_k y_k <= x <= sum_k U_k y_k`.
- **Retired** (flag and implementation deleted; the audit rows record why):
  - `DISCOPT_HULL_LIFTED_RATIO` (the eps-perspective evaluated at a lifted
    `t = v / yhat`). Its panel failed cert-clean, and on the Python tree it
    certified a false optimum.
  - `DISCOPT_MBIGM_CONDITIONED` (mbigm with per-sibling exact-LP Ms): cert-clean,
    no instance gained, SGM slightly worse.
  - `DISCOPT_GDP_DISJUNCT_FBBT` (big-M bounded over the siblings' FBBT boxes):
    cert-clean, one instance gained (syngas 0/3 -> 2/3), slower on others.
- The GDP-algorithms notebook (`docs/notebooks/gdp_algorithms.ipynb`) walks
  through the native methods, `gdp_options` and these flags on one model.

**Axis 2 — `solver` / `mip_nlp_method`: *how the resulting algebraic MIP/MINLP is
solved.*** With `solver="mip-nlp"`, `mip_nlp_method` selects the decomposition
algorithm: `oa`, `ecp`, `fp`, `goa`, `lp_nlp_bb` (implemented); `roa` (reserved).

### The two locked rules

1. **Native-disjunctive `gdp_method` + `solver="mip-nlp"` raises.** Requesting a
   native `gdp_method` (any of `NATIVE_GDP_METHODS`, reserved ones included) together with `solver="mip-nlp"` is contradictory —
   one says "solve the disjunctions natively," the other says "reformulate to
   algebraic and decompose." This raises a clear `ValueError` rather than silently
   reformulating away the native request.
   Enforced: `solver.py` `_validate_gdp_method` at `solve_model` entry (before the
   reserved-name refusal, so the conflict is what a caller sees), and again in the
   mip-nlp route's `native_gdp_methods` guard.
   Tests: `test_mip_nlp_rejects_native_gdp_solver_method` (`python/tests/test_mip_nlp.py`),
   `test_rule_1_covers_every_native_method` (`python/tests/test_1775_g3_1_gdp_routing_and_base.py`).

2. **`goa` ≠ `gloa`; they must stay distinct and must not be aliased.** `goa` is a
   `mip_nlp_method` (generalized/global OA over the *algebraic* MINLP). `gloa`
   (global *logic-based* OA) belongs on the *native* `gdp_method` axis, where it
   runs since #1775 G4.3 — requesting it as a `mip_nlp_method` raises and points the caller at
   `goa` (algebraic) vs the `gdp_method` axis (logic-based).
   Enforced: `mip_nlp.py` `_normalize_method`.
   Test: `test_mip_nlp_method_gloa_is_reserved_for_gdp_axis` (`python/tests/test_mip_nlp.py`).

The
umbrella "establish the two-axis API" work is tracked in
`mip-nlp-upstream-readiness.md` (issue #111).
