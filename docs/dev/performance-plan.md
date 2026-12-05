# discopt performance plan — measured, staged, correctness-preserving

> Status: proposed, **grounded in a measurement pass (2026-06-24)** that
> overturned the first draft's cost model. The raw numbers are in the Appendix;
> read them before trusting any stage. Unifies the scattered performance issues
> (#309, #287, #282, #280, #267, #196, #208, #187). The narrow
> `scip-gap-closing-plan.md` (integer-product cuts, nvs17/19/24) studied a
> *different family* whose cost profile (LP-bound) does **not** match the spatial
> panel measured here — see §1.1.

## 0. The one non-negotiable: correctness is a gate, not a goal

Every change ships **only if the correctness panel stays green** — speed is the
objective, correctness is a hard constraint with zero slack:

1. `pytest -m smoke` (209) — 0 failures.
2. `pytest -m slow python/tests/test_adversarial_recent_fixes.py` (PR #315) — the
   10 adversarial problems on the week's soundness fixes: no false-feasible /
   -infeasible / -unbounded / -optimal, sound certificate, no crash.
3. **`incorrect_count == 0`** on the perf panel (`benchmarks/metrics.py` already
   encodes the invariants: an incumbent never beats the oracle; a `gap=0`
   "optimal" sits at the optimum).
4. The **certificate invariant** per instance: `bound ≤ incumbent` (min) /
   `bound ≥ incumbent` (max); a valid dual bound never crosses the oracle.

A perf change that improves wall time but trips any of (1)–(4) is a **regression**.
This discipline is what let the week of 2026-06-18..24 land speed/robustness work
without re-introducing the false-optimal / false-feasible bugs it fixed.

## 1. The measured cost model (this replaces the first draft's guesses)

I profiled four panel instances (gear4, ex1252, kall_congruentcircles_c72,
rsyn0810m) with the built-in `jax_time / rust_time / python_time / node_count`
split and an XLA-compile counter (`jax_log_compiles`). **Three findings overturned
the first draft:**

1. **`rust_time ≈ 0` everywhere on the spatial panel.** gear4 0.01s, ex1252 0.00s,
   kall 0.00s. There is **no LP-solve / Python→Rust round-trip cost** to cut on
   these instances. The first draft's C1 ("per-node McCormick LP + Python→Rust
   round-trip"), inherited from the scip-gap doc's §1.1, is **not supported** here.
   (That doc studied nvs17/19/24 — a different, genuinely LP/cut-bound family. Its
   conclusions are scoped to that family, not the spatial panel.)

2. **There are two JAX cost modes, and the Stage-1 entry experiment + a validated
   patch corrected my initial read of both.** Measured compile counts (20 s):
   ex1252 14 @ 1.08 s; gear4 **412 caught, only 6 distinct signatures** (e.g.
   `concat_constraints` compiled 164×, `lagrangian`/`fn` 82× each, all at the
   *identical* shape `float64[6]`). Identical-shape recompiles ⇒ **not** shape
   variance (my first guess, *falsified*). Attribution: **110 of 111 evaluators on
   gear4 are constructed by `primal_heuristics.py:1045` (`diving`)**, which calls
   `NLPEvaluator(model)` directly, bypassing the existing `_make_evaluator` cache.
   **But** a patch routing those through the cache cut gear4 wall **70.7 s → 55.0 s
   (−22 %, bound-neutral: 5921→5921 nodes, identical obj)** while `jax_time` *barely
   moved* (22.8 → 22.2 s) — the 15 s saving was **entirely `python_time`
   (47.7 → 32.5 s)**. So the evaluator-rebuild cost is the **Python** cost of
   constructing evaluators (DAG/trace/jit setup), *not* the XLA compiles it
   triggers (those were cheap). And gear4's 22 s of JAX is dominated by **per-node
   evaluation × 5921 nodes** (jax scales linearly with node count), which caching
   does not touch.

3. **Python orchestration is the largest single cost on gear4.** `python_time
   47.7 s` > JAX 22.9 s; ~15 s of it (32 %) is the avoidable evaluator-rebuild
   above (validated), the rest (~32 s) is per-node orchestration × 5921 nodes.

### Re-derived cost centers (measured, not hypothesized)

| # | Cost center | Measured evidence | Issues |
|---|---|---|---|
| **CC1** | **Evaluator-rebuild Python cost** — heuristic sites call `NLPEvaluator(model)` directly, bypassing the `_make_evaluator` cache; the cost is Python DAG/trace/jit *construction* (not the XLA compiles) | gear4: 110/111 evaluators from `primal_heuristics.py:1045 (diving)`; **patch → −22 % wall, all from `python_time`** (bound-neutral) | #309, #196 |
| **CC2** | **Per-node orchestration + evaluation × node count** — the bulk of both `python_time` and `jax_time` scale linearly with nodes | gear4 wall 15 s→71 s as nodes 1381→5921; ~8 ms/node Python + ~4 ms/node JAX-eval | #309, #208 |
| **CC3** | **Node count** — the multiplier on CC2 | gear4 5921 nodes (BARON ~handful) | #309, #208 |
| **CC4** | **Incumbent latency** — first feasible point too late under short budgets | kall first incumbent ~12.9 s (mostly JAX before the first node) | #287, #282, #280, #267, #188 |
| **CC5** | **Few but expensive relaxation compiles** — large lifted-McCormick / Jacobian fns compile ~1 s each | ex1252: 1 (cached) evaluator yet 14 @ 1.08 s, triggered from `_tighten_node_bounds_with_status` / the relaxation path | #187, #196 |
| ~~LP / Rust round-trip~~ | **removed for this panel** — measured ≈ 0 | rust_time 0.00–0.01 s | (still applies to nvs* per scip-gap doc) |

rsyn0810m is the one panel member that is plainly **Python-bound** (python 8.8 s,
jax 2.1 s, 127 nodes), reinforcing CC1/CC2.

**Corrected leverage ranking (after the entry experiment):** the *validated*
quick win is CC1 (evaluator caching, −22 % gear4 wall, bound-neutral, low risk —
ship first). But it is **not** dominant: the bulk of gear4 is CC2/CC3 (per-node
cost × 5921 nodes), so **node-count reduction is the largest lever**, not the
recompilation story the first two drafts told. CC5 (ex1252's expensive relaxation
compiles) is a separate, smaller-scoped investigation and is where #187's
"architectural compile" actually lives — narrower than I claimed.

## 2. Stage 0 — Observability & the perf gate (prerequisite, ~1 PR)

> **Implemented.** `discopt_benchmarks/perf/` (`measure.py`, `panel.py`,
> `gate.py`), baseline at `docs/dev/data/perf-baseline.jsonl`, `make perf-gate` /
> `make perf-baseline`. The two previously-missing metrics — `xla_compile_count`
> and `time_to_first_incumbent` — are now recorded per solve. The baseline already
> shows the Stage-1 win: gear4 went from **810 → 5** XLA compiles
> (`compiles/node` ~0.0008). Gate logic is unit-tested in
> `discopt_benchmarks/tests/test_perf_gate.py`.

**Work items**
- **Perf panel**: version-controlled ~25 instances spanning CC1–CC4 (gear4,
  ex1252/ex1252a, kall_*/graphpart_* latency set, syn*/rsyn*, nvs17/19/24,
  autocorr_bern25-25, carton7). < 10 min to run.
- **Record the split that actually matters**: `jax_time`, `python_time`,
  `rust_time`, **`xla_compile_count`** and **`xla_compile_seconds`** (new — this
  pass shows compilation is the cost; we must track it directly), `node_count`,
  `time_to_first_incumbent` (new — CC4 is currently unmeasured).
- **`make perf-gate`**: runs the panel, writes `docs/dev/data/perf-baseline.jsonl`,
  **fails** on any correctness-panel failure or > 15 % regression on wall **or**
  node_count **or** xla_compile_count. Nightly, not on the fast path.

**Exit gate**: `make perf-gate` green on `main`; baseline committed; the compile
counter confirmed (the entire plan now hinges on it, so it must be a first-class,
trusted metric, not a one-off `jax_log_compiles` hack).

**Risk**: low (pure measurement). **This stage must land first** — every claim
below is falsifiable only against it.

## 3. Stage 1 — Route heuristic evaluators through the cache (CC1; the validated quick win)

**Entry experiment — done (2026-06-24), and it falsified two of my hypotheses:**
1. *Shape variance* (draft 2's premise) — **falsified**: the recompiled functions
   carry *identical* shapes (`concat_constraints` float64[6] recompiled 164× on
   gear4), so it is not a shape-keyed cache miss.
2. *XLA recompilation is the dominant cost* — **falsified by a validation patch**:
   routing `diving`'s evaluator through a per-model cache cut gear4 wall −22 % but
   `jax_time` barely moved; the win was **all Python** (evaluator *construction*
   cost), and the dominant remaining cost is per-node work × node count (CC2/CC3),
   not compilation.

**What is actually true (measured):** `primal_heuristics.py:1045` (`diving`) — and
~17 other sites (pounce_layer ×5, differentiable ×8, primal_heuristics ×3, …) —
call `NLPEvaluator(model)` directly, **bypassing the existing fingerprint cache in
`_make_evaluator` (solver.py:414)**. Each rebuild re-pays the Python DAG/trace/jit
construction. On gear4 that is 110 rebuilds ≈ 15 s of `python_time`.

**Work item (small, mechanical, bound-neutral):** route the cache-bypassing
`NLPEvaluator(model)` sites through `_make_evaluator(model)` (or thread the
already-built evaluator down the call chain). The evaluator is stateless in the
evaluation point (you pass `x` to `evaluate_*`), so reuse across dives/heuristics
is exact.

**Exit gate (measured against Stage 0 baseline):** gear4 `python_time` ↓ ≥ 25 % at
**unchanged node_count and identical objective** (validated prototype: 47.7→32.5 s,
nodes 5921→5921, obj identical); the same on the heuristic-heavy panel members.

**Correctness gate:** the run must be **bound-neutral** — assert `node_count` and
certified `objective` are *unchanged* vs baseline on a certifying panel (a cached
evaluator is the same math; if either moves, the cache is wrong). Full correctness
panel green. (The prototype already showed 5921→5921 / identical obj.)

**Risk:** low. Same evaluator object, same numerics; the only failure mode is a
stale cache across a genuinely different model, guarded by the existing fingerprint.

> Note on size: this is a **real but moderate** win (~22 % on gear4, less where
> heuristics fire less). It is *not* the headline lever — CC2/CC3 (per-node cost ×
> node count) is. It ships first because it is measured, safe, and free of search
> changes.

## 4. Stage 2 — Cut Python per-node orchestration (CC2)

gear4 spends **47.7 s in Python** for 5921 nodes (> its JAX). Even after CC1, an
8 ms/node Python tax caps throughput. Profile the per-node Python path
(`py-spy record` on a gear4 run) and attribute the 8 ms: node bookkeeping, array
marshaling to/from JAX, the tree-management glue.

**Likely work items** (decided by the `py-spy` attribution, not guessed)
- Batch node processing (already partially present) so per-node Python fixed costs
  amortize over a batch.
- Move the hot per-node bookkeeping into the existing Rust tree manager (the Rust
  side is nearly idle — `rust_time ≈ 0` — there is headroom to do *more* there).
- Avoid per-node Python⇄numpy⇄JAX array copies for unchanged data.

**Exit gate**: gear4 `python_time` ↓ ≥ 2× at unchanged node_count; nodes/s up
correspondingly.

**Correctness gate**: bookkeeping/marshaling changes are bound-neutral — the
returned optimum and node count must be **unchanged** (assert exact equality of
`objective` and `node_count` on a certifying panel). Full panel green.

**Risk**: low–medium (mechanical), *if* gated by the unchanged-result assertion.

## 5. Stage 3 — Incumbent-first (CC4)

CC4 is now understood as CC1 at the front of the search: kall spends 12.2 s
**compiling** before its first incumbent (not "the spatial node loop is
expensive", as #287 hypothesized). Stage 1 attacks the root cause; Stage 3 adds the
latency-specific safety net.

**Work items**
- Run dive / RENS (#302) / RINS (#276) at the **root**, before the heavy relaxation
  compiles, and **return the incumbent the moment it is found** (#287's suggested
  direction) so a hard-timeout still yields the best feasible point.
- Make the primal deadline-aware so it never becomes the overrun.

**Exit gate**: `time_to_first_incumbent` on kall_congruentcircles_c72 ≤ 6 s (was
12.9 s); zero no-incumbent hard-timeouts on the #287 panel (kall_*, graphpart_*,
tln4, flay04h) at a 10 s budget; syn*/rsyn* (#282) median gap improves (better
early incumbent + more budget for the bound).

> *Measured 2026-07-17 (`issue-282-syn-rsyn-diagnosis-2026-07-17.md` §R2) — the #282
> clause above is half-right and should be scored accordingly.* CC4 genuinely owns
> #282's **short-budget** regime: at the issue's 5 s budget **6/7 syn/rsyn return no
> incumbent at all** because the root alone costs 5–21 s (`presolve` ≈ 2.6 s/call). But
> "better early incumbent" does **not** close #282 at 60 s+: the gap there is
> **dual-dominated 7/7**, and on `syn15m02hfsg`/`syn30hfsg` the incumbent is already the
> proven optimum. For #282, score CC4 on *no-incumbent-at-short-budget*, not on median gap
> — the median gap is the bound's to close (§R2-6).

**Correctness gate**: incumbents pass the existing feasibility gate (they already
do — these are sound suboptimal points); nothing is certified optimal without the
bound (`gap_certified` discipline). Low correctness risk.

> **Incumbent *quality* sub-gap closed (2026-07-16, #188).** CC4's latency framing
> did not cover the basin-quality gap on pure-continuous nonconvex models: that
> class had zero diversification end to end (pump/ILS/diving/RINS/RENS no-op with
> no integers; root multistart skipped on the MC-LP path; node NLPs warm-start
> from the parent point), so kall_congruentcircles_c51 parked at the 1.5371
> two-row local packing forever. Fix: root stratified continuous multistart
> (`primal_heuristics.continuous_multistart`, `DISCOPT_CONTINUOUS_MULTISTART`,
> default ON) — c51 reconstruction now reaches the 1.07301 global (c41 sibling
> and kall_circles_c8a C-38 lock unregressed).
> **Falsified in passing:** #188's "random multistart is a confirmed dead end
> (40/40 infeasible)" does not hold on the current POUNCE backend — 54/64
> *stratified* starts converge to constraint-verified feasible KKT points
> (~90 ms/solve), 3/32 in the global basin on every seed tried; the 4
> deterministic anchors and LP-vertex seeds never leave 1.54–3.23. The dead end
> was the sampling scheme + old backend, not multistart per se.

## 6. Stage 4 — Node-count reduction (CC3; highest leverage, strictest gate)

> **Entry experiment (2026-06-24) — falsified the framing below; read this first.**
> I measured the bound trajectory (`node_callback` → `best_bound`/`incumbent`) and
> the solve path/wall for the node-heavy panel. Three results overturn "branching
> is the safe node-count win":
>
> | instance | nodes | wall | bound behavior | reading |
> |---|---|---|---|---|
> | gear4 | 5921 | **70 s** | **best_bound pinned at 0** for all 5921 nodes, jumps to opt only at the end | bound problem, not branching |
> | nvs17 | 43 | — | bound diverges below opt (uninformative) | bound problem |
> | ex1263 | **15335** | **0.9 s** | Rust MILP B&B ~17 000 nodes/s | node_count ≠ wall — *not slow* |
> | tln4 | 6970 | 13.8 s | Rust MILP path | MILP-side, separate |
> | nvs22 / clay0303hfsg | 103 / 229 | 16 / 30 s | bound *climbs* to opt | branching-lever, but tiny |
>
> 1. **node_count ≠ wall.** ex1263's 15 335 nodes solve in **0.9 s** — chasing its
>    node count would optimize a non-problem. The metric that matters is wall, and
>    the gate must read it that way (it gates node_count only for *slow* certifying
>    instances).
> 2. **The one slow node-heavy instance (gear4) is bound-pinned at 0** — no branch
>    order can fathom against a 0 bound, which is why the *already-implemented*
>    strong/pseudocost/reliability branching does not help it. This is the hard,
>    partially-unsolved **#196** relaxation problem (lift the pinned bound via
>    per-node lifted-FBBT / OBBT-on-aux / SOS1 recognition), **not** branching.
> 3. Where the bound *does* climb (nvs22, clay), node counts are small — modest
>    wins, not the lever.
>
> **Consequence:** there is no clean, safe, high-impact Stage-4 win via branching.
> The real lever is **bound-strengthening on the pinned-bound class** (#196/#208) —
> high value but high risk (a wrong bound is a false certificate, the nvs22 #277 /
> st_ph10 #306 failure mode), so it is a scoped, differential-bound-gated,
> multi-PR effort, not a quick change. A branching PR was **not** shipped because
> the measurement shows it would not move the slow instances.
>
> **GNN-branching consequence (2026-07-18) — scaffold removed, #236 closed
> not-planned.** The untrained GNN branching path (`branching_policy="gnn"`)
> was removed rather than trained: it had always been inert (hardcoded
> `params=None` → most-fractional fallback), and the entry experiment above
> shows its best case — a cheap imitation of strong branching — cannot move
> the slow tail, since *actual* strong/pseudocost/reliability branching
> already does not. Revisit only if the slow tail stops being bound-limited
> (post-#196 branch-and-reduce work).

> **Bound-lifting follow-up (2026-06-24) — the one *ready* lever is measured-dead.**
> `obbt.obbt_tighten_root(cascade_aux=True)` already implements OBBT-on-aux (#208):
> capture OBBT's tightening of the lifted product/ratio aux columns and reverse-FBBT
> it back onto the originals. It is **sound** (every optimum preserved). But an A/B
> with the Stage-0 harness confirms it does **not** pay off — neutral on nvs11/nvs12,
> and a regression on nvs13 (35→37 nodes), nvs17 (43→61), and **nvs22 (optimal/103
> nodes → feasible/9.907, fails to certify)**. The perf gate would reject it. So
> `cascade_aux` stays default-off; OBBT-on-aux is **not** the win.
>
> | instance | cascade off | cascade on (#208) |
> |---|---|---|
> | nvs11 / nvs12 | 33 / 13 nodes | 33 / 13 (no change) |
> | nvs13 | 35 nodes, optimal | 37 nodes, optimal |
> | nvs17 | 43 nodes, feasible | 61 nodes, feasible |
> | nvs22 | **optimal, 6.058, 103 nodes** | **feasible, 9.907, did not certify** |
>
> **Correction (2026-06-24, after "SCIP/BARON manage this" pushback) — the
> framing above mis-diagnosed *why* BARON wins.** BARON solves gear4 in 0.18 s.
> It does **not** lift the continuous bound either — gear4's continuous bound is
> genuinely 0 (the continuous ratio can hit the target exactly), confirmed: full
> RLT + all separators + optimal cutoff still give bound 0. BARON wins by
> **branch-and-reduce**: a tight relaxation + *aggressive range reduction*
> collapses the integer box, then the tiny remainder is enumerated. The
> certificate is "no better integer point exists in the reduced box," **not** a
> lifted LP bound.
>
> The measured gap is therefore **range-reduction strength**, not bound-lifting:
> - gear4 optimum is `x0=19, x1=16, x2=49, x3=43`.
> - discopt's cutoff-OBBT collapses x0,x1 to [12,43] but leaves x2,x3 at [12,60]
>   → a ~32×32×49×49 ≈ **2.5 M** box → 5921 nodes of mostly-unfathomable spatial
>   branching.
> - It stalls there because the ratio-of-products McCormick envelope is too loose
>   for OBBT to bite further (5 OBBT rounds tighten nothing more; cutoff=50 and
>   cutoff=1.6434 give the *same* box).
>
> So Stage 4 **is** bridgeable, via the SOTA **branch-and-reduce** stack, which
> discopt has only weakly:
> 1. **Tighter ratio-of-products / bilinear relaxation** (#185 `r·q=m` envelope,
>    #201 reciprocal-quadratic, integer-aware products) so range reduction bites.
> 2. **Aggressive range reduction at every node** — integer-rounded cutoff-OBBT,
>    **probing on integer values**, and **duality/marginal-based reduction
>    (DBBT)** — to collapse the box the way BARON does.
> 3. (1) and (2) **compound**: a tighter relaxation makes reduction cut deeper,
>    which tightens the relaxation again.
>
> This corrects two earlier errors: over-generalizing from the one `cascade_aux`
> negative result to "no win," and conflating "continuous bound is 0" with
> "unsolvable fast" (BARON is fast *without* lifting that bound). The work is
> substantial and still strictly correctness-gated (every reduction must be valid
> over the relaxation polytope — a wrong reduction cuts the optimum = a false
> certificate), but it is **identifiable, SOTA-aligned work, not a dead end**.
>
> **Recommended first step (measured spike, with a kill criterion):** prototype
> integer probing + integer-rounded cutoff-OBBT to a fixpoint on gear4 and confirm
> the box collapses well below 2.5 M (kill the spike if it does not), then add the
> #185 ratio envelope and re-measure. Ship only what the perf gate shows reduces
> nodes/wall while staying 0-incorrect + differential-bound-sound.
>
> **SPIKE RESULT (2026-06-24) — kill criterion fired, and it relocated the lever.**
> Range reduction (cutoff-OBBT + integer probing/shaving to a fixpoint) on gear4
> with the *optimal* cutoff **stalls at a 2.46 M box** (5.76 M → 2.46 M, then
> fixpoint; probing matched OBBT exactly — they share the loose McCormick
> relaxation). And a tighter continuous ratio envelope would not help either:
> x0=43 is genuinely continuously feasible at the target ratio (x1=12, x2≈x3≈59.8).
> So **neither reduction nor bound-lifting is gear4's lever.**
>
> The per-node measurement reveals the real gap — **per-node speed, not node count:**
>
> | instance | path | nodes | wall | **ms/node** | split |
> |---|---|---|---|---|---|
> | gear4 | spatial / JAX | 5921 | 54.9 s | **9.28** | 40 % JAX, 59 % Python, 0 % Rust |
> | ex1263 | Rust MILP B&B | 15335 | 0.9 s | **0.059** | ~all Rust |
>
> gear4's nodes are **~157× slower** than the Rust path's. At Rust-path speed its
> 5921 nodes would take **~0.35 s ≈ BARON's 0.18 s** — i.e. **per-node speed alone
> closes the gap**, regardless of BARON's exact node count. gear4 is on the slow
> spatial/JAX path (per-node McCormick-LP rebuild + JAX eval + Python orchestration
> at ~9 ms/node); ex1263 is on the fast native path.
>
> **Corrected lever (measured): CC1/CC2 — speed up the spatial per-node path**, not
> CC3 (node count) and not bound-lifting.
>
> **ROUTING SPIKE (2026-06-24) — found the precise bottleneck, and corrected a
> magnitude error.** The per-node LP *solve* is **already** routed through the Rust
> warm-started simplex (`MccormickLPRelaxer(backend="simplex")` is the default —
> that's why `rust_time ≈ 0`: the solve is already fast). So "route the solve to
> Rust" is done and is *not* the remaining cost. A cProfile of gear4's per-node
> path shows the real bottleneck: **the McCormick relaxation is rebuilt from
> scratch every node.** `solve_at_node` calls `build_milp_relaxation(...)` per
> call — 6244 times (≈ once/node):
>
> | per-node hot spot | cumtime |
> |---|---|
> | `build_milp_relaxation` (DAG walk → rows) | 5.3 s |
> | `equilibrate_relaxation_lp` (Ruiz scaling) | 8.3 s |
> | constraint-matrix build + product decompose | ~3 s |
>
> ≈ **half the wall is rebuilding the same relaxation structure** (only the bound
> box changes node-to-node). The lever is therefore **incremental relaxation
> reuse**: build the structure once, and per node update only the bound-dependent
> McCormick envelope coefficients (reuse/cheap-refresh the equilibration). This is
> exactly the #316 pattern (stop rebuilding per call), applied to the node-LP.
> Bound-neutral (identical relaxation math → identical bound → identical search),
> so low correctness risk, gate-validated on node_count-unchanged + wall-down.
>
> **Honest magnitude (correcting the earlier "→0.35 s ≈ BARON" claim):** that
> comparison was apples-to-oranges — ex1263's 0.06 ms/node is a *pure-MILP* node
> (no McCormick relaxation at all, because #285 linearizes it); gear4 is a genuine
> ratio that **cannot** be reformulated to a pure MILP, so it will always carry a
> per-node McCormick LP. Incremental reuse is a realistic **~2× per-node win
> (gear4 ~55 s → ~25–30 s)**, not full BARON closure. It is a real, low-risk,
> measurable improvement for the whole spatial-nonconvex class — but the residual
> gap to BARON also involves tighter relaxations/reduction that compound, which
> remain harder, separate work.

CC3 multiplies CC1+CC2: gear4's 5921 nodes are *why* it pays its Python cost. But
per the entry experiment, fathoming those nodes needs a non-zero bound first — so
the work below is gated on the bound lifting off 0, and a tighter bound or a
mis-scored branch is exactly how a **false certificate** (nvs22 #277 / st_ph10
#306) is born, hence the heaviest correctness gate.

**Work items** (each behind a flag, each gated by node-count *and* the cert invariant)
1. **Pseudocost / reliability branching** on the spatial + integer columns (#309).
2. **OBBT-on-auxiliaries** (#208): rebuild McCormick envelopes from OBBT-tightened
   aux bounds and cascade back — currently discarded.
3. **Envelope tightening** for the loose fractional-power / ratio relaxations (#189,
   gear4 class).
4. **Complemented-MIR / aggregation cuts** for the integer-product family — this is
   the existing `scip-gap-closing-plan.md` Phase 1, *with its §1.5 node-reduction
   gate* (cuts must demonstrably cut nodes, not just exist).

**Exit gate**: gear4 5921 → **< 500 nodes** and wall **70 s → < 10 s**; ≥ 2× node
cut on the bilinear-integer class (ex1263a/tln4/clay0303hfsg).

**Correctness gate (strict)**: a **differential bound test** — the new relaxation's
bound at a fixed set of boxes must be ≥ the old bound *and* ≤ the true box optimum
(trusted dense solve); a bound that ever exceeds the box optimum is a false
certificate and blocks the change. Branching changes are bound-neutral — assert the
certified optimum is unchanged under a branching-rule A/B. Adversarial suite + full
panel green for 3 consecutive nightlies before default-on.

**Risk**: high (correctness-sensitive). Flag-gated, A/B'd, default-off until green.

> **Binary-multilinear MILP route follow-up (2026-07-16) — "sparse-MILP LP
> throughput ⇒ autocorr 25-25 certifies" FALSIFIED.** After #187's exact
> linearization (PR #667) routed the autocorr class to the MILP engine and #663's
> sparse CSC engine landed, the hypothesis was that node-LP throughput was the
> remaining blocker to *certifying* autocorr_bern25-25 in budget. Measured on the
> reformed 1,224-row MILP (synthetic Bernasconi n=25 dense):
>
> | lever | result |
> |---|---|
> | sparse engine, 600 s | 8,415 nodes, **dual bound frozen at 12.0** (= the parity floor: one per odd-length lag) — no visible progress toward the optimum 36 |
> | generic root cuts (cover/clique/GMI/MIR via `DISCOPT_P3_FORCE_CUT_PATH`) | bound unchanged at 12.0; root ~10× slower |
> | perfect incumbent (36) | frontier bound stays ~12 → pruning threshold barely matters for tree size |
>
> The LP relaxation sits at the parity floor because the LP can hold every
> ``y_k`` at its parity-nearest-zero value with fractional ``b = 1/2`` and
> loose Fortet ``z``; branching individual bits barely moves it until deep in
> the tree. This is the **same bound-pinned phenomenon as gear4 above**, now on
> the lifted binary-product (Boolean-quadric) polytope: certification needs
> BQP/PSD-class strengthening of the ``z``-polytope (triangle inequalities,
> PSD moment cuts à la #663's `X_ii = x_i` recognition — currently only on the
> spatial path), a scoped research effort, not an engine or throughput fix.
> **What DID pay** (shipped in the follow-up PR): incumbent seeding — the
> class-gated 1-flip local search finds the true optimum 36 in ~0.5 s, and with
> it the 30 s answer improves from `feasible 84 / bound 12` to `incumbent 36 /
> bound 12`; n=13 dense *certification* drops 3.7 s → 0.4 s (the seed collapses
> the proving phase where the bound does move).

> **Falsified (2026-07-17, issue #673 — "z-polytope (BQP/PSD) cuts certify the
> autocorr class").** The 2026-07-16 entry above conjectured that
> BQP/PSD-class strengthening of the lifted binary-product (Boolean-quadric)
> `z`-polytope would move the reformed-autocorr root dual bound off the parity
> floor. Issue #673 scoped three strengthenings "in increasing order of
> ambition": (1) Padberg triangle inequalities, (2) PSD moment cuts on
> `[1 b; bᵀ Z]` with `Z_ii = b_i` (the #663 recognition), (3) square-linkage RLT
> coupling the `y_k` epigraphs with the `z` vars. The entry experiment measured
> the reformed-autocorr root LP bound at the **full closure** of each family
> (whole family added, LP re-solved to the polytope optimum — the strongest the
> family can give), before writing any cut code:
>
> | instance | parity floor | base | +triangle (closure) | +PSD moment (Shor closure) | +square-RLT | opt |
> |---|---|---|---|---|---|---|
> | n=6 dense | 3 | 3.0 | 3.0 | 3.0 | 3.0 | 7 |
> | n=8 dense | 4 | 4.0 | 4.0 | 4.0 | 4.0 | 8 |
> | n=10 dense | 5 | 5.0 | 5.0 | 5.0 | 5.0 | 13 |
> | n=13 dense | 6 | 6.0 | 6.0 | 6.0 | 6.0 | 6 |
> | **n=25 dense** (the issue's 1,224-row instance) | **12** | **12.0** | **12.0** (all 2,300 triangles) | **12.0** | — | 36 |
>
> **All three directions leave the bound exactly at the parity floor**, including
> the concrete thing the issue pointed to (#663's `Z_ii=b_i` PSD recognition
> ported to this route — tested here as the full pairwise Shor closure). The
> triangle cuts *do* separate the LP vertex (8 violated at the n=8 optimum, max
> 0.18), but an alternate optimal face at the same objective satisfies them, so
> the closure bound does not move. **Root cause:** the sum-of-squares objective
> is relaxed square-by-square through the *exact* 2D convex hull of
> `{(y_k, y_k²)}` (the secant envelope — already the tightest possible 2D
> relaxation of each `C_k²`), and `y_k` is *affine* in `(b, z)`. Σ`t_k` reaches
> the parity floor by driving each `y_k` independently to its parity-nearest
> attainable value; every proposed strengthening constrains only the pairwise
> `(b, z)` polytope and its affine link to `y_k`, none of them the **joint**
> realization of `(C_1,…,C_K)`. That joint coupling — "the correlations cannot
> all be near-zero at once" — is a degree-≥4 property absent from the pairwise
> moment matrix (the flat degree-4 Fortet lift is *worse*, −529 vs 3.0 on n=6,
> so the secant hull is the right relaxation, not the lever). It is the
> LABS/merit-factor combinatorial lower bound, which is (a) not a Boolean-quadric
> property, so the issue's entire proposed avenue cannot deliver it, and (b)
> autocorr-class-specific (a Fourier sum-rule), which Dev-Philosophy #2 forbids
> as a single-problem solution. **No cut code shipped** — shipping a family that
> provably does not move the metric would fail the issue's own exit gate
> ("root bound moves materially above the parity floor") and Dev-Philosophy #3/#4.
> Reproduction: `discopt_benchmarks/scripts/bqp673_zpolytope_falsification.py`;
> pinned by `python/tests/test_bqp_zpolytope_falsification.py`. Re-scope: the
> lever for this class is cross-square/joint-correlation coupling, a distinct
> higher-risk research direction — not `z`-polytope cuts.

> **Falsified (2026-07-17, issue #677 — "joint-correlation / degree-4 moment
> coupling certifies the autocorr class").** #673's re-scope pointed at the only
> remaining lever: coupling the *joint* realization of `(C_1,…,C_K)` via the
> degree-4 moment (Lasserre **level-2**) relaxation over `s ∈ {±1}`. Entry
> experiment (before any engine integration, per #677's kill criterion): solve
> the **combined** relaxation — the strongest form — the level-2 moment matrix
> `M(y) ⪰ 0` (which *does* see the cross-square degree-4 couplings the pairwise
> matrix misses) **plus** the per-square parity secant cuts `t_k ≥ (u+v)y_k−uv`
> (pseudo-moments need not put `(E[C_k],E[C_k²])` in the integer hull, so the
> secant cuts genuinely add to the SDP). Solved with CLARABEL/SCS:
>
> | n | parity floor | level-2+secant | movement | opt |
> |---|---|---|---|---|
> | 6 | 3 | 5.00 | **+2.0** | 7 |
> | 8 | 4 | 4.76 | +0.76 | 8 |
> | 10 | 5 | 5.77 | +0.77 | 13 |
> | 13 | 6 | 6.00 | +0.0 (=opt) | 6 |
> | 20 | 10 | 10.001 | ~0 | — |
> | **25** (target) | **12** | **11.9999** | **~0** | 36 |
>
> The lever is **real but decays to zero by the target scale**: it moves the
> bound above the floor only for small n (n=6 +2.0, n=8/10 ≈+0.76), the absolute
> movement shrinks with n, and at n=25 the combined bound sits exactly at the
> parity floor (11.9999, optimum 36). Worse, the mechanism is **intractable
> in-solver**: the level-2 moment matrix is dense `326×326` at n=25 (15,275
> moment vars), ~2 min for a *single* root relaxation at loose accuracy — hopeless
> against the 60 s budget, before even considering per-node use. #677 direction 2
> (the LABS Fourier sum-rule) is a single `vᵀM v ≥ 0` inequality **subsumed by
> the level-1 PSD closure** #673 already found inert (12.0), so it is dead by
> domination. Pure level-2 *without* the secant cuts is actually **weaker** than
> the floor on most n (n=8 3.67<4, n=13 3.47<6) — it drops the per-square
> integrality the reformed model exploits. **No code shipped.** This settles the
> autocorr **dual-side** wall: no proposed relaxation lever (BQP/PSD `z`-polytope,
> degree-4 moment, sum-rule) moves the n=25 bound off the parity floor tractably;
> the LABS/merit-factor lower bound is genuinely hard (consistent with the weak
> LP/SDP relaxations in that literature). The shipped practical state stands —
> incumbent seeding returns the true optimum 36 in ~0.5 s; only certification is
> open, and it is open on a hard-bound, not an engine, gap. Reproduction:
> `discopt_benchmarks/scripts/joint_correlation_moment_probe.py`.

> **Falsified (2026-07-18, issue #707 — "cutoff-driven range reduction certifies
> the ex1252 class").** #707 shipped the flow-aware integer-multilinear envelope
> (`DISCOPT_INTEGER_MULTILINEAR_REFORM`), which lifts ex1252's dual bound off its
> structural 5134 floor by exact-linearizing the objective's integer-multilinear
> terms `(c+1800·x15)·x0·x3·x18`. That closes the barrier the issue *diagnosed*,
> but does not certify ex1252 — the reformed dual climbs only to ~48k (opt
> 128893.74). The natural next hypothesis was that discopt's dual lags because it
> never gets an incumbent early, so cutoff-driven OBBT/DBBT never fires; the entry
> experiment fed the **known optimum in as an objective cutoff** and ran root OBBT
> before writing any code:
>
> | box | OBBT no-cutoff | OBBT + cutoff=opt | note |
> |---|---|---|---|
> | root (all indicators free) | 0.0 | **0.0** | obj relaxes to 0 → cutoff never binds |
> | line-1 selected (x18=1) | 12658 | **12658** | identical; cutoff still slack (12658 ≪ 128893) |
> | + subdivide continuous x12 | 12658 | 12658 | branching the flows does not move it |
> | + fix integer x0=2,x3=1 (loosest node) | 12658 | 12658 | vs true ≈128893 → **~10× loose** |
>
> **The cutoff is inert at every level**: the relaxation is so loose (12658 on the
> binding node) that `obj ≤ 128893` is trivially satisfied, so it propagates
> nothing — range reduction / incumbent cutoff is **not** the lever. **Root
> cause:** the continuous cost rows `x15 = a·x6³ + b·x6²·x12 + c·x12²·x6`
> (`x6∈[0,2950]`, `x12∈[0,350]`) are relaxed term-wise, and the `w=x6²` lift secant
> alone spans `w∈[0,8.7M]` — enormously loose, feeding every downstream term. Even
> with the line selected *and* the integer flow factors fixed, the McCormick
> relaxation of the cubic gives 12658 vs a true value ~10× higher; subdividing the
> continuous flows does not tighten it. SCIP's dual reaches 128438 (0.35% gap) at
> 120 s — its cubic relaxation + cuts are ~10× tighter on exactly this block; and
> **SCIP itself does not certify ex1252 in 120 s**, so this is a SOTA-frontier
> bound gap, not an engine/throughput fix. Re-scope (issue #721): the lever is a
> **stronger relaxation of the wide-range cubic block** — auto piecewise-McCormick
> on wide monomial factors (the `x6²` secant first), edge-concave/vertex-polyhedral
> envelopes extended to cubic (non-quadratic) blocks (catalog §7's open item), and
> RLT tying the cubic equality to the bound/bilinear rows — *not* cutoff/OBBT
> orchestration, which only compounds once the relaxation is strong enough to make
> the cutoff bind. Reproduction:
> `discopt_benchmarks/scripts/ex1252_cutoff_obbt_falsification.py`.

> **Falsified + root-caused (2026-07-18, issue #723 lever 3 — "cap per-node LP
> solves; nvs05 does ~59 LP/node").** #723's first three levers are handled:
> convexity re-classification is de-duped (commit `ecff43e`), the RENS primal
> heuristic is throttled by the default-ON G2 governor (`heuristic_governor.py`,
> `EXPENSIVE_SOURCES = {"rens"}`) — **retired 2026-09-22, see #1431 and the
> retirement note at the end of this section**, and the interval-`__mul__` / JIT-recompile
> overheads are cut (`ecff43e`, `bfc9d55`). Lever 3 — "nvs05 does ~59 per-node LP
> solves; find why and *bound it*" — was the open one, and the entry experiment
> (measurement before code, Dev-Philosophy #4) **falsified the "cap it" framing**
> and relocated the cost.
>
> The per-node LP solves are **per-node OBBT** (`obbt_tighten_root` on each
> branched node's box against its McCormick relaxation): the load-bearing lever
> that lets the nvs05/welded-beam class certify at modest node counts (it pins the
> functionally-dependent continuous outputs once the integer drivers are fixed).
> Two findings (`nvs05_obbt_probe_cost_measurement.py`):
>
> 1. **The probes are productive, not wasteful — capping rounds trades bound for
>    wall.** Per-node OBBT runs up to `_PER_NODE_OBBT_ROUNDS` (3) sweeps, stopping
>    at a `sweep_tight == 0` fixpoint. On nvs05 the sweeps do **not** diminish —
>    over a representative solve (≥15 s, reaching branched nodes; the first few
>    root-adjacent nodes fixpoint faster) rounds 1/2/3 each tighten ~18 bounds/call
>    and almost every such call runs the full 3 sweeps without hitting the fixpoint
>    (the McCormick envelope keeps tightening as the box shrinks). So "the LPs are
>    far too many" is the wrong diagnosis:
>    capping rounds/probes would loosen the per-node bound → **more** B&B nodes, a
>    bound-for-wall trade, not a free cut. The bound-neutral affordability levers on
>    the probe loop are already taken (fixed-column skip at `width <= min_width`,
>    warm-start basis threaded probe→probe via `_PersistentProbeLP`, equilibrate-
>    once-per-sweep, `build_incremental=False`).
>
> 2. **The per-probe cost is degenerate simplex *pivoting*, not factorization —
>    and factorization reuse was implemented and measured NET-NEUTRAL (a second
>    falsification).** The per-probe wall is *bimodal* (nvs05, ~635 probes/12 s):
>    p50 ≈ 3.5 ms, p90 ≈ 12.7 ms, p99 ≈ 20 ms — ~66 % are cheap warm re-solves and
>    the **~29 % expensive tail (≥5 ms) is 62 % of all probe wall**. The expensive
>    probes are warm-start *rejections*: OBBT applies its tightenings mid-sweep and
>    the objective flips each probe (`min x_i` → `min x_{i+1}`), so the threaded
>    previous basis is both primal-infeasible (box shrank) and dual-infeasible
>    (objective changed) → the warm dual and warm primal are both rejected and the
>    probe does a near-cold two-phase re-solve of **~220 primal pivots** (per-call
>    `DISCOPT_PROFILE`: `FtUpdate`/`AlphaFtran`/`PriceBtran` ≈ 220 each). Note the
>    `iters` field returned by `solve_lp_warm_csc_py` reports **0** for these
>    (the cold/primal-fallback path does not surface its pivot count) — which is why
>    an earlier reading mislabeled the probes "0-pivot"; the phase counters are the
>    ground truth. The LP is tiny (m ≈ 325, n ≈ 90, **nnz ≈ 1116, 0.8 % dense**), so
>    its sparse basis factorization is only ~0.4 ms/call, equilibration ~0.003 ms,
>    and Python↔Rust marshaling negligible — none is the bottleneck; the ~220
>    degenerate pivots are.
>
>    A bit-identical **factorization-reuse** engine change was built to test the
>    "re-factorization dominates" hypothesis: a persistent `discopt._rust.ProbeLp`
>    handle + `ProbeFactorCache` that reuses a *fresh* `factorize_sparse` across
>    probes sharing the sweep matrix (mirroring `PreparedDual::reoptimize`'s
>    factorization-clone), behind `DISCOPT_OBBT_FACTOR_REUSE` (default-OFF), with
>    cargo cached-vs-stateless differential tests. It was **cert-clean** (byte-
>    identical status + `node_count` + objective bits on the certifying panel
>    ex1224/st_e29/st_e36/fac2, each in a fresh process; 0 mismatches over a 609-probe
>    in-situ A/B) but **net-neutral (~1.0×)**: reusing a ~0.4 ms factorization can
>    not move a ~220-pivot cost. Per the `DISCOPT_CUT_INHERIT` lesson (sound ≠
>    helpful — a cert-clean but neutral change stays out, measurement recorded), the
>    change was **reverted**, not shipped.
>
> **Re-scope (the real lever):** cut the warm-start *rejection* tail — reduce the
> ~29 % of probes that fall to a ~220-pivot near-cold re-solve because box-tightening
> **and** objective-flip together invalidate the threaded basis. Directions (each a
> distinct, higher-risk LP/OBBT-algorithm change needing its own entry experiment +
> byte-identical panel, and a bounded per-probe pivot budget so the tail can never
> blow up): a probe/basis strategy that keeps a warm start feasible across the two
> simultaneous changes (e.g. re-optimize box changes with the dual from a *shared*
> per-sweep basis before swapping the objective, rather than threading probe→probe);
> or a bounded phase-1 from the node's LP-optimal basis. Factorization/scaling/
> marshaling are all measured-small and are **not** the lever. `clay0303hfsg` is a
> *different* bottleneck (0 per-node OBBT probes on the same panel — FBBT/JAX-bound
> per the issue's own split), so this lever is scoped to the OBBT-probe class only.
> Reproduction: `discopt_benchmarks/scripts/nvs05_obbt_probe_cost_measurement.py`;
> pinned by `python/tests/test_perf_723_obbt_probe_cost.py`.

> **Falsified (2026-07-18, #723 lever 3 re-scope — "cut the OBBT warm-start
> rejection tail with a better warm-start strategy").** Entry experiment run
> before any implementation (kill criterion set in advance: tail probe wall must
> drop ≥ 50 %): capture every real OBBT probe from an nvs05 solve (per-sweep
> matrix, per-probe objective/box/threaded basis), replay the captured stream
> offline under each candidate strategy, and compare wall + results against the
> baseline threading. Five measurements, one shared capture
> (`nvs05_obbt_warmstart_replay.py`):
>
> 1. **Two-stage** (dual re-opt of the box change under the *previous* objective,
>    then swap objectives from that primal-feasible basis — the direction the
>    block above proposed): **1.10× slower on the tail**, oracle-gated ≤ 5 %.
>    Diagnosis via the stage split: stage 1 (box change, same objective) costs
>    ~0.85 ms — the box change was never the expensive part. The **objective flip
>    itself** is: walking from `min x_i`'s optimal vertex to `min x_j`'s costs the
>    ~220 pivots regardless of how fresh the starting basis is.
> 2. **Self-warm floor** (re-solve each probe from its *own* optimal basis):
>    p50 ~0.86 ms even on the tail, 100 % optimal — the LP is EASY from the right
>    basis, ruling out degeneracy-stall; but the right basis isn't known ahead.
> 3. **Per-objective basis memory** (warm `min/max x_j` from the basis that solved
>    the *same objective* previously): the predicted per-probe win appears
>    (tail-hit p50 7.0 → 1.3 ms) but ~1/3 of hits fail to transfer — the envelope
>    matrix is rebuilt each round at the tightened box, and the coefficient drift
>    rejects the basis → cold fallback — and those failures carry the wall.
>    Aggregate: **1.02–1.07×**.
> 4. **Hybrid upper bound** (memory + threaded fallback on rejection, i.e. the
>    best an in-engine "try basis A, else basis B" could do, +0.3 ms detection):
>    **1.34–1.36× probe wall ≈ ~8 % of nvs05 solve wall. This is the ceiling of
>    the whole warm-start-strategy family** — below the ≥ 50 % kill criterion and
>    below the bar for a correctness-critical engine change.
> 5. **Solution-based probe filtering** (Gleixner/Berthold/Müller 2017 — skip a
>    probe when a previously returned optimal point sits at the probe's bound):
>    **unsound as naively implemented** — the returned vertex is feasible only to
>    ~1e-6·scale, and on nvs05's ~1e4-scale boxes that slack fakes witnesses; the
>    replay audit found **~45 % of "filterable" probes would actually have
>    tightened** (a silent bound loosening, i.e. a correctness bug had it
>    shipped). Even optimistically it caps at ~11 % of probe wall. A rigorous
>    variant would need exactly-verified witnesses (directed-rounding feasibility
>    check) and would keep only the sound remainder of that 11 %.
>
> **Standing conclusion for #723 lever 3 (three falsifications deep):** nvs05's
> per-node OBBT LP wall (~1/3 of solve wall) is genuine simplex pivot work whose
> per-probe floor (self-warm, ~1.3 ms mean incl. marshal) is ~3× below today's
> ~4.4 ms mean, but no implementable warm-start/filter strategy tested reaches
> that floor — the family caps at ~8 % of solve wall. Closing the remaining
> BARON/SCIP gap on this class is NOT a warm-start orchestration problem; it
> would need engine-level pivot-throughput work (pricing, degenerate-walk cost)
> or a fundamentally different bounding scheme for the dependent-variable class
> — both large, separate efforts with their own entry experiments. Lever 3 is
> closed as measured-and-bounded; the issue's remaining wall-time gap on nvs05
> is attributed, not mysterious. Reproduction:
> `discopt_benchmarks/scripts/nvs05_obbt_warmstart_replay.py`.

> **Falsified (2026-07-18, issue #721 — "piecewise-McCormick auto-trigger on
> wide-range cubic/monomial blocks certifies ex1252").** #707's re-scope (record
> above) pointed at a stronger cubic-block relaxation, with #721's most localized
> direction being auto-triggered piecewise McCormick on the wide flow factors
> (`x6,x7,x8 ∈ [0,2950]`), asserting the `x6²` secant is "the weakest single link".
> The entry experiment measured the reformed-ex1252 dual bound (with #707's reform
> applied) on the *actual* per-node engine (`MccormickLPRelaxer`) at the canonical
> loosest node (LINE1 fixed, OBBT-tightened, `x0=2, x3=1`). **The bound is pinned at
> `12658.06` across every available lever:**
>
> | lever at the loosest node | dual bound |
> |---|---|
> | baseline (standard McCormick) | 12658.06 |
> | subdivide `x6` / subdivide `x12` (halves) | 12658.06 (from the #707 probe: 12658.1 both) |
> | RLT cuts / level-1 RLT | 12658.06 |
> | PSD (moment) cuts | 12658.06 |
> | superposition cuts | 12658.06 [^superposition-inert] |
> | OBBT + optimum cutoff | 12658 (the #707 record) |
>
> [^superposition-inert]: Retracted as a measurement (#1035). The `superposition`
>     switch this row toggled had been inert since the #632 cutover —
>     `build_milp_relaxation` accepted the parameter and never read it — so this
>     arm re-measured the baseline rather than a superposition-cut relaxation. The
>     *conclusion* (the bound is pinned at 12658.06) stands on the other rows; the
>     superposition lever was never actually tested. #1035 deleted the switch and
>     the unreachable cut generator with it, so the arm is not re-runnable as
>     written.
>
> Two corrections to the issue's framing fall out. **(1) `x6` is not the lever, and
> neither is any flow.** At the *root* the flows are wide but the objective relaxes
> to 0 (indicators free); at any *binding* node OBBT has already narrowed
> `x6 → [1823,2950]` and `x12 → [116.7,175]`, so partitioning those narrow ranges is
> inert. "Wide-range" and "binding" never coincide, so direction #1 (piecewise on
> wide monomial factors) cannot bite on the real path. (A transient +27% signal from
> partitioning `x12` on the *AMP MILP* engine — `build_milp_relaxation`, SOS2
> partition binaries — proved to be a node-definition artifact: it appears only at a
> *looser* box where the MILP is free to re-choose the active line, and vanishes on
> the canonical box, where the AMP build is infeasible. It is not a cubic-block
> tightening.) **(2) The wall is the objective coupling, not the cubic rows.** The
> bound equals the objective's constant term `6329.03·x0·x3·x18 = 6329.03·2 =
> 12658.06` *exactly*, yet the relaxed `x15 = 12.44 ≠ 0`: the reformed
> `x15·(x0·x3·x18)` aux relaxes to its lower bound, so the `1800·x15` cost
> contributes 0 to the bound regardless of `x15`. The cubic cost rows #721 targets
> only *define* `x15`; tightening them cannot lift the bound while `x15`'s coupling
> into the objective is itself loose in-relaxation. No wide-range-monomial partition
> trigger shipped — it would be inert on the real path (and, keyed on range width,
> would select `x6`, the *most* inert flow), per the `DISCOPT_CUT_INHERIT` lesson
> (sound ≠ helpful). The real lever is the **objective coupling**, addressed next.
> Reproduction: `discopt_benchmarks/scripts/ex1252_piecewise_lever_probe.py`; pinned
> by `python/tests/test_ex1252_piecewise_lever.py`.

> **Implemented, default-OFF (2026-07-18, issue #721 — objective-coupling RLT,
> `DISCOPT_MULTILINEAR_COUPLING_RLT`).** Following the record above (the wall is the
> `x15·(x0·x3·x18)` coupling, not the cubic rows), the entry experiment measured
> `min x15` over the reformed loosest-node relaxation = **12.44** — the cubic/flow
> rows *do* force `x15` up; the bound sits at the objective constant `12658.06` only
> because the reformed `v_k = z_k·x15` big-M products decouple (with the reform's own
> expansion bits fractional in the LP, every `v_k` relaxes to 0). Since the objective
> is `12658.06 + 3600·x15` at the node, a valid coupling link makes `12658.06 +
> 3600·12.44 = 57435` a **sound** bound the current relaxation simply leaves on the
> table. The fix is RLT (issue direction #3): multiply each integer factor's exact
> bit-linking equality (`x_i = lo + Σ2^k e_k`) and each AND hull (`z ≤ b`,
> `z ≥ Σb−(n−1)`) by the non-negative continuous factor, tying `Σ2^k(e_k·c)` to
> `x_i·c` and `v = z·c` to the per-bit products. Both levels are needed — the AND-hull
> RLT alone does nothing (the leak is one level down, in the fractional expansion
> bits); adding the bit-linking RLT (where `x_i·c` is McCormick-exact once `x_i` is
> fixed) lifts the loosest-node bound to **57434.96**, matching the entry-experiment
> prediction to the penny. Sound throughout (RLT rows are products of valid
> identities/inequalities — never cut a feasible point; verified `bound ≤ opt` on
> every run). **Kept default-OFF, not graduated:** the flag-OFF path is
> byte-identical to #707 (same 90-column model, same 12658.06). The deterministic
> node-budget A/B settles net effect (equal node count removes the wall-clock
> nondeterminism that made the time-limited global dual erratic):
>
> | ex1252, ~400 B&B nodes | global dual | incumbent |
> |---|---|---|
> | flag OFF | 16071 | 143555 |
> | flag ON | 16304 (+1.4%) | **134471** (closer to opt 128894) |
>
> So the large *node-level* lift (4.5× at a line-selected node) translates to only
> **+1.4% on the global dual** — because the global dual is set by the *shallow*
> indicator nodes near the root (objective still relaxes to ~0 there), not the deep
> line-selected nodes the coupling RLT tightens. It does improve the *primal* side
> (a better incumbent). **ex1252 stays a hard bound gap** — this is a SOTA-frontier
> instance (SCIP does not certify it in 120 s either), and the coupling RLT does not
> lift the *global* dual materially above the #707 ~48k plateau within a practical
> budget. Net-positivity for graduation would need **deep-node gating** — apply the
> RLT only once the integer factors are fixed by branching (a per-node cut, not an
> upfront model transform), so shallow nodes don't pay for rows that cannot bite
> there — plus the CLAUDE.md §5 corpus differential panel. The lever is sound and a
> foundation; graduation is future work. `python/tests/test_ex1252_coupling_rlt.py`
> pins soundness + the node-level lift + the byte-identical OFF path.
> **Follow-up (same day):** the compounding probe
> (`discopt_benchmarks/scripts/ex1252_compounding_probe.py`) confirms the RLT
> *unlocks* the previously-falsified levers — `x6` subdivision now lifts a child
> bound 57435→62071 and OBBT pins `x12` exactly / caps `x15` at 30.89 within
> seconds (both provably inert pre-RLT) — and exposes an engine fragility
> (0.0/`numerical` fallback bounds on narrow boxes). Full anatomy + staged
> certification plan: `docs/dev/ex1252-certification-plan.md`.

> **Shipped + one falsification (2026-07-18, issue #741 — SGO constrained node
> tightening; certifies the ≥4-var signomial class).** The #736 blocker (bound
> −3e5-class vs opt on ex7_2_3 / ex3_1_2 while the incumbent is found) was
> reproduced on faithful reconstructions of the two probes (the container had no
> corpus access; ex3_1_2 ≡ Himmelblau/g04, ex7_2_3 ≡ HS106/g10 — coefficients
> from the literature, oracle values matching the issue table). Root-caused into
> THREE stacked losses, each measured at the root before its fix: (1) the
> single-supporting-hyperplane certification of the Lagrangian is arbitrarily
> loose when SLSQP stalls (ex3_1_2 root: relaxed opt −31499, corner certificate
> **−122428**, plain interval floor −32217 — the certificate, not the
> relaxation, was the binding loss); (2) child bounds were not monotone (a
> failed child solve reported −1.1e10 *below* its parent); (3) the DC secants
> over wide boxes need range reduction the tree wasn't doing (ex7_2_3 root
> relaxed opt 2100 vs opt 7049). Shipped, all certified-sound and inside the
> already-flagged `DISCOPT_SGO` path (issue #741, lever 1): iterated log-domain
> OBBT with the incumbent objective cut, every coordinate bound proven by the
> same Lagrangian-corner mechanism (never the subsolver's word) and backed off
> by a margin; a rigorous interval floor on the objective AND on the fitted
> Lagrangian; monotone parent-bound inheritance; certified infeasibility/cut
> pruning (empty-box ⇒ `status="infeasible"` + `gap_certified=True`);
> secant-gap-guided branching at the relaxation point; frozen-pack evaluation
> (the secant part is affine on a fixed box — precompute per node; ~13×
> node-rate). Measured: 4-var wide-box class instance **certifies** (1e-2 in
> 562 nodes / ~31 s, 1e-4 in ~1.9k nodes) where the pre-#741 path sits at
> **−327 vs opt 10.90** at the same node budget; ex3_1_2 tree bound
> −1.1e10 → **−30701** (opt −30665.5, rel gap 1.2e-3 @ 900 s); ex7_2_3 finds
> the optimal incumbent (was: none) and bound −3e5 → **+3233** (opt 7049) —
> converging but not certified at 1e-4 in-budget; certification of the 8-var
> 100×-range class needs LP-strength relaxation throughput (future work).
> **Falsified in passing (lever 3, "tighter Pminus"):** certifying tighter
> secant *argument* ranges (per-negative-monomial ξ-OBBT via the same
> `_cert_min_linear` machinery, incumbent cut included) returns ranges WIDER
> than box-implied on essentially every row of both probes (e.g. ex7_2_3 box
> ξ∈[9.21,16.12] → "cert" [7.91,17.35]; the single exception tightens one
> ex3_1_2 row by 0.06 log-units — noise) — the Lagrangian corner certificate
> is too weak in non-coordinate directions, so ξ-OBBT through this machinery
> is a dead end;
> a tighter Pminus needs either a certified LP dual or piecewise secants with
> branching on the argument, each its own entry experiment. Differential-bound
> + feasible-point-sampling + infeasibility-certificate regression tests:
> `python/tests/test_signomial_global.py` (§6 block). `DISCOPT_SGO` remains
> default-OFF — graduation (issue Task 3) needs the corpus panel.

> **Shipped (2026-07-18, issue #741 Task 2 — integer signomial MINLPs; admits
> the `cvxnonsep_nsig*` family).** Entry experiment on the in-repo
> `cvxnonsep_nsig30` (the corpus `.nl` is present; 15 continuous + 15 integer
> vars, one mixed-sign signomial row) found the constraint is
> `1 − 0.2·exp(a·u) ≤ 0` — a *single* negative monomial — so it is EXACTLY
> convex-representable: dividing by the positive `0.2·exp(a·u)` gives the
> log-linear halfspace `a·u ≥ log 5` (identical feasible set). A direct convex
> solve of the reformulated continuous relaxation returns **130.479973** =
> exactly the issue's stated continuous relaxation value, confirming the exact
> transform (Task 1 lever 2 / Lundell–Westerlund single-sign power transform) is
> the "tighter continuous relaxation prerequisite" Task 2 names — the DC secant
> of that same row bounds only ~55.9 at 30-dim. Shipped both pieces, all
> certified-sound and default-OFF behind `DISCOPT_SGO`: (1) `_exact_convex_pack`
> replaces every single-negative-monomial row with its exact convex posynomial
> form (its node relaxation is then exact, not a secant), keeping the untransformed
> body for genuine feasibility verification; (2) integer branching wrapping the
> continuous node relaxation — integer bound rounding (empty enclosed-integer
> range ⇒ certified integer-infeasible prune), most-fractional branch with an
> integer-domain-split fallback, and integer-feasible incumbent recovery (fix
> each integer to an enclosed integer, solve the continuous remainder, verify
> every true constraint). The node relaxation relaxes integers to the continuous
> box, so every bound is a valid lower bound on the integer optimum; a fully
> pruned tree returns a rigorous `status="infeasible"` certificate. Measured:
> small integer MINLPs and box-only integer programs certify to their
> brute-force optima in ≤6 nodes; `cvxnonsep_nsig30` is admitted and its
> integer-feasible incumbent reaches the exact oracle **130.62871264** (bound
> climbs to ~101 at ~140 nodes / 150 s — sound, converging; full certification of
> the 30-var box is the same wide-box corner-certification frontier as ex7_2_3,
> not in-budget). The exact transform additionally collapses the Task-1 4-var
> probe to a **root** certification (0 branch nodes). Classifier abstains on
> binary / 0-lb variables (the log lift needs `x > 0`). Regression tests (§8
> block, `python/tests/test_signomial_global.py`): exact-transform feasible-set
> equivalence + convexity, integer-MINLP certification vs brute force, integer
> node bound ≤ every integer-feasible point, certified integer infeasibility,
> box-only integer, flag-gated `Model.solve()`, and a slow `nsig30` admission
> probe. Reproduction: `discopt_benchmarks/scripts/sgo_741_tightening_probe.py
> nsig`. `DISCOPT_SGO` stays default-OFF (Task 3 graduation still pending the
> corpus panel).

## 7. Sequencing & rationale (revised by the measurement)

```
Stage 0 (gate) ─► Stage 1 (kill recompilation — the dominant measured cost)
                      │
                      ├─► Stage 2 (Python per-node tax)
                      ├─► Stage 3 (incumbent-first; a CC1 symptom at the root)
                      └─► Stage 4 (node count; multiplies CC1+CC2, strictest gate)
```

- **Stage 1 (evaluator caching) ships first because it is validated, safe, and
  search-neutral — but it is *not* the main lever.** The entry experiment showed
  the dominant cost is CC2/CC3 (per-node work × node count); Stage 1 buys a
  measured ~22 % on gear4 with near-zero risk while the harder node-count work
  proceeds. (Two earlier drafts called recompilation "the main event"; the
  validation patch disproved that — `jax_time` barely moved.)
- **The largest lever is Stage 4 (node count)** — gear4's 5921 nodes are why it
  pays CC2 5921 times. That is also the strictest correctness gate, so it comes
  after the cheap, safe wins (1–3) harden the cutoff and the panel.
- **Stage 0 still first** — every claim above is only believable against the
  baseline harness and the bound-neutral / certificate gates.
- **2 and 3 are independent** of 1's internals and can proceed in parallel once the
  panel exists; both are bound-neutral / low-risk.
- **Stage 4** last among the substantive stages: biggest lever, strictest gate, and
  it benefits from cheaper nodes (1+2) and a tight early cutoff (3).

## 8. What I am NOT claiming

- The panel is **4 instances** (plus the Stage-0 set). The CC1/CC2 findings are
  strong for the **spatial-relaxation path** (gear4/ex1252/kall). The nvs*
  integer-product family (scip-gap doc) is LP/cut-bound and is **out of this
  cost model's scope** — do not assume Stage 1 helps it without measuring.
- The **targets** (gear4 < 500 nodes, ex1252 jax ≤ 5 s) are goals, not proven
  reachable. Each is a falsifiable exit gate; if a stage's entry experiment kills
  its hypothesis (e.g. the recompiles turn out shape-invariant), the stage pivots,
  documented, rather than pushing a fix that doesn't move the metric.
- This is the lesson of the week: **no fix ships on a hypothesis.** Every stage
  above names the experiment that must confirm its premise *before* code, and the
  metric + correctness gate that must move *after* it.

> **Falsified (2026-07-10, task #94 — A-UNBOUNDED, F9):** "Finitizing the unbounded
> continuous vars on the nvs05/tanksize/casctanks certification-stall class is the
> lever." FBBT already finitizes 100 % of them (nvs05 4/4, tanksize 26/26,
> casctanks 296/296 — the constraints imply a bounded region), and the solver's root
> OBBT already applies equivalent bounds, so FBBT-preconditioning closes **0**
> additional gap end-to-end. nvs05's objective contains no unbounded var (root bound
> 0.674 is a loose interval enclosure of `x0²·x1`; final 1.3521 is the F8 taint floor).
> `DISCOPT_ROOT_FIXPOINT`+`DISCOPT_NODE_REDUCE` are inert (both gate on the McCormick-LP
> relaxer this class routes away from). This is a **Lever-A (relaxation-strength)**
> class, not bound-inference — consistent with DECOMP-1. Full record + reproduction:
> `docs/dev/a-unbounded-entry-2026-07-10.md`; ledgered as F9 in
> `gap-closing-execution-plan.md` §6.

> **Falsified (2026-07-11, task #98 — P1-A2, F13):** "The MINLPLib ex6_2 Gibbs/log-sum
> objective is a sum of convex atoms (whole objective convex), so joint outer-approximation
> cuts of the full objective collapse the ~300× root gap left by summing per-atom tangents."
> The premise is false: the objective is **nonconvex** — its Wilson activity terms
> `−x_i·log(a·x+b·y+…)` (the 24 `neg(...)` nodes in ex6_2_5) are nonconvex at 100% of box
> points, and the whole objective has a negative Hessian eigenvalue at 78%/92%/99.5% of box
> points (ex6_2_5/9/10). Joint-OA is therefore **unsound** (a gradient cut of a nonconvex
> function is not a valid underestimator), and the sound joint alternative (αBB over the whole
> objective) is ~1e40–1e52× **worse** — the `x·log(x)`/`log(x)` `~1/x` Hessian singularity at
> the box edge drives rigorous α to ~1e40. Per-atom relaxation is used *because* it is the only
> tractable sound handling of this singular structure. Residual looseness is 100% in the
> objective (constraints are linear mass-balances), but the lever is a tighter **per-atom**
> `x·log(affine)` envelope, not a joint cut — Lever A on that composite. No code shipped.
> Record + reproduction: `docs/dev/p1a2-gibbs-log-sum-oa-entry-2026-07-11.md`; ledgered as
> F13 in `gap-closing-execution-plan.md` §6.

## 9. Engine layer — density-aware LU route (#557): the nvs21 certificate loss

> **Entry experiment (2026-07-10, task #77) — the conditioning-gate hypothesis is
> falsified; the mechanism is the LP failure rate, and the fix is
> failure-triggered (task #85).**
>
> Context: the `DISCOPT_LU_DENSITY_ROUTE` route (routes m∈(16,256] sparse
> McCormick bases to feral's sparse LU; #573) failed its graduation gate on one
> instance: **nvs21** goes `optimal` → `feasible` with the route ON — same
> correct incumbent (−5.68478…), but the final dual bound sticks at
> **−15 901 749** (vs −5.68522 OFF). Hypothesis under test: the offending bases
> are ill-conditioned, so a factorization-time condition estimate can divert
> them to the dense LU.
>
> Instrumented every sparse factorization (feral `condition_estimate_1`
> Hager–Higham κ₁ + `growth()`, incl. mid-solve refactorizations) and attributed
> them to their LP solve's outcome:
>
> | population (route ON) | n(fact) | κ₁ p50 | p90 | p99 | max |
> |---|---|---|---|---|---|
> | nvs21, factorizations in FAILING LP solves (`Numerical`/`IterLimit`) | 59 | **1.6e1** | 1.5e9 | 7.6e18 | 7.6e18 |
> | nvs21, factorizations in OPTIMAL LP solves | 391 | 2.1e5 | 3.1e7 | 2.4e9 | 1.0e10 |
> | st_e36 (certifies optimal), OPTIMAL solves | 832 | 2.8e6 | **7.9e10** | 3.3e12 | **3.2e13** |
> | nvs06 (certifies optimal), OPTIMAL solves | 72 | 5.0e8 | 7.5e12 | — | **1.2e16** |
>
> 1. **The populations are inverted, not merely overlapping**: most failing
>    solves factorize *beautifully conditioned* bases (κ₁ p50 = 16), while
>    healthy instances routinely succeed at κ₁ 10¹⁰–10¹⁶. No threshold — let
>    alone one with the required ≥2-orders margin — separates them. A gate tight
>    enough to catch nvs21's failures diverts essentially everything (killing
>    the st_e36-class win); a gate loose enough to spare the healthy population
>    catches 2 of 39 failures. `growth()` is 1.0 uniformly — zero signal.
>    **Conditioning-gate: KILLED.** The failures develop during the *iteration*
>    (a κ₁=8 basis factorizes cleanly, then the solve breaks), invisible at
>    factorization time.
> 2. **The −1.6e7 values are not corrupted LP optima.** They appear in the
>    route-OFF run too — they are legitimately loose early lifted-McCormick
>    relaxation bounds. The pathology is that the node carrying one never gets
>    closed.
> 3. **The real ON-vs-OFF delta is the LP failure rate**: `Numerical`/`IterLimit`
>    exits 39 ON vs 12 OFF (3.25×). A node whose LP fails is abandoned with its
>    inherited loose bound → final bound stuck → certificate lost. Sound (the
>    bound stays valid) but uncertified.
>
> **Consequence (task #85):** the fix is **failure-triggered, not predictive** —
> when a solve fails with the route ON, re-solve that LP once, cold, with the
> route suppressed (the robust dense-preferring path). It uses the failure
> signal the solve already reports, needs no tunable threshold, and is sound by
> construction (only ever replaces a *failure*; never accepts or blends a
> suspect fast-path result; cold because the failed run's warm state is exactly
> what is in doubt). Validated: nvs21 ON → `optimal`, bound −5.68522, 30
> retries / 27 rescues; st_e36 win preserved at 1.65× (24.8 s → 15.0 s);
> panel: 10/10 `optimal→optimal`, node counts identical, incorrect_count 0.
> Implemented in `lp/simplex/primal.rs` (`dense_retry`), counters
> `LpDenseRetries`/`LpDenseRetryRescues`, still behind
> `DISCOPT_LU_DENSITY_ROUTE` (default OFF).
## 10. Relaxation layer — sparse-bilinear RLT auto-gate (#727): the medium-pooling root-bound gap

> **Entry experiment (2026-07-18) — confirmed the framing; the fix is a
> structure-aware auto-gate, behind a flag (`DISCOPT_RLT_SPARSE_AUTO`, default
> OFF), pending the corpus graduation panel.**
>
> Context: issue #727 (SOTA wall-time gap on 70 medium MINLPs) attributes the
> pooling / bilinear-flow-network cluster (haverly, pooling_bental5stp,
> genpooling_lee2, gasprod_sarawak01, wastewater0*m*) to a **weak McCormick root
> bound**. The full MINLPLib snapshot is not in-repo, so the entry experiment uses
> a controlled proxy: `k` independent Haverly-I pooling blocks in one model (the
> canonical pooling nonconvexity and weak McCormick bound, with a *known* optimum
> `400·k` and `6·k` continuous vars / `4·k` bilinear terms — sparse: products grow
> linearly with variables).
>
> **Hypothesis:** RLT (build-time level-1 + per-node cut separation) closes the
> pooling root bound in seconds, but the default RLT auto policy gates on a raw
> *variable count* (`_AUTO_RLT_LEVEL1_MAX_VARS = 50`, `_AUTO_CUTS_MAX_VARS = 40`),
> which excludes medium pooling instances even though their RLT relaxation is small
> and root-closing. The variable count is a poor cost proxy.
>
> **Measurement (TL=30 s, warm; `rlt` control vs the k-block proxy):**
>
> | k | vars | default (`auto`) | `rlt=on` |
> |---|---|---|---|
> | 8 | 48 | **feasible**, bound 7022 (opt 3200), 533 nodes, TL | **optimal**, root, 1 node, 1.5 s |
> | 12 | 72 | **feasible**, bound 13650 (opt 4800), 591 nodes, TL | **optimal**, root, 1 node, 2.8 s |
> | 16 | 96 | feasible, bound 18787 | feasible, bound 8950 (RLT helps; TL-bound) |
>
> Isolating the levers: at k=8 (48 vars) the decisive combination is **build-time
> level-1 RLT** (which includes the Phase-2 quadratic-constraint RLT that multiplies
> the bilinear pool-quality equality by bound factors, and lifts the product
> columns) *plus* per-node RLT-cut separation; per-node separation alone (multiplying
> only *linear* constraints) does not close k=12. Both levers are gated by the raw
> caps, so medium pooling falls back to the loose McCormick bound and times out —
> exactly the #727 symptom.
>
> **Why the raw cap is the wrong proxy (the discriminator):** RLT cost is driven by
> the number of lifted product columns/rows, not the variable count. Measured
> `nbil/nv`:
>
> | model | nbil/nv | density `nbil/(n·(n−1)/2)` | RLT relaxation (cols / ub rows) |
> |---|---|---|---|
> | k-block pooling (sparse) | ≈ 0.67 (constant) | → 0 as n grows | k=24, n=144: 472 / 1786 (trivially solvable) |
> | dense box-QP | ≈ n/2 (grows) | 1.00 | grows ~n² |
>
> A sparse-bilinear pooling network keeps a small RLT relaxation past the raw cap;
> a dense QCQP grows its products quadratically and is correctly excluded. The
> variable-count cap (motivated by the dense casctanks blow-up, 500 vars → 359 s/node)
> conflates the two.
>
> **Fix:** `SolverTuning.rlt_sparse_auto` (`DISCOPT_RLT_SPARSE_AUTO`, default OFF)
> widens the build-time-level-1 and per-node-cut auto-gates to additionally admit a
> model whose *product-term count* ≤ `rlt_sparse_max_terms` (300; the lifted-column
> budget — sparse bilinear vs dense QCQP) **and** whose variable count ≤
> `rlt_sparse_max_vars` (200; a ceiling on the enlarged per-node re-solve cost).
> `solver._rlt_sparse_admit` implements the gate; flag OFF ⇒ byte-identical dispatch.
>
> **Follow-up measurement (2026-07-18) — structure alone is NOT sufficient; the
> productivity gate.** Surveyed the in-repo instances for an independent
> sparse-bilinear family to validate the class-level fix. Found the heat-exchanger
> network-synthesis family (`heatexch_gen{1,2,3}`: nonconvex, sparse bilinear —
> gen1 32 bilin / 112 vars, gen2 40 / 148) — *and RLT is net-**negative** there*:
>
> | instance | default | structure-only gate ON |
> |---|---|---|
> | heatexch_gen1 | bound 41621 (31 nodes) | **looser** 38183 (3 nodes) |
> | heatexch_gen2 | incumbent 824551 (feasible) | **incumbent lost** (`obj=None`) |
>
> Root-bound probe (single-node LP, RLT off vs on) explains it — the relative root
> gain `|b_rlt − b_noRLT| / (|b_noRLT| + 1)` splits the two families by **ten orders
> of magnitude**:
>
> | model | root LB no-RLT | root LB +RLT | relative root gain |
> |---|---|---|---|
> | pooling (kpool12) | −15000 | **−4800** (= optimum) | **0.68** |
> | heatexch_gen1 | 38183.53174599 | 38183.53174550 | 1.3e-11 |
> | heatexch_gen2 | 543496.0185139 | 543496.0185124 | 2.6e-12 |
>
> RLT helps *iff it closes / near-closes the root* (pooling: paid once, tree
> collapses); when the root stays open (heatexch) the heavier node LP only starves
> branching. This is the `DISCOPT_CUT_INHERIT` lesson again (sound ≠ helpful).
>
> **Refinement:** `rlt_sparse_root_probe` (`DISCOPT_RLT_SPARSE_ROOT_PROBE`, default ON
> when the widening is on) adds a **productivity** condition on top of structure — a
> bounded root probe (`solver._rlt_root_gain`, memoized once per solve) must show a
> relative root gain ≥ `rlt_sparse_min_root_gain` (`DISCOPT_RLT_SPARSE_MIN_ROOT_GAIN`,
> default 1e-2). Pooling (0.68) engages; heatexch (~1e-11) declines and falls back to
> the exact default path — no regression. On any probe failure the widening is
> declined (never regress). Verified: kpool8/12 still certify at the root; heatexch
> gen1/gen2 match their default runs bit-for-bit in behavior.
>
> **Soundness:** RLT is valid regardless of engagement (a constraint×bound-factor
> product is non-negative at every feasible point), so this only ever trades
> relaxation size for bound tightness — `incorrect_count` cannot change, and the
> downstream soundness guards (C-43 pool retry, the per-node unboundedness cross-check,
> the `gap_certified` guard) are untouched. Verified: flag ON, k=8/12 certify at the
> root at the true optimum with a valid dual bound; flag OFF, the smoke suite (664)
> and the k-block proxy are unchanged.
>
> **Kill criterion / graduation:** bound-changing (CLAUDE.md §5), so it stays
> default-OFF until the owner's corpus-wide differential panel passes **both** bars
> (cert-clean: `incorrect_count = 0`, no bound above its reference optimum, no
> certification regression; and net-positive on the pooling/bilinear cluster without
> a regression on the dense-QCQP class the raw cap was protecting). The flag is
> *killed* if the panel shows the widened gate is net-negative on any covered class
> (the `DISCOPT_CUT_INHERIT` lesson: sound ≠ helpful).
> Regression-pinned by `python/tests/test_rlt_sparse_auto.py`.

## Appendix B — per-solve fixed startup floor (OVERHEAD-1, task #83; 2026-07-10, `JAX_PLATFORMS=cpu`, x64)

Decomposition of a fresh-process trivial solve (5× stable, ex1222/st_test1/gbd/alan/nvs01;
timer convention of the global50 harness: starts **after** `import discopt`, so the
measured window is `from_nl` + `solve()` and everything `solve()` lazily imports):

| component | ms | in measured window? | class it hits |
|---|---|---|---|
| python+site+numpy+`import discopt` | ~110–130 | **no** (excluded by harness) | all |
| `.nl` parse (`from_nl`) | 1–4 | yes | all |
| `import jax` + devices + first tiny jit | ~240–300 | yes | nonlinear-relaxation class only — MILP/MIQP solves never import jax (measured) |
| `import sympy` via `cut_recognizer` (solver.py structure-cut presolve) | ~100–120 | yes | **was: every solve**; now only models with a nonlinear `==` row (fixed this task) |
| `import pounce` → `scipy.optimize` | ~125–150 | yes | every solve that reaches an NLP/QP relaxation or heuristic (incl. the MIQP node path `_pounce_qp_relaxation_nodes`) |
| first-solve JAX trace/compile beyond imports | ~75 | yes | nonlinear class |
| recurring engine work (trivial instance) | ~150 | yes | all (not floor) |

Per-class in-window floor before the fix: MILP/MIQP ≈ 0.28–0.34 s (sympy 35–40%,
pounce ~40%), nonlinear ≈ 0.55–0.65 s (jax ~40–45%, pounce ~25%, sympy ~18%).

**Shipped (this task):** lazy SymPy in `cut_recognizer` behind its own sympy-free
`has_square_difference_candidate` pre-check (the `symbolic/` package's lazy-SymPy
invariant already mandated this). MILP/MIQP-class wall: st_test1 0.30→0.19 s,
gbd 0.27→0.16 s, alan 0.34→0.23 s; ex1222 (no nonlinear `==` rows) 0.82→0.70 s.
Verified **exactly bound-neutral** by a full differential over the 41-instance
cert panel (pre-fix vs post-fix code, same machine, back-to-back): node_count,
objective, and status bitwise-identical on all 41. (The committed
`cert-baseline.jsonl` is stale vs current `main` on nvs02/nvs11/nvs12 —
pre-existing at the branch base, confirmed by identical node counts with the
fix reverted.)

Easy-class panel (BARON-optimal-in-<1 s per the 2026-06-18 record → 30 local
instances; TL=60, two back-to-back A/B interleaved runs each, loaded machine —
load avg ~5–8 from sibling agents, identical conditions for A and B):

| pass | median wall | p25 wall | geomean vs recorded BARON |
|---|---|---|---|
| before run 1 | 0.709 s | 0.273 s | 13.42× |
| before run 2 | 0.770 s | 0.271 s | 13.75× |
| after run 1 | 0.600 s | 0.163 s | 10.32× |
| after run 2 | 0.570 s | 0.175 s | 10.42× |

(−20% median, −37% p25, −23% geomean; every MIQP-class instance −32…−40%.)

**Killed by the ≥20%-of-floor criterion (do not relitigate without new data):**
- *Persistent JAX compilation cache* (`jax_compilation_cache_dir`): the cacheable
  XLA-compile share of the floor is inside the ~75 ms trace+compile residue
  (≈12% of the nonlinear-class floor; tracing, which dominates it, is not cached).
- *Lazy-import surgery on `import discopt`* (scipy.sparse via `discopt.decomposition`
  ≈63 ms): outside the harness window and ≈9% of the total user-facing floor.
- *Deferring JAX init*: already the case — jax is imported only when a nonlinear
  relaxation path runs; pure MILP/MIQP solves never touch it (measured).
- *No-JAX fast path for linear/quadratic*: already exists (same measurement).

**Out of repo (recorded, not actionable here):** (a) `import jax` ~240–300 ms is the
single biggest remaining floor item on the nonlinear class — it is upstream cost
(plugin discovery via `importlib.metadata` over the venv is a large slice);
(b) `import pounce` spends ~90% of its ~140 ms importing `scipy.optimize` inside
`pounce/_minimize.py` — a pounce-repo fix (defer scipy.optimize there) would cut
~40% of the MILP/MIQP-class floor for every consumer.

## Appendix — raw measurement pass (2026-06-24, `JAX_PLATFORMS=cpu`, x64)

Built-in split (first pass):

| inst | status | wall | nodes | jax_t | rust_t | py_t | nodes/s |
|---|---|---|---|---|---|---|---|
| gear4 | optimal | 70.7 | 5921 | 22.81 | 0.01 | 47.68 | 83.7 |
| ex1252 | time_limit | 72.5 | 7 | 54.18 | 0.00 | 18.23 | 0.10 |
| kall_congruentcircles_c72 | feasible | 15.3 | 5 | 12.22 | 0.00 | 3.07 | 0.33 |
| rsyn0810m | feasible | 10.9 | 127 | 2.07 | 0.02 | 8.80 | 11.7 |

Compile-vs-eval (jax_time scaling):

| inst | tl | nodes | jax_t | jax/node | reading |
|---|---|---|---|---|---|
| ex1252 | 15/30/60 | 3/3/7 | 11.8/26.5/53.4 | 3.9/8.8/7.6 | jax grows at constant nodes ⇒ not eval |
| gear4 | 15/40/90 | 1381/3463/5921 | 4.3/12.7/22.9 | 0.003/0.004/0.004 | jax/node constant ⇒ scales with nodes |

XLA compile counts (20 s budget):

| inst | nodes | jax_t | XLA compiles | s/compile | reading |
|---|---|---|---|---|---|
| ex1252 | 3 | 15.1 | **14** | 1.078 | few, expensive compiles ≈ whole solve |
| gear4 | 1373 | 4.7 | **810** | 0.006 | many cheap recompiles ≈ whole jax_time; ~0.6/node |

Stage-1 entry experiment (the recompiles are identical-shape ⇒ re-creation, not
shape variance):

| inst | distinct compile signatures | example | evaluator constructions (top site) |
|---|---|---|---|
| gear4 | 6 (of 412 caught) | `concat_constraints` float64[6] ×164 | **110/111 from `primal_heuristics.py:1045 diving`**; 1 from cached `_make_evaluator` |
| ex1252 | 5 (of ~14) | `concat_constraints` float64[45] ×2 | **1** (cached) — recompiles come from the relaxation/`_tighten_node_bounds`, not evaluator rebuilds ⇒ CC5 |

Stage-1 validation patch (route `diving` through a per-model evaluator cache):

| metric | gear4 baseline | gear4 cached | Δ |
|---|---|---|---|
| wall | 70.7 s | **55.0 s** | **−22 %** |
| python_time | 47.7 s | **32.5 s** | **−15.2 s (the entire win)** |
| jax_time | 22.8 s | 22.2 s | ≈0 (compilation was *not* the cost) |
| node_count | 5921 | 5921 | unchanged (bound-neutral) |
| objective | 1.6434285 | 1.643428 | identical (sound) |

## 10. hda root throughput (#671 follow-up): where the root time actually goes

> **Diagnosis + one falsification (2026-07-18).** After #671 gave hda a sound,
> tight *root dual bound* (≈ −6.47e4), the natural next question was closing its
> optimality gap to opt −5964.53. Measurement shows the blocker is **not**
> relaxation strength — it is **root throughput**: hda explores **3 B&B nodes**
> and the root node consumes the *entire* budget (`root_time` ≈ wall at every
> `time_limit`), so the tree never branches and no primal incumbent is found
> (`objective=None`, gap undefined). A tighter relaxation is moot while the tree
> cannot move.
>
> Clean attribution (no cProfile overhead), `time_limit=40`, flag OFF:
> **wall 42.2 s, jax 6.9 s, python 35.3 s, rust 0.0 s**, nodes 3. The `python`
> bucket is dominated by *synchronous Rust-extension calls* (counted as Python):
>
> | cost centre | ~seconds | nature |
> |---|---|---|
> | Rust presolve (`run_root_presolve` → `PyModelRepr.presolve`) | ~10 | one-time |
> | McCormick LP/MILP solves (`solve_lp_warm_csc_py` ~2.8 s each ×4, `solve_milp_csc_py`) | ~13 | ill-conditioned relaxation (the #671 hard LP) |
> | FBBT (`reduce/fbbt`) | 5.1 | per fixpoint round |
> | JAX XLA compile of the relaxation/Jacobian evaluator | ~7 | one-time per solve |
> | relaxation build + convexity boxes (`build_uniform_relaxation`, `_build_convexity_box`/`eigvalsh`) | ~7 | — |
>
> `separate/*` cut timers are all **0.000** — the root never reaches cut
> separation. There is **no single wasteful Python hotspot**; the time is genuine
> presolve + slow LP solves on the near-singular McCormick relaxation + FBBT.
>
> **Falsified — dense→sparse Jacobian routing (the one clean candidate).**
> `evaluate_jacobian` routes to the sparse coloring path only above
> `_DENSE_JACOBIAN_COMPILE_LIMIT = 1e6` (m·n); hda is 718×722 = 5.18e5 < 1e6, so it
> takes the **dense** `jax.jacfwd` (722 JVPs) despite a **0.4 %-dense** Jacobian —
> `should_use_sparse` (density < 15 %, ≥50 vars) is plainly true. Hypothesis: a
> density-aware route to the sparse path (identical values ⇒ bound-neutral) cuts
> the ~12 s the profile attributed to `_evaluate_dense_jacobian`. **Entry
> experiment (force hda through sparse via a lowered limit): FALSIFIED.** Bound and
> node_count are **identical** (bound-neutral, as predicted) but wall time did
> **not** improve — **44.1 s (sparse) vs 42.3 s (dense)**, `jax_time` 6.6 s both.
> The profile's ~12 s was one-time XLA *compile* of the Jacobian program, which the
> sparse coloring evaluator also pays; the per-iterate dense eval itself is cheap
> at this size, and hda re-evaluates the Jacobian only a handful of times (FBBT's
> two-point linearity test). Do not re-try density-aware Jacobian routing as an
> hda root-speedup lever. Reproduction: `/tmp` experiment mirrored in the #671
> session; the routing gate lives at `python/discopt/_relax/nlp_evaluator.py:783`.
>
> **Re-scope.** Meaningful hda root speedup requires the *hard* levers, not a Python
> micro-fix: (a) faster/robust simplex on the ill-conditioned McCormick relaxation
> (the #671 factorization-hardening research — also the thing that makes the LP
> solves ~2.8 s each and forces the numerical-failure path), and/or (b) profiling
> and reducing the ~10 s Rust presolve. Both are Rust-engine efforts with their own
> bound-neutral gates; neither is a quick win. Recorded here so the next attempt
> starts from the measurement, not the guess.

> **Falsified (2026-07-18, issue #727 sub-cluster C — "sound FBBT/activity
> finite-bound derivation certifies the 1-node-stall unbounded-declared nonconvex
> NLPs demo7/chakra").** Hypothesis (from the #727 small-nonconvex diagnosis): these
> pure-continuous nonconvex NLPs stall at 1 node because they declare unbounded
> variable sides (`[0,inf]`), so the root McCormick relaxer is unbounded and cannot
> bound/branch; SCIP derives finite bounds by constraint/activity propagation, so
> discopt should too — derive the missing bounds (FBBT/activity) so the relaxer
> builds and spatial B&B engages, with a >50 % root-gap reduction on demo7 as the
> GO bar. **Entry experiment falsified BOTH prongs of the kill criterion.**
>
> 1. **The feasible region is genuinely unbounded — the constraints do NOT imply
>    the missing bounds.** demo7 (70 vars, quadratic obj + one convex-quadratic
>    equality) has 18 linear "slack" columns (x32–x43, x53, x54, …) that are
>    genuinely unbounded: `bootstrap_finite_bounds` (exact LP `max x_i` over the
>    full linear subsystem, incl. equalities) returns unbounded for them, and
>    demo7's only nonlinear constraint (constraint 0) does not contain them, so no
>    nonlinear propagation can bound them either. FBBT + linear-OBBT + nonlinear
>    tightening iterated to a fixpoint — even with the incumbent objective cutoff
>    `obj ≤ V` added as an explicit constraint — leaves them open. chakra (62 vars,
>    all-equality, `−Σ cᵢ xᵢ^0.1` **anti-coercive concave** objective, relaxer
>    `bound=None`) is worse: its objective *wants* the vars to grow, so no cutoff
>    bounds them, and every finite bound would have to flow through the fractional
>    -power equalities; linear bootstrap finitizes 0/60.
>
> 2. **Any finite cap on the genuinely-unbounded columns is demonstrably UNSOUND;
>    the sound sub-derivation that IS available gives 0 % gap reduction.** Measured
>    on demo7 (opt −1,589,042): capping the open columns at **1e6 yields dual bound
>    −1,568,959 — ABOVE the optimum, i.e. it CUTS the optimum (unsound)**; 1e8
>    happens to land sound (−1,589,053, 0.001 % gap) only because the largest
>    optimal slack value is x67 ≈ 1.65e6; 1e10+ fails numerically. There is no
>    principled sound cap — the working window is luck, exactly the arbitrary cap
>    the task forbids.
>
> **Genuine sound sub-finding (recorded for independent follow-up, NOT a #727
> fix).** `nonlinear_bound_tightening._flatten_sum` does not distribute `neg` over
> a nested sum, so `neg(Σ −aᵢ xᵢ² + bᵢ xᵢ)` (how the .nl reader renders demo7's
> constraint-0 convex quadratic) stays an opaque atomic term and the
> `SeparableQuadraticUpperBoundRule` never sees its squares. Teaching `_flatten_sum`
> to recurse through `UnaryOp("neg")` (sound, exact) lets that rule bound demo7's
> **nonlinear** vars from constraint 0 alone (x0≤12480, x1≤3531, x4≤14116 —
> independently verified NOT to cut the optimum: opt x0/x1/x4 = 1844/892/3794).
> But this ALONE moves the final #727 bound by **0 %** (stays −6.35e6, 299 % gap):
> the derived bounds are ~7× the optimum (loose McCormick envelope), and OBBT
> cannot sharpen them because it bails on the 18 still-open genuinely-unbounded
> slack columns. So the fix is *sound but not net-positive for this cluster*
> (the `DISCOPT_CUT_INHERIT` pattern); it may help other separable-convex-quadratic
> instances whose ONLY blocker is the nonlinear var (not unbounded slacks) — worth
> a scoped FBBT-completeness issue on its own merits, gated per §5, but it does not
> close sub-cluster C.
>
> **Re-scope.** demo7/chakra are not one lever and not a bounded FBBT fix. Closing
> them soundly needs either (a) a McCormick relaxer that handles genuinely-free
> (obj-coeff-0, nonlinear-free) columns as free LP columns instead of requiring a
> finite cap — a relaxer-internals effort whose payoff (demo7 certifies at 0.00 %
> once x0–x5 are additionally OBBT-tightened) is real but out of scope here — or
> (b) accepting these as genuinely-hard residuals. Recorded as such; no ship, no
> arbitrary cap. Reproduction: the `_flatten_sum` neg-distribution monkeypatch +
> `bootstrap_finite_bounds`/`tighten_nonlinear_bounds`/`MccormickLPRelaxer.solve_at_node`
> probes in the #727 sub-cluster-C session.

## 11. Root-relaxation fallback wall overrun (#832/#814): the residual is the Python DCP build, not the Rust LP

> **Diagnosis + falsification (2026-07-21, issue #832).** #832 was filed (as a
> #814 residual) claiming the `gastrans582` root-relaxation overrun is a Rust LP
> setup/factorization that ignores `SimplexOptions::deadline` before the first
> pivot. The §4 entry experiment on current `main` (post-#831) **falsified the
> premise.** Direct call `_root_relaxation_lower_bound(gastrans582_mild11,
> budget=3.0s)`: `bound=None  total_wall=15.46s  build_time=14.31s (3 builds)
> Rust_LP=1.15s → 5.2× overrun`. Every faulthandler sample lands in
> `build_milp_relaxation` (Python DCP convexity classification), and the Rust
> `DISCOPT_PROFILE` shows the basis factorize at **2.77 ms** (`DualPrepare`) with the
> pivot loop already deadline-polled (`DualPivotLoop` 1.07 s). Threading a deadline
> into the Rust LU would fix **0.0 s** of the 14.3 s — the #727 RLT trap
> (mechanism validated only against a mis-attributed proxy). Reproduction:
> `scratchpad/repro_832.py` (localization) and the base-build split showing the base
> build alone is ~10.5 s and un-skippable (feeds `_objective_bound_valid`),
> consistent across variants (mild11 10.34 s, cold13 10.10 s → the class).
>
> **Fix (Lever 1, measured not predicted).** #694 already deadlines the *separated*
> build but left its companion base build WHOLE. `DISCOPT_ROOT_BUILD_DEADLINE`
> (default off, §5 bound-changing) deadlines the base build too, making the whole
> fallback honor its grant: a truncated base build is a valid **weaker** relaxation
> (dropped rows only enlarge the feasible set) or trips the existing
> `_objective_bound_valid` gate to `None` (weaker, never falsified). gastrans582:
> **15.46 s → 3.56 s (5.2× → 1.2×)**, same `None` outcome — a pure wall win. A static
> size predictor was rejected as fragile (per-term build cost spans 185 µs–14 ms, so
> a term-count threshold would falsely skip cheap-but-numerous-term instances); the
> wall-clock deadline measures reality instead. Graduation gated on the flag-ON-vs-OFF
> differential panel (`generality_sweep` arm `root_build_deadline`).

## 12. #818 B1 throughput: FBBT structural-match caching is sound-but-not-helpful (falsified 2026-07-21)

> **Entry experiment + falsification (#818).** cProfile of the cleanest B1
> micro-benchmarks (ex9_1_1 8.3s, ball_mk2_10 4.8s, ex14_2_7 9.9s, nvs21 1.7s — SCIP
> ~noise) decomposed the slowdown: node NLP-solve cost is **node-count-bound** (a full
> NLP per node where SCIP uses an LP; ball_mk2_10 opens **2046 nodes** on 10 vars),
> per-node nonlinear FBBT is 20-27% (`tighten_nonlinear_bounds`), root OBBT dominates
> a few (ex14_2_7 4.9s / 104 probes), and JAX dispatch is ~3s on ex14_2_7.
>
> **Hypothesis (bound-neutral lever): cache the per-node FBBT structural matching.**
> The rule matchers re-walk the immutable constraint DAG every node (`_constant_value`
> **1.03M calls**, `scalar_flat_index` 474k, `match`/`walk`) over a structure that is
> invariant across B&B nodes — only the box changes. Memoized the bound-INDEPENDENT
> matchers (`_match_scaled_linear_var/_square_var/_affine_var`, `scalar_flat_index`) in
> a per-metadata `_match_cache` (attached via `object.__setattr__` on the frozen
> dataclass; invalidated with the metadata on constraint-DAG change; `is`-identity
> checked against `id()` reuse).
>
> **Result: bound-neutral but NOT net-positive → not shipped.** Node_count and
> objective were **exactly** unchanged on a 10-instance panel (ex9_1_1 233, ball_mk2
> 1023, nvs02 337, … bit-identical) — the cache is sound. But it moved wall by **<3%**:
> `tighten_nonlinear_bounds` cumtime 2.174s→2.046s (~0.13s), and the decorator overhead
> (`wrapper` 0.078s) plus a counterproductive `scalar_flat_index` memo (0.093→0.113s —
> the function is too cheap to cache) nearly cancel it. FBBT matching is simply **not
> the wall bottleneck** — the node NLP-solve count is. This is the `DISCOPT_CUT_INHERIT`
> pattern (sound ≠ helpful; §5): recorded and reverted rather than shipped as complexity
> for no gain. Baseline/verify harness: `scratchpad/fbbt_baseline.json`,
> `scratchpad/prof_818.py`.
>
> **Standing conclusion for #818 B1.** The lever is fewer/cheaper node relaxations —
> the in-progress convex **LP-OA branch-and-cut kernel (#799/#804)**, not per-node
> Python-overhead trimming. Root-OBBT budgeting (ex14_2_7 class) is a separate
> bound-CHANGING candidate (needs the §5 panel).

## 13. #917 budget policy: the #844 reserve is forfeited, and the bound merge that would spend it is dead (falsified 2026-07-31)

> **The defect.** `Model.solve` deducts `0.35 * time_limit` from the caller's budget
> for every model the #844 no-incumbent fallback *could* serve, and spends it in one
> case only — the primary returned nothing. A primary that *does* find an incumbent
> and then hits its reduced deadline forfeits the slice: nobody spends it, and the
> caller gets `time_limit` at 65% of the limit they stated.
>
> **Entry measurement** (19 in-scope instances across both in-repo corpora, 60 s
> budget, isolated subprocesses; `scratchpad/issue917_entry_panel_T60.json`): 15
> certify inside the reduced 39 s budget, **1** (nvs24) is the no-incumbent case the
> reserve exists for, and **3** (nvs17/nvs19/nvs23) stop at ~39 s holding an
> incumbent with 21 s discarded. `nvs18` certifies at **38.9 s** of the 39 s primary
> budget — 0.1 s of margin — so the reserve is a latent *certification* regression on
> the family, not only lost wall.
>
> **Falsified: candidate 1, "spend the residual on the fallback and keep the tighter
> dual bound."** Issue #917 proposed it with an explicit kill criterion ("if the
> merged bound is no tighter on a corpus panel, this buys nothing"). The criterion is
> met on every instance of the class — the fallback's bound is 5-50x *looser*:
>
> | instance | primary bound (39 s) | reserve bound (21 s) | tighter? |
> |---|---|---|---|
> | nvs17 | -1105.89 | -5838.02 | no |
> | nvs19 | -1104.24 | -16377.19 | no |
> | nvs23 | -1130.70 | -57328.53 | no |
>
> Its primal is worse too on every one (-1068.8 vs -1100.4, -931.2 vs -1097.6, none
> vs -1124.8). This is the documented ~250x root looseness of the McCormick
> relaxation on this family (`docs/dev/lp-node-primal-quality.md`), so the merge was
> **recorded and not shipped**. The budget belongs to the primary.
>
> **Shipped instead: candidate 2, the incumbent-conditional budget extension**
> (`_extend_budget_for_incumbent`, `DISCOPT_LP_SPATIAL_RESERVE_EXTENSION`, default ON
> after its panel). The search reclaims the reserve at its reduced deadline and only
> while it already holds an incumbent — the one state in which the #844 fallback
> provably has nothing to contribute — so #844 keeps its exact budgets and ordering,
> and a path with no reclaim point (the #764 native kernel is one uninterruptible
> Rust call) simply keeps today's reduced budget rather than silently losing the
> fallback's reserve. Panel: 133 cells over a uniform budget grid,
> `cert_regressions=0 lost_incumbents=0 unsound=0`; nvs18@45 s goes uncertified 0/3 →
> **certified 3/3** and nvs18@30 s closes 92% of its dual gap (-783.8528 → -778.8359
> against an incumbent of -778.4), both with zero spread over 3 reps.
>
> **Standing negative result.** On nvs17/nvs19/nvs23 the reclaimed time is
> **neutral**: nvs17 at 60 s goes from 27 to 7391 nodes and the dual bound does not
> move a digit. That is the NLP-per-node bound freeze on dense integer-bilinear
> models — the pathology the `lp_spatial=True` engine exists for — and no budget
> policy can fix it. Anyone measuring a bound improvement on that family from *more
> time* is measuring noise.
>
> **Method note (cost me a wrong conclusion once).** A wall-limited search is **not**
> node-reproducible: nvs13 at a 6 s budget gives 454 vs 475 nodes, different bounds,
> on two runs of the identical build. Single-run OFF/ON diffs on time-limited cells
> are noise — the first 1-rep panel flagged four "looser bound" cells, and every one
> was a cell where the extension never fired, i.e. two runs of identical code. Score
> only cells where the mechanism fired, and repeat them.

## 14. #917 follow-up: the warm pure-LP node path drops its caller's deadline (mechanism built, panel FAILED 2026-07-31)

> **The defect.** `MilpRelaxationModel.solve` takes a `time_limit`, and its DEFAULT
> `backend="simplex"` pure-LP fast path dropped it: `_solve_lp_warm` /
> `_solve_lp_warm_equilibrated` / `solve_lp_warm_std` took no deadline and
> `lp_bindings.rs` hardcoded `SimplexOptions { deadline: None }` — while the MILP
> route (`solve_milp_csc_py(time_limit_s=…)`) wired it up and the dual/primal pivot
> loops already poll it every 256 pivots. ~13 call sites in `_relax/mccormick_lp.py`
> plus `lp_spatial_bb.py` and `integer_ratio.py` compute a per-LP budget and pass it
> here, so the drop was general.
>
> **Evidence** (`scratchpad/nvs24_arm.py`, `scratchpad/nvs24_profile_evidence.txt`).
> nvs24 at a 3.9 s budget: ~53 s (13.5x), reproducibly, of which
> `separate/univariate_square` is 47.9 s — ONE call,
> `solve(time_limit=0.202)` → `_solve_lp_warm` → 47.03 s, a single `DualPivotLoop`
> **59 494 degenerate dual pivots** deep with `DualBlandActivations=0`. Hard cliff:
> m=1324 rows solves in 1.1 s, m=1334 takes 45 s.
>
> **Built:** `time_limit_s` on `solve_lp_warm_csc_py` → `SimplexOptions.deadline`,
> threaded back up through `solve_lp_warm_std` → `_solve_lp_warm` →
> `MilpRelaxationModel.solve`, which now spends ONE shared budget across its warm /
> equilibrated / cold attempts instead of handing each a fresh copy. Behind
> `DISCOPT_LP_WARM_DEADLINE`.
>
> **Panel FAILED → stays OFF** (66 in-repo instances, 15 s budget, OFF/ON interleaved).
> *Cert-clean*: **no** — 1 certification regression (cvxnonsep_psig40r) and 2 bounds
> lost outright (bchoco08 1.0 → None, contvar 171244.81 → None), 2 looser vs 3 tighter.
> *Net-positive*: **no** — total overrun 79.2 s → 85.2 s (flat; the OFF arm alone
> ranged 78–176 s across runs, so this metric is noisy).
>
> **The blocker is precise.** Honouring the deadline costs a *bound*, not just time.
> `_time_limit_result` does return a sound Neumaier–Shcherbina floor when the yielded
> simplex leaves a usable dual, but it never reaches the reported bound: the consumer
> in `_relax/mccormick_lp.py:758,903` adopts a node bound only from a
> `status == "optimal"` result. Teaching it to accept a rigorous safe bound from a
> non-optimal node would change the verdict — sound by weak duality, but it touches
> the bound-adoption logic certification rests on, so: own change, own panel.
>
> **Two falsifications of my own work, recorded per §11.**
>
> 1. *The recovery cascade.* The first cut had no timeout guard, so a deadline exit
>    fell into the equilibrated retry and then the ~170x-slower cold `solve_milp`.
>    That **doubled** the corpus overrun the change exists to remove (175.6 s →
>    310.3 s), all of it from one instance: heatexch_gen3 25.7 s → **254.5 s**
>    (1.7x → 17.0x). With the guard, 30.7 s. A deadline is not a numerical failure and
>    must not trigger the recovery meant for ill-conditioning.
> 2. *The scoring hole.* The panel first compared bound quality only where BOTH arms
>    were finite, so `1.0 → None` read as clean and it printed CERT_CLEAN=True twice
>    before the hole was found. `lost_bound`/`gained_bound` exist because of that. An
>    instrument that cannot see the most severe outcome in its own domain is worse
>    than no instrument.
>
> **Standing conclusion.** The overrun is real and the plumbing to fix it now exists
> and is tested; what blocks it is that the solver has no way to bank a dual bound
> from an LP it cut short. Fix that first, then re-run this panel.
>
> **Separate, still open:** the dual-simplex degeneracy stall itself — 59 494
> degenerate pivots with Bland's rule never activating.

### 14a. Update: the blocker is cleared — the panel is now cert-clean (2026-07-31)

> §14 closed with "the solver has no way to bank a dual bound from an LP it cut
> short". That is now fixed, and the fix was **not** where the Python-side reasoning
> put it. Three links had to change, and only the third mattered:
>
> 1. `MilpRelaxationModel._stash_deadline_bound` banks the NS floor of a yielded LP
>    (ungated — #517's flag guards a *numerically broken* dual, a different concern).
> 2. `_relax/mccormick_lp.py` adopts a finite bound from a `status == "time_limit"`
>    node result, the same shape as the existing #517 branch beside it.
> 3. **The actual blocker, in Rust.** `primal.rs` exported its `y = B⁻ᵀc_B` dual
>    candidate on a `Numerical` exit but kept an EMPTY dual on `IterLimit`, on the
>    stated grounds that there is "no usable factorization to btran against". That is
>    true of the `failed()` path but not of an iteration/deadline exit, which stops a
>    healthy solve early with its factorization intact. Measured directly:
>    `solve_lp_warm_csc_py(..., time_limit_s=0.0)` returned `dual=[]`, so steps 1-2
>    were banking nothing and both showed no effect at all when tested.
>
> With the dual exported (`is_ok()` guard retained), the two lost bounds return:
> bchoco08 `None` -> 1.0000000000006 and contvar `None` -> 98924.53 (looser than the
> OFF arm's 171244.81, but finite and sound). Panel: **CERT_CLEAN=True** —
> `cert_regressions=0  lost_incumbents=0  lost_bound=0  unsound=0`, bounds 3 tighter /
> 2 looser.
>
> **Still not graduated.** Net-positive is not demonstrated: total overrun 82.1 s ->
> 70.9 s (-14%) sits inside the metric's own noise — three runs of the OFF arm alone
> gave 82.1 / 79.2 / 175.6 s — and cells over budget went 15 -> 18. The corpus average
> is diluted by the ~50 instances that finish far inside 15 s and are bit-identical
> either way. What would settle it: a load-gated, multi-rep panel over the instances
> where the deadline actually binds.
>
> **Method note.** The Rust change touches an exit path on the DEFAULT route, so it
> was checked for bound-neutrality independently: 13 certifying instances byte-identical
> in node_count/objective/bound/status/gap_certified with the flag OFF
> (`scratchpad/issue917_neutrality.py`), plus `cargo test -p discopt-core` 575 passed.
> The new dual is consumed only behind flags (`_certify` reads `safe_bound` only from
> an `optimal` result), which is why the default path does not move.

### 14b. #928: the deadline exit is bound-preserving; graduation still fails, and the residual moved seams (2026-08-09)

> §14a left two things open: the banked floor's *quality* (a deadline exit that
> banks -141697 when -64473 is seconds away) and the net-positive bar. The first
> is now fixed; the second still fails, and the measurement says the remaining
> overrun is no longer this seam's.
>
> **Root cause of the weak floor, measured** (`scratchpad/issue928_{capture_lps,
> replay}.py`, replaying the real hda separated-relaxation node LP): on a deadline
> the warm dual loop returned `None`, discarding its dual-feasible basis; the cold
> primal fallback then ran on a spent budget and its `IterLimit` dual export is
> **identically zero through phase 1**, so the recovered NS floor was exactly
> `g(y=0)` — the trivial box bound, -141697.4335, at 15/40/75% deadline fractions
> alike, gap to the -64473.4 LP optimum never shrinking with budget.
>
> **The fix** (`SimplexOptions::bank_deadline_duals`, set ONLY by
> `solve_lp_warm_csc_py` when a `time_limit` is passed — the MILP driver's own
> deadline route keeps `false`, so the default B&B pivot path is untouched;
> verified BOUND_NEUTRAL flag-OFF on 13 certifying instances vs the merge-base,
> `scratchpad/issue928_neutrality.py`, marker-gated per §8): the dual loop's
> deadline exit returns `IterLimit` carrying its current `y = B⁻ᵀc_B` (NS value =
> the monotone best-so-far dual objective); near-zero-pivot breakdowns retry in
> place (refactorize + exact recompute, the loop's existing soundness anchor,
> capped at 5) instead of abandoning the loop; the last exact refresh's duals
> survive a breakdown → cold-fallback → deadline-cut sequence; and a COLD solve
> carrying a finite deadline starts the dual simplex from the sign-matched slack
> basis when dual-feasible (`_dual_start_slack_basis`; `PreparedDual::prepare`
> re-verifies the precondition), because the primal proves no usable floor
> mid-run. Measured on the hda LP: floor -141697 -> -118439/-118783 at every
> binding deadline (~30% of the gap closed, monotone in budget); whole-solve hda
> @10 s ON: bound -141697 -> -123462 in 3/3 reps, wall 11.2-11.8 s.
>
> **Seven §5 panel runs, ALL cert-clean** — 0 cert_regressions / lost_incumbents
> / lost_bound / unsound in every run; §14a's bound-losing trade is gone (contvar
> is now often TIGHTER than OFF; tspn12 and tls2 gained incumbents). Net-positive
> is where it dies (`discopt_benchmarks/results/issue928_*.json`):
>
> | panel | budget | ON−OFF overrun |
> |---|---|---|
> | full corpus (66), 1 run | 15 s | 73.8 -> 31.6 s (**-57%**) |
> | binding subset (19), 3 reps | 15 s | -2.5 / 0.0 / -8.2 s |
> | binding subset (19), 3 reps | 20 s | **+325.4 / +68.5 / +12.7 s** |
>
> The sign flips with budget — not "measurably helpful broadly" (the
> `DISCOPT_CUT_INHERIT` rule) — so **the flag stays OFF**.
>
> **Where the ON overrun actually lives** (`scratchpad/issue928_{contvar_probe,
> blowup_hunt}.py`): not in this seam. Zero per-LP deadline violations across all
> probes. contvar ON spends **2.8 s in 30 relaxation solves** against a 27-33 s
> wall; OFF spends 6.3 s in 20 solves for a ~22 s wall. The budget-honoring LPs
> return sooner, the enclosing separation loop fits ~10 more rounds, and each
> round's non-LP cost (~1.1 s `build_uniform_relaxation` etc.) is not clamped by
> the round's grant. On top of that, downstream phases with coarse global-deadline
> compliance produce rare severe modes in BOTH arms: ON contvar 500.6 s and
> bchoco08 80.9 s; OFF heatexch_gen3 200.5 s in the same rep set (the same
> pre-existing class §14 recorded as 78-176 s OFF-arm noise). The next actionable
> seam is therefore **caller-side round-budget accounting** (clamp a separation
> round's build cost against the phase grant, and the downstream phases' deadline
> compliance), not further work in the LP engine.

> §13 graduated `DISCOPT_LP_SPATIAL_RESERVE_EXTENSION` default-ON on a 133-cell panel
> whose net-positive case was three cells: nvs18@45 s (uncertified 0/3 → **certified
> 3/3**), nvs18@30 s (92% of its dual gap closed, zero spread over 3 reps) and
> nvs13@9 s. **That case no longer exists**, and the cause is not a flaw in the
> measurement but a change underneath it: #919 re-graduated the #764 native spatial
> kernel to default-ON, and the kernel certifies all three instances in 2.4–5.4 s —
> long before the reduced budget can bind.
>
> | cell | pre-#919 (the case) | post-#919 (both arms) |
> |---|---|---|
> | nvs18@45 s | uncertified 0/3 → certified 3/3 | certifies in 5.4 s |
> | nvs18@30 s | bound −783.85 → −778.84 | certifies in 5.2 s |
> | nvs13@9 s | certified 1/3 | certifies in 2.4 s |
>
> Re-running the identical panel on the new base: **133 cells, extension fired 0
> times** (`issue917_reserve_extension_panel_postkernel.json`). The flag is inert, so
> ON vs OFF is a no-op — and a bound-changing flag with no measurable benefit defaults
> OFF (§5 bar 2). Flipped back, graduation retracted in the flag docstring.
>
> **The defect is not fixed — it moved.** The native kernel is one uninterruptible
> Rust call that never enters the Python node loops where
> `_extend_budget_for_incumbent` lives, so a kernel-routed solve still forfeits the
> reserve. Measured on the new base, nvs17 at a 60 s budget spends **39.4 s in both
> arms** — the 0.65×T signature exactly, extension never firing. Independently
> corroborated: 8 of the 19 in-scope instances route to the kernel.
>
> **What closing it requires.** The budget decision has to be made up front *inside*
> the kernel — pass the reserve into the Rust spatial driver and have it extend its own
> deadline once when it holds an incumbent, mirroring `_extend_budget_for_incumbent` in
> the Python loops. Issue #917 anticipated exactly this for this path. Until then the
> flag can only act on models the kernel declines.
>
> **Standing lesson (§11).** A graduation panel certifies a flag *against the tree it
> ran on*. This one was invalidated four days later by an unrelated default flip in
> another PR, with no code change to the flag itself. When a panel's net-positive case
> narrows to a handful of instances, it is worth asking which *other* default decides
> whether those instances even reach the mechanism.

### 13b. Re-graduation: the kernel-side reclaim point passes on a far broader panel (2026-08-01)

> §13a retracted the reserve extension because #919 moved the affected instances onto
> the native spatial kernel, where the Python-side guard cannot reach — leaving the
> defect intact (nvs17: 39.4 s of a 60 s budget in both arms) and the flag inert
> (133 cells, 0 firings). The kernel now has its own reclaim point:
> `SpatialTreeConfig.incumbent_time_extension` pushes the tree's deadline out once, and
> only while `incumbent.is_some()`.
>
> **Entry experiment first, with a kill criterion**: is the forfeited 35% worth
> anything on this path? Tested without writing code, by disabling the reserve so the
> primary got the full budget. It survived easily — nvs17 −1149.20 → −1100.40,
> nvs19 −4017.37 → −2303.40, nvs23 −23735.23 → −18951.65.
>
> **Panel** (same 133 cells, OFF/ON interleaved). Extension fired in **27**.
> *Cert-clean*: `cert_regressions=0 lost_incumbents=0 lost_bound=0 looser_bound=0
> worse_objective=0 unsound=0`; no ON-arm bound above a reference optimum.
> *Net-positive*: **all 27 firing cells improve the bound**, six from no bound at all.
>
> | cell | OFF | ON |
> |---|---|---|
> | nvs17@60 s | −1136.00 | **−1100.40** (onto its incumbent) |
> | nvs19@60 s | −3838.44 | **−2289.47** (40% tighter) |
> | nvs23@60 s | −23757.40 | **−19262.40** (19% tighter) |
> | nvs24@60 s | −138238.27 | **−111833.39** (19% tighter) |
> | nvs24@20 s | none | **−174436.22** |
>
> Budget utilisation 0.176 → 0.241. Cost: six overshoots OFF did not have, all at the
> two smallest budgets and all 6–8% (the post-loop tail, now measured against the full
> limit instead of 0.65×T). **Flag graduated default-ON**, `=0` opt-out retained.
>
> **Instrument note (§6), the second such this session.** The first run of this panel
> reported `extension_fired: 0` while the A/B plainly showed the mechanism working:
> `budget/incumbent_extension_s` was set only in the Python loops, so the panel was
> blind on exactly the path being added. That run was killed rather than interpreted,
> and `SpatialTreeResult.incumbent_extension_s` now carries the reclaimed seconds
> through to `solver_stats`. Separately, this panel's scorer gained the
> `lost_bound`/`gained_bound` check that the sibling lp-warm-deadline panel needed —
> a finite bound going to `None` was invisible to it too. Both panels now score it.

### 14c. #966: the caller-side seams measured, the severe mode caught in flight, and an eager-Hessian fallback falsified (2026-08-09)

> #928's residual (recorded in §14b, on `claude/issue-928-as1vvj` until that
> branch merges) named two caller-side deficiencies. Both are now measured on
> this tree and fixed behind flags (`scratchpad/issue966_phase_probe.py`; all
> probes print executed-comparison counts per §6).
>
> **Seam 1 — a round's grant clamps only its LPs.** A `solve_at_node` round
> granted 2.0 s runs 5.2–5.8 s in BOTH `DISCOPT_LP_WARM_DEADLINE` arms on
> contvar @ 20 s — ~3.2 s of it the cold `build_uniform_relaxation`, spent
> after the admission check, unclamped (6/6 reps). The internal node deadline
> is anchored AFTER the build, so the build also restarts the round's clock.
> Fix (`DISCOPT_NODE_ROUND_BUDGET`, default OFF, §5): the spatial node loops
> pass the global deadline into `solve_at_node` as an absolute
> `round_deadline` (clamps the build via the #694 anytime mechanism AND caps
> the internal anchor), and the round admission check declines a round whose
> remaining grant cannot cover the relaxer's measured cold-build EMA
> (`expected_build_cost()`). The serial loop previously had NO past-deadline
> skip at all — it gets one under the flag.
>
> **Seam 2 — the 200–500 s severe modes are one uninterruptible XLA compile.**
> Caught in flight with `faulthandler.dump_traceback_later` (§10):
> heatexch_gen3 @ 20 s ran 162.5 s with the stack inside
> `_solve_root_node_multistart → solve_nlp(pounce) → evaluate_hessian_values →
> sparse_hess_values → jit_batch_hvp` and XLA's own slow-compile alarm
> reporting the compile at **124 s**. The F4 gate exists for exactly this risk
> but the per-node NLP entries (root multistart on the no-relaxer class,
> strided node NLP, JAX-callback batch POUNCE) bypass it.
>
> **Falsified (§4, kill criterion hit): the eager fallback.** Hypothesis: an
> uncompiled `jax.disable_jit()` Hessian evaluation bounds the phase at usable
> per-call cost. Measured (`scratchpad/issue966_eager_hessian_entry.py`):
> heatexch_gen3 eager walls 62.7 / 11.7 / 10.4 s, contvar 29.7 / 7.7 / 8.3 s —
> the steady state alone dwarfs a per-iteration budget, so the eager route is
> dead. A compile can neither be truncated nor cheaply avoided; **entry
> refusal is the whole treatment** (the F4 rationale). Fix
> (`DISCOPT_HESS_COMPILE_GATE`, default OFF, §5): `_hess_compile_refuses`
> declines a NONCONVEX per-node NLP entry when the conservative first-compile
> estimate exceeds the remaining budget, checked at the loop sites where
> `_model_is_convex` is authoritative (the multistart chain does not thread
> convexity down; on the convex path the NLP is the bound producer and is
> never refused — rule 1).
>
> **A/B with both flags ON** (3 reps × {contvar, heatexch_gen3, bchoco08} ×
> both #928 arms @ 20 s): every wall in **[20.1, 22.1] s** — the baseline's
> worst same-container mode was 162.5 s and §14b records 500.6 s. No bound
> lost (heatexch_gen3 `None` in both regimes; bchoco08 identical; contvar OFF
> 183430.5 vs 183632.0 baseline — weaker by declined rounds, as the mechanism
> predicts, and never above). The gate's refusal was confirmed non-vacuous
> (2 firings logged on a heatexch_gen3 run, §6).
>
> **Honest residuals.** (1) The one-time ROOT probe build (grant 2.0 s, wall
> ~5.5 s on contvar) is deliberately NOT clamped: it feeds the
> `_probe_useful` decision and the incremental structure every later round
> reuses; truncating it can drop the relaxer entirely. The overrun is one
> bounded in-flight op (#654 policy). (2) The compile estimate is
> measured-unpredictable (1–186 s, R² ≈ 0, see `estimate_hessian_compile_s`),
> so an entry admitted with remaining budget above the risk floor can still
> overrun — the flag kills the observed late-entry severe modes, not the
> early-entry gamble the F4 floor deliberately accepts. (3) On THIS tree the
> loop fits few rounds (contvar: 1 probe round per run); the "more rounds fit"
> amplification §14b measured needs the #928 branch's banked dual floor, so
> the corpus-wide differential panel for these two flags is coupled to the
> #928 graduation panel re-run (issue #966 item 3).

### 14b. #928 + #966 coupled graduation panel: FAILED, and the loss is an *interaction* (2026-08-09)

> §14a left `DISCOPT_LP_WARM_DEADLINE` cert-clean but not net-positive, with a named
> next step: "a load-gated, multi-rep panel over the instances where the deadline
> actually binds." That panel has now run, and it grew a second question first.
>
> **Why the three flags were scored as one change.** #928's net-positive failure had a
> *measured* cause, not a mysterious one: the LP layer honours its grant, but the
> enclosing separated-relaxation round did not, so budget-honouring LPs merely let the
> loop fit more unclamped rounds and the ON arm's wall went **up** (ON−OFF +325.4 /
> +68.5 / +12.7 s at a 20 s budget). #966 closed that seam behind
> `DISCOPT_NODE_ROUND_BUDGET` (a `round_deadline` threaded into `solve_at_node`, min-
> combined with the build deadline) and `DISCOPT_HESS_COMPILE_GATE` (refuse to *start*
> a per-node NLP whose first-time sparse-Hessian XLA compile — measured 124 s on
> heatexch_gen3 against a 20 s budget — cannot fit; a compile is uninterruptible, so
> entry refusal is the whole treatment). Graduating #928 without #966 re-creates the
> known regression, so the panel has three arms rather than two:
> `base` (all OFF) / `seam` (#966 only) / `cand` (all three), interleaved per instance,
> every flag named explicitly in every arm so no cell can inherit a default.
>
> **Panel**: 19 binding instances, 20 s budget, 3 reps, `wtpanel` built from
> `origin/main` and gated by four §8 markers per cell (`discopt.__file__`,
> `_extend_budget_for_incumbent`, `_dual_start_slack_basis`, `round_deadline` in
> `solve_at_node.__code__.co_varnames`). `COMPARISONS_EXECUTED=19` each rep;
> `loadavg` recorded into every artifact.
> Raw: `discopt_benchmarks/results/issue966_coupled_binding20_rep{1,2,3}.json`.
>
> **The wall regression is gone.** The entry question passes cleanly and reproducibly:
>
> | pair | rep1 | rep2 | rep3 | mean ± sd |
> |---|---|---|---|---|
> | cand − base overrun | −2.6 s | −2.7 s | −2.7 s | **−2.7 ± 0.0 s** |
> | seam − base overrun | −6.0 s | −3.6 s | −5.2 s | **−4.9 ± 1.0 s** |
>
> The sign flip is attributable to #966; #928 gives back ~2.3 s of #966's gain.
>
> **`CERT_CLEAN=False` in 3/3 reps, on exactly one item**: contvar's bound goes
> `183632.766 → None` in the `cand` arm — not looser, *absent*. Nothing is unsound
> (`unsound=[]`, `incumbent_verification_failed=[]`, no cert regressions, no lost
> incumbents in any rep), so this is a claim-quality failure, not a soundness one.
> **Neither flag set graduates.**
>
> **The 3-arm panel could not attribute it, so a 4th arm was run.** `cand` loses the
> bound and `seam` keeps it, which attributes the loss to #928 *given the seam* — not
> to #928 by itself. The panel has no `warm`-only arm, so one was added
> (`discopt_benchmarks/scripts/issue928_contvar_attribution_probe.py`, 2 reps,
> `CELLS_EXECUTED=16`, bit-identical across reps):
>
> | contvar @20 s | nodes | status | bound | incumbent |
> |---|---|---|---|---|
> | base | 7 | time_limit | 183632.766 | none |
> | warm (#928 alone) | 3 | **feasible** | 98924.530 (looser, sound) | **813745.125** |
> | seam (#966 alone) | 7 | time_limit | 183632.766 | none |
> | cand (all three) | **287** | time_limit | **none** | none |
>
> **#928 alone does not destroy the bound — it trades bound quality for an incumbent**
> (the 98924.53 figure is exactly the one §14a reported). The destruction is an
> **interaction**: with the round budget also clamping, the node count explodes 7 → 287
> and no node ever certifies anything, so the tree spends the whole budget on cheap
> uncertified nodes. The suspect is the pair "LP yields on its deadline" ×  "round
> yields on *its* deadline" compounding into a node result that carries no adoptable
> bound at all; that is the thing to fix before either flag is re-panelled.
>
> **A second cost, from #966 alone, not surfaced in PR #968**: casctanks
> `2.9098 → −56.5001` in the `seam` arm, identical in all three reps and in both probe
> reps (and −57.2/−60.1/−60.7 with all three on). Sound (looser) and therefore
> invisible to `cert_clean`, but a dual bound crossing from +2.9 to −56.5 is a
> collapse, not a drift — the round budget is declining the rounds that were producing
> casctanks' bound. #928 alone costs it only 2.9098 → 2.4598.
>
> **Verdict.** `seam` (#966 alone) *is* cert-clean in 3/3 reps and is the only arm that
> buys wall time (−4.9 ± 1.0 s), but it fails the net-positive bar on the other half of
> the metric set: its bound ledger over three reps is 4 looser (casctanks every rep,
> tls2 ×2, nvs05, tspn10) against 3 tiny non-reproducible tighter entries, and node
> counts rise (1329 → 1811). This is the `DISCOPT_CUT_INHERIT` shape again — sound, and
> genuinely better on the metric it was built for, while paying for it in the metric
> the solver's product actually is. **All three flags stay default-OFF.**

### 14b-qual. Retraction of §14b's soundness evidence — the oracle was 1/19 (2026-08-09)

> CLAUDE.md §11: a measurement that contradicts a claim I already published gets
> retracted in writing before anything else proceeds. This qualifies §14b above.
>
> §14b asserts "**Nothing is unsound** (`unsound=[]`, `incumbent_verification_failed=[]`,
> …)". The `unsound=[]` half of that was **not** a measurement over 19 instances. The
> panel's `reference_optimum()` read `python/tests/_optima.py` behind a bare
> `except Exception: return None` — §7's exact failure mode — and that module records
> 27 curated instances. A counted control over the panel's own 19 names
> (`old_oracle_covered`) returns **one**: `clay0303hfsg`. Every other instance's oracle
> arm was skipped, and the panel printed `unsound: []` regardless. The other soundness
> checks in the same function *did* fire on all 19 (bound-crosses-incumbent,
> incumbent verification), so §14b's soundness conclusion was never empty — but its
> bound-vs-oracle component rested on one instance's three arms per rep (9 comparisons
> over the three reps, counted) and was reported as though it covered all 19.
>
> **The claim survives re-measurement, and is now stated at its real strength.** The
> three saved artifacts were re-scored against `minlplib.solu` — the library-wide
> oracle — without re-running anything, since the cells already carry every arm's
> bound (`--rescore`, and the standalone
> `discopt_benchmarks/scripts/issue966_rescore_against_solu.py`):
>
> | | merged §14b | re-scored |
> |---|---|---|
> | instances with an oracle | 1 / 19 | **16 / 19** |
> | bound-vs-oracle comparisons | 3 per rep, 9 total | **44 per rep, 132 over 3 reps** |
> | violations | 0 | **0** |
>
> Tightest margin over all 132: `syn05hfsg`, −1.99e-09 — inside the 1e-4 relative
> tolerance and attributable to LP arithmetic, not a crossed bound. `bchoco06`,
> `bchoco07` and `bchoco08` are named in neither oracle and remain **uncovered**; they
> are reported, never counted as clean. §14b's verdict (all three flags default-OFF)
> is unchanged — that verdict turned on `cert_clean` and the bound ledger, not on this
> line.
>
> **Instrument fixed, not just the sentence.** `reference_optimum()` now consults
> `minlplib.solu` first and falls back to `_optima`; only `KeyError` (the one genuine
> "no oracle" outcome) is swallowed, so a missing `.solu` or a bad import crashes.
> `soundness()` returns `oracle_comparisons_executed` and `instances_without_oracle`,
> both printed, and the panel **exits non-zero** when it made zero oracle comparisons
> (§6) — the state that produced this retraction can no longer report success.

### 14d. #928: the interaction is a round that throws away the floor it holds (2026-08-11)

> §14b's verdict named the residual precisely — "the pair *LP yields on its deadline*
> x *round yields on its deadline* compounding into a node result that carries no
> adoptable bound at all; that is the thing to fix before either flag is
> re-panelled." It is fixed, and the mechanism turned out to be simpler and more
> general than "an interaction of two clamps".
>
> **The corpus cell does not travel, so the mechanism was probed directly.** contvar
> @ 20 s is wall-clock-shaped: on the container this work ran in, all four arms of
> the §14b attribution probe return the same bound (171244.81, 3 nodes) and the 287-node
> collapse does not reproduce at all. Chasing the cell would have measured the
> container. So instead: hand `solve_at_node` a `round_deadline` that is already
> spent — the state #966's clamp produces once the cold build has eaten the round's
> grant — and compare against an unclamped control, over the same 19 binding
> instances, in both `DISCOPT_LP_WARM_DEADLINE` arms
> (`scratchpad/issue928_round_cut_short_entry.py`, 114 counted cells).
>
> **16 of 114 cells return NO bound** where the control certifies one — bchoco06/07/08
> (spent and nearly-spent alike), hda, tls2 — and they return it as `uncertified`, not
> `time_limit`. **Both flag arms are affected identically**, so the loss is not the
> interaction of the two clamps: it is the *round* clamp alone, and the LP clamp only
> ever made it more reachable. The truncated build leaves a **0-row** relaxation which
> solves to LP optimality and which every certification route then declines (no NS safe
> bound; the conditioning/free-column guards refuse the vertex).
>
> **And the floor was in hand the whole time** (`scratchpad/issue928_floor_inventory.py`,
> 10 counted rounds). Every lost cell's truncated relaxation carries a valid finite
> `_objective_floor`:
>
> | instance | rows built | `_objective_bound_valid` | floor | unclamped control |
> |---|---|---|---|---|
> | bchoco06 | 0 / 134 | True | **-1.0** | -0.9999918 |
> | bchoco07 | 0 / 153 | True | **-1.0** | -1.0000000 |
> | bchoco08 | 0 / 190 | True | **-1.0** | -1.0000000 |
> | tls2 | 0 / 24 | True | **0.0** | 0.0 |
> | hda | 0 / 718 | True | **-172201.82** | -64675.25 |
>
> On four of the five the discarded floor is the control bound to within rounding. The
> fix is therefore not a new bound source — it is *reporting the one already computed*.
>
> **Shipped (both inside the opt-in flags' blast radius, no new flag).**
> 1. `_solve_at_node_impl` reports that box-interval floor whenever the round was cut
>    short (`_build_truncated`, or an LP that exited `time_limit`) and no route
>    certified anything, and takes `max(banked deadline dual, box floor)` on a deadline
>    exit — the two are not ordered a priori, since §14a measured the hda node LP
>    banking exactly `g(0)`, the box floor itself. Sound: the floor comes from the cost
>    columns of the same column box the LP is solved over, independent of which rows
>    were emitted, so it is below the node's true optimum however truncated the build;
>    `_objective_bound_valid` gates out the un-relaxable and the #248 garbage-wide cases
>    (a garbage floor would anchor the tree on a bound that never certifies — the
>    "sound but harmful" trade §14b measured).
> 2. The #966 round-admission check no longer declines the **ROOT** round. A branched
>    node always carries its parent's bound, so declining forgoes tightening only; the
>    root has no parent, and declining it leaves the tree with no bound source at all —
>    which is exactly the shape of §14b's contvar collapse (7 → 287 nodes, nothing ever
>    certified, `bound=None`). This is rule 1 of `_fb_stop`, applied where it was
>    missing: never skip while no valid bound is in hand.
>
> **Verification.** Post-fix re-run of the entry experiment: `LOST_BOUND_CELLS` 16 → 0,
> with a counted bound-vs-control control on every cell. Default-path
> bound-neutrality with all three flags OFF: **13/13 certifying instances byte-identical**
> in `node_count`/`objective`/`bound` against the pre-fix tree, marker-gated in both
> directions (`scratchpad/issue928_round_floor_neutrality.py` — the marker is
> `_cut_short_floor` in `_solve_at_node_impl.__code__.co_varnames`). Five mechanism
> tests in `python/tests/test_928_round_cut_short_floor.py` fail on the pre-fix tree
> and pass after; a sixth pins the default-path decline that must NOT change.
>
> **Oracle caveat, stated up front (§14b-qual's rule).** `minlplib.solu` is not
> reachable from this container — the network policy denies minlplib.org — so the
> curated `known_optima.toml` covers **1 of the 19** binding instances. The re-panel
> below therefore adds a **cross-arm primal ceiling**: every arm's verified incumbent
> bounds the optimum from above, so the best incumbent found by any arm in any rep is a
> sound ceiling for every other arm's bound on that instance. Both coverages are
> counted and printed, and a run making zero ceiling comparisons exits non-zero.
>
> **Re-panel: the wall verdict flips clean, the bound ledger flips clean, and the one
> residual is #966's — the flags still do NOT graduate.** 19 binding instances, 20 s,
> 3 reps, three arms interleaved per instance
> (`discopt_benchmarks/scripts/issue928_round_floor_panel.py`; raw
> `discopt_benchmarks/results/issue928_round_floor_binding20.json`;
> `COMPARISONS_EXECUTED=57`, `CEILING_COMPARISONS_EXECUTED=63`).
>
> | metric (cand vs base) | rep1 | rep2 | rep3 |
> |---|---|---|---|
> | overrun delta | **−94.4 s** | **−313.5 s** | **−16.7 s** |
> | total overrun base → cand | 169.4 → 75.0 | 367.4 → 53.9 | 67.2 → 50.5 |
> | bounds tighter / looser | 8 / 1 | 7 / 2 | 8 / 1 |
> | bounds lost / gained | 0 / 1 | 0 / 0 | 0 / 0 |
> | nodes base → cand | 501 → 823 | 615 → 877 | 537 → 851 |
>
> * **Net-positive: passes.** The delta is negative in 3/3 reps (mean −141.5, sd 153.9 —
>   large because rep2's base arm hit a 313 s severe mode, not because the sign is in
>   doubt) where §14b measured **+325.4/+68.5/+12.7**. The sign flip is gone.
> * **The bound ledger is now positive, not merely non-negative.** `lost_bound` is empty
>   in 3/3 — §14b's contvar `183632.766 → None` does not recur — and rep1 *gains* one
>   (clay0303hfsg `None → −1.23e-05`). The big movers are exactly the cut-short class:
>   hda `−2.07e13 → −124296.9`, tspn12 `183.33 → 192.92`, beuster `6352.06 → 17698.96`,
>   heatexch_gen2 `555767.8 → 578091.9`. Against 1–2 looser cells per rep, all tiny
>   (tspn05 178.1165 → 177.8928, tls2 2.4487 → 2.1000).
> * **Soundness: 0 violations**, over 63 counted bound-vs-ceiling comparisons plus the
>   2–3 curated-oracle comparisons per rep, plus the bound-crosses-incumbent and
>   incumbent-verification arms, which fire on every cell. Coverage is reported, not
>   assumed.
> * **`CERT_CLEAN=False` in reps 2 and 3, on one item: tspn12's incumbent.** The base
>   arm finds 282.24 (bound 183.33); seam and cand find none (bound 192.92). **This is
>   the seam's, not #928's**: `seam vs base` shows the same loss (rep3 adds tls2) while
>   `cand vs seam` loses **no** incumbent in any rep. The round budget declines the
>   rounds whose search trajectory happened to land that incumbent — the same shape as
>   §14b's casctanks bound collapse, one level over in the metric set.
>
> **Verdict: all three flags stay default-OFF.** Bar 1 is a hard gate with no slack and
> it fails, even though the failing item is a primal one owned by #966 and is paid for
> by a materially tighter dual bound in the same cells. The thing this issue names —
> the callee dropping the deadline, and then the round throwing away the floor it
> holds — is fixed and measured; what remains is #966's round-admission policy losing
> a primal trajectory, which belongs on that issue.

### 14e. #966: a short-granted round YIELDS instead of skipping — §14b's bound ledger root-caused and fixed; graduation still fails (2026-08-11)

> §14b's coupled panel failed on one thing: the `seam` arm (#966's two flags) bought
> wall time (−4.9 ± 1.0 s, cert-clean 3/3) and paid in the metric the solver's product
> actually is — 4 looser bounds against 3 non-reproducible tighter, node counts
> 1329 → 1811, casctanks collapsing `2.9098 → −56.5001` in every rep. Its closing
> sentence named the fix: *"a round that yields on its deadline must still be able to
> bank a bound, the way §14a taught an LP cut short to export its dual."* That is what
> this entry implements — after two hypotheses died on the way.
>
> **Base note (2026-08-11, after the merge with §14d).** Everything measured below
> was run on `aca13dd`, i.e. BEFORE §14d's cut-short floor and root-round exemption
> landed. The two changes are complementary — §14d makes a cut-short round *report*
> the box floor it already holds, this entry makes a short-granted round *run* in
> the first place (banking an LP point as well as a bound), and the merged code
> yields only on non-root nodes so §14d's rule-1 root exemption governs both. The
> panel numbers below therefore understate the merged tree, and the §5 verdict for
> the merged code needs its own panel run: see the residual note at the end.
>
> **§14d does not subsume this entry, measured on the merged base.** Re-running the
> A/B there (nvs05 @ 20 s, forced-admission regime) with §14d's cut-short floor
> present: base 3.5425 / incumbent 8.7320 / 39 nodes, **skip 0.6323 / 6.3870 / 77**,
> **yield 3.5067 / 8.7320 / 59** (38 yields counted). The floor rescues a round that
> RUNS and is cut short; it can do nothing for a round that never runs, which is why
> the skip arm still loses the bound and the incumbent on the merged tree.
> Flag-OFF bound-neutrality was re-verified against the merged base as well
> (13/13 byte-identical, markers both ways).

> **FALSIFIED (H1): the cheap tier is the incremental fast path.** A round the grant
> cannot afford could fall back to `_try_incremental_node` (patch + warm start, ~ms).
> Measured (`scratchpad/issue966_inc_scope.py`, 5/5 instances the flag hurt):
> `IncrementalMcCormickLP` is **out of scope on every one** — nvs05, tspn10, casctanks,
> contvar, tls2 all construct with `_inc = None`, and the whole-solve probes see
> `fast_path_hits = 0`. There is no incremental tier on this class.
>
> **CONFIRMED (H2): the #694 anytime build already is the cheap tier**
> (`scratchpad/issue966_truncated_floor.py`, 2 reps/instance). A build whose deadline
> is already spent emits zero constraint rows but still linearizes the objective, so it
> returns a valid weaker relaxation *and* the rigorous box-interval `_objective_floor`:
>
> | instance | full build | truncated build | full round | truncated-round bound |
> |---|---|---|---|---|
> | contvar | 0.39–1.83 s | **0.008 s** | 19.6–23.9 s | 87754.998 (full: 164927.75) |
> | casctanks | 0.06–0.16 s | **0.025 s** | 0.16–0.27 s | 0.0 (full: *no bound at all*) |
> | tspn10 | 0.18–0.91 s | **0.068 s** | 2.2–16.0 s | 0.0 (full: 161.16) |
> | nvs05 | 0.74 s | **0.002 s** | 0.93 s | 0.674 (full: −323.05) |
>
> Truncation is effective at the *build* and nowhere else, so a yield must skip the
> separation chain too (tspn10's truncated-build round still cost 1.85–1.94 s with
> separation on).
>
> **What the flag's skip actually cost** (`scratchpad/issue966_yield_vs_decline.py`,
> nvs05 @ 20 s, every round forced through the admission branch): a skipped round banks
> no bound **and no LP point**, and the point is what the spatial brancher and the
> primal heuristics consume:
>
> | arm | bound | incumbent | nodes | wall |
> |---|---|---|---|---|
> | base (flag off) | 3.5139 | 8.7320 | 29–39 | 20.9 s |
> | every round SKIPPED | 0.6842 | **523.69** | **1** | **4.1 s** (16 s of budget unused) |
> | every round YIELDED | 1.3529 | 8.7320 | 45 | 21.0 s |
>
> **The fix** (`DISCOPT_NODE_ROUND_BUDGET`, still default OFF). A round whose grant
> cannot cover the measured cold-build EMA now runs with `yield_round=True` —
> separation off, build truncated at the grant — instead of being skipped. Sound by the
> same argument as the truncation: dropping cuts and rows only enlarges the relaxed
> set. Shipped-code A/B (`scratchpad/issue966_yield_fix_ab.py`, same forced regime):
>
> | nvs05 @ 20 s | bound | incumbent | nodes |
> |---|---|---|---|
> | base | 3.5139 | 8.7320 | 39 |
> | skip (pre-fix) | 0.6323 | 6.9358 | 35 |
> | yield (shipped) | **3.5061** | **8.7320** | 59 |
>
> Second half: a yielded round that banks *nothing* must not leave its node holding the
> failure sentinel. The slot carries `_INFEASIBILITY_SENTINEL` when the per-node NLP
> failed and the LP round is what replaces it; leaving it hands the node to the Rust
> tree's bound-cut — a fathom with no proof, which `_nonrigorous_sentinel_fathom` turns
> into a *discarded global dual bound* (§14b's contvar `183632.766 → None` has exactly
> this shape). `_yield_keeps_node_open` imports `-inf` instead: the node stays open,
> floored at its proved parent bound, and nothing is decertified.
>
> **Flag-OFF bound-neutrality** (§5 regime 1): 13 certifying instances,
> `node_count`/`objective`/`bound`/`status`/`gap_certified` byte-identical against the
> pre-change tree, markers asserted in both directions (§8) —
> `scratchpad/issue966_neutrality.py`, `BOUND_NEUTRAL=True  COMPARED=13`.
>
> **Coupled panel re-run**, same script and instance list as §14b (19 binding
> instances, 20 s, 3 arms interleaved per instance, 2 reps;
> `discopt_benchmarks/results/issue966_yield_binding20_rep{1,2}.json`):
>
> | pair | rep1 | rep2 |
> |---|---|---|
> | total overrun, base | 104.9 s | 300.8 s |
> | seam − base overrun | **−60.6 s** | **−261.7 s** |
> | cand − base overrun | −53.1 s | −269.3 s |
> | seam bound ledger vs base | 6 tighter / 1 looser | 6 tighter / 1 looser |
> | cand bound ledger vs base | 11 tighter / 2 looser | 10 tighter / 2 looser |
> | `CERT_CLEAN` (cand vs base) | **True** | **False** (tspn12 lost incumbent) |
>
> §14b's two named casualties are gone: casctanks is *tighter* in both flag arms in
> both reps (no collapse), and contvar keeps a finite bound in `cand` (180782.86 →
> 171244.81, sound) instead of losing it. The severe modes the base arm still hits are
> what the overrun deltas are made of — heatexch_gen3 base 210.1 s (10.5×) vs seam
> 21.8 s in rep2, bchoco08 base 86.2 s (4.31×) vs 21.0 s, tspn12 base 57.8 s (2.89×)
> vs 20.8 s in rep1 — each with an equal or *tighter* flag-arm bound.
>
> **Verdict: the flags stay default-OFF.** §14b's failure mode is fixed (the bound
> ledger is now positive and the wall win is large and reproducible), but §5 bar 1 is
> per-run and rep2's graduation pair is not cert-clean: tspn12 loses its incumbent
> (rep1 lost tspn10's in the `seam` arm). Lost incumbents are the residual, and they
> are not reproducible rep-to-rep — which is itself the signal that the *anytime*
> character of a yielded round is now trading primal luck, not bound quality.
>
> **Two honest limits on this measurement, both environmental.** (1) It ran in a
> container where POUNCE lacks the tape NLP evaluator, so every cell used the JAX
> evaluator; absolute walls and even base bounds differ from §14b's machine
> (casctanks base is −90.1786 here vs 2.9098 there), so this is the same panel on a
> different machine, not a reproduction of §14b's cells. (2) `minlplib.solu` is not
> reachable here, so oracle coverage was **1/19 instances (3 comparisons)** — the very
> state §14b-qual retracted a claim over. It is declared explicitly
> (`DISCOPT_MINLPLIB_SOLU=none`, recorded as `solu_oracle` in every artifact) rather
> than swallowed, and the panel's other soundness checks (bound-crosses-incumbent,
> incumbent verification) fired on all 19 × 3 cells with `unsound=[]`. **No soundness
> claim over the corpus may rest on these two runs**; re-run on the benchmark machine
> with the .solu oracle before graduating anything.
>
> **Residual, and how it meets §14d.** §14d's own verdict ends "what remains is #966's
> round-admission policy losing a primal trajectory, which belongs on that issue" —
> the same lost-incumbent item this panel's rep2 failed on (tspn12), from the other
> side. Yield mode is the candidate treatment for exactly that residual: an admission
> policy that runs a weaker round instead of discarding it keeps the primal
> trajectory alive (nvs05's incumbent survives at its base value where a skip lost it
> 8.73 → 523.69). Whether it *does* on the corpus is unmeasured on the merged base —
> both changes were panelled separately, each against `aca13dd`. The graduation panel
> owed to #966 item 3 must now be run once, on the merged tree, on the benchmark
> machine.

## 15. #956 envelope outward rounding: the defect is real, but it is NOT what drives `n_undecided` (falsified 2026-08-08)

> **The defect (confirmed).** The McCormick row generators in
> `bnb/mccormick_patch.rs` did no outward rounding, so an envelope row could cut a
> point EXACTLY on the graph of the term it relaxes: the rhs is a cancelling
> combination of box-endpoint quantities (`slope*x0 - f(x0)`) while the auxiliary
> bound is an independent rounding of the same quantity. Entry experiment, sweeping
> all four generators over ten orders of magnitude and evaluating `(x, f(x))`:
>
> | family | worst residual | vs 1 ulp of the row magnitude |
> |---|---|---|
> | cubic monomial | 6.4e+1 | ~0.8 |
> | affine square | 1.3e-1 | ~1.0 |
> | affine-form product | 2.0e-3 | ~1.0 |
> | square monomial | 1.2e-4 | ~0.9 |
> | bilinear | 9.5e-7 | ~0.4 |
>
> Kill criterion was "worst < 1e-9" (ordinary LP tolerance); it missed by nine orders
> of magnitude. A cubic lift needs a box of only `~5e3` to cut its own graph by
> `6.1e-5`, and the resulting node LP has no feasible point at all
> (`corner_pinned_cubic_node_lp_is_solvable` pins this).
>
> **FALSIFIED: this is not the mechanism behind #956's headline measurement.** The
> issue reports `nvs20: n_undecided=2056 over 4192 kernel nodes` (49%) and proposes
> `n_undecided` as the net-positive metric. It does not move:
>
> | arm | undecided / nodes | fraction | bound |
> |---|---|---|---|
> | guard ON | 407 / 885 | 46.0 % | 225.342 |
> | guard OFF (legacy) | 413 / 904 | 45.7 % | 224.858 |
>
> Sweeping the guard size settles it: at 1e6 ulp (2.2e-10 relative) the rate is
> *unchanged* (431/860); only at 1e10 ulp — a **2.2e-6 relative** relaxation, a
> million times larger than any envelope rounding can explain — does it collapse to
> 1/1420, and then the bound degrades 225.34 → 209.55. Two further causes were tested
> and excluded: propagation (43 % undecided with `run_propagation=False`) and OBBT
> (`run_obbt` defaults false on this path, so it never ran). A conflict-localizing
> probe — re-solving each undecided node LP with only the rows relaxed, then only the
> column bounds relaxed — leaves ~2/3 of them `Numerical` even at 1e-6 relative.
>
> **Standing conclusion.** `nvs20`'s undecided nodes are a **simplex robustness**
> problem on a 712x912 node LP, not an envelope-rounding problem. The lever for that
> counter is in `lp/simplex` (phase-1 Farkas certification and conditioning on the
> assembled node LP), not in the relaxation. #956's fix stands on its own invariant —
> a relaxation must contain the graph of what it relaxes — and must not be credited
> with, or judged by, the `n_undecided` counter.
>
> **Panel (CLAUDE.md §5).** Corpus-wide, 119 in-repo instances, ON vs OFF: only **21
> ever reach the native kernel**, the sole code path the flag exists on. On those 21
> at a 30 s budget the panel is **cert-clean** — 0 incorrect, 0 bounds above a
> reference optimum, 0 certification regressions, 0 objective drift, flag firing on
> 17/21 rows — with 15 of 21 bound deltas at `1e-13`–`1e-15` relative (the guard's
> designed cost) and the remaining 6 mixed in direction under a wall-clock budget.
> **Not net-positive**: `n_undecided` 1636 → 1559 (−4.7 %), node count +0.1 %, bounds
> better on 2 / worse on 4. The 5 s corpus arm flagged 2 certification regressions and
> 4 objective drifts; an **ON-vs-ON control** (identical configuration, run twice)
> reproduced the same two regressions and a *larger* nvs20 spread (10.5 vs 7.4
> absolute), so those flags are wall-clock noise, not flag effects. Three of the six
> flagged instances never call the kernel in either arm and so cannot be affected at
> all.
>
> **RETRACTION (2026-08-09): the flag ships default-OFF, and the claim that it is
> merely "neutral" was wrong.** An earlier revision of this section argued for
> default-ON on the grounds that the guard repairs an invariant and was only
> bound-neutral. A better measurement — the interleaved-replicate method this repo
> already validated for exactly this situation (`solver.py`, #902: `max_nodes` is
> unusable because `node_limit` routes the kernel back to the Python path, so the
> arms would compare OFF against OFF) — shows the guard is **harmful**, not neutral:
>
> | instance | ON bound (3 reps) | OFF bound (3 reps) | verdict |
> |---|---|---|---|
> | nvs17 | -1333.79 ± 4.8 | -1308.60 ± 1.2 | REGRESSION 3/3 |
> | nvs19 | -5841.67 ± 130 | -5679.50 ± 30 | REGRESSION 3/3 |
> | nvs20 | 225.342 ± 0 | 225.428 ± 0 | REGRESSION 3/3 |
> | nvs23 | -25667.3 ± 25 | -25570.6 ± 9.3 | REGRESSION 3/3 |
> | nvs24 | -171599 ± 600 | -170776 ± 100 | REGRESSION 3/3 |
> | tanksize | 1.25788 ± 9.4e-5 | 1.25823 ± 2.1e-4 | REGRESSION 3/3 |
>
> 6/6 decisive instances regress in 3/3 replicates, outside the replicate spread;
> `nvs20` has **zero** spread in both arms, so it is deterministic, not noise. And on
> `ex1252` under the #707 reform flags — *the configuration #956 was filed about* —
> the guard makes the counter the issue proposed measurably WORSE:
>
> | arm | undecided | fraction | nodes | bound |
> |---|---|---|---|---|
> | ON | 5222 / 6388 | **81.7 %** | 6388 | 12658 |
> | OFF | 8554 / 15456 | 55.3 % | 15456 | 20520 |
>
> **Mechanism, and it is not what the issue assumed.** It is not build cost — the
> guarded relaxation build is if anything faster (median 6.09/6.15 ms ON vs
> 6.18/7.00 ms OFF on nvs20, interleaved). It is not root-relaxation weakening on
> most instances either: root bounds move only ~6e-14 relative on nvs17/19/23/24
> (nvs20 is the exception at 1.8e-6, because the guard is sized relative to the ROW
> and nvs20's rows are ~1e10 against an objective of ~87). What happens is that a
> uniformly *looser* relaxation prunes slightly less at every node, the trees
> diverge, and under a fixed wall-clock budget the bound lands lower — which is why
> the direction is systematic rather than 50/50. On ex1252 the loosening also makes
> node LPs *more* degenerate, so a larger share come back undecided. That inverts
> the issue's premise: those LPs are not unsolvable because rows cut their own
> graph, they are unsolvable because they are ill-conditioned, and loosening them
> makes conditioning worse.
>
> So this is the `DISCOPT_CUT_INHERIT` case exactly as §5 describes it — sound but
> harmful — and the flag stays **OFF**, with the measurement recorded.
> `DISCOPT_ENVELOPE_OUTWARD_ROUND=1` opts in. With it off, `outward_slack` is
> identically `0.0` and `widen` is the identity, so all three engines are bit-for-bit
> the pre-#956 arithmetic; the invariant tests opt in explicitly rather than
> asserting a configuration that does not ship.
>
> **What would graduate it.** Not a bigger guard — a *cheaper* invariant. The guard
> is currently sized by the row's whole term magnitude; sizing it by the actual
> cancellation in each rhs (which is what genuinely needs repair) would be far
> smaller on well-scaled rows and might cost no bound at all. Alternatively, repair
> only the rows that demonstrably cut their own graph rather than all of them.
>
> **The Python twin is now closed too (2026-08-09).** `uniform_relax._emit_1d` /
> `_emit_mccormick` and `incremental_mccormick`'s generators carry the identical
> guard, behind the same flag. The constraint that shaped it: `_validate` compares
> the two engines through `_rowset`, which rounds each rhs absolutely to 6 decimals,
> so a guard applied to one and not the other — or computed from different
> intermediates — silently drops the incremental fast path to `ok=False`. The guard
> is therefore a pure function of quantities all three engines hold, computed once in
> `_relax/outward_rounding.py` and mirrored term-for-term in Rust. Verified: monomial
> and bilinear rows are BIT-IDENTICAL across the two Python engines, and the
> pre-existing affine-square divergence is unchanged (1265 mismatches, worst |delta|
> 1.133e-01, identical with the guard on and off). The invariant now holds on the
> Python generators: 1 950 000 comparisons, worst residual -3.3e-15, previously
> +1.3e+5.
>
> **Two defects in the Rust-only first pass, both found by doing the Python side.**
> `widen` sized both ends of an aux interval by the larger end's magnitude (the
> enclosure of `x**5` over [-18.3,-0.64] is [-2.06e6,-0.106], so the small end moved
> 7.3e-9 — a 7e-8 relative widening); and `bounded_mag` zeroed anything past the
> `1e20` sentinel, which also zeroed legitimately large DERIVED values — `x**3` over
> a box reaching 9e6 encloses 7.3e20, whose ulp is 1.3e5, left entirely unguarded.
> The sentinel means "this BOX is unbounded" and is now tested on box endpoints only.
>
> **A pre-existing gap this work exposed, worth its own issue.** The spatial path
> cannot certify infeasibility of `x*y >= c, x + y <= 1` over `[0,1]^2` for ANY `c`
> tested — 0.3, 0.45, 0.49, 0.55, 0.6, 0.75, 1.0, 1.5, 2.0 all run ~12 000 nodes to
> the time limit in BOTH arms. `test_debug_adversarial`'s infeasible fixture passed
> only because `c = 0.5` puts the root relaxation's feasible set at exactly one
> vertex — `(0.5,0.5,0.5)` satisfies every McCormick facet with equality — so the
> verdict came from whichever way that razor-thin LP rounded, and the solver closed
> it in 1 node without ever branching, contradicting the fixture's own docstring.
> The fixture now uses a model whose verdict is deterministic in both arms.

### 15a. Retraction and graduation: the "harmful" verdict on #956 was noise, and the guard ships ON (2026-08-09)

Everything in §15 above marked as evidence that
`DISCOPT_ENVELOPE_OUTWARD_ROUND` is *harmful* is **retracted**. Both measurements
were re-run on the current tree after the #956 T3′ fix (a proven-empty region can
now be fathomed without an incumbent) and neither survives.

**The 6/6-regressions table was noise, and the missing piece was a control.** That
table has no arm in which the two builds are known to be identical, so it had no
way to distinguish a real effect from run-to-run variation. The T6 panel supplied
one: comparing this branch against `origin/main` on six instances where the only
differing code path *provably never executes* (`TreeCertInfeasPrunes = 0` on all
six), the same harness still reported "WIN 3/3" for one instance and "REGRESSION
4/7" for two others, with bound spreads of 0.1–0.7 % at `time_limit=20`. That is
the noise floor. Re-run against it, the guard's own A/B is a wash: 3 identical, 1
win (tanksize, every replicate), 2 unresolved, 2 "regressions" at 2/3 — every one
of them inside the floor. `nvs20`'s "deterministic, not noise" reading also fails:
it is now *identical* in both arms.

**The ex1252 undecided-fraction table can no longer be measured at all.** That
configuration does not route through the native spatial kernel any more — the
panel's wrapper counts 0 kernel calls for it, while counting 21 elsewhere in the
same run, so the probe is live and the answer is real. Across the 21 corpus
instances that do reach the kernel, `n_undecided` is **0 in both arms** over
12 636 (ON) / 12 255 (OFF) kernel nodes. There is no undecided fraction left for
the guard to worsen. The mechanism story §15 built on that table — "loosening
makes conditioning worse, so more LPs come back undecided" — has no surviving
measurement behind it and should not be cited.

**Cert-clean panel, ON vs OFF, one build, 119 instances:** 149 executed
assertions, **0 false bounds, 0 false objectives, 0 false infeasibles, 0 new
errors**. The single flagged certification difference (`nvs12`) does not reproduce
— 6/6 interleaved replicates return `optimal`, 231 nodes, bound −481.2 in both
arms.

**Graduated default-ON.** §5's net-positive bar exists to keep sound-but-useless
*performance* machinery off the default path. The outward-rounding guard is not
that — it is the repair for the reported defect (unguarded generators cut
`(x, f(x))` out of their own envelope, a route to a false bound; six Rust
regression tests fail with `=0`), and its cost is not measurable above the noise
floor. §1 governs: correctness before performance. `=0` remains the opt-out and
the legacy arithmetic behind it is untouched. §15's "what would graduate it"
paragraph — a cheaper, cancellation-sized guard — is still the right *next*
refinement, but it is no longer a precondition for shipping.

**Also closed here:** §15's last paragraph called the `x*y >= c, x + y <= 1`
non-certification "a pre-existing gap worth its own issue". It was fixed instead,
in this branch: the tree pruned only on `lower_bound >= incumbent`, and with no
incumbent that test is never true, so every certified-empty node was branched
rather than fathomed. It now returns `infeasible` in **1 node** for every `c` from
0.3 to 2.0, against ~12 000 nodes to the time limit before.

### 15b. #956 T2′: the bound excursions are authored by a drifted `x_B` — and repairing that does not reduce them (2026-08-09)

Recorded here because it is a **negative result about the LP engine**, and §15's
cost model is where those belong.

The primal loop maintains `x_B` incrementally and re-derives it exactly only on
the ≤48-update refactorizations. The Harris ratio test reads that estimate to pick
the leaving variable and the step, so a drifted estimate authorises a step that is
infeasible in the values the basis actually holds — and no later refresh repairs
it, because a refresh corrects `x_B`, not the basis. Sweeping an exact-refresh
cadence `K` on `nvs20` moves the phase-1 handoff violation rate monotonically over
a 30× range: **50.3 % (K=0) → 28.1 % (16) → 21.8 % (8) → 14.9 % (4) → 10.1 % (2) →
1.7 % (K=1)**. EXPAND is excluded independently: suppressing it on every solve
moves the rate 49.7 % → 48.2 %, and 97 % of the violations exceed its per-pivot
ceiling by over 100× with **none** at or below it.

**The falsification.** Driving that rate to 1.7 % barely touches the failures it
was supposed to explain: `LpAuditBoundsFail` 788 → 764, `LpVerdictNumerical`
864 → 856. So a box-infeasible phase-1 handoff is real but is **not** what makes
node LPs come back `Numerical`. Any future work that proposes to cut the
`Numerical` population by fixing primal feasibility should treat this as settled
and look elsewhere (discopt#364's class).

**Not shipped, and why.** The cadence is sound (it only replaces an estimate with
the value the basis already holds — pinned by
`xb_refresh_cadence_cannot_move_the_optimum`) but not net-positive under a
wall-clock budget: the extra ftran costs throughput, and fewer nodes in the same
20 s means a lower bound. K=1 is 2 wins / 4 regressions (nvs19, nvs23, nvs24 at
4σ–9σ outside the replicate spread); K=16 is 2 wins / 2 regressions / 2 unresolved.
`DISCOPT_PRIMAL_XB_REFRESH` therefore defaults to `0` and
`DISCOPT_SIMPLEX_NO_EXPAND` to off — kept as the control arms, since eliminating
drift or suppressing EXPAND is the only way to judge a future ratio-test
hypothesis, and each is pinned by a test rather than left as dead configuration.

One measurement worth keeping for CC-style costing: on `nvs20` at K=1 the engine
performs 92 116 extra ftrans over a 20 s solve and still completes 973 nodes
against 902 at K=0 — the exact-`x_B` refresh is far cheaper per pivot than the
node-level work around it, so the throughput cost that decides against it is small
and instance-dependent, not structural.

## 16. #1008 LP throughput: the gap is per-iteration linear algebra, and six in-repo levers are falsified (2026-08-12)

**Claim under test.** The in-house simplex is 8.7x–29x slower than HiGHS on
identical LPs (issue #1008, measured on QPLIB_1157's root relaxation:
`rlt=0 rows=3273 highs=0.034 s in-house=0.292 s`, `rlt=1 rows=3937
highs=0.231 s in-house=6.696 s`). Panel throughout: 18 relaxation LPs captured
from the spatial B&B root on manifest-selected continuous nonconvex QPLIB
instances (`m` 2550–8000), 45 s per-LP limit, arms interleaved *within* each
repetition, `uptime` recorded per run.

**Entry attribution (`samply --rate 999`, QPLIB_1157 `rlt=1`, `m = 3937`).**

| region | share |
|---|---:|
| `FeralLU::factorize_sparse` | 59.5% |
| — numeric `SparseLu::factor` | 45.7% |
| — symbolic `SparseLuSymbolic::analyze` | 13.5% |
| Forrest–Tomlin `update` | 18.7% |
| ftran / btran | 16.4% |
| pricing + ratio test | 1.7% |

Iteration counts: **in-house 4965 pivots vs HiGHS 2153 — 2.3x the pivots but
12.5x the time per pivot.** Pricing and the ratio test, the issue's named
suspects, are 1.7% of wall combined; Devex pricing is already present in both
loops. This is the binding decomposition: the gap is *per-iteration linear
algebra*, and any future attempt that starts from the pivot rule is starting in
the 1.7%.

**Falsified levers.** Each was pre-registered with a kill criterion before
implementation.

| lever | outcome |
|---|---|
| refactorization cadence (`updates >= 48`, constant in `m`) | median 1.12x at interval 100/200, and QPLIB_0911 goes 1.9 s `optimal` → 47 s `iter_limit` |
| LU threshold pivoting (`u = 0.1`) to cut fill | fill −2% to −18%, wall flat; `u = 0.5` and `u = 0.01` both regress QPLIB_0911 to `iter_limit` |
| *is there any fill headroom at all?* | **no** — SuperLU/COLAMD on the same 12 final bases is median **0.94x**; feral's factor is already smaller on 8 of 12. The planned maximum-transversal work was cancelled on this measurement |
| symbolic-ordering reuse (`DISCOPT_LU_SYMBOLIC_REUSE`) | reuse rate 77.2% (1016/1316), so the mechanism operated — median **1.009x** vs a 1.05x bar, plus two `optimal` → `iter_limit` regressions. Objectives clean (0/11 pairs above 1e-9) |
| dual-loop Harris stability pass (`DISCOPT_LP_DUAL_HARRIS`) | wall median **0.999x** (0.774x–1.228x), median Δiter **−0.3%** vs a −5% bar, fires on only 10/18, and regresses QPLIB_1745_rlt1 `optimal` (42.5 s) → `iter_limit` |

Both flags were **deleted**, not shipped default-OFF (CLAUDE.md §3, no dead
flags) — the `DISCOPT_CUT_INHERIT` outcome with a status regression on top.
Retraction (§11): an earlier "roughly 1.10x expected from ordering reuse"
estimate is withdrawn.

**Phase split, the one artifact kept (PR #1012, bound-neutral instrumentation).**
`Phase::LuSymbolic`/`LuNumeric` plus `LuSparseFactorizations`/`LuBasisNnz`/
`LuFactorNnz` decompose the 59.5% bar over the 18-LP panel: numeric ≈**50%** of
total LP wall (18%–74%), symbolic ≈**11%** (2.7%–25.5%), everything else
(ftran/btran + FT update) ≈**38%**.

**Where the residual lives — and it is not in this repository.** feral's numeric
kernel is a median **2.1x** slower than `scipy splu` on the engine's own final
bases (n=18, min 0.6x, max 4.1x, biased in feral's favour), and at ~50% of wall a
*perfect* numeric fix is worth at most `1/(0.5/2.1 + 0.5) = 1.36x`. The other
≈38% is ftran/btran/FT-update, and feral's `src/lu/sparse_solve.rs` implements
these as **dense-vector loops over all `m`, not hyper-sparse** (Hall & McKinnon)
— on `m ≈ 4000–8000` bases with single-digit-nnz right-hand sides that is the
textbook order-of-magnitude case. So ≈88% of per-pivot cost is external to
discopt. **Binding conclusion: no in-repo scheduling change (cadence, ordering,
pivot threshold, ratio-test stability) moves this gap.** Closing #1008 requires
hyper-sparse triangular solves and a faster numeric kernel *in `feral`*, or a
different LU backend — a scope decision, not a tuning exercise.

**Two methodological notes worth generalizing.**

1. *Iteration counts on time-limited rows measure throughput, not convergence.*
   On a row that hits the limit in both arms, **fewer** iterations means
   **slower** per iteration. The dual-Harris panel's headline "−20% iterations"
   on QPLIB_1451_rlt1 is a 20% throughput **loss**. This is the most attractive
   misreading available in any deadline-capped A/B.
2. *A single pivot-path change is not an effect size.* One repivot in 6121 pivots
   moved QPLIB_1619_rlt1's wall by 1.23x. Cells in these panels are only
   interpretable in aggregate.

**Separable finding (issue #1013).** Five *independent* rounding-level
perturbations of the dual pivot path (refactor interval 100 and 200; LU pivot
threshold 0.5 and 0.01; ordering reuse) each drive QPLIB_0911's root LP from 1279
pivots / 1.9 s `optimal` to >6000 pivots / >45 s `iter_limit`, with
`DualDegeneratePivots` = 553/1279 and `DualStallTrips` = **0** throughout — the
warm-stall guard cannot fire on a cold dual solve. The dual-Harris pass clears it
(46.2 s `iter_limit` → 4.4 s `optimal`, 10.5x) even though it is corpus-neutral,
which is why the mechanism is recorded there rather than discarded.

## 17. #1004 GDP primal: the "~80% false-infeasible" rate is a property of the start *sampler*, not of the constructor (falsified 2026-08-13)

**Claim under test.** Issue #1004: `one_hot_config_subnlp` "rejects ~80% of
genuinely feasible configurations" because it solves **one** start per candidate
configuration. Evidence given: with the integers pinned to a known-feasible
configuration on `syngas`, 12 of 67 starts (B1) and 2 of 6 (#993 C2) produced a
feasible point.

**Entry attribution, before any clock.** The constructor does not draw its start
from a family. At a fixed configuration its seed is `clip(0, lb, ub)` on every
continuous slot plus the candidate configuration on every one-hot and residual
binary — a function of the model and the candidate alone (`x_relax` survives only
in *general* integer slots outside every group, which on `gdplib_small` means
`modprodnet` and nothing else). A detection rate obtained by sampling starts
measures the sampler. Both cited probes sampled.

**E1 — detection panel, all 12 `gdplib_small` models, plus a deep second pass on
the three whose first pool held no feasible configuration: 12,180 executed
feasibility tests.** Three arms per configuration: **Z** the constructor's own start, **X**
the relaxation point's continuous slots, **R** 8 stratified random starts.
Feasibility oracle = "any arm succeeded", so it is symmetric across arms. The
configuration pool deliberately excludes dive-derived configurations from the
verdict table: `one_hot_config_dive` accepts by trying the zero start *first*, so
a dive-sourced witness set is enriched with exactly what arm Z can already solve —
a bias that sank this probe's first version and forced the rebuild.

| arm | detection |
|---|---|
| Z — the constructor's start | **192/193 (99%)** |
| X — relaxation-point start | 186/193 (96%) |
| R — stratified random start | 981/1544 (64%) |
| **Z, restricted to configurations proven feasible *without* it** | **188/189 (99%)** |

The deep pass — dive disabled, so every pooled configuration comes from a channel
that never consults the zero start — adds 9 feasible configurations out of 915
sampled (2 in 460 on `small_batch`, 1 in 447 on `cstr`: the rare-event regime is
real) and the constructor's start solves **9 of 9**. Combined: **201/202**.

`batch_processing` is the mechanism in one row: **64/64** for the constructor's
start on the same 64 configurations where **0/512** random starts succeed. A
sampling probe on that model would report 0% and conclude the constructor rejects
everything.

**E2 — the escape hatch (restart cost), 420 timed solves across two arms.** The
issue's own budget argument (`(1−(1−p)^k)/(k·p) ≤ 1`) flips sign only if starts
2..k on an already-built sub-problem are materially cheaper than start 1. The
same-start control — vary nothing but repetition — measures **0.967 / 0.954 /
1.026 / 1.010 / 1.005** on small_batch / cstr / spectralog / batch_processing /
gdp_col. A restart costs what the first solve costs; `subnlp` shares its evaluator
across every plan already and retains nothing per configuration.

The different-starts arm carries the trap worth generalizing: `batch_processing`
reads **0.018** there (271 ms → 4.9 ms), which looks exactly like the escape
hatch. Those are the 0/512 random starts *failing immediately*. **A ratio below 1
in a multistart timing arm tracks how fast a start fails, not how cheap a restart
is** — the two are indistinguishable without a same-start control, and the control
for that model is 1.010.

**Break-even, at the measured `p = 0.995`.** With restart cost ratio `ρ`, `k`
starts per candidate cover `B/(1+(k−1)ρ)` candidates and yield
`(1−(1−p)^k)/[(1+(k−1)ρ)·p]` relative to single-start: break-even needs `ρ ≤
0.52%` at `k = 2` (0.26% at `k = 3`, 0.13% at `k = 5`). At the measured `ρ ≈ 1.0`,
`k = 2` yields **0.50×** — it halves the answer rate. Even a restart costing 10%
of a first solve loses (0.91×). **Binding conclusion: no multistart-per-candidate
ships; the single-start design is correct and the margin is not close.**

**Retraction (§11).** #1004's headline is withdrawn — the B1/C2 measurements stand
as measurements, the inference to the constructor does not. Nothing here says
`zero_start` is *optimal*: `water_network` costs it 1 of 7 configurations and
`gdp_col`'s dive pool 2 of 5 (where the relaxation-point start gets 5/5). The
union of two starts would detect more, at exactly the coverage cost the arithmetic
above rejects.

Full record and artifacts: `docs/dev/data/issue1004-gdp-config-start-detection.md`.
Pinned by `python/tests/test_issue1004_gdp_config_start.py` (start is
relaxation-point independent; each candidate tested exactly once; the wave's
`_WAVE_SOLVE_CAP` stays a *candidate* cap) — all three mutation-checked.

## 18. #1013 dual degeneracy stall: both escapes are unreachable, and the fix is the cold hand-off (2026-08-13)

**Claim under test.** Issue #1013: a rounding-level perturbation of the dual
pivot path multiplies the iteration count several-fold and turns `optimal` into
`iter_limit`, while `DualStallTrips` reads 0 through 43% degenerate pivots. Its
suggested direction: instrument the ratio test, re-land #1008's dual Harris pass
*scoped to the stall*, and make the stall detector able to fire.

**Environment caveat, first.** `QPLIB_0911` — the instance the issue is written
around — is unreachable here: the `~/Dropbox` MINLPLib/QPLIB snapshot is absent,
`qplib.zib.de` is blocked by the network policy, and `scratchpad/i1008/lps/*.npz`
was never committed. The issue's headline cell (1279 pivots → `iter_limit`; the
10.5x Harris recovery) was **not** re-measured and is neither confirmed nor
contradicted below. The panel is built instead from the vendored corpora: 102
root relaxations from all 9 in-repo QPLIB instances and all 68 in-repo MINLPLib
`.nl` instances at `rlt_lineq` off/on, of which 100 have a dual-feasible slack
start (`scratchpad/i1013/`, `FINDINGS.md`).

**Entry measurement — the escapes are not merely quiet, they are unreachable.**
Over all 100 LPs: `DualStallTrips` = **0** and `DualBlandActivations` = **0**, on
every single LP, including cells that are 98.7% degenerate and exhaust their
budget. Bland's rule engages at `2·(n+1)` consecutive degenerate pivots (58 194
on the worst cell) and the F2 guard at the size-derived pivot cap (~10⁶). This
generalizes the issue's point 3 past its instance: on lifted relaxations the dual
loop has **no** anti-degeneracy escape at all.

**The mechanism is not the hypothesized tiny pivots.** Per-pivot trace
(`DISCOPT_LP_DUAL_TRACE=1`, new) on `QPLIB_3815_rlt1`, 8192 pivots: 98.6%
degenerate, chosen `|pivot|` median **exactly 1.0** (min 1.1e-2, max 4.6e2),
**zero** pivots below 1e-4, and the primal step is never 0. The degeneracy is
*dual* — `d_q ≈ 0` because a lifted relaxation's objective is sparse — so a
stability tie-break on `|α_rj|` has nothing to discriminate.

**Falsified levers** (100-LP panel, arms interleaved within each rep, per-LP
20 s limit; each pre-registered against a status-regression kill criterion).

| lever | outcome |
|---|---|
| dual Harris pass, **armed only inside a degeneracy stall** (the issue's ask) | fires on 22/100, wall median **0.995x**, iteration median **0**, and regresses `tspn10_rlt1` `optimal` → `iter_limit`. Same verdict as #1008 on a different corpus |
| Bland's rule at a *reachable* run length (512) | fires on 8/100, median 1.007x, regresses `tspn10_rlt1` the same way |
| a second progress measure (bail only if the total primal infeasibility is *also* flat) | on every LP traced, `max_noprog == max_run` exactly — the primal term never reset a counter the degeneracy test had not already reset. No discriminating power; removed rather than shipped as an untested branch |

**What ships.** `SimplexOptions::dual_stall_patience` (default **2048**,
`DISCOPT_LP_DUAL_STALL_BAIL=<n>` overrides, `=0` disables): after that many
consecutive degenerate pivots the warm loop returns `None`, i.e. the caller's
cold two-phase primal — the action every other difficulty in this loop already
takes, and one that self-verifies its own verdict. The threshold separates two
non-overlapping measured populations: every LP whose warm loop converges peaks at
a **902**-pivot run (median 120); every cell that does not converge runs
**≥ 1274**.

**Graduation panel (2 reps, `off` vs default).**

| gate | result |
|---|---|
| unchanged cells | **98 / 100** identical status *and* identical iteration count |
| status regressions | **0** |
| status improvements | **1** — `QPLIB_3814_rlt1` `infeasible` → `optimal` |
| objective drift on optimal/optimal | **0.00e+00** (n=96) |
| wall, LPs ≥ 50 ms | 0.96x–1.20x; the two cells where it fires gain 1.13x and 1.20x |
| wall, LPs < 50 ms (83 of 100) | 0.74x–1.47x spread at **identical iteration counts** — sub-millisecond noise, not effect |

**Tree-level differential panel.** Every vendored `.nl` with a recorded optimum
(16 instances, 60 s each, `scratchpad/i1013/tree_panel.py`), default vs off: 96
assertions (no bound past its reference optimum, no incumbent beyond it, no
certification or status regression), **0 issues**, and objective, bound and node
count **bit-identical on all 16** — the bail does not fire in these trees, whose
longest degenerate runs are 47–87 pivots. `pytest -m smoke` (1008 passed),
`pytest -m slow python/tests/test_adversarial_recent_fixes.py` (10 passed) and
`cargo test -p discopt-core` (604 passed) are green.

**The `QPLIB_3814_rlt1` cell is why this is not only a throughput issue.** On the
default path that LP returns **`infeasible`** after 5543 pivots (3352 of them one
degenerate run). SciPy/HiGHS returns `optimal` at 0.238394628159; every perturbed
arm of our own engine returns `optimal` at 0.238394628195; the returned point
satisfies every row and bound to 2e-8; an elastic LP (`min t` s.t. `Ax − t ≤ b`)
returns `t* = 0.0`. The certificate that decides it turns on `bᵀy = 3.0e-8`
against a term magnitude `Σ|b_i·y_i| = 600` — a relative margin of **5e-11** —
tested against a Neumaier–Shcherbina margin, `1e-9·(1+|bᵀy|+Σ|boxmax|)`, built
from *result* magnitudes rather than accumulation magnitudes. **That is a
separate defect and is filed separately** (the bail only stops the stalled warm
loop from being the thing that decides it; it does not repair the margin).

### 18a. Re-measured on the post-#1017 base: the status improvement was #1017's (2026-08-13)

`main` merged #1019 (the Farkas accumulation-margin fix for #1017) while this
branch was open. That fix repairs the certificate that produced the
`QPLIB_3814_rlt1` false `infeasible`, so on the merged base **that LP returns
`optimal` with the stall bail OFF as well as ON** (obj `0.23839462819531176`,
identical). The "1 status improvement" this section credited to the bail is
therefore **#1017's result, not this mechanism's**, and the claim is withdrawn
(CLAUDE.md §11).

Panel re-run on the merged base (100 LPs, 2 reps, `scratchpad/i1013/postmerge_panel.jsonl`):

| gate | pre-merge base | post-#1017 base |
|---|---|---|
| unchanged cells (status *and* iterations) | 98 / 100 | **99 / 100** |
| status regressions | 0 | **0** |
| status improvements | 1 (`QPLIB_3814_rlt1`) | **0** — the cell is now `optimal` in both arms |
| objective drift, optimal/optimal | 0.00e+00 (n=96) | **0.00e+00** (n=97) |
| cells where the bail fires | 3 | 3 — 1.34x, 1.13x, and one neutral |

Tree panel re-run on the same base: objective, bound and node count identical on
all 16 instances, 96 assertions, 0 issues.

**What the mechanism is now worth, stated plainly.** It is a *tail* guard, not a
throughput change: inert on 97 of 100 panel LPs (bit-identical iteration counts),
and on the three where it fires it converts a stalled warm grind into a cold
solve worth 1.34x (`QPLIB_3814_rlt1`, 1.78 s → 1.33 s) and 1.13x
(`tspn10_rlt1`, 16.18 s → 14.36 s), with the third neutral. That is the same
shape of value as the F2 stall guard it sits beside — bounding a pathological
tail — and it is **not** a broad net-positive, which is how it should be read.

**A second methodological note (§8), because it produced a false regression.**
The first tree panel reported `nvs12` 2.8 s → 47.8 s and `nvs11` 0.7 s → 6.6 s.
That was the harness: its "on" arm set `DISCOPT_LP_DUAL_STALL_BAIL=1` and the
flag parsed `1` literally as *a patience of one pivot*, bailing on the first
degenerate pivot of every node LP. The counters said so — 16 bails with
`DualDegenerateRunMax` = 1, which is impossible under the intended semantics —
and reading them back is what caught it. The flag now reads `1`/`true`/`on` as
"enabled at the default patience" and only integers ≥ 2 as an explicit patience.

**Methodological note (§6 again, and it cost a design).** The first version of
this fix was built on a Python probe that reconstructed the engine's progress
test *without its tolerance filter*, so sub-tolerance noise read as progress and
the probe reported `QPLIB_3871_rlt0`'s no-progress window as 24 pivots when the
engine's own counter says 663. A whole conjunctive test was designed around that
number, shipped into a panel, and measured as useless. The rule that would have
caught it earlier: read the quantity **the code tests**, out of the code, not a
reimplementation of it.

### 18b. The bail is default-OFF: "never the value" was false (#1008, 2026-08-13)

The soundness argument for graduating this flag default-ON, in §18 and in the
shipped doc comments, was: the bail returns to the cold two-phase primal, which
self-verifies its own verdict, **so it can change only *which* engine finishes a
solve, never the value.** That argument silently assumes the cold solve finishes.
All three bailing cells of the 100-LP panel had a cold solve that did. **Measured
on QPLIB root relaxations outside that panel, two do not** — and the guarantee
fails in the worst available direction (CLAUDE.md §11; this withdraws the claim
in §18, in `SimplexOptions::dual_stall_patience`, and in the CHANGELOG).

Env A/B on the shipped binary, no rebuild, `time_limit=None`, oracle = HiGHS:

| LP | `DUAL_STALL_BAIL=0` | default (`=1`) | bails | cold verdict |
|---|---|---|---:|---|
| `QPLIB_2738` | **`optimal` −5.0587686**, 9.6 s | **no solution**, 12.5 s | 1 | `Numerical` |
| `QPLIB_2170` (`time_limit=40`) | **`optimal` 0**, 1.7 s | **no solution**, 0.2 s | 1 | **`Unbounded`** |
| `QPLIB_3225` | no solution | no solution | 0 | `Numerical` — unrelated; cause still unfound (see below) |

> **The `QPLIB_3225` attribution above is RETRACTED, 2026-08-14 (§11).** It
> originally read "needs feral #160", i.e. that the LU ordering was the cause.
> Upstream ran the A/B and closed **feral #166** as not reproducible: the AMD arm
> and the peel arm return the *same* objective (511.52671247757985), differing
> only in bound (508.88462071047877 / 508.88769205717875) and nodes (4625 / 5357).
> `QPLIB_3225` does not track the ordering flip. The real cause is still unfound;
> nothing in the row above depends on it, since the row is a zero-bail control.

The `QPLIB_2170` row is the sharper one: the cold path does not refuse, it
**claims `Unbounded`** on an LP HiGHS certifies as `optimal 0` in 81 pivots and
that our own warm loop solves to 0. A bail whose fallback can produce a false
verdict is not a neutral change of engine.

**The detector cannot separate "stalled" from "converging slowly."** QPLIB_2170
reaches its optimum after **~22 800** consecutive degenerate pivots with 16 435
Bland activations — an order of magnitude past the 2048-pivot patience, and past
the "every converging warm loop peaks at 902" population that derived it. That
population was measured on the same 100 LPs that contained no cold-failing cell;
it is a property of that sample, not of the loop.

Against the mechanism's own measured worth — inert on 97 of 100, 1.34x and 1.13x
on two cells, one neutral — §1 does not permit trading a certificate for that.
The flag is **default-OFF**; `DISCOPT_LP_DUAL_STALL_BAIL=1` opts in and the
mechanism is untouched, so a future panel that gates on *bound retention* as well
as wall-clock can re-graduate it. #1013's own PR body had already withdrawn
"broadly net-positive" and named this as the alternative.

Pinned by `dual_stall_bail_can_cost_a_bound_when_the_cold_solve_fails` against the
vendored `qplib2170_cold_fail_lp.json` (1755×3193, captured by measured outcome
rather than by name, §2). It returns `Unbounded` on the old default and
`optimal 0` on this one, in ~2 s, with no Python and no corpus dependency.

**Still open, and not fixed here:** the false `Unbounded` itself, and the
`bank_deadline_duals` coupling that makes QPLIB_2170 solvable only when the caller
passes a `time_limit` (#1008 R1) — both tracked in #1008.

### 18c. The false `Unbounded` is a broken ftran read as a verdict (#1008, 2026-08-13)

§18b left this open. It is not a property of the stall bail: with
`DISCOPT_LP_DUAL_STALL_BAIL=0` (the default since #1021) and `time_limit=None`,
QPLIB_2170's root relaxation still reaches the ratio test's unbounded exit —
`UnboundedRejectRowResidual = 2` end to end.

**What the engine was doing.** `Infeasible` is issued only after
`farkas_ray_certifies_cols` accepts a dual ray. `Unbounded` was issued on the
strength of "the ratio test found no blocking row" alone. But that sentence is a
statement *about* `α = B⁻¹A_q`, so an ftran that silently returns zeros produces
it verbatim — which is exactly what happens here. The captured ray:

| quantity | required | measured |
|---|---|---|
| nonzeros in `d` | ≥ 1 basic + entering | **1** (the entering column only) |
| `max_i |A d|_i` | 0 | **1.0** |
| `cᵀd` | < 0 | **0.0** |
| box-recession violations | 0 | 0 |

Three of the four conditions fail. The LP is `optimal 0` (HiGHS, 81 pivots).

**Blast radius, by driver.** `spatial_tree::verdict_for` already maps
`Unbounded`, `IterLimit` and `Numerical` alike to `NodeVerdict::Undecided`, so
there the cost was only the bypassed `dense_retry` — which is gated on
`Numerical | IterLimit` and so never ran. `milp_driver` is the serious one:
`out.unbounded` at any node sets `hit_unbounded`, breaks the search loop, and
short-circuits `decide_status` ahead of every other branch, returning
`MilpStatus::Unbounded` for a bounded MILP and discarding any incumbent. One
false node verdict is enough.

**The fix** is the primal mirror of the Farkas path: `ray_certifies_unbounded`
checks `A d = 0`, `cᵀd < 0` under the cost the *phase* is minimizing (not
`self.c` — phase 1 is minimizing infeasibility), and box recession, refusing with
`Numerical` when any fails. Margins are built from accumulation magnitudes rather
than results (#1017). The relative slack is `1e-7`, deliberately not
`gamma(nnz)`: the residual carries the LU solve's error, not just summation
rounding. It rejects the observed breakdown by a factor of 10⁷.

`Numerical` is also the status that routes into `dense_retry`, so the honest
refusal is strictly more useful than the false claim.

**Not a bound recovery.** On QPLIB_2170 at `time_limit=None` the outcome stays
"no solution" — the engine simply stops claiming a certificate it cannot support.
The remaining loss on that cell is the `bank_deadline_duals` coupling (#1008 R1,
still open): the same LP solves to `optimal 0` at `time_limit=40.0`. The four-cell
BAIL × time_limit A/B is otherwise unchanged from §18b, so nothing regressed.

Pinned by `cold_primal_does_not_claim_unbounded_on_a_bounded_lp` (returns
`Unbounded` obj 351 without the certifier, `Numerical` with it) and by the
pre-existing `unbounded_detected` / `unbounded_emits_a_valid_primal_ray`, which
confirm a genuine unbounded ray still certifies untouched.

### 18d. A NaN bound is read as both open and closed (#1008, 2026-08-13)

The certifier in §18c turned a CI job red on `test_c3_unbounded_recourse_reported`
(`unbounded` → `iteration_limit`). The measurement — profile counters on the
Benders solve, `DISCOPT_PROFILE=1` — put the rejection at
`UnboundedRejectBox = 2`, not at the residual or objective margins. The LP behind
it, captured by wrapping the recourse oracle:

```
min -w   s.t.  -w <= 0,   w in [0, nan]
```

The **upper bound is NaN**. `Model.continuous(ub=None)` stores `array(nan)`; the
Rust simplex reads the sentinel `±1e20`. Nothing translated between the two, and
NaN does not announce itself, because every comparison against it is false — so
each guard reads the same bound as whichever answer its comparison is written for:

| guard | question asked | NaN answer | reading |
|---|---|---|---|
| ratio test | `ub < INF` — does this bound block? | false | **open** → `t = INF` → `unbounded` |
| §18c ray certifier | `ub >= INF` — is this side open? | false | **closed** → refuse |

So the pre-#1022 `unbounded` on that LP was *correct but underived*: right answer,
resting on which of the two readings the ratio test happened to use, over a box
the engine could not certify as recessive. The certifier did not break it — it
made a latent ambiguity observable. This is the `INF`-is-`1e20` hazard already in
`CLAUDE.md`, in its other guise: there the sentinel silently survives a
multiplication; here it is silently absent.

**The fix has two halves**, and needs both. `lp_simplex._finite_box` translates
the box (NaN, `±inf`, and any magnitude past the sentinel → `±1e20`) so the
simplex sees one convention; the PyO3 LP/MILP entry points refuse a NaN bound
with a `ValueError` naming the index, so a caller that skips the translation gets
a loud error rather than a verdict derived from two incompatible readings. `±inf`
is deliberately *not* refused — it satisfies `>= INF` and fails `< INF`, so both
readings already agree it is open.

**Method note.** The regression was found by CI and diagnosed by counter, not by
reading control flow: the first probe (`c3_probe.py`) printed every
`Unbounded*`/`Farkas*` counter and the *box* counter was the one that moved. A
control-flow reading would have blamed the residual margin, which is where the
§18c work had been concentrated. Baseline separation followed CLAUDE.md §8 — the
pre-#1022 `.so` was asserted to *lack* the `UnboundedRejectRowResidual` marker
before being trusted as a baseline, and it reproduced the pass.

Pinned by `python/tests/test_1008_nan_lp_bound.py` (3 tests; 2 fail with
`ValueError: ub[0] is NaN` when `_finite_box` is neutered).

### 18e. The unstable-pivot recovery was gated on the caller's `time_limit` (#1008 R1, 2026-08-13)

§18c closed the false certificate on QPLIB_2170 but left the bound loss standing,
and named the suspect: `SimplexOptions::bank_deadline_duals`, set as
`deadline.is_some()`, was doing double duty. Besides banking the dual loop's
anytime floor (#928 — its actual job) it also switched on the recovery that
re-tries a near-zero pivot instead of abandoning the warm re-solve.

**Entry experiment** (CLAUDE.md §4), run before the implementation and read from
counters rather than from control flow — two new counters exist precisely so this
is a measurement:

| call | `DualUnstablePivotRecoveries` | `DualUnstablePivotBails` | ray rejects | result |
|---|---|---|---|---|
| `time_limit=None` | 0 | **1** | 2 | no solution |
| `time_limit=40.0` | **1** | 0 | 0 | **optimal 0** |

One unstable pivot separates a certified optimum from nothing, and which side you
land on is decided solely by whether the caller bounded the LP in time. QPLIB_2738
fires neither counter — its loss was the #1013 stall bail, already fixed — so this
is a distinct mechanism, not a second reading of the same cell.

**The fix** is an unbundling, not a new mechanism: `recover_unstable_pivot` gets
its own field and its own env gate (`DISCOPT_LP_UNSTABLE_PIVOT_RECOVERY`), and
`bank_deadline_duals` goes back to banking duals. The deadline path keeps the
recovery unconditionally (`deadline.is_some() || unstable_pivot_recovery_default()`)
so it stays bit-identical to what its own panel judged.

**Status: default-OFF for deadline-free callers.** Taking a different pivot is
bound-changing, so §5 applies and the flag stays off until a corpus differential
panel clears *both* bars. The graduation panel (88 captured relaxation LPs,
`scratchpad/i1008/r1_panel.py`, one process per arm because the flag is read once
via `OnceLock`, HiGHS as oracle, every LP at `time_limit=None` — the exact call
shape that lost the recovery) has since **run to completion on both arms**. Result:

| bar | verdict | evidence |
|---|---|---|
| **cert-clean** | **PASS** | 82 LPs compared; 0 bounds below the HiGHS optimum, 0 certification regressions, 0 objective drift, 0 LPs at the iteration cap |
| **net-positive** | **FAIL** | 0 bounds recovered; retention identical at 72/82 in both arms |

**GRADUATE: NO — the flag stays default-OFF.** The mechanism is *sound*, not
*helpful*: precisely the `DISCOPT_CUT_INHERIT` outcome, and per §5 a cert-clean
but neutral flag stays off with the measurement recorded.

The probe was **not empty**, which is what makes the FAIL meaningful (§6): the
recovery fired on 5 ON-arm LPs (`QPLIB_2590_rlt0/rlt1`, `QPLIB_2819_rlt0`,
`QPLIB_2823_rlt1`, `QPLIB_3089_rlt1`, 12 recoveries total) against 7 OFF-arm bails.
So the ON arm really did take different pivots on those LPs and still recovered no
bound the OFF arm lacked — a measured neutral, not an arm compared against itself.
6 of the 88 LPs were skipped (`_dual_start_slack_basis` rejected the start, so they
never enter the warm path) and are named in the log rather than silently dropped.

Wall was 2829.81s OFF vs 2835.45s ON — a single unreplicated run, on a machine
that was also running the §18f interval experiment (load I created myself), so it
is directional only and supports no timing claim in either direction. It is
recorded because a 0.2% spread is worth knowing is *not* a signal.

Pinned by `unstable_pivot_recovery_is_not_gated_on_a_deadline` (flag off → bails 1,
not optimal; flag on → recoveries 1, optimal 0; both arms assert
`deadline.is_none()`, which is the coupling under test).

### 18f. LP wall is LU factorization, and the 48-update cap is load-bearing (#1008 D3, 2026-08-13)

Two results: an attribution that redirects #1008's planned work, and a
falsification that kills the fix that attribution most obviously suggests.

**The attribution.** Phase profile over the 19 captured relaxation LPs the R1
panel had finished (`scratchpad/i1008/attrib.py`, share-of-wall over 600.5s):

| phase | share of LP wall |
|---|---|
| **LuNumeric** (`SparseLu::factor`) | **72.6%** |
| Refactorize (primal, outer timer) | 7.7% |
| LuSymbolic (`SparseLuSymbolic::analyze`) | 5.0% |
| FtUpdate | 1.9% |
| PriceBtran + AlphaFtran + PriceSweep | **1.5%** |

`PriceSweep` alone is **0.1%**. The planned D2 work — column-wise PRICE at
O(nnz(A)) per pivot — therefore targets a phase that is 1.5% of wall on this
corpus and cannot pay for the 8.7x–29x gap in the issue title. **D2 is
deprioritized**; the cost is the LU.

Shares, not speeds: the two panel arms ran concurrently, so absolute ms are
contention-inflated (§9). Contention inflates all phases alike, so the shares hold
and no speed claim is made from them. Per-LP, the `LuNumeric` share tracks the
fill ratio directly — fill 1.0 → ~5%, fill ~6–7 → ~50%, `QPLIB_1451_rlt0` at fill
**19.1x** → **74.8%**.

**The hypothesis this suggested, and its falsification.** Both simplex loops
refactorized on a hardcoded `updates >= 48`. On `QPLIB_1451_rlt0` all 265 primal
refactorizations were cap-triggered (`RefacCap`; 12764 pivots / 48 = 266) and the
adaptive `refac_work_budget` gate beside it never fired, because the fixed cap
always trips first. With `FtUpdate` at 1.9% against `LuNumeric` at 72.6%, the
updates the cap truncates looked ~38x cheaper than the factorizations it forces,
so raising the interval should have cut the dominant cost.

It does the opposite. Entry experiment over 16 captured LPs
(`scratchpad/i1008/refac_entry.py` + `refac_report.py`, one process per interval —
the gate is a `OnceLock`), counters exact and load-independent:

| interval | factorizations | factor nnz | basis nnz | fill | cap-trig | FT-fail |
|---|---|---|---|---|---|---|
| **48** (default) | **667** | **75.1M** | 14.1M | **5.32x** | 651 | 0 |
| 100 / 200 / 500 | 792 | 309.4M | 22.5M | **13.7x** | 0 | 776 |

**+19% factorizations and +312% factor nonzeros.** Above ~100 the arms are
*identical*: the cap stops firing entirely and feral's product-form update reaches
its own stability limit instead (`DualRefacCap` 651 → 0, `DualRefacFtFail` 0 →
776). Letting updates accumulate to that limit lands the search on denser bases
(`basis_nnz` 14.1M → 22.5M — a different pivot path, not merely different factors)
and then produces far denser factors from them. Directional wall agreed: 30.5s →
195s.

**Kill criterion met; the direction is dead.** The 48-update cap is not mistuned,
it is load-bearing — it refactorizes *before* the update degrades, and the cheap
fresh factor it produces is the point. "Refactorize less often" is not available
as a #1008 fix. Correctness was unaffected throughout (64 arm×LP comparisons
against HiGHS, **0 deviations**), so this is a performance verdict only.

**The single-instance trap, for the record (§2).** On `QPLIB_1423_rlt1` alone,
raising the interval *helped* — 66 → 55 factorizations, 11.37M → 9.55M factor nnz.
That one LP was read first and looked like confirmation. The corpus aggregate
reverses it 4x. Nothing here was claimed until the 16-LP aggregate ran.

**What shipped.** Instrumentation and a measurement knob, no default change:
`DISCOPT_LP_REFAC_INTERVAL` (default **48** — unset is byte-identical to the
previous engine, unparseable input refused loudly rather than read as the default,
which would make an A/B harness measure the baseline twice), and three counters
that made the falsification visible at all — `DualRefactorizations`,
`DualRefacCap`, `DualRefacFtFail`. The dual loop's refactorizations were
previously **unattributed**: the `Refactorizations`/`Refac*` counters are
incremented only by the primal, so an LP the dual solved outright showed 100+
`LuSparseFactorizations` against zero refactorization events, and the aggregate
above could not have been computed.

**Corrections to statements made earlier in this issue's work (§11).**

1. `QPLIB_1451_rlt0` was described mid-investigation as "545 seconds at zero
   pivots". It is not: `Phase1Pivots 9` + `Phase2Pivots 12755` = **12,764 pivots**.
   The panel's `iters=0` is the *cold-fallback* signature (`DualColdFallbacks 1`;
   dual.rs documents `iters == 0` as exactly that) — the dual was abandoned and the
   cold primal did the work without reporting its iteration count. The reported
   `iters` on a cold-fallback solve is an observability gap, not a pivot count.
2. The `piv` column of `attrib.py` is a **primal-only** count
   (`Phase1Pivots + Phase2Pivots`). It reads 0 for the 18 LPs the dual solved
   because dual pivots are not in those counters — not because those LPs pivoted
   zero times.

**What the attribution leaves open.** The cost is `LuNumeric` and the lever is
fill, not frequency. feral's `analyze` already triangularizes and runs AMD on the
residual bump, so the 19.1x fill on `QPLIB_1451_rlt0` is *after* a fill-reducing
ordering — the next question for #1008 is whether that fill is intrinsic to these
bases or an artifact of static ordering under partial pivoting (the usual remedy
being threshold-Markowitz pivoting, which chooses pivots dynamically against both
sparsity and stability). That is a feral-side question and is **not** opened here.

> **RETRACTED, 2026-08-13 (§11).** The sentence "feral's `analyze` already
> triangularizes and runs AMD on the residual bump" is **false for the feral
> version discopt links**. It was read off feral's unreleased `main`;
> `git grep "fn triangularize" v0.15.1` returns nothing — triangularization landed
> in feral `1217992` (PR #160), seven commits past the pinned tag. Ordering was
> therefore never eliminated as a #1008 lever; it was never tested. §18g measures
> it.

### 18g. The ordering lever was never actually tested: feral bumped, peel measured, shipped OFF (#1008, 2026-08-13)

**First, the retraction (§11).** §18f closed by eliminating *ordering* as a #1008
lever — "feral's `analyze` already triangularizes and runs AMD on the residual
bump, so the 19.1x fill on `QPLIB_1451_rlt0` is *after* a fill-reducing ordering."
That is wrong for the build discopt links. `git grep "fn triangularize" v0.15.1`
returns nothing; triangularization landed in feral `1217992` (PR #160), **seven
commits past the pinned tag**. The claim was read off feral's unreleased `main`
and generalized to the shipped crate. `SparseLuSymbolic::analyze` at 0.15.1 runs
AMD over the **whole basis**, no Suhl–Suhl peel. The lever was not eliminated; it
was never tried. §18f's in-place note records this.

**The bump.** `crates/discopt-core/Cargo.toml` now pins feral to the git rev
`e00aa7060bb87359a8ed014a4a71a9f22fff0167` (head of feral's `claude/issue-161-w05b75`,
PR #162) rather than crates.io `0.15.1`. There is no release carrying any of this
work — 0.15.1 is still crates.io's latest. The rev carries feral #160/#162/#163/
#164/#165: Suhl–Suhl basis triangularization behind the parameterized
`SparseLuSymbolic::analyze_with(a, LuOrderingParams { triangularize })`, the
`LuParams::dense_bump_max_dim` route that sends a peeled residual bump to the
dense kernel, the sparse-rhs ftran/btran entry points, and the
`hyper_sparse_max_density` 0.25 → 0.10 default fix. The pin comment records that
this breaks the 0.15.1 alignment with POUNCE 0.10.0's workspace and must revert to
a version requirement once feral cuts a release.

**The bump changes nothing by default** — the Cargo.toml acceptance regime
(CLAUDE.md §5, bound-neutral) demands exactly that, and it is measured, not
assumed. Arms: `base` = 0.15.1, `off` = e00aa706 with the new flag unset, `on` =
e00aa706 with the peel on; one process each over the captured relaxation LPs,
`scratchpad/i1008/feral_arm.py` + `feral_report3.py`. Build identity is asserted
per §8 on a marker string (`sparse_triangular` present in the bumped extension,
absent at 0.15.1), not on a path.

- `off` vs `base`: **31 LPs × 8 fields (`status`, bit-level `obj`, `facs`,
  `basis_nnz`, `factor_nnz`, `p1`, `p2`, `cold_fallback`) — 0 differences.**
- `cargo test -p discopt-core --lib` at e00aa706, flag off: **614 passed, 0 failed**.
- All three arms' objectives against HiGHS at the repo tolerance, zero slack: **93
  arm×LP comparisons, 0 deviations.**
- The certifying panel, the acceptance regime the Cargo.toml pin comment mandates
  (`scratchpad/i1008/feral_cert_arm.py` + `feral_cert_report.py`, both arms
  concurrent under equal load): **52 instances × 4 fields (`status`,
  `node_count`, `objective`, `bound`) — all 52 rows bit-identical.**

**What the peel does (`on` vs `base`; counters are exact integers and
load-independent, wall is directional only because the arms ran concurrently, §9).
A representative slice of the 31:**

| LP | fill base | fill on | facs b→on | wall b→on | cold |
|---|---|---|---|---|---|
| **QPLIB_1451_rlt0** | **19.12x** | **2.62x** | 683→757 | **569.5→31.8** | 1→1 |
| QPLIB_1675_rlt0 | 10.61x | **1.06x** | 67→95 | 5.66→0.50 | 0 |
| QPLIB_1661_rlt1 | 10.15x | 8.67x | 326→323 | 155.5→60.4 | 0 |
| QPLIB_1493_rlt0 | 3.57x | **1.01x** | 30→22 | 0.34→0.07 | 0 |
| QPLIB_1055_rlt0/1 | 3.60x | **1.00x** | 19→20 | 0.37→0.07 | 0 |
| QPLIB_1143_rlt0 | 4.81x | **1.09x** | 30→31 | 0.92→0.15 | 0 |
| QPLIB_1437_rlt1 | 7.05x | 6.51x | 179→175 | 25.4→12.0 | 0 |
| QPLIB_1353_rlt1 | 6.15x | 6.70x | 111→106 | 7.00→4.80 | 0 |
| **QPLIB_0911_rlt0/1** | 6.79x | 2.93x | **27→474** | **2.00→13.06** | **0→1** |

Aggregate over the 31: fill **11.09x → 6.51x**, total factor nonzeros
**2.81e9 → 1.92e9 (−31.6%)**, per-LP factor nonzeros better on 25, worse on 5,
unchanged on 1; directional wall 1809.5s → 584.4s. The peel takes the bases whose
fill was moderate down to ~1.0x — the factor becomes as sparse as the basis — and
takes a third off the worst one in the corpus (`QPLIB_1451_rlt0`, 19.12x → 2.62x,
the instance §18f's attribution singled out at 74.8% `LuNumeric`).

*Correction to an interim figure stated in this session (§11).* The first 18 LPs
of this run gave fill 5.84x → 3.71x and total factor nnz **+65%**, and that
prefix was reported as the aggregate. It is not: the +65% was `QPLIB_0911`
dominating a prefix that had not yet reached the large instances. On the full
31-LP set the sign reverses to −31.6%. `QPLIB_0911` is still a real regression —
it is just not the largest term once the corpus is.

**Two blockers keep it default-OFF.**

1. **A bound is lost, and the pairing does not rescue it.**
   `bchoco06_illcond_scaled_path_recovers_bound_649` fails with the peel on —
   `Numerical` where the test asserts `Optimal`. Root-caused by a same-build A/B:
   flag on FAIL, flag unset PASS, so it is the ordering and not the bump.
   Upstream's own table (feral `895ef65`, `dev/research/lu-ordering-and-kernel-2026-08-13.md`)
   records whole-basis AMD PASS, peel-**without**-cap FAIL (`Numerical`), and
   peel-**plus**-`dense_bump_max_dim = 4096` **PASS** — the dense kernel reorders
   the bump's arithmetic again and lands back on a certifying path. discopt pairs
   the cap with the peel exactly as prescribed and **still fails at e00aa706**.

   That is not a wiring failure, and it is not assumed to be one (§6). The two
   counters added with this change measure the pairing directly on that fixture,
   profiling on, same build, flag the only difference:

   | | factorizations | `LuBumpDim` (sum) | `LuDenseBumpFactorizations` | status |
   |---|---|---|---|---|
   | flag off | 32 | 26,656 (≈833 = `m`, nothing peeled) | 0 | **Optimal**, obj −0.999989 |
   | flag on | 48 | **2,036** (≈42/factorization, ~95% peeled) | **42** | **Numerical** |

   The peel peels and the dense route fires on 42 of 48 factorizations; the bound
   is lost anyway. So the divergence from upstream's table is real and is the
   feral rev — `e00aa706` is #163's revert plus #164/#165, and their PASS was
   measured at `895ef65`. Reported as a fact here, not diagnosed: it is a
   feral-side numerical question. This is a §1 stop regardless — fill is not
   tradeable against a lost bound, whatever the geomean says.
2. **A cold fallback appears.** `QPLIB_0911` goes 27 → 474 factorizations with
   `DualColdFallbacks` 0 → 1 — the dual abandons and the cold primal redoes the
   work (§18f correction 1 documents that signature). Wall 2.0s → 13.1s. Fill fell
   (6.79x → 2.93x) and the LP still got 6x slower, so fill is not a sufficient
   objective on its own.

**Verdict (§5).** The dependency bump ships. The ordering ships as
`DISCOPT_LU_TRIANGULARIZE`, **default OFF** — matching feral's own
`analyze` default — with `dense_bump_max_dim = 4096` paired to it (feral #163
pairs the cap with the peel; unpaired, upstream's own table has it failing #649's
instance too) and `0` when the peel is off. Unparseable input is refused loudly
rather than read as the default, per the `DISCOPT_LP_REFAC_INTERVAL` precedent —
a harness that silently measures the baseline twice is the §6 failure mode. Two
counters were added so "the pairing engaged" is checkable rather than assumed:
`LuBumpDim` (sum of residual-bump dimensions; equals the basis dimension when
nothing peeled) and `LuDenseBumpFactorizations`.

**What remains for #1008.** Upstream's own 14-LP interleaved measurement (feral
`b8906a6`, all arms in one binary) puts the ordering at **1.306x** geomean, the
sparse-rhs ftran/btran entry points at **1.067x** alone, and both together at
**1.497x** — discopt's gap to HiGHS 14.4x → 9.6x. The sparse-rhs entry points are
a discopt-side call-site change with no ordering risk and are **not** part of this
bump; they are the next increment. The ordering itself graduates only when #649's
instance survives it — that is a feral-side numerical question (their recorded
counterexample `QPLIB_2055` at 0.389x is the same shape) and belongs upstream.

> **Both sentences above are RETRACTED, 2026-08-14 (§11).** See §18h: the
> sparse-rhs increment measures ~1.00x end to end, and the ordering's blocker is
> not "#649 vs a 1.71x we could otherwise take" — the 1.71x *is* the ordering.

### 18h. There is no in-repo increment left on #1008: the sparse-rhs lever is ~1.00x and the 1.71x cannot be decoupled from the bound loss (2026-08-14)

Two questions left open by §18g, both now settled — and both settled *against*
§18g's stated plan.

**1. The sparse-rhs entry points are not worth a call-site change (§11
retraction).** §18g sized them at **1.067x** from upstream's 14-LP panel and
named them "the next increment". feral PR #162's own end-to-end table, discopt
held fixed and only feral varying, on the QPLIB_1157 root LP:

| feral arm | wall | vs crates.io |
|---|---|---|
| 0.15.1 | 6.088 s | 1.00x |
| `main` + `dense_bump_max_dim = 4096` | 3.567 s | 1.71x |
| #162 (sparse-rhs) + bump + cap 0.10 | 3.607 s | **1.69x** |

**~1.00x for the sparse-rhs work**, against 10.8x on the `ftran` component.
Upstream also retracted issue #161's "93.1% of wall in the LU layer" as a
profile-attribution artifact — triangular solves are ~1% of that solve. A 10.8x
component speedup that moves the total by 1% *is* a direct measurement that the
component was 1% of the total. The 1.067x panel figure and the 1.497x stack are
component/panel numbers and must not be read as downstream predictions; §18g read
them that way and was wrong to.

**2. The 1.71x cannot be taken without the peel, and the peel loses the bound.**
`feral/src/lu/sparse_factor.rs:334` makes `symbolic.triangularized` a *hard
precondition* of the dense-bump route, so a "cap without peel" configuration does
not exist by construction. Upstream `895ef65` recorded that the paired
configuration is nonetheless safe (`peel + cap 4096` → PASSED on #649's
instance), which if true would have decoupled the speedup from the regression.
**It does not reproduce.** Same discopt commit `bce881ff`, unmodified, only feral
varying, patched exactly as `895ef65` describes:

| feral rev | ordering | cap | `bchoco06_illcond_..._649` | dense-bump firings |
|---|---|---|---|---|
| `e00aa706` | whole-basis AMD | 0 | **ok** | **0** |
| `e00aa706` | peel | 0 | FAILED — `Numerical` | 0 |
| `e00aa706` | peel | 4096 | **FAILED — `Numerical`** | **26** |
| `895ef65` | peel | 4096 | **FAILED — `Numerical`** | **26** |

Rows 1–2 reproduce `895ef65` exactly; row 3 refutes it; row 4 shows it is not a
regression from the three `src/lu/` commits since. §6: the firing counter is
patched into `sparse_factor.rs` immediately after `want_dense_bump`, so the
failing arm is one where the dense route demonstrably ran — 26 firings where the
route should fire and 0 where it should not. This also rules out a silently
inert patch, which would have reproduced peel-no-cap instead. It agrees with the
independent counter measurement on this branch (42/48 factorizations dense-bump,
`LuBumpDim` 26,656 → 2,036, `Numerical`).

Filed upstream as **feral #168**, with a comment on feral PR #162.

**Conclusion.** `DISCOPT_LU_TRIANGULARIZE` default-OFF is confirmed correct, and
it is not a conservative placeholder waiting on a graduation panel: the
configuration it gates is the one that loses a dual bound, and the speedup that
would justify the risk is unreachable without it. **#1008 has no remaining
in-repo increment.** Both candidate levers §18g left are closed — one measures
~1.00x, the other is inseparable from a certificate loss. §16's binding
conclusion ("closing #1008 requires work in feral or a different LU backend")
survives both, and its own prescription needs the same correction: it named
hyper-sparse triangular solves as half the fix, and upstream has now measured
that half at ~1.00x end to end. What is left is the numeric kernel, upstream.

### 18i. Upstream replaced the ordering lever entirely: threshold-Markowitz makes `DISCOPT_LU_TRIANGULARIZE` dead (#1008, 2026-08-14)

feral PR #172 (closing feral #171) changes `SparseLu::factor`'s **default** from
AMD-on-AᵀA + Gilbert–Peierls to **threshold-Markowitz** pivoting, which chooses
its column order *during* factorization. It therefore **ignores the `symbolic`
argument** beyond a dimension check. `LuPivoting::GilbertPeierls` restores the
old rule; the change is breaking and ships as 0.16.0 (not yet on crates.io —
0.15.1 is still the latest published version as of this entry).

**Audit of this repo for silent ordering substitution** (upstream's four hazard
classes, run at `bce881ff` and on this branch):

| hazard | shipped `main` | this branch (#1025) |
|---|---|---|
| `SparseLu::factor(&a, &sym, …)` with a deliberately chosen `sym` | **clean** — both sites pass plain `SparseLuSymbolic::analyze`, a throwaway AMD | **HIT** — both sites pass `analyze_with(a, LuOrderingParams { triangularize })` |
| assertions on `reach_visits()` | none | none |
| assertions on `used_dense_bump()` | none | **HIT** — `linsolve.rs:745` counts it |
| tests pinning a pivot row or permutation | none | none |

`main`'s `FeralLU::params()` builds with `..LuParams::default()`, so the new
`pivoting` field is not a build break either. **Shipped discopt has zero
exposure**; both hits are in the unmerged #1025 branch.

**Both hits resolve by deletion, not by `pivoting: LuPivoting::GilbertPeierls`.**
Pinning Gilbert–Peierls at those sites would keep `DISCOPT_LU_TRIANGULARIZE`
functioning, but §18h already established what it gates: the configuration that
loses bchoco06's dual bound, for a speedup unreachable without that loss. Keeping
a superseded lever alive by pinning the LU back to the slower rule is the "dead
flag" §3 forbids. The `used_dense_bump()` counter is the sharper case: under the
Markowitz default the dense-bump route is unreachable, so `LuDenseBumpFactorizations`
would read a permanent 0 — a non-vacuity guard that has itself gone vacuous, which
is exactly the instrument §6 exists to prevent. A guard that can only report 0 is
worse than no guard.

**De-risk run, measured here, not taken on report** (CLAUDE.md §8/§6). Worktree
at `bce881ff` + `[patch.crates-io] feral = { git = …, branch = "main" }`,
resolving to feral `c9c3adc`. §8 markers asserted present in the fetched source:
`pub enum LuPivoting`, `used_markowitz`, and `pivoting: LuPivoting::Markowitz`
as the `LuParams::default()` value (`src/lu/mod.rs:457`).

| check | result |
|---|---|
| `cargo test -p discopt-core --lib --no-fail-fast` | **602 passed, 0 failed** |
| `cargo test -p discopt-core --lib lp::` | **112 passed, 0 failed** |
| `bchoco06_illcond_scaled_path_recovers_bound_649` | **ok** |
| §6 probe `used_markowitz()` at the factor site | **46 true, 0 false** |

The 112/112 and the 46 firings reproduce upstream's numbers exactly, from a
different harness. The probe matters because both routes are silent: a passing
test proves nothing about *which* rule ran, and `--lib` captures `eprintln!` from
passing tests, so the first run of it read 0 firings for a purely instrumental
reason — `-- --nocapture` is required. Neither the probe nor the `[patch.crates-io]`
stanza is committed; they were reverted after the run.

**Consequence for #1008 and for PR #1025.** Upstream's own corpus reports fill
(`factor_nnz/nnz(B)`) geomean **2.77x → 1.06x**, never worse, faster on 15 of 16
bases, best case 1066.64 ms → 10.98 ms. That is the numeric-kernel work §18h
named as "what is left, upstream" — arriving as a default, requiring no discopt
lever at all. It supersedes the peel: it gets bchoco06 green *and* better fill,
where the peel had to trade one for the other. The 0.16.0 bump is therefore the
only remaining #1008 action, and it is a one-line version change plus a re-run of
the panel above, not a flag.

### 18j. feral 0.16.0 taken: fill 8.32x → 1.28x on discopt's own bases, and it will barely move MINLP wall (#1008, 2026-08-14)

feral 0.16.0 published; discopt is bumped from `0.15.1` (the git-rev pin on
`e00aa706` and the `DISCOPT_LU_TRIANGULARIZE` peel it carried are both gone — see
§18i for why the peel is deleted rather than kept alive with a `GilbertPeierls`
pin). Two arms, `feral-0.15.1` vs `feral-0.16.0`, each asserting the other arm's
marker **absent** in the loaded extension (§8).

**Which §5 regime applies was the first question, and it is not a formality.**
The `Cargo.toml` pin comment demanded `node_count` and `objective` be EXACTLY
unchanged for any bump that moves LU arithmetic. 0.16.0 fails that flatly: 28 of
208 exact comparisons drift, including `nvs02` 345 → 421 nodes and `nvs14`
129 → 839. But that rule was written for bumps that *claim* neutrality, and
0.16.0 replaces the pivoting rule outright — a different factorization means a
different rounding trajectory means different degenerate pivot choices. Held to
the letter, the rule forbids ever adopting a better LU. The pin comment now
splits the regime explicitly rather than being quietly reinterpreted.

**Gate 1, cert-clean: PASS.** 52-instance certifying panel, 103 checks, 0
violations, 51 oracle-backed. No `optimal` instance left `optimal`, no dual bound
above its reference optimum, all objectives inside abs 1e-6 / rel 1e-4. 47 of 52
node counts bit-identical; total nodes +1.3%.

**Gate 2 on the certifying panel would read FAIL — and that reading is wrong.**
Node counts improve on 0 instances and worsen on 5. That is the `DISCOPT_CUT_INHERIT`
shape, and taken at face value it kills the bump. It is the wrong instrument:
`baron-gap-plan.md` §1.3 measures node-LP at **0.06%** of that panel's wall, so a
fill improvement is invisible there by construction while the rounding reshuffle
it also causes is fully visible. The panel reports this change's cost and none of
its benefit. Quoting it as the verdict would repeat the §18g error — a component
ratio read as a downstream prediction — with the sign flipped.

**Gate 2 on an instrument that can see it: PASS, decisively.** 82 captured
relaxation LPs, counter-based (exact integers, load-independent):

| | 0.15.1 | 0.16.0 |
|---|---:|---:|
| aggregate fill (`LuFactorNnz/LuBasisNnz`) | 8.32x | **1.28x** |
| factor nonzeros | 4,597,979,997 | **836,938,845** (−81.8%) |
| factorizations | 11,628 | 13,558 |
| per-LP factor nnz | — | better 58, worse 18, within 1% 6 |
| objectives at the HiGHS optimum | 72/72 | 72/72 |

Upstream's 2.77x → 1.06x geomean reproduces here as 8.32x → 1.28x aggregate on
discopt's own bases — a different corpus and a different harness. Wall was
2751.9s → 493.0s; that is **not** a timing claim (the arms ran concurrently with
unequal contention, §9) and nothing here rests on it.

**Robustness is a wash, one status change each way.** `QPLIB_2480_rlt1` regresses
`optimal` → `numerical` (its fill was already 1.03x, so Markowitz had nothing to
win and only moved the trajectory: 276 → 823 factorizations, 31,798 phase-1
pivots, then a refusal). `QPLIB_1675_rlt1` goes the other way, `numerical` →
`optimal`, and larger: fill 12.84x → 2.00x, wall 446.56s → 35.42s — an LP 0.15.1
could not solve at all. `QPLIB_2823_rlt1` moves `numerical` → `iter_limit`, both
non-solutions. Cold primal fallbacks 28 → 30 across 82 LPs. `numerical` is a
refusal, not a false answer, and **neither arm produced a false verdict in 144
comparisons** — but the cold path is exactly the one §18b/§18c measured returning
a false `Unbounded` on `QPLIB_2170` and a false `Numerical` on `QPLIB_2738`, so
the fallback count is the number to watch on the next bump, not a footnote.

**What this does NOT do, stated plainly.** It does not close #1008's headline gap
and it will barely move discopt's MINLP wall. The LP layer is 0.06% of panel wall
on those families; an 81.8% cut in factor work inside 0.06% is unmeasurable
end-to-end. This is the right change on its own terms — it is the fill lever §18f
named, delivered upstream, and it is worth taking because the LP layer is now
genuinely fast rather than because the solver got faster. §16's conclusion stands
unchanged: discopt's gap to BARON is node-NLP and Python marshaling (69% and
82.5% respectively per `baron-gap-plan.md` §1.3), not LU throughput.

## 19. #1064 `squfl` primal gap: the structure was never *seen*, and the model rewrite trades the certificate for the incumbent (2026-08-19)

The `squfl` family (separable quadratic uncapacitated facility location) returned
incumbents 69–115% above optimum at 600 s. The issue framed this as "no incumbent
after 600 s"; that headline was already resolved by earlier work — every instance
now returns a feasible point — so the residual was *quality*, and it root-caused to
two things, neither of them the relaxation.

### 19.1 The recursion limit was silently reclassifying models (fixed)

A `.nl` body is a left-leaning `((((a+b)+c)+d)+…)` chain, one AST node per term.
`_extract_quadratic_terms._walk` and `_extract_linear_coefficients_sparse._walk`
both recursed once per term, so a long body raised `RecursionError` — and the
callers report that as *"not quadratic"* / *"not linear"*, which is
indistinguishable from a genuinely nonlinear body. A convex separable MIQP
therefore lost its Hessian and its semicontinuity structure **purely because it was
long**, with no diagnostic anywhere.

Measured over all 1610 MINLPLib `.nl` instances: 2 hit the quadratic walk
(`squfl025-040` at 1000 terms, `squfl015-080` at 1200), **17** hit the linear one
(`sporttournament30`…`40`, `edgecross10-060`…`24-057`, `autocorr_bern*`, `ibs2`).
After the work-stack rewrite the same scan reports `ERRORS 0`.

This is the §6 lesson in a production code path rather than an instrument: the
failure mode was not a wrong answer, it was a *capability that silently did not
exist*, reported as a legitimate classification.

Bit-identity (§5 regime 1) was preserved deliberately — children are pushed onto
the work stack in reverse so they pop in source order, keeping the floating-point
accumulation order unchanged. SHA-256 over the extracted `(Q, c, const)` and
`(terms, const)` matches on every corpus instance the recursive walk could process
at all; the only hashes that move are the ones that previously raised (`ibs2` goes
from `{ok: 1810, RecursionError: 1}` to `{ok: 1811}`).

### 19.2 The OA objective cut was the plain tangent; perspective-strengthening it is where the primal gain is

The OA master's objective epigraph row is the aggregate tangent
`grad^T x − eta <= rhs`. It discards the perspective of every separable convex
square over a semicontinuous variable. For binary `y` with a model row `x <= u*y`,
`y = 0` forces `x = 0`, so the Frangioni–Gentile cut `eta >= 2q z x − q z² y` is
valid using **only** `y ∈ {0,1}` — no box enters, so it is globally valid and safe
to keep across nodes (unlike anything read off a node relaxation's rows).

In row form, strengthening term `i` subtracts `q_i x̄_i²` from *both*
`coeffs[y_col_i]` and `rhs`. At `y_i = 1` the two cancel and the row is identical to
the plain tangent; at `y_i = 0` it reads `eta >= 0` instead of `eta >= −q x̄²`.

Measured at 60 s, interleaved, with a §6 counter proving the strengthening fired.
**Same bound and same node count on both arms** — the gain is purely primal:

| instance | applied | obj OFF → ON | bound | nodes | gap OFF → ON |
|---|---|---|---|---|---|
| squfl010-025 | 5750 | 214.111 → 214.111 | 214.111 | 371 | −0.0% → −0.0% (optimal both) |
| squfl015-060 | 9000 | 619.389 → 375.591 | 307.514 | 1055 | 68.9% → **2.4%** |
| squfl015-080 | 10800 | 821.264 → 465.460 | 296.717 | 703 | 104.0% → **15.6%** |
| squfl025-040 | 11000 | 423.980 → 233.818 | 127.705 | 1023 | 114.9% → **18.5%** |

Structure population: exactly **20 of 1610** corpus instances (§2 — the fix is to
the class, and every other instance is a provable no-op because the detector
returns an empty term list).

### 19.3 FALSIFIED: the model rewrite. It is strictly better on the primal and strictly worse on the certificate

The obvious formulation-level move is to lift `q x²` to `q s` and add `x² <= s y`.
Its primal effect is larger than the cut's — 68.9% → 0.00%, 114.8% → 0.00%,
114.9% → 0.05% — and it is tempting for exactly that reason.

It is not shipped. The lifted row `x² <= s y` is a **nonconvex** quadratic
constraint, so the rewritten model leaves the convex relaxation and routes to the
spatial path. The dual bound came out **looser on every** `squfl` instance. That is
a certification regression under §5, and §1 settles it: a change that improves the
incumbent while degrading the certificate is a regression, however large the primal
number looks. The primal-only figure is the trap here — read alone it reports a
1000× improvement on a change that makes the solver worse at its actual job.

### 19.4 FALSIFIED: a spatial row separator for the same structure

A separator that added perspective rows at the node relaxation was built and
measured `sep_calls = 0` / `nodes_via_mccormick = 0` on reformed models — it never
fired, because the reformed model does not reach the McCormick path where the
separator was installed. Dropped rather than relocated, since §19.3 removes the
reformulation it depended on.

### 19.5 The §5 graduation panel: `DISCOPT_PERSPECTIVE_OA_CUT` is now default-ON (2026-08-20)

Twenty instances, flag OFF then ON back-to-back per instance (interleaved, §9),
60 s each, threads pinned. Every `squfl*` in the corpus, plus the four
non-`squfl` instances the detector fires on (`st_miqp2`, `st_miqp4`, `st_test3`,
`meanvar-orl400_05_e_8`) and the two it does *not*
(`watercontamination0202/0303`, `persp_applied = 0`) as the neutral control.
All twenty are MINIMIZE, so a **higher** bound is tighter.

| instance | applied | gap OFF | gap ON | bound OFF | bound ON | nodes OFF→ON |
|---|---|---|---|---|---|---|
| squfl010-025 | 5750 | −0.000 | −0.000 | 214.11 | 214.11 | 371→371 |
| squfl010-040 | 8000 | −0.000 | −0.000 | 240.60 | 240.60 | 293→293 |
| squfl010-080 | 8000 | −0.000 | −0.000 | 509.71 | 509.71 | 593→593 |
| squfl015-060 | 9000 | 68.945 | **2.446** | 307.51 | 307.51 | 1055→1055 |
| squfl015-080 | 10800 | 104.047 | **15.645** | 296.72 | 296.72 | 703→703 |
| squfl020-040 | 8800 | 85.592 | **0.000** | 183.76 | **184.14** | 1503→1535 |
| squfl020-050 | 9000 | 129.453 | **2.284** | 165.44 | 165.44 | 1151→1151 |
| squfl020-150 | 18000 | 114.749 | **14.082** | 253.21 | **346.46** | 31→31 |
| squfl025-025 | 8125 | 44.806 | **−0.000** | 141.58 | 141.58 | 2303→2303 |
| squfl025-030 | 10500 | 29.997 | **0.543** | 151.04 | 151.04 | 1503→1503 |
| squfl025-040 | 11000 | 114.854 | **18.488** | 127.70 | 127.70 | 1023→1023 |
| squfl030-100 | 15000 | 317.248 | **14.137** | 123.89 | **189.55** | 3→3 |
| squfl030-150 | 9000 | 243.690 | **10.209** | 158.93 | **238.17** | 3→3 |
| squfl040-080 | 9600 | 498.274 | **35.569** | 91.49 | **132.45** | 3→3 |
| meanvar-orl400_05_e_8 | 800 | 6.433 | 6.433 | 98.12 | 98.12 | 31→31 |
| st_miqp2 | 11 | 0.000 | 0.000 | 2 | 2 | 0→0 |
| st_miqp4 | 6 | 0.000 | 0.000 | −4574 | −4574 | 0→0 |
| st_test3 | 1 | 0.000 | 0.000 | −7 | −7 | 0→0 |
| watercontamination0202 | 0 | — | — | none | none | 0→0 |
| watercontamination0303 | 0 | — | — | none | none | 0→0 |

```
gap: better=11 worse=0 unchanged=7
dual bound: tighter=5 looser=0
nodes: more=1 fewer=0
CERT-CLEAN: PASS   NET-POSITIVE: PASS   GRADUATE: YES   CHECKS_EXECUTED 20
```

**Bar 1 (cert-clean).** No bound above its reference optimum, no `optimal →
non-optimal` regression (the three `optimal` instances stay optimal, bit-equal),
no dual bound loosened, no arm losing a bound the other had, and no `infeasible`
where the OFF arm found a point. **Bar 2 (net-positive).** The gap improves on
11 of 18 scored instances and worsens on none; five dual bounds tighten. The two
instances #1064 reported as returning *nothing* after 600 s — `squfl020-150` and
`squfl025-040` — both return incumbents at 60 s.

The single node-count change (`squfl020-040`, 1503→1535) is expected and not a
§5 regime-1 violation: this is a bound-*changing* flag, so the tree is allowed to
move. `watercontamination*` applies zero cuts and is byte-identical on both arms,
which is the §6 evidence that "no change" there means "the detector correctly
declined", not "the panel never ran".

Per §5 the flag is now **default-ON**, with `DISCOPT_PERSPECTIVE_OA_CUT=0` kept
as the opt-out and the plain-tangent path intact.

### 19.5 The round-budget regression test measured the machine, not the budget (2026-08-29)

`test_1064_round_fix_resolve.py::test_the_time_budget_is_what_bounds_the_spend`
failed on `main` at `1b8866ec` with *"budget frac made no difference: 7 attempts
budgeted vs 7 unbudgeted"*, and reproduced on a rerun. It was not a solver
regression, and the budget it tests is correct.

The test ran two full `solve_model` calls with a stub that declines and sleeps
0.3 s, and compared how many times each reached the round gate — the budgeted
arm bounded by `_ROUND_TIME_FRAC * T = 2.0 s` (7 attempts), the unbudgeted arm
expected to run to the solve's own limit. That comparison is only meaningful if
the search reaches the gate many more than 14 times, and how often a
wall-clock-bounded search reaches it is not reproducible. Ten identical runs of
the fixture, one box, one build, arms interleaved (load1 4.5–10.0):

| frac | gate visits | nodes | status | wall |
|---|---|---|---|---|
| 0.2 | 7, 7, 0, 0, 0 | 97, 97, 0, 0, 0 | optimal | 8.6–6.0 s |
| 1e6 | 15, 15, 15, 0, 0 | 31, 31, 31, 0, 0 | feasible/optimal | 10.9–5.7 s |

The `0` rows are the important ones: the model does not always route to
`_solve_miqp_bb` at all, so on this box the test usually failed its own
"round-fix-resolve never ran" precondition — the invariant was untested on any
developer machine and only ever evaluated on CI, where it eventually drew
`7 vs 7`. Entering `_solve_miqp_bb` **directly** is by contrast exactly
reproducible (5/5 runs: 91 nodes, `optimal`, budget built once, gate consulted
once), which is what the wiring test now does.

**Retraction (§11).** Mid-session I told the owner the CI failure was "a real
failure, not flaky" because a rerun reproduced it. The reproduction was real; the
conclusion was wrong. Reruns land on similar runners, so reproducing a
load-sensitive race is not evidence against it being one.

The rule (`_RoundBudget`, `_round_fix_resolve_attempt`) was lifted out of
`_solve_miqp_bb`'s node loop so it can be exercised directly instead of raced to.
That is strictly more coverage, not less: the extracted gate also pins the
opt-out and no-incumbent conjuncts, which nothing tested before, and the whole
file dropped from ~25 s (two flaky tests) to 0.7 s (none). Five mutations of the
production rule — dropping the time term from `may_attempt`, handing an attempt
the solve deadline, dropping the `enabled`/`has_incumbent` conjuncts, not
recording the spend, and bypassing the gate entirely — each fail at least one
test.

**Standing lesson.** A wall-clock-bounded search is not a fixture. Any assertion
that counts how many times such a search reaches an internal gate is measuring
the machine; extract the rule and assert on it directly.


## 20. #1061 root cuts: `DISCOPT_NLPBB_ROOT_CUTS` is sound but not helpful — stays OFF (rejected 2026-08-20)

> **Superseded by §21 (2026-08-20).** The re-run panel below — on a build with
> the #1062 stall fix and the #1098 `gap_certified` correction — passes both §5
> bars, and the flag is now default-ON. §20 is retained as the record of the
> verdict *for the build it was run on* (CLAUDE.md §11), not as current policy.

**Why this was run.** #1061 reports discopt's root dual bound sitting 27.1x above
the reference optimum on `syn40m` and 8.5x on `rsyn0840m`. The root cutting-plane
stage (#781, `DISCOPT_NLPBB_ROOT_CUTS`, default-OFF) was the nearest built lever,
and PR #1094 fixed a real defect in it: `_root_cuts` switched *itself* off on any
model whose objective arrived as a vector block, so on that whole class the stage
had never run at all. With the stage actually reaching those models, the §5
graduation gate became answerable for the first time.

**The panel.** Flag ON vs OFF over the in-repo corpus, 6 shards, 60 s/instance,
**153 instances with complete pairs in both arms**.

| gate | result |
|---|---|
| dual bound | tighter 31, looser **13**, flat 109 |
| primal shortfall | better 4, worse **6**, same 93 |
| total wall | OFF 3015.9 s, ON 3020.8 s (+0.2%) |
| bound above its reference optimum (`RAISED`) | **0 instances** |
| certification regression | **`clay0303hfsg`** (`gap_certified` True → False) |
| **CERT-CLEAN** | **FAIL** |
| **NET-POSITIVE** | **FAIL** |

**Both bars fail, and they fail for different reasons.** Soundness in the narrow
sense holds — no bound in the ON arm rose above its reference optimum in 153
pairs, so the cuts are valid. But §5's cert-clean bar is broader than "no false
bound": `clay0303hfsg` regresses from `gap_certified=True` to uncertified, which
is a certificate lost, and that alone disqualifies the flag.

**The looseners are a coherent family, not scatter.** Every large regression is
`clay*`:

| instance | dual bound OFF → ON |
|---|---|
| `clay0205hfsg` | 1889.99 → **26.89** |
| `clay0304m` | 39347.56 → **6545.0** |
| `clay0303hfsg` | 26669.11 → **19513.27** |
| `clay0304hfsg` | 3915.87 → **1840.0** |

plus two primal losses on the same family (`clay0205m` 0.0% → 233.4% short,
`clay0304m` 0.0% → 4.62% short). A cut round cannot *loosen* a valid dual bound
on its own; what it does is spend root budget and move the trajectory, and on
`clay*` that trade is severely negative. The gains, meanwhile, are real but small
and concentrated in the `fo*`/`m*`/`no*` families (e.g. `fo9_ar2_1` 14.34 → 20.38,
`fo7_ar3_1` 8.08 → 11.10) — 31 tighter against 13 looser is not the broad win §5
asks for, and the primal column is net *negative*.

**Verdict: `DISCOPT_NLPBB_ROOT_CUTS` stays default-OFF.** This is the
`DISCOPT_CUT_INHERIT` shape exactly — sound is not the same as helpful — and §5
says a cert-clean-but-neutral flag stays off. Here it is not even cert-clean. PR
#1094's fix ships on its own merits (the stage silently disabling itself on
vector-block models is a defect whether or not the flag ever graduates) and
carries `Contributes to #1061`, not `Closes`.

**What this does NOT establish.** It does not say root cuts are the wrong idea for
the syn/rsyn class; it says *this* implementation, at this budget, is not ready to
default on. And it leaves #1061's headline untouched: the 27.1x on `syn40m` is a
property of the big-M relaxation itself. The lever that *does* move #1061 turned
out to be elsewhere entirely — a free-column pricing defect in the simplex that
silently disabled OBBT's exact-LP oracle on this whole class — and it ships on its
own branch (`fix/1061-phase1-open-column`), not here.

### 20.1 Amendment: the `clay*` looseners were a *budget* sink, not a bound effect (#1062, 2026-08-20)

§20's REJECT verdict stands as the record of the flag *as it stood on that
panel*. What it could not say is **why** `clay0303hfsg` lost `gap_certified` under
the flag, and the answer turns out not to be about the cuts at all.

A valid cut cannot loosen a valid dual bound, so "the flag produced looser
bounds" was never explicable by the cuts' arithmetic. The entry experiment
(hypothesis, prediction and kill criterion fixed in advance —
`scratchpad/entry_1062_budget.py`) measured the *stage*, not the bound, at
`time_limit=30` (stage budget 6.0 s):

| instance | rounds | improving | cuts kept | wall | % of TL | stop |
|---|---|---|---|---|---|---|
| clay0205hfsg | 16 | **0** | **0** | 7.43 s | **25.8%** | budget |
| clay0303hfsg | 19 | **0** | **0** | 2.39 s | 8.0% | no_cuts |
| syn40m | 20 | 18 | 61 | 1.12 s | 3.7% | no_cuts |
| rsyn0840m | 30 | **30** | 69 | 3.50 s | 11.4% | **rounds cap** |

The loop broke only on budget, the round cap, a dead LP, or a round selecting no
cuts. None detects the case that costs: cuts keep being **found** while the bound
never **moves**. `productive_rounds` counts rounds that *chose* cuts — 16 of 16 on
`clay0205hfsg` — so it reads as fully productive throughout. Both `clay*` hold
their root LP bound at exactly `0.0` in every trace entry and then have every cut
discarded by the end-of-loop quality gate. `clay0205hfsg` spent a quarter of the
whole solve's time limit to hand back nothing, and overran its own 6.0 s budget
(the budget check sits at the loop top, so a round starting under budget runs to
completion). **The flag's looser bounds were time-starved bounds.**

The same table shows the converse defect: `rsyn0840m` stopped on `ROUNDS = 30`
while improving in 30 of 30 rounds, 43% of its budget unspent. The round cap was
binding precisely on the instances the stage helps.

Both are fixed on `fix/1062-root-cut-stall` (a two-round stall guard against the
quality gate's own tolerance; the cap demoted to a runaway backstop; per-round
`bound_trace` / `improving_rounds` / `stop_reason` on `RootCutResult`, which the
loop previously lacked entirely). After it: `clay0205hfsg` 7.43 s → **0.10 s**,
`clay0303hfsg` 2.39 s → **0.10 s**, both with identical output; `syn40m`
unchanged at bound 366.4403; `rsyn0840m` runs to natural cut exhaustion at 36
rounds with its bound tightening 861.77 → 852.11.

**Status.** This does *not* retroactively graduate the flag. It removes the
measured cause of the panel's `cert-clean` failure, which makes a re-run
meaningful; the flag stays default-OFF until a fresh §5 panel clears **both**
bars. Until that panel is scored, §20's verdict is the operative one.

**Update (2026-08-20): that panel has now been scored — see §21.** It clears both
bars and the flag graduated default-ON, so the sentence above ("§20's verdict is
the operative one") no longer holds; it was correct when written and is retracted
here rather than edited, per CLAUDE.md §11.

## 21. #1061/#1062 root cuts, re-run: `DISCOPT_NLPBB_ROOT_CUTS` passes both §5 bars and graduates ON (2026-08-20)

**Why this was re-run.** §20 rejected the flag on a panel that failed *both* §5
bars. Two things changed underneath that verdict:

1. **#1062's stall fix.** The convex B&B's stalled node abstained instead of
   being excluded (#1082), which suppressed the sub-NLP primal heuristic on
   exactly the convex models this flag targets. §20's panel predates it.
2. **#1098's `gap_certified` narrowing.** The §20-era field carried *two*
   meanings. On the OA/mip-nlp route it meant "the printed gap is arithmetically
   valid" — true at a 430% open gap. On the NLP-BB route (`solver.py`) any
   `feasible` exit cleared it, i.e. "the gap is *closed*". A differential panel
   whose two arms take different routes therefore reads a **false certification
   regression** whenever the flag changes which route wins.

**The panel.** Flag ON vs OFF over the in-repo corpus, 6 shards, 60 s/instance,
arms adjacent per instance (§9), threads pinned. **153 instances with complete
pairs in both arms**; every shard reported a non-zero executed-comparison count
and no tracebacks (§6).

| gate | result |
|---|---|
| dual bound | tighter **22**, looser 9, flat 122 |
| primal shortfall | better **6**, worse **1**, same 102 |
| node count | OFF 111 702 → ON 96 860 (**−13.3%**); 58 instances >2% fewer, 2 more, 93 within 2% |
| total wall | OFF 5744.0 s, ON 5774.8 s (**+0.5%**) |
| bound above its reference optimum (`RAISED`) | **0 instances** |
| certification regression (#1098 semantics) | **0 instances** |
| proven-optimal count | OFF 69, ON 69 (no certificate lost) |
| **CERT-CLEAN** | **PASS** |
| **NET-POSITIVE** | **PASS** |

**The two flagged regressions were artifacts, and this was verified rather than
asserted.** The raw scorer — reading the pre-#1098 `gap_certified` straight out
of the logs — flagged `rsyn0805m02m` and `syn40m`. Re-adjudicating all 153 pairs
under the corrected predicate (`gap_certified == (status == "optimal")`, which is
what #1098 makes both routes report) gives:

```
raw cert regressions (pre-#1098 logs) : ['rsyn0805m02m', 'syn40m']
cert regressions under #1098 semantics: []
  -> INVENTED by the loose reading    : ['rsyn0805m02m', 'syn40m']
  -> HIDDEN by the loose reading      : []
```

The "hidden" column matters: a *narrowing* can in principle expose a regression
the loose reading concealed (OFF stays certified, ON turns out to have been an
open gap mislabelled). Zero were hidden, so the correction only removes false
positives here.

`syn40m` is the clearest case — the ON arm is better on **every real quantity**
and lost only the label:

| arm | route | status | objective | bound | `gap_certified` |
|---|---|---|---|---|---|
| OFF | OA (`mip_nlp_trace` present) | feasible | 55.713 (17.7% short) | 292.22 | True |
| ON | NLP-BB (no `mip_nlp_trace`) | feasible | **67.71325557 = the optimum** | **187.88** | False |

Turning root cuts on makes the NLP-BB answer better, so it wins route selection
(`_route_is_better`) and inherits that route's stricter label. Confirmed by direct
re-run of both instances × both arms on the post-#1098 build: both report
`gap_certified=False` in *both* arms, so there is no regression, and ON is better
on both (`syn40m` objective 55.713 → 67.713; `rsyn0805m02m` 1059.08 → 1226.09
with a tighter bound 4386.54 → 4373.31).

**Verdict.** Both bars pass, so under §5 the flag graduates default-ON, keeping
the `DISCOPT_NLPBB_ROOT_CUTS=0` opt-out and the legacy path intact. This
supersedes §20's rejection: §20 remains the correct verdict *for the build it was
run on* (pre-#1062-stall-fix, pre-#1098), and is retained per §11 rather than
edited away.

### 21.1 The panel was not the last gate: the smoke suite caught a false certificate the corpus could not see

Flipping the default to ON with the panel in hand failed `pytest -m smoke`
immediately, on `test_945_nlp_box_and_gap_closure.py::
test_default_solve_path_does_not_certify_a_super_optimal_incumbent`:

```
flag=0: status=optimal obj=2.999999998034762  super-optimal by 1.965e-09
flag=1: status=optimal obj=2.998978315393790  super-optimal by 1.022e-03
```

on the MindtPy constraint-qualification fixture `(x-3)^2 <= 50(1-y)`, whose
exact optimum is 3.0. This is CLAUDE.md §1's worst class — a certificate on a
point that cannot exist — and it outranks §5: a flag does not graduate onto the
default path while an in-repo gate demonstrates one.

**Why 153 corpus instances missed it.** The corpus oracle (`minlplib.solu`) is
compared at a relative tolerance, and the error here is 3.4e-4 relative. It is
also structural rather than statistical: it needs an *active degenerate* row,
where the constraint residual is quadratic in the variable error, so 1e-6 of
violation is 1e-3 of `x`. A panel over well-posed instances has no power against
it. The lesson generalizes past this flag: **a corpus panel is a §5 instrument,
not a §1 one.** The §1 gates are the suites.

**The chain, measured end to end** (`$SP/cq_probe{2,3,4}.py`, each printing an
executed-comparison count per §6):

1. Root cuts tighten the root LP to 2.998981, so the node-1 NLP relaxation
   returns `x = 2.998978` at `y = 1 - 2.1e-8`. That point is genuinely feasible
   — the sliver of `y` buys `50 * 2.1e-8 = 1.05e-6` of big-M slack, exactly
   covering `(x-3)^2 = 1.04e-6`.
2. `y` is integral within tolerance, so the node is integer-feasible and the
   relaxation value equals the incumbent: gap 0 at **node 1**.
3. Snapping `y` to 1 removes that slack: row 0 is now violated by 1.044e-6. The
   1e-6 exit gate sees 9.938e-7 after the `1e-9 * 50` term-scaled forgiveness,
   and passes it by 0.6%.
4. The terminal refine (integers fixed, `bound_relax_factor=0`) returned
   `x = 2.9999999931`, violation **4.8e-17** — the honest point — and the
   adoption rule **rejected it**, because its objective differs from the
   incumbent's by 1.02e-3, outside the rule's ±1e-4 window.

Step 4 is the defect, and it is not specific to root cuts: the ±1e-4 objective
window is the wrong arbiter when the two points *disagree*, because it keeps
whichever is more optimistic — including one the refine has just shown to be
unattainable at that integer assignment. Root cuts only supply a relaxation
tight enough to land on the degenerate boundary, where the flaw is visible.

Fixed on `feat/1061-1062-graduate-nlpbb-root-cuts`: when the objectives disagree
beyond the window, both points are measured with the same arbiter the exit gate
uses (`_nonlinear_point_excess`, declared rows and declared box) and a *strictly
more feasible* point is adopted even though its objective is worse. It cannot
admit a point the exit gate would refuse, and when the two agree within the
window the original branch still applies — so nothing moves on a healthy solve.
After it, flag ON reports `obj = 2.9999999931` with row 0 residual 4.7e-17, and
`pytest -m smoke` is 1079 passed / 1 skipped / 2 xpassed.

**Does this invalidate §21's panel?** No, and the direction matters: the fix can
only ever *replace* an incumbent with a strictly more feasible one at the same
integer assignment. It cannot loosen a bound, cannot manufacture a bound above
an optimum, and cannot turn a certified instance uncertified. The panel's
cert-clean verdict therefore survives the change a fortiori. Its net-positive
column is measured on the pre-fix build and is not re-run; the fix touches only
the terminal point of a solve, not the search.

### 21.2 `rsyn0820m02m`: the row-count hypothesis is falsified, and the cost is per-node NLP effort

The graduation panel's net-positive column is a population statistic, so it is
worth naming what it is averaging over. Re-running #1062's four named instances
plus `rsyn0820m02m` (which is **not** in the 153-instance panel) at 60 s, both
arms adjacent per instance, found one clear loser:

| instance | OFF | ON |
|---|---|---|
| `rsyn0820m02m` (max, opt 1092.09) | obj 244.20, 31 nodes | obj **-39.53**, **3 nodes** |

**Hypothesis (stated before measuring):** the stage appends so many rows that
per-node NLP cost collapses throughput. **Kill criterion:** if the applied cut
count is small relative to the model's rows, the hypothesis is wrong.

**Falsified.** `$SP/probe_0820.py`, `CHECKS_EXECUTED 4`:

```
rsyn0820m02m: declared rows=1074 vars=510
root-cut stage: n_cuts=69 rounds=26 productive=26 stop='budget'
                lp_bound=5220.25 stage_wall=10.6s
rows after solve = 1143  (+69 cut rows, 6.4% of the model)
result: status=feasible obj=-39.531 bound=4786.63 nodes=3 subnlp=1 wall=60.2
stage consumed 10.6s of a 60s budget (18%)
```

69 cuts on 1074 rows cannot be a 10x throughput effect by row count. The stage's
own wall is bounded and behaved (`max(2, min(10, 0.2*T))`, 10.6 s of 60 s), so
the lost time is in the tree: **~1.9 s/node OFF vs ~16 s/node ON**, an ~8.5x
per-node cost increase bought by 6.4% more rows. The cost is therefore in how
much *effort* each node NLP spends on the cut-tightened feasible region, not in
its size. Every round here was productive (26/26) and the loop stopped on
budget, so the stall detector had nothing to catch — this is not the #1062 stall.

No soundness consequence: the bound stays valid (4786.63 >= 1092.09) in both
arms, and the panel's `RAISED` count is 0.

**Not acted on in the graduation PR, deliberately.** Any change to the cut cap
or the per-node effort limit is itself bound-changing and would invalidate the
153-instance panel that the graduation rests on. Recorded here as the entry
measurement for whoever tunes the cut stage next: the lever to test first is
per-node NLP iteration effort under appended GMI/c-MIR rows, **not** the cut
count.

> **Falsified (2026-08-20, issue #1066 — "the throttled MILP default cut budget
> is what leaves the convex rsyn/syn/squfl class uncertified").** After #1102
> made the root cut loop warm dual re-optimize each round instead of cold-solving
> the augmented LP, the Python-facing default (`root_cuts=16, cut_rounds=1,
> cut_select=False`, set in the three pyo3 signatures at
> `crates/discopt-python/src/lp_bindings.rs:1009/1116/1238`) looked like a
> throttle held on for a cost that no longer exists. Entry experiment before any
> implementation, per Dev-Philosophy #4: `/tmp/mono/ab_cutbudget.py`, 16 instances
> drawn by *family prefix* (`rsyn`, `syn`, `clay`, `batchs`, `fac`) filtered to
> those with a `minlplib.solu` oracle and evenly strided — never by naming
> instances (#2) — arms interleaved per instance (#9), arm B injecting
> `root_cuts=500, cut_rounds=15, cut_select=True` by wrapping the Rust entry point
> so nothing but the four cut arguments differs. **Kill criterion, stated in the
> script docstring before the run:** arm B must certify *strictly more* instances
> than arm A with no soundness or certification regression.
>
> **Result: `SOLVED_OPTIMAL A=5 B=5 of 16`, `CHECKS_EXECUTED 72`, `VIOLATIONS 0`.**
> Load gate (#9): the first attempt was **discarded** at load 73 on a 14-core box
> — an unrelated `cargo test --workspace --release` held ~10 cores and starved the
> probe to 26% CPU — and re-run behind a load gate; the scored run sampled
> load1 every 60 s across its own execution: `n=23 min=3.90 median=9.59 max=12.25`.
>
> The budget **does** work as a cut mechanism, and that is exactly what makes the
> negative result informative. Over the 9 instances with a nontrivial root gap,
> arm B closes a **median 23.7%** of arm A's root gap (max 36.3% on
> `rsyn0820m02m`, 33.7% on `rsyn0815m02m`). It is not enough to matter, because
> the gaps it is closing are enormous:
>
> | instance | root gap, arm A | root gap, arm B | closed | nodes in 60 s |
> |---|---|---|---|---|
> | rsyn0805m02m | 57.1% | 44.7% | 21.6% | 3 |
> | rsyn0810m02m | 165.7% | 136.7% | 17.5% | 7 |
> | rsyn0815m02m | 147.4% | 97.7% | 33.7% | 15 |
> | rsyn0820m02m | 338.4% | 215.5% | 36.3% | 3 |
> | rsyn0830m02m | 399.8% | 304.5% | 23.8% | 3 |
> | rsyn0840m02m | 516.2% | 394.0% | 23.7% | 3 |
> | syn30m02m | 126.9% | 95.7% | 24.6% | 31 |
> | syn40m02m | 312.7% | 312.7% | 0.0% | 15 |
>
> Arm B is also **not** uniformly sound-and-neutral elsewhere: it lost
> `clay0205hfsg`'s incumbent outright (`feasible` obj 24140 → `time_limit` obj
> `nan`, on *more* nodes: 337 vs 305), returned a `nan` dual bound on `faclay35`
> where arm A returned a finite one, and cost 21x wall on the easy `fac1`
> (0.1 s / 0 nodes → 2.1 s / 7 nodes) and 5.7x on `syn15m02m`. Cert-clean but
> neither broadly helpful nor free — the `DISCOPT_CUT_INHERIT` disposition
> exactly (Dev-Philosophy #5: sound ≠ helpful). **The default is unchanged.**
>
> **Re-scope — the measurement points somewhere else entirely.** The column that
> matters in the table above is the last one. The rsyn family explores **3 nodes
> in 60 seconds**: 0.05 nodes/s, i.e. ~20 s *per node*, and `faclay35` manages
> 1 node in 62 s (0.02 nodes/s). No root cut of any strength closes a 394% gap
> from three nodes; SCIP and BARON solve these same instances in 0.2–48 s. The
> binding constraint on the #1066 class is **per-node cost on the convex-MINLP
> route**, not cut strength, and any further work on root cut budgets for this
> class is premature until node throughput is within an order of magnitude of the
> reference solvers. Measured throughput on the 11 time-limited rows for whoever
> picks this up: 0.02–0.24 nodes/s on rsyn/faclay, 0.25–0.51 on syn30/40m02m,
> 1.77 on batchs101006m, 5.05 on clay0205hfsg.

### #1066 — the per-node cost was a duplicated LU factorization (2026-08-20)

Following the re-scope above ("the binding constraint on the #1066 class is
per-node cost"), the hypothesis was that the convex-MINLP route pays a redundant
basis factorization per node. Stated before the run: the entry experiment is a
`DISCOPT_PROFILE` counter split of one 60 s solve of `rsyn0820m02m`; the kill
criterion is that the LU-factorization count per warm dual solve comes out at or
below 1.0, which would mean nothing is duplicated and the cost is intrinsic.

It did not. The counters read **2.15–2.20 sparse LU factorizations per warm dual
solve** across three reps — one full refactorization per node beyond the one the
warm dual start already pays. The extra one was `reduced_cost_fix`
(`bnb/milp_driver.rs`): it rebuilt the node basis' sparse LU from scratch and
btran'd it to recover `y = B⁻ᵀc_B`, a vector **the LP solve had already computed
from its own final factorization** and exported as `LpSolve::dual` (both the warm
dual and the cold primal fill it on `Optimal`). A new `Phase::RedCostFix` timer —
the pass runs *outside* `NodeLpSolve`, which is why every earlier phase split
booked it as unaccounted wall — priced it directly.

#### Retraction: the first cut of this change broke the node Farkas fathom

The first implementation unscaled `sol.dual` **in place** right after the node
solve, on the reasoning that reduced-cost fixing was "the only consumer below".
It is not. The `LpStatus::Infeasible` arm verifies the node's Farkas ray against
the *scaled* batch CSC (`ctx.csc`, `ctx.sb`, scaled node bounds), so an unscaled
ray no longer matches the data it is checked against: every verification failed
and provably empty nodes stopped being fathomed. Sound — the arm's failure path
returns a non-pruning `-inf` bound, so no optimum can be cut — but ruinous, and
it wedged a `pytest -m smoke` run for >20 minutes inside a single MILP solve.

The numbers first recorded here (2.17/2.15 LU per warm solve, +71% throughput)
were measured on that broken cut and are **withdrawn**; the table below replaces
them. The A/B gate did not catch it because both arms carried the in-place
unscale — `DISCOPT_MILP_RC_FIX_REFACTOR` only selects the dual *source*, so a
defect in code common to both arms is invisible to it. Lesson for the next
differential flag: an env-var A/B tests the branch, never the code the branch
shares with its control.

The shipped fix leaves `sol.dual` in solve-space and unscales a private copy at
the reduced-cost-fixing call site. `rc_fix_dual_unscale_does_not_break_the_node_farkas_fathom`
pins it: an LP-infeasible model with non-unit row factors that the root ray must
refute in one node — 3 nodes with the in-place unscale restored, 1 without.

#### Measurement (corrected)

Interleaved A/B, same binary, three reps, `DISCOPT_MILP_RC_FIX_REFACTOR=1`
(legacy) vs default (reuse), `rsyn0820m02m`, 60 s, thread-summed phase times.
Load average 9.9 before / 13.0 after — elevated by an unrelated process on the
box, which is what the `pA2` outlier is:

| metric | A r1 | A r2 | A r3 | B r1 | B r2 | B r3 |
|---|---|---|---|---|---|---|
| `RedCostFix` ms | 103,246 | 79,893 | 105,083 | **339** | **338** | **328** |
| node LPs (`NodeLpSolve`) | 34,239 | 18,990 | 38,335 | 59,433 | 61,266 | 58,559 |
| `DualWarmSolves` | 37,668 | 22,499 | 41,912 | 64,241 | 66,376 | 64,019 |
| `LuSparseFactorizations` | 81,368 | 49,551 | 89,912 | 71,373 | 73,525 | 71,167 |
| LU per warm solve | 2.16 | 2.20 | 2.15 | **1.111** | **1.108** | **1.112** |
| wall (s) | 60.32 | 60.50 | 60.20 | 60.31 | 60.21 | 60.23 |
| objective | −39.531007606231725 in all six runs | | | | | |
| MINLP nodes | 3 in all six runs | | | | | |

Reduced-cost fixing went from **96.1 s of mean thread time to 335 ms** (~290x).
Node-LP throughput rose from a median 34.2k to 59.4k in the same ~60.3 s wall,
**+74% on medians** (+96% on means; arm A's spread is 10.2k against arm B's 1.4k,
so the median is the number to quote). The LU-per-warm-solve ratio is the robust
statistic here — it is a within-run ratio, immune to the load that moved arm A's
absolute counts, and it drops 2.15–2.20 → 1.108–1.112.

Wall is pinned at the limit on this instance either way, so throughput — not wall
— is the signal; scoring time-limited and certified instances together is how a
panel like this reads as "no change".

Bound-neutrality gate (`python/tests/data/minlplib_nl`, 66 instances, 20 s each,
scored only where BOTH arms certify): `CERTIFIED_BOTH 48`, `CHECKS_EXECUTED 96`,
`DRIFT 0` — every certified objective within 1e-9 relative and every node count
exactly equal.

Disposition: bound-neutral (§5 regime 1), default-on, legacy path retained as the
fallback for an empty `dual` and reachable via `DISCOPT_MILP_RC_FIX_REFACTOR=1`
for the differential test.

## 22. #1066 route budget: the wall is blind, but capping the OA master is not the fix (2026-08-21)

The #1066 reporter panel — 15 convex MINLPLib instances (`syn`/`rsyn`, `squfl`,
`portfol_classical050_1`, `alan`) at default settings, `gap_tolerance=1e-4`,
`time_limit=60` (600 s on two rows) — still returned **7/15 certified** on
`main` after every linked work item (#1059–#1065) had merged. Two hypotheses
were raised against those rows. One survived; the other is falsified here, and a
claim published earlier in the same session is retracted with it.

### 22.1 Confirmed: the fixed 50 % route budget cuts off routes that are converging

`_CONVEX_ROUTE_BUDGET_FRACTION = 0.5` hands the #1059 auto-route half the
caller's limit and reserves the rest for the spatial fallback. Attribution on
`syn40m` (three arms, interleaved, load recorded):

| arm | status | objective | wall |
|---|---|---|---|
| default (route gets 30 s) | feasible, uncertified | 58.210 | 61.7 s |
| route budget = 1.0 | **optimal** | 67.71325583 | 32.9 s |
| explicit `solver="mip-nlp"` | **optimal** | 67.71325583 | 42.3 s |

Published optimum 67.713256. OA certifies this instance at 33–43 s; the wall
lands at 30 s, so neither path certifies and the panel reports a 17 % gap.

The justification recorded on the constant no longer holds either. It cites
`alan` as a case where "the routed OA path burned the ENTIRE 180 s budget";
`alan`'s OA arm now returns in **0.5 s** with `bound=None`, and the spatial path
certifies 2.925 in 0.2 s / 13 nodes. The constant is defending against a failure
that has since been fixed elsewhere, while causing a new one.

Full 15 × 2 characterization (`t_oa`/`cert_oa` = explicit OA on the whole budget,
`t_sp`/`cert_sp` = the spatial path with the route disabled):

| instance | T | t_oa | cert_oa | t_sp | cert_sp |
|---|---|---|---|---|---|
| syn40m | 60 | 43.5 | **True** | 60.9 | False |
| rsyn0820m | 60 | 60.9 | False | 63.9 | False |
| rsyn0830m | 60 | 60.3 | False | 64.2 | False |
| rsyn0840m | 60 | 60.6 | False | 62.2 | False |
| rsyn0820m02m | 60 | 60.4 | False | 71.8 | False |
| squfl025-040 | 60 | 60.2 | False | 60.6 | False |
| portfol_classical050_1 | 60 | 60.4 | False | 63.0 | False |
| alan | 60 | 0.5 | False | 0.2 | **True** |
| rsyn0805m | 60 | 1.1 | **True** | 60.4 | False |
| rsyn0810m | 60 | 1.3 | **True** | 63.1 | False |
| rsyn0815m | 60 | 15.9 | **True** | 60.2 | False |
| syn30m | 60 | 1.5 | **True** | 28.4 | **True** |
| syn20m02m | 60 | 10.7 | **True** | 60.7 | False |
| squfl020-150 | 600 | 602.0 | False | 609.7 | False |
| squfl015-060 | 600 | 600.8 | False | 37.0 | **True** |

**Handing the route the whole budget is not the fix.** Scored offline against
these traces, `f = 1.0` gains `syn40m` and *loses* `squfl015-060`, where OA burns
all 600 s uncertified and the spatial path certifies in 37.0 s — a wash on count
and a loss on wall. The wall is blind in both directions, and both directions
cost something.

The discriminator is **progress, not gap level**. At the 50 % checkpoint
`syn40m` sits at relative gap 0.147 but is moving fast (0.770 → 0.391 → 0.147),
while `portfol_classical050_1` sits at 0.0045 and is *completely stalled* —
identical bounds from iteration 30 through 33, 154 cuts per iteration buying
nothing, final `bound=None`. A gap-*level* rule (θ = 0.2) extends `portfol` and
costs it its dual bound; a progress rule does not. Scored over all 15 traces:

| policy | certified | wall | rows with no dual bound |
|---|---|---|---|
| fixed f = 0.5 (shipping) | 7 | 1388.2 s | 0 |
| fixed f = 0.75 | 8 | 1521.6 s | 0 |
| fixed f = 1.0 | 7 | 1634.6 s | 1 |
| gap-level f0 = 0.5, θ = 0.2 | 8 | 1372.1 s | 1 |
| **progress-gated f0 = 0.5, δ = 0.25** | **8** | **1376.4 s** | **0** |

Shipped as `DISCOPT_CONVEX_ROUTE_GUARD` / `_RouteProgressGuard`: the route gets
the whole limit and an injected OA `termination_hook` that never fires before
the old checkpoint and then hands back whatever the route has not earned.
**Insufficient evidence is abandon, not continue** — on the four `rsyn` rows the
OA loop completes two iterations in 60 s, offering one finite gap observation and
no trend, and treating that as progress would leave the fallback nothing.

### 22.2 FALSIFIED: capping the OA master to force more iterations

**Hypothesis.** On `rsyn0820m`/`rsyn0830m`/`rsyn0840m`/`rsyn0820m02m` the OA loop
completes only two iterations in 60 s because a single master MILP consumes
almost the whole budget (`_MASTER_NO_INCUMBENT_BUDGET_FRAC = 0.9`, #1062). A
truncated master still yields a valid dual bound for a relaxation of the MINLP,
so capping it per call should buy many more cut rounds and a tighter bound.

**Kill criterion** (stated before the run): *if capping the master leaves the
dual bound no better, or costs the incumbent, on these rows, the hypothesis is
dead.*

**Result: both arms fired the kill criterion.** All four instances are
MAXIMIZE, so the dual bound is an upper bound and *smaller is tighter*:

| instance | optimum | arm | objective | dual bound | iterations |
|---|---|---|---|---|---|
| rsyn0840m | 325.55 | base | −11.413 | 759.439 | 2 |
| | | cap 0.15 | −11.413 | 793.233 ✗ | 7 |
| | | cap 0.30 | −11.413 | 669.653 ✓ | 4 |
| rsyn0830m | 510.07 | base | **497.875** | 728.056 | 2 |
| | | cap 0.15 | 296.403 ✗ | 849.534 ✗ | 7 |
| | | cap 0.30 | 296.403 ✗ | 780.073 ✗ | 4 |
| rsyn0820m02m | 1092.09 | base | −84.863 | 5136.400 | 2 |
| | | cap 0.15 | −83.720 | 5406.735 ✗ | 7 |
| | | cap 0.30 | −83.720 | 5152.472 ✗ | 4 |
| rsyn0820m | 1150.30 | base | 1120.012 | **1184.479** | 2 |
| | | cap 0.15 | 1120.012 | 1436.551 ✗ | 7 |
| | | cap 0.30 | 1120.012 | 1426.337 ✗ | 4 |

`CHECKS_EXECUTED 24`, all rows sound against `minlplib.solu`. The mechanism
works — capping does produce 2 → 4 or 7 iterations — but **more rounds bought
weaker cuts, not better bounds**: the bound is worse on 7 of 8 arm/instance
pairs, and the single improvement (`rsyn0840m` at cap 0.30) is contradicted by
cap 0.15 on the same instance, so it is not an effect. `rsyn0830m`'s incumbent
regresses by 200 units under both caps. The master cap does not ship.

The generalizable lesson: on these instances the OA master's *time* is not the
scarce resource — the *strength of the cut set* is. A master truncated before it
proves optimality returns a bound from a partially explored MILP tree, and
iterating that faster compounds the weakness instead of amortizing it.

### 22.3 Retraction

Earlier in the same session I stated that OA performs "exactly one master MILP
solve in the entire 60 s" on `rsyn0830m`/`rsyn0840m`/`rsyn0820m02m`. That was
inferred from characterization traces that carried a single trace point, and it
is **wrong**: the cleaner low-load `base` arm above measures **two** iterations
and two master calls on all four `rsyn` rows. The substantive observation — that
the OA loop barely iterates on this class — stands; the count does not.

### 22.4 The guard needs OA to check in, or it arrives too late (2026-08-21)

The first graduation panel for `DISCOPT_CONVEX_ROUTE_GUARD` (v1, log
`scratchpad/issue1066/grad_panel_v1_stale.log`) was stopped after ten rows
because those ten rows falsified the v1 design. Both arms of the same
interleaved run, at `time_limit=60`, `gap_tolerance=1e-4`, load 8.1–9.9. Every
instance here is a **maximization** model, so a higher objective is better and a
*lower* dual bound is tighter:

| instance | OFF obj | ON obj | OFF bound | ON bound | OFF wall | ON wall | guard |
|---|---|---|---|---|---|---|---|
| syn40m | 58.2096 | **67.7133 (cert)** | 68.2186 | 67.7133 | 61.6 | **33.5** | 4 calls, no fire |
| rsyn0820m | 1130.1620 | 1120.0124 | 1420.8056 | 1184.4534 | 61.8 | 60.8 | 2 calls, no fire |
| rsyn0830m | 497.8750 | 497.8750 | 766.8364 | 729.1202 | 64.4 | 70.6 | fired 54.61 |
| rsyn0840m | 151.9691 | **−11.4133** | 814.2617 | 764.2488 | 61.0 | 64.9 | fired 55.13 |
| rsyn0820m02m | −84.8635 | −84.8635 | 5257.0875 | 5091.9553 | 60.3 | 70.5 | fired 54.73 |

The bound moved the right way on every row and `syn40m` gained its certificate,
but `rsyn0840m` lost its incumbent outright and `rsyn0820m` lost 10 units. Under
§5 bar 1 ("objective drift within tolerance") that is a failing panel, and the
v1 flag would have stayed OFF.

**Attribution.** The `fired` column is the mechanism. `_MASTER_NO_INCUMBENT_BUDGET_FRAC`
gives the first master `0.9 × remaining`, so widening the route's budget from
`0.5 × time_limit` to the whole limit also widened the first master from ~27 s to
~54 s. The `termination_hook` only runs at the top of an OA iteration, so on the
`rsyn` rows the guard's *second* call did not arrive until ~55 s of a 60 s limit.
Abandoning there is worse than never having tried: the spatial fallback inherits
~5 s instead of the 30 s the fixed split used to hand it, and never finds the
incumbent it finds under OFF. The guard was not wrong about those rows — it was
right and late.

**Why the offline replay missed it.** `scratchpad/issue1066/guard_replay.py`
scored the recorded OA gap traces for certificates and wall only. It never scored
incumbent quality, so it was structurally blind to a policy that trades the
fallback's incumbent for a tighter dual bound, and it scored all four `rsyn` rows
"same". A replay can only falsify what it scores; this is §6 in a form that
passes its own executed-assertion count.

**The fix, and why it is not the falsified master cap.** `solve_oa` takes an
optional `master_checkin_deadline` (seconds of elapsed OA time). `_master_time_budget`
clamps a master solve so the loop returns to the top of an iteration by that
deadline, and the clamp lifts once the deadline passes. The auto-route sets it to
the guard's checkpoint. §22.2 falsified a *different* intervention: capping every
master to a fraction of remaining, which forced more rounds of weaker cuts and cost
`rsyn0830m` 200 units of objective. This truncates at most the one master that
would cross the point where the caller has already said it will decide, and only
while the route has shown no progress. It is refused without a `termination_hook`
to read it, because a master truncation nobody acts on is exactly §22.2.

**Entry experiment** (stated kill criterion: if `rsyn0840m`'s ON incumbent does
not return to ≈151.97 while `syn40m` still certifies, the design is dead and the
flag stays OFF). Interleaved, `CHECKS_EXECUTED 8`, `VIOLATIONS 0`,
log `scratchpad/issue1066/entry_v2.log`:

| instance | arm | status | objective | bound | wall | guard |
|---|---|---|---|---|---|---|
| syn40m | off | feasible | 58.2096 | 68.2186 | 61.7 | — |
| syn40m | on | **optimal, certified** | 67.7133 | 67.7133 | 41.3 | 5 calls, no fire |
| rsyn0840m | off | feasible | 151.9691 | 818.2426 | 62.7 | — |
| rsyn0840m | on | feasible | **151.9691** | 802.0252 | 61.2 | fired **30.53** |

The fire time moved from 55.1 s to 30.5 s, `rsyn0840m`'s incumbent is bit-identical
to its OFF arm, and `syn40m` still certifies. `syn40m`'s masters never approach the
checkpoint, so the clamp never binds there — which is the property that lets one
mechanism serve both rows. Graduation is scored on the full v2 panel
(`grad_panel_v2.json`), not on this experiment.

### 22.5 `DISCOPT_CONVEX_ROUTE_GUARD` graduates default-on (2026-08-22)

Panel: 79 instances -- the #1066 reporter's 15 at their reported limits (60 s,
600 s on `squfl015-060` and `squfl020-150`) plus the 64 in-repo corpus instances
at 20 s. Arms run back to back per instance so a load excursion hits both, each
behind a `load1 <= 10` gate, every row scored against `minlplib.solu` in the
model's own sense. Log `scratchpad/issue1066/grad_panel_v2.log`, data
`grad_panel_v2.json`.

| criterion | OFF | ON |
|---|---|---|
| certified | 55 / 79 | **56 / 79** |
| total wall | 1817.3 s | **1799.5 s** |
| certificates gained / lost | — | 1 / 0 |
| incumbents better / worse | — | 1 / 0 |
| dual bounds tighter / looser | — | 6 / 3 |

**Bar 1, cert-clean: PASS.** 290 soundness checks executed, 0 violations. No
incumbent beat its reference optimum, no dual bound crossed one, no
`gap_certified=True` row regressed to uncertified, no row lost a dual bound it
had, and the only objective that moved moved the right way (`syn40m`
58.2096 -> 67.7133 on a maximization model). The three looser dual bounds
(`casctanks` 6.3109 -> 6.2497, `rsyn0840m` 808.84 -> 820.55,
`squfl020-150` 373.65 -> 353.18) are all on rows uncertified in **both** arms,
and all remain on the valid side of their reference optimum.

**Bar 2, net-positive: PASS,** though modestly: +1 certificate, −17.8 s total
wall, 6 bounds tighter against 3 looser, nothing regressed. The certificate
gained is `syn40m`, the row #1066 was opened about. The guard *fired* on 11
instances spanning syn/rsyn/squfl/portfol/clay/cvxnonsep/tls, so the budget it
reclaims is a class-wide effect and not a `syn40m` special case — on 10 of those
11 it cut a dead route short without costing anything, which is the half of the
mechanism that shows up in the wall column rather than the certificate column.

Default flipped to on. `DISCOPT_CONVEX_ROUTE_GUARD=0` restores the fixed
`_CONVEX_ROUTE_BUDGET_FRACTION` split, and that path stays tested
(`python/tests/test_1066_route_progress_guard.py::TestGraduatedDefault`,
`test_1059_route_fallback.py::test_auto_route_gets_a_fraction_of_the_limit`).

## 17. #1119 singular-tangent binding trigger: the observable is anti-correlated with payoff (falsified 2026-08-23)

#1115 shipped the singular-endpoint tangent (`SolverTuning.singular_tangent`,
`singular_tangent_lazy`) **default-OFF** because its timing panel failed gate 2:
sound and bound-helpful on the `kriging_peaks` family, but +25.6 % wall on
`eq6_1` and +54.2 % on `maxmin` for no bound at all. #1119 was the successor
hypothesis: the separator fires on the **operator** (a `sqrt` / `asin` / `acos` /
`acosh` / fractional-power atom with a singular endpoint), and the fix is to fire
on whether the recovered facet actually **binds** — keep the rows that constrain
the LP, drop the ones that do not, and the cost goes away where the gain is
absent.

Kill criterion, quoted from the issue: *if the binding fraction does not separate
the gaining instances (`kriging_peaks-full*`) from the paying ones (`eq6_1`,
`maxmin`) — i.e. if rows bind at a similar rate in both groups — then binding-rate
is not the predictor, a hit-rate gate cannot recover the cost, and this direction
is dead. Record the falsification and stop rather than reaching for a second
heuristic.*

### The entry experiment

`MccormickLPRelaxer` now tallies, per emitted batch, how many singular-tangent
rows are tight at the optimum of the LP they were added to
(`singular_tangent_stats()`; `_ST_BINDING_TOL = 1e-7` relative, the separator's
own violation scale). Verified **bound-neutral** first, per §5: 40/40 exact
`node_count` / `objective` / `bound` / `status` identities across five instances
× {flag OFF, flag ON}, instrumentation present vs stashed. Panel:
`scratchpad/issue1119/binding_probe.py`, `max_nodes=200`, `time_limit=120`,
`deterministic=True`, flag + lazy placement ON.

| instance | #1115 class | rows | binding | **binding_frac** | Σ LP obj gain | gain/row |
|---|---|---|---|---|---|---|
| `eq6_1` | pays +25.6 % wall, gains nothing | 22 874 | 22 874 | **1.0000** | −1.4e−13 | ~0 |
| `maxmin` | pays +54.2 % wall, gains nothing | 23 189 | 22 214 | **0.9580** | 0.2116 | 9.1e−6 |
| `kriging_peaks-full050` | gains 1.9 % of gap | 5 418 | 4 610 | **0.8509** | 300.2 | 5.5e−2 |
| `kriging_peaks-full100` | gains 1.6 % of gap | 8 976 | 8 234 | **0.9173** | 594.4 | 6.6e−2 |

### Verdict: falsified, and in the worst of the three available ways

1. **Binding is near-universal, because it is near-tautological.** A row is
   emitted precisely because it is violated at the current LP point, so the
   re-solve that follows lands on it. The whole population sits in 0.85–1.00.
2. **What separation exists runs backwards.** The two instances that *pay* have
   the two *highest* binding rates; the two that *gain* have the two lowest. A
   gate that keeps high-binding rows keeps exactly the rows that buy nothing.
3. **The gate cannot recover the cost even in principle.** `eq6_1` has **zero**
   non-binding rows: a rule that drops non-binding rows drops 0 of 22 874 and
   saves 0 % of the +25.6 % it exists to remove. `maxmin` drops 975 of 23 189 —
   4.2 % of the rows against +54.2 % wall. Meanwhile on `kriging_peaks-full050`
   the same rule discards 808 of 5 418 (14.9 %) of the rows on the instance the
   feature is *for*. Zero saving where it must save; collateral where it must not
   cut.

The direction is dead. Per the issue's own instruction, stopping here rather than
reaching for a second heuristic.

### What is deliberately NOT being proposed

Σ LP-objective gain per row does separate the two groups, by three to four orders
of magnitude (~0 and 9.1e−6 for the payers; 5.5e−2 and 6.6e−2 for the gainers), and
an age-out gate reading it is the obvious next thought. It is not being built, for
three reasons and none of them is effort:

* It is a **different hypothesis** from the one #1119 authorized, and the issue's
  kill criterion explicitly forbids substituting one when the first dies.
* The figure is **unnormalized across objective scales** (`eq6_1`'s bound is
  −0.497, `kriging_peaks-full100`'s is −345.6), so the four-point spread is not
  yet evidence of anything scale-free.
* The population is **tiny**. A prefilter over MINLPLib for instances whose `.nl`
  contains `o39`/`o51`/`o52`/`o53` or a fractional-power exponent yields 164
  candidates; screening the 96 smallest (`max_nodes=1`, 15 s, flag + lazy ON;
  stopped at `tls7`, whose root does not finish inside the budget) registers a
  spec on 18 and emits a row on **8**:

  | instance | rows | binding | binding_frac | Σ obj gain |
  |---|---|---|---|---|
  | `eq6_1` | 300 | 300 | 1.0000 | −5.6e−17 |
  | `kriging_peaks-full050` | 170 | 80 | 0.4706 | 3.8e−05 |
  | `kriging_peaks-full030` | 136 | 76 | 0.5588 | 5.6e−05 |
  | `kriging_peaks-full020` | 24 | 24 | 1.0000 | 1.2e−04 |
  | `kall_ellipsoids_tc03c` | 16 | 16 | 1.0000 | 0 |
  | `kriging_peaks-full010` | 8 | 8 | 1.0000 | 3.8e−05 |
  | `tspn12` | 2 | 2 | 1.0000 | 8.5e−14 |
  | `tspn15` | 1 | 1 | 1.0000 | −8.5e−14 |

  Same shape at the root as at 200 nodes, and more starkly: the two payer-profile
  instances (`eq6_1`, `kall_ellipsoids_tc03c` — many rows, zero gain) bind at
  1.0000, while the two `kriging_peaks` members with enough rows to have a rate
  bind at 0.47 and 0.56. The in-repo 66-instance corpus tells the same story from
  the other end: 12 files contain a singular opcode, 2 emit any lazy row at all
  (`tspn08` 1 row, `tspn12` 3), both at ~1e−13 of bound. A threshold fitted to
  four named instances out of a population this size is the single-problem
  solution CLAUDE.md §2 rejects, not a class fix.

`singular_tangent` therefore stays **default-OFF**, which is already its shipped
state; #1115's flag and its lazy-placement variant remain in tree, tested, and
opt-in. The accounting stays in `MccormickLPRelaxer` — it costs one dot product
per emitted batch on a path that only runs when the default-off flag is on, and it
is how this verdict would be re-checked.

## 23. #1066 master cut budget: raising it is falsified; probe-then-escalate is the fix (2026-08-29)

§22 established that the #1066 rows lose because a single OA master MILP eats
almost the whole 60 s budget, and that capping the master is not the fix. This
section resolves what the master's cost actually is, records the falsification of
the obvious remedy, and reports the policy that replaced it.

### 23.1 The stale constant

`milp_simplex` is the single Python funnel through which every in-house MILP
reaches the Rust driver, and it passed the driver **no cut options at all** — so
every solve silently inherited the binding's defaults, `root_cuts=16`,
`cut_rounds=1`, `cut_select=False`. Those numbers were set in #334 (commit
`03f84a62`, 2026-06-27) against the *cost* of cutting: back then each round of
the root loop re-derived the augmented LP from a cold slack basis, so a second
round cost a full root solve — 14 cold root solves were 23.1 s of a 24.2 s cut
loop on the `rsyn0840m` master. #1102 removed that cost by warm-starting each
round from the previous round's basis. The budget chosen against it was never
revisited.

### 23.2 Entry experiment: raising the budget, 10 instances

Hypothesis: the legacy budget is now mis-set, and raising it to
`root_cuts=200, cut_rounds=10, cut_select=True` lets the master close inside the
OA loop's per-iteration share. Kill criterion: dead if no row gains a certificate
and no dual bound tightens materially. `CHECKS_EXECUTED 40`, `VIOLATIONS 0`:

| instance | OFF (legacy 16/1) | ON (200/10/select) |
|---|---|---|
| `rsyn0820m` (max) | feasible, bnd 1435.84, 63.6 s | **optimal, certified** 1150.3005, 20.4 s |
| `rsyn0830m` (max) | obj 497.87, bnd 744.10 | obj 504.59, bnd 523.45 |
| `rsyn0840m` (max) | obj 151.97, bnd 839.93 | obj 325.55, bnd 500.03 |
| `rsyn0820m02m` (max) | obj −65.28, bnd 5227.41 | obj −24.15, bnd 4359.66 |
| `syn40m` | certified, 30.0 s | certified, 1.4 s |
| `syn20m02m` | certified, 7.9 s | certified, 2.9 s |
| `rsyn0805m` | certified, 1.1 s | certified, 2.8 s (**cost**) |
| `squfl025-040` (min) | bnd 144.64 | bnd 122.91 (**regression**) |
| `portfol_classical050_1` | obj −0.09071, bnd −0.09743 | tie |
| `alan` | certified, 0.5 s | certified, 0.5 s |

The kill criterion was not met — a certificate was gained and four bounds moved
substantially — so the mechanism was carried to a graduation panel.

### 23.3 FALSIFIED: no static budget is safe (graduation panel, 79 instances)

The corpus-wide panel **failed §5 bar 1**. `CHECKS_EXECUTED 291`,
`VIOLATIONS 1`, `ROWS_EXERCISED 37/79`. Certified 56/79 in both arms: the raised
budget *gained* `rsyn0820m` and **lost `tls2`** — a certification regression, which
bar 1 forbids with zero slack. Total wall 1797.6 s → 1722.4 s; five bounds
tighter, four looser.

Root cause, measured standalone on `tls2`'s masters (tiny: 46 ub rows, 6 eq rows,
37 cols, 33 integer):

| `tls2` master0 | status | bound | nodes | wall |
|---|---|---|---|---|
| legacy 16/1 | **optimal 3.10** | 3.10 | 241 | 0.0 s |
| 200/10/select | feasible | 2.43 | 58 923 | 60.0 s |
| 100/10/select | feasible | 2.43 | 64 705 | 60.0 s |
| 64/5/select | feasible | 2.30 | 31 631 | 16.1 s |
| 32/5/select | feasible | 2.30 | 31 631 | 16.0 s |

Same shape on masters 3 and 6 (515 and 595 nodes, 0.0 s at the legacy budget; the
strong arms on master 6 find a *worse* incumbent, 8.30 vs 5.30). No soundness
violation — the optimum stays inside `[bound, incumbent]` on every arm — but the
conclusion is binding: **a master that closes in a few hundred nodes at 16 cuts is
overhead territory, and the extra rows derail its search.** Neither budget
dominates, and no static raise is safe. Treat this as a negative result: do not
re-propose raising `root_cuts`/`cut_rounds` unconditionally.

Sub-hypotheses falsified in the same sweeps, also binding:

* `gmi_cuts=False` is far worse than legacy on 3 of 4 `rsyn` masters.
* `node_propagation=True` is neutral-to-harmful.
* `root_cuts >= 500` collapses node throughput.
* `root_cuts=16, cut_rounds=10, cut_select=True` is insufficient — the *cap*
  matters, not merely the number of rounds.

### 23.4 The design that replaced it: probe, then escalate

Since nothing in a master's shape predicts which class it is in, the policy
measures instead of guessing: run the cheap budget under a **node cap**, and
spend the strong budget only on a master that cap fails to close. Both attempts
bound the same MILP, so either one's dual bound is valid and either one's
incumbent is feasible; the merge takes the better of each and can never invent a
bound neither attempt proved. The second attempt is seeded with the probe's
incumbent (the driver re-validates a seed and silently drops one it cannot prove
feasible, so seeding cannot manufacture a certificate).

Entry experiment on 10 captured masters, cap 20 000 nodes, 60 s:

| master | escalates? | policy | legacy alone | strong alone |
|---|---|---|---|---|
| `tls2` masters 0/3/6 | **no** | optimal, 0.0 s | optimal, 0.0 s | feasible, 60 s |
| `rsyn0820m` m0 | yes | optimal 1.6 s | optimal 11.4 s | optimal 0.7 s |
| `rsyn0830m` m0 | yes | optimal 1.1 s | optimal 49.2 s | optimal 0.3 s |
| `rsyn0840m` m0 | yes | **optimal 33.5 s** | feasible 63.3 s | optimal 32.4 s |
| `rsyn0820m02m` m0 | yes | bnd −4152.9 | bnd −5015.8 | bnd −4156.8 |
| `squfl025-040` m0/m5 | **no** | optimal (1 n, 23 n) | optimal | optimal |
| `portfol_classical050_1` m0 | **no** | optimal, 0.0 s | optimal | optimal |

The policy keeps every `rsyn` win and declines to escalate on `tls2`, `squfl` and
`portfol` — the three classes the static profile hurt.

**Retraction (CLAUDE.md §11).** The probe-overhead half of the stated kill
criterion — "dead if probe overhead exceeds ~15 % of the strong arm's wall on the
`rsyn` masters" — **fails as written**: the probe costs 0.9 s against a 0.7 s
strong wall on `rsyn0820m` (129 %). The criterion was unmeasurable, not the design
unsound: a node-capped probe costs a roughly fixed ~1 s while the strong wall
ranges 0.3 s → 32 s, so the ratio tracks the denominator rather than the policy.
The decision-relevant quantity is absolute overhead — ~0.8–1.1 s per *escalating*
master against a 54 s master budget, and zero on a master that declines — and the
end-to-end panel in §23.5.

The shipped cap is **5 000 nodes**, chosen from the measured node counts rather
than taste: every master the legacy budget closes fast closes well inside it
(`tls2` at 241/515/595 nodes), and every master that needs the strong budget was
still open at 20 000 (all four `rsyn`). 5 000 sits ~8× above the first class and
far below the second, so it classifies identically to the 20 000 cap the entry
experiment ran at while costing ~4× less where it escalates.

### 23.5 Graduation panel: both bars pass (2026-08-29)

Same 79-instance manifest, same scorer and same machine as the §23.3 panel that
the static profile failed, so the two are directly comparable. Arms interleaved
per instance behind a load gate (CLAUDE.md §9); `DISCOPT_MILP_CUT_BUDGET`
off/on.

`CHECKS_EXECUTED 292`, `VIOLATIONS 0`, `ROWS_EXERCISED 37/79`.

**Bar 1 — cert-clean.** Zero violations: no incumbent past its `minlplib.solu`
reference, no dual bound crossing one, no row losing a bound it had, and — the
clause the static profile broke — **no certification regression**. Certificates
56 → 57: `rsyn0820m` gained, nothing lost. `tls2`, whose certificate the static
profile destroyed, is now bit-identical across arms (`obj 5.299999999988933`,
`bound 5.299999976086654`, 21.4 s both) because the probe closes each of its 11
masters and declines to escalate. `portfol_classical050_1` is likewise identical.

**Bar 2 — net-positive.** Every direction moves the right way:

| | OFF (legacy only) | ON (probe-then-escalate) |
|---|---|---|
| certified | 56/79 | **57/79** |
| dual bounds moved | — | **5 tighter, 0 looser** (of 78 compared) |
| total wall, all rows | 1796.6 s | **1712.3 s** (−4.7 %) |

Tighter bounds: `rsyn0820m` 1435.8 → 1150.3, `rsyn0830m` 738.3 → 517.1,
`rsyn0840m` 816.8 → 499.3, `rsyn0820m02m` 5216.2 → 4360.5 (all max sense, so
lower is tighter), `squfl025-040` 144.882 → 144.993 (min sense) — the row the
static profile *loosened* to 122.9.

Largest wall movements, all improvements, none a regression:

| instance | OFF | ON | |
|---|---|---|---|
| `rsyn0820m` | 63.5 s uncertified | **20.2 s certified** | −43.2 s |
| `syn40m` | 29.1 s | 2.2 s | −26.8 s |
| `rsyn0815m` | 13.5 s | 3.4 s | −10.0 s |
| `syn20m02m` | 7.5 s | 3.4 s | −4.1 s |

No exercised row got more than 2 s slower, and `rsyn0805m` — which the static
profile taxed 1.1 → 2.8 s — is 1.1 → 1.0 s, because its masters close inside the
probe cap and never reach the strong budget. This is the point of the design: the
cost is paid only where the cheap budget has already been shown to fail.

Both bars clear on one run, which under the 2026-07-17 policy suffices, so
`_MILP_CUT_BUDGET_DEFAULT` graduates to `True`. `DISCOPT_MILP_CUT_BUDGET=0`
remains the opt-out and restores the single legacy solve exactly; that path stays
covered by tests.

### 23.6 Known defect uncovered, not fixed here

The Rust root cut loop (`crates/discopt-core/src/bnb/milp_driver.rs`, the
`for _round in 0..opts.cut_rounds` loop) **never consults `time_limit_s`**. At the
legacy `cut_rounds=1` this is invisible; at the strong budget's 10 rounds a master
can in principle spend its whole deadline cutting before a single B&B node runs.
The escalation is not exposed to it in any measurement here — the strong arm is
entered only after a node-capped probe has already returned, and no panel row hit
it — but the loop should honour the deadline regardless of who calls it.

## 24. #1066 root cuts: the stage's time budget never covered the stage (2026-08-29)

§23's probe-then-escalate fixed the OA *master*. It did not close `rsyn0830m`
or `rsyn0840m` at default settings, so this is where the remaining wall went.

### The measurement

A default solve of `rsyn0830m` (`time_limit=150`, `gap_tolerance=1e-4`) under
`cProfile`, against the escalation-ON tree. Top of the cumulative profile:

```
   ncalls  tottime  cumtime  filename:lineno(function)
        1   81.281   81.281  discopt/solvers/_root_cuts.py:276(_solve_lp)
        1    0.003   75.230  discopt/solvers/mip_nlp.py:662(solve_mip_nlp)
        8   74.469   74.469  {built-in method discopt._rust.solve_milp_csc_py}
```

**A single `_solve_lp` call cost 81.3 s of a 150 s solve.** The two figures are
disjoint (81.3 + 75.2 ≈ the 150.6 s wall): the root cutting-plane stage runs to
completion, and only then does the OA search get what is left. The instance
finishes `feasible`, not `optimal`, having spent 54% of its budget in a stage
whose caller allots it `max(2.0, min(10.0, 0.2 * time_limit))` = **10.0 s**.

### The defect

`generate_root_cuts`' docstring says "``time_budget_s`` bounds the stage's wall
time." It did not, in two independent ways:

1. **The clock started in the wrong place.** `t0 = _time.perf_counter()` sat
   *below* the initial `obj, x, duals, h = oa_converge()`. The whole OA
   prologue — up to `OA_MAX_ITERS` = 60 LP solves — ran before the budget was
   armed. Nothing measured it and nothing could stop it.
2. **The check was between rounds, and the overrun is inside one call.** Even
   with the clock started correctly, `if perf_counter() - t0 > time_budget_s`
   is only consulted at the top of the round loop. `_solve_lp` passed no
   `time_limit` to HiGHS, so one LP could run arbitrarily long — and on
   `rsyn0830m` exactly one did. **A between-rounds budget cannot bound a stage
   whose unit of work is unbounded.** This is the same shape as the Rust
   root-cut-loop deadline defect recorded in §23.6.

Note which of these the 81.3 s was: `ncalls` is **1**. Not 60 cheap LPs adding
up past a budget — one LP that never had a deadline.

### The fix (`DISCOPT_ROOT_CUT_DEADLINE`, shipped default-OFF; default-ON since §25.9)

- The stage clock (`t_stage`) starts before the prologue, and `_remaining()`
  is what every LP is bounded by.
- `_solve_lp` gains a `time_limit` and sets HiGHS' own `time_limit` option,
  floored at 1e-3 — HiGHS reads `<= 0` as *no limit*, which would silently
  restore the overrun.
- `oa_converge` checks the remaining budget between its iterations.
- Budget exhausted before the first LP closes → the stage returns no cuts,
  which is identical to the stage being switched off.

**Soundness.** Truncation can only ever *remove* cuts. A partially converged OA
is an outer approximation over *fewer* constraints than the true feasible set —
a relaxation of a relaxation — so its bound and every cut separated from it stay
valid; only their strength is given up. There is no arm of this change that can
produce a bound tighter than the truth.

**Why it still ships default-off.** It is bound-changing (CLAUDE.md §5 regime 2):
on an instance whose prologue outruns the budget it changes which cuts the stage
separates, hence that instance's root bound. Soundness is not the open question —
*net-positive* is. Spending 81 s of root cuts is not obviously worse than not
spending it; the graduation panel is what answers that, and until it clears both
bars the flag stays off.

### Verification

Deterministic and load-immune: a fake `perf_counter` the stub advances, so no
assertion here depends on machine load (CLAUDE.md §9). Five new tests in
`python/tests/test_nlpbb_root_cuts_781.py`. Mutation battery, each restored to
identical afterwards:

| mutation | result |
| --- | --- |
| round-loop clock starts late in both arms (the original bug) | 1 failed |
| prologue LPs unbounded (deadline only inside the round loop) | 1 failed |
| HiGHS never gets the `time_limit` option | 1 failed |
| no positive floor on the limit handed to HiGHS | 1 failed |
| the flag defaults ON | 1 failed |
| flag OFF also gets a deadline (legacy path not intact) | 1 failed |

A first battery run reported the bug-revert mutation as *surviving*. It was the
mutation that was wrong, not the test: it neutralised `_remaining()` but left
`t0 = t_stage`, so the round-loop check still fired at the same point. Recorded
because "the mutation survived" and "the test is vacuous" look identical from
the exit code, and only reading the mutation apart from the result tells them
apart.

### The owed panel (tracked in #1141) — PAID, and the flag graduated: see §25.9

> **Settled 2026-08-31.** The panel below was run, failed bar 1 on `tls2`, the
> mechanism behind that failure was found and fixed, and the re-run cleared both
> bars. `DISCOPT_ROOT_CUT_DEADLINE` is **default-ON** as of §25.9; everything
> from here to the end of §24 is the debt as it stood, kept for the record. Note
> that §25.9 also **retracts** the root cause the first panel published.

`DISCOPT_ROOT_CUT_DEADLINE` merged default-OFF, which meant the shipped default
was the arm where the docstring's promise is false. That is acceptable only for
as long as the graduation panel is actually owed to someone, so it is recorded
here and in **#1141**: the flag graduates or is deleted, and "neither" is not an
outcome. A flag that ships off and is never panelled is the dead flag CLAUDE.md
§3 forbids; the difference between this and that is whether the debt is written
down.

Re-confirmed live on `main` at 2026-08-30, before merging — the defect is not an
artefact of the #1066-era tree:

- `_root_cuts.py` calls `oa_converge()` and only *then* sets `t0`, so the
  prologue is still outside the budget.
- `_solve_lp` still sets `output_flag` and nothing else, so no LP carries a
  deadline.
- `nlpbb_root_cuts_enabled()` is **default-ON** (graduated 2026-08-20, §21) and
  `solver.py` hands the stage `max(2.0, min(10.0, 0.2 * time_limit))`, so this
  is a default-path stage with a budget it cannot enforce, not an opt-in one.

The panel to run is the standard §5 regime-2 A/B — `DISCOPT_ROOT_CUT_DEADLINE`
ON vs OFF over the in-repo corpus — under a load gate (§9), since *net-positive*
here is entirely a wall-clock claim. Soundness is not what the panel is for:
truncation only removes cuts, so neither arm can produce a bound tighter than
the truth. The question is whether 81 s of root cuts buys more than 81 s of
branch-and-bound, and only the panel answers it.

## 25. #1141 convex-MINLP class: the missing capability, a false dual bound, and a restoration that never converged (2026-08-31)

#1066 closed at 14/15. The row it could not close, `portfol_classical050_1`, is not
closeable by tuning the OA loop: on the certified-convex class discopt solves an
**NLP at every node** where SCIP solves an **LP with gradient cuts** — 38.9 ms/node
against 3.0 — and explores *more* nodes for it. #1141 records four tuning-level
fixes already falsified against that row. This section resolves what the missing
capability was, reports two soundness defects that building it uncovered, root-causes
the restoration failure the issue also reported, and records which of the three new
flags graduated.

Outcome, up front:

| flag | verdict | evidence |
|---|---|---|
| `DISCOPT_OA_NODE_CUTS` | **default ON** | §25.4 |
| `DISCOPT_OA_ELASTIC_RESTORATION` | **default ON** | §25.6 |
| `DISCOPT_OA_INFEASIBLE_NOGOOD` | **stays OFF** | §25.7 |
| `DISCOPT_ROOT_CUT_DEADLINE` (§24's) | **default ON** | §25.9 |
| convex route target: HiGHS → `"oa"` | **retargeted** | §25.10–25.11 |
| routed OA master: in-house → HiGHS (`DISCOPT_CONVEX_ROUTE_OA_MASTER`) | **in-house `auto` retired 2026-10-04**; always HiGHS | §25.13 |

### 25.1 The capability

`oa.py`'s `node_callback` — gradient (ECP) cuts separated at **fractional** node LP
solutions, which is exactly what SCIP does — has existed since the SHOT work. It was
wired to nothing usable:

| backend | fractional-node hook |
|---|---|
| `gurobi.py` | implemented (MIPNODE) |
| `milp_highs.py` | refused; HiGHS 1.12 declares `kCallbackMipDefineLazyConstraints` and binds nothing to it |
| `milp_simplex.py` | refused; the Rust driver's hook fired only at integer-feasible points |

So without a commercial license every node either paid a full NLP (expensive, what we
do) or ran on a relaxation that ignored the nonlinear constraint (weak). SCIP is cheap
*and* tight because it re-separates at each node's fractional LP.

The Rust driver now has the hook (`MilpNodeHook` / `MilpNodeVerdict` /
`solve_milp_node_hooked`): it fires at fractional node relaxations, stages the
globally-valid rows the separator returns, and re-queues the node so it re-solves
against them. Two budgets bound it — `node_hook_rounds` (separation rounds per node)
and `node_hook_cut_cap` (rows per solve) — and a zero budget is treated as no hook at
all, so an unhooked search stays bit-for-bit identical.

The asymmetry with the lazy hook is the design point. A lazy veto is **mandatory**: it
is the only thing keeping a point out of the incumbent, so a vetoed node is re-queued
and exhausting the re-queue cap costs certification. A node separation is
**optional**: a fractional LP solution is not an incumbent candidate, it only tightens
a relaxation, so exhausting either budget imports the node's own valid LP bound and
leaves certification untouched.

The SHOT profile no longer requires Gurobi — the hook it needs now exists in-house —
while the HiGHS master is still refused for SHOT, since it separates only at
integer-feasible incumbents.

### 25.2 Soundness defect 1: `bound = objective` at an `"optimal"` exit

Building the differential panel produced an arm that certified `optimal` at
−0.10088167 on an instance whose optimum is −0.10091959. The cuts were not at fault:
215 separator rows checked against the verified optimum and against sampled feasible
points, 0 invalid; 100 random MILPs with valid non-cutting node rows left the
certified objective unchanged; 200 brute-force-checked solves over 100 randomized
convex MINLPs with genuinely cutting rows agreed with enumeration on every arm.
Replaying the exact system the driver was handed — static rows plus every separator
row — as a plain MILP found −0.10091959, so the driver's own exit was the false one.

Root cause, and it is **pre-existing and not about #1141's hook at all**:
`milp_simplex` published `bound = objective` on a driver exit of `"optimal"`, on the
reasoning that a proven optimum has incumbent == dual bound. That holds only at gap
**zero**. `"optimal"` from the driver means optimal *within* `gap_tol`
(`decide_status` takes `tm.gap() <= opts.gap_tol`), and `TreeManager::gap` normalises
by `max(|incumbent|, 1.0)` — so on an objective of magnitude 0.1 a 1e-4 "relative"
tolerance is 1e-4 **absolute**, i.e. 1e-3 relative. `solve_lp_nlp_bb` then republished
that number as the MINLP's dual bound.

`_certified_bound` now publishes the engine's own `global_lower_bound` (already
floored by the #598 unresolved-fathom floor and capped at the incumbent), and the lazy
entry point reports the real gap rather than a hardcoded `0.0`. A genuinely drained
tree loses nothing — its frontier bound equals the incumbent. Regression tests fail
before the fix (`published dual bound -0.5420000000000001 is above the true optimum
-0.5430000000000001`) and pass after.

The same `bound = objective`-at-`"optimal"` reading should be audited in the other
MILP wrappers (`milp_highs`, `milp_pounce`, `gurobi`); only `milp_simplex` was touched
here.

### 25.3 Soundness defect 2: an integer-free OA loop certified a local minimum

The corpus panel flagged `trig` (MINLPLib: one continuous variable on `[-2, 5]`, one
nonconvex row): `mip_nlp_method="lp_nlp_bb"` returned `status="optimal"`,
`objective=-2.479027828`, `bound=-2.479027828`, `gap=0.0`. The true minimum over the
declared box is **−3.762500358** (MINLPLib's value, reproduced by brute force at
x = 2.667).

An integer-free OA loop is a single local NLP solve, and both `solve_lp_nlp_bb` and
`solve_oa` reported that solve as a global proof unconditionally. A local minimum is
the global one only on a convex model. `_continuous_model_is_certified_convex` now
gates it; without the certificate the result is `feasible` with `bound=None`. The
mirror claim is gated too — a local NLP that found no point has not *proved* the model
infeasible — so that arm returns `no_feasible_point` rather than `infeasible`.

This predates #1141 and is identical with its flags on or off; the panel found it, it
did not cause it. `test_oa.py::test_no_discrete_short_circuit` asserted the old
behaviour and is updated, with a convex companion that still certifies.

### 25.4 GRADUATED: `DISCOPT_OA_NODE_CUTS` clears both §5 bars

Corpus panel over the 119 vendored MINLPLib instances (`scratchpad/1141/panel_corpus.py`,
both `python/tests/data/minlplib_nl/` and `python/tests/data/minlplib/`),
`lp_nlp_bb` / simplex, OFF vs ON interleaved per instance, incumbents
feasibility-verified from the model's own evaluator rather than taken on the solver's
word:

| | value |
|---|---|
| rows that exercised the flag | 37/119 |
| soundness checks / violations | 128 / **0** |
| certificates | **23 → 25**, none lost |
| total wall | 601.5 s → 538.2 s (**−10.5 %**) |
| dual bounds moved | **10 tighter, 2 looser** |
| incumbents failing an independent feasibility check | 0 |

(An earlier run of the same panel, before §25.3's certificate gate landed, read
42 → 44. The gate correctly demotes ~19 integer-free nonconvex rows from `optimal`
to `feasible` in **both** arms, so the absolute count fell and the delta did not.
The numbers above are the shipping build's.)

Objective drift appears on two rows, `cvxnonsep_nsig30` (130.6628 → 130.6921) and
`cvxnonsep_psig30` (78.9989 → 79.0024), both `feasible`-at-the-limit. Neither is
attributable: `cvxnonsep_nsig30`'s **OFF** arm moved by more than that between two
runs of the same arm (130.6513 vs 130.6628), so incumbent drift on a time-limited row
of this panel is run-to-run variability, not a flag effect. Only bound and status
movements are attributable here.

The two looser bounds are `clay0303hfsg` (1700.0 → 3.98e-12) and `fac2`
(259 641 263 → 257 873 972), neither certified by either arm. `clay0303hfsg` was
investigated rather than waved through: its bound is **frozen across budgets** in both
arms (identical at 25 s, 30 s and 35 s), so it is an early plateau, not degradation
over time; the separator costs 0.02 s of a 30 s solve, so it is not a cost effect; and
the obvious mechanical explanation was **falsified** — see §25.5. The largest single
gain is `st_miqp1`, `feasible` after 30 s with bound 244.07 → **optimal in 0.03 s** at
the oracle 281.0.

Both bars clear on one run, which under the 2026-07-17 policy suffices, so the default
flips to ON. `DISCOPT_OA_NODE_CUTS=0` remains the opt-out and restores the pre-#1141
master exactly; `DISCOPT_OA_NODE_CUT_ROUNDS` / `DISCOPT_OA_NODE_CUT_CAP` tune it.

### 25.5 FALSIFIED: the re-queue was not discarding the bound that mattered

Hypothesis: `clay0303hfsg` loses its bound because re-opening a separated node throws
its evaluation away and leaves it on the parent-inherited bound, and the frontier
minimum is what the driver reports. `TreeManager::raise_node_bound` was added to keep
the bound the evaluation proved (sound and monotone — it never lowers a bound and
never raises one above what an evaluation proved).

It moved the node count (283 → 351) and **did not move the bound at all**
(3.979039320256561e-12, to every digit). The hypothesis is dead. The change is kept
because discarding a proved bound was wrong regardless, but it is not the explanation,
and `clay0303hfsg`'s plateau remains unattributed.

### 25.6 GRADUATED: `DISCOPT_OA_ELASTIC_RESTORATION` — item 3's root cause

#1141 measured 0 of 60 restorations converging on `portfol_classical050_1`, 57 of them
`Error_In_Step_Computation`, and recorded that switching the merit norm
(L1 / L2 / L∞) changed nothing. The reason it changed nothing is that the norm is not
what is broken. `_FeasibilityEvaluator` poses restoration as an **unconstrained**
minimization of a violation merit and reports an **identically zero Hessian** for it.
With no constraints an interior-point method's KKT matrix is `σ_f·∇²f + Σ`, the first
term is identically zero, and away from the variable bounds the matrix is numerically
singular — inertia correction runs out and the solve exits code −3. The norm never
enters.

`_ElasticFeasibilityEvaluator` is the textbook formulation instead (Fletcher–Leyffer;
what BONMIN and SHOT solve), over `z = [x | u]`:

```
min ‖u‖   s.t.   cl ≤ g(x) ± u ≤ cu,   u ≥ 0,   integers fixed
```

one slack per row for L1/L2, one shared slack for L∞. It is smooth, it has real
constraints and the original problem's Lagrangian Hessian, and its start is
elastic-feasible by construction (`u` initialised to the violation), so the IPM begins
inside its own feasible set.

Entry experiment on **real corpus instances** — every restoration the OA loop actually
requested across 27 vendored instances, 400 replays, each through both formulations
(`scratchpad/1141/probe_restoration_sweep.py`):

| | shipped merit | elastic |
|---|---|---|
| converged (code 0/1) | 194/400 | **395/400** |
| `Error_In_Step_Computation` (−3) | **162/400** | **0/400** |
| lower violation reached | — | better on 211, worse on 4, tied on 185 |
| improved on the clipped master point | 205 | 218 |

**The convexity gate is load-bearing, and it is not a tuning knob.** The first
corpus panel of the ungated flag cost +4.3 % wall. Every row where the elastic form
was slower was **nonconvex and produced no incumbent in either arm** (`bchoco06/07/08`,
`beuster`, `heatexch_gen2`: +3.6 to +14.1 s each); every convex row was neutral or
faster. That is the condition under which the elastic subproblem means anything: on a
convex feasible set it is a convex NLP, so its solution is the *global*
minimum-violation point and the restoration certifies something; on a nonconvex model
it is one more local solve, and a more expensive one. Gated on the model's constraints
all being certified convex, the corpus panel is:

| | value |
|---|---|
| rows where the elastic form actually runs | 7/119 |
| soundness checks / violations | 128 / **0** |
| certificates | 23 / 23 |
| total wall | 464.3 s → 457.2 s (−1.5 %, noise) |
| dual bounds moved | **0** |

On all 7 rows the status, objective and wall are unchanged while step-computation
failures become convergences (`m3` 313 → 0, `clay0303hfsg` 46 → 0). Corpus-neutral,
then — and it pays on the class the issue is about:

| instance | merit | elastic |
|---|---|---|
| `meanvarx` (real, MINLPLib) | 0.68 s | **0.30 s** (same certificate) |
| portfolio n=40, K=6 | 49.3 s | **6.2 s** |
| portfolio n=50, K=5 | 19.2 s | **3.7 s** |
| portfolio n=60, K=6 | 52.2 s | **7.8 s** |

Graduated ON with `=0` as the opt-out. The honest limit on this evidence: the vendored
corpus contains exactly **one** real row of the target class (`meanvarx`); the other
three are reconstructions of `portfol_classical050_1` built with the modeling API
because MINLPLib is not reachable from the environment this was measured in. The
MINLPLib convex family is the panel that should confirm it.

The outcome is also no longer invisible. Restoration falls back to the clipped master
point on failure, so a run where it *never* converged looked exactly like one where it
always did; `_RESTORATION_OUTCOMES` now records the subsolver's own verdict per
formulation and the trace summary reports it.

### 25.7 REJECTED as a default: `DISCOPT_OA_INFEASIBLE_NOGOOD` (items 2 and 4)

An OA cut excludes the *point* it is taken at, not the *assignment* — with a linear
objective and no epigraph nothing stops the master returning the same integers at a
different continuous point, which is item 4 (7 of 172 assignments re-proposed, one six
times). The exclusion mechanism is a no-good cut, and it is sound exactly when the
assignment is **proven** infeasible.

Item 2 as literally proposed — map Ipopt code 2 to `SolveStatus.INFEASIBLE` — is
**refused**, not deferred. Restoration converging to a local minimizer of the
constraint violation proves infeasibility only on a **convex** subproblem, and
`_IPOPT_STATUS_MAP` also serves `solve_model`'s pure-NLP path, which would then
publish `status="infeasible"` for a nonconvex model it never proved infeasible. That
is a §1 violation, not a bound change. The sound version is to read the raw code where
a convexity certificate is held, which is why `NLPResult.raw_status` now carries it.

`_assignment_proven_infeasible` requires all three: the subsolver's own code is 2
(*not* merely "the NLP returned nothing" — on `portfol_classical050_1` that was 57
step-computation failures, whose exclusion would delete a subtree that may hold the
optimum); **every** constraint defines a convex feasible set, so fixing the integers
leaves a convex set on which a local minimizer of the violation is global; and the
point the subsolver exited at still violates a row by more than 1e-6.

Validated: 8 brute-force comparisons over 4 draws of a cardinality-constrained
portfolio, every assignment enumerated and solved independently, the flag firing up to
216 exclusions per run — **0 wrong answers, 0 invalid bounds**.

Rejected on bar 2. Corpus panel: 7/119 rows fire it (up to 1709 exclusions on
`st_miqp1`), 128 soundness checks, 0 violations — and **nothing moves**: certificates
23/23, 0 bounds moved, wall +0.8 %. On the class it is worse than inert: the portfolio
n=40 row went from `optimal` in 49 s to `iteration_limit` at 60 s **with no incumbent
at all**, because the no-good rows steer the master away from the assignments where a
feasible point lives. The `DISCOPT_CUT_INHERIT` rule applies: sound, fires, not
helpful — stays OFF, with the measurement recorded.

### 25.8 The class measurement, and what would close #1141's own row

`lp_nlp_bb`, 60 s cap, gap 1e-4. Three arms A/B/C **interleaved**, three repetitions
each, mean ± sd (`scratchpad/1141/timing_class.py`, 27 runs, load average 0.68 before /
1.08 after — CLAUDE.md §9). This is the node-cut arm measured before the elastic
restoration graduated, so it isolates that one flag:

| instance | HiGHS master (the route's target) | simplex master | simplex **+ node cuts** |
|---|---|---|---|
| n=50, K=5 | 17.84 ± 0.22 s | 19.83 ± 0.49 s | **1.41 ± 0.06 s** |
| n=40, K=6 | 54.53 ± 1.45 s | 48.33 ± 0.94 s | **2.49 ± 0.12 s** |
| n=60, K=6 | 7.58 ± 0.03 s | 49.88 ± 0.66 s | **6.20 ± 0.23 s** |

Every arm exits `optimal` and the three dual bounds agree to ~1e-8 per row
(−0.10193369, −0.10091960, −0.10095279), so this is a wall comparison at equal
certificate. With both graduated flags on, the same rows are 0.67 s, 2.00 s and 2.59 s.

Closing #1141's own row additionally needs the **route** to reach this master.
`_convex_minlp_auto_route` sent the certified-convex class to `lp_nlp_bb` on the
**HiGHS** master, chosen in #1066 because the in-house master lost on `rsyn*`
(`rsyn0840m`: in-house root loop 0 % of the gap closed, HiGHS 86.1 %). The table above
shows the in-house master **with** fractional separation beating HiGHS on the
portfolio family; whether it also holds on `rsyn*` is the measurement that would
decide the retarget on speed, and `rsyn*` is not vendored.

> **Superseded by §25.11 (2026-08-31).** The route was retargeted, but not on the
> portfolio evidence and not on a speed argument — on a *dependency-policy* one:
> HiGHS is an opt-in extra and the default route must never name it. §25.11 also
> **retracts** the claim, made in this section's spirit and stated outright in the
> route-panel commit, that #1066's HiGHS evidence was "stale by construction"
> because it predated the fractional-node hook. Measured head to head on the 26
> routed instances, node cuts do **not** close the gap between the masters
> (simplex 97.3 s vs simplex+node 97.7 s). HiGHS is the stronger MILP engine and
> the portfolio table above does not generalise.


### 25.9 The added work item: `DISCOPT_ROOT_CUT_DEADLINE` GRADUATES ON (2026-08-31)

#1141 gained a second work item after #1129 merged: graduate or delete
`DISCOPT_ROOT_CUT_DEADLINE`, the §24 flag that bounds the root cutting-plane
stage's individual LPs, with the bar stated as "the flag graduates or it is
deleted; 'neither' is not an acceptable outcome." The first panel had it failing
bar 1. The mechanism behind that failure was then found and fixed, and the
re-run panel clears both bars. **The flag graduates default-ON**, keeping the
`=0` opt-out and the legacy path.

**Populating the panel.** The stage runs only when the model is
convexity-certified and has integer variables, on a top-level solve, and
`generate_root_cuts` returns before its first LP when there are no integers.
That population is 25 of the 119 vendored instances. Run on the plain default
path the stage is nearly unreachable — `DISCOPT_CONVEX_MINLP_ROUTE` diverts
convex MINLPs to `mip-nlp`, so only **2 of 25** rows enter the stage and only
**1** reaches an LP, with the deadline never biting (122 LPs, 0 declined). A
panel over that population would have printed "0 violations" while measuring
nothing (CLAUDE.md §6). With the convex route off, so the NLP-BB path that owns
the stage actually runs it, the population is real: **12/25** rows enter the
stage, **8/25** run LPs under a deadline.

#### RETRACTED: the first panel's stated root cause was wrong

CLAUDE.md §11. The 2026-08-31 first draft of this section, and PR #1142's body,
both stated:

> an LP that stops on the deadline returns the all-`None` declined tuple, which
> inside `oa_converge` sets `x = None`, breaks the loop, and makes
> `generate_root_cuts` return an **empty** result — one truncated LP discards
> every cut the stage had accumulated.

Measured on `tls2` (pre-fix tree, deadline ON, convex route off): the stage runs
240 LPs, declines 1, exits `no_lp`, and returns **90 cuts**. Not an empty
result — the opposite. On a `no_lp` exit `x` is `None`, which SKIPS the
end-of-loop binding-cut filter, so the entire applied set ships into the model.
That is precisely the row flood `generate_root_cuts`' own docstring exists to
prevent ("the full applied set — measured: ~170 dense rows on rsyn0805m —
collapses node NLP throughput"), and it is why `tls2` lost its certificate: not
too few cuts, **too many**, priced into every node NLP.

The empty-result path is real, but it needs the decline to land *mid*-convergence,
where `oa_converge` overwrote `obj, x, duals, h` in place and lost an LP from the
same call that had already closed optimally. `tls2` does not take that path.

A second claim made in the same session — that the deadline arm was live-shipping
invalid GMI cuts from a stale basis — is also retracted. `separate_gmi` does pair
`binv[r]` / `row_st[r]` with `a_all[r]` positionally, so a row system wider than
the basis would multiply an equality row's basis entry by a cut row, but the
mid-convergence break fires on `_remaining() <= 0` and the round loop's
top-of-loop check reads the same clock, so it exits before another separation
round. Measured live on `tls2`: **0 mismatches in 38 `separate_gmi` calls**. It
is a hazard the retention fix would have introduced, not one that existed.

#### The fix

Three parts, all confined to the deadline arm so the A/B measures exactly one
change (with the flag off a decline is a structural or numerical LP failure
rather than a budget stop, and restoring an earlier solve there would change the
default path's cuts — a bound-changing edit owed its own panel):

1. `oa_converge` keeps the last LP that reached **optimality** instead of
   returning the declined tuple. That LP is over a *subset* of the OA rows, hence
   a relaxation, so its optimum is a valid root bound and cuts separated from it
   are valid.
2. It rolls `cuts_a` / `cuts_b` back to the rows that LP was solved from, so the
   returned basis and row system agree — the invariant `separate_gmi` depends on
   and cannot check for itself.
3. `separate_gmi` now refuses a mismatched basis outright rather than reading
   equality-row entries as cut rows.

The round loop's `no_lp` exit keeps the previous round's optimum for the binding
filter instead of leaving `x = None`.

Effect on `tls2`, everything else held fixed: same 240 LPs, same 38 rounds, same
`lp_bound` — and **90 cuts → 19**, stage-to-answer wall 35.5 s → 30.4 s.

#### Bar 1: cert-clean

119 vendored instances, `DISCOPT_CONVEX_MINLP_ROUTE=0`, 30 s per arm, OFF vs ON
interleaved per instance, incumbents feasibility-verified from the model's own
evaluator (`scratchpad/1141/panel_root_cut_deadline.py`, log and JSON committed):
**331 executed soundness checks, 1 flagged row**, plus **40** stage-replay checks
with **0** violations (`scratchpad/1141/panel_budget_contract.py`).

The flagged row, `clay0303hfsg` (`optimal` → `feasible`), is a time-limit
boundary race, not a regression — 5 interleaved reps, load gate checked
(`scratchpad/1141/reps_tls2.py`):

| `clay0303hfsg`, 5 reps | `optimal` | `feasible` | wall |
|---|---|---|---|
| OFF | 3/5 | 2/5 | 30.01 ± 0.81 s |
| ON | **4/5** | 1/5 | 29.17 ± 0.94 s |

Both arms miss the certificate on some reps; ON misses it *less* often. And the
instance that failed 6/6 before the fix now certifies in both arms, with ON
faster — 3 reps at 60 s: OFF `optimal` 3/3 in 34.00 ± 1.14 s, ON `optimal` 3/3 in
**26.20 ± 7.04 s**.

#### Bar 2: net-positive — measured as contract enforcement, and why

State the limitation first. This is **not** the broad corpus speed-up bar 2
normally asks for, and no such evidence exists here. The flag's benefit shows
only on an instance whose OA prologue outruns the stage budget at the 2–10 s
`solver.py` hands it, and **no vendored instance does** — 0/119 deadline bites.
#1066 measured that pathology on `rsyn0830m` (one LP burned 81.3 s of a 150 s
solve against a 10 s budget) and `rsyn*` is not vendored, nor is minlplib.org
reachable from this environment. So the corpus can neither confirm nor falsify a
speed-up, and claiming one would be inventing the measurement.

What *is* measurable is the contract itself: does the stage return within
`time_budget_s`? That is a wall-clock question, so it reads the same wherever it
is exercised — the #727 lesson (a mechanism validated on a synthetic proxy can be
a no-op on the real class) is about *gains*, not contracts. Measured by replaying
the stage over a budget range on the real instances that run it, with the
arguments **captured from the real caller** so the docstring's caller contract
("`lb`/`ub` are the FBBT-tightened root bounds") holds by construction:

| | OFF | ON |
|---|---|---|
| worst-case overrun past its own budget | **+0.297 s** | **+0.076 s** |
| stage runs overrunning by >20% | 2/35 | **0/35** |
| root bound at the budgets `solver.py` uses (≥2 s) | — | identical on 3 of 4 instances, 9.4e-6 on the 4th |
| corpus wall, 119 instances | 1065.0 s | 1063.5 s (−0.1 %) |
| certificates | 89 | 88, the one difference falsified above |

Bound differences elsewhere on the corpus are noise, and the panel calibrates
it: 9 of 119 rows show a bound difference, but only **2** of those are rows the
flag can touch at all. The other 7 are search jitter on rows where the stage
never ran.

So the flag costs nothing measurable and closes a documented promise that is
otherwise false on a default-ON stage. The alternative #1141 permits — deleting
it — would delete the deadline mechanism and reopen #1066. It graduates.

**A probe that measured nothing, and the guard that caught it.** The first cut of
the contract panel rebuilt `is_int` from a guessed `v.var_type` spelling
(`v.vtype`, which does not exist), so the mask was all-False,
`generate_root_cuts` took its `not np.any(is_int)` early return, and all 28 rows
measured a 0.00 s no-op. The executed-check counter and its non-zero exit are
what surfaced it (CLAUDE.md §6), and the real spelling was one `grep` away (§
"look up an API before calling it"). Its second cut then rebuilt `lb`/`ub` from
`flat_variable_bounds` — the **raw declared box**, not the FBBT-tightened one the
caller contract specifies. On `cvxnonsep_psig40r` that box leaves 42 of 82
columns unbounded, the separators substitute a fake `1e5` for an infinite bound,
and the stage returned root bounds up to 32092 against a verified incumbent of
86.5: **8 "violations" in both arms that were the probe's contract breach, not a
defect in the stage** (the shipped path solves that instance to `optimal` at
86.539). Capturing the caller's own arguments removed all 8.


### 25.10 The route was pinning an opt-in dependency (2026-08-31)

Owner directive, mid-#1141: *"`_convex_minlp_auto_route` returns
`{"milp_solver": "highs"}` — that should never happen, we should always route to
a discopt solver. highs is only available as opt-in."*

It is a defect independent of any performance argument, and the codebase already
said so one layer down. `_resolve_lp_nlp_bb_backend`:

> `"auto"` deliberately does **not** pick HiGHS. Routing it there would make the
> default depend on an optional package and would move every existing caller's
> node counts; the opt-in keeps #356 and the current defaults intact.

`_convex_minlp_auto_route` then pinned `{"milp_solver": "highs"}` and did exactly
that from above. The visible symptom: the default **algorithm** for a whole
problem class changed with whether `highspy` happened to be installed — with it,
`lp_nlp_bb`/HiGHS; without it, a silent fall back to `"oa"`. Two users on the
same model and the same version got different algorithms, and neither was told.

It also silently voided §25.4. `DISCOPT_OA_NODE_CUTS` graduated ON, but the HiGHS
master has no fractional-node hook at all, so on the **default path** for the very
class #1141 is about, the capability the issue exists to add never ran. Every
panel in §25.4 measured it with `mip_nlp_method="lp_nlp_bb"` forced onto the
in-house master, i.e. with the route bypassed. That is not a wrong measurement,
but it is a measurement of a configuration no default solve reached.

**And it still does not reach it.** §25.11 retargets the route to `"oa"` on the
evidence, not to `lp_nlp_bb`, so the fractional-node hook remains off the default
path — it is reached by `mip_nlp_method="lp_nlp_bb"`, which no longer needs
Gurobi or HiGHS to get there. Closing that gap needs the in-house MILP master to
become competitive, which §25.11's last section states as the remaining work
rather than leaving implied.

### 25.11 The route targets `"oa"` — and two of my own claims, retracted (2026-08-31)

The route now returns **no** `milp_solver` key at all, and targets `"oa"`.
`milp_solver="highs"` stays available as an explicit caller opt-in and still
outranks the route's pick (the call site uses `setdefault`).

Getting here took two wrong answers, both published before they were checked.

#### The measurement that was wrong (CLAUDE.md §8)

The first panel forced `mip_nlp_method="lp_nlp_bb"` and `milp_solver=…`, so it
measured the **master**. On the default path the route also brings the #1066
progress guard, a fixed 50 % budget reserve and a spatial fallback, and **none of
them ran**. On that panel `bb_inhouse` scored 26/26 certificates and `"oa"` came
last, and I reported "for a default install this change is a strict improvement,
24 → 26 certificates". That sentence describes a configuration no default solve
takes. **Retracted.**

What a plain `solve(time_limit=30)` actually did on `tls2` under that target:

```
route: ...in-house master... did not certify in 15.12s -> fell back with 14.88s
status=time_limit  objective=None  bound=2.87
```

against `optimal` 5.3 in 0.58 s before the retarget — a lost certificate *and* a
lost incumbent.

#### The hypothesis that was wrong (CLAUDE.md §4, §11)

`clay0303hfsg` certifies in ~30 s driven directly but returns `feasible` through
the route under **both** guard settings, and both hand the route ~50 % of the
limit. So: *the fixed fallback reserve is truncating a master that would have
finished.* Kill criterion, written next to the arm before running it — if
removing the reserve does not recover those rows, or costs certificates on rows
the fallback rescues, the hypothesis is wrong.

It is wrong. Removing the reserve is the **worst** arm of five. The spatial
fallback is *rescuing* rows, not stealing from them.

#### The measurement that decided it

Five arms, plain `solve(time_limit=30)` with no kwargs so guard, reserve and
fallback all participate, interleaved per instance over the 26 instances the
router itself diverts, on an idle machine, 215 executed soundness checks and
**0 violations** (`scratchpad/1141/panel_route_default.py`):

| arm | certificates | incumbents | total wall |
|---|---|---|---|
| `pre` (route → HiGHS) | 26 | 26 | 35.6 s |
| `lp_nlp_bb`, in-house master | 23 | 25 | 174.2 s |
| …same, guard off | 24 | 25 | 162.3 s |
| **`oa`** | **24** | **26** | 118.7 s |
| …in-house, no fallback reserve | 20 | 25 | 200.7 s |

Rows losing a certificate against `pre`: `lp_nlp_bb` loses
`clay0303hfsg`/`cvxnonsep_nsig30`/`tls2` and `tls2`'s incumbent entirely; `"oa"`
loses `clay0303hfsg`/`tls2` and **no incumbent**; no-reserve loses six.

`"oa"` is therefore the best target reachable without an optional dependency, and
the master-only ranking that put it last **inverts** once the route's own
machinery is in play — the guard's `master_checkin_deadline` limb was built for
`"oa"`, while `lp_nlp_bb` on the in-house master is truncated by a budget policy
calibrated on a master that certified in a fraction of its budget.

#### Who wins and who pays

`"oa"` is exactly what an install **without** `highspy` already got, so for the
default install this is a **no-op**. Only callers who had `highspy` present are
affected: they lose two certificates (`clay0303hfsg`, `tls2`) and no incumbents,
and `mip_nlp_method="lp_nlp_bb", milp_solver="highs"` opts them straight back in.
There is no reading on which this is a speed-up; it buys a default path that does
not silently depend on an optional package.

#### What was kept, and what remains

The in-house master's **termination check-in** stays, and it is a real capability
rather than scaffolding: `lp_nlp_bb` now runs on the in-house master with
fractional-node cuts *and* a progress hook, where it previously required Gurobi
or HiGHS. The blocker had been a stale refusal — "the driver enforces
`time_limit` itself and has no callback-termination hook" — whose second half
was false: the Rust driver has had a per-iteration checkpoint carrying
`incumbent`/`bound`/`gap`/`elapsed` with a `Stop` control, exposed to Python as
`debug_hook`, since the interactive debugger landed. The check-in is a
composition over it, with no Rust change; a hook-stopped search reports
uncertified, as an interrupted tree must.

What remains is the honest #1141 headline: **the in-house MILP master is ~3×
slower than HiGHS on this population and the fractional-node hook does not close
that gap** (97.3 s vs 97.7 s over the same rows). Until it does, the default
route cannot use `lp_nlp_bb`. That is a master-engine problem — root-gap closure,
cut management, node throughput — not a separation-hook one, and it is what a
follow-up should attack.

#### A panel thrown away

One run of this panel was invalidated and is kept as
`panel_route_default_CONTAMINATED.json` rather than deleted. A leftover
subprocess from a killed `pytest` run — the JAX-fallback test, whose command line
did not match the `pkill` pattern used — ran at **100 % CPU for 15 minutes**
across the whole panel, with load averaging 2.5–2.9 for a single-process
measurement. This is the incident CLAUDE.md §9 already records, repeated. The
re-run waited for load below 0.4 and checks for stray load at the **end** of the
run, not only at the start.

### 25.12 ROOT CAUSE: the lazy separator was called on INFEASIBLE nodes (2026-08-31)

This is #1141's item 4, and the reason the certified-convex class was unusable on
our own MILP master. Everything in §25.10–25.11 about "the in-house master is
~3× slower" was reasoning about a symptom.

`INFEAS_SENTINEL` is a **finite** `1e30`, so the lazy path's admission test

```rust
let integral = out.result.lower_bound.is_finite()
    && (out.result.is_feasible || solution_is_integral(&out.result.solution, &is_int));
```

admitted an **infeasible** node. Such a node carries a placeholder solution
vector of zeros, which `solution_is_integral` accepts. The separator was handed a
point that is not a solution of anything, returned a cut for it, and the node was
re-queued — against a matrix the point still violates, because it was never a
solution of that matrix. The loop runs to `LAZY_REQUEUE_CAP`, which sets
`gap_certified = false` and `search_incomplete = true`.

Measured on MINLPLib `tls2`, in-house master, 30 s:

| | before | after |
|---|---|---|
| separations | 1477 | **27** |
| distinct assignments | **1** | 25 |
| re-proposals | 1476 | **2** |
| fixed-NLP subproblems | 1537, all infeasible | — |
| result | `iteration_limit`, no incumbent | **`optimal` 5.3** |

Confirmed from inside the driver: the returned point violated **31 of the 35 cut
rows already present in its own LP**. The same path on the HiGHS master needed
**13** subproblems and reached `optimal` 5.3 — identical NLP layer, identical cut
logic, only the master differs, which is what localised the defect to ours.
`cvxnonsep_nsig30` falls to 6 re-proposals across 1219 assignments (the issue
reported "7 of 172" — the same defect, sampled on an instance where it happened
not to lock up).

The fix is the test the **fractional** hook already applies
(`node_result_usable`), added in this same issue. §25.4 recorded "the lazy path's
`integral` predicate is left byte-identical" as a *safety* property. It was the
bug: the new path was guarded and the old one left carrying it.

**Effect on the route question.** Re-running §25.11's arm comparison on the fixed
master (26 routed instances, 30 s, interleaved, 160 checks / 0 violations):

| arm | certificates | incumbents | total wall |
|---|---|---|---|
| `spatial` | 24 | 26 | 96.0 s |
| `oa` (the shipped target) | 24 | 26 | 108.3 s |
| `lp_nlp_bb`, in-house master | **24** | **26** | 102.4 s |
| `lp_nlp_bb`, HiGHS (opt-in) | 26 | 26 | 30.9 s |

`lp_nlp_bb` on the in-house master rises from 23 certificates / 25 incumbents to
parity with `"oa"` — so the shipped `"oa"` target is **not** a regression, and the
choice between the two native options is now a coin flip rather than a
2-certificate gap. Pointing the route at `lp_nlp_bb` would additionally put
fractional-node separation on the default path; that is the natural next step and
it now rests on a tie rather than on a deficit.

**Method note.** Two earlier rounds of this investigation attributed the symptom
to budget policy, guard calibration and master speed in turn, and each was
falsified. What ended it was instrumenting the driver to ask the matrix directly
whether the returned point satisfied its own rows — a question with a yes/no
answer, unlike "is the master too slow". Reach for the invariant check earlier.

### 25.13 The routed OA master moves to HiGHS (2026-10-04)

The route's target stays `"oa"` (§25.11); what changes is the engine under its
MILP master. `_convex_minlp_auto_route` now names `milp_solver="highs"`, selected
by `DISCOPT_CONVEX_ROUTE_OA_MASTER` (default `highs`; `auto` restores the in-house
simplex master this route has used since §25.11; any other value raises).

**Why §25.10's objection no longer applies.** §25.10 took HiGHS off the route on
policy, not measurement: `highspy` was an opt-in package, so the default
algorithm for a whole problem class changed silently with whether it happened to
be installed. Both halves of that have since expired. #1229 made `highspy>=1.10`
a **core** dependency (the pure LP/MILP route already requires it), so its
absence is a broken install, not a configuration; and the selector does not
probe for it — `highs` calls `lp_milp_highs.require_highspy()`, which raises. No
install takes a different algorithm without being told. §25.11's own panel had
the HiGHS route ahead (26/26 certified in 35.6 s against `"oa"`'s 24/26 in
118.7 s); the policy, not the numbers, kept it off.

**Soundness does not depend on the engine.** OA reads only
`master_result.bound`, and on HiGHS that is `info.mip_dual_bound` — never the
master's incumbent (`milp_highs.py`). A time-limited master therefore hands OA a
valid lower bound on the same terms as the in-house one.

#### The panels

`discopt_benchmarks/scripts/convex_route_oa_master_panel.py` (removed with the
`auto` retirement below; recover it from git history): plain
`Model.solve(time_limit=30)` with no kwargs, so the #1066 guard, the decision
point (CC-1143) and the spatial fallback all participate; arms set by the real
environment variable, interleaved per instance; the route counted as having
fired only when `algorithm_route` names that arm's master. Every incumbent is
re-verified with `verify_point`; every bound is checked against `minlplib.solu`
and against every arm's verified incumbent. The script exits non-zero if any
solve raised, any check failed, or either arm's route never fired. 14-core box;
load 6–9 throughout from a pinned browser helper, identical across interleaved
arms (CLAUDE.md §9 — recorded, not hidden).

**In-repo corpus**, the 26 instances the router diverts, rows additionally
multiplied by `10^U(-s, s)` (seeded per file) to probe the #1537 row-scale
sensitivity:

| span `s` | `auto` (in-house) | `highs` | highs vs auto |
|---|---|---|---|
| 0 | 26/26, 58.9 s | 26/26, 66.0 s | ±0 |
| 3 | 24/26, 84.1 s | 25/26, 62.0 s | +`portfol_roundlot` |
| 6 | 20/26, 248.8 s | 22/26, 142.1 s | +`cvxnonsep_psig40r`, +`m3` |

Route fired 73/73 in each arm; **453 executed bound checks, 0 violations, 0
errors**; no certificate lost at any span. **Retraction:** the first run of this
panel credited HiGHS with `+tls2` at span 0 (25/26 vs 26/26). `tls2` certifies
in ~27.7 s in *both* arms of the final run — at the edge of the 30 s budget — so
that row was budget-edge noise, not an engine effect; span 0 is a tie.

**`syn`/`rsyn` (MINLPLib snapshot, 51 routed)** — the class the route exists for
and which the in-repo corpus does not contain (CC-1143's lesson):

| configuration | `auto` (in-house) | `highs` | route fired (each arm) |
|---|---|---|---|
| `DISCOPT_CONVEX_KERNEL=0` | 22/51, 51 incumbents, 893.6 s | **31/51**, 51 incumbents, **632.0 s** | 51/51 |
| default (kernel ON) | 20/51, 21 incumbents, 1040.0 s | 20/51, 21 incumbents, 1040.3 s | 4/51 |

Kernel off, HiGHS gains nine certificates (`rsyn0820m`, `rsyn0830m`,
`rsyn0840m`, `syn20m03m`, `syn20m04m`, `syn30m02m`, `syn30m03m`,
`syn30m04m`, `syn40m02m`) and loses none. **306 + 182 executed bound checks, 0
violations, 0 errors** across the two runs.

#### A false "rejection" the fallback was hiding

The first in-repo run of this panel was clean by every check and still wrong
about four rows. On `st_test1`, `nvs12` (span 3), `cvxnonsep_psig30` and
`clay0303hfsg` (span 6) the HiGHS arm's route string read
`raised RuntimeError: HiGHS rejected the master model -> fell back`: OA never
ran, the spatial fallback certified, and the row scored as a HiGHS success.

HiGHS had not rejected anything. `passModel` returns `kWarning` when it **drops**
matrix entries with `|a_ij| <= small_matrix_value` (1e-9) — here OA cut
coefficients of 1e-12 to 1e-9 — and `milp_highs.solve_milp` read every non-`kOk`
status as a rejection. Reading it as success instead would have been worse: a
dropped term silently changes an OA cut, the term-deletion defect of §69/§71.
The lazy path had been fixed for exactly this under #1066 (`_prepare_cut_row`:
power-of-two rescale, else drop on the valid side and loosen the right-hand
side, else refuse); the whole-model path that plain OA rebuilds every iteration
never got it. `_fit_rows_to_window` now applies the same fitting to every row of
the master that holds such an entry; rows without one pass bit-for-bit, and an
equality row is only ever rescaled (exact) or refused.

The re-run then exposed the window's other edge. On `clay0303hfsg` at span 6
the row scaling pushes OA cut coefficients to ~1.6e22, and HiGHS answers
`|a_ij| >= large_matrix_value` (1e15) with `kError` — a genuine refusal, but one
of a row that is trivially fixable. `_prepare_cut_row` only ever scaled *up*;
it now scales an oversize row *down* by a power of two (exact, both sides), and
`_fit_rows_to_window` triggers on either edge. After both fixes the probe
captures **0** rejections on the four rows, `st_test1` certifies on the route
itself, `clay0303hfsg` at span 6 runs OA to its check-in, and the in-repo
numbers above are from the final re-run.

#### The kernel starves the route on `syn`/`rsyn` — and a panel retracted

The first `syn`/`rsyn` panel of this experiment reported HiGHS and in-house
**tied** at 23/51 with identical walls (1937.7 / 1939.0 s at 60 s). **Retracted:
it measured nothing.** The native convex kernel (`_convex_kernel.try_convex_solve`)
runs before `solve_model` and takes `min(time_limit, DISCOPT_CONVEX_KERNEL_BUDGET)`
— the whole budget for any `time_limit <= 120` (the #1422/#1440 allocation). On
the 30 of 51 instances it cannot certify it leaves `solve_model` ~0 s, the
convexity proof then hits an expired deadline (`ConvexityBudgetExceeded` →
"convexity unproven"), and the route never fires; both arms were the same
kernel run. The panel had no firing counter, so it read as a tie. The shipped
script counts firings per arm and fails a run where either arm's count is zero,
and the `syn`/`rsyn` panels above run with the kernel both off and on.

So on the **default configuration** this change reaches `syn`/`rsyn` only where
the kernel leaves time, which on this population is **4 of 51** instances (`rsyn0810m`, `synthes1–3`) — and there the
two arms tie. That is a
separate defect — the kernel's allocation, which #1440 left explicitly
unresolved when it closed (its two obvious repairs, a fractional cap and
abandon-on-no-incumbent, are already falsified by #911 and #1422) — and it is
filed as #1624 with this measurement, because it needs its own §5 panel
over the kernel-eligible corpus, not a rider on this one.

#### Who pays

One wall regression, measured and kept: `portfol_roundlot` (span 0) goes
**0.90 s → 13.11 s, still certified**. Its master is flat — the bound sits at
~0.0282902 from the first iteration — with many integer assignments tied at the
optimum. HiGHS breaks the tie toward assignments whose NLPs are poor, OA misses
the guard's check-in, and the spatial fallback certifies. The same instance at
span 3 goes the other way (in-house `feasible` at 10.3 s, HiGHS `optimal` in
0.20 s): tie-breaking on a flat master is engine-sensitive, not engine-biased.

**Status (2026-10-04): `auto` retired.** The routed OA master is always HiGHS;
`DISCOPT_CONVEX_ROUTE_OA_MASTER` set to anything but `highs` raises. Owner
decision: HiGHS is discopt's MILP solver, and the in-house master lost or tied
HiGHS on every panel above. The panel script went with it. The browser build
(`crates/discopt-wasm`, no `highspy` wheel) used to set `auto`; it now sets
`DISCOPT_CONVEX_MINLP_ROUTE=0`, so a convex MINLP there takes the default
spatial path. The fractional-node separation `auto` would have hosted (§25.4) is
not pursued on the in-house MILP.

## CC-1143 The convex-MINLP route's abstain cost: three hypotheses falsified, one survived

**Context.** #1143: `_convex_minlp_auto_route` sends a convex MINLP to an OA
master; when the route does not certify, the caller pays at least
`_CONVEX_ROUTE_BUDGET_FRACTION` (half the limit) before the default path starts
from scratch. On the cert panel that is routinely 3-8x the entire unrouted solve.
The issue named three candidate mechanisms. All three are **falsified**; the
survivor came out of the measurements rather than the list.

Measured 2026-08-31, 14-core box, idle, `_rust.abi3.so` rebuilt from the tree
under test and asserted at import (§8), 60 s budgets, corpus instances from
`python/tests/data/minlplib_nl` and the MINLPLib snapshot.

### Falsified 1 — gate the route on the default path's root gap

The issue's reasoning: `cvxnonsep_nsig30`'s root gap is 0.0011, so "a model
already almost closed at the root has little for an OA master to win". Measured
the default path's `root_gap` (route OFF) for 24 instances and classified each by
what the route actually did:

    route-won root gaps : min 0        max 32.01   (n=19)
    abstained root gaps : min 0.001139 max  8.109  (n=5)

**Complete overlap; no separating threshold exists.** `cvxnonsep_nsig30`
(abstains, 0.001139) sits *between* `cvxnonsep_psig40r` (won, 6.8e-05) and
`st_miqp4` (won, 5.5e-04). The same overlap kills the variant that predicts the
fallback's cost from the root gap: `rsyn0805m` (gap 0.2173) needs 60.2 s unrouted
while `flay02m` (gap 0.1875) needs 1.64 s.

### Falsified 2 — an early checkpoint on the "no finite dual-bound observation" verdict

The issue's candidate 2: fire early on the cheap verdict the guard already
implements. Measured the guard's observation count at 10% of the budget:

| instance | obs by 10% | what the rule would do |
|---|---|---|
| `fac2` | 5 | **not fire** — but this is a target |
| `cvxnonsep_nsig30` | 155 | **not fire** — also a target |
| `rsyn0840m` | 0 | **fire** — a row #1066 protects |
| `rsyn0820m02m` | 0 | **fire** — ditto |

The rule is **anti-correlated with what it needs to do**: it misses both expensive
abstainers and fires on the two rows the #1066 record says to keep.

### Falsified 3 — moving `master_checkin_deadline` earlier on its own

Necessary but not sufficient, and harmful alone. With the check-in at 10% and the
verdict left at 50%, the first master is shortened but the route still keeps the
budget: **`fac2` optimal 35.8 s -> feasible 60.7 s** and **`squfl015-060` optimal
-> feasible**, against `rsyn0840m` feasible -> optimal. Two certificates lost, one
gained. A half-measure is worse than either endpoint.

### Survived — the decision point (implemented, default-off)

The measurements say the route **either certifies fast or not at all**. Over 24
classified instances every row the route certifies it certifies within **2.96 s**
of a 60 s limit (`syn20m02m` 2.91 s is the slowest, `syn40m` 2.05 s, `syn15m03m`
0.90 s, `rsyn0805m` 0.82 s); every abstain costs **>= 28 s**. Win time and waste
are separated by an order of magnitude, so the decision needs neither a model
property nor a gap trend — only to be taken early.

`_CONVEX_ROUTE_DECISION_POINT_FRACTION = 0.10` is bounded on both sides by
measurement, which is why it is not smaller. At **0.05** the cut lands inside the
win distribution: `syn20m02m` loses its certificate outright (optimal 2.91 s ->
feasible 60.4 s) and `tls2` regresses 30.3 s -> 57.6 s. At **0.10** both recover
and the savings survive (flag OFF vs ON, interleaved, shipped flag):

| instance | OFF | ON | |
|---|---|---|---|
| `cvxnonsep_nsig30` | optimal 29.71 s | optimal **6.69 s** | -23.0 s |
| `clay0303hfsg` | optimal 43.16 s | optimal **22.23 s** | -20.9 s |
| `fac2` | optimal 35.78 s | optimal **14.69 s** | -21.1 s |
| `squfl015-060` | optimal 60.20 s | optimal **40.05 s** | -20.2 s |
| `tls2` | optimal 30.48 s | optimal 30.47 s | neutral |
| `syn20m02m` | optimal 2.90 s | optimal 2.91 s | win preserved |
| `rsyn0805m` | optimal 0.76 s | optimal 0.76 s | win preserved |

Zero lost certificates, zero objective disagreements. The gap-trend test is
deliberately **not** consulted at the decision point: it is what kept
`cvxnonsep_nsig30` running 28.2 s while its gap improved the whole way
(0.298 -> 0.0013) without ever certifying. "Is it improving?" is the wrong
question; answering it correctly still costs the budget.

### The floor the in-repo panel could not see

A fraction alone is unsound on a short budget, and the first panel missed it. A
route's win time is **absolute** (`syn20m02m` certifies in ~2.9 s at every limit)
while a fraction **shrinks** with the limit: at a 20 s budget the bare 10% gives
2.0 s, which cuts inside the win distribution. Measured, `syn20m02m` goes
**optimal 3.16 s -> feasible 20.12 s**. The 61-instance in-repo corpus is blind to
this because it holds no `syn`/`rsyn` instance — the class the route exists for —
so the 66-pair panel passed both bars while the policy carried a latent lost
certificate.

`_CONVEX_ROUTE_DECISION_POINT_FLOOR_S = 5.0` clears the slowest measured win
(2.96 s) with margin, and the decision point is additionally capped at
`_CONVEX_ROUTE_BUDGET_FRACTION` so that on a budget too short for the floor the
policy degrades to the #1066 behavior rather than to something worse:

    limit    2 s ->  1.00 s   (= #1066)     limit   20 s ->  5.00 s  (#1066: 10 s)
    limit    8 s ->  4.00 s   (= #1066)     limit   60 s ->  6.00 s  (#1066: 30 s)

With the floor, `syn20m02m` at 20 s is back to **optimal 2.91 s**.

**Generalisable lesson.** A policy parameterised as a fraction of the caller's
budget must be checked against the *absolute* quantity it is racing. The in-repo
corpus cannot falsify a claim about a class it does not contain; #1059 knew this
and supplemented with `syn`/`rsyn`, and the same supplement is what caught this.

### Status: default-ON (graduated 2026-08-31)

Graduation panel — in-repo corpus, 66 pairs at 20 s, OFF/ON interleaved:

| criterion | result |
|---|---|
| certificates lost | **0** |
| certificates gained | 1 (`clay0303hfsg`) |
| objective vs oracle beyond correctness tol | **0** |
| total wall OFF / ON | 417.9 / 407.9 s |
| materially faster / slower | 3 / 1 |

Cert-clean **and** net-positive. The single slower row, `bchoco08`
(20.01 -> 20.96 s), certifies in neither arm at a 20 s limit — a wall difference
between two time-limited runs, not a lost result. Supplemented with the
`syn`/`rsyn`/`squfl` class at 20 s and 60 s: no route win lost at either budget.
`DISCOPT_CONVEX_ROUTE_DECISION_POINT=0` restores the #1066 policy, which is kept
intact and tested.

## 26. #1182 exact continuous (simplex/CNF) lowering: the speed motive is falsified; a capability motive survives (2026-09-05)

**Hypothesis under test** (RFC #1123, deferred to #1182, from Theorem 1 of
[arXiv:2601.03906v1](https://arxiv.org/abs/2601.03906v1)): replacing each disjunction
by its exact continuous simplex lowering removes the selector binaries and therefore
gives a *faster certified* solve than discopt's big-M / hull lowering.

**Kill criterion, fixed before running.** On the in-repo native GDP corpus
(`benchmarks.gdplib_native`, SCIP/BARON-certified optima) the simplex arm must reach
the same certified optimum as big-M/hull on at least one instance with strictly less
wall time or fewer nodes. If it certifies nothing the classical lowerings certify, the
hypothesis is falsified for certified global solving.

**Probes** (`scratchpad/issue1182/`, each printing an executed-comparison count and
exiting non-zero at zero, per CLAUDE.md §6): `E1_entry_experiment.py` (real GDP
corpus), `E2_paper_class.py` (the paper's own obstacle-avoidance class),
`E3_bigm_refusal.py` (capability), `E5_corpus_refusal_scan.py` (GDPlib scan). Logs
are committed beside them. Both arms go through the same `Model.solve` certified path
— which is the comparison the paper does *not* make: its §5 runs local Ipopt on both
sides, and its "Big M" baseline also eliminates the binaries continuously.

### E1 — real corpus, 60 s cap, `load average 0.17` at start

| instance | arm | status | objective | bound | nodes | wall | clauses | literal occ. | weight vars | rows | Jac. nnz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| jobshop | big-m | optimal | 11 | 11 | 13 | 0.32 s | – | – | 6 | 12 | 30 |
| jobshop | hull | optimal | 11 | 11 | 7 | 0.04 s | – | – | 6 | 42 | 96 |
| jobshop | **simplex** | optimal | 11 | 11 | **251** | **4.82 s** | 3 | 6 | 6 | 6 | 18 |
| ex1_linan_2023 | big-m | optimal | −0.9996 | −0.9996 | 15 | 5.31 s | – | – | 9 | 20 | 45 |
| ex1_linan_2023 | hull | optimal | −0.9996 | −0.9996 | 9 | 5.86 s | – | – | 9 | 40 | 92 |
| ex1_linan_2023 | **simplex** | **feasible** | −0.9996 | −1.0166 | 437 | **60.1 s (cap)** | 48 | 224 | 224 | 96 | 144 |
| small_batch | big-m | optimal | 167427.66 | 167427.65 | 3 | 7.21 s | – | – | 9 | 34 | 73 |
| small_batch | hull | optimal | 167427.66 | 167427.65 | 3 | 10.07 s | – | – | 9 | 55 | 121 |
| small_batch | **simplex** | optimal | 167427.66 | 167427.65 | 3 | 11.66 s | 24 | 72 | 72 | 48 | 100 |

Two independent runs gave identical node counts (251 / 437 / 3), so the ordering is
not a timing artefact. **0 of 3 instances** meet the kill criterion, and
`ex1_linan_2023` regresses from certified to uncertified. The size table is also the
answer to #1182's requirement 4: on `ex1_linan_2023` the *declared* rows barely move
while clauses go 0 → 48 and weight variables 9 → 224, because each `a == v` disjunct
is two predicates and CNF distribution is multiplicative (2⁴ + 2⁵ = 48 clauses). A
clause count alone would have hidden that.

### E2 — the paper's own class, where CNF distribution is a no-op

Obstacle avoidance for a discrete-time double integrator: one 4-way disjunction of
*single* linear predicates per step, i.e. 1 clause and 4 weights, the shape most
favourable to the lowering. Two interleaved repetitions, 60 s cap:

| steps | arm | status | objective | bound | nodes | wall (rep 0 / rep 1) |
|---|---|---|---|---|---|---|
| 3 | big-m | optimal | 15.2 | 15.2 | 97 | 0.89 s / 0.53 s |
| 3 | hull | time_limit | – | 14.4 | 3999 / 4191 | 60.4 s / 60.1 s |
| 3 | **simplex** | feasible | 15.2 | 15.156 | 761 | 31.8 s / 32.3 s |
| 5 | big-m | optimal | 2.4414 | 2.4414 | 347 | 2.10 s / 2.28 s |
| 5 | hull | time_limit | – | 2.4 | 2015 | 60.2 s / 60.2 s |
| 5 | **simplex** | feasible | 2.4414 | 2.4 | 1433 / 1401 | 60.0 s / 60.1 s |

The lowering finds the optimal incumbent and cannot close the gap; big-M certifies in
under 3 s. So the loss is not an artefact of instance selection — it holds on the
class the mechanism was designed for. **The speed motive is falsified and recorded as
such: `"simplex"` is opt-in, is never selected by `gdp_method="auto"`, and this
section is the reason.**

### E3/E5 — what survives: a capability, not a speed claim

discopt's big-M pass refuses a disjunct row whose interval enclosure is unbounded;
the Furman–Sawaya–Grossmann hull refuses a row that is not finite at the origin
(`HullPerspectiveOriginError`). Theorem 1 needs neither. E3 measures all four cells:

| fixture | big-m | hull | simplex |
|---|---|---|---|
| unbounded `x` in `x <= 1` | **refused** | optimal | optimal |
| finite box (control) | optimal | optimal | optimal |
| `log(x) <= 0`, `x` unbounded above | optimal | **refused** | optimal |
| `1/x <= 1` on a box straddling 0 | **refused** | **refused** | **optimal, bound 0** |

The last row is a class no lowering in this tree could handle before. E5 asks how
often it occurs on a real corpus rather than in a constructed fixture (the #727 RLT
lesson), scanning every disjunct row of 17 GDPlib models with Pyomo's own interval
propagation and an origin evaluation:

| | disjunct rows | unbounded enclosure (big-M refuses) | non-finite at origin (hull refuses) | both |
|---|---|---|---|---|
| **17 GDPlib models** | **11,058** | 18 | 79 | **18** |

The 79 are `gdp_col` (28), `hda` (33) and `stranded_gas` (18); the 18 that hit both
are `stranded_gas`, where the row is `log` of a capacity sum whose box includes 0 —
an economy-of-scale sizing idiom, not a one-off. That is the concrete fixture #1182's
entry condition asks for, and it is a *capability* fixture: on those rows the exact
continuous lowering is not faster than the alternatives, it is the only one there is.

### E4 — the SOS1 reference, which only exists on MPEC models

Requirement 4 of #1182 asks for a benchmark against "exact GDP/SOS1 references".
E1/E2 cover the exact GDP references. SOS1 in this tree is not a general
disjunction lowering — it is one of `discopt.mpec`'s complementarity encodings — so
the SOS1 comparison exists only where a complementarity does. A relation
`0 <= f ⊥ g >= 0` is reachable through four exact encodings, all through the same
certified `Model.solve`; `method="scholtes"` is deliberately absent, being a
homotopy of *local* solves whose result is not a certificate.

| model | arm | status | objective | nodes | wall | source `min(f, g)` | certified |
|---|---|---|---|---|---|---|---|
| distance | sos1 | optimal | 1 | 3 | 0.36 s | 9.3e−11 | yes |
| distance | gdp/big-m | optimal | 1 | 3 | 0.04 s | 6.1e−11 | yes |
| distance | gdp/hull | optimal | 1 | 3 | 0.05 s | 7.5e−12 | yes |
| distance | **gdp/simplex** | optimal | 1 | 11 | **15.70 s** | **1.4e−17** | yes |
| chain4 | sos1 | optimal | 1 | 29 | 0.06 s | 2.2e−11 | yes |
| chain4 | gdp/big-m | optimal | 1 | 9 | 0.06 s | 4.9e−12 | yes |
| chain4 | gdp/hull | optimal | 1 | 9 | 0.18 s | 6.6e−12 | yes |
| chain4 | **gdp/simplex** | optimal | 1 | **5** | **14.65 s** | 5.5e−08 | yes |

All four certify the same optimum, so the encoding is sound here too. The
node-count signal is **mixed** — the simplex arm wins on `chain4` (5 vs 9) and
loses on `distance` (11 vs 3) — while the wall-time signal is uniformly bad:
100–250× slower, and near-constant at ~15 s across two models of different size,
which suggests a per-node cost in the spatial path rather than search. Stated
plainly so it is not read as a partial win: a node-count win that costs 244× wall
does not meet §5's *net-positive* bar, and one of the two models is a synthetic
chain I wrote for this probe rather than a corpus instance (`distance` is the
repo's own `test_mpec.py` fixture). The one column where the lowering is
consistently better is the **source complementarity residual** on `distance`
(1.4e−17 against 6.1e−11), which is a property of the encoding being exact rather
than regularized — worth recording, not worth a default change.

**Retraction of the framing in #1182's own text.** The issue asks for "a model where
the deferred lowering is expected to beat the exact GDP/SOS1 path" and reads that as a
performance question. E1/E2 answer it negatively and that answer is binding: no
default may be changed on this mechanism, and any future claim that it is faster owes
a measurement that contradicts these two tables first.

## 27. #1180 per-node layer split, post-tape: the marshaling era is over, and the remaining Python is worth 1.20× (2026-09-06)

**Claim under test.** `baron-gap-plan.md` §1.3's attribution of `nvs05` —
`python 82.5 % / jax 12.3 % / rust 3.4 %`, with `pounce.Problem.solve` marshaling
scalars across the Python/JAX boundary one point at a time — and its conclusion
that "`solve_lp_warm_csc_py`: 0.67 s — the node LP is nothing".

**Instrument.** cProfile self time aggregated across binding boundaries (never a
single-layer label), with a clean unprofiled control arm reporting the
`discopt._timing` FFI split and the profiler's own distortion (median 1.23×
wall). 66 in-repo instances at 20 s, 5185 nodes, 333 executed assertions.
Probes in `discopt_benchmarks/scripts/issue1180_*.py`; full record in
`docs/dev/issue-1180-per-node-layer-split-2026-09-05.md`.

**Result: the split has inverted.**

| layer | corpus (wall-weighted) | `nvs05` | §1.3's `nvs05` |
|---|---:|---:|---:|
| POUNCE native (IPM + tape) | **47.7 %** | 26.1 % | 0.1 % |
| `discopt._rust` (LP/MILP) | 15.0 % | **50.8 %** | 3.4 % |
| `discopt` Python | 15.4 % | 8.3 % | — |
| evaluator callback glue | 9.2 % | 4.7 % | — |
| other Python + numpy/scipy | 12.8 % | 10.2 % | — |
| **jax / XLA** | **0.00 %** | **0.00 %** | 12.3 % |

The dominant seam is the NLP solve itself (`nlp_pounce.solve_nlp`, 57.4 % of
corpus wall; the native IPM alone is 44.9 % of *all* self time). 1.95 M
derivative callbacks cost **11.5 s of tape arithmetic wrapped in 47.7 s of Python
frames** — so the whole marshaling story is now worth at most 1.10× corpus-wide,
against the 82.5 % it used to be. `nvs05`'s LP dominance is a two-instance
phenomenon (`nvs05` 41.6 % OBBT, `nvs09` 30.0 %, every other instance ≤ 10.6 %).

**Falsified, with the replacement measured.**

| withdrawn | measurement |
|---|---|
| "the node LP is nothing" (0.06 % of panel wall) | 9.3 % + 3.6 % corpus-wide; 50.8 % on `nvs05` |
| #764's "~70 % of an OBBT probe is Python marshaling" (tanksize, 2026-07) | **1–3 %** on four instances (nvs05 7.82 ms/probe = 7.77 native + 0.05 Python) — the persistent-CSC + warm-basis work removed it |
| "every node re-solves from scratch" | the parent point already beats a cold midpoint on 7 of 10 instances (gkocis 3.4×, tanksize 3.2×) |
| a full `pounce.WarmStart` across nodes would help | 0.53×–1.95×, **median 0.99×** on iteration count — 4 better, 4 worse, 2 neutral. Kill criterion met, not built. It is also structurally blocked: on `tls2`, 10 of 12 consecutive node NLPs have different `(n, m)` because the cut pool changes the row count |

**What shipped (bound-neutral).** The one in-repo lever the measurement leaves:
`_timing.charge` as a `__slots__` context manager instead of a generator
(1.93 µs → 1.05 µs per `with`, entered once per derivative callback), and
`TapeNLPEvaluator._x` handing pounce a contiguous `float64` array instead of a
per-callback Python list (`nvs05` n=15: 2.11 µs → 0.20 µs; `4stufen` n=157:
12.29 µs → 1.52 µs — the cost scaled with `n` while the arithmetic under it did
not). Gate: 1610 bit-identity comparisons over 66 instances, 0 mismatches; smoke
1133 passed; A/B interleaved in one process, **52 of 53 comparable rows exactly
neutral** on nodes/objective/bound, median **1.198×** on rows with ≥ 1 s of wall
(1.221× on the callback-heavy panel).

**Three methodological results worth carrying forward.**

1. *A deterministic budget makes node counts comparable but makes wall clock
   meaningless for any phase whose stopping rule **is** the wall budget.* On
   `beuster`, `deterministic=True` produced a reproducible **0.516×** that was
   pure artifact: the two arms issued **3858 OBBT probes against 942** for the
   same 3 nodes. On the ordinary wall budget the same instance honours its limit
   and returns **5× the nodes at a 30 % tighter dual bound**. Read neutrality and
   speed from different arms, and exclude limit-terminated rows from both.
2. *`node_callback` is a routing signal, not an observer.* `alan`, fresh
   subprocesses, both orders, same 13 nodes and objective: **54 POUNCE solves and
   11 130 tape evaluations without it, 1 and 0 with it.** Any profile taken with
   one attached is a profile of a different engine — `profile_instance.py`
   attaches one by default.
3. *A replay-based "pure-binding floor" compares the wrong population.* An
   earlier version of the probe-LP instrument replayed one captured call against
   the raw binding and reported a **negative** Python overhead, because the
   captured call cold-starts while the in-loop population is warm-started. Two
   nested timers in the same run have no such failure mode. This is the same
   shape as the measurement #764's 70 % figure came from.

**Open, not fixed here.** `clay0303hfsg` is **not reproducible under
`deterministic=True`**: four identical repeats on unmodified code give two
different objectives (55092.52 ×3, then 46785.55) at an identical 27 nodes, with
the dual bound agreeing to 12 significant figures — the *incumbent* moves, so the
nondeterministic component is a primal heuristic. That is a `deterministic=`
contract defect and a live hazard for every bound-neutrality gate that trusts the
flag; filed as **#1187**, successor in kind to #912.

## 28. #1013 dual degeneracy: the stall is *dual*, so the cure is a cost perturbation, not a tie-break (2026-09-06)

**Claim under test.** #1013, re-scoped: the warm dual loop has no reachable
anti-degeneracy escape, and on a 100 %-degenerate LP its pivot count is set by
rounding-level accidents. §18 established what the stall is *not* — not tiny
pivots (chosen `|pivot|` median exactly 1.0, none below 1e-4, primal step never
zero), and not curable by either tie-break arm (a dual Harris pass scoped to the
stall, and Bland at a reachable threshold, both falsified with an
`optimal → iter_limit` regression on `tspn10_rlt1`). What it *is*: **dual**
degeneracy — `d_q ≈ 0`, a sparse objective on a lifted relaxation ties the
reduced costs at zero, so the dual step is zero however the tie is broken.

**Hypothesis.** Perturbing the costs removes the ties themselves — the classical
remedy for dual degeneracy (Koberstein 2005; Huangfu & Hall 2015, the device
HiGHS's dual simplex uses) and the one arm #1008 and #1018 never tried.
**Kill criterion:** if a perturbed solve plus a true-cost clean-up does not come
in well below the unperturbed pivot count on the captured stall LPs, the
hypothesis dies and nothing gets built.

**Entry experiment** (before any implementation), four captured stall fixtures,
warm re-solve from the captured basis, total pivots (perturbed + clean-up):

| fixture    | off   | 1e-9  | 1e-7  | **1e-5** | 1e-3 |
|------------|------:|------:|------:|---------:|-----:|
| qplib2170  | 17794 | 26782 | 18435 | **534**  | 1920 |
| tspn12     |  1727 |   957 |  1000 | **811**  |  780 |
| st_testgr3 |   216 |    47 |    47 |  **43**  |   45 |
| nvs01      |    41 |     4 |     4 |  **11**  |   13 |

The objective is identical to the unperturbed solve in every cell. On
`qplib2170` — the LP HiGHS certifies in 81 pivots — `DualDegeneratePivots` goes
**17 794 → 0**: the mechanism is confirmed to act on the thing it claims to act
on, not merely to correlate with a speed-up. 1e-5 is the only size that clears
the degeneracy on all four with a short clean-up; at 1e-9 the ties survive
rounding and the `qplib2170` clean-up costs 26 164 pivots, *worse* than not
perturbing at all.

**A negative result inside the entry experiment, recorded because it nearly
inverted the reading.** The first arm perturbed every nonbasic cost and made
`qplib2170` *worse* — a rejected start, no warm solve at all, in every `eps`
arm. The cause was not the perturbation size: the LP has **351 nonbasic free
columns**, and a free column is dual feasible only at `d_j = 0` exactly, so
perturbing its cost makes the start dual infeasible outright. Skipping free
columns is what produced the table above. Had the identical `iters=944` across
all four `eps` values been read as "perturbation does not help this cell"
instead of as the constant it obviously was, the hypothesis would have been
falsified by a bug in its own instrument (CLAUDE.md §6).

**Design.** `SimplexOptions::dual_cost_perturb` (`DISCOPT_LP_DUAL_COST_PERTURB`).
Only nonbasic costs move, each in the sign that preserves the start's dual
feasibility (at-lower up, at-upper down), free columns skipped, basic costs
untouched so `y = B⁻ᵀc_B` and the basic reduced costs are unchanged. The answer
is always produced by an ordinary solve on the **true** costs from the basis the
perturbed solve lands on; anything but an `Optimal` clean-up is discarded and the
unperturbed path runs. The attempt is capped at half the iteration budget and
half the remaining wall time, so a rejected attempt can never cost a bound the
plain solve would have returned.

**Arming, and the measurement that forced it.** Applied unconditionally the
mechanism was cert-clean and cut total pivots 43 %, but its **wall median was
1.044x**: every healthy LP paid for a second prepared solve it did not need —
the same "sound but not helpful" shape that disqualified `DISCOPT_CUT_INHERIT`.
So it is armed by the degeneracy signal §18 already ships: the warm loop runs
first with the degenerate-run bail set to `PERTURB_ARM_RUN`, and only a loop that
stalls restarts perturbed. The arming run was swept over the base arm's
`DualDegenerateRunMax` rather than chosen:

| arm at     | LPs armed | pivots saved | pivots lost | net    |
|-----------:|----------:|-------------:|------------:|-------:|
| 0 (always) |       100 |       14 754 |         640 | 14 114 |
| 32         |        27 |       14 584 |         429 | 14 155 |
| **64**     |    **20** |   **14 581** |     **395** | **14 186** |
| 200        |        13 |       14 158 |         308 | 13 850 |
| 900        |         6 |       12 442 |         308 | 12 134 |

64 is the net maximum: 99 % of the benefit of always-on arming, with 80 of the
100 LPs never leaving the ordinary path.

**Graduation panel** — 100 in-repo relaxation LPs (all 9 vendored QPLIB and all
68 vendored MINLPLib instances at `rlt_lineq` off/on, those with a dual-feasible
slack start), 3 reps, arms interleaved per rep, 20 s limit, single job on an idle
box (load 1.0–1.5), `scratchpad/i1013/report_perturb.py`:

| gate 1 — cert-clean | |
|---|---|
| status regressions (`optimal` → not) | **0** |
| status improvements | 0 |
| max relative objective drift (n=97) | **4.943e-11** |
| objectives above base (the unsound direction) | **0** |
| LPs stalling past the arm that failed to arm | **0** |

| gate 2 — net-positive | |
|---|---|
| bit-identical cells (status **and** iteration count) | **77 / 100** |
| fewer pivots / more / unchanged | 18 / 2 / 77 |
| total pivots | **62 098 → 35 542** (−42.8 %) |
| total wall | **85.16 s → 70.32 s** (0.826x) |
| per-rep sd on armed cells | ≤ 0.22 s |

The two cells that take *more* pivots are not slower: `QPLIB_3814_rlt1` goes
760 → 1068 pivots and **6.139 s → 0.692 s**, i.e. the perturbed pivots are
cheaper as well as differently chosen. The worst wall cost anywhere on the panel
is +0.03 s (`QPLIB_3815_rlt0`).

**The panel that measured nothing, and the defect it hid.** The first tree-level
run of this mechanism reported **16/16 instances with bit-identical objective,
bound and node count** and read as a clean bound-neutrality result. It was
worthless: profiling a single solve of `clay0303hfsg` with the flag ON gave
`DualCostPerturbAttempts` = **0** through 307 nodes and 1731 warm solves whose
longest degenerate run was **4870** — 76x the arming threshold. The mechanism
had been wired into `solve_lp_warm_csc` only, and the B&B driver's per-node path
is `solve_lp_warm_scaled_csc`, a *different* warm entry. Both now route through
one `warm_dual_armed` helper, and
`cost_perturbation_is_reachable_from_the_per_node_warm_entry` pins it.

This is the §6 failure mode in its purest form — a probe that ran the *baseline*
in both arms and reported the agreement as evidence. The counters were what
caught it, and only because they were read against an expectation ("a 4870-pivot
degenerate run must have armed something") rather than for their own sake.

**Tree panel, re-run against the wired build** — every vendored `.nl` instance
with a recorded optimum (16 of 16 available; `known_optima.toml` is the only
oracle in-repo), 60 s each, arms interleaved: **96 assertions, 0 issues**.
Objective, bound and node count identical on all 16, and the mechanism is
confirmed live on that corpus (`clay0303hfsg`: 52 attempts, 41 accepted, 11
rejected, same optimum, same 307 nodes).

**Verdict: graduated default-ON** (owner decision, 2026-09-06), keeping the
`DISCOPT_LP_DUAL_COST_PERTURB=0` opt-out and the legacy path intact.

The call was genuinely close and is recorded as such. Gate 1 passes at every
level measured. Gate 2 passes decisively at the level the change operates — the
100-LP panel — while the two tree panels (16 MINLPLib + 9 QPLIB whole solves)
show **no harm and no gain**. Read strictly, the `DISCOPT_CUT_INHERIT` rule
("cert-clean but neutral stays OFF") argues for OFF; read by #1018's precedent
(the LP panel carries net-positive, the tree panel carries cert-cleanliness) it
graduates. What settled it: the tree-level neutrality is *structural and
explained* — the stall belongs to large lifted relaxations solved from a slack
start, while a tree run spends its time on short warm re-solves from a parent
basis that do not stall — rather than an unexplained failure of the LP win to
translate, which is what `DISCOPT_CUT_INHERIT` actually was.

The residual risk to watch, stated plainly: a rejected perturbed attempt
consumes up to half the remaining wall budget, so on a deadline-bound solve it
could in principle turn an `Optimal` into an `IterLimit`. It did not on any of
the 100 LPs (20 s limit) or 25 tree solves (60 s and 120 s limits) measured, and
the attempt can never take the iteration budget or the fallback path away. If a
nightly panel ever shows that trade, the fix is to cut the attempt's share to a
quarter rather than to turn the mechanism off.

Still worth running when the corpus is reachable: a tree panel over the full
QPLIB/MINLPLib snapshot. `scratchpad/i1013/{tree_panel,qplib_tree_panel}.py`
select instances by filter and take the flag as a parameter, so that run needs no
code change on a machine that has it.

**Criterion 1 of the re-scoped issue, tested directly.** The issue asks that the
anchor cell converge in a pivot count of HiGHS's order *and stop swinging with
the refactorization cadence*. Warm re-solve of `qplib2170`, sweeping
`DISCOPT_LP_REFAC_INTERVAL`:

| `REFAC_INTERVAL` | perturbation OFF | perturbation ON |
|---:|---:|---:|
| 24  | 20 594 | **576** |
| 48 (default) | 17 794 | **992** |
| 100 | 23 869 | **617** |
| 200 | 23 869 | **617** |

The spread over the cadence collapses from **6 075** pivots to **416**, and the
absolute count falls ~25x — from 220–290x HiGHS's 81 pivots to 7–12x. The
pathology this issue is named for is fixed by the mechanism; what is *not*
established is that fixing it changes whole-solve outcomes (below).

**Tree panel over the stall class** — the 9 vendored QPLIB instances (the class
the LP panel's biggest reductions live in; `qplib_tree_panel.py`), 120 s each,
arms interleaved, oracle `qplib.solu`:

| | |
|---|---|
| unsound bounds (either arm) | **0** |
| status / certification regressions | **0** |
| instances where the mechanism fired | **3 / 9** (238, 5 and 1 attempts) |
| identical bound in both arms | 5 / 9 |
| tighter bound in the same wall | ON 2, OFF 2 — and one of the OFF cells never fired, so that difference is time-limit noise |

So at tree level it is a **wash**: mostly inert, no harm, no demonstrated gain.
The reason is structural, not a tuning miss — the stall is a property of large
lifted relaxations solved from a slack start, and a tree run spends its time on
short warm re-solves from a parent basis, which do not stall. No arming of this
mechanism changes that: even a perfect root-only arming saves one solve out of
thousands of nodes.

**An instrument defect in that panel, disclosed.** Its first run reported four
`UNSOUND bound` issues, in **both** arms, on `QPLIB_2967` and `QPLIB_3852`. Both
are **maximize** instances (4 of the 9 vendored QPLIB instances are), where the
dual bound is an *upper* bound; the harness had assumed minimize. Every flag was
false, and the same bug had the sign of the bound *comparison* backwards, so the
one instance where the mechanism fires heavily read as a regression when it is in
fact the tighter arm. `tree_panel.py` had carried the sense correctly all along;
this harness was written without it. Fixed, and the sense now prints per row.

**Falsified along the way** (recorded so they are not retried): the dual Harris
pass, twice (§18 and #1008); Bland at a reachable threshold (§18); unconditional
(unarmed) cost perturbation, on wall median 1.044x; and perturbing *every*
nonbasic cost, which makes an LP with free columns reject its own warm start.

## 29. #1193 nvs19's primal stall: the dual side was never the problem, and two instruments lied (2026-09-06)

`nvs19` returns **-1098.2** against a **-1098.4** optimum and exits on
`max_nodes`, not the clock. The issue text proposed reading that as a *dual*
symptom — "100k nodes with a 34% remaining gap on an 8-variable integer nonlinear
problem suggests the bound is not tightening, which points at the relaxation
rather than the search order". **The measurement says otherwise, and the issue's
own step (1) is what falsified it.** Raising the budget reaches -1098.4
(radius-1 box search, `obj=-1098.4`, `wall=72.8 s`), so the point is reachable
and the defect is on the **primal** side: the incumbent search never gets there
within budget. Everything below follows from taking that measurement first.

**Falsification 1 — the planned fix was a no-op.** The entry plan was a sub-MIP
escape hatch on the stalled incumbent. Measured on nvs19: it never executes.
`INTEGER_BOX_SEARCH_CALLS=0`, and the instrumented kernel route reports
`_try_native_spatial_kernel = 1, returned_None = 0`. No amount of tuning a
heuristic that is never called can move this instance. Building it would have
produced a flag that measured nothing and read as a pass — the §6 failure mode,
reached by skipping §4's entry experiment.

**Falsification 2 — #1153 removed the Python primal layer without measuring it.**
`_try_native_spatial_kernel` was extended to accept `node_limit` alongside
`optimal` and `time_limit`. That made an **uncertified** kernel exit *terminal*,
which silently deleted the entire Python primal-heuristic layer from every
kernel-routed model. The `_try_native_spatial_kernel` docstring still claimed
"Node-limited or declined runs retain the established Python fallback" — false
since #1153, and corrected in this change. A budget-exhausted solve is exactly
the case where a primal improver is worth the most, and it was the case that lost
one.

**Falsification 3 — `integer_box_search`'s caps are priced in the wrong
currency.** Its `max_int_vars=3` / `max_combos=128` caps were sized against a
per-cell **sub-NLP solve**. On a model with no continuous slots that solve is
zero-dimensional and the true cost per cell is an evaluation:

| per-cell work | wall |
|---|---|
| `subnlp(...)` | 18.922 ms |
| `_finalize_candidate(...)` | 0.014 ms |

**1385×.** Priced correctly, nvs19's radius-1 grid (3^8 = 6561 cells) costs
**0.09 s** where the sub-NLP pricing implies **124.1 s** — so the caps declined
outright a search that is nearly free. End to end the box search went **72.8 s →
0.352 s (207×)**, which is what makes it affordable at the default budget.

**The fix, and what it is NOT.** Both halves — the zero-continuous *direct path*
(budgeted in `EVAL`, not `NLP_SOLVE`) and a post-kernel *exit polish* on an
uncertified exit — sit behind the single flag `DISCOPT_INTEGER_BOX_POLISH`
(default ON, `=0` restores pre-#1193 behaviour on both). The direct path is gated
on the *presence* of a continuous slot, not its width: a presolve-fixed
continuous variable conservatively keeps the sub-NLP path. Acceptance on nvs19 at
the **default** budget: **-1098.4 ON vs -1098.2 OFF, with an identical bound
(-1472.35) and an identical node count (100 000)** — the change is purely primal
on this instance.

**Falsification 4 — gating one half of a two-half fix makes the A/B meaningless.**
The first cut gated only the exit polish. The re-priced box search therefore
stayed live in the panel's OFF arm, so "OFF" was a hybrid that was neither `main`
nor the fix, and the panel measured neither half honestly. One flag now governs
both call sites; `test_the_flag_gates_the_direct_path_too` pins it.

**Falsification 5 — a neutrality gate on a nondeterministic instance measures
noise (extends #1187).** The first all-integer panel reported three hard
cert-clean problems on `ball_mk2_30`: `bound -27.8829 -> -26.8877 MOVED`,
`node_count 2029 -> 7376 MOVED`, and `ON lost the incumbent OFF had`. All three
were noise. With the flag **pinned OFF for six runs**, that instance produced
both outcomes on its own and never repeated a node count:

| run | nodes | bound | obj | status |
|---|---|---|---|---|
| 1 | 7282 | -26.8877 | None | node_limit |
| 2 | 7629 | -26.8877 | None | node_limit |
| 3 | 7465 | -26.8877 | None | node_limit |
| 4 | **2029** | **-27.8829** | **0.0** | **feasible** |
| 5 | 7646 | -26.8877 | None | node_limit |
| 6 | 7544 | -26.8877 | None | node_limit |

`polish_calls = 0` in all six and in both original panel arms — the hook provably
never ran on this instance, so the flag could not have caused what it was charged
with. The correction is **not** to exempt the instance: the panel now runs a
**third arm (OFF again, after ON)** on every instance and charges a
neutrality-class finding to the flag only when the two OFF runs agree with each
other, recording the measured OFF-vs-OFF spread otherwise. Soundness bars — no
bound past its oracle, no incumbent beating it, no ON-only infeasible incumbent,
no adoption on a certified exit — stay unconditional, since noise cannot excuse
them. The general lesson for every bound-neutrality gate in this repo: **an
empirical per-instance determinism control, not a blanket assumption that a
repeated run repeats.**

**Falsification 6 — "a certified solve must not notice a primal flag" is false,
and the bar that encoded it was measuring the wrong property.** The panel's rule
1b asserted bit-identity on any `optimal` exit. `gear` violated it — and was
right to:

| arm | obj | bound | status | nodes |
|---|---|---|---|---|
| off | 8.606434189258208e-07 | 0.0 | optimal | 31 |
| on | **3.778766482334665e-08** | 0.0 | optimal | **3** |
| off2 | 8.606434189258208e-07 | 0.0 | optimal | 31 |

Deterministic (both OFF arms bit-identical), oracle 0.0, certificate intact in
both, ON strictly closer to the optimum in 10× fewer nodes. A better in-tree
incumbent prunes harder; that is what a primal heuristic *is*. Rule 1b encoded
the superseded premise that the flag only ran after the tree finished.

The replacement is stronger, not weaker, and rests on a **measured** fact rather
than an assumption. The flag can influence a run through exactly one channel: an
improving point out of `integer_box_search`, or an adopted polish. The panel now
counts both directly, and asserts exact `bound`/`node_count`/incumbent neutrality
only where **neither produced a point in either arm** — where the flag is
*provably* inert, drift is a plumbing bug and is charged as one. In its place, on
any arm reporting `optimal` the panel now requires the objective to sit **at its
oracle within tolerance** (a false-certificate detector the old bit-identity rule
did not contain) and forbids losing certification OFF → ON; both are
unconditional, since neither noise nor a firing heuristic can excuse them. The
general rule this yields: **gate on the mechanism you can count, not on an
invariant you assume the mechanism preserves.**

**Falsification 7 — "the flag is changing these runs through a channel my counter
misses" was my own hypothesis, and it is false; the counter was measuring the
wrong thing, and the two-sample determinism control was too weak.** Panel 3 (66
in-repo instances) failed cert-clean on three findings: `tls2 bound 5.29999995874
-> 5.2999998753 MOVED`, `tls2 node_count 171 -> 209 MOVED`, and `tspn12
node_count 159 -> 191 MOVED`. In each the two OFF arms had agreed exactly, so the
determinism pre-check licensed charging the drift to the flag, and I wrote that
the flag "really is changing these runs through a channel my `box_hits` counter
misses." A direct probe (`scratchpad/issue1193/reach.py`, three solves at flags
0/1/0 with the channel counted) falsified that:

| instance | continuous vars | `ibs_calls` | direct-eligible | nodes at flags 0 / 1 / 0 |
|---|---|---|---|---|
| `tls2`   | 4  | 0 | 0 | 171 / 253 / 145 |
| `tspn12` | 24 | 1 | 0 | 191 / 191 / 191 |

On `tls2` `integer_box_search` is never called at all, so the flag has no channel
whatever — yet two runs at the *same* flag value differ by 26 nodes. On `tspn12`
it is called once per solve, but with 24 continuous slots the zero-continuous
direct path can never engage, so the call behaves identically in both arms; the
three runs are bit-identical (bound 203.37071810676102, obj 262.64739579632794),
and the standalone flag=0 run returns **191** nodes — the exact value panel 3 had
attributed to the flag's ON arm, while both of its OFF arms drew 159. Neither
finding is the flag. Both are the pre-existing run-to-run nondeterminism of
falsification 5 (#1187), and on `tspn12` it is process-state-dependent rather than
per-solve, which is precisely what a two-sample OFF/OFF control cannot see.

Two instrument defects, both of the §6 family — a counter that counts something
adjacent to what the gate claims to prove:

1. **Inertness was defined on the effect, not the channel.** `box_hits` counts
   `integer_box_search` *returning a point*; but the flag can only act through a
   *direct-path-eligible* call. A call on a model with any continuous slot takes
   the identical route in both arms, and a direct-path call that finds nothing
   still spends #912 work budget. The panel now counts `direct` — calls where
   `not np.any(~_get_integer_mask(model))` — and defines `inert` on that, so
   "the flag was inert here" is a proof rather than an inference.
2. **Two samples cannot establish determinism.** Any instance carrying a
   neutrality-class finding is now re-measured with four *additional* OFF runs
   (`escalate()`); if every OFF outcome still agrees, the drift stays a hard
   problem. This is an escalation, not an exemption — it widens the control
   sample before a finding may be excused, and a drift that survives the wider
   sample fails the panel exactly as before.

The lesson generalizes falsification 6's: *gate on the mechanism you can count* —
and make sure the thing you count is the mechanism, not a downstream symptom of
it. A counter one step off the channel reads as rigor while proving nothing.

## 30. Model construction: the numpy shape probe was the win; `__slots__` was not (2026-09-07)

Entry question: discopt's Python modeling layer builds a 40-form × 5,000 =
200,000-instance model in ~5 s and ~1.74 M live Python objects. How much of that
is recoverable *without* the template-IR representation change?

**Attribution first** (20 000 instances of one form, min of 3 reps):

| stage | wall | per instance |
|---|---|---|
| model setup (sets + vars) | 0.005 s | — |
| expression tree only (`x*y`) | 0.254 s | 12.70 µs |
| + `Constraint` wrapper (`<= 4.0`) | 0.329 s | 16.43 µs |
| full `m.constraint(...)` | 0.375 s | 18.75 µs |

**89% of construction is inside expression-node creation**, not the indexed-family
bookkeeping around it (11%). So the target is the node constructors.

### What worked: pure-integer index shapes (shipped)

`Expression.__getitem__` → `IndexExpression.__init__` → `_index_result_shape`
ran `np.broadcast_to(np.zeros(()), base_shape)` and indexed the resulting view —
**once per `x[i]`, on every element of every indexed family** — purely to
re-derive that a scalar index into a 1-D variable has shape `()`. Answering
pure-integer indexing arithmetically (`k` integer axes consumed leaves
`base_shape[k:]`) gave, interleaved in one process with a marker assertion:

| model | before | after | |
|---|---|---|---|
| 20k-instance bilinear family, 9 reps | 18.49 µs/inst | 9.64 µs/inst | **1.92×** (pooled sd 0.016 s) |
| 40 forms × 5 000 = 200k rows, 5 reps | 27.92 µs/inst | 21.21 µs/inst | **1.32×** |

Bound-neutral (CLAUDE.md §5): paired LP/MILP/NLP/MINLP solves bit-identical on
status, objective and `node_count`. `bool` is excluded from the fast path —
`isinstance(True, int)` holds but numpy treats a scalar bool as a *mask*
(`zeros((5,))[True].shape == (1, 5)`), so admitting it would return `()` and
silently mis-shape the node, with no exception.

### What did not work: `__slots__` (implemented, measured, reverted)

**The hypothesis was built on a bad number and is retracted.** `__slots__` was
scoped on "85% of every node is its instance `__dict__`", from
`sys.getsizeof(inst.__dict__)` = 280 B against a 48 B object. That figure is
wrong: CPython uses **key-sharing (split-table) instance dicts**, so the key
table lives once on the class and `getsizeof` re-counts it for *every* instance.
`tracemalloc` on a 3-attribute class puts the real cost at **96 B/instance with
a dict, 64 B with slots — a 1.5× per-object ratio, not 5×.**

Measured on the 200k model, 20 alternating rounds per arm, fresh process each,
with a marker assertion that each arm loaded the code it claimed:

| | no slots | slots | |
|---|---|---|---|
| retained RSS | 203.4 MB (sd 0.00) | 195.6 MB (sd 0.02) | **−3.8%** (7.8 MB) |
| build wall | 4.078 s (sd 0.192) | 3.947 s (sd 0.275) | +3.2%, Welch t = 1.74, **95% CI [−0.4%, +6.8%]** |

The time interval **crosses zero at n = 20 per arm** — no demonstrable speedup.
The memory effect is real but small. Against that, `__slots__` imposes a
permanent invariant on the hierarchy that fails *silently*: a future
`Expression` subclass that omits it restores `__dict__` for its whole subtree
with no error and no failing test. Sound but not helpful — the
`DISCOPT_CUT_INHERIT` disposition — so it was **reverted**, measurement recorded
here.

One thing the attempt did earn: slot names were derived by running a
`__setattr__` recorder over the smoke suite rather than by reading `__init__`,
and that caught `Variable._builder_idx` (assigned from `Model`, never in
`Variable.__init__`), which an AST pass over the class bodies had missed. If
this is ever revisited, derive the attribute set empirically again.

### Where the memory actually is (the durable finding)

Retained allocation by site, 40 000-instance model, **944 B per constraint
instance**:

| B/inst | site | what |
|---|---|---|
| **182** | `core.py:841` | `Constant.value = np.asarray(value, dtype=np.float64)` |
| 160 | `core.py:747` | `IndexExpression(self, idx)` |
| 126 | `core.py:1286` | `Constant(x)` in `_wrap` |
| 110 | `core.py:652` | `BinaryOp("-")` from `__le__` normalization |
| 72 | `core.py:684` | `Constraint(...)` |
| 49 | `core.py:3652` | `c.name = f"{name}[{key_label(member)}]"` |

**Every scalar literal in a model becomes a numpy 0-d array** where a Python
float is 24 B — 182 B/instance, 19% of retained memory, roughly 4× everything
`__slots__` recovered. That is the next memory target, not slots. It is a wider
change (consumers read `.value` expecting an ndarray) and needs its own scoping.
The 49 B/instance of constraint *name strings* — debugging metadata materialized
for all 200 000 rows — is a second, cheaper candidate.

### Ceiling for this approach

Construction cost is otherwise flat and diffuse across `_known_shape` (called 4×
per `x[i]`), `_integer_index_out_of_range`, and the node constructors — no
remaining single hotspot. Python-level work of this kind gets ~1.3–1.9× on time
and a few percent on memory. For reference, `oximo` (Rust, arena-allocated
expression nodes, same per-instance construction model) builds the identical
200k-instance model in **0.132 s / 41 MB** against discopt's ~4 s / ~196 MB.
That remaining gap is representational, not a constant factor, and is what the
template IR would address.

## 31. The arena performs (7.3× measured); the blocker is identity, not speed (2026-09-09)

Entry experiment for issue #1215's "open question worth settling early" —
whether construction should keep producing an intermediate Python DAG that is
then converted, or emit arena-shaped data directly. Run **before** any
representation change, per §4. Instruments, both in-tree:
`discopt_benchmarks/scripts/bench_model_construction.py` (the standing
discopt-vs-Pyomo baseline) and
`discopt_benchmarks/scripts/issue1215_arena_prototype.py` (this experiment,
with a `--mode verify` soundness gate).

### The full budget, not just the build

The issue measured the build. The cost a solve actually pays is build **plus**
the lowering to the Rust arena. On the 200k-instance model, one process:

| stage | wall | µs/inst | retained |
|---|---|---|---|
| build Python DAG | 2.732 s | 13.66 | 182.3 MB |
| lower → Rust arena (`model_to_repr`) | 1.427 s | 7.14 | 34.8 MB |
| **total** | **4.159 s** | **20.80** | **217.1 MB** |

The lowering is **34% of the budget** and was not in the issue's headline.

**The arena is more compact than the DAG that produces it, by a
model-shape-dependent factor**: on this model, 245,043 nodes for 200,000
constraints — **1.23 nodes/instance** at 142 B/node against ~6 Python
nodes/instance, a **4.9×** ratio. Hash-consing (`ExprArena::enable_interning`)
is doing that: the ~45k shared inner nodes (`x[i]`, `y[i]`, `x[i]*y[i]`,
`exp(x[i])`, …) intern across all 40 forms, leaving one unique `Sub` per row.
So the representation the solver consumes is *not* the expensive one — the
intermediate is.

**Do not quote 4.9× as a general figure** (an earlier draft of this section did,
as "6×", and it is retracted). The ratio is entirely a function of how much
structure a model shares. Measured on a process-style model where one nonlinear
term is reused across N constraints
(`issue1215_expressiveness_audit.py --mode cse`, N = 1000):

| how the shared term is written | Python nodes/con | arena nodes/con | ratio |
|---|---|---|---|
| hoisted, built once | 6.01 | 4.01 | 1.50× |
| rebuilt inside the loop | 14.00 | 4.01 | **3.49×** |

The second row is the useful property: **hash-consing makes the natural way to
write it — rebuilding the term in the loop — cost the same as hoisting it.** The
arena node count is identical (4.01/con) either way, so a shared nonlinear
subexpression is stored, and differentiated, once regardless of authoring style.
The honest range across the two shapes measured is **1.5×–4.9×**.

### The arena performs: 7.3× through the public API

Flat arena (parallel `op`/`a`/`b`/`k` lists, integer handles), interleaved
A/B/A/B in one process, 5 reps, load gate 0.33, 200k rows:

| arm | median | µs/row | retained | B/row | vs current |
|---|---|---|---|---|---|
| current (one unslotted object per node) | 2.656 s | 13.28 | 182.2 MB | 911 | 1.0× |
| **arena + slotted handle per node (public operator API)** | **0.363 s** | **1.81** | **74.9 MB** | 374 | **7.3×** |
| arena + names + collision check, no handle objects | 0.174 s | 0.87 | 74.3 MB | 372 | 15.3× |
| arena raw (integer handles, no bookkeeping) | 0.105 s | 0.52 | 51.3 MB | 257 | 25.3× |

Reference on the same model: **Pyomo 6.10.1 = 6.67 µs/row**, **oximo 0.6.0 =
0.66 µs/row**.

Soundness-gated: `--mode verify` evaluates every prototype row against the
current path's compiled row on random points — 5,000 comparisons, max abs error
**7.1e-15**. A fast arena that encodes a different model is worthless, so this
gate runs before any timing claim is believed.

**The decisive line is `arena-api` → `arena-named`: 1.81 vs 0.87 µs.** That
factor of 2 is the cost of allocating one Python handle object per node, and
operator overloading (`x[i] * y[i] <= c` — discopt's public API) makes it
unavoidable. So:

* an arena-backed discopt would be **~3.7× faster than Pyomo** and land near
  **1.8 µs/row**;
* it would **not** reach oximo's 0.66 µs, and the residual 2.7× is the Python
  object per node, not the representation. "Fast like oximo" is not reachable
  through a Python operator-overloading API. This is the honest ceiling and
  should be stated as such rather than re-derived a fourth time.

Treat 7.3× as a **ceiling, not a forecast**: the prototype does no static shape
inference, no out-of-bounds guard, no builder variable registration, only the
operators the four forms need, and no hash-consing (565,002 nodes where the
Rust arena interns to 245,043 — so real memory would be *better*). Restoring
the guards spends some of the 7.3× back.

### What actually blocks it: identity, not speed

Consumer census over `python/discopt` (`isinstance` and attribute reads that a
handle-backed node would have to satisfy):

| surface | sites | disposition |
|---|---|---|
| `isinstance(n, BinaryOp/Constant/Variable/UnaryOp/IndexExpression/FunctionCall/Parameter/Constraint)` | 1,051 | **solvable** — per-opcode slotted handle subclasses of the existing classes; `arena-api` already prices one typed object per node |
| `.left` 603, `.right` 644, `.op` 594, `.value` 542, `.operand` 270, `.args` 185, `.base` 180, `.terms` 133, `.index` 86 | ~3,240 | **solvable** — properties reading the flat arrays, returning handles |
| `type(n).__name__` dispatch | 178 | **solvable** — falls out of per-opcode subclasses |
| `.body` readers | 63 files | **solvable** — `Constraint.body` returns a handle |
| `id(node)`-keyed traversal (`_seen`/`visited`/memo sets) | 170 | **the blocker** — see below |
| Rust `convert_expr` dispatch on Python class name | 4 | moot if construction emits the arena directly |

`Expression.__hash__` is `object.__hash__` (identity) — deliberately, because
`__eq__` is overloaded to build a `Constraint`, so value equality is
unavailable. Two consequences, and they are the same risk that candidate #1
(caching `IndexExpression` per position) carries on its own:

1. **A shared node is visited once, not once per parent.** Cached leaves and
   hash-consing turn the tree into a DAG; a `seen`-set traversal that today
   walks `x[i]` twice in `x[i]*y[i]` would walk it once. Any consumer that
   *counts* or *accumulates* per visit — not merely collects — silently changes
   its answer.
2. **Handle identity must be interned too.** If `.left` mints a fresh handle
   per access, `id()` is unstable and every identity-keyed memo degrades to a
   cache miss (slow but correct) or a wrong answer (if used as a visited-set).
   The arena must cache one handle per node id.

Neither is caught by a metaclass or a property. This is where the work is, and
it is why the arena is a **branch-and-verify** job over those 170 sites rather
than a representation swap. Nothing here is bound-changing (CLAUDE.md §5:
construction must leave `node_count`, certified `objective` and status exactly
unchanged), so the gate is the #1208 pattern — paired LP/MILP/NLP/MINLP solves,
bit-identical on status, objective and `node_count`.

### Disposition

### Expressiveness: 8 of 9 construct families already lower; `CustomCall` does not

An arena-native path makes the arena the *primary* representation, so it must
carry what the modeling layer can express. Measured with
`issue1215_expressiveness_audit.py --mode coverage` — build one model per family,
lower it with `model_to_repr`, assert the arena's constraint count matches the
model's so an empty lowering cannot pass:

| family | result |
|---|---|
| scalar nonlinear (`exp`/`pow`/`log`) | lowers |
| shaped: `matmul` + `sum` | lowers |
| shaped: `norm` + elementwise | lowers |
| `Parameter` (changeable between solves) | lowers |
| GDP disjunction (`either_or`) | lowers |
| NN embedding: ReLU big-M | lowers (83 nodes, 18 constraints) |
| NN embedding: smooth full-space | lowers (55 nodes, 9 constraints) |
| DAE collocation | lowers |
| **`dm.custom` (opaque callable)** | **REFUSED** — `TypeError: Unknown expression type: CustomCall` |

`ExprNode` has 11 variants and **no opaque-callable one**, so `convert_expr`
rejects `CustomCall` outright; `solver.py` already routes such models onto a
separate AD-only path (`_contains_custom_call` and its admission gates). This is
the one hard representational boundary, and it is pre-existing — not introduced
by the arena. An arena-primary design must either add an `Opaque(handle)` variant
backed by a side table of Python callables, or accept that `dm.custom` models
keep the object path. Silently falling back would be the bad outcome: a process
model that calls an external property package would get the slow path with no
signal.

Two structural notes from the same audit:

* **GDP is authored above the arena.** `either_or` lowered 3 arena nodes and **0
  constraints** — the disjunction is stored in Python model state and
  reformulated (bigM/hull) to ordinary algebra later, so the arena only ever
  sees post-reformulation rows. The reformulation passes are Python-object
  consumers and need the handle compatibility shims like any other consumer.
* **The NN and DAE layers are ordinary algebra.** Both lower with no special
  casing, which means they inherit the arena's win rather than needing a
  parallel path.

### Disposition

The arena is **worth building**: 7.3× and 2.4× lighter through the public API,
soundness-gated, and it also deletes the 34% lowering step rather than merely
speeding the build. But it is gated on the identity audit, not on further
performance work — the performance question is now **settled** and should not be
re-measured. Candidates #1–#4 in the issue are the same identity risk at
smaller scope; #1 (leaf caching) is the natural first increment because it
forces the identity audit on the narrowest possible surface.

## 32. Differentiability: three AD regimes, all built from the Python DAG (2026-09-09)

Follow-on to §31, prompted by the question of whether an arena-primary
construction path preserves differentiability — which matters because mb-doe's
Fisher-information work is a derivative computation, not a solve. Measured with
`issue1215_expressiveness_audit.py --mode coverage`, which now reports an
arena column *and* a tape column per construct family and proves the tape
differentiates (real gradient entry counts) rather than merely builds.

### The boundary is the same one, in both columns

| construct family | arena | differentiable (AD tape) |
|---|---|---|
| scalar nonlinear (`exp`/`pow`/`log`) | 13 nodes / 1 con | tape, grad 4 entries |
| shaped: `matmul` + `sum` | 7 / 1 | tape, grad 3 |
| shaped: `norm` + elementwise | 6 / 1 | tape, grad 5 |
| `Parameter` | 9 / 1 | tape, grad 2 |
| GDP `either_or` | 3 / 0 | tape, grad 2 |
| NN ReLU big-M | 83 / 18 | tape, grad 14 |
| NN smooth full-space | 55 / 9 | tape, grad 11 |
| DAE collocation | 15 / 2 | tape, grad 16 |
| **`dm.custom`** | **REFUSED** | **no tape (JAX)** |

**8 of 9 arena-representable, 8 of 9 tape-differentiable, and it is the same
construct failing both.** Opaque callables route to JAX for representation *and*
for AD, consistently. That coherence is worth stating: there is no family that
the arena can hold but cannot be differentiated, or vice versa.

### Three regimes, one fan-out point

| regime | engine | built from |
|---|---|---|
| solve-time `∇f`, `J`, `∇²L` | POUNCE Rust tape (default since `a2fb90d2`) | Python DAG, via `_nl_expr_compiler` (22 `isinstance` checks) |
| parameter sensitivity `∂y/∂θ` (FIM) | JAX `jacrev` | Python DAG, via `dag_compiler.compile_expression` |
| differentiating *through* the solve | JAX | `_relax/differentiable_*.py` |

**All three walk the Python expression DAG. None reads the arena.** The only
module that reads the arena at all is `_relax/nl_reconstruction.py`, via
`PyModelRepr.get_node` — so the read API exists, but no derivative path uses it.

This is the load-bearing consequence for §31 and it enlarges the job: the Python
DAG is not merely an expensive intermediate, it is the **fan-out point for four
independent lowerings** (tape, JAX compile, `model_to_repr`, plus each consumer's
own walks). An arena-primary construction path therefore has two coherent shapes:

1. **Handle shims** — the arena is primary and every lowering keeps walking what
   looks like the old object DAG. Cheapest, and the 7.3× stands, but it keeps
   four walkers and adds a fifth representation.
2. **Re-point the lowerings at the arena** — `_nl_expr_compiler` and
   `dag_compiler` read arena nodes instead of Python objects. Larger, and the
   architecture the arena actually argues for: the arena's 11 `ExprNode` variants
   already cover what both lowerings dispatch on, and it deletes the 34% lowering
   step (§31) rather than duplicating it.

Neither is chosen here. What is settled is that **differentiability is not a
blocker** — no construct is differentiable today that the arena cannot hold.

### Retraction: mb-doe does not depend on the `Parameter` re-solve path

§31's disposition and a prior session note flagged `dag_compiler`'s
`param_index[id(expr)]` as "the path mb-doe depends on most". **That is wrong and
is retracted.** Reading `discopt-doe`'s `model_based.py`: unknown parameters θ are
model **`Variable`s**, placed in the flat variable vector
(`x_flat.at[p_idx].set(theta_vec)` over `variable_slices`), and the FIM comes from
`jax.jacrev(y_one, argnums=1)` on a closure over
`dag_compiler.compile_expression` — *not* `compile_expression_params`. Model
`Parameter`s are passed separately as `p_flat_const`, i.e. as constants. The
comment in that file is explicit: "p_flat for any model Parameters (distinct from
unknown parameters)."

So the identity-keyed `param_index` is **not** mb-doe's critical path.
`dag_compiler.compile_expression` is — jitted, `vmap`ped and `jacrev`ed on the
FIM hot path — which puts it top of the list for the §31 identity audit, above
the `Parameter` mutability question.

## 33. Construction is not mb-doe's bottleneck; the XLA trace is — and the tape can replace it (2026-09-09)

§31 settled that an arena construction path is worth 7.3×. This section asks the
different question of whether that is the right *direction* for discopt as the
modeling foundation for mb-doe, and the answer is **no** — measured.

### Where mb-doe's time actually goes

An mb-doe-shaped workload (N candidate experiments, each a 2-state collocation
DAE with a nonlinear rate law, 4 unknown parameters as `Variable`s, responses
differentiated w.r.t. θ for the FIM), replicating `discopt-doe`'s own pattern in
`doe/model_based.py`. Stage costs, using the better-controlled A/B figures from
`issue1215_tape_sensitivity.py` for the JAX column:

| N_EXP / NFE | build model | XLA trace | 300 FIM evals | construction share |
|---|---|---|---|---|
| 8 / 6 | 7.6 ms | 116 ms | 3.3 ms | **6.0%** |
| 32 / 8 | 14.0 ms | 187 ms | 14.4 ms | **6.5%** |
| 64 / 12 | 24.5 ms | 301 ms | 22.2 ms | **7.0%** |

**Construction is ~6–7% and the one-time XLA trace is ~86–91%.** The arena's
7.3× on construction therefore buys roughly **5–6% end-to-end** on this workload.
That is not a foundation-level win, and §4 says the measurement wins over the
plan: *the arena is the right answer to issue #1215 as written (construction
really is 2.4× slower than Pyomo, and on a 200k-row model that is 3.2 s), and the
wrong first investment for the mb-doe foundation goal.*

### Retraction: three figures from the first profiling pass

The first pass of this profile reported the 64/12 case as **32,771 µs/eval**,
making FIM evaluation **91.5%** of total and construction **0.2%**. A second,
better-controlled measurement of the same quantity puts that evaluation at
**73.9 µs** — a 440× discrepancy, with the first run showing sd 13,355 µs against
a median of 32,771. **All three figures (32,771 µs, 91.5%, 0.2%) are retracted**
and the table above supersedes them. The cause is not established; the first
probe rebuilt the flat vector from `jnp.zeros` per call with all states at zero
and stacked 64 separately-compiled closures, and the variance suggests
recompilation or memory pressure rather than steady-state cost. Per §9, a timing
claim needs an interleaved control — the first pass had none, the second does.

The direction conclusion is unchanged either way: under the retracted numbers
construction was 0.2%, under the corrected ones 7.0%. Both say the same thing.

### The tape reproduces `∂y/∂θ` exactly, and skips the trace

The tape already tapes a residual vector as the constraint rows of an auxiliary
`NlProblem` and reads its `R × n` Jacobian (the Gauss-Newton path, §"What did not
work" notwithstanding — that trick *did* work). **Responses are residuals under a
different name**, so the same mechanism yields the FIM sensitivities. Entry
experiment, stated kill criterion 1e-9 (`issue1215_tape_sensitivity.py`):

| N_EXP / NFE | tape build | jax build | tape eval | jax eval | max rel. err |
|---|---|---|---|---|---|
| 8 / 6 | 0.41 ms | 116.18 ms | 5.6 µs | 10.9 µs | **0.000e+00** |
| 32 / 8 | 0.91 ms | 186.73 ms | 16.7 µs | 47.9 µs | **0.000e+00** |
| 64 / 12 | 2.40 ms | 300.74 ms | 158.7 µs | 73.9 µs | **0.000e+00** |

Exact agreement — not "within tolerance", bit-identical — at every size. Setup is
**50–125× cheaper** because there is no XLA trace. Per evaluation the tape wins at
the two smaller sizes and **loses ~2× at the largest**, with an unexplained sd of
527 µs; that column is not settled and must not be quoted as a win.

### Why this is the more future-proof direction

1. **It removes the second AD engine.** Today: solve derivatives on the Rust tape,
   parameter sensitivities on JAX (§32). mb-doe forces JAX back into a project
   whose stated property is "a default solve imports zero `jax` modules". One
   engine that differentiates w.r.t. anything in the variable vector is the
   correct foundation, and this experiment shows the tape already can.
2. **It attacks 86–91% instead of 6–7%.** The XLA trace is the cost, and the tape
   has no analogue of it.
3. **It is additive, not a rewrite.** No change to the modeling API, no change to
   the expression representation, no identity-semantics risk — the §31 blocker
   (170 `id(node)` sites) is not on this path at all.
4. **It does not foreclose the arena.** §31's 7.3× stays available and stays true;
   it simply is not first.

### Revised ordering

1. **Tape-based parameter sensitivities** for mb-doe (this section). Highest
   value, lowest risk, no API surface.
2. **Decide `dm.custom`** (§32): give the arena and the tape an opaque-node
   variant, or accept permanent JAX exile. This gates whether the arena could
   *ever* be the single representation, and process modeling — external property
   packages — is exactly where `dm.custom` lives. Deciding it after building an
   arena-primary path would be the expensive order.
3. **Construction**, and then the cheap targeted wins of #1215 (#1–#4) before the
   full arena, since the arena's remaining value is a 5–6% end-to-end effect on
   this workload and a real one only on 100k-row models.

## 34. §33 validated on the real path: 73–117× on discopt-doe's own `compute_fim` (2026-09-09)

§33's tape result was measured on a synthetic replica of discopt-doe's
sensitivity pattern. Per the #727 lesson (synthetic root-gain 0.68, real gain
0.0) that is not sufficient, so this drives
`discopt.doe.fim.compute_fim` — the shipped entry point — on real `Experiment`
subclasses. `discopt-doe`'s own `test_fim.py` + `test_langmuir_batch_reactor.py`
pass in this tree first (35 passed), so the comparison has a working oracle.

### The real path: construction is 0.1%, JAX autodiff is 98.6%

| case | first call | repeat median | build model | build share |
|---|---|---|---|---|
| langmuir n=5 | 546.6 ms | 39.8 ms | 0.04 ms | **0.1%** |
| langmuir n=50 | 1155.1 ms | 342.1 ms | 0.25 ms | **0.1%** |
| langmuir n=200 | 3276.7 ms | 1423.1 ms | 1.11 ms | **0.1%** |
| kinetics n=50 | 952.7 ms | 460.1 ms | 0.32 ms | **0.1%** |
| kinetics n=200 | 2207.6 ms | 1862.4 ms | 1.38 ms | **0.1%** |

**Construction is 0.1% of a real `compute_fim` call at every size** — §33's
synthetic estimate of 6–7% was *generous* to the arena. cProfile on
kinetics n=200, 5 calls, **23.3 M Python function calls**:

```
19.881s  compute_fim
19.607s    _compute_jacobian_autodiff          <- 98.6%
19.543s      jax api.py:834(jacfun)
14.797s        jax core.py:679(bind)  x 113,110 calls
12.650s        jax api.py:1638(vjp) -> linearize
11.542s        _relax/differentiable.py:138(fn)  x 1,000
```

**And it re-traces on every call** — the repeat median is 1.4–1.9 s, not
microseconds, so nothing is cached across calls. A design optimizer looping on
`compute_fim` pays a full O(model-size) Python-level JAX trace per iteration.

That splits the opportunity into two fixes, **neither of which is the arena**:

1. **Cache the traced Jacobian in discopt-doe.** Plugin-side, needs no discopt
   change. Probably the cheapest large win available anywhere in this analysis.
2. **Use the tape, which has no trace to pay.**

### The tape reproduces the shipped Jacobian to roundoff, 73–117× faster

`issue1215_real_fim_validation.py`, validated against `FIMResult.jacobian` over
**1500 Jacobian entries**, kill criterion 1e-9:

| case | doe median | tape build | tape eval | speedup | max rel. err |
|---|---|---|---|---|---|
| langmuir n=50 | 362.5 ms | 3.57 ms | 9.5 µs | **101×** | 8.882e-16 |
| langmuir n=200 | 1409.6 ms | 13.89 ms | 22.9 µs | **101×** | 8.882e-16 |
| kinetics n=50 | 468.7 ms | 5.41 ms | 14.0 µs | **86×** | 2.528e-16 |
| kinetics n=200 | 1860.1 ms | 25.50 ms | 38.0 µs | **73×** | 3.767e-16 |

Agreement is float roundoff (~1e-16), not merely inside the bar. The speedup
column includes the tape build, so it is end-to-end for one FIM evaluation from
a fresh model.

**What this does not prove:** agreement is against what discopt-doe already
computes, so it shows the tape reproduces the shipped answer — not that either is
right in absolute terms. `compute_fim(method="finite_difference")` is the
independent third leg and has **not** been run.

### `discopt.parametric` is a public contract, so the tape supplements rather than replaces

`compute_fim` imports `compile_expression` from `discopt.parametric`, a **public**
module (7 names in `__all__`) whose documented contract is exactly this:
"Parameter values are *not* baked in as constants — they are read from `p_flat`,
so derivatives with respect to parameters are available via `argnums=1`." The
two-AD-engine situation of §32 is therefore partly *by design*, not accident. The
tape can be a faster route used inside `compute_fim`; `discopt.parametric` must
keep working, and it is a Python-DAG walker, so it stays on the list of things an
arena change must not break.

### Corrected dependents census (the registry was incomplete)

`.github/dependents.yml` listed five repos and was missing **jax-kipet**
(`kipetax`), which the release-notification workflow therefore never told about a
breaking change. Added in this commit. Full census — `isinstance` against node
classes, node-internal attribute reads, and `id(node)`-keyed traversal:

| repo | .py | LOC | `.body` | isinstance | attr reads | `id(node)` | private imports |
|---|---|---|---|---|---|---|---|
| discopt-doe | 62 | 28,674 | 1 | 2 | 38 | 0 | 13 |
| **discopt-aggregation** | 71 | 14,900 | **34** | **82** | **153** | **8** | **37** |
| discopt-mkm | 64 | 9,886 | 0 | 4 | 6 | 0 | 11 |
| discopt-apps | 6 | 687 | 0 | 0 | 0 | 0 | 6 |
| discopt-course | 5 | 1,155 | 0 | 0 | 1 | 0 | 0 |
| jax-kipet | 67 | 11,322 | 0 | 1 | 67\* | 0 | 4 |
| tightrope | 88 | 15,013 | 0 | 0 | 11 | 0 | 0 |

\* jax-kipet's `.left`/`.right`/`.op` reads are on **its own** nodes, not
discopt's — see below.

**tightrope is not a dependent at all.** Its single "discopt" mention is a comment
("No hand-written derivative code, and no discopt dependency"). It is a sibling
project that solves constrained NLPs with its own JAX autodiff and IPM — i.e. it
independently reimplements capability discopt has. Worth knowing; not a
compatibility constraint. It was **not** added to the registry.

**discopt-aggregation remains the only expression-walking dependent**, so §31's
identity audit surface is unchanged by these two additions.

### A real expressiveness gap, found in jax-kipet

`kipetax/model_tools/proxy_vars.py` implements a **shadow expression layer** —
`KipetProxy`, `PendingBinaryOp`, `PendingUnaryOp` with full operator overloading —
because "users write ODE right-hand sides using KipetProxy objects, which build
pending expression trees. At solve time these trees are resolved into real discopt
expressions via `resolve_expression()`."

discopt's `Expression` requires the `Variable` object to exist before it can be
referenced, so a downstream project needing **late-bound, name-referenced
expressions** had to rebuild the operator layer. That is a genuine gap for
discopt-as-a-foundation, and it is the *same* underlying need as the arena's
template idea: a structure built once and bound to concrete variables N times.
If an expression-layer change is undertaken, late binding belongs in scope —
it would delete a whole shadow layer in a dependent rather than merely speed one
up.

## 35. Bound-neutrality is necessary but not sufficient for downstream consumers (2026-09-10)

Found while fixing a plugin-side perf bug, and it constrains the §31 arena work.

### The plugin bug (fixed, not shipped from here)

§34 recommended "cache the traced Jacobian in discopt-doe" as the cheapest large
win. **That recommendation was wrong: the cache already existed.**
`discopt.doe.fim._make_direct_fim_evaluator` builds the model once and
`jax.jit`s the Jacobian once, and `design.py:494` already uses it for the
adaptive single-point loop. Recorded so the same recommendation is not made a
third time.

Looking for it did find a real gap: `_joint_batch`'s scipy objective calls
`joint_fim_and_pieces`, which loops `compute_fim` over all `n_experiments`
designs — so a joint batch design pays (iterations × n_experiments) model
rebuilds and JAX re-traces while the compiled evaluator sat unused in the same
module. Hoisting it gave **82× end-to-end** on
`batch_optimal_experiment(strategy="joint")` (28.89 s → 0.35 s; 459–648× on the
objective alone), suite 428 passed / 4 skipped / 0 failed, identical to baseline.
The change lives on `perf/joint-batch-reuse-fim-evaluator` in the discopt-doe
clone; it is that repo's to merge, not this one's.

### The lesson that applies here

The two paths produce **different located designs** — `t = 1.509527` vs
`1.509528`, a 6.3e-07 relative difference that breached the 1e-10 bar the
equivalence probe had set. Four predictions, stated before running, resolved it:

| | | bar |
|---|---|---|
| P1 per-design FIM, `compute_fim` vs evaluator | 2.114e-16 | 1e-12 |
| P2 optimized criterion agreement | 2.850e-13 | 1e-9 |
| P3 each path's criterion at the *other's* designs | same plateau, 2.850e-13 | 1e-9 |
| P4 objective sensitivity at the optimum | 8.1e-06 per unit `t` | — |

The substitution is faithful (P1); the objective is *stationary* at the optimum
(P4), so a last-bit difference in the FIM moves where scipy stops at second order
while the criterion moves 2.9e-13. Evaluating the old, un-jitted path at the new
designs reproduces the new criterion exactly (P3). **A 1e-10 bar on an argmin over
a flat objective is the wrong invariant** — that bar belongs on a function value.

Independently: `compute_fim` uses `jax.jacobian` with **no jit** while
`_make_direct_fim_evaluator` uses `jax.jit(jax.jacobian(...))`, so those two paths
already disagree in the last bits across existing call sites in the same module.

### Consequence for the arena (§31)

CLAUDE.md §5 gates bound-neutral work on `node_count` and certified `objective`
being **exactly unchanged**. That gate is necessary and it is **not sufficient**
for any consumer that *optimizes over* solver output. mb-doe designs are such a
consumer: a difference far below the certification tolerance relocated a design
in its 7th digit, because argmin over a stationary objective amplifies last-bit
noise at second order.

So an arena change needs a **downstream invariant** alongside the solver-level
one. The workable form, from the evidence above: assert the *objective/criterion*
value agrees to a stated relative bar, and assert that each arm's criterion
evaluated at the *other* arm's argmin lands on the same plateau — never assert
bit-equality of a located optimum. Any panel that gates the arena on
"designs unchanged" will fail for reasons that have nothing to do with
correctness, and any panel that omits a downstream check will miss the class of
regression that actually matters to mb-doe.

## 36. Time series: the intended idiom is depth-flat; `sum()` is the trap (2026-09-10)

Asked while scoping the modeling layer as a foundation for dynamic modelling and
for experimentalist parameter estimation.

### What is already right

`discopt.dae` does the hard part. `Trajectory` (`dae/fit.py:28`) takes **arbitrary
measurement times**, and `DAEBuilder.state_at` evaluates the state via the exact
collocation polynomial, so observations need not land on collocation nodes
(`fit.py:149-165`). Per-observation weights, multi-trajectory joint fitting with
shared parameters, and a data-interpolated warm start (`fit.py:89-106`) are all
present. Scale is not the constraint: 64 trajectories × 3 states × nfe=60 →
45,888 rows in 0.66 s build / 1.0 s tape.

### The hypothesis that was wrong

A time-series objective is a sum of N residuals, so it looked like the natural way
for a user to reach the chain depth at which the recursive GDP interval walker
`gdp_reformulate._bound_expression` raises `RecursionError`. **It is not** —
`dm.sum` emits a flat `SumOverExpression`, and depth is constant in N:

| N observations | `dm.sum` | builtin `sum()` | explicit `+=` |
|---|---|---|---|
| 500 | **8** | 507 | 506 |
| 2 000 | **8** | 2 007 | 2 006 |
| 5 000 | **8** | 5 007 | 5 006 |
| 12 000 | **8** | — | — |

### The real trap, and why it is nasty

Python's builtin `sum(residuals)` — the obvious move for anyone arriving from
numpy — builds a depth-N chain. At N = 2 000 and 5 000 such a model **lowers,
tapes, exports to `.nl`, and solves correctly**; only `str(objective)` raises
`RecursionError`.

That is the worst shape of failure for the experimentalist audience: the model
*works*, and then rendering it fails — which takes out `repr` in a notebook, any
error message that interpolates the expression, and the LLM diagnosis path. The
GDP interval walker is recursive too, so a builtin-`sum` objective inside a
superstructure model fails at *reformulation* rather than at print.

Fix directions, neither architectural: make the remaining recursive consumers
iterative (the Rust lowering, tape builder, term classifier and factorable reform
already are — measured "ok" at depth 5000), or have `Expression.__add__` flatten
into `SumOver` when accumulating. Worth doing **before** the layer exists, because
once tutorials show `sum(...)` the idiom is baked in.

## 37. C-41 verified fixed; PR gate green (2026-09-10)

`ba13190` makes `model_to_repr`'s builder arm read the live Python bounds. Built
extension asserted to carry the change (§8: the marker string is present in the
`.so`).

* `repro_stale_builder_box.py` flips from `DEFECT PRESENT` to clean — the
  `add_linear_objective` route now returns `optimal obj=0.0`, matching its
  reference, and the script exits 0.
* The **untested opposite direction** is now covered. A builder box *looser* than
  the live bounds would have been a silent false `optimal` rather than a loud
  false `infeasible`; five arms — loose→tight, tight→loose, and a **disjoint
  shift** (declared `[0,1]`, live `[7,8]`) — all agree with their references and
  return solutions inside the live box.
* PR gate: `pytest -m smoke` **1209 passed, 14 skipped, 2 xpassed**; adversarial
  suite **19 passed**; `cargo test -p discopt-core` **ok**.

Caveat on the loose-direction probe: its blockless arms carry a *zero* linear
objective, so their objective value is trivially 0 and does not discriminate.
There the load-bearing assertion is "returned solution lies inside the live
bounds", which is asserted explicitly; the objective check is weaker than the
table suggests. The reproduction script does discriminate on objective.

The **2 xpassed** are being identified — expected-to-fail tests that now pass are
the signal that the stale box was masking other defects.

## 38. Construction: canonical `x[i]` closes a third of the Pyomo gap; the tape build is 2.25–2.84× cheaper from the arena (2026-09-10)

Two shipped changes on the **modelling** side of #1215 (nothing here touches the
solver). Headline, `bench_model_construction.py`, 40 forms × 5 000 = 200 000
rows, 5 interleaved reps, load 0.02–0.26, Pyomo byte-identical at 94.3 MB across
every run as the environment control:

| | µs/row | B/row | vs Pyomo (time) | vs Pyomo (mem) |
|---|---:|---:|---:|---:|
| before | 19.12 | 911 | 2.98× | 1.93× |
| after  | 11.67 | 725 | **1.88×** | **1.54×** |

Pyomo 6.10.1 is 6.22 µs/row and 471 B/row; oximo 0.6.0 is 0.66 µs/row.

### What worked: canonical element handles

The attribution that mattered was **leaf identity**, not node count:

| | discopt | pyomo | ratio |
|---|---:|---:|---:|
| `x[0] is x[0]` | `False` | `True` | — |
| indexing alone | 1.99 µs | 0.18 µs | **11.3×** |

Every `x[i]` allocated a fresh `IndexExpression`; Pyomo hands back the one
canonical `VarData`. `Variable.__getitem__` now memoises the node per index, and
indexing drops to **0.35 µs (2.0× Pyomo)**. Expression-tree construction for one
row went 4.79 → 1.24 µs, and the expression-node share of a build fell from 96%
to 45% — the bottleneck has moved *out* of node creation.

The second-order effect is likely the larger one: expressions hash by identity
(`Expression.__hash__ = object.__hash__`), so the `id()`-keyed memos carried by
all 47 DAG walkers, the relaxation layer and the tape lowering now **hit across
rows** that share an element instead of re-walking a structurally identical node
once per occurrence.

Only an exact `int` (or a tuple of exact ints) is cached, keyed on the raw index.
Normalising `np.int64(0)`, `0` and `(0,)` together would hand back a node whose
`.index` has a different *type* than the caller wrote, and consumers branch on
that (`_resolve_var_index` in the `.nl` writer treats `int` and `tuple`
differently), so those forms stay uncached rather than aliased.

### What did not work: `__slots__`, *again*

**This was a wasted round, and the record already said so.** §30 (2026-09-07)
implemented, measured and reverted `__slots__` on the node classes; this session
did the whole thing over before reading it. Re-measured, the answer is the same
and slightly worse: 144.9 → 143.1 MB (**1.2%**) with no time change (2.334 s in
both arms). CPython 3.12 gives same-shape instances a key-sharing dict, so the
per-instance `__dict__` an intuitive reading blames for ~104 B/node costs almost
nothing. Reverted, and now pinned by
`test_expression_nodes_are_not_slotted` so the next attempt fails a test instead
of spending an afternoon.

Process note: §30 exists precisely to stop this. **Read the falsification record
for the layer you are about to optimise before forming a hypothesis about it.**

### Arena-lowered AD tape (`_arena_tape`, shipped)

`model_to_repr` already walks the model into a typed Rust arena, so the tape
build's second walk of the Python DAG is redundant. `PyModelRepr.tape_program()`
returns the arena as six flat numpy arrays; lowering is one forward scan
(append-only arena ⇒ every child's id is below its parent's).

| rows | Python walk | arena scan | |
|---:|---:|---:|---|
| 1 500 | 76.8 µs/row | 27.0 | 2.84× |
| 6 000 | 79.4 | 32.6 | 2.43× |
| 24 000 | 81.5 | 36.3 | 2.25× |

Interleaved arms, 5 reps, load 0.00. Bound-neutral per §5, so the bar was exact
equality: objective, gradient, constraint values and full Jacobian agree to
**0.000e+00** across seven model shapes, including a 6 000-term builtin `sum()`
chain and sub-threshold chains with 1e-8..1e8 coefficients where reassociation
would show.

### Falsification recorded: "unsupported" is not one exception

The first revision allowlisted `TypeError: Unknown expression type` as the
"no arena representation" signal. `convert_expr` also raises
`ValueError: Unknown MathFunc: centropy` for an operator outside the core IR —
and `centropy` is produced by a *solver rewrite*, not at construction, so it is
invisible to any probe that lowers the constructed DAG. Four models that used to
solve became crashes and only the smoke suite caught it. The refusal is now
structural rather than a substring match.

### Coverage limit, and the next target

The arena tape refuses **array-valued constraint bodies** (`x <= 1.5` on a
vector, `A @ x`) because one `Constraint` there is many tape rows and the flat
encoding cannot fan out. Measured across construct families: scalar-bodied
flowsheet and indexed-sum models lower; vector and matmul bodies fall back. Since
DAE collocation and vectorised balances are exactly the 100k-scale shapes, **the
fan-out belongs in `tape_program` next**.

On construction, the remaining gap is no longer in the nodes. Post-fix
attribution of one row: expression tree 1.24 µs, `Constraint` wrapper +2.4 µs,
`Model.constraint` bookkeeping +4.4 µs. **The `Constraint` wrapper and the
indexed-family bookkeeping are now the target**, not `Expression`.

## 39. Construction: 40% of a build was garbage collection, and the Pyomo headline was nearly a lie (2026-09-10)

### GC, not node cost, was the largest remaining item

Micro-timing said one row costs ~1.9 µs of actual node construction; the
200 000-row build measured 8.31 µs/row. The 4.4× was **collection**, not
per-operation work. A model under construction is ~1.6M live, GC-tracked
container objects that are *all reachable* — nothing built so far is garbage —
so every collection triggered by allocating the next row traverses the whole
model and frees nothing.

Interleaved arms, one process, **with a full `gc.collect()` inside every timed
region** so postponed traversal is paid for and counted:

| arm | µs/row | |
|---|---:|---|
| default thresholds | 6.39 | 1.00× |
| gen-0 threshold ×100, scoped per `Model.constraint` call | 4.24 | **1.51×** |
| gen-0 threshold ×100, whole build | 4.33 | 1.48× |
| GC disabled entirely | 3.66 | 1.73× |
| `gc.freeze()` | 5.88 | 1.08× |

Two things worth keeping: **per-call scoping costs nothing** against tuning the
whole build, so the shippable, library-safe form is free; and `gc.freeze()` —
the intuitively right tool, since the built model is precisely what should stop
being traversed — is *not* the mechanism.

Shipped as `modeling.bulk_construction_gc()`, applied inside `Model.constraint`
and exported publicly, because the biggest models are built by user loops that
never reach it. GC is deliberately **not** disabled: faster still, but it leaves
an unbounded window for genuine cyclic garbage from a user's rule function.

### The headline was about to overstate discopt by 1.6×

With that shipped the benchmark read **discopt 4.18 µs/row against Pyomo 6.20 —
0.67×**, i.e. "discopt is 1.5× faster than Pyomo". Pyomo exposes the same idea as
`PauseGC` and leaves it to the caller, so that number compares a tuned library
against an untuned one. Measured under identical treatment:

| arm | µs/row |
|---|---:|
| discopt, GC scope disabled | 7.16 |
| discopt (shipped) | 4.46 |
| pyomo as written | 7.04 |
| pyomo, same GC treatment | 4.25 |

**Pyomo gains the same ~1.65×.** Like-for-like discopt is **1.24× slower**, not
1.5× faster. Both numbers are true and they mean different things, so the
benchmark now carries a permanent `pyomo-gc` arm and prints both lines with the
like-for-like one labelled — the distinction cannot be quoted away by a future
reader (this file's §11, applied to a claim before it was published rather than
after).

### Standing, and why the arena is now the only remaining lever

| | µs/row | B/row |
|---|---:|---:|
| oximo 0.6.0 | 0.66 | ~205 |
| discopt (session start) | 19.12 | 911 |
| **discopt (now)** | **4.18** | **470** |
| pyomo as written | 6.20 | 471 |
| pyomo, same GC | 3.38 | 471 |
| prototype `arena-api` ceiling (§31) | 1.81 | 374 |

Memory is at parity with Pyomo and within 25% of what the arena prototype itself
achieved — that prize is nearly spent. Time is not: the irreducible per-row cost
of the object-per-node representation is ~1.9 µs of node construction plus
allocation, so **no further micro-optimisation reaches the 1.3–3.3 µs target**.
The arena's public-API arm measured 1.81 µs/row *with default GC*, so it should
land inside the target and gain again from the GC scope on top.

Corollary for planning: the four shipped construction changes (canonical `x[i]`,
interned literals, inlined shape inference, GC scope) took 19.12 → 4.18 µs/row.
Everything left is representation.

## 40. The arena is not the lever; bulk construction is — and it already beats oximo (2026-09-10)

### Retraction: §31's 7.3× was not the representation

§31 measured a flat-arena prototype at 1.81 µs/row against the then-current
13.28 and concluded the arena was worth 7.3×. **That conclusion is withdrawn.**
The current path now measures **3.85 µs/row through the same object-per-node
representation** — the gap was almost entirely shape inference, `_wrap` call
chains, naming, family bookkeeping and GC, all since removed by other means.
What the representation itself is worth was never isolated. Measured directly,
per node:

| storage | time | memory |
|---|---:|---:|
| Python object (today) | 0.134 µs | 136 B |
| list-backed arena | 0.123 µs | 64 B |
| `array.array` arena, append | 0.258 µs | **21 B** |
| `array.array` arena, preallocated assign | 0.094 µs | 21 B |
| tuple-per-node arena | 0.621 µs | 112 B |

So an oximo-shaped arena is **1.42× cheaper to write and 6.5× lighter per node**
— real, but node storage is only ~0.5 µs of a 3.85 µs row. Projected over a full
port: **memory 468 → ~230 B/row (meets the target), time 3.85 → ~3.7 (≈4%)**, in
exchange for rewriting 47 DAG walkers and 93 `id()`-keyed memo sites. The memo
rewrite is not optional busywork: with children materialised on demand, a freed
handle's `id()` can be reused and produce a *false* memo hit, i.e. a silently
wrong tape.

Two further measurements killed the handle design outright: overriding
`__class__` so `isinstance` still works costs **5.3×** per `isinstance`
(1.2M calls per build), and materialising a child handle on `.left` costs
**17× an attribute read** — a tax every walker pays on every traversal.

### What actually reaches oximo's numbers

Same 200 000 rows, three construction routes, interleaved:

| route | µs/row | retained |
|---|---:|---:|
| per-element operators, nonlinear body | 2.82 | — |
| per-element operators, affine body (auto fast path) | 8.57 | **+0.0 MB** |
| per-element operators, affine body, `fast=False` | 2.89 | +70.2 MB |
| **`add_linear_constraints` (bulk matrix)** | **0.31** | **+0.0 MB** |

**The bulk path is 0.31 µs/row — below oximo's 0.66 — and retains nothing**,
because no Python object is created per row at all. That is 9× the per-element
path and ~20× Pyomo, and it needs no representation change: it already exists.

This reframes the whole question. Per-element operator overloading costs ~30
Python function calls per row, and *that count* is the floor — not the size or
layout of the node. oximo is fast for the same reason this arm is: its per-row
work is not interpreted. Compilation is downstream of that, not the cause; a
pure-Python bulk path already beats it.

### The trade the auto fast path makes, and how it is wasteful

`_try_fast_linear_family` is not a pessimisation — it buys **all** of the
retained memory (70.2 MB → 0.0) for 3× the construction time. At 100k scale that
is the right trade. But it reaches it wastefully: it runs the rule per element to
materialise 200 000 Python `Constraint` objects, walks each body with
`affine_form`, builds the CSR, and discards them. The direct bulk call gets the
same result at 0.31 µs/row. The waste is the per-row Python round trip, not the
matrix assembly.

### Direction

1. **A template/bulk construction API is the lever**, not a per-node arena: one
   symbolic form instantiated N times below the Python line (what JuMP's macros
   and oximo do). `add_linear_constraints` proves the ceiling at 0.31 µs/row;
   the missing piece is the nonlinear analogue.
2. **The arena remains worth doing for memory alone** (468 → ~230 B/row), but it
   is a memory project, not a speed project, and it must carry the `node_key`
   rewrite of all 93 identity sites. Do not re-scope it as a speed win.
3. Per-element construction is now 3.85 µs/row and 468 B/row against Pyomo's
   3.24 and 471 like-for-like. Further micro-optimisation there has little left.

## 41. discopt already has the oximo-class path — it is vectorised bodies, and it has holes (2026-09-10)

§40 concluded the lever is bulk construction rather than a per-node arena. It is
better than that: **the bulk path already exists for nonlinear models** and is
not linear-only. An array-valued constraint body — `dm.exp(x) + y <= b` on shaped
variables — is ONE `Constraint` that fans out to N rows.

Measured through to **solve-ready** (build + `model_to_repr` + AD tape), 40 × 1000
= 40 000 rows, identical mathematics, three reps, row counts verified per arm:

| arm | build | lower | tape | total | µs/row |
|---|---:|---:|---:|---:|---:|
| per-element (`m.constraint` + rule) | 0.136 | 0.274 | 1.969 | 2.380 | 59.5 |
| **vectorised** | 0.001 | 0.001 | 0.064 | **0.066** | **1.65** |

Peak allocation, measured in a *separate* pass: per-element 19.7 MB, vectorised
0.7 MB — **36× end to end and 28× less memory**, and the vectorised arm reaches
**solve-ready at 1.65 µs/row and 17.5 B/row**. For scale, oximo's 0.66 µs/row and
~205 B/row are *construction only*; this column includes the Rust arena and the
AD tape as well.

**Two instrument corrections, both of which changed the answer.**

*The build-only probe lied by 800×.* It put the vectorised arm at 0.005 µs/row,
because an array body is *lazy*: construction is O(families) and the per-row work
moves to lowering. Row counts do not catch this — both arms genuinely encode
40 000 rows. Only timing through to solve-ready shows the real figure.

*The first solve-ready probe lied by 2×, in the other direction.* It ran
`tracemalloc.start()` around the timed region and reported 259.5 µs/row against
14.4, i.e. 18×. tracemalloc taxes every allocation and the per-element arm
allocates far more, so it inflated that arm disproportionately — the isolated
vectorised tape measures 2.4 µs/row where the instrumented run said 14.2. With
memory moved to its own untimed pass the true figures are those above.
**Never measure time with an allocation tracer running**; take memory in a
separate pass.

### Consequence for this whole workstream

`bench_model_construction.py` measures the *per-element* idiom, so every
construction change this session (§38–§40, 19.12 → 3.85 µs/row) optimised the
slow path. Those changes are real and worth keeping, but they are not the route
to the target — the route is to make the vectorised path the idiom and to close
its gaps.

### The gaps, which are exactly where the work is

1. **The AD tape is 97% of the vectorised pipeline** (0.064 s of 0.066 s).
   `tape_program` (§38) *refuses* array-valued bodies — one `Constraint`, many
   tape rows, and the flat encoding cannot fan out — so the fastest models fall
   back to the Python DAG walk. Fanning out in Rust is the highest-value task.
2. **`.nl` export fails on array bodies.** Measured earlier today: of eight
   array-shaped construct families, six refuse with
   `Cannot write array variable x without indexing`; the objective path never
   reaches `_scalarize` at all, and `norm2` has no writer entry. So the fast
   idiom cannot be exported to the external solvers the layer must serve.
3. `_scalarize`'s `FunctionCall` branch broadcasts element-wise, which is wrong
   for a *reduction*: `norm(x)` on a 3-vector expands to three rows of
   `norm2(x[i])` rather than one. It only fails loudly today because `norm2` has
   no `.nl` opcode; give it one and the export becomes silently wrong.

### Direction

Stop optimising per-element construction. The order is: (1) array fan-out in
`tape_program`; (2) the `.nl` array-body and reduction gaps; (3) make the
vectorised form the documented idiom, with the benchmark carrying a vectorised
arm so the two are never confused again. On the numbers above the vectorised path
already exceeds the stated target (oximo-comparable memory, 2-5x oximo speed) on
both axes; the work is to make it usable end to end, not to make it faster.

## 42. To a written `.nl`, discopt and Pyomo are at PARITY — the vectorised win is internal only (2026-09-10)

§41 reported the vectorised path at 1.65 µs/row against 59.5 for the per-element
idiom, and compared that to Pyomo's 6.20 and oximo's 0.66. **That comparison was
invalid**: discopt's figure is *build + arena + AD tape* (solve-ready), while the
Pyomo and oximo figures are *construction only*. Measured to the same finish
line — a written `.nl` file, which is what actually feeds an external solver —
40 × 500 = 20 000 rows, files verified identical in size and row count:

| arm | µs/row | vs Pyomo |
|---|---:|---:|
| discopt per-element | 19.89 | 0.88× |
| discopt vectorised | 17.69 | 0.99× |
| Pyomo 6.10.1 | 17.58 | 1.00× |

**Parity, not 36×.** `.nl` writing costs ~17.6 µs/row for both tools and swamps
every upstream difference.

### Why this is structural, not a missing optimisation

`.nl` is a **row-oriented** format: every scalar row must be materialised and
serialised. Writing one therefore *forces* exactly the fan-out that vectorisation
exists to avoid — `scalarize` is 33% of the write profile. The vectorised
advantage cannot survive the file boundary, by construction.

So the win splits cleanly, and the two halves must never be quoted as one:

* **discopt's own solver** (build → arena → tape): vectorised is 36× the
  per-element idiom, 1.65 µs/row and 17.5 B/row. Pyomo has no comparable path;
  this is the vertical-integration advantage and it is real.
* **External solvers via `.nl`**: ~17.6 µs/row for everyone. discopt is at
  parity with Pyomo and the modelling layer is not the bottleneck.

### Consequence for the roadmap

Vectorising the NN and GDP emitters (§41) still pays — on the internal solve path
and on memory — but it will **not** make external-solver export faster than
Pyomo. If "notably faster than Pyomo" is meant to include feeding SCIP / BARON /
IPOPT, the target is the **`.nl` writer**: 0.95 MB in 0.35 s is 2.7 MB/s, with
33% in `scalarize`, 17% in `_collect_linear` and 12% in bare `isinstance`. That
is a separate project from the modelling layer, and Pyomo pays similar costs, so
it is a fair fight rather than a free win.

### The oximo baseline is unverified

**oximo is not installed in this environment and has not been measured in any of
this work.** Every oximo figure quoted in §31, §40 and §41 (0.66 µs/row,
~205 B/row) is inherited from an earlier measurement, on a model not described
here, and is *construction only* — so comparing it against discopt's solve-ready
numbers, as §41 did, compares different amounts of work. Treat the oximo column
as unverified until it is installed and benchmarked to a common finish line.

## 43. oximo measured at last: the modelling layer already beats it; the `.nl` WRITER is 18.8× behind (2026-09-10)

§42 recorded that oximo had never been measured in this work and that its quoted
figures were inherited. It is now installed (`oximo = "0.6.0"` from crates.io —
it is a **Rust** library, not a Python package, which is why `pip install oximo`
finds nothing) and benchmarked on the identical model: 40 × 500 = 20 000 rows of
`exp(x_i) + y_i <= b_i` over 1 000 variables, timed to a written `.nl`.

| tool | construct | write `.nl` | total | µs/row | vs oximo |
|---|---:|---:|---:|---:|---:|
| **oximo 0.6.0 (Rust)** | 0.26 | 0.86 | 0.0224 s | **1.12** | 1.0× |
| discopt vectorised | **0.03** | 16.17 | 0.3242 s | 16.21 | 14.5× |
| discopt per-element | 3.54 | 15.23 | 0.3755 s | 18.78 | 16.8× |
| Pyomo 6.10.1 | — | — | 0.352 s | 17.58 | 15.7× |

(µs/row for the construct and write columns; row counts verified from each
file's own `.nl` header, and the emitted files are 0.82–0.9 MB across all tools.)

### Two corrections

**§42's "the ~17.6 µs/row `.nl` cost is structural, both tools pay it" is
withdrawn.** It was inferred from discopt and Pyomo agreeing, without a third
data point. oximo writes the same file in **0.86 µs/row**. The cost is not
inherent to a row-oriented format — it is Python. discopt's writer is **18.8×**
oximo's and accounts for **99.8%** of discopt's total.

**The modelling layer is no longer the problem, and is already ahead of oximo.**
Vectorised construction is **0.03 µs/row against oximo's 0.26** — 8.7× faster,
because an array body makes construction O(families) while oximo still builds
per-row. Every construction change in §38–§40 (19.12 → 3.85 µs/row) optimised a
term worth 3.54 of 18.78 on the per-element path and 0.03 of 16.21 on the
vectorised one.

### The lever

**Write `.nl` from the Rust arena.** `crates/discopt-core/src/nl_parser.rs`
already *reads* `.nl` in Rust; the writer is the symmetric operation and does not
exist — `export/nl.py` builds the whole file in Python, and its profile is 33%
`scalarize`, 17% `_collect_linear`, 12% bare `isinstance`. Closing most of the
18.8× would put discopt at roughly 1–2 µs/row end to end: **~10× faster than
Pyomo and within ~1.5–2× of oximo**, from one bounded component.

This supersedes §41's roadmap ordering. Vectorising the NN and GDP emitters and
making the vectorised idiom the default still pay — on discopt's own solve path
(1.65 µs/row to tape-ready) and on memory — but they move the 0.03, not the
16.17, and must not be sold as the route to external-solver performance.

## 44. Decision: the `.nl` writer goes in discopt-core over `ModelRepr` (2026-09-10)

§43 identified the `.nl` writer as the whole remaining gap (16.17 of discopt's
16.21 µs/row; 18.8× oximo's). Three substrates were considered. Recorded here
because two of them are attractive and wrong, and the reasons are not obvious
from the outside.

### Rejected: reuse a writer from pounce

`jkitchin/pounce` has **no `.nl` writer**. It has a `.nl` *reader*
(`pounce-nl/src/nl_reader.rs`) and a `.sol` *writer*
(`pounce-nl/src/sol_writer.rs`) — and `pounce-cli` re-exports the latter as
`pounce_nl::sol_writer as nl_writer`, "under its historical name to keep
`nl_writer::…` call sites resolving". **The module you reach as `nl_writer`
writes `.sol`, the solution file, not `.nl`, the model.** Every `"g3 1 1 0"` in
that repo is a test fixture feeding the reader; `render_expression` renders
human-readable algebra for diagnostics, not postfix opcodes. Expect to
rediscover this; the alias is convincing.

### Rejected: build the writer over pounce's `NlProblem`

`NlProblem` is a complete NLP model (bodies, linear parts, bounds, x0, suffixes,
names) and discopt already constructs one on every solve via `build_nl_problem`,
so this looks nearly free. It is not:

* **No integrality.** No `var_type`, no integer flag anywhere, and `NlCounts`
  carries only the nonlinearity census (`nlc/nlo/nlvc/nlvo/nlvb`) — not the
  integer-block counts (`nbv/niv/nlvbi/nlvci/nlvoi`). Correct for a solver that
  cannot branch; fatal for export, because a MINLP written through it becomes a
  **silent continuous relaxation of the user's model**.
* **No linear/nonlinear split on the in-memory path.** `NlProblemParts` is all
  `Expr` trees by design, so `.nl`'s `J`/`G` segments and header census would
  have to be re-derived, and its own docs note a genuinely linear row built that
  way reports `NonLinear`.

### Rejected (as stated): delete discopt's reader, use pounce's

pounce's reader *is* more sophisticated where an NLP solver needs it — CSE /
`V`-segments (150 mentions vs 6), suffixes (75 vs 5), imported/external
functions (35 vs **0**, so discopt likely cannot read IDAES-style `.nl` with
compiled C functions at all). But it has no integrality and **hard-errors on
complementarity** (`5 => "complementarity (kind 5) bounds are not supported"`),
while discopt's parser handles both (positional `nlvbi/nlvci/nlvoi` block logic;
`parse_nl_with_complementarity`, #658). A wholesale swap makes every MINLPLib
instance read back as a relaxation, silently. The consolidation instinct is
sound — two `.nl` readers in one ecosystem is a real smell — but the price is
wrong. Prefer porting pounce's CSE/suffix/external-function handling *into*
discopt's reader; that gap is worth closing on its own merits.

### Decision

**The writer goes in `discopt-core`, over `ModelRepr`.** That structure is
already a strict superset of `NlProblem` for export: `VarInfo` carries
`var_type` (the integrality `NlProblem` lacks), `name`, `offset`, `size`,
`shape`, `lb`, `ub`; `ConstraintRepr` carries body / sense / rhs / name; the
arena retains full structure so the linear/nonlinear split is derivable
(`is_constraint_linear`, `constraint_quadratic_form` already exist); and
`ComplementarityRepr` is alongside. No new type, no new dependency, and the job
is the exact inverse of `nl_parser.rs`, sharing its opcode table.

Every format decision is already encoded in `export/nl.py` — canonical
nonlinear-vars-first reordering, the header census, the linear/nonlinear split,
the `J`/`G`/`r`/`b`/`k` segments — so this is a port against a known-good
reference (~1 200–1 800 lines of Rust against 1 484 of Python), with the Python
writer retained as the fallback for what the arena cannot hold (`dm.custom`).

### Build the array fan-out first

`ConstraintRepr.body` may be an array-valued node (matmul, axis sum), so the
Rust writer must fan out to scalar rows — which is exactly the fan-out
`tape_program` refuses today, and the tape is 97% of the vectorised pipeline
(§41). **One piece of Rust work unblocks both**, so it is the first task, not a
detail of the second.

Expected: write 16.17 → ~1 µs/row, total 16.21 → ~1–2 — **~10× Pyomo and within
~1.5–2× of oximo**, from one bounded component.

## 45. The Rust array fan-out is right for the writer and WRONG for the tape (2026-09-10)

§44 said the array fan-out was "one piece of Rust work unblocking both" the `.nl`
writer and the AD tape, and made it the first task on that basis. **The tape half
is falsified.** The fan-out is built, verified and kept — for the writer.

`discopt_core::expand` turns an array-valued `ConstraintRepr` into N scalar rows
in Rust: shape inference over the arena, then a flat instruction program in the
same opcode encoding `tape_program` uses, plus one root per row and the
per-constraint row counts a caller needs to attribute duals. It is **bit-identical
to the Python DAG walk** — objective, gradient, every constraint value and the
full Jacobian, 128 comparisons over 8 model shapes (elementwise, matmul, both
axis sums, `(n,1)`-against-`(n,m)` broadcasting, `norm2`/`prod` reductions,
row and column slices, a 6 000-term chain), all `0.000e+00`, with row ORDER
compared element-wise so a right-values/wrong-order fan-out could not pass.

### Measured on the tape: 1.77× SLOWER

| arm | µs/row | |
|---|---:|---|
| Python DAG walk (`_nl_expr_compiler`) | 4.60 | 1.00× |
| Rust expansion + Python lowering | 8.13 | **0.57×** |

40 × 500 = 20 000 rows, 7 reps after warm-up, sd 0.006/0.022.

The profiles say why, and it is not the Rust:

* **Python-walk arm**: `_lower_uncached` is called **242 times for 20 000 rows** —
  once per *array node*, not per row — and `np.frompyfunc` creates the 40 500
  per-element POUNCE nodes in C (0.008 s). The Python-level lowering is ~0.025 s
  of a 0.092 s build; `build_nl_problem` (C) is the other 0.067.
* **Rust-expand arm**: the expanded program is ~100 000 scalar instructions and
  the consumer must touch every one **from Python** — `lower` 0.062 s plus
  `_chain_leaves` 0.085 s, on top of the same 0.061 s `build_nl_problem`.

**The existing path already does the fan-out — at numpy's C level.** Expanding in
Rust replaces a C loop with a Python one. The bottleneck was never the fan-out;
it was constructing N POUNCE nodes, and `frompyfunc` already does that as well as
anything can from Python.

A precheck to skip provably-pointless chain walks was tried and reverted: it does
not fire on these shapes (a row roots at `SUB(ADD(..), const)`, whose left
operand *is* additive) and showed no measured benefit.

### Why it is still the right substrate for the writer

The writer's consumer is **Rust**. `ModelRepr → expand → .nl text` never crosses
into Python, so the per-instruction cost that sinks the tape route does not
arise — and the writer genuinely needs the fan-out, because `.nl` is row-oriented
and `scalarize` is 33% of the current Python writer's profile.

So `expand.rs` and `PyModelRepr.tape_program_expanded()` stay, and
`_arena_tape.try_build_expanded_tape` stays as their **verification harness** —
explicitly documented as not a production path, since correctness of the Rust
fan-out has to be provable from Python before the writer is built on it.

### Correction to §44's ordering

The fan-out is a prerequisite of the writer, not a shared win. Sequence the work
as: fan-out (done) → `ModelRepr → .nl` in Rust → measure against the 16.17 µs/row
the Python writer costs. The tape keeps the Python array-at-a-time path, which is
already near its floor.

## 46. The Rust `.nl` writer lands: 10.5× Pyomo, 1.57× oximo (2026-09-10)

§44 decided the writer goes in `discopt-core` over `ModelRepr`; §45 built the
array fan-out it needs. This is the writer, and it closes the gap §43 opened.

Measured in ONE run on ONE machine, same 40 × 500 = 20 000-row model, every arm
timed from an empty model to a written `.nl` on disk, row counts verified from
each file's own header:

| tool | µs/row | vs discopt |
|---|---:|---:|
| oximo 0.6.0 (Rust) | 1.06 | 0.64× |
| **discopt, Rust writer** | **1.66** | 1.00× |
| discopt, Python writer | 16.21 | 9.8× |
| Pyomo 6.10.1 | 17.42 | 10.5× |

**10.5× faster than Pyomo and 1.57× oximo** — inside the 2–5×-of-oximo target,
and past the "notably faster than Pyomo" one. The writer alone went 16.05 → 1.72
µs/row (9.33×) on the vectorised shape; on a per-element model it is only 1.64×,
because `model_to_repr` then has 200 000 Python DAG nodes to convert, which is
one more reason the vectorised idiom is the one to teach (§41).

### Byte-identity as the correctness bar

The writer is a *replacement*, so it is diffed **byte-for-byte** against the
Python one rather than checked for "solves to the same answer". That is the
strongest available check and the cheapest to act on — a divergence localises
itself in the diff, where a round-trip test reports the same optimum while hiding
a wrong header census that only some solvers read.

**All 66 MINLPLib instances** in `python/tests/data/minlplib_nl` are byte-identical
after `from_nl` → re-export, plus hand-written shapes covering MINLP integrality,
matmul, vectorised bodies, equalities and free/fixed bounds. The differential is
the test suite (`test_nl_writer_rust.py`, 76 cases), forcing the Python writer
with `DISCOPT_RUST_NL=0` so it keeps working as a differential even if the Rust
path later becomes unconditional.

### Three defects the byte-diff caught that a round-trip would not have

* **The objective's constant was dropped.** A constraint carries its split-out
  constant in the `r`-section bound; an objective has no bound to carry it, so it
  must go back into the body (`_attach_const`). The first draft split it out and
  never re-emitted it — `nvs06`'s `(0.1 * …) + 1.2` exported as though the
  `+ 1.2` were absent, and an objective that is *only* a constant lost its body
  and its nonlinear-objective count. Silent; invisible to status or row counts.
* **The `r` section was written per CONSTRAINT, not per ROW.** An array body is
  one `ConstraintRepr` and many rows, so the section was truncated to the
  constraint count.
* **Synthesised sums were emitted as the n-ary opcode 54 where Python folds with
  `+` (opcode 0).** `export/_arrays.py` builds a matmul row, an axis reduction
  and the squares inside `norm2` with `sum_terms`, a `+` fold; only a `SumOver`
  the *user* wrote is emitted n-ary — and one that fans out is rebuilt as a fold
  too. The 66-instance corpus missed this entirely, because there those sums land
  in linear parts that never reach an expression body; it took a `norm2` body to
  expose it.

And one the *existing* suite caught, which byte-identity alone would not have:
`test_matrix_norm_is_refused_loudly`. The Rust expansion applied its `norm2`
reduction rule at any rank, so a 2-D norm expanded **entrywise** — the Frobenius
norm, where the modelling layer means the induced/spectral one. It produced a
valid file with one row and the wrong mathematics: the same silent substitution
the Python `_scalarize` had earlier the same day (§41), faithfully reproduced in
Rust. Both writers now refuse.

### What it refuses, and why

**Builder-resident rows.** They sit ahead of the expression rows in the arena and
after them in `model._constraints`, so the two writers would emit the same model
with its rows **permuted**. Row order is how a solver's `.sol` duals map back to
constraints, so the Rust path refuses and the Python writer handles them.
`dm.custom` likewise falls through to the Python writer's existing loud refusal.

> **Superseded (#1562, 2026-10-02).** `.nl` row order is no longer the model's
> order. The format requires the nonlinear rows first (header `nlc` names rows
> `C0 .. C{nlc-1}`), so both writers now write `[nonlinear | linear]`, stable
> within each group. Duals map back through `discopt.export.nl_row_order(model)`,
> not by position. That map comes from the writer that actually ran.



### Standing against the original goal

Construction was never the problem — discopt's vectorised construction is
0.03 µs/row against oximo's 0.26 (§43). The whole gap was one Python component,
and it is now Rust. What remains between discopt and oximo is 0.6 µs/row spread
across `model_to_repr` and the writer, with no single hotspot identified.

## 47. The `.nl` writer's 10.5× is a VECTORISED-model number; per-element is ~1.3× (2026-09-10)

§46 reported 10.5× Pyomo from one synthetic panel (20 000 rows of
`exp(x)+y <= b`). Two follow-up measurements say that number does not generalise
the way a reader would assume, so both are recorded before it gets quoted.

### On real instances the win is 1.35×, not 10.5×

Re-exporting all 66 in-repo MINLPLib instances with each writer, best of 3 each:

| stat | speedup | Python µs/row | Rust µs/row |
|---|---:|---:|---:|
| min | 0.95× | 18.7 | 15.4 |
| median | 1.35× | 51.0 | 42.6 |
| mean | 1.37× | 89.6 | 63.8 |
| max | 2.27× | 623.1 | 455.7 |

One instance (`st_miqp5`, 13 rows) is marginally **slower**. These average ~56
rows, and instances read through `from_nl` are per-element by construction — one
`Constraint` per row.

### The curve: it is the idiom, and then the size

Same model shape at every size, both idioms:

| rows | vec Python | vec Rust | | elem Python | elem Rust | |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 34.94 | 9.07 | 3.85× | 26.22 | 29.98 | **0.87×** |
| 100 | 18.13 | 3.74 | 4.85× | 16.17 | 13.17 | 1.23× |
| 1 000 | 14.73 | 1.99 | 7.38× | 13.58 | 11.87 | 1.14× |
| 5 000 | 13.89 | 1.70 | 8.18× | 13.56 | 12.54 | 1.08× |
| 20 000 | 15.39 | 1.58 | 9.73× | 14.32 | 10.52 | 1.36× |
| 100 000 | 16.97 | 1.73 | 9.79× | 15.04 | 11.32 | 1.33× |

(µs/row; Python writer forced with `DISCOPT_RUST_NL=0`.)

**Vectorised: ~10×, stable from 1 000 to 100 000 rows, at 1.6–1.7 µs/row.**
**Per-element: ~1.3× at best, and a small loss on tiny models** — 0.87× at 10
rows, which is 38 µs absolute and not worth a size heuristic to avoid, but it is
a regression and should not be discovered by surprise.

The per-element ceiling is `model_to_repr`: converting 200 000 Python DAG nodes
to the arena costs about what the Rust writer saves. Which is the same finding
as §41 from the other side — the cost is one Python object per node, and no
downstream component can undo it.

### Consequence

The writer **widens** the gap between the two idioms rather than closing it:
vectorised + Rust is 1.58 µs/row where per-element + Rust is 10.52. Making the
vectorised form the default idiom is now worth ~6.7× on export alone, on top of
the 36× it was already worth on discopt's own solve path (§41). That work — the
NN and GDP emitters, the docs, a vectorised arm in the construction benchmark —
is the highest-value item remaining, and it is a modelling-layer job, not a
performance one.

**Quote §46's 10.5× as a vectorised-model figure or not at all.**

## 48. The cross-tool panel: the action is the IDIOM, not the tool (2026-09-10)

§43 measured oximo on one shape; §46/§47 measured the Rust writer on one shape
and on the in-repo MINLPLib corpus. Both left the same question open: is
"vectorised discopt is oximo-class" a property of that one synthetic model? This
section answers it on a fuller panel — **4 model families × 3 sizes × 4 arms**,
every arm timed from an empty model to `.nl` text.

### Harness

- `discopt_benchmarks/scripts/issue1215_cross_tool_panel.py` — discopt in both
  idioms plus Pyomo, streaming a TSV point-per-line.
- `discopt_benchmarks/scripts/oximo_arm/main.rs` — the oximo arm. oximo is a
  **Rust** crate (`oximo-rs/oximo` on crates.io; `pip install oximo` finds an
  unrelated package), so it is built in a scratch crate and merged via
  `--oximo <tsv>`; `scripts/oximo_arm/README.md` has the four commands.

Families: `linear` (`x + 2y + 3z <= b`), `sep_nl` (`exp(x) + y <= b`),
`coupled_nl` (`x*y + log(x+1) <= b`), `minlp` (`x*y + z <= b`, `z` binary).
Sizes 1 000 / 10 000 / 100 000 rows, median of 3, `gc.collect()` between reps.

**The model-identity gate (§6).** Every arm reads the row and variable counts
back out of the header of the `.nl` it just wrote, and the combiner refuses to
report a ratio unless every arm that measured a cell agrees with every other on
both. Without it an arm looks fast by building a smaller model. The gate prints
its comparison count (36 on this panel) and raises — verified by perturbing one
arm's variable count by 1 and watching it refuse.

### Result — total µs/row, model to `.nl` text, 100 000 rows

| family | oximo | discopt vec | discopt elem | pyomo |
|---|---:|---:|---:|---:|
| linear | 3.97 | **3.63** | 40.28 | 38.99 |
| sep_nl | 2.97 | **3.05** | 25.29 | 35.51 |
| coupled_nl | 3.47 | **4.42** | 36.99 | 48.14 |
| minlp | 4.11 | **4.24** | 29.13 | 46.92 |

Ratio to oximo at 100 000 rows:

| family | discopt vec | discopt elem | pyomo |
|---|---:|---:|---:|
| linear | 0.91× | 10.14× | 9.82× |
| sep_nl | 1.03× | 8.53× | 11.97× |
| coupled_nl | 1.27× | 10.65× | 13.86× |
| minlp | 1.03× | 7.09× | 11.43× |

Load 0.05 at start; the Rust and Python arms ran back to back on an otherwise
idle box.

**Reproduction.** The committed harness was re-run end to end (Python arms
re-measured, the same oximo TSV merged), also at load 0.05. Every cell moved by
less than the spread the two runs put on one arm, and no conclusion changed:
vectorised discopt 0.88-1.15x oximo (vs 0.91-1.27x), per-element discopt
7.3-10.4x (vs 7.1-10.7x), Pyomo 9.7-13.8x (vs 9.8-13.9x). The largest single
move was Pyomo's `minlp` cell, 46.92 -> 52.07 µs/row (11%), which is the size of
the noise floor on this box and the reason the ranges above are quoted to two
significant figures and not three.

### What it says

1. **Vectorised discopt is at oximo parity at scale** — 0.91–1.27×, and
   *faster* than oximo on `linear`. This is not a property of the one shape in
   §46: it holds across a linear family, two nonlinear families with different
   operator mixes, and a mixed-integer family. The original goal ("memory
   comparable to oximo, 2–5× slower, notably faster than Pyomo") is met and
   beaten on the time axis.
2. **Per-element discopt is within noise of Pyomo** — 7.1–10.7× off oximo where
   Pyomo is 9.8–13.9×. Slightly ahead, never by an order of magnitude.
3. **The swing between discopt's own two idioms is 6.9–11.1×, larger than the
   whole discopt-to-Pyomo gap.** A user's choice of idiom dominates their choice
   of tool. That is the headline.
4. The gap **widens with size**: at 1 000 rows vectorised discopt is 4.84 µs/row
   against Pyomo's 25.19 (5.2×); at 100 000 it is 3.63 against 38.99 (10.7×).
   Vectorised discopt is the only arm that is flat — it *improves* from 1 000 to
   10 000 rows as fixed overhead amortises, then holds. Every other arm's µs/row
   grows from 1 000 to 100 000 rows: per-element discopt +9…29%, Pyomo +40…55%,
   and oximo +45…71% (from the smallest base, so still fastest in absolute
   terms). Quote a per-row figure with its size attached.

### Correction to a figure quoted earlier in this session

The vectorised-vs-Pyomo speedup was stated once as "9.8–13.9×". Those are the
**Pyomo-to-oximo** ratios, not vectorised-discopt-to-Pyomo. The correct range at
100 000 rows is **10.7–11.6×** (38.99/3.63, 35.51/3.05, 48.14/4.42, 46.92/4.24).
The conclusion is unchanged; the number was misattributed and is corrected here
per the §11 rule.

### Consequence

This is the third independent measurement (§41 solve path, §47 export, §48
cross-tool) pointing at the same work item, and none of them is a solver change:
**make the vectorised form the idiom discopt actually emits and documents.** The
NN and GDP emitters still emit one `Constraint` per row, which puts every model
built through them on the slow side of a 7–11× cliff. Nothing further is owed to
the writer.

## 49. oximo is NOT vectorised — it makes the element cheap (2026-09-10)

§48 left an obvious reading open: vectorised discopt matches oximo, so perhaps
oximo is vectorised too and the two are doing the same thing. It is not, and
they are not. Read from the 0.6.0 sources in the cargo registry, and measured
with two probes rather than inferred.

### It is a per-element loop

`constraint!(m, c[i in 0..n], <rel>)` expands (oximo-macros
`constraint.rs::register_family`) to
`__add_constraints_over(name, &set, |i| <rel>)`, whose body (oximo-core
`model.rs:574`) is:

```rust
for key in set {
    let c = rule(K::from_index_key(&key));
    self.__add_constraint(format_index_name(name_prefix, &key), c);
}
```

One closure call, one `Constraint { name, lhs: ExprId, lower, upper, active }`
per row. There is no array-valued constraint body anywhere in the API.

### What makes the element cheap

`scripts/oximo_arm/node_density.rs`, arena read at each stage:

```
declaring 3x1000 variables: arena 0 -> 3000
+1 linear row  (x + 2y + 3z <= c): +6 nodes
+1 linear row  (x + y <= c):       +1 nodes
+1 nonlinear   (exp(x) + y <= c):  +2 nodes
+1 coupled     (x*y + log(x+1)):   +5 nodes
+1 row summing 100 terms:          +1 nodes

final node of the linear row:
  Linear { coeffs: [(VarId(0), 1.0), (VarId(1000), 2.0), (VarId(2000), 3.0)],
           constant: 0.0 }
its bounds: [-inf, 10]
```

Four mechanisms, in descending order of what they buy:

1. **Linear fusion in the operator overloads.** `ExprNode::Linear { coeffs:
   Vec<(VarId, f64)>, constant: f64 }` is built by `+`/`*` themselves
   (oximo-expr `linear.rs::add_into`/`mul_into`), not recovered later by an
   extraction pass. `x + y` is **one** node, and `sum!(x[i] for i in 0..100)` is
   **one** node holding 100 coefficients — not a 100-deep `Add` chain. A linear
   row therefore costs its writer and its backends no DAG walk at all.
2. **Handles, not objects.** `Expr<'a>` is `{ id: u32, arena: &RefCell<ExprArena> }`
   — 16 bytes, `Copy`, on the stack. Nodes live in one flat `Vec<ExprNode>`.
   Declaring a variable pushes one `Var` node; *using* `x[i]` pushes nothing.
   No allocation per node (bar the `Linear` coefficient vector), no refcount,
   no GC.
3. **Canonicalisation at build time.** The RHS is folded into the row's bounds
   as `[lower, upper]` f64s during `__add_constraint`, so nothing downstream
   re-derives a sense or a constant.
4. Small-size optimisations throughout: `SmolStr` names, `SmallVec<[ExprId; 4]>`
   children, `FxHashMap` for the coefficient accumulator.

### The same measurement for discopt

`scripts/issue1215_node_density.py`, same row shape, 1 000 rows:

| idiom | rows | Python `Expression` objs | /row | arena nodes | /row |
|---|---:|---:|---:|---:|---:|
| per-element | 1000 | 8009 | 8.01 | 8013 | 8.01 |
| vectorised | 1 | 11 | **0.01** | 12 | **0.01** |

oximo's comparable figure is 6 arena nodes per row and **zero** heap objects.

### The conclusion

The two arms reach the same µs/row by opposite routes:

- **oximo**: pay per element, but make the element nearly free — 6 flat enum
  pushes, no heap object, linear structure fused on the way in.
- **discopt vectorised**: do not have a per-element cost. One array-valued DAG
  for the whole family; the per-row work happens once, in Rust, at write time.

The construct/write split from §48's data at 100 000 rows says the same thing:

| arm | construct µs/row | write µs/row |
|---|---:|---:|
| oximo (`linear`) | 2.13 | 1.85 |
| discopt vectorised (`linear`) | **0.01** | 3.62 |
| discopt per-element (`linear`) | 13.43 | 26.85 |
| Pyomo (`linear`) | 15.38 | 23.61 |

discopt's vectorised construction is not "fast", it is *absent*; everything it
spends is the writer expanding arrays into scalar rows. oximo splits its time
roughly evenly between the two.

### What is adoptable, and what is not

**Adoptable: eager linear fusion.** discopt recovers linear structure at write
time (`_collect_linear`, mirrored in `nl_writer.rs::split`) by walking the DAG.
Fusing in the operator overloads instead would make a linear row one node rather
than eight, which is the single largest lever available to the *per-element*
path — the path the NN and GDP emitters put every user on today.

**Not adoptable: the rest.** Mechanisms 2-4 are Rust-vs-Python facts. Eight
Python `Expression` objects per row cost ~30-40 µs/row no matter what runs
downstream (§41, §47), and no amount of Rust behind them changes that.

So this does not displace §48's conclusion, it sharpens it: the per-element path
has one real optimisation left (fusion), and the vectorised path already has the
answer.

## 50. Memory, measured against oximo at last: vectorised discopt is 40–60× leaner (2026-09-10)

The #1215 goal had two halves — "memory comparable to oximo, 2–5× slower". §48
settled the time half and left the memory half **with no evidence at all**: §42
retracted the inherited "oximo ~205 B/row" figure as unverified, and nothing
replaced it. The panel timed only. This closes that.

### Method

`issue1215_cross_tool_panel.py --memory` and `oximo_arm/main.rs --memory`, the
same four families and three sizes as §48. Both arms:

- run **one fresh process per point** — an allocator pools what a previous model
  freed, so a second measurement in the same process reads low;
- warm up on a tiny model of the same shape and discard it, so the first build's
  imports and allocator reservations land in the baseline, not in the model;
- read `VmRSS` from `/proc/self/status` before and after construction, **with the
  model held alive** across the second reading;
- then write the `.nl` and take the row/variable counts from its header, so the
  same model-identity gate as §48 applies (36 comparisons, verified firing).

RSS rather than `tracemalloc` is what makes the arms comparable: it counts the
Rust arena behind discopt's PyO3 handles and oximo's `Vec<ExprNode>` alike, which
no Python-level counter would. It also counts allocator slack, so read a
difference under ~10% as noise.

### Result — retained B/row at 100 000 rows

| family | oximo | discopt vec | discopt elem | pyomo |
|---|---:|---:|---:|---:|
| linear | 1072 | **17** | 1301 | 1311 |
| sep_nl | 615 | **17** | 942 | 984 |
| coupled_nl | 684 | **17** | 1135 | 1225 |
| minlp | 853 | **17** | 1108 | 1150 |

Ratio to oximo:

| family | discopt vec | discopt elem | pyomo |
|---|---:|---:|---:|
| linear | 0.02× | 1.21× | 1.22× |
| sep_nl | 0.03× | 1.53× | 1.60× |
| coupled_nl | 0.02× | 1.66× | 1.79× |
| minlp | 0.02× | 1.30× | 1.35× |

Load 0.24. At 1 000 rows the vectorised arm's model is smaller than a single
1 kB `VmRSS` reading, so its cells there print `0`; the report prints the
resolution floor under any table containing one, because "0" would otherwise
read as *free* rather than *unmeasurable*.

### What it says

1. **The goal is beaten, not merely met.** "Memory comparable to oximo" was the
   target; vectorised discopt is **0.02–0.03×** — 40 to 60 times leaner. It
   retains barely more than the numpy data the user handed it, because there is
   no per-row object to retain: §49 measured 11 Python `Expression` objects and
   12 arena nodes for a whole 1 000-row family. The raw figure is 1.658–1.663 MB
   at 100 000 rows — **the same to within one page across all four families**,
   which is the tell: what is retained is the caller's own RHS array (a 100 000
   -element `np.arange(n) % k`, ~0.8 MB, plus its intermediate), not anything
   proportional to the model's structure. Hand it a scalar bound instead and
   there is almost nothing left to measure.
2. **Per-element discopt is 1.21–1.66× oximo**, and Pyomo 1.22–1.79×. On this
   axis too the two per-element arms are near each other and both somewhat
   heavier than oximo — the same ordering §48 found on time, with a much smaller
   spread.
3. **Memory separates the idioms harder than time does.** The time gap between
   discopt's two idioms is 6.9–11.1× (§48); the memory gap is **55–77×**. A
   per-row Python object costs ~1 kB retained and ~30 µs to build; dropping it
   saves proportionally far more memory than wall.
4. oximo is not especially lean in absolute terms — 615–1072 B/row for a flat
   `Vec<ExprNode>` plus a `Constraint` and a `SmolStr` name per row. Being
   per-element has a floor, and it is a kilobyte-scale floor in Rust too.

### Status of the original goal

| criterion | target | measured (vectorised) |
|---|---|---|
| memory vs oximo | comparable | **0.02–0.03×** (§50) |
| time vs oximo | 2–5× slower | **0.91–1.27×** (§48) |
| time vs Pyomo | notably faster | **10.7–11.6×** (§48) |

All three are met on the vectorised path. What remains is not a performance
problem but a routing one: the emitters, the defaults and the docs still put
users on the per-element path (§48's consequence, unchanged).

## 51. Retraction: the GDP emitter was already idiom-preserving — and checking it found a false optimum (2026-09-10)

§48's consequence named "the NN and GDP emitters still emit one `Constraint` per
row" as the remaining work. Half of that is wrong and is retracted here per the
§11 rule.

### The GDP half is retracted

`_relax/gdp_reformulate.py` does **not** loop over rows. Its loops run over
*disjuncts* and over *input constraint objects*: `_reformulate_indicator_constraint`
takes one `Constraint` and returns one (or two, for `==`), transforming whatever
body it was handed. Give it an array-valued body and it returns an array-valued
body. Measured, 8-row disjunct constraints:

| shape | per-element objects | vectorised objects | rows |
|---|---:|---:|---:|
| `if_then` | 9 | **2** | 9 |
| `either_or` | 18 | **4** | 18 |
| `==` inside a disjunct | 17 | **3** | 17 |

Same rows, a fraction of the objects, across `big-m`, `hull` and `mbigm`. A GDP
model written in the vectorised idiom is already on the fast path. The claim was
made from reading `append` calls in the file without checking what they were
appending — the §"look up an API before calling it" rule applied to reading, not
just to calling.

`test_1215_gdp_idiom_preservation.py` pins it now, including that the vectorised
object count does not grow with the family size.

### Checking it found C-43, a certified false optimum

Verifying "the two idioms produce the same model" is what surfaced it. Comparing
row multisets across the idioms, one cell disagreed — and following that
disagreement down produced this, on the default `hull` path:

    reference (no disjunction): optimal   objective = 20.0
    big-m                     : optimal   objective = 20.0
    hull                      : optimal   objective = 2.0    <-- WRONG
    mbigm                     : optimal   objective = 20.0

`_extract_disjunct_bounds` keys bounds by variable *name*, so they apply to every
component of an array variable — but it reached through an `IndexExpression` to
its `.base`, so a bound on `x[0]` capped all of `x`, and hull's disaggregated
bound rows cut the components nobody constrained. Full write-up and fix in
`docs/dev/correctness-issues.md` **C-43**.

Two things are worth carrying forward from how it hid:

1. **The same pattern was implemented asymmetrically.** The `>=` direction
   required a bare `Variable` and so declined an `IndexExpression` (sound); the
   `<=` direction dug out `.base` (the leak). Half the obvious test cases pass
   either way.
2. **A unit test asserted the defective behaviour** —
   `test_extract_disjunct_bounds_patterns` pinned `{"wv": (0.0, 3.0)}` from
   `wv[0] <= 3`. A test pinning a defect is worse than no test: it turns the fix
   into a regression, and it is why an audit of this function would have
   concluded it was covered.

### What survives of §48's consequence

The NN half stands: `nn/formulations/{full_space,reduced_space,relu_bigm,tree_ensemble}.py`
all emit `m.subject_to(...)` inside a `for` over units, verified by grep. That
remains the work item.

### And a note on cross-idiom comparison as an instrument

Comparing two ways of writing the same model is a cheap, general soundness
probe: it needs no oracle, no reference solver and no known optimum, and it
found a P0 in a path with 645 passing tests. `hull` is the one method where the
idioms legitimately differ — an array body covering the whole variable licenses
a tightening that per-element bodies do not — so the assertion there is row
*count* and *optimum*, not row text. Worth pointing at other layers.

## 52. The bulk API reaches the Rust `.nl` writer — and the refusal was itself the bigger tax (2026-09-10)

`add_linear_constraints` (the bulk matrix API) builds at **0.31 µs/row**, the
fastest construction path in the repo, and `_rust_nl_text` refused it — pairing
the fastest construction with the slowest writer. This lifts the refusal.

### Why it was there, and what was done instead

`model_to_repr` clones the builder's constraints first and appends the expression
rows after, so builder rows **lead the arena**. Every Python writer — `nl.py`,
`lp.py`, `mps.py`, `gams.py` — emits `model._constraints` first and the builder
rows after. Emitting the arena's order would have written the same model with its
rows permuted, and row order is how a solver's `.sol` duals map back to
constraints.

> **Superseded (#1562, 2026-10-02).** The builder reorder below still holds and
> still runs first. Both writers then partition the rows `[nonlinear | linear]`,
> because `.nl` requires it, so `.nl` row `i` is model row
> `discopt.export.nl_row_order(model)[i]` and is generally not model row `i`.
> That map is the dual map now; position is not. The `.lp`, `.mps` and `.gms`
> writers are unchanged.

Two ways to reconcile that, and the choice matters:

- **Change the four Python writers to the arena's order.** Makes writer order
  equal solver order, one invariant everywhere — but silently redefines what
  every `.nl`/`.lp`/`.mps`/`.gms` discopt has already written for a builder model
  means.
- **Reorder inside the Rust writer.** Taken. `ScalarProgram` already carries
  `rows_per_constraint` ("how many rows each source constraint expanded to"), so
  the arena-constraint → scalar-row map needed no new plumbing, and the reorder is
  one `O(rows)` stable partition over data already materialised. The boundary
  (`n_builder_constraints`) travels **on the repr**, set where the builder's
  constraints are cloned, so a caller cannot pass a count that disagrees with the
  rows it describes.

The second is both the smaller change and the safer one; the fragile part of it
(deriving the row map) turned out to already exist and already be checked.

### Result

| | µs/row, 20 000-row bulk model |
|---|---:|
| old `to_nl` (refusal check + Python writer) | 18.72 (sd 1.12) |
| new `to_nl` (Rust writer) | **2.04** (sd 0.12) |
| speedup | **9.2×** |

7 interleaved reps, load 0.59. Byte-identical output on every builder shape
tried — bulk-only, expression-row-first, bulk-first, bulk plus an array-valued
body (fan-out and reorder at once), the `Model.constraint` fast family, and all
three senses — plus the standing 66-instance MINLPLib corpus diff, unchanged.

### The refusal was itself 39% of the cost

This is the part worth carrying forward. The old check was:

```python
if model._builder_linear_constraints():
    return None
```

`_builder_linear_constraints()` **materialises one `Constraint` object per row**
to answer a yes/no question, and it ran inside the timed `to_nl` call. Measured
at 20 000 rows: 7.12 µs/row for the check against 9.4 for the Python writer that
followed it. So a builder model paid ~39% of its export cost on the decision *not
to* use the fast path — the guard cost nearly as much as the work it was
guarding.

A predicate that answers "are there any?" by building all of them is the general
shape of that bug. `has_builder_only_constraint_rows()` already exists in
`export/_common.py` and answers it in O(1) off `model._builder_linear_blocks`;
the refusal simply did not use it.

Grepping for the pattern found **two more** instances, both in `_arena_tape.py`
(`try_build_arena_tape` and `try_build_expanded_tape`), refusing builder models
the same way. Both now use the O(1) predicate. They sit behind
`arena_tape_enabled()` so the cost only landed with that flag on, and the two
predicates are equivalent on every shape tested (no builder, bulk rows, and a
builder objective with no constraint blocks); the one divergence they could have
— a registered block carrying zero rows — makes the O(1) form refuse where the
old one proceeded, which is the safe direction.

### Correction to a figure quoted earlier in this session

The Python-writer cost on this model was first reported as **22.83 µs/row** from
a single un-replicated call. The replicated median is **18.72 (sd 1.12)** for the
same old path, and **9.4** for the Python writer alone once the refusal check is
separated out. The 22.83 figure is retracted per §11; the two numbers that mean
something are 18.72 (what a user's `to_nl` actually cost) and 9.4 (writer versus
writer, which makes the new writer 4.6× rather than 9.2×). Quote whichever the
claim is about, and say which.

### A regression this introduced, and what the byte-diff suite was missing

`test_export_cli_roundtrip.py::TestNLWriterEdgeCases::test_builder_linear_block_skips_zero_coeff_and_empty_row`
passed at `7632fb6` and failed from `129bf02` on — verified by checking out the
parent, rebuilding and running it. The byte-diff suite did not catch it because
**no shape in it had an explicit zero coefficient.**

The Python writer's `_decompose_builder_blocks` drops a builder row's stored
zeros (`if coeff == 0.0: continue`), so such a row emits no `J` entry and, when
the zero was its only entry, an empty row. The arena path faithfully builds a
`Constant(0.0) * Var` node and reports a zero coefficient, so routing builder
rows through the Rust writer started emitting `J1 1` where nothing had been
emitted before.

The asymmetry is real and is now matched rather than regularised: the Python
writer's *expression* path **keeps** a zero coefficient (an explicit `0.0 * x`
survives `_collect_linear`); only the builder decomposition drops them. So the
drop is scoped to builder rows, which `row_source` already identifies.
Regularising it would change bytes discopt has already written.

Three cases were added to the byte-diff suite — a zero beside a nonzero, a row
whose only entry is a zero, and an all-zero block — each verified to fail without
the fix. They build the matrix from explicit `indptr`/`indices`/`data` because
`scipy.sparse.csr_matrix` prunes zeros on construction, and the test asserts
`A.nnz == rows * cols` so a future scipy that prunes anyway cannot turn the case
into a no-op.

Two general points from it. A byte-diff suite is only as good as its shapes, and
"every operator in the IR" (which the 66-instance corpus does cover) is not the
same as "every way a coefficient can arrive". And the fast path inherited a
behaviour it never implemented — the Python decomposition's zero-drop was
invisible from the arena, which has no notion of which entries were stored.

### Still Python-only

`lp.py`, `mps.py` and `gams.py`. GAMS matters beyond speed — it is the only route
to a full-license BARON.

## 53. FALSIFIED: linear fusion cannot rescue the per-element path in Python (2026-09-10)

§49 named eager linear fusion — oximo's `ExprNode::Linear`, built by the `+`/`*`
overloads so a linear row is one node — as "the largest lever left on the
per-element path". Building it, that turned out to be wrong, and this records
the falsification and the code that was reverted.

### Entry experiment: cost is entirely per-term

Per-element linear families, 4 000 rows, bodies of increasing term count:

| terms | nodes/row | construct | write | total µs/row |
|---:|---:|---:|---:|---:|
| 1 | 2.00 | 7.82 | 7.20 | 15.01 |
| 2 | 5.00 | 11.24 | 15.65 | 26.89 |
| 3 | 8.00 | 15.18 | 23.33 | 38.52 |
| 5 | 14.00 | 31.38 | 36.36 | 67.74 |
| 8 | 23.01 | 46.09 | 61.83 | 107.92 |

Fit: `total = 0.22 + 13.42 * terms`. The **fixed per-row cost is essentially
zero** — the `Constraint` object, its name, the append and the row's own writer
work together cost 0.22 µs. Everything is per term. Collapsing an n-term body to
one node predicted 2.97× on a 3-term row, comfortably past the 1.3× kill
criterion. The hypothesis survived entry.

### Correction: what that experiment's control actually measured

The "fused" arm was `add_linear_constraints`, on the assumption that it is
discopt's fused representation. **It is not.**
`ExprArena::add_linear_constraints_csr` builds the same `Constant + Mul +
SumOver` nodes as the operator path — `nnz * 2 + m` of them. It is fast because
it builds them **in Rust with no Python objects**, not because it fuses. So the
measured 3.6–6.1× advantage of that arm is the Python→Rust construction win, and
says nothing about fusion. Quoting it as evidence for fusion would have been
wrong; it is corrected here per §11 before anything was built on it.

### What was built, and what it measured

The narrow version of the idea, which needs no new node type: `Model.constraint`
already has a linear fast path (`_try_fast_linear_family`) that routes an
eligible family into the builder, but it required every row to be affine in **one
variable** — so `x[i] + 2*y[i] + 3*z[i]` was ineligible, which is most
per-element families. Widening it meant:

- `ExprArena::add_linear_constraints_multi_csr` plus its PyO3 binding — bulk rows
  spanning several variable blocks, concatenated per row;
- `_Affine` generalised from one variable to many (`terms: id(var) -> (var,
  {pos: coeff})`), with `.var`/`.coeffs` kept as single-variable views;
- the builder block record made uniformly `([(A, x), ...], sense, b, name)` so
  the three decoders (`export/nl.py`, `export/_common.py`,
  `_num_builder_constraint_rows`) keep one code path rather than two to drift.

It works — the widened path fires, emits 3 CSR blocks for a 3-variable family,
and writes a **byte-identical** `.nl` to the expression path. And it is worth
nothing:

| vars | arm | construct | write | total µs/row | |
|---:|---|---:|---:|---:|---:|
| 1 | fast path | 9.25 | 2.24 | 11.49 | **0.73×** |
| 1 | expression | 8.32 | 7.45 | 15.77 | |
| 3 | fast path | 29.83 | 6.22 | 36.05 | **0.99×** |
| 3 | expression | 15.53 | 20.99 | 36.52 | |

5 interleaved reps, load 0.65. The widening is a **wash**. It moves cost from the
writer (20.99 → 6.22) into construction (15.53 → 29.83) and nets nothing.

### Why, and why it generalises

`m.constraint(idx, rule)` **calls the rule once per index**. The Python
`Expression` objects are built either way; the fast path then walks each body
with `affine_form` and assembles CSR on top. With one variable that walk is over
a 2-node body and the writer saving dominates (0.73×, a real win, which is why
the narrow path shipped). With three, the walk is over an 8-node body and its
cost scales with terms at exactly the rate the writer saving does.

That is the general shape: **any scheme that recovers structure from Python
expression objects has already paid for them.** Fusion in the operator overloads
would move the recovery earlier, not remove it — the `+` overload still runs once
per term, still allocates, still touches the GC. The 0.22 µs fixed row cost above
says there is no per-row overhead left to amortise; the 13.42 µs/term says the
term is the unit of cost, and a Python-level representation cannot make a term
cheaper than an object.

**You cannot make per-element fast in Python. You can only avoid being
per-element** — which is §48's conclusion arriving from a third direction, and
what the array-valued idiom already does at 0.91–1.27× oximo.

### Disposition

Reverted in full — the Rust API, the `_Affine` generalisation, the block-record
change and both decoders. A neutral change is not free: this one added a public
Rust entry point, generalised a core data structure, and changed a record format
consumed by the exporters and the NLP evaluator. That is real risk for a measured
0.99×, and the `DISCOPT_CUT_INHERIT` rule applies unchanged — sound but
neutral-or-harmful does not ship.

**Item 3 of the #1215 list is closed as falsified, not deferred.** True
arena-level fusion (a Rust `ExprNode::Linear`) would still shrink the writer's
walk, but the table above shows the writer is 6.22 µs/row of a 36 µs/row
per-element total once the rows are in the builder — so it cannot pay for a new
IR node touching every consumer in the core. The remaining #1215 work is the
NN emitters and the LP/MPS/GAMS writers.

## 54. Item 4's entry experiment found a bug, not a slow writer: `sum()` over 1000+ variables could not be exported at all (2026-09-10)

The plan for item 4 was to port the LP, MPS and GAMS writers to Rust as the `.nl`
writer was (§52). The entry experiment — just measure what they cost — never got
a number, because all three **crashed**:

```
vectorised model, 5000 rows:
  nl (rust)       2.76 us/row
  lp           FAILED RecursionError: maximum recursion depth exceeded
  mps          FAILED RecursionError: maximum recursion depth exceeded
  gams         FAILED RecursionError: maximum recursion depth exceeded
```

### The defect

`m.minimize(dm.sum(x))` with `x` of shape `(n,)` raises `RecursionError` from
`to_lp`, `to_mps` and `to_gams` for **n ≳ 1000**. Same for `dm.sum(x)` inside a
constraint body. Bisected: 500 works, 1000 fails, against a default recursion
limit of 1000 — so depth ≈ n.

The array scalarizer expands a reduction into a **left-deep `+` fold** of depth
n, and three exporters descended it one Python frame per term:
`_extract_linear_recursive` and `_extract_quad_recursive` in `export/_extract.py`,
and `GamsWriter._expr_to_gams`.

**Reachability: the default path, on about the commonest objective there is.**
`min sum(cost)` over a thousand variables is a small model. And GAMS is the only
route to a full-license BARON — the bundled `/Applications/AMPL/baron` is
demo-limited to 10 variables — so this silently blocked BARON comparison for any
model with a sum objective.

### Why it went unnoticed

`.nl` is unaffected, on **both** writers. The format the solve path and the
benchmark harness use was fine; the three that only matter on the way *out* were
not. Every in-repo LP/MPS/GAMS test is small enough to stay under the limit.

That is a general lesson about which paths get exercised: the corpus runs through
`.nl`, so `.nl` is what 66 instances of byte-diffing and a 1392-test smoke suite
cover. LP, MPS and GAMS had no size-scaling test at all, and the failure mode was
not a wrong answer but an exception — invisible to anything that never called
them at scale.

### Fix

The traversal became iterative; the **fold did not change**. Both `.nl` writers
mirror its exact shape and the emitted bytes depend on it (§46), so flattening
`((a + b) + c)` into `a + b + c` would have silently changed every exported file.
`_flatten_additive` walks the `+`/`-` spine onto a worklist carrying each node's
signed multiplier; the GAMS writer rebuilds its string left to right, reproducing
the same nesting.

Verified byte-identical against the pre-fix code across 18 emissions — 3 sizes ×
{linear, quadratic} objective × {LP, MPS, GAMS}, all of which the old code could
still produce — with the capture asserted free of error strings so the comparison
means something.

### Item 4's actual status

With the crash fixed there is finally a measurement to take, and the Rust port is
still unstarted. Note what §53 says about where the remaining cost is: once rows
are in the builder the writer is 6.22 µs/row of a 36 µs/row per-element total, so
a port of three more writers should be justified on its own measurement rather
than by analogy with `.nl`'s 9.2×.

## 55. The NN emitter is vectorised — and the obvious way to do it silently lost the certificate (2026-09-10)

§48's consequence named the NN emitters as the remaining work: all four emit one
`m.subject_to(...)` per unit inside a `for`, putting every embedded-network model
on the slow side of the idiom cliff. `full_space.py` is done here.

### Result

Four loops become four array-valued bodies: input scaling, the layer affine map,
the activation, output scaling. Interleaved A/B, both arms at load ≈1.05, back to
back:

| architecture | rows | vectorised µs/row | per-element µs/row | |
|---|---:|---:|---:|---:|
| 10-32-32-1 | 139 | 67.8 | 121.6 | 1.79× |
| 20-64-64-1 | 277 | 109.6 | 199.5 | 1.82× |
| 20-128-128-1 | 533 | 191.0 | 347.0 | 1.82× |
| 40-256-256-1 | 1065 | **380.0** | 769.8 | **2.03×** |

**Construction is essentially eliminated** — 0.222 s → 0.001 s on the largest net,
about 222×. The writer is now the entire cost, and it improved 1.48×, so the
end-to-end figure is 1.8–2.0× rather than the ~6.7× §47 projected from export
alone. Quote 1.8–2.0×.

The emitted model is **byte-identical** across 60 emissions — 6 architectures ×
4 activations × scaled/unscaled, in `.nl` and (for linear nets, which is all LP
can represent) LP.

### The obvious formulation was wrong, and the tests caught it

`zhat == W.T @ prev_z + b` is the natural way to write a layer's affine map. It
produces a byte-identical `.nl` — and it **loses the certificate**, because the
solve path reads the arena, not the `.nl`. On the 1×1×1 sigmoid net in
`test_nn_equivalence`, same incumbent to 1e-16:

| formulation | arena nodes | status | B&B nodes |
|---|---:|---|---:|
| per-element `W[0,0] * x[0]` | 22 | optimal | 1 |
| matmul `W.T @ x` | 20 | **feasible** | **121** |
| reduction `dm.sum(W.T * x, axis=1)` | 22 | optimal | 1 |

`MatMulExpression` relaxes more weakly than the equivalent expanded sum. Same
mathematics, weaker bound — exactly the bound-changing effect §5 says must not
ship by accident, and in the wrong direction. The emitter uses the reduction
form, which is equally vectorised, has the same arena node count as the loop, and
certifies identically.

**Byte-identical export is not evidence of solver neutrality.** The `.nl` and the
arena are different lowerings of the same model, and this change was identical in
one and materially worse in the other. Any future emitter change needs a solve
comparison, not just a diff.

The underlying defect is filed separately: a user writing the natural `A @ x`
gets a worse dual bound than one writing `dm.sum(A * x, axis=1)`, with no
indication why. Sidestepping it here does not fix it.

### Two pre-existing scalarizer bugs this surfaced

Both are in `export/_arrays.py`, both reachable only once a body is array-valued,
and both were fixed rather than worked around:

1. **`needs_scalarize` never checked a `Constant`'s shape.** `Variable` and
   `Parameter` are shape-checked; `Constant` fell through to "fine". A body of
   only shape-`(1,)` leaves — `out == prev * y_factor + y_offset` for a
   single-output network with output scaling — therefore skipped expansion
   entirely and failed in `_collect_linear` with "only 0-dimensional arrays can
   be converted to Python scalars". The threshold differs from the others on
   purpose: `scalarize` maps a `(1,)` Variable to a 0-d leaf so nothing sees its
   shape, while a `(1,)` Constant keeps its array and reaches `float()`.
2. **`x[0]` on a shape-`(1,)` variable raised `IndexError`.** The same 0-d
   collapse leaves nothing to index, so `base[0]` failed. Index 0 now selects
   that element; anything else is refused with a message naming the variable.

### One more thing the loops were doing

A family of *n* rows named `c` is written `c_0 … c_{n-1}`, so passing the bare
prefix reproduces the loop's names — except for a **single-row** family, which
the writers emit under the bare family name. Left alone that silently renamed
`pred_affine_2_0` to `pred_affine_2` in LP/MPS/GAMS for every single-output
layer. `_family_name` appends the index in that case. `.nl` carries no row names
and would never have shown it.

### Remaining

`reduced_space.py`, `relu_bigm.py` and `tree_ensemble.py` are unchanged and still
per-element. They should follow the same recipe — reduction form, not matmul;
`_family_name` for single-row families; byte-diff **and** a solve comparison.

## 56. The NN verification harness, and why `reduced_space` was reverted (2026-09-11)

§55 vectorised `full_space`. Continuing to the other three emitters produced one
committed artifact, one confirmation, one revert, and one filed defect.

### The harness: `scripts/issue1215_nn_verify.py`

§55's verification used `.nl` + LP only. That is not enough, and this exists
because the gap showed up immediately on the next emitter. Four arms, each
covering something the others cannot:

| arm | covers | blind to |
|---|---|---|
| NL | the solver-facing format | row **names** — it carries none |
| LP | names | any nonlinear activation — cannot represent one |
| GAMS | names **and** nonlinear bodies | — |
| EVAL | the **arena**'s objective at fixed points | — |

GAMS is the only arm that can show a row-name change on a nonlinear net. EVAL
exists because §55 established that byte-identical export is not evidence of
solver neutrality. One known-weak column is left in deliberately: `maxcon` and
`maxbnd` come back NaN on these models in *both* arms, so only `obj` is the
equivalence check — kept rather than deleted so a reader does not mistake the NaN
for a finding.

Expected refusals are correct behaviour, not failures (LP cannot take a nonlinear
activation; `.nl` refuses `max()`, i.e. RELU in `reduced_space`, as needing DNLP).
The harness reports per-arm identical/differing counts so a refusal appearing on
*both* sides reads as zero coverage rather than as a pass.

### `full_space` confirmed on GAMS too

Re-verified with the fuller harness: **160/160 captures identical across all four
arms**, GAMS included. §55's byte-identity claim holds and was not resting on the
missing arm.

### `reduced_space`: vectorised, then reverted

The change worked and is mathematically sound — the arena objective matches to 12
decimals at every sampled point, and the constraint-object count falls 8 → 3 for
a 3-layer net. It also changed the emitted output in two ways, and it is reverted
because neither is explained:

1. **GAMS row names shift by one.** `pred_layer_0_0 … _4` becomes
   `pred_layer_0_1 … _5`. GAMS expands a family 1-based (its set labels are
   1-based — `pred_input('1')`), and `reduced_space`'s loop wrote 0-based names.
2. **`.nl` sum encoding changes** from `o54 n` (n-ary sum) to nested `o0` binary
   adds, on 30 of 40 NL captures — the same fold-vs-n-ary distinction §46 pinned.

The unexplained part is why `full_space` shows **neither**, with the same
`_family_name` helper and the same `dm.sum(..., axis=1)` construction: its GAMS
rows come out `pred_affine_0_1 … _5` both before *and* after. So family expansion
is not uniformly 1-based, and until that is understood a rename cannot be
distinguished from a bug. Shipping an unexplained output change in a formulation
layer is not worth an unmeasured speedup, so this follows §53's disposition:
reverted, recorded, not deferred as a half-change.

### A defect the harness found

`to_gams()` raises `TypeError: only 0-dimensional arrays can be converted to
Python scalars` for **every single-output `reduced_space` embedding** — 16 of 40
cases, all and only output size 1, on the *unmodified* emitter. The GAMS writer
has its own expression walker and does not go through
`needs_scalarize`/`scalarize`, so §55's two `_arrays.py` fixes did not reach it.

That is the fourth instance of one family in this work: shape-`(1,)` handling is
systematically weak — `needs_scalarize` ignoring a `Constant`'s shape, `x[0]` on a
shape-`(1,)` variable, a single-row family losing its name index, and now the GAMS
walker. Filed separately; the likely fix is routing GAMS bodies through
`_arrays.scalarize_body` as the other three writers do.

### Remaining

`reduced_space` (pending the naming question), `relu_bigm` and `tree_ensemble` are
**not started**. `relu_bigm` additionally needs care its siblings do not: it
creates one binary per mixed unit (`pred_q_0_3`), so vectorising changes variable
names and column order, which is `.sol` mapping. Gather and mask indexing on array
bodies was verified to work and export, so nothing there is structurally blocked.

## 57. Retraction, and the GAMS writer's two naming/shape defects (2026-09-11)

### Retraction: §55's byte-identity claim did not cover GAMS

§55 reported the `full_space` vectorisation as "byte-identical across 60
emissions". §56 then reported it re-verified at "160/160 identical across all
four arms, GAMS included". **The second claim was false and is retracted.**

`full_space.py` was already committed at that point, so the `git stash push` used
to capture the baseline stashed **nothing**, and the comparison was the vectorised
emitter against itself. Captured properly — by writing `65cfb6e~1`'s file content
into the tree, asserting the marker string absent, and re-running:

| arm | identical | differing |
|---|---:|---:|
| NL | 40 | 0 |
| LP | 40 | 0 |
| GAMS | 16 | **24** |
| EVAL | 0 | 40 (object count; objectives identical) |

So §55's original claim — `.nl` and LP byte-identical — **holds**. The GAMS claim
added in §56 does not: the vectorisation *did* change GAMS output. This is the
third time in this work that a comparison silently measured a thing against
itself or against stale data, which is why the harness now truncates up front and
prints byte sizes, and why a baseline must be taken from committed content rather
than from a stash that may be empty.

### Defect 1: GAMS numbered family rows from 1, alone among four writers

`lp.py`, `mps.py` and the Rust builder row naming all name row *k* of a family
`{base}_{k}`. `gams.py` used `{base}_{k + 1}`. Two consequences:

- the same model exported to `.lp` and to `.gms` disagreed on every expanded
  row's name;
- vectorising an emitter — replacing N per-element constraints `c_0 … c_{N-1}`
  with one family `c` — silently shifted every GAMS row name by one, while
  leaving `.nl` and LP byte-identical. Invisible to any check that does not diff
  GAMS, which is exactly how it shipped.

Now 0-based. 163 existing GAMS tests pass unchanged — none asserted the 1-based
form. GAMS's own set labels are 1-based (`x('1')`), which is presumably where the
`+1` came from, but an equation *name* is not a set label.

### Defect 2: `to_gams()` failed on every shape-`(1,)` variable

`_write_variables` treats `shape == (1,)` as scalar and did `float(lb_arr)` on the
length-1 (not 0-d) bound array. `float()` of such an array raises on numpy ≥ 2, so
**`to_gams()` failed outright** for every model carrying a single-element
variable — 16 of 40 cases in the NN harness, all and only output size 1, on the
*unmodified* emitter. `np.ravel(...)[0]` reads the element for both shapes.

This was filed as "the GAMS writer doesn't go through `_arrays.scalarize_body`".
That diagnosis was wrong: `gams.py` *does* use the shared scalarizer for
constraint bodies. The failure was in the variable-bound writer, which the
harness's error text (identical to the `_arrays.py` one) made look like the same
root cause. Both GAMS arms now emit all 40 captures.

That makes **five** instances of one family in this work — shape-`(1,)` handled as
scalar in one place and as an array in another: `needs_scalarize` ignoring a
`Constant`'s shape, `x[0]` on a shape-`(1,)` variable, a single-row family losing
its name index, this bound writer, and the GAMS numbering base. The pattern is
worth a dedicated audit rather than another one-off fix.

### What remains of the residual difference

With GAMS 0-based, the `full_space` GAMS diff is no longer names but **expression
nesting**: the per-element loop's `dm.sum(lambda i: …, over=…)` is an n-ary
`SumOverExpression`, written `(a + b + c)`, while `dm.sum(array, axis=1)` expands
to a binary fold, written `((a + b) + c)`. `.nl` and LP flatten linear terms into
a coefficient map so both are byte-identical there; GAMS writes the tree
textually, so it shows.

Same mathematics, and reassociated floating-point addition can differ in the last
bits of a written model. That is an understood and accepted difference rather than
an unexplained one — which is the bar §56 said `reduced_space` had to clear before
it could ship.

## 58. `reduced_space` vectorised, once §57 cleared the bar (2026-09-11)

§56 reverted this change because it altered emitted output in two ways that were
not explained. §57 explained and fixed one of them (GAMS numbered family rows
1-based, alone among four writers) and accounted for the other (an array
reduction expands to a binary `+` fold where `dm.sum(lambda …)` was an n-ary
`SumOverExpression`). With that, the change ships.

### Verification

Four regimes, re-captured against the loop version:

| arm | identical | differing | reading |
|---|---:|---:|---|
| NL | 10 | 30 | sum opcode `o54 n` → nested `o0`; numbers unchanged |
| LP | 40 | 0 | all refusals both sides — no coverage, no regression |
| GAMS | 0 | 40 | **row names identical**; parenthesisation differs |
| EVAL | 0 | 40 | **objectives identical**; only the object count moved |

The two checks that matter both come back clean: **GAMS row names differ in 0 of
40**, and **arena objectives differ in 0 of 40** at every sampled point. Every
remaining difference is the fold-vs-n-ary encoding, which §57 accepted as
understood: same mathematics, and reassociated floating-point addition can differ
in a written model's last bits.

### Result

| architecture | rows | vectorised µs/row | per-element µs/row | |
|---|---:|---:|---:|---:|
| 10-32-32-1 | 75 | 164.7 | 242.0 | 1.47× |
| 20-64-64-1 | 149 | 295.6 | 434.2 | 1.47× |
| 20-128-128-1 | 277 | 527.8 | 809.1 | 1.53× |
| 40-256-256-1 | 553 | **1090.9** | 1846.4 | **1.69×** |

Load 0.05/0.12, back to back. Construction again goes to essentially nothing —
0.220 s → 0.001 s on the largest net, ~220×.

**1.47–1.69×, below `full_space`'s 1.8–2.0×**, and for a structural reason worth
recording: `reduced_space` fuses each layer's affine map *and* activation into one
body, so it emits about half the rows for the same network but each is a much
larger expression. The writer therefore dominates more completely, and the writer
is the part vectorising does least for. Its absolute µs/row is also ~3× worse than
`full_space` at the same architecture — the fused form trades rows for expression
size, and the `.nl` writer is priced per node, not per row.

### Remaining

`relu_bigm` and `tree_ensemble`. `relu_bigm` still carries the wrinkle its
siblings do not: it creates one binary per *mixed* unit, so vectorising changes
variable names and column order, which is `.sol` mapping — and §57's lesson is
that a name change in one format can hide while another stays byte-identical, so
that one needs the GAMS and LP arms read explicitly, not just `.nl`.

## 59. `relu_bigm` vectorised — 2.1× rising to 7.9×, by vectorising only what scales (2026-09-11)

The third emitter, and the cleanest verification of the three. Its four `build()`
loops — input scaling, the layer affine map, smooth activations, output scaling —
now emit one array-valued body each. **`_add_relu_constraints` is deliberately
left per-unit**, for two reasons that happen to point the same way.

### Why the big-M block stays per-unit

**It is the part that cannot be vectorised safely.** It creates one binary per
*mixed* unit (`pred_q_0_3`); making those an array variable would change their
names *and* the model's **column order**, which is how a solver's `.sol` maps
values back to variables. Nothing about the array form is worth that.

**It is also the part that does not cost anything.** Its rows carry 2–3 terms
each, against `n_inputs` terms for every affine row. Row *counts* make the big-M
block look dominant — 1024 rows against 257 affine for a 20-128-128-1 net — but
cost follows terms, not rows.

The measurement confirms the split was the right one: the speedup **rises with
layer width**, because the loops that were vectorised are exactly the ones whose
cost grows with it.

| architecture | rows | vectorised µs/row | per-element µs/row | |
|---|---:|---:|---:|---:|
| 10-32-32-1 | 331 | 24.6 | 51.7 | 2.10× |
| 20-64-64-1 | 661 | 23.4 | 73.7 | 3.15× |
| 20-128-128-1 | 1301 | 33.2 | 122.4 | 3.69× |
| 40-256-256-1 | 2601 | **42.8** | 336.4 | **7.86×** |

Load 0.25, back to back. Build 0.278 s → 0.022 s (12.6×), write 0.597 s → 0.089 s
(6.7×) on the largest net.

### Verification — the cleanest of the three

| arm | identical | differing |
|---|---:|---:|
| NL | 10 | **0** |
| LP | 10 | **0** |
| GAMS | 0 | 10 (parenthesisation; **row names identical**) |
| EVAL | 0 | 10 (object count; **`n_vars` and objectives identical**) |

`.nl` **and** LP byte-identical, which neither of the other two emitters managed.
The reason is worth recording because it explains the whole family: `.nl` and LP
flatten linear terms into a coefficient map, so an affine row's tree shape is lost
and the fold-vs-n-ary difference cannot show. In `reduced_space` the affine map
sits *inside* a nonlinear activation, so it cannot be flattened and the difference
surfaces (§58); here and in `full_space` the affine rows are linear and it does
not. GAMS writes the tree textually in every case, which is why it is the arm that
always differs.

`n_vars` unchanged is the check that matters for the deliberate omission: the
binaries, and therefore the column order, are untouched.

### Status of the #1215 NN work

Three of four emitters vectorised: `full_space` 1.8–2.0× (§55), `reduced_space`
1.47–1.69× (§58), `relu_bigm` 2.1–7.9×. Construction is essentially eliminated in
all three. `tree_ensemble` remains — its split rows each reference a *different*
feature index, so it needs a gather (`inputs[j_array]`) with per-row thresholds and
big-Ms as arrays; gather and mask indexing on array bodies were verified to work
and export.

## 60. `tree_ensemble` cannot be vectorised without reordering rows (2026-09-11)

The fourth emitter, and the one that stops on a structural constraint rather than
on a measurement. Recording why, because the reasoning is not obvious from the
code and the next person will otherwise re-derive it.

### The cost is entirely in the split rows

| ensemble | build | constraint objects | of which split rows |
|---|---:|---:|---:|
| 10 trees, depth 3, 5 feats | 0.005 s | 251 | 240 |
| 50 trees, depth 4, 8 feats | 0.049 s | 3 251 | 3 200 |
| 100 trees, depth 5, 10 feats | 0.334 s | 16 101 | **16 000 (99.4%)** |

So vectorising only the cheap parts — the one-leaf-per-tree constraint and the
tree-output sum — buys essentially nothing. The split rows are the whole job.

### Why they cannot be vectorised

Each split row is `inputs[j] ≤ thr + M·(1 − z[l])` (left) or
`inputs[j] ≥ thr + ε − M·(1 − z[l])` (right). Two facts combine:

1. **Left rows are `≤` and right rows are `≥`.** A `Constraint` carries ONE
   sense, so left and right rows cannot share an array-valued body — they must go
   into at least two separate constraints.
2. **The loop emits them interleaved.** Walking each leaf's ancestors produces a
   direction sequence like `LLLLLRLRLLRRRLLRLRRRLRRR` — 11 sense changes across 24
   rows for a depth-3 tree.

Separating by sense therefore **reorders the rows**, and row order is how a
solver's `.sol` maps duals back to constraints (§52). That is a stronger
constraint than the row-*name* changes accepted in §58 and §59: a renamed row is
a diagnostics regression, a reordered row silently misattributes a dual.

Grouping by `(node, direction)` instead is attractive — the leaves under each node
turn out to be contiguous, so the family is a clean slice `z[a:a+k]` with `j`,
`thr` and `M` all scalar — but it reorders for the same reason.

### Disposition

**Not vectorised.** The change is available and large if a row reorder is
acceptable, but that is a decision for whoever owns the `.sol` contract, not one
to take silently for a speedup. Two things would unblock it:

- a deliberate decision that `tree_ensemble`'s row order may change (it is a
  generated order that no user chose), or
- support for a constraint family carrying per-row senses, which would let the
  interleaved order be preserved exactly.

### #1215 NN emitter work, final state

| emitter | status | speedup |
|---|---|---|
| `full_space` | vectorised (§55) | 1.8–2.0× |
| `reduced_space` | vectorised (§58) | 1.47–1.69× |
| `relu_bigm` | vectorised (§59) | 2.1–7.9× |
| `tree_ensemble` | **blocked on row order** | — |

Construction is essentially eliminated in all three that landed.

## 61. Pre-PR confirmation: panel replicated, corpus clean (2026-09-11)

Re-measurement of the #1215 claims at branch HEAD, on a quiet box, before the
work goes up for review. Nothing here is new work; it exists so the PR's numbers
are a *measurement taken at the tip*, not a transcription of numbers taken 30
commits earlier.

### Cross-tool panel, re-run at HEAD (load 0.21)

Total µs/row, model to `.nl` text, 100 000 rows. §48's figures in brackets.

| family | oximo | discopt vec | discopt elem | pyomo |
|---|---:|---:|---:|---:|
| linear | 3.97 [3.97] | 3.58 [3.63] | 35.92 [40.28] | 36.07 [38.99] |
| sep_nl | 2.97 [2.97] | 2.86 [3.05] | 24.08 [25.29] | 34.50 [35.51] |
| coupled_nl | 3.47 [3.47] | 4.01 [4.42] | 33.17 [36.99] | 45.17 [48.14] |
| minlp | 4.11 [4.11] | 3.95 [4.24] | 28.87 [29.13] | 45.18 [46.92] |

Vectorised discopt is **0.90–1.15× oximo** (§48 recorded 0.91–1.27×) and
**10.1–12.1× faster than Pyomo** (§48: 10.7–11.6×). Per-element discopt is
within noise of Pyomo on three families and 1.20× faster on `sep_nl`. 48 points
executed, 36 model-identity comparisons passed.

Retained B/row at 100 000 rows, `--memory`, §50's figures in brackets:

| family | oximo | discopt vec | discopt elem | pyomo |
|---|---:|---:|---:|---:|
| linear | 1072 [1072] | 17 [17] | 1301 [1301] | 1310 [1311] |
| sep_nl | 615 [615] | 17 [17] | 943 [942] | 984 [984] |
| coupled_nl | 684 [684] | 17 [17] | 1135 [1135] | 1225 [1225] |
| minlp | 853 [853] | 17 [17] | 1108 [1108] | 1150 [1150] |

**0.02–0.03× oximo**, unchanged. 48 points, 36 identity comparisons.

### Real-instance corpus: export parity and certificates

The panel families are synthetic by construction (§4's warning about synthetic
proxies), so both claims were re-checked against real `.nl` instances.

`python/tests/data/minlplib_nl/`, all 66 instances:

- **66 byte-identical** between the Rust and Python `.nl` writers, 0 disagreeing,
  0 declined by the Rust writer;
- **66/66 semantic round-trip** (write → re-parse → same rows, columns, bounds);
- `.nl` export **median 36.00 µs/row (rust) vs 45.75 (python)**, speedup
  **median 1.35×, min 1.03×, max 1.92×** — matching §47's recorded 1.35× median.
  This is the per-element number: real MINPLib instances arrive one row at a
  time, so they do not see the vectorised path at all. §48's 10× is a number for
  models *written* in the vectorised idiom, and this row is the honest figure for
  everything else.

16 of those instances have a reference optimum in
`python/tests/data/known_optima.toml`; solved end to end:
**`incorrect_count = 0`, uncertified = 0, errors = 0**, all 16 `optimal` and
matching the reference. 16 certificate comparisons executed.

### Gates at HEAD

`pytest -m smoke` 1395 passed / 14 skipped; adversarial suite 19 passed;
`cargo test -p discopt-core` 735 passed / 0 failed across 14 binaries;
`ruff check` + `ruff format --check` clean over 1001 files.

### What this run could NOT check

The full MINLPLib snapshot (`~/Dropbox/projects/discopt-minlp-benchmark/`,
~4 800 instances plus `minlplib.solu`) is **not present in this container**, and
neither is QPLIB. The corpus evidence above is therefore the 66 in-repo
instances, not the 4 800-instance sweep. A broader run on a machine that has the
snapshot is the outstanding validation for this work — see the PR.

## 62. RETRACTED — the #1220 headline multipliers are large-n asymptotes, and the oximo one reverses (2026-09-11)

Owner review of PR #1220 re-ran this branch's **own builders**, unmodified, at
MINLPLib's row-count percentiles instead of at 1 000 / 10 000 / 100 000, with the
arms **interleaved** and a spread reported. 728 executed points plus a 336-point
confirmation run at lower load. Its numbers replace §48's and §61's. Per §4 the
measurement wins; per §11 the retraction is recorded before anything is built on
top of it.

### What was wrong with the panel, not just the numbers

1. **The sizes are off the distribution.** MINLPLib row counts are p25=9,
   **p50=111**, p75=945, p90=4009, p99=68072. The panel's headline size of
   100 000 rows is past the corpus p99. Independently confirmed on the 66
   in-repo instances, which are smaller still: **p50=6**, p90=151, max 718 —
   *no in-repo instance reaches even 1 000 rows*, the panel's smallest size.
2. **Arm-major, not interleaved**, in direct violation of §9 — which this file
   itself records as the cause of two earlier retracted claims.
3. **Median of 3 with no spread reported**, also §9.
4. **The memory half cannot run off Linux** (both arms read `/proc/self/status`),
   and B/row cannot distinguish O(1) from small-per-row: one 16 KiB page over
   68 072 rows prints as 0.

### The corrected figures, at real problem sizes

| claim | §48/§61 said | measured at corpus sizes | verdict |
|---|---|---|---|
| vs Pyomo, vectorised | 10.1–12.1× | **median 5.89×** | TRUE, margin overstated ~2× |
| vs Pyomo, per-element | "within noise" | median 1.12×, **Pyomo wins 3 of 16 cells** | idiom-dependent |
| vs oximo, vectorised | 0.90–1.15× (parity) | **oximo faster in all 16 cells**, median 1.55×, worst 3.16× | **REVERSED** |
| retained memory | 0.02–0.03× oximo | 0.0000–0.025× | TRUE, understated |

**The oximo claim is the one that changes direction and it is the important
one.** The gap closes monotonically with size (≈3.0× at p50 → ≈1.4× at p99), so
parity is an asymptote users will not see: even at p99 = 68 072 rows — close to
the panel's own 100 000 — the measured ratio is 1.23–1.59×, not 0.90–1.15×.
**discopt's vectorised path is not at oximo parity at the sizes that occur.**

### Two things the panel understated rather than overstated

- **vs discopt-before-this-branch**, which the PR never quantified: vectorised
  **median 4.75×** (2.02× at p50 → 7.80× at p99), per-element **median 1.21×**.
- **The memory win is not this branch's.** Construction memory was already O(1)
  on the merge base; the base column is identical. What this branch adds is that
  such a model can now be *written* — on the base,
  `m.minimize(dm.sum(x))` raises `ValueError: Cannot write array variable x
  without indexing`. For the vectorised idiom end to end, "much faster" is
  really "newly possible".

### Binding consequence

A modelling-layer figure quoted without its row count is not a measurement. Any
future panel in this file must (a) sample the corpus row-count distribution
rather than round numbers, (b) interleave arms, (c) report a spread, and (d) say
which idiom it measured. §48's tables stay in the file as the record of what was
claimed; they are superseded by this section.

## 63. #1215's remaining candidates, and where the per-element path ended up (2026-09-11)

§62 left the per-element path at **1.37× Pyomo like-for-like** with two of
#1215's five candidates untouched. This section closes them and records the
final position. All figures from the standing benchmark
(`bench_model_construction.py --mode headline --reps 5`) on #1215's own model —
40 forms × 5 000 = 200 000 constraint instances — arms interleaved, spread
reported, load 0.89.

### What the entry experiment found: the bottleneck had moved

Before building anything, `--mode attribution` and `--mode alloc` were re-run
against #1215's own numbers. Both had shifted:

- #1215 measured **89% of construction inside expression-node creation** and 11%
  in indexed-family bookkeeping. Re-measured: expression nodes are **37%**, and
  the family-bookkeeping side is 63%.
- #1215's top allocation site, `Constant.value = np.asarray(...)` at 182
  B/instance, is **no longer in the table at all** — the linear-fusion work
  removed the per-row `Constant` from linear bodies rather than changing how a
  `Constant` stores its value.

So the two candidates aimed at node creation were no longer where the money was.
Profiling one family put **68% of its build in the indexing chain**, and
profiling the headline model put `indexed.py::__getitem__` + `Set.ordinal` +
`_normalize_member` + `Variable.__getitem__` at **25% of the whole build**.

### Candidate 1 was only half-done

#1215 names it "cache the `IndexExpression` per position on `IndexedVar`". The
cache had been put on the flat `Variable` (`_elem_cache`, keyed by position), so
`x[i]` was canonical — but `IndexedVar[key]` still reached it through
`Set.ordinal(key)` (`_normalize_member`, a membership test, a dict read) and then
through `Variable.__getitem__`'s own type test and dict read, on every access.
A set's members are fixed at construction, so `key -> node` is a fixed mapping;
`IndexedVar._key_cache` memoises it.

This is why the first fast path below barely moved the headline: that model
shares **one** index set across all 40 forms, so 39 of 40 index operations
already hit the flat cache. The per-family measurement (9.175 → 5.657
µs/instance) and the headline measurement disagreed for a *structural* reason,
not a measurement-error one — worth remembering the next time a large win
evaporates at the panel.

### Candidate 4: the 1-D integer index

A plain `int` into a 1-D variable — every `x[i]` in an indexed family — was
re-deriving an answer fixed by the shape: `_known_shape` twice (a tuple copy
each), `_pure_integer_index`, `_index_result_shape`, `_integer_index_out_of_range`.
`Variable.__getitem__` now does the bounds test itself and passes the result
shape to `IndexExpression` through `shape_hint=`. The accepted range and the
`IndexError` text are `_integer_index_out_of_range`'s verbatim, and `()` is what
`_index_result_shape` returns for `base_shape[1:]`.

### Candidate 3: constraint names are lazy

Formatting one `"family[label]"` string per row at build time, for metadata the
solve path never reads. Timed on its own: **+0.497 µs/instance** (median of 15
reps with warm-up discarded and a `gc.collect()` per build; +0.510 on the
minima), ~9% of the then-current 5.29 µs. `Model.constraint` now records the two
objects the name is made of — the family string (one object, shared by every
row) and the member (about to become a key of the family's `members` dict) — so
the store allocates nothing, and `Constraint.name` formats on first read.

`name` had to become a property, which a `@dataclass` field cannot also be; it
is installed after the class body. The generated `__init__` captured its own
default, so the constructor signature, `dataclasses.fields()` and
`dataclasses.replace()` are unaffected.

### Result

| | #1215 (`c052e85`) | §62 (`fdca93a`) | now |
|---|---:|---:|---:|
| discopt build | 3.278 s · 16.1 µs/inst | 1.152 s · 5.76 | **0.944 s · 4.72** |
| discopt retained | 203.3 MB · 1017 B/inst | 93.6 MB · 468 | **86.9 MB · 435** |
| vs Pyomo, time, **like-for-like** | **2.1×** | 1.37× | **1.09×** |
| vs Pyomo, time, as written | — | 0.741× | 0.534× |
| vs Pyomo, retained | **1.9×** | 0.992× | **0.922×** |

Spreads, 5 interleaved reps: discopt sd 0.0328 s, pyomo-gc sd 0.0130 s. The
remaining 0.080 s gap is **2.3 pooled sd** — small, but not noise. Quote the
like-for-like row: the as-written row credits discopt for tuning GC inside
`Model.constraint` where Pyomo leaves that to the caller (`PauseGC`).

**Bound-neutral, verified rather than argued** (CLAUDE.md §5). All 16 in-repo
corpus instances with a reference optimum, solved on this tree and on a
`fdca93a` worktree, comparing `(status, objective, bound, node_count)` as exact
strings: **64 comparisons, 0 drift**. Each arm asserts the three markers unique
to the change are present (new) or absent (old) before solving anything, so a
run against the wrong tree cannot read as a pass (§8).

### What is left, and why it is not being taken

- **Candidate 2 (stop wrapping scalar constants in numpy arrays)** — #1215
  measured it at 182 B/instance, 19% of retained memory. It is *no longer a top
  allocation site*: the linear-fusion work removed the per-row `Constant` from
  linear bodies, and memory is now **below** Pyomo's. `Constant.value` is still
  an `ndarray`, and the issue's own note stands — consumers read `.value`
  expecting one, so it needs its own scoping. There is no longer a measurement
  justifying it.
- **Candidate 5 (a flat/arena construction path)** — #1215 lists it "for
  completeness, not proposed here". The vectorised idiom answers the same
  question from the other side at 0.00465 µs/instance.
- **The top allocation site is now the `<=` normalization itself** —
  `Constraint(BinaryOp("-", self, rhs), sense="<=", rhs=0.0)`, 216 B/instance.
  #1215 already diagnosed this as "a real trade, not an oversight": 26 modules
  read `.body` and never `.rhs`. Changing it is a normalized-body contract
  change, not a construction optimisation.

## 64. #1238 vector `min`/`max`: the n-ary envelope is not tighter than the balanced fold (falsified 2026-09-15)

#1238 asked for a way to write "the smallest element of this vector".
`dm.minimum`/`dm.maximum` took exactly two operands, a shaped `Variable` had no
`.min()`/`.max()`, and `np.min(xs)` is refused by `__array_ufunc__ = None`, so
the only route was the hand-written chain `dm.minimum(dm.minimum(a, b), c)` —
the same left-deep fold #1235 removed for `sum`, and the one §54 records raising
`RecursionError` out of the LP/MPS/GAMS writers at n >= 1000.

The issue proposed two things in order: an **n-ary `Min`/`Max` IR node**, and the
relaxation work it needs. Its entry hypothesis was that the n-ary envelope would
be *tighter* than the binary fold it replaces, with a stated kill criterion: if
it is not, ship only the balanced fold — no flag, no IR change, no corpus panel.

### The measurement

Three mathematically identical spellings of the same function — left-deep fold,
balanced fold, and one n-ary `FunctionCall` — minimised/maximised over the same
fixed box through `build_uniform_relaxation` (the default per-node engine since
#632), with the producer's `sign * (internal + offset)` mapping applied, against
a sampled/cornered estimate of the true box optimum.

The committed probe is `scripts/entry_1238_minmax_nary_vs_fold.py`; its grid is
5 argument families × 2 functions × 2 objective senses × n ∈ {3,4,5,6,8} × 3
trials.

| arm | points |
|---|---:|
| `affine` — `c_i·x_i + k_i`, distinct variables | 60 |
| `square` — `c_i·x_i² + x_{i+1}` | 60 |
| `bilinear` — `c_i·x_i·x_{i+1}` | 60 |
| `exp` — `c_i·exp(x_i)` | 60 |
| `shared` — every argument over the *same two* variables | 60 |
| **total comparisons** | **300** |
| **soundness checks** (each of the three arms' bounds vs. the sampled truth) | **900** |

Result: **n-ary tighter 0, equal 300, looser 0**, **0 points with no bound**, and
**0 unsound bounds**. Left-deep, balanced and n-ary agree to the last bit on
every point, for both functions and both senses. (A first ad-hoc run on a
slightly different grid — 288 comparisons, 864 soundness checks — gave the same
verdict; the committed script is the reproducible one and its numbers are the
ones quoted here.)

### Why it has to come out that way

`uniform_relax._build_multivar` already emits the **exact convex-hull facets**
for the n-ary case — `w >= a_i` for each argument of a `max`, `w <= a_i` for each
argument of a `min` — and caps `w` with the aux interval. A fold introduces
intermediate auxes (`w1 >= a, w1 >= b; w >= w1, w >= c`) which project straight
back out of that system to `w >= a, b, c`, with the same interval cap. There is
no polyhedron to gain. `convexity/rules.py`, `convexity/interval_eval.py`,
`convexity/log_lattice.py` and `canonical_expr.py` are already n-ary-capable for
the same reason; what is binary-only is the *value/derivative* side —
`expr.rs`'s two evaluators, `fbbt.rs`'s forward interval,
`dag_compiler`/`relaxation_compiler`/`differentiable`, and
`_nl_expr_compiler`'s `_require(args, 2, …)`.

### Binding consequence

The kill criterion fires: **the balanced fold ships, the n-ary node does not.**
That is not merely the cheaper option, it is the safer one. Every consumer in the
list above indexes `args[0], args[1]` and would **silently drop `args[2:]`** —
and a dropped argument in the FBBT forward interval is not a loose bound, it is a
*wrong* one (`min` over a subset is too high), i.e. a false certificate.
`nl_parser.rs` reached this conclusion already and folds the `.nl` `o11`/`o12`
minlist/maxlist opcodes to binary Min/Max for exactly this reason (C-8); emitting
n-ary from the modeling layer would have re-opened a hole the parser deliberately
closed. Lifting those four consumers to n-ary would buy **zero** bound and cost a
corpus-wide differential panel under §5's bound-changing regime.

What does ship is the half of #1238 that is a real defect — the depth.
`Expression.min()`/`.max()` and n-ary `dm.minimum()`/`dm.maximum()` fold
*balanced*: `ceil(log2(n))` deep instead of `n - 1` (measured: 12 vs 1001 at
n = 1000, counting the shared `IndexExpression` + leaf). Same node count
(`n - 1`), same math, same bound.

`o11`/`o12` in `nl_parser.rs` is still a left-deep fold with the same latent
depth, and is **deliberately left alone**: **0 of the 66 in-repo corpus `.nl`
instances contain either opcode**, so there is no measurement that would justify
re-nesting it, and §5's bound-neutral regime would require a certifying panel to
ship it. Noted here so the next reader does not re-derive the search.

Probe: `COMPARISONS_EXECUTED 300`, `SOUNDNESS_CHECKS_EXECUTED 900`, exiting
non-zero on a zero count (§6). Pinned in-repo by
`test_1238_balanced_fold_is_bound_neutral_against_the_left_deep_fold`, which
compares all three spellings — the unshipped n-ary form included — through the
same engine.

## 65. #1245 reuse compiled relaxations across `Parameter` changes: the compile is not the cost (falsified 2026-09-16)

#1245 (P1 of the discopt-calphad plugin tracker #1249) asked for compiled
relaxations to be reused across `Parameter` value changes, with the acceptance
criterion "100 global re-solves of one model with different `Parameter` values
show relaxation compile time only on the first solve". Its stated evidence was
`_relax/relaxation_compiler.py:426-431`, which bakes `Parameter.value` into the
relaxation closure as a constant.

The workload is a CALPHAD phase-pricing solve — `min G(y) - mu^T y` over a
site-fraction simplex, with `x ln x` entropy and Redlich-Kister excess terms —
re-solved once per phase, per (T, x) point of a trace, and per data condition of
a fitting round. The committed probe is
`scripts/entry_1245_parameter_resolve_cost.py` (five arms, each printing an
executed count, exiting non-zero on a zero count per §6).

### The measurements

**A. The cited compiler is not on the default solve path.** Three default solves
of the pricing model: `compile_relaxation` 0 calls, `_compile_relax_node` 0
calls. `relaxation_compiler` is reached only from `_relax/batch_evaluator.py`.
The per-node engine is `uniform_relax.build_uniform_relaxation` (#632), whose
box-independent analysis (canonical DAG, reconstructed exprs, DCP verdicts,
compiled value/grad fns, interval enclosures, curvature certs) is pinned on the
model and dropped at the start of every solve by `clear_analysis_cache` —
because a stale one embeds the OLD parameter values and yields an unsound bound
(#742). *That* drop, not the cited compiler, is the per-solve rebuild.

**B. What the per-solve rebuild costs**, as first-build minus median-build in
`build_uniform_relaxation`, 2 reps per size, `max_nodes=40`:

| n (components) | terms | wall/solve | cold excess | share of solve |
|---:|---:|---:|---:|---:|
| 2 | 5 | 1.130 s | 7.9 ms | 0.70% |
| 4 | 22 | 1.855 s | 34.9 ms | 1.88% |
| 6 | 51 | 2.030 s | 76.4 ms | 3.76% |
| 8 | 92 | 5.079 s | 145.5 ms | 2.86% |

It grows with model size but stays **0.4-3.8% of a solve**. Its composition at
n = 8: `classify_expr` 74.4 ms, `interval_hessian` 51.1 ms, `canonicalize`
18.9 ms.

**C. The ceiling on content-addressed reuse.** `CNode` already carries a
content key, so the question "how much could a cross-solve, content-keyed memo
recover?" is answerable without building one: 85.2% (n=3), 91.3% (n=6), 93.3%
(n=8) of canonical nodes keep their key across a `mu` change; 73.8-84.3% across
a `T` change. High — but of the work behind those nodes, `classify_expr` and
`interval_hessian` (125 of the 145 ms at n=8) depend on the model's **declared
variable bounds** through `convexity/patterns._box_bounds`, which nothing in the
object model tracks: `Variable.lb`/`ub` are plain attributes with no setter, no
version counter, and in-place mutation is possible. Persisting those verdicts
across solves reopens exactly the #742 unsoundness in a form no token catches
(narrow the box mid-solve, restore it, reuse a verdict proven on the narrow
box). The soundly persistable remainder — reconstructed exprs, compiled fns,
support columns, box-keyed interval enclosures — is ~35% of the cold fill, i.e.
**~1% of a solve.**

**D. A parameter change costs nothing measurable.** The control the issue's
premise implies — the same model, same node budget, solved with `mu` changed vs
`mu` left alone, 6 interleaved reps each: **changed 1.727 s ± 0.088, unchanged
1.863 s ± 0.067.** The arm that rebuilds everything is the *faster* one (the
instances differ; the point is that the rebuild is not visible above that).

**E. What a parameter did cost on every solve.** `TapeNLPEvaluator._ensure_fresh`
runs in front of every objective/gradient/constraint/Jacobian/Hessian
evaluation, and its staleness check rebuilt the whole snapshot tuple — one
`np.asarray(...).copy()` per parameter — on **every call**: 12.15 µs/call at 5
scalar parameters, 48 341 calls in 8 solves, **4.5% of the wall of a
parameterised solve**, paid whether or not any value moved.

### Binding consequence

The kill criterion fires. **No relaxation-cache rework ships.** The ceiling on
the ask is ~1% of a solve for the soundly reusable part, against a change that
would reopen the #742 false-bound class — §5's "sound ≠ helpful" bar, refused on
the safer side of §1. The acceptance criterion as written ("compile time only on
the first solve") is not reachable in any design: `canonicalize` folds a scalar
`Parameter` into a `const` leaf, so a new value *is* a new relaxation, and the
verdicts above depend on bounds the model does not version.

What ships is arm E: the staleness check now compares against the retained
snapshot in place, with a plain float compare for 0-d parameters — **12.15 →
0.82 µs/call, 14.7×**, same verdict element for element (exact equality, NaN
still reading as changed). That single fix is worth more than the entire
relaxation-reuse ceiling it replaces.

Pinned by `python/tests/test_1245_parameter_resolve_reuse.py`: the check still
sees every re-bind route (scalar, array, in-place on either), the tape rebuilds
exactly once per change and never per evaluation, the check performs no
snapshot, a re-solved model matches a freshly built one to 1e-12, and a
parameter whose sign flips the objective's curvature still gets a sound
relaxation on the same model object (the #742 class, alternated 1 → -1 → 1 → -1).

## 66. #1277 declared simplex structure and branch priorities: both declined on measurement (falsified 2026-09-16)

#1277 proposed two declarations the solver would read — `m.simplex(vars, total)`
and `m.branch_priority({var: int})` — on the evidence that a two-sublattice
CALPHAD compound-energy model's root bound sat **28.8%** from the optimum, while
the same algebra hand-lifted into `w_ij == y_i*z_j` variables sat **4.7%** away.
Both halves were falsified, and chasing the first one found a real defect that
had nothing to do with either.

### B — the simplex marginals were never the mechanism

The hypothesis was that declaring the simplex would let the engine add the RLT
marginals `sum_i y_i z_j = z_j`, which discopt's own RLT cannot produce (it
multiplies constraints by *bound* factors, not by variables — measured: `rlt=True`
moved the CEF root bound not at all, −13291.03 either way).

The marginals were implemented and measured against a lift+marginals arm, which
showed 28.8% → 5.65% and was written up as a 5× win. **That attribution was
wrong, and the control that would have caught it was missing**: there was no
lift-only arm. Adding it (truth −10315.85):

| arm | root bound | root gap |
|---|---:|---:|
| no lift, no marginals | −13291.03 | 28.84% |
| **lift only** | **−10802.39** | **4.72%** |
| lift + marginals | −10898.28 | 5.65% |

The marginals are neutral-to-harmful; the entire gain was the lifting. Emitted
directly into the LP (4 equalities, rows 20→30) they move the bound by
1.1e-3 — −13291.0347 to −13291.0336. Sound but not helpful, so they stay out
(CLAUDE.md §5). `m.simplex()` is not implemented: with the real defect fixed
(below) the remaining lift-attributable gap is 5.45% vs 4.72%, inside the "within
a few percent" kill criterion #1277 wrote for itself.

### What the lifting was actually doing

The hand-lift made the whole objective convex (linear in `w` plus the entropy
sum), so `_try_convex_lift` fired and put OA tangents on it. In the direct
spelling the objective mixes entropy with bilinears, the lift abstains, and each
entropy term falls back to its own envelope — of which it had **none**:

> `entropy` (`dm.xlogx`), `softplus`, `sigmoid` and `tan` are first-class discopt
> intrinsics that reach the relaxer as `call` nodes with no entry in
> `uniform_relax._UNIVARIATE_FN`, so each was relaxed by the bare interval floor.

Invisible on a bare univariate objective (the aux *is* the objective, so its
enclosure is exact — measured 0.00% root gap, which is why it hid for so long).
Fixed in `c59d05a`: CEF 28.84% → **5.45%**, coupled sigmoid 14.71% → 0.00%,
coupled tan 84.75% → 22.37%, coupled softplus 5.75% → 2.41%. This also forced the
retraction of #1248-A's "216×" (the ratio was that missing envelope, not the
registration; the real figure is 1.09×–1.53×).

### G — an informed branching order loses to the default

Two probes, `scripts/entry_1277_branch_priority.py`:

1. **Oracle over declaration orders.** The default selector maximizes
   `width / global_width`, which at the root is 1.0 for every continuous column,
   so the strict `>` with an ascending scan branches the lowest-index column —
   declaration order. Permuting it over 8 orders: **1.11×** node spread on a
   9-variable/27-trilinear CEF (3461..3859, sd 122 on mean 3561), 1.12× on a
   4-variable CEF, **1.00×** on two pooling models. That is the ceiling for any
   hint.
2. **Per-node override** through `set_branch_deprioritized` (a two-level priority
   applied at every spatial node — exactly what G generalises). At an equal node
   budget of ~2000 nodes:

   | arm | gap to the same incumbent |
   |---|---:|
   | **default (no override)** | **8.10%** |
   | branch species 0 first | 16.04% |
   | branch sublattice 2 first | 29.71% |
   | branch sublattice 1 first | 32.51% |
   | branch sublattice 0 first | 41.29% |

Every hand-specified order is 2×–5× worse. G is declined: a public API steering a
soundness-critical selector is not justified by a lever worth 11% at its oracle
and negative in practice.

### The measurement trap this round produced

Probe 2's first version compared **node counts at a fixed time limit** and showed
the override nearly halving them (5613 → 2037..2955). Every arm was hitting the
limit, so that column measured throughput, not work — an arm getting through
fewer nodes was slower per node, not better. At a fixed node budget, compared on
the dual bound, the result reverses completely. A time-limited node count is not
a work measurement, and the tell is `status == "feasible"` in every arm.

## 67. #1276 n-ary registered atoms: the lift is not the mechanism (falsified 2026-09-16)

#1276 proposed extending `dm.register_function` to multi-argument lowerings, with
the derived curvature becoming a Hessian enclosure and the emitter becoming
`uniform_relax._try_convex_lift` instead of `_emit_1d`. The reasoning was sound:
`canonical_expr._sum` flattens nested sums, so a multivariate composite written in
primitives never exists as a node — its terms become siblings of every other
objective term, the lift is offered the whole mixed-curvature sum, abstains, and
descends. Registration is the only way to create the grouping.

That part is real and was confirmed: `exp(x+y) + exp(y+z) + (x-z)²` and a
three-term entropy sum each score one `composite_convex` lift standing alone, zero
when flattened behind an indefinite blocker, and one again when grouped behind
`g == composite`. The grouping is genuinely lost and genuinely recoverable.

It is also worth nothing. `scripts/entry_1276_nary_atoms.py` (296 probes):

**1. On the CALPHAD class C was motivated by, the lift never certifies at any
width**, so a registration has nothing to hand it. Twelve random sub-boxes at each
of six widths from 1.0 to 0.005:

| composite | w=1 | w=0.5 | w=0.25 | w=0.1 | w=0.02 | w=0.005 |
|---|---|---|---|---|---|---|
| cef cross product | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| cef excess (RK × z) | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| cef full objective | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| **CONTROL convex sum-exp** | **12/12** | **12/12** | **12/12** | **12/12** | **12/12** | **12/12** |

Structural, not a budget artefact: a CEF's cross terms are bilinear, whose Hessian
`[[0,c],[c,0]]` has eigenvalues ±|c| on *every* box, so interval-Gershgorin can
never be sign-definite. The control fires at every width, which is what makes the
zeros mean something (CLAUDE.md §6).

**2. Where a composite does certify, its terms already carry tight envelopes.**
`sum-exp` and `entropy` sit at a 0.00% root gap flattened *and* grouped, against a
dense-sampled truth. Recovering the lift changes the bound by −0.00%.

**3. Even on the composite best suited to C, the lift is not the answer.**
`log(exp x + exp y + exp z)` is the worst case for term-wise relaxation — the
factorable path relaxes the outer `log` as *concave* over a separately relaxed
exp-sum. The lift fires in both spellings and still:

| arm | root bound | truth | root gap |
|---|---:|---:|---:|
| flattened, LSE atom off | −0.10865 | 1.55196 | 107.00% |
| grouped, LSE atom off | −0.09679 | 1.55196 | 106.24% |
| flattened, LSE atom **ON** | 1.55195 | 1.55196 | **0.00%** |
| grouped, LSE atom **ON** | 1.55195 | 1.55196 | **0.00%** |

Grouping is worth 0.76 of a 107-point gap. What closes it is the purpose-built
log-sum-exp envelope — a hand-written treatment, not something derivable from a
lowering, and a user-supplied envelope is exactly what component A excluded by
design. So C is declined: its mechanism (a node for the lift) is confirmed to work
and confirmed not to matter.

**Left on the table, for #632's ATOM-REDUNDANCY-REVIEW cluster rather than here:**
those last two rows are `DISCOPT_LOGSUMEXP_ATOM`, **default OFF**, taking a 107%
root gap to 0.00%. The in-tree note already records it as HELPS (103 → 3 nodes).
Graduating it is a §5 bound-changing decision needing its own differential panel;
it is not #1276's to make, but it is the largest single number this round turned up.
## 68. #1236 integer-heavy node-count tail: three different causes, and three falsified fixes (2026-09-16)

Issue #1236 recorded a five-instance tail (nvs02/nvs14/nvs13/tls2/fac2, 24–297×
SCIP's nodes) and three leads with kill criteria. It framed the leads as
*possibly* sharing a cause. They do not: the five instances have **three
different** causes, and the fix that each one implies is different.

Reproduction is the issue's own script against `python/tests/data/minlplib_nl/`
(all five are in-repo, so no external corpus is needed). Node counts reproduce
the issue exactly on `main` — nvs02 297, nvs14 273, nvs13 637, fac2 39 —
**except tls2**, see §68.4.

### 66.1 Lead 1 (nvs02 / nvs14) — the cause is the LIFT, not cuts, bound strength, or termination

The issue's kill criterion was "if the bound improves monotonically across most of
the 297 nodes, the termination hypothesis is dead and bound strength is back in
play." Measured directly against the Rust MILP driver (`solve_milp_csc_py` on the
matrix `solver.py` hands it — **not** through `Model.solve(max_nodes=k)`, which
measures the *fallback*, because `_solve_milp_simplex` returns `None` on a
`node_limit` exit):

| max_nodes | nvs02 bound | nvs02 incumbent | nvs14 bound | nvs14 incumbent |
|---:|---:|---|---:|---|
| 2 | 5.9404 | **none** | −40595.8 | **none** |
| 16 | 5.9469 | **none** | −40530.6 | **none** |
| 64 | 5.9551 | **none** | −40449.2 | **none** |
| 128 | 5.9551 | 6.0579 | −40449.2 | **none** |
| 256 | 5.9559 | 6.0579 | −40440.9 | −39420.5 |
| full | 5.96418 | 5.96418 | −40358.2 | −40358.2 |

Termination hypothesis: **dead** (the bound climbs monotonically throughout).
Bound strength: **also not the lever** (the root is within 0.4 %/0.6 %). The
driver runs **119 of 297** and **219 of 273** nodes holding *no incumbent at
all* — with nothing to fathom against, every node is bound-free work. Seeding
the driver with the optimum it eventually finds: **297 → 37** and **273 → 29**
nodes (12.5 % and 10.6 % of the cold tree). The tail is **primal**.

Then the decisive A/B — lift ON (current default) vs OFF, over the population
`solver.py` actually *adopts* the integer-bilinear reformulation on, across BOTH
in-repo corpora (`minlplib_nl` 66 + `minlplib` 84 = 122 scanned, **12 adopted**),
30 s limit:

| instance | ON nodes / status | OFF nodes / status | winner |
|---|---|---|---|
| nvs02 | 297 optimal | **3 optimal** | OFF |
| nvs14 | 273 optimal | **3 optimal** | OFF |
| ex1263 | 4997 optimal | **2317 optimal** | OFF |
| ex1266 | 1409 optimal | **268 optimal** | OFF |
| prob02 | 37 optimal | **5 optimal** | OFF |
| prob03 | 7 optimal | **5 optimal** | OFF |
| ex1264 | **3425 optimal** | 3028 time_limit (9.99 vs 8.6) | ON |
| ex1265 | **1883 optimal** | 1162 time_limit (19.5 vs 10.3) | ON |
| nvs10/11/12/15 | 0 optimal | 0 optimal | tie |

Same certified objective wherever both certify. So the nvs02/nvs14 tail is the
**cost of the binary-expansion lift**: an 8-variable, 3-row MINLP becomes a
672-column MILP with 29 integers whose feasible set is thin, and finding a first
feasible point in it is what the 297 nodes buy. SCIP's 1 node is a solve of the
8-variable model.

**The lift must not simply be turned off.** On `ex1264`/`ex1265` it is the only
arm that certifies at all; declining it there trades two certificates for six
smaller trees, which §1 forbids outright. The lever is the **adoption gate** —
today's test asks only whether the lift is *possible* (does it eliminate every
nonlinear term), never whether it *helps*.

### 66.2 Three falsified Lead-1 fixes (do not retry these)

1. **The #1060 no-incumbent dive schedule (`DISCOPT_MILP_DIVE_STRIDE`) is a
   measured no-op on this class.** stride 0/1/4 give byte-identical node counts
   (nvs02 297, nvs14 273). The new funnel counters say why: the dive fires
   5–6 times off-root and **every run ends `DiveAbandonedInfeasible`**, after
   ~8–10 of 29 integers. `DiveOffRootHits` = 0.
2. **Bound-diving instead of hard-fixing also abandons.** The dive fixes the
   picked integer to a single value (`l[j] = u[j] = v`); the textbook fractional
   dive (Berthold 2006, SCIP `fracdiving`) tightens one side only (`u[j] =
   floor`, or `l[j] = ceil`), which is strictly weaker. Replayed in Python on the
   same lifted matrix: the bound dive gets further (31 vs 5 steps on nvs02) and
   **still abandons** on both instances. Stated kill criterion met — not
   implemented.
3. **Node selection is not the lever.** The driver uses
   `SelectionStrategy::BestFirst` for the whole search (`milp_driver.rs:1331`),
   which is the classic "finds feasible solutions late" configuration. Measured:
   DepthFirst 297→285 / 273→277 (mixed), BestEstimate 297→253 / 273→253 (~15 %).
   Real but an order of magnitude short of the 8–9× a good incumbent buys.

Also falsified: rounding the lifted LP relaxation's original-variable block and
repairing it over a ±1 box on the 5 original integers (3⁵ = 243 candidates) finds
**no feasible point** on either instance — the feasible set really is thin near
the relaxation.

### 66.3 RETRACTED — "the tighter root bound predicts the winner"

Read off the A/B's `root_gap` column, the arm that won looked like *exactly* the
arm whose root bound was tighter, on all eight decided instances. A gate on that
(`DISCOPT_IPX_ROOT_BOUND_GATE`, adopt the lift iff its root relaxation bound is
tighter) was implemented and then **measured against its own population before
shipping: 2 agree, 6 disagree**, and it *declines* on `ex1264`/`ex1265` — the two
where the lift is the only arm that certifies. The gate was removed, not
default-offed (§3: no dead flags).

The retraction, per §11: the `root_gap` values compared came from **two different
bound machineries** (the MILP driver's own relaxation LP on the ON arm, the
spatial kernel's node-1 bound on the OFF arm), so they were never like-for-like.
Measured like-for-like via `_root_relaxation_lower_bound` on both formulations
over the declared box (both are lower bounds on the same internally-minimized
objective, so larger is tighter regardless of sense):

| instance | optimum | root(original) | root(lift) | lift tighter? | A/B winner |
|---|---:|---:|---:|---|---|
| nvs02 | 5.9642 | 5.9208 | **5.96418** | yes | OFF |
| nvs14 | −40358.2 | −40792.1 | **−40358.2** | yes | OFF |
| ex1263 | 19.6 | 19.1 | **19.6** | yes | OFF |
| ex1266 | 16.3 | **16.3** | 16.117 | no | OFF |
| prob02 | 112235 | 8000 | **112235** | yes | OFF |
| prob03 | 10.0 | 10.0 | 10.0 | tie | OFF |
| ex1264 | 8.6 | **8.1** | 8.053 | no | ON |
| ex1265 | 10.3 | **10.1** | 10.067 | no | ON |

Root-bound tightness is **anti-correlated** with the outcome here. nvs02 is the
clearest statement of the whole finding: the lift's root bound *equals the
optimum to 12 digits*, and its tree still takes 297 nodes — a perfect dual bound
buys nothing while the search cannot find a feasible point.

Consequence: a useful adoption gate has to predict **primal** difficulty of the
lifted feasible set, not dual tightness. Bit width is not a separator either —
`ex1263`/`ex1266` (lift-harmful) and `ex1264`/`ex1265` (lift-essential) are the
same trim-loss family with the same expansion widths. No gate is proposed here on
the strength of a hypothesis (§4).

### 66.4 Lead 2 (nvs13) — answered, once the path could be measured at all

The issue was right that this path was unmeasurable: `_try_native_spatial_kernel`
built a `SolveResult` with `root_bound=None`, `root_gap=None` and an **empty**
`solver_stats`, although the Rust kernel computes and returns `n_lp_solves`,
`n_uncertified` and `n_undecided` on every exit and can record its root region's
bound for free. Surfacing them (this PR) answers the lead immediately:

```
nvs13  nodes=637  root_bound=-1234.41  root_gap=1.109  bound=-585.20  obj=-585.20
       tree/lp_solves=593  tree/uncertified_nodes=0  tree/undecided_nodes=0
```

A **111 % root gap** with **zero** uncertified and **zero** undecided nodes: the
637 nodes are the honest price of closing a McCormick relaxation that is more
than twice as loose as the optimum, not a bound plateau caused by node LPs that
could not be certified. This is a *bound-strength* instance — the opposite
diagnosis from nvs02/nvs14 in the same issue, and not something any amount of
primal work would fix.

### 66.5 Lead 3 (tls2 / fac2) — split by its own kill criterion

Kill criterion: "<10 % of wall → noise". Three interleaved repetitions each,
load 0.16 before / 1.37 after:

| instance | abandoned-route share | sd | firings/solve | verdict |
|---|---:|---:|---|---|
| tls2 | 3.3 % | 0.5 | 3, 2, 1 | **NOISE** — killed |
| fac2 | 31.2 % | 0.6 | 1, 1, 1 | **MATERIAL** |

tls2's lead is dead: the nodes are the story. fac2 spends a reproducible third of
its wall in a convex-MINLP auto-route that certifies nothing and hands back.

Two corrections to the issue's own text while reproducing:

* **tls2 is not deterministic on this path.** The issue says "node counts are
  deterministic and match the earlier panel exactly". Measured over six solves:
  197, 227, 357, 359 nodes, and status `feasible` (not `optimal`) at 60 s. Any
  tls2 A/B has to treat its node count as a distribution.
* **The #1059 "should be impossible" warning does not reproduce** on the current
  tree. What fires on fac2 is the *upstream* guard, every run:
  `OA: certified lower bound 331845337.44 is above the incumbent 331845161.42 by
  more than rounding`. That is the same bound inversion
  `_merge_route_and_fallback`'s docstring already attributes to `oa.py`
  (`_certified_bound_inverted`); the fix is in place and working — OA now
  withdraws its own certification, so `_gap_is_closed(route)` is False and the
  merge-level warning can no longer fire. The final fac2 answer is `optimal`
  331837498.18 with a bound below it, correct and certified. **The OA bound
  inversion itself is still live** (OA computes a "certified" lower bound ~7839
  above the true optimum) and is a §1 item for its own issue, not a perf one.

### 66.6 What shipped

Instrumentation only, both pure §6 observability with nothing feeding back into
any search:

* the native spatial kernel's `root_bound` / `root_gap` / `root_time` and its
  `tree/nodes`, `tree/lp_solves`, `tree/uncertified_nodes`,
  `tree/undecided_nodes` counters (§68.4 is what it bought);
* the MILP driver's dive outcome funnel — `DiveRuns`, `DiveSteps`,
  `DiveHitIntegral`, `DiveAbandonedInfeasible`, `DiveExhaustedSteps` — which is
  what turned "the dive fired and repaired nothing" into "every run dies on an
  infeasible LP after ~8 of 29 fixes" (§68.2), two findings that call for
  opposite fixes.

No performance change is claimed, and none shipped: every candidate fix was
falsified by measurement before implementation, or (§68.3) after implementation
and before shipping.

## 69. #1236 the GMI separator deleted terms from a cut's LHS — a certified false `optimal` (2026-09-16)

§68 diagnosed the node-count tail. Reproducing its fac2 row found something
worse underneath: the in-house Rust MILP driver returns a **certified false
`optimal`**, 7839 above a point feasible for the very problem it was handed.
`incorrect_count` class, §1, zero slack.

### 69.1 Reproduction, reduced to no MINLP and no OA

The OA master captured from `fac2` is now
`python/tests/data/oa_masters/fac2_master0.npz` (418 x 67, 12 integers) with a
witness `z_star` verified feasible at **331837498.17693394**. Replayed through
`milp_simplex.solve_milp`, three engines on the identical problem:

| backend | status | objective | nodes |
|---|---|---:|---:|
| **in-house simplex** (`auto`) | optimal | **331845337.44** | 27 |
| POUNCE | optimal | 331837498.50 | 99 |
| HiGHS | optimal | 331837498.18 | 1 |

### 69.2 Root cause

`lp/gomory.rs::separate_gomory_cols` builds `Σ ψ_j x̃_j ≥ 1` with `ψ_j ≥ 0`,
`x̃_j ≥ 0`, and removed terms from the LHS two ways — snapping `ā_j` to the
nearest integer within `SNAP_TOL` (which zeroes a *continuous* column's `ψ`),
and `if psi.abs() <= tol { continue }` — charging **nothing** to the rhs.
Removing a nonnegative term from the LHS of a `≥` is a **strengthening**, so the
cut can exclude feasible integer points.

Harmless while `x̃` is O(1), which is every binary — which is presumably all it
was exercised on. On this master the two dropped terms sat on continuous slacks
with `u = 1e20` and `x̃ ≈ 7e7` / `2.3e8`, so coefficients of ~1e-10 were worth
**0.4735 and 0.025 against a rhs of 1**. Root cut #1 is violated at the witness
by **-1.739e-2**; the driver then fathomed the subtree holding the optimum
*correctly for the problem it was searching*, and certified.

The module header's justification for snapping — that it "collapses the flip
error" — is false. The flip is in `f_j`; `ψ(f)` is continuous with `ψ → 0` at
both `f → 0` and `f → 1`, so a coefficient straddling an integer gives a
near-zero `ψ` either way. Header corrected.

Same family as the `INF`-sentinel note in CLAUDE.md: reasoning about a
coefficient's magnitude instead of the bound it multiplies. `1e20` is not
infinity, and `1e-10 x 2.3e8` is not negligible.

### 69.3 The fix, and the three arms rejected

A tiny term may leave the LHS only as a **relaxation**: its maximum over the box
`ψ_j·(u_j − l_j)` is charged to the rhs, and only when that product is itself
`<= tol`. An unbounded range means the term cannot move, so it is kept exactly.
Bounds are tested against the `1e20` sentinel directly, never through a product.
`substitute_slacks_to_structural` in the driver already applied this rule
correctly; the separator was the inconsistent one.

Rejected, each on measurement:

* **charge `ψ·range` whenever the range is finite** — over-weakens at the tests'
  `tol=1e-7`; breaks `gmi_cut_valid_when_integer_var_has_fractional_bound`
  ("cut must separate vertex").
* **keep tiny exact coefficients but count them in the dynamism gate** — sound,
  all tests pass, but the separator then refuses nearly every cut on a big-M
  master: the rsyn0830m master goes **6408 -> 17804 nodes**. Sound-but-harmful,
  the `DISCOPT_CUT_INHERIT` rule. Tiny coefficients kept exactly are therefore
  excluded from the dynamism gate; the cut is exact either way, and where a
  bound-based cleanup exists it weakens them soundly or refuses the cut.
* **keep snapping/dropping and add an rhs margin** — the margin needed here is
  ~0.5 against a rhs of 1, i.e. the cut's entire strength. §3 band-aid.

Numerically-safe GMI (Cook–Dash–Fukasawa–Goycoolea directed rounding) remains
the answer to the residual floating-point exposure on big-M models; this removes
the O(1) hole, not that.

### 69.4 Differential panel (66 in-repo instances, 20 s, both arms marker-verified)

| | OFF (pristine) | ON (fixed) |
|---|---|---|
| certificate violations (sense-aware; see §69.6) | **0** | **0** |
| **introduced by the fix** | — | **0** |
| certification lost / gained | — | **0 / 0** |
| objective drift > 1e-6 | — | **0** |
| node counts | — | 60 unchanged, 1 fewer, 5 more |
| total nodes | 4055 | 4072 (+0.4 %) |

`fac2` goes **39 -> 0 nodes** end to end and certifies in 1.4 s instead of 20.2 s,
matching the MINLPLib reference to 7e-11. The five instances that cost nodes are
+2 to +24 (`tls2` 75 -> 99 is the largest). Cert-clean and node-neutral; the
change ships as a correctness fix, not on this column.

Each arm asserts its own identity before measuring: the captured master is a
false `optimal` on the pristine separator and correct on the fixed one, so an arm
that loaded the wrong `.so` fails instead of quietly measuring the other arm
(CLAUDE.md §8).

### 69.5 Blast radius

Every caller of the separator: the driver's root cut loop (so every in-house MILP
solve with `gmi_cuts` on, including `_LEGACY_CUT_PROFILE`) — OA masters,
GDP-LOA, `_relax/milp_relaxation.py`, `partition_selection.py`, AMP via
`MilpRelaxationModel`, RINS/RENS sub-MIPs — plus **`bnb/convex_kernel.rs`'s
per-node separation** and the Python B&B route through `gomory_cuts_py`.
Lagrangian and Benders pin `backend="simplex"`. Top-level pure LP/MILP is routed
to HiGHS (`DISCOPT_LP_MILP_BACKEND`), so a user's own MILP was not exposed; the
MINLP paths were.

This is why "route the OA master to HiGHS" (`lp-milp-highs-routing-plan.md`
Stage 2) was not an acceptable substitute for the fix: it reaches neither the
convex kernel nor the pinned Lagrangian/Benders callers.

### 69.6 RETRACTED — `syn05hfsg` is not a second defect; the panel check was sense-blind

§69.4 originally reported one bound-above-incumbent violation in each arm
(`syn05hfsg`, by 2.757) and called it pre-existing. **Both readings were wrong,
and the error was in the instrument, not the solver.**

`syn05hfsg` is a **MAXIMIZE** model (`O0 1` in its `.nl`; 4 of the 66 in-repo
instances are). For a maximize the dual bound is an *upper* bound, so
`bound = 840.489 >= obj = 837.732` is the **correct** orientation. The panel's
violation test applied the minimize rule (`bound > obj`) to every instance, so it
flagged every maximize instance that had not closed its gap.

Re-checked sense-aware over both recorded arms:

| | OFF (pristine) | ON (fixed) |
|---|---|---|
| bound-above-incumbent violations, sense-aware | **0** | **0** |

So the panel was fully cert-clean in both arms and §69.4's cert-clean row is
*stronger* than first reported, not weaker. `panel_1236.py` now records each
instance's sense and `panel_compare.py` tests the invariant against it.

This is the fourth instrument error in this investigation, all the same shape: a
check whose tolerance or orientation was wrong reported a clean pass (or a false
alarm) and was believed. The others were a cut evaluation that dropped the
epigraph column, a violation gate scaled by `|z*|max = 3.3e8` (threshold -0.86
against a real -0.017), and the inference from a bisect that the cuts were
invalid — later confirmed correct for the wrong reason. CLAUDE.md §6 is about
exactly this, and it cost more here than any of the solver defects did.

### 69.7 `cover.rs`: the same term-drop defect, found and fixed

The GMI audit pointed at two siblings. One is real.

**`cover.rs` — real, fixed.** `cover_cut_for_row`'s item loop skipped
`|w| <= tol` **before** the `w < -tol || !is_int[j] || bounds` validation, so a
column with a tiny coefficient was neither an item nor checked. The cover
argument ("every cover item at 1 pushes the row over `cap`") holds only if the
remaining columns cannot push it back down. Measured on
`x0 + x1 - 1e-10 y + s = 1.5` with `x0,x1` binary and `y in [0, 1e20]`: the point
`(1, 1, 5e9)` satisfies the row (2 - 0.5 = 1.5) and the emitted cover cut
`x0 + x1 <= 1` excludes it. Pinned by
`tiny_negative_weight_on_a_wide_column_is_not_skipped`, which fails on the
pre-fix separator with `cover cut excludes the feasible point [1, 1, 5e9]`.

Fixed the same way as the GMI drop: each non-item column's **minimum**
contribution over its box is charged to the capacity (raising it, which can only
make a cover harder to find), and a column whose minimum is unbounded refuses the
cut. The test is on the BOUND against the `1e20` sentinel, never on a product.

Differential panel for the cover fix alone (same 66 instances, 20 s, against the
GMI-fixed arm as baseline so the two changes are separated):

| | GMI fix only | + cover fix |
|---|---|---|
| certificate violations (sense-aware) | 0 | **0** |
| certification lost / gained | — | **0 / 0** |
| objective drift > 1e-6 | — | **0** |
| node counts | — | 62 unchanged, 2 fewer, 2 more |
| total nodes | 4072 | 4208 (+3.3 %) |

`tanksize` 1812 -> 1932 and `clay0303hfsg` 95 -> 127 pay for the refusals;
`syn05hfsg` 227 -> 215 and `hda` 7 -> 3 gain. Cert-clean, and the +3.3 % is the
price of not emitting invalid cover cuts — it ships on §1, not on this column.

**`mir.rs:242` — false positive, no defect.** The skip there sets only
`comp_near[j]`, i.e. whether to *complement* column `j` at its upper bound;
`mir_under_substitution` then iterates every column with no skip and substitutes
`y_j = x_j - l_j`. No term is deleted from any cut, so the drop pattern does not
occur. `mir.rs` has exactly two tolerance guards — this one and
`if viol <= tol { return None }`, which refuses an under-violated cut and is
sound by construction. Recorded so the audit is not repeated.

## 70. #1236 the integer-bilinear lift now has to earn its adoption (2026-09-17)

§68.1 measured that the lift is harmful more often than it helps, and §68.3
retracted the obvious gate (root-bound tightness, **anti**-correlated). This is
the gate that works, and the two items §68 left open.

### 70.1 Item B — cheap-first: measure whether the lift is needed, don't predict it

Neither candidate separator survives: root-bound tightness is anti-correlated
(§68.3) and bit width cannot split `ex1263`/`ex1266` (harmful) from
`ex1264`/`ex1265` (essential) because they are the same trim-loss family at the
same widths. What *does* separate them is simply **whether the un-lifted model
closes**, so the gate measures that.

`DISCOPT_IPX_CHEAP_FIRST` gives the un-lifted model a bounded probe before the
lift is adopted. A certified probe IS the answer and is returned; an uncertified
one is discarded whole and the lift is adopted with the remaining budget.

Entry experiment — un-lifted time-to-certify over the adopted population, 60 s:

| group | instances | un-lifted result |
|---|---|---|
| lift harmful | nvs02, nvs14, ex1263, ex1266, prob02, prob03 | certifies in 1.28, 1.00, **20.41**, 4.26, 1.98, 0.36 s |
| lift neutral | nvs10, nvs11, nvs12, nvs15 | certifies in ≤ 0.13 s |
| **lift essential** | ex1264, ex1265 | **never certifies** (full 60 s, uncertified) |

Slowest must-keep 20.41 s = 34 % of budget; next-slowest 4.26 s. `0.40` clears
the first with the rest an order of magnitude below it.

The cap is affordable because of the other half of the measurement, which
**falsified a prediction made before running it**: the expectation was that
spending 40 % of the budget would cost `ex1264`/`ex1265` their certificates.
Lifted, they certify in **1.2 s** (3425 nodes) and **2.3 s** (1883 nodes) — about
25x headroom, and unchanged at a 50 % remainder.

Result on the adopted population (the only models this gate can change): it picks
the better arm **12 of 12**, declining the lift on all six it harms and keeping it
on both that need it.

**Graduation panel (§5 regime 2, both bars on one run)** — 66 in-repo instances,
20 s, ON vs OFF:

| bar | result |
|---|---|
| certificate violations (sense-aware) | **0 / 0** |
| certification lost / gained | **0 / 0** |
| objective drift > 1e-6 | **0** |
| node counts | 62 unchanged, **4 fewer, 0 more** |
| total nodes | 4208 -> **3636 (-13.6 %)** |

`nvs02` 297 -> 3, `nvs14` 273 -> 3, `tanksize` 1932 -> 1926, `nvs07` 3 -> 1. No
instance regresses, so the flag ships **default-ON** with the `=0` opt-out and the
legacy path intact.

**One implementation trap, recorded because it produced a plausible-looking
pass.** The probe re-enters `solve_model`, and the first version guarded only
against probing recursively — not against the probe *adopting the lift itself*.
The nested solve therefore re-adopted it and the probe "certified" in 23.94 s with
the lift's own 297 nodes on `nvs02`, i.e. the gate fired, reported success, and
changed nothing. The guard now suppresses adoption inside the probe, and that
measurement is in the code comment so a regression cannot look like a pass.

### 70.2 Item C — nvs13: the candidate lever is argued dead by §68's own evidence

`nvs13`'s lift is not discarded, it is **never built**: alongside its ten integer
bilinears it carries `monomial` terms (x² on all five variables) and
`reformulate_integer_bilinear` declines the model whole. The candidate fix was
therefore extending the reform to integer *squares* — `x² = x·x` expands through
the same binary machinery.

Not implemented, and the reason is §68.3's measurement rather than an estimate.
The lift's value is an exact relaxation, and nvs13's problem is a 111 % root gap
(§68.4), so the lift looks like the obvious answer. But on `nvs02` the lift
already produces a root bound **equal to the optimum to 12 digits** and its tree
still takes 297 nodes, because the lifted feasible set is combinatorially hard,
not loosely bounded — which is precisely why item B's gate *declines* the lift
there. Extending the same mechanism to nvs13 buys the same exact-root /
hard-tree trade, and would then be declined by the gate built in §70.1.

So nvs13 needs root-bound strength **without** a lift — OBBT on the aux columns,
RLT, or the pinned-bound work of #196/#208 — which is a different subsystem and
outside what #1236 set out to diagnose. Recorded here with its instrumentation
shipped (§68.4: root gap 111 %, 0 uncertified, 0 undecided nodes) so the next
attempt starts from measurement rather than from the lift.

## 71. #1236 review round: two more term-deletions of the same shape, and a probe that solved a different problem (2026-09-17)

The #1280 review found ten items. Four were defects of consequence, and two of
those are the *same* class §69 was opened for — a guard that stopped seeing
something — reproduced inside the fix for it. Recorded here because the pattern
is now three-for-three: every time this separator was made safer, the safety was
taken out of a gate somewhere else without anyone noticing.

### 71.1 The all-tiny cut: fixing the deletion removed the refusal that covered it

`separate_gomory_cols` refuses a cut when `max_c == 0.0`. Before §69 that arm did
double duty: every tiny coefficient was *skipped*, so a cut whose coefficients
were all ~1e-12 left `max_c` at 0.0 and was refused. §69 made those terms be kept
(soundness requires it — dropping them is a strengthening) and excluded them from
`min_c` so the dynamism gate would not refuse most cuts on a big-M master. That
left `min_c = INFINITY`, and `max_c / INFINITY == 0` passes the dynamism gate
while `max_c = 1e-12 != 0` passes the emptiness gate. **The refusal became
unreachable.**

It is not a weak-cut problem, it is a false-prune problem:
`sum 1e-12 xtilde >= 1` reads as `0 >= 1` at a 1e-9 LP feasibility tolerance, so
the node is fathomed as infeasible although it contains feasible points — and
that feeds a certified bound. The driver path is shielded by
`substitute_slacks_to_structural`; the convex kernel's `substitute_slacks`
(`convex_kernel.rs:777`) drops only exact zeros, applies no dynamism check, and
would have handed it straight to the node LP.

Fixed by refusing when `!min_c.is_finite()` — exactly "no kept coefficient was
above tolerance", which is what the `max_c == 0.0` arm used to mean. Pinned by
`a_cut_whose_every_coefficient_is_tiny_is_refused`, which asserts the *spec*
(whatever is emitted must be enforceable at LP tolerance) rather than a count.

### 71.2 `snap_eligible` was read on the branch it does not describe

`tiny = psi.abs() <= tol || (integrality[j] && snap_eligible)`. The second clause
is meant to name "this integer column's `abar` sits on an integer, so under the
integer formula its psi is ulp noise". But when an integer column is pinned at a
**fractional** bound the code deliberately falls back to the *continuous* formula
(the premise for the integer strengthening fails), and there an integral `abar`
gives `psi = |alpha| / f0 >= 1` — which can be in the thousands. Calling that
"tiny" excluded it from `min_c`, so the dynamism gate stopped seeing the smallest
coefficient in the cut.

Measured on the three-column LP in
`an_integer_column_pinned_at_a_fractional_bound_is_not_tiny`: the true spread is
`2e6 / 2 = 1e6`, the gate saw `1.0`, and a `max_dynamism = 1e3` waved the cut
through. Gating on `use_integer` instead of `integrality[j]` is the one-token fix.

Note the interaction with §71.1: once the all-tiny refusal exists, this bug would
*also* have started refusing perfectly good cuts whose only coefficient came from
such a column. Two gates, one mislabel, opposite failures.

### 71.3 The cheap-first probe forwarded 2 of 47 caller options

§70.1's probe solves the un-lifted model through `solve_model` and, when it
certifies, **its result is returned as the final answer**. It shipped forwarding
only `gap_tolerance` and `max_nodes`. Everything else — `lazy_constraints`,
`abs_gap_tolerance`, both callbacks, `deterministic`, `presolve`, `cuts`, `rlt`,
`nlp_solver`, `solver` — silently vanished into `**solve_kwargs`.

With `lazy_constraints` set the probe solves a **relaxation of the user's
problem**, and on certifying returns that as a certified optimum. This is the
same failure as a false bound and arrives by a different door.

Fixed two ways, because a list of forwarded names is only as good as its last
edit:

1. Options the probe cannot honour faithfully — both callbacks, `cut_callback`,
   `lazy_constraints`, `initial_point`, `warm_start`, `decomposition_structure` —
   **decline the probe outright**, which is the pre-#1236 behaviour (adopt the
   lift) and never a wrong answer. This mirrors `_sub_blocked`.
2. Everything else is forwarded explicitly, and
   `test_the_probe_forwards_every_option_that_changes_the_answer` enumerates
   `solve_model`'s **live signature**, failing on any parameter that is not
   forwarded, blocked, or exempt *with a stated reason*. Verified non-vacuous by
   deleting one forwarded option and watching it name it.

### 71.4 `max_nodes` was spent twice, and the probe's nodes were invisible

The caller's full `max_nodes` went to the probe and then, unreduced, to the lifted
solve — so a caller using it as a work budget could get up to 2x the nodes it
asked for. The probe's nodes are now charged against it (floored at 1).

Separately `SolveResult.node_count` covers only the winning arm, so on the two
instances where the lift is *kept* the probe's search was reported as never having
happened. That is how a node-count panel credits a gate with a saving it did not
make. The losing probe's node count is now surfaced as
`solver_stats["cheap_first/probe_nodes"]`, stamped in `_stamp_layer_timing` — the
one funnel every one of `solve_model`'s 334 return sites passes through.

### 71.5 Conflations and self-inflicted breaks in the instrumentation itself

- **`root_bound=None` meant three different things** (§68's own instrument): root
  region certified empty (`+inf`), root LP decided nothing (the parent's `-inf`),
  and the search never finishing node 1 (`-inf`) all map to `None` in Python. The
  kernel now reports `root_status` naming the arm, surfaced as
  `solver_stats["root/status"]`.
- **A test that breaks when the solver gets faster.**
  `test_the_suite_does_not_claim_determinism_for_a_budgeted_exit` asserted
  `status != "optimal"` for `tls2` at 5 s. It now asserts the contract for
  whichever regime the solve lands in, and counts which arm ran — a skip would be
  the §6 no-op that reads as a pass.
- **A scale-relative tolerance on the 3.3e8 fixture**, which the fixture's own
  README forbids for exactly this reason. `1e-6 * |attained|` is **331.8**: it
  catches the original 7839 defect with a 24x margin and misses anything an order
  of magnitude smaller. Replaced with measured absolute slacks — 1.0 for the
  in-house driver (observed margin 1.7e-4) and 10.0 for the cross-backend
  comparison (POUNCE's +0.32 is the worst legitimate excess). Detection margin
  goes from 24x to ~800x.

### 71.6 The cut-density concern, measured and falsified

The review's remaining substantive claim (finding 4) was that keeping a tiny
coefficient whose range is unbounded — which §69's soundness fix requires, since
such a term cannot be charged to the rhs — makes GMI cuts **"fully dense" on
exactly the models this PR targets**, with the convex kernel's `substitute_slacks`
then expanding each tiny slack coefficient into its row's full support. The
differential panel measured node counts, not cut nnz, so it could not have seen it.

That is a plausible mechanism and it is wrong on the instance in question. Two
counters were added (`SepGomoryCutsEmitted`, `SepGomoryCutNnz` — both, because the
ratio is meaningless without its denominator) and both arms measured on the `fac2`
master, 485 standard-form columns. **Arm identity was asserted behaviourally**
rather than by a version string: the pre-§69 separator returns the known false
optimal 331845337.44 and the fixed one returns 331837498.18, so an arm that loaded
the wrong `.so` fails before it measures anything.

| arm | objective (identity) | cuts | mean nnz/cut | % of 485 cols |
|---|---|---|---|---|
| pre-§69 (unsound skip) | 331845337.44 | 3 | **35.3** | 7.3 % |
| fixed | 331837498.18 | 2 | **34.5** | 7.1 % |

Cuts got marginally *sparser*, not denser, and neither arm is within two orders of
magnitude of dense. The mechanism does not fire here for two reasons the claim
missed: on a big-M master most tiny-psi columns are **bounded binaries**, which are
still charged to the rhs and dropped; and the driver's
`substitute_slacks_to_structural` refuses a cut whose pin is unbounded
(`SubstDropUnbounded = 1` on this run), so the density-inducing cut never reaches
an LP at all.

Scope of the claim, stated rather than implied: this measures the **driver** path
on the instance the PR targets, not the convex-kernel path, where
`substitute_slacks` really does apply no cleanup. That path's exposure is now
bounded at the separator instead — §71.1 refuses an all-tiny cut before either
substitution runs, which is the case that could actually have hurt the kernel.

## 72. #1236 item B falsified by its own review: node count was the wrong metric (2026-09-17)

`DISCOPT_IPX_CHEAP_FIRST` shipped **default-ON** in §70 on a graduation panel
reporting "total 4208 -> 3636 nodes (-13.6 %), 4 fewer, 0 more, no instance
regresses". The #1280 review's finding 6 pointed out that `SolveResult.node_count`
covers only the WINNING arm, so a probe that loses is invisible. Chasing that
produced two corrections, the second of which kills the flag.

### 72.1 Retraction 1 — the −13.6 % omitted the probe's own nodes

Measured with the new `solver_stats["cheap_first/probe_nodes"]`: on the two
instances where the gate KEEPS the lift, the losing probe spent **2627 nodes
(`ex1264`)** and **938 (`ex1265`)**. The saving it was credited with was 572
nodes. So the published figure inverts: **4208 -> 7219, +71.6 %**, not −13.6 %.

This is CLAUDE.md §6 exactly, and it is the fourth instrument in this issue to
measure nothing and be believed. The tell was available and ignored: a panel
whose denominator is "nodes of the arm that won" cannot score a mechanism whose
cost is "the arm that lost".

### 72.2 Retraction 2 — the whole premise, measured in wall clock

Item B exists because the lift "is harmful more often than not over the adopted
population". Every number behind that sentence (§68.1, §70.1) is a **node count**.
Re-measured in wall clock on the same 12 instances — the complete population the
gate can change — interleaved ON/OFF, 2 reps, 60 s, pooled sd ≤ 0.26 s:

| | gate ON | gate OFF (lift adopted) |
|---|---|---|
| total wall | **81.6 s** | **7.4 s** |
| total nodes | 11474 | 12328 |
| certifications lost / gained | 0 / 0 | 0 / 0 |
| instances where this arm is faster | 1 | **11** |

An **11.1x slowdown for a 6.9 % node saving**. Per instance the lift wins by
30.3x (`ex1264`), 33.0x (`prob03`), 24.2x (`prob02`), 16.5x (`ex1263`), 10.9x
(`ex1265`); the only rows it loses are `nvs02` (3.4x) and `nvs14` (3.7x) — the
very rows in #1236's table that motivated the whole item.

**Why the metric inverted the answer.** The lifted model is a pure MILP on the
in-house Rust simplex; the un-lifted model goes through spatial B&B with an NLP
relaxation per node. The lift trades many cheap nodes for few expensive ones.
`nvs02` is the lesson in one row:

    lifted     297 nodes   0.31 s
    un-lifted    3 nodes   1.06 s

A node-count panel reads that as a **99 % improvement**. It is a 3.4x regression.

### 72.3 Disposition

Flag **defaulted OFF**, `=1` opts in. Kept rather than deleted, per the
`DISCOPT_CUT_INHERIT` precedent CLAUDE.md §5 cites for this exact situation: the
mechanism is sound (an ordinary complete solve of the original model, cert-clean
on every panel run), it is tested, and the measurement is recorded. A wider corpus
may hold a lift pathological enough to be worth a bounded premium — the MINLPLib
snapshot was not reachable from this environment. **Re-graduating it requires a
wall-clock panel**, not a node panel.

The standing lesson, which is not specific to this flag: on this solver a node
count is not a cost. Two formulations of the same model can differ by 100x in
cost per node, so any comparison BETWEEN formulations (lift vs no lift, MILP route
vs spatial route) must be made in wall clock. Node counts remain the right
instrument WITHIN one formulation, which is what CLAUDE.md §5's bound-neutral
regime uses them for.

Note this does not touch #1236's correctness content. The two separator fixes
(§69, §71.1–71.2) are independent of the flag and ship regardless.

## 73. #1352/#1355/#1356 the OA convexity false negative, and four falsified explanations of a false certificate (2026-09-19)

#1352 reported that an objective written with `dm.sum` — a PSD quadratic — was
not recognised as convex by OA, so it never got objective cuts. The fix makes OA
consult the interval-Hessian certificate and the exact-QP route. Chasing its
graduation panel turned up a **false `optimal` on `gams01`** that took four
hypotheses to place, none of which survived. This section records the fix, the
four falsifications, and one retraction of a claim published earlier in the same
work — per CLAUDE.md §4 and §11.

### 73.1 Retraction — the SCIP `.cip` evidence against our `gams01` bound was invalid

An earlier round of this work claimed SCIP exhibited a feasible `gams01` point at
**23885.441**, below our reported bound of 28274.71, and offered that as proof the
bound was false. **That claim is withdrawn.** It rested on reading SCIP's `b*/x*/i*`
variable names as `.nl` column indices. Comparing bounds column by column shows a
permutation — SCIP column 10 has ub 18.4597 where ours has 24, and its column 13 has
ub 24 where ours has 14.7446 — so those names encode SCIP's *internal* ordering
(binaries first), not the `.nl` order. No point was ever mapped correctly and the
comparison never happened.

The conclusion happens to survive on better evidence (§73.2), but the argument does
not, and must not be repeated.

### 73.2 `gams01` does report a false certificate — on the oracle, not on SCIP

`minlplib.solu` gives `=best= 21380.20059` and `=bestdual= 2355.887174`. Our
reported bound of **28274.712715258527** is above the best known *primal* and 12x
the best known *dual*, so it is false by either reading. Our own solver agrees:
at TL=600 the same instance returns `feasible`, bound **949.56**, gap 96.6 %, 5217
nodes. Nothing about 28274.71 is a bound.

Three properties place it out of scope for this PR:

* **Pre-existing.** It reproduces with all four of this PR's flags OFF at TL=29.5:
  `optimal`, bound == objective == 28274.712715258527, nodes = 31.
* **Flag-independent.** It appears in the baseline arm, so no flag here causes it.
* **Load-dependent.** 14/14 solo repetitions at the same deadline were bit-identical
  and *clean* (63 nodes, bound 562.699). It needs a loaded machine to appear, which
  is why it shows up in a panel and not in a single run.

### 73.2.1 The mechanism, confirmed — a failed relaxation is pruned as "dominated"

> **Partly retracted — read §73.2.2 first.** The mechanism described below is real
> and re-confirmed. The conclusion this section draws from it ("`gams01` certified
> false", "a pre-existing P0-class correctness defect") is **withdrawn**: on the
> default path `gams01` issues no certificate at all. §73.2.2 carries the
> measurement, the four compensating guards that explain it, and the corrected
> disposition.

`process_evaluated` step 1 in `crates/discopt-core/src/bnb/tree_manager.rs` prunes
any node with `local_lower_bound >= cutoff_value()` **before** any `bound_trusted`
check. A node the orchestrator sentinelled (1e30) because its relaxation *failed*
therefore prunes as soon as an incumbent exists — `1e30 >= incumbent` is true — and
nothing records that its subtree was never bounded. `update_global_lower_bound` then
finds no Pending/Evaluated node left, takes the `min_lb == INFINITY` branch, and sets
`global_lower_bound = incumbent_value`. The search reads as closed and the incumbent
is certified.

This is no longer a hypothesis. A four-node probe on `TreeManager` reproduces it with
no model, no load and no flags — root branches, one child returns a trusted
integer-feasible point (incumbent 5.0), the sibling returns the 1e30 sentinel:

    PROBE pruned=1 fathomed=1 incumbent=5 glb=5 unresolved_floor=inf bound_unresolved=false

`pruned=1` is the sentinelled node going out as "dominated"; `unresolved_floor=inf`
and `bound_unresolved=false` say nothing was recorded about the unexplored subtree;
`glb=5` is the collapse. The tree certifies 5.0 while a subtree that was never bounded
could hold anything. `gams01` is load-dependent only because *relaxation failures* are
— the defect itself is deterministic.

**Why the obvious fix is wrong.** The same 1e30 sentinel carries a second, unrelated
meaning: a `lazy_constraints` cut or an `incumbent_callback` veto rejecting an integer
point (#1038). For that case pruning is correct — the point really is excluded. The
Rust layer cannot tell the two apart, and the in-tree comment records that widening
`trusted` to cover it cost `m3` its certificate for no soundness gain. So the fix has
to separate the two meanings at the PyO3 boundary (a distinct "excluded by callback"
signal on `NodeResult`) rather than reinterpret the sentinel — a change to the
orchestrator interface plus its own §5 panel.

**Disposition: not fixed in this PR.** It is a pre-existing P0-class correctness
defect, independent of #1352/#1355/#1356, and the fix touches the Rust/Python node
interface. Folding it in would mix it with three unrelated fixes against the "keep PRs
scoped" rule. It is recorded here with a reproduction so it can be picked up directly.

### 73.2.2 Retraction — §73.2.1's headline claim ("`gams01` certified false") is withdrawn

**Retracted, 2026-09-20.** §73.2.1 closes by calling the sentinel prune a defect that
certifies `gams01` falsely and labels it "a pre-existing P0-class correctness defect".
The *mechanism* it describes is real and is re-confirmed below. The *consequence* is
not: on the default path `gams01` issues no certificate at all.

    gams01: status=feasible obj=28274.7 bound=595.83 gap_certified=False
            t=60.2s  ref_best=21380.20  ref_dual=2355.89

The reported bound (595.83) is far below the best known primal (21380.20), and
`gap_certified` is False. Nothing is over-claimed. §73.2.1 inferred an end-to-end
false certificate from a probe run against `TreeManager` in isolation and never
measured the default path; that inference was wrong and is withdrawn. (CLAUDE.md §11.)

**Why the isolated probe does not imply a false certificate.** Every orchestrator path
compensates for the Rust behaviour before it can reach a `SolveResult`, and there are
four of them, each with its own vocabulary:

| path | compensation |
|---|---|
| main MINLP sweep (`solver.py:15109`) | sets `_nonrigorous_fathom`, floors `_taint_floor_internal` at the node's pop-time bound; the reported bound becomes `min(frontier, taint_floor)` |
| `_solve_nlp_bb` | sets `_unconverged_fathom` and clears `_gap_certified` |
| `_solve_milp_bb` | clears `_gap_certified` alongside the sentinel write (`:25619`/`:25624`) |
| `_solve_miqp_bb` | clears `_gap_certified` alongside the sentinel write (`:26431`/`:26460`) |

**Corrected disposition: a latent unsoundness in the Rust tree, masked by four
duplicated Python guards.** That is a weaker claim than §73.2.1's and a real one. The
tree's own `global_lower_bound` is not a sound dual bound in isolation; it is sound
only because four separate callers each remember to distrust it. A fifth caller, or
one of the four losing its guard in a refactor, is a false certificate with no
remaining defence.

**Two further corrections to §73.2.1's analysis.**

1. It located the defect only at `process_evaluated` step 1. The upstream half is
   `import_results` (`tree_manager.rs:501`):

       node.local_lower_bound = result.lower_bound.max(node.local_lower_bound);

   `max()` is justified in-comment as "the tighter (larger) one is the sound choice" —
   true only when *both* operands are valid bounds. The `1e30` sentinel is not a bound,
   so this installs a non-bound **as** the node's bound. Step 1 then prunes on it. The
   sentinel never needed to be "reinterpreted"; it should never have become
   `local_lower_bound` in the first place. Note `import_results:518` already knows this
   (`bound_trusted` excludes the sentinel) — the value is distrusted for promotion to
   the incumbent one line after being trusted as a bound.

2. It claimed the fix "has to separate the two meanings at the PyO3 boundary (a
   distinct 'excluded by callback' signal on `NodeResult`)" as if that distinction had
   to be invented. It already exists on the Python side: #748 (`solver.py:16345-16360`)
   deliberately records a callback rejection as `_nonrigorous_fathom` **without**
   touching `_taint_floor_internal`, precisely because a veto legitimately excludes the
   region while a failed relaxation does not. The work is to *communicate* an existing
   distinction across the boundary, not to derive one.

### 73.3 Falsified — the convex-quadratic objective bound is not live on `gams01`

`_convex_objective_lower_bound` in `python/discopt/solver.py` mixes a *model*
gradient with a *true* objective value:

    grad = H @ x_hat + g   # gradient of the constant-Hessian quadratic MODEL
    fx = f(x_hat)          # value of the TRUE objective

which is unsound the moment the true objective is not that quadratic. On `gams01`
it is not: the probe measured `max|H(a) - H(b)| = 3.419004e+02` over sampled points,
so the objective is convex but **non**-quadratic. The mechanism is nevertheless not
the culprit, because the gate correctly rejects it: `_objective_is_convex_quadratic`
returns **False** (the term classifier reports `general_nl: 340`), so
`_use_convex_obj_bound` is False and the code never runs. Hypothesis killed by its
own entry experiment.

### 73.4 Falsified — the route/fallback merge contributes nothing

`_merge_route_and_fallback` was the second suspect. In 14/14 clean runs the route
returned `{'status': 'unknown', 'objective': None, 'bound': None, 'bound_valid':
False}`, so it contributes no bound to merge. Killed.

### 73.5 Falsified — the OA `CUTOFF` bound promotion is unreachable here

The third suspect was the `SolveStatus.CUTOFF` branch in `solvers/oa.py`, which
promotes `master_objective_cutoff` to a bound. That branch is live only under
`mip_nlp_profile == "shot"` with gurobi; on this path `master_objective_cutoff` is
None. Killed.

### 73.6 Retraction — `watercontamination0202` was not a false certificate

An earlier note in this work recorded discopt falsely certifying
`watercontamination0202`. **Withdrawn.** The grep that produced it matched
`watercontamination0202r`, whose reference is 97.90446 against our 97.90444 —
inside tolerance. There was no violation.

### 73.7 `DISCOPT_FARKAS_RAY_CLEANUP` graduates (#1355)

The §5 panel: 990 rows, **7346 certificate checks**, 198 instances x 30 s, the two
arms differing only in this flag.

| | cleanup OFF | cleanup ON |
|---|---|---|
| certified instances | 97 | **100** |
| total wall, all instances | 3362.6 s | **3293.8 s** |
| bounds above their reference optimum | **1** (`gams01`) | 0 |
| certification regressions | — | 1 (`gams01`) |

Both §5 bars are met. The single "regression" is `gams01` losing a certificate it
should never have had (§73.2) — with the cleanup OFF that arm is the one row in
7346 checks that reports a bound above its reference optimum. Losing it is the fix.

Graduated **default ON**; `=0` opts out and the legacy path is untouched. Verified
on a §8 import tree built from the worktree (asserted `discopt.__file__` and a
`_rust.abi3.so` differing from the pre-flip build), three arms of the captured OA
master:

| `DISCOPT_FARKAS_RAY_CLEANUP` | status | MILPs | bound |
|---|---|---|---|
| unset | optimal | 31 | 0.0031842969 |
| `=1` | optimal | 31 | 0.0031842969 |
| `=0` | feasible | 52 | 0.0019696441 |

Unset is bit-identical to the opt-in arm and materially different from the opt-out,
which is what makes this a test of the *default* rather than of the flag.

### 73.8 A §8 incident, recorded because it nearly published a wrong result

A local `pytest` run in the `discopt-1352` worktree reported the failing CI test as
passing. It was importing `discopt` from **`/Users/jkitchin/projects/discopt`** —
the main tree — because `site-packages/discopt.pth` points there and nothing in the
worktree overrides it. The "it passes locally" inference was withdrawn and the run
repeated on a verified tree. This is the second time in this repository that a
worktree measurement silently ran against the main tree; CLAUDE.md §8 exists for it,
and the rule that caught it is *assert `__file__` **and** a version marker* — here,
post-merge markers (`_relax/scaling.py` absent, `_relax/module_status.py` present).

### 73.9 Re-verifying the six certificate flips at a longer limit

The first #1360 graduation panel ran at a 30 s limit and showed six instances whose
certificate differed between arms. Six flips over 198 instances would be the
`DISCOPT_CUT_INHERIT` signature — cert-clean but not net-positive — so before
graduating anything the six were re-run at **180 s**, interleaved, two reps, on the
§8-verified import tree (`discopt.__file__` under `pytree3/`, post-merge markers
asserted). A flip that disappears when the clock is loosened was never a flag
effect; it was the arm running out of time.

Arms are cumulative, so each adjacent pair isolates one flag — `(convexity
certificate, scaled NLP tol, Farkas cleanup, route gate)`:

| arm | flags | isolates |
|---|---|---|
| B0 | 0,0,0,0 | baseline |
| T | 0,1,0,0 | B0→T = `DISCOPT_OA_NLP_SCALED_TOL` |
| H | 0,1,1,0 | T→H = `DISCOPT_FARKAS_RAY_CLEANUP` |
| J | 0,1,1,1 | H→J = `DISCOPT_CONVEX_ROUTE_SYNTACTIC_OBJECTIVE` |
| K | 1,1,1,1 | J→K = `DISCOPT_OA_CONVEXITY_CERTIFICATE` |

`EXECUTED_RUNS 60`, `EXECUTED_COMPARISONS 10`, `INCUMBENTS FAILING VERIFICATION:
none` (CLAUDE.md §6 — the probe prints its own executed counts and exits non-zero at
zero).

| instance | B0 | T | H | J | K | verdict |
|---|---|---|---|---|---|---|
| `clay0203m` | ✓ | ✓ | ✓ | ✓ | ✓ | wall artifact — all arms certify, 127 nodes, bound 41573.26250280856 identical |
| `p_ball_10b_5p_3d_m` | ✓ | ✓ | ✓ | ✓ | ✓ | wall artifact — 1751 nodes, bound 44.004217 identical; the instance *needs* 53–54 s, so a 30 s limit could never have certified it in any arm |
| `tls2` | SPLIT | ✓ | ✓ | SPLIT | SPLIT | **not attributable** — the same arm disagrees between reps (rep 1: all five certify; rep 2: B0/J/K do not). Run-to-run nondeterminism, which is exactly what the second rep exists to expose (§9) |
| `m7_ar25_1` | ✗ | ✗ | ✓ | ✓ | ✓ | **real, and it is the Farkas flag** — the step is T→H. B0/T run the full 180 s to 9619/9705 nodes and end `feasible`; H/J/K certify in 4.4 s at 0 nodes |
| `watercontamination0303r` | ✓ | ✓ | ✓ | ✓ | ✓ | wall artifact — 257 nodes, bound 424.544103877176 identical |
| `QPLIB_10056` | ✓ | ✓ | ✓ | ✓ | ✓ | wall artifact — 3635 nodes, bound -33.860171026798085 identical |

**Result: not one flip is attributable to `DISCOPT_OA_NLP_SCALED_TOL` (B0→T) or
`DISCOPT_OA_CONVEXITY_CERTIFICATE` (J→K).** Four of six are wall artifacts, one is
run-to-run noise, and the single reproducible flip is won by the Farkas cleanup,
which §73.7 had already graduated on its own 198-instance panel.

**Retraction (§11).** The first panel's reading of `m7_ar25_1` — "arm J certifies in
4.44 s at 0 nodes, arm K takes 30.27 s and 953 nodes and ends `feasible`, so the
convexity certificate costs this instance its certificate" — is **withdrawn**. At
180 s, K is bit-identical to J (0 nodes, 4.4 s, bound 143.58499999999148) in both
reps. The 953-node K run was load-dependent, not a flag effect; it was published
from a single uninterleaved 30 s arm and should not have been.

**Disposition.** Both flags ship default-ON with a `=0` opt-out, which is what the
code already does (`oa.py:1554`, `_relax/convexity/certificate.py:129`). The §5
net-positive bar is carried by the measurements on the class each flag targets — the
#1352 K=6 model (72 MILPs / `feasible` → 17 MILPs / `optimal`) and `port-12-3-2`
(`feasible` at 30 s → `optimal` in 1.22 s) — and this panel supplies the other half
of the gate: cert-clean, with no instance regressing and no incumbent failing
independent feasibility verification. Neither flag is left pending, which is the
#1345 rule this PR is bound by.

### 73.10 Falsified — the `test_issue_1066` CI flake is not the wall, it is a race

`test_the_single_tree_stops_when_its_own_bound_certifies_the_incumbent` went red
intermittently on Linux CI during #1360 and is unrelated to #1352/#1355/#1356 —
both PR flags are bit-identical on it (3.4 s, 73 restarts, `converged_early` True
with `DISCOPT_OA_MASTER_GAP_SCALED` and `DISCOPT_FARKAS_RAY_CLEANUP` each at `0`
and `1`). Recorded here because two published explanations were wrong and the
measurement that killed them is worth keeping.

**Retraction 1 (§11).** The fixture's docstring claims the certificate "becomes
available early and the separator does not stop". Measured per check-in on macOS:

    restart 61..72   gap 9.76e-01 .. 9.91e-01   (9760x the 1e-4 tolerance)
    restart 73       gap <= 1e-4, the early exit fires

The gap does not close because the dual bound rises — `lb` creeps 0.005999 →
0.006999 across those twelve restarts. It closes because the *incumbent* drops,
0.2927 → 0.008, when the separator finally accepts the all-eight-open assignment
at restart 73, ~2 restarts before it runs dry. (The docstring's "four units at
`x = 0.5`" is also wrong: that sums to 2.0 against a demand of 4.0. The optimum
is all eight open at 0.5, objective 0.008.)

**Retraction 2 (§11).** The flake was published in this PR as a contention
lottery at the 60 s wall, from the job slowing 830 s → 1237 s (1.49x) when main
added ~86 tests. A guard separating "cut short" from "asked and declined" passed
on CI while the run still failed, so those runs were never truncated. Withdrawn.

**The mechanism.** The Linux failure, with the diagnostic in place:

    reason='optimal', restarts=66, terminated=False, converged_early=False,
    bound=0.007999999995733842, objective=0.00800000154522579

`reason='optimal'` means the separator ran dry on its own at 66 restarts, and the
final bound and objective *do* satisfy the gap (1.9e-7 against 1e-4). The
certificate existed; no check-in ever saw it. The early exit is consulted only at
**restart** events (`milp_highs.py:624`), and the last tree ends without
requesting a cut — so **convergence discovered in the final tree is structurally
unobservable to the early exit**. macOS passes only because the good incumbent
lands at restart 73 with two restarts left to see it. The test asserts that
convergence happens at least one restart before the end: a race, with which
symmetric assignment the master reaches first differing across HiGHS builds.

**Also ruled out, each by measurement.** HiGHS thread nondeterminism (invariant at
`threads` 0 and 1; at 2 and 8 the route abandons `lp_nlp_bb` entirely — answer
still 0.008 but `mip_nlp_trace` is None, which makes the test die with
`TypeError` rather than a named failure, same at `time_limit` 4 s and 5 s).
Dependency drift (green and red runs installed identical versions). A knife-edge
on gap *precision* — falsified outright: the gap is 9760x tolerance one restart
before it fires. `terminate_polls == restarts == 73`, so the documented 1 s
interrupt poll never fires on this master at all, because `milp_highs.py:623`
resets its clock on every restart and restarts here are ~49 ms apart.

**Two repair attempts, both falsified.** Seeding the known optimum via
`initial_point` does not help — that seeds the NLP start, not the incumbent; the
minimum gap seen while running stays 0.976 and the exit fires at restart 77 of 77.
Lowering the demand so the master reaches the optimum early does not help either:
at demand 3.0/2.0/1.0/0.5 the run ends `reason='optimal'` with
`converged_early=False` (39/98/190/132 restarts), because the optimum is
all-eight-open regardless of demand. Of the five variants only the shipped
demand=4.0 fires at all.

**Disposition.** Pre-existing, owned by #1066, not folded into #1360 — the test
was restored to its `main` state there on the owner's call. Fixing it means a
fixture in which the separator provably outlives the certificate, which neither
attempt above achieved, or accepting that the final tree's convergence is never
observed. Note that "fixing" the latter by consulting after the loop would be
wrong: nothing stopped early, so reporting `converged_early` would be false.

### 73.11 Retraction — §73.10's disposition was wrong on both counts

§73.10 concluded two things that later measurement falsified. CLAUDE.md §11
requires retracting one's own published claims in writing, so both are withdrawn
here, and the PR #1360 body carried the first of them and has been corrected.

**Retraction 1 — "pre-existing, not folded into #1360".** Withdrawn. The failure
*is* caused by #1360. The evidence §73.10 rested on was an absence (the test also
looked marginal on `main`); the evidence against it is a presence: `1066` fails in
0 of 8 recent `main` CI runs and 4 of 5 on the branch. A subprocess A/B over the
branch's four flags, run interleaved under a load gate (load 2.60, two repetitions,
identical both times), isolates a single one:

| arm | restarts | lazy cuts | mipsol calls |
|---|---|---|---|
| `DISCOPT_OA_NLP_SCALED_TOL=0` (main's behaviour) | 75 | 223 | 354 |
| `DISCOPT_OA_NLP_SCALED_TOL=1` (graduated in #1360) | 73 | 228 | 347 |

`DISCOPT_OA_CONVEXITY_CERTIFICATE`, `DISCOPT_FARKAS_RAY_CLEANUP` and
`DISCOPT_CONVEX_ROUTE_SYNTACTIC_OBJECTIVE` are bit-for-bit no-ops on this fixture;
setting only `DISCOPT_OA_NLP_SCALED_TOL=0` reproduces main's trajectory exactly.
The #1356 tolerance changes which fixed-NLP incumbents the separator accepts, which
moves the master by two restarts — enough, on Linux, to carry the good incumbent
past the last restart that could observe it. The flag is not at fault and is not
being retreated from: it graduated on its own panel, and every arm above returns
the same certified optimum 0.008.

**Retraction 2 — "consulting after the loop would be wrong".** Withdrawn, and it
was hiding a real defect. The claim conflated two different facts: that nothing was
*cut short*, and that nothing was *seen*. Only the first justifies withholding
`converged_early`; the second was never justified at all. Check-ins were raised
only at restart and interrupt events, and a master stops restarting exactly when
its separator falls silent — which is when the incumbent has become good. So
convergence reached inside the **final tree was structurally unobservable**: the
certificate existed and nothing was ever allowed to look at it. Linux CI printed
that state verbatim — `bound=0.007999999996` against `objective=0.008000001545`, a
1.9e-7 gap against a 1e-4 tolerance, reported as `converged_early=False`.

**The fix (#1360).** `solve_milp_with_lazy_cuts` raises one post-loop check-in with
`context="final"` when the tree finishes on its own, and its answer is **ignored** —
there is nothing left to interrupt, and honouring a stop there would report a
completed solve as one we cut short (§73.10's instinct, kept). OA separates the two
facts: `converged_early` still means the certificate *stopped* the master, and the
new `converged_observed` means a check-in *saw* it. Status and `termination_reason`
are untouched, so the change is bound-neutral (§5 regime 1). Measured on the
fixture, varying only the demand:

| demand | restarts | `converged_early` | `converged_observed` | reason | objective |
|---|---|---|---|---|---|
| 0.5 | 132 | False | **True** | optimal | 0.008 |
| 1.0 | 190 | False | **True** | optimal | 0.008 |
| 2.0 | 98 | False | **True** | optimal | 0.008 |
| 3.0 | 39 | False | **True** | optimal | 0.008 |
| 4.0 | 73 | True | True | gap_tolerance | 0.008 |

The four `False` rows are the previously invisible certificates. Which row a run
lands on is scheduling, not a property of the solve — so the end-to-end test now
asserts `converged_observed`, the guarantee the exit actually owes, and accepts
either terminal reason. That is a re-pointing, not a weakening: the test still
pins `status == OPTIMAL`, the objective, and `bound <= incumbent`, which is what
the `rsyn0820m02m` regression it exists for would violate. The stop path itself
keeps deterministic coverage in
`test_a_callback_that_says_stop_stops_the_loop_and_says_so` and the
`_lp_nlp_bb_exit_status` unit tests.

**Still open, not fixed here.** ~~`terminate_polls == restarts` on this master, so
the 1 s in-tree interrupt poll never fires: `milp_highs.py` resets `last_poll` at
every restart and restarts are ~49 ms apart. That is a dead clock on any
frequently-restarting master, and it is a separate defect from this one.~~

**RETRACTED 2026-09-20 (CLAUDE.md §11) — the claimed defect is not real.** The
observation (`terminate_polls == restarts`; `last_poll` is reset at every
restart, `milp_highs.py:633`) is correct. The *inference* is not. The invariant
the hook is owed is not "the interrupt arm fires" — it is **"the hook is
consulted at least every `terminate_poll_s`"** — and the reset is what makes the
two arms compose to deliver exactly that: a restart *is* a consultation, so
restarting the interval from it is what a rate limiter should do. Not resetting
would only add a redundant second consultation right after each restart. Frequent
restarts therefore mean the hook is consulted *more* often than the contract
promises, not less.

Entry experiment: `scripts/entry_poll_clock_cadence.py`. A recording
`terminate_callback` that never stops, `terminate_poll_s=1.0`; "gap" is the time
between consecutive consultations of *any* context, including start→first and
last→exit. 119 consultations over five arms:

| arm | wall | restarts | `interrupt` polls | max gap |
|---|---|---|---|---|
| knapsack, cut every incumbent | 30.0 s | 67 | **1** | **1.001 s** |
| market split 4x30, cut every incumbent | 25.0 s | 1 | 23 | 1.303 s |
| market split 6x50, one long tree, no cuts | 25.0 s | 0 | **22** | **1.756 s** |
| knapsack, no cuts | 0.08 s | 0 | 0 | 0.075 s |
| knapsack, 3 cuts | 0.14 s | 1 | 0 | 0.071 s |

The claim is about a *mechanism*, so the test is differential: if the restart
reset starved the hook, restart-heavy arms would show the larger gaps. They show
the **smaller** — 1.001 s at 67 restarts against 1.756 s at zero. That is the
opposite of the predicted direction, and row 1 is the design working: 67 restarts
carried the run at ~450 ms cadence and the single interrupt poll is the backstop
covering the one stretch where restarts went quiet for a second. The two bottom
rows poll zero times because the whole solve is shorter than one interval —
nothing to report, not a starved hook. No code change.

**A second, real finding, separate from the retracted one.** The probe's first
kill criterion was a bare "max gap > 1.5x `poll_interval` on any arm", and it
*tripped* — at 1.80 s, on the arm with zero restarts, where the claimed mechanism
cannot be operating. The criterion was measuring the wrong thing (it has since
been replaced by the differential test above), but the number it surfaced is
real: **the hook's worst-case resolution is ~1.8x `terminate_poll_s`, not ~1x.**
HiGHS offers `kCallbackMipInterrupt` when it reaches one, not on a timer, so
every gap is `poll_interval` + time-to-next-callback. The docstring said "that
interval is the hook's real resolution and a caller budgeting by it should size
its window accordingly"; it now states the ~2x factor, because a caller that read
"1 s" as a bound and sized a progress window at 2 s would have had two samples
where it planned for four. That is a documentation fix, not a behaviour change.

The original `rsyn0820m02m` motivation for the in-tree poll stands and is
confirmed by row 3: with no restarts at all, the interrupt arm is the only thing
speaking, and it fired 22 times.

## 74. #1658 POUNCE `tol*sigma` and the HiGHS OA master: one falsified hypothesis, two measurements (2026-10-05)

#1658 reported two performance regressions between `11679030` and `cb4b7d4e`.
Measurements here are on a 4-core cloud container, so absolute wall times run
slower than the report's.

### 74.1 Falsified: "the primal residual stalls at roundoff"

The issue attributed the 16 → 59 iteration jump on its 10-flow blending LP (a
contract row tight at every feasible point, `sigma = 2**-7`, engine `tol =
7.8e-11`) to `tol*sigma` tightening the *primal* test. The engine's own iterate
trace refutes it. From iteration 15 on, the primal residual is 1–2e-11 and dual
infeasibility is ~7e-13, both under the engine `tol`. What does not converge is
**complementarity**, which stalls at ~5e-9 in engine units because the engine
recomputes it from the true slack (`eps * |activity| * |z|`). A tolerance scan on
the scaled problem confirms this: `tol = 1e-8` → 16 iterations (complementarity
4.65e-9), `1e-9` → 26, `2e-10` → 33, `7.8e-11` → 59, `1e-10` → 77. The 43 extra
iterations bought nothing: caller-unit complementarity was 6.6e-7 at the end
against 6.0e-7 at iteration 16.

Fix (`convex_ipm_pounce._solve`): run at the caller's `tol`, and re-run at
`tol*sigma` (warm-started) only when the mapped-back residual fails
`caller_unit_converged`. That test is primal absolute; dual infeasibility and
complementarity are measured against `tol * max(1, |c|, |Px|, |y|, |z|)`, the
#1384 guard's yardstick. Results:
- Blend LP: 59 → 16 iterations, and 18 → 16 without the contract row.
- The #1537 cases (`k/2*j**2`, k = 6400 and 1e6) still take the re-run, pinned by
  `test_1658_pounce_tol_and_oa_master.py`.
- All 15 `test_1537_pounce_objective_scale.py` cases pass.

### 74.2 The OA master: per-master cost, not cuts or cutoffs

Reproduced with OA called directly on the n = 20 portfolio
(`solve_mip_nlp(method="oa", time_limit=60)`):

| model / master | masters | master time | of which #1634 cross-solve | total | certified |
|---|---|---|---|---|---|
| perspective / HiGHS | 51 | 22.0 s | 11.0 s | 24.2 s | yes |
| perspective / in-house (`auto`, retired) | 51 | 6.0 s | — | 8.2 s | yes |
| big-M / HiGHS | 61 | 58.3 s | 30.1 s | 60.3 s | **no** |
| big-M / in-house (`auto`, retired) | 81 | 19.0 s | — | 21.6 s | yes |

The HiGHS master gets the same cuts and reaches the same master count as the
in-house one (51 on perspective). Neither master is given an incumbent cutoff on
this route: the SHOT controls are Gurobi-only. The per-master cost is the
difference. The primary HiGHS solve is ~2x the in-house one, and the #1634
presolve-free cross-solve doubles it again.

Three things were tried on the captured masters and do **not** help:
- **Seeding the master with its own optimum** (`mip_start`): 0.33 → 0.36 s.
- **HiGHS options**: `mip_rel_gap` up to 1e-2, symmetry detection off, presolve
  off, and pseudo-cost reliability all came within ±25 %.
- **HiGHS `objective_bound`**: it is not a MIP cutoff. Set 0.1 % below a master's
  optimum, HiGHS still returned that optimum as `Optimal`.

A SHOT-style improving master was also prototyped and rejected (cutoff row `c'x
<= UB - delta` plus `mip_max_improving_sols = 1`). Each master dropped to ~0.06 s,
but the stopped masters' dual bound never moved. Proposals wandered, and OA's
50-iteration stall guard abandoned the loop uncertified at 72 masters.

What shipped (`DISCOPT_OA_MASTER_CONFIRM_ON_DEMAND`, default ON, `=0` restores
the old behaviour): OA asks for the cross-solve only on a master whose bound
would close the gap or close at least half of the remaining certified gap. Every
other master's bound is recorded as heuristic, never certified, so certificates
are exactly as guarded as before. Results:
- **Perspective:** 24.2 s → 14.5 s, with 6 cross-solves instead of 51.
- **Big-M:** uncertified at 60 s → certified in 15.7 s (46 masters, 6 cross-solves).

**Not restored:** the auto-routed solve still misses its #1143 decision point
(6 s of a 60 s limit) on this container and falls back. The retired in-house
master would miss it too (8.2 s). Getting OA under the decision point here would
need a per-master solve about 2x faster than HiGHS's on this class. That would
mean revisiting the `auto` retirement in `_convex_route_oa_master`, which is an
owner decision measured on its own panels, and is not something to change on
the strength of one model. `SolveResult.mip_count` now carries the route's
masters through the fallback merge, so the 6 s of OA work is no longer reported
as `mip_count = 0`.

### 74.3 #1656: the A/B corpus panel caught a regression in the first kernel fix

The #1656 kernel fix prices every McCormick-tight LP point at the posed model's
objective, because `c'x` there can be optimistic. On `(x*y - 1)**2` it was
optimistic by 7.5e-6, from 1e-6 term slack composed through `x**2 * y**2`. The
first version only priced. An A/B panel was run over the in-repo corpus:
26 instances with reference optima at 30 s, and 96 without at 20 s (base
`f6726fb` vs branch, separate worktree and venv, code identity asserted per
arm). It found one certification regression: MINLPLib `prob10`, `optimal` in 17
nodes → `node_limit` at 100 000.

On `prob10` the kernel's lift is strictly looser than the model. At node 3 it had
"certified" 2.345 on a point whose objective is 3.446. #789's final check
(kernel vs verified objective, `1e-4*(1 + |obj|)`) declined that result, and the
Python tree certified 3.4455. Priced, the kernel never accepts that point, but
its bound cannot pass the lift's optimum either, so it ran to its node limit,
and #1153 accepts a `node_limit` exit. The fix applies #789's rule at the first
such point: the pricing callback answers `"decline"`, the tree stops with
`TreeStatus::Declined`, and the Python path solves the model as before (now
declined at node 3, 17 Python nodes, as on base).

## 75. #1619 (2026-10-05): three measured outcomes

### 75.1 Falsified — a pre-reform LP bound does not pay for itself (D-17)

The factorable lift distributes products over sums. On #1619's phase-split model
(`min phi*g(xa) + (1-phi)*g(xb)`, `g` = ideal-mixing entropy plus a Margules term)
the uniform LP of the lifted model is **-16.08** at the root against **-6.12** for
the same relaxation of the model as written (optimum -0.968): `phi*g(xa)` becomes
`phi*entropy(xa) + phi*xa - 20*phi*xa**2 + ...`, and the sum of the per-term
envelopes is far below the envelope of the sum. The hypothesis "max-combining the
pre-reform LP bound per node certifies faster" was built as
`DISCOPT_PREREFORM_LP_BOUND` and measured:

| arm | issue model root bound | nodes | wall |
|---|---|---|---|
| OFF | -12.15 | 1449 | 46.8 s |
| root only | -6.11 | 1449 | 45.6 s |
| every node | -6.11 | 1215 | 60.3 s (time limit) |

Corpus panel (root-only, 206 comparisons, 20 s): cert-clean, certified 180 -> 179
(`st_e36` loses its certificate on the extra LP's time, 2/2 repeats), wall 834 ->
844 s. Retired (`flag-retirement-audit.md`). The real remedy -- relaxing the
product as written instead of distributing it -- changes the factorable reform and
needs its own entry experiment.

### 75.2 Falsified — a tighter alphaBB Hessian moves no bound (D-05)

The exact expanded-polynomial Hessian enclosure cuts six-hump camel's alpha from
(94.9, 20.5) to (46.9, 4.5), and across 87 node boxes of a `mccormick_bounds="none"`
solve the summed alpha from 2600 to 2165. Over 14 polynomial test functions x
{default, `mccormick_bounds="none"`} (28 rows, 30 s) it changed no status, bound or
certificate (nodes 6536 vs 6578, the difference one time-limited row): the alphaBB
bound never wins the per-node `max`. Retired.

### 75.3 Graduated — binary QPs to the MILP route (C-01b)

`DISCOPT_BINARY_QUADRATIC_MILP` (default ON): 39 instances, wall 84.5 s -> 16.1 s,
nodes 2065 -> 157, 0 false certificates, 39/39 certified both arms. See the audit row.

## 76. #1658 finished: the convex-MINLP route targets LP/NLP-BB, after three LP/NLP-BB fixes (2026-10-06)

§74.2 left #1658 open: the auto-routed OA still missed its 6 s decision point on
the n = 20 portfolio, because each HiGHS master is ~2x the retired in-house one.
§25.12 had already measured the alternative, `lp_nlp_bb` on HiGHS: 26/26 certified
in 30.9 s against `"oa"`'s 24/26 in 108.3 s. The route stayed on `"oa"` only
because HiGHS was then optional (§25.10/§25.11), a reason #1229 retired. Driving
`lp_nlp_bb` to graduation turned up three defects in it, each found by a
measurement and each fixed at its root.

### 76.1 The HiGHS lazy master judged offers from a stale tree

Called directly, `lp_nlp_bb` with `milp_solver="highs"` returned `feasible`
(bound 0.0058, optimum 0.01044) on the n = 20 big-M portfolio after 2 s. (An
earlier 1.0 s measurement was on the in-house master: no `milp_solver` passed.)
The master's bound had been capped at the objective of an *accepted* master
point: z integral and every linear row satisfied, master objective 0.0058, true
objective at that same point **0.0301**. The pool held perspective rows violated
at the point by 0.012, every one marked emitted.

Mechanism: within one HiGHS tree run, the improving-solution callback keeps
firing after the separator has returned cuts and requested the restart. Point A's
rows are pending, not yet added, when point B arrives. OA's separator reports
only rows it has not emitted, so it finds nothing new for B and accepts it. B
becomes HiGHS's incumbent and prunes against 0.0058. This cannot produce a false
certificate, since 0.0058 is a valid lower bound, but the master can never
certify.

Fix (`milp_highs.solve_milp_with_lazy_cuts`): an offer violating a pending row is
declined (`callback_stats["stale_offers"]`); one satisfying every pending row is
judged as before. A first version declined *every* offer from a stale tree; it
was sound but cost the perspective portfolio 854 → 2201 nodes. The targeted
version: 773 nodes, 7.5 s.

### 76.2 Absolute violation tests on scaled rows

`flay03m` with rows scaled by 10^U(-6,6) stopped after 1.9 s with its master
*optimal* at 48.9738 against an incumbent of 48.9898 (gap 3.3e-4). The accepted
master point violated an OA cut by 6.6e-7 raw, which is 1.2e-2 per unit of the
row's largest coefficient (5.5e-5). Two absolute tests let it through:
- the separator's `row·x > rhs + 1e-6`;
- HiGHS's own absolute feasibility tolerance, on copies of that row already in
  the master.

Fixes:
- **Separator** (`collect_new_lazy_cuts`): the threshold becomes `1e-6 *
  min(1, ‖row‖∞)`. That is identical for rows of norm ≥ 1 and more sensitive
  only below.
- **HiGHS lazy rows** (`_prepare_cut_row`): a row whose largest coefficient is
  below 1 is lifted by a power of two into [1, 2). The scaling is exact, so it is
  the same inequality bit-for-bit, and capped as before.

Multi-tree OA was unaffected: it adds its cuts without a violation test.

### 76.3 LP/NLP-BB adopted unverified incumbents

`portfol_roundlot` with rows scaled by 10^U(-3,3) came back `status="error"`
through the route. `lp_nlp_bb` had certified an incumbent violating row 5 by
3.0e-3 (allowed 1e-6), and the #772 false-primal guard in `Model.solve` withheld
it. The driver's `accept_incumbent` took every fixed-NLP point as-is, where
`solve_oa` screens each one with `_exit_verified_incumbent` (§`verified_candidate`,
#1537). It now applies the same screen. The best refused point is kept as an
unverified warm start, returned `feasible`, uncertified and flagged
`oa/unverified_incumbent` so the #1059 merge does not rank it (#1380). After the
fix the same instance certifies on the route, the incumbent repaired onto its
bounds by the exit gate's snap.

### 76.4 The route panel

Plain `Model.solve(time_limit=30)`, no kwargs, arms set by
`DISCOPT_CONVEX_ROUTE_METHOD` and interleaved per instance, idle 4-core container
(load ≤ 3.2). Run on the shipping code (the `ceil` lift of 76.2). Instances:
- every in-repo `.nl` the router diverts (26), at row-scale spans 0, 3 and 6
  (§25.13's protocol, seeded per file);
- the #1658 portfolio family (n ∈ {12, 16, 20, 24}, seeds 21/22, big-M and
  perspective: 16).

That is 94 instances per arm. Every incumbent was re-verified with
`verify_point`. Every bound was checked against `known_optima.toml` and against
both arms' verified incumbents: **498 checks, 0 violations, 0 errors**, and the
route fired 94/94 in each arm.

| subset | `oa` | `lp_nlp_bb` |
|---|---|---|
| all 94 | 91 optimal, 22 fell back, 342.0 s | **92 optimal, 10 fell back, 339.5 s** |
| in-repo, span 0 | 26/26, 3 fell back, 53.7 s | 26/26, 2 fell back, 74.1 s |
| in-repo, span 3 | 25/26, 4 fell back, 69.4 s | **26/26**, 3 fell back, 89.3 s |
| in-repo, span 6 | 24/26, 5 fell back, 103.9 s | 24/26, 5 fell back, 126.0 s |
| portfolios | 16/16, 10 fell back, 114.9 s | 16/16, **0** fell back, **50.1 s** |

The gain is `clay0303hfsg@3`, and no certificate is lost. An earlier run of this
panel, before 76.2/76.3, lost `portfol_roundlot@3` and showed the
`flay03m@6` regression; both are fixed above and are now tests.

**The cost, recorded:** the in-repo wall rises by ~20–30 s per span, all of it
from the six `cvxnonsep_nsig30` / `cvxnonsep_psig30` rows (each 11–15 s → 27–29 s).
Neither arm certifies those on the route; both fall back and then certify.
- `"oa"` hands over at its #1143 decision point (5 s).
- `lp_nlp_bb` runs under the #1066 progress-trend guard, which keeps a route while
  its gap shrinks.

Putting `lp_nlp_bb` on the decision point would cut real wins: the perspective
portfolio certifies at 7.5 s on a 60 s limit, and §25.11 recorded an
`rsyn0820m02m` `lp_nlp_bb` win at 39.3 s.

**Result.** `lp_nlp_bb` is the route target (`DISCOPT_CONVEX_ROUTE_METHOD=oa`
restores `"oa"`). On the issue's reproducer, n = 20 at `time_limit=60`, both
formulations certify on the route with no fallback:

| model | before | after |
|---|---|---|
| perspective | 10.6 s, via fallback | **7.5 s on the route** |
| big-M | 6.5 s, via fallback | **2.2 s on the route** |

The `syn`/`rsyn` class is not in the repository and minlplib.org is not
reachable from this environment, so the class this route exists for is covered
only by §25.11/§25.12's earlier `lp_nlp_bb`/HiGHS measurements. A `syn`/`rsyn`
panel with `DISCOPT_CONVEX_KERNEL=0` (§25.13's protocol) on the full corpus is
the check to run next.
### 76.5 Review of #1673: three blocking findings, fixed

The owner's review at `ffe3c80e` found no soundness defect and three blockers.

- **B1, the fail-before for the stale-offer guard is timing-dependent.** On
  `main` at `1d9d27ac`, on the Linux container this work was done on, 12 big-M
  portfolios return `feasible` with the bound capped, 2/2 runs each: n ∈ {18,
  20, 22, 26, 30}, seeds 21–23, including the n = 20 seed-21 reproducer. The
  reviewer's macOS run of `main` certified that seed-21 case 3/3. Whether HiGHS
  offers a stale point depends on where its time-based interrupt polls land. The
  test (`test_lazy_master_does_not_judge_offers_from_a_stale_tree`) now runs
  three instances that `main` gets wrong here, and keeps the `stale_offers`
  counter as the probe that holds on every platform.
- **B2, the #1634 cross-check spent the fallback's budget.** On `rsyn0815m03m`
  (`DISCOPT_CONVEX_KERNEL=0`, `time_limit=30`), the #1066 guard handed over at
  17.0 s. The lazy master's cross-solve then ran to 26.2 s on the route's *full*
  budget, the fallback got 4.2 s, and the solve ended at 36.3 s; `main` ends at
  30.1 s. The guard's stop now reaches the master as `"abandon"`. The cross-solve
  gets no time, and the unconfirmed bound is withdrawn rather than published
  (`callback_stats["abandoned"]`). A convergence stop still gets its confirming
  cross-solve. The fallback overrunning its own deadline once it starts is an
  older, separate issue, which this route switch had put on the default path.
- **B3, a misconfigured route was swallowed on kernel-eligible models.** The
  #1624 pre-check's `except` logged `DISCOPT_CONVEX_ROUTE_METHOD=ecp` (and a
  retired `DISCOPT_CONVEX_ROUTE_OA_MASTER`) as a fallback, ran the kernel and
  answered `optimal`. Both settings are now read before that `try`, and a test
  on `clay0303hfsg` pins it.

Non-blocking items, also addressed:
- The lift into [1, 2) is now `lift_to_unit=True` on the lazy rows only; the
  whole-model fitting that serves the OA, GOA and GDP masters no longer lifts,
  so those masters are as on `main`.
- The stale-offer decline uses `min(1e-9·max(1, |r|), 1e-6·min(1, ‖a‖∞))`, so
  it covers every violation the separator would report.
- LP/NLP-BB sets `termination_reason="unverified_incumbent"`.
- `solve-routing.md` and the `Model.solve` docstring now name the new target.

**The reviewer's `syn`/`rsyn` panel** (local MINLPLib corpus; recorded as their
measurement, since minlplib.org is not reachable from this environment). It
covers 40 instances: 32 `syn`/`rsyn` up to 1500 variables, plus `squfl`,
`batchs`, `sssd`, `slay`, `fo7_2`, `portfol`, `clay0204m` and `ravempb`. It ran
`main` against `main`+#1673 at `ffe3c80e`, before the B2 fix, interleaved, at
`time_limit=30`: 814 comparisons, 0 violations.

| lane | arm | optimal | fell back | total wall |
|---|---|---|---|---|
| `DISCOPT_CONVEX_KERNEL=0` | main | 21 | 10 | 681 s |
| `DISCOPT_CONVEX_KERNEL=0` | PR | 22 | 5 | 680 s |
| default | main | 29 | 10 | 400 s |
| default | PR | 30 | 5 | 402 s |

- **Certificates:** `batchs101006m` gained in both lanes, none lost.
- **Dual bounds** are much tighter on uncertified routed rows (`rsyn0815m03m`
  7166 → 3216, reference 2828).
- **Incumbents are worse on five maximization rows:** `syn40m04m` 901.1 → 680.9,
  `rsyn0830m03m` 1508 → 1097, `rsyn0820m04m` 2396 → 2141, `rsyn0815m03m`
  2794 → 2708, `rsyn0820m03m` 1957 → 1929.

Part of the incumbent loss is B2 starving the fallback. This panel has to be
re-run on the B2 fix before #1658 closes.

### 76.6 After the review: one more lazy-master hole, a falsified fix, and the re-run panel

Re-running §76.4's panel on the review fixes merged with `main` at `1d9d27ac`
(which brought #1667's presolve sparsify off) lost `tls2@6` and slowed two rows.
Bisected with #1667's presolve rule restored by monkeypatch:

- **`tls2@6`: a final solution no callback judged.** With sparsify off, the lazy
  master finished `optimal` at 4.3; the separator's only accepted point was 5.3
  (optimum 5.3). HiGHS does not route every solution through
  `kCallbackMipImprovingSolution` (one found in presolve or postsolve is never
  offered), so the master's own optimum was never separated. **Fix:** when a
  tree finishes with no cut pending, its final solution is separated if it
  beats the best accepted point (`callback_stats["final_offers"]`). Result: 2.1 s
  certified, pinned by `test_lazy_master_separates_a_final_solution_no_callback_judged`.
- **`portfol_roundlot`: a premature early exit, correctly refused.** The
  check-in bound sat 8.2e-7 above the final master's optimum: the #1634
  presolve-pruning the cross-check exists for. The cross-check refused it, and
  the fallback certified (16.8 s against 4.7 s under the old presolve rule).
  - **Falsified:** "the cross-solve stops a tolerance short at the same
    `mip_rel_gap`". Tightening its gaps tenfold left the cross bound unchanged
    (it was already at the master optimum). Reverted, not shipped.
- **`clay0303hfsg@3`: budget edge.** It certifies in 16.2–17.5 s, against the
  progress guard's 15 s checkpoint at a 30 s limit. It certified on the route in
  the final run.

Re-run panel, the shipping code, same protocol as §76.4: **497 checks, 0
violations, 0 errors**, and the route fired 94/94 in each arm.

| subset | `oa` | `lp_nlp_bb` |
|---|---|---|
| all 94 | 90 optimal, 22 fell back, 336.5 s | **92 optimal, 10 fell back, 350.2 s** |
| in-repo, span 0 | 26/26, 3 fell back, 53.4 s | 26/26, 3 fell back, 86.0 s |
| in-repo, span 3 | 25/26, 4 fell back, 69.4 s | **26/26**, 2 fell back, 86.3 s |
| in-repo, span 6 | 24/26, 5 fell back, 96.1 s | 24/26, 5 fell back, 125.0 s |
| portfolios | 15/16, 10 fell back, 117.6 s | **16/16, 0 fell back, 52.8 s** |

The gains are `clay0303hfsg@3` and `portfolio20_s22_persp`, and no certificate is
lost. The +13.7 s total is the six `cvxnonsep_*sig30` rows recorded in §76.4
(+12–17 s each; both arms fall back on them) plus `portfol_roundlot` (+2.8 s).
Every other row is faster or within 3 s.

**Still to run:** the reviewer's `syn`/`rsyn` panel (§76.5) on this code. The
instances are not in the repository and minlplib.org is not reachable from the
environment this was written in, so it has to run on a machine with the
MINLPLib corpus.

### 76.7 Review B4: a false convexity certificate became a false `infeasible`

The owner's re-review found `test_fp_relaxation_soundness.py::test_fp_certifies_true_optimum`
failing on the route: `min (x0+4)^2 + (x2-2)^2` s.t. `x0**-3.5 - x2**2 <= 0`,
`x0 in [1e-3, 200]`, `x2` integer in `[0, 200]` (optimum 21.555127 at `x2 = 3`)
reported `infeasible`, beside an incumbent of 54.53. Two defects, both fixed:

- **The interval-Hessian certificate passed a concave row as convex.** It sized
  the Gershgorin slack by the Frobenius norm of the WHOLE Hessian. The `x0` row
  reaches 5e17 on this box, so the slack was 1769, and the `x2` row's exact `-2`
  passed. The row is not convex (`-x2**2`), and this predates #1673. #1673 made it
  visible because `oa` happened to fall back on this model and `lp_nlp_bb` did
  not. **Fix:** each row is judged against the slack of its own magnitude
  (`eigenvalue.gershgorin_certifies_psd` / `_nsd`, used by `certificate.py` and
  `g_convexity.py`). A row's Gershgorin bound is computed from that row alone,
  so `O(u·‖H_i‖)` is its rounding. Over the in-repo corpus (150 `.nl` files),
  the verdict changes on one row of one instance: `nvs08` row 2, which is this
  same row. `nvs08` certifies 23.4497273 on both arms. The §76.4 panel's routed
  population is unchanged (26 in-repo instances, 16/16 portfolios).
- **LP/NLP-BB read an empty master as a proof.** `_lp_nlp_bb_exit_status` mapped
  a master `infeasible` to `infeasible` even with an incumbent in hand. Now
  `infeasible` requires three things: no incumbent, every row certified convex
  (`master_feasible_set_valid`), and no no-good cut on an assignment that was not
  proven infeasible. With an incumbent the status is `feasible`. Otherwise it is
  `no_feasible_point`. With the pre-fix certificate forced back in, the default
  route now falls back and certifies 21.555.

Pinned by `test_1673_b4_false_convexity_infeasible.py`. Each fix was checked
fail-before separately: 5 failures with both reverted, 2 with only the
exit-status change reverted. On the explicit `simplex`-master path, a model the
certificate wrongly calls convex can still end `infeasible` with no incumbent.
That status rests on the certificate, which is the fix for this case.

## 77. #1712: per-element LPs, and what folding `dm.sum` buys (2026-10-16)

A pure LP written per element (`m.continuous("x", over=P * K)`,
`dm.sum(c * x[p, k] for ...)`, `m.constraint(P, lambda p: ...)`) builds one Python
node per term, and every pass that walks the model pays for each one. On the issue's
300x300 transport LP (90,000 variables, 600 rows) HiGHS gets the same matrix as the
vectorized form and solves it in ~0.1 s; `solve()` took 54.5 s on `1eab4f4`.

### 77.1 Exact changes (no flag)

Each one leaves results unchanged; the panels and tests are in the PR.

| change | measured effect (N=300, 3 interleaved runs per arm) |
|---|---|
| bulk interval enclosure and bulk tape lowering of `c*x[i]` sums, convex-kernel early refusal, no convexity walk for an LP, Rust `var_offset_map` memo | 54.45 s (sd 2.01) -> 18.91 s (sd 0.18) |
| no entropy rewrite / domain rules on an LP or MILP | 20.19 s (sd 0.73) -> 18.47 s (sd 0.35) |

Two attempts were measured and dropped because they moved a cost instead of
removing it. The NLP tape is built once per solve and cached by fingerprint, so
whichever consumer asks first pays for it. Removing the convex kernel's build moved
the cost to the dual matcher. A builder-row view for the dual matcher then moved it
to the #1561 certificate check. The second change was reverted. Only making the
tape itself cheaper reduces the total.

### 77.2 Hypothesis: folding the objective reaches vectorized speed — falsified in part

*Hypothesis.* The remaining gap is the per-element objective. Folding it into
`dm.sum(C * x)` brings the solve near the vectorized one (kill criterion: within
2x of it).

*Entry experiment* (the objective folded by hand, same machine, one run each):
per-element 25.4 s, **folded 7.6 s**, vectorized 2.5 s. Folding gives 3.3x but
stays 3x off vectorized, so it misses the kill criterion. Profile of the folded
model: 3.3 s of its 5.9 s is the tape for the 600 builder rows (1.3 s
materializing them as Python `Constraint` objects, the rest compiling them). Those
rows are already compact in the builder; the evaluator expands them.
**Re-scoped:** the fold ships behind `DISCOPT_SUM_CANONICAL` for what it does buy,
and the builder-row tape is the next cost to remove.

### 77.3 `DISCOPT_SUM_CANONICAL` panel

The fold fires only when a variable's terms name every entry once, so the folded
sum holds exactly the written products, in a different summation order. The in-repo
`.nl` corpus never calls `dm.sum`, so a panel over it would measure nothing. With
the flag on, the smoke suite folded in **5 tests, all written for the flag**, so
"smoke passes" is not evidence either.

The panel is therefore the class the flag targets: 18 per-element instances (seeds
1 and 2) in 9 families. Families: transport LP (12x12, 40x40), integer transport
(7x7), knapsack (60), facility location (6x8, linear and with quadratic flow cost),
QP (80), portfolio (50, quadratic risk row), and nonconvex bilinear (32). Settings:
60 s limit, arms in separate processes, interleaved. The fold count was recorded
per run: at least 1 on every ON run, 0 on every OFF run.

- **Cert-clean:** 0 status differences, 0 certification regressions, 0 ON bounds
  crossing the OFF arm's certified optimum, and 18/18 ON incumbents pass
  `verify_point` on the *unfolded* model. Largest relative objective drift
  2.1e-11. Node counts identical.
- **Net-positive:** total wall 11.04 s -> 10.23 s at these sizes. On the issue's
  model: 18.21 s (sd 0.59) -> 7.52 s (sd 0.40).
- **Defect found:** the first run crashed both bilinear instances in
  `milp_relaxation` (`float()` of an array constant). The crash reproduces with the
  flag off on a hand-written `dm.sum(c * x)` objective beside a bilinear row, so it
  is a pre-existing defect that the flag made reachable. Fixed independently on
  main by #1717 (the walkers decline an array-valued constant), which this branch
  adopted in its merge. `test_array_constant_objective_with_bilinear_rows_solves`
  pins the flag's path through it.

### 77.4 Builder rows reach the tape without Python expressions

§77.2 found the folded model's remaining cost in the 600 builder rows: 1.0 s to
build their `Constraint` bodies and as much again to compile them, only for the
tape evaluator to lower them. Now `Model._builder_linear_constraints(lazy=True)`
gives the evaluator constraints whose body is built on first read, and
`compile_builder_row` lowers each row from its coefficients. It makes the same
`NlExpr` calls in the same order as compiling the built body: constant nodes
shared through the same interned `Constant` identities, variable nodes shared per
element, and the same budget charges. Rows of 1-2 terms keep the generic compile.
Every other caller of `_builder_linear_constraints` still gets eager rows. A probe
over a full solve of the issue's model counted **0** builder-row bodies built.

Measured, 3 interleaved runs per arm, N=300:

| arm | before | after |
|---|---|---|
| default | 18.21 s (sd 0.59) | 13.99 s (sd 0.61) |
| `DISCOPT_SUM_CANONICAL=1` | 7.52 s (sd 0.40) | 3.87 s (sd 0.09) |
| vectorized form, for reference | 2.5 s | 2.5 s |

**`test_1278_bound_provenance::test_the_corpus_certifies_from_proof_not_trust` is
load-sensitive on main.** It asserts that no corpus node is certified through
`trusted_vertex`, the documented trust gate in `mccormick_lp._certify` for a free
variable on a well-conditioned relaxation. The corpus solves run under a 10 s wall
clock, so which nodes are reached depends on CPU load. With 4 concurrent copies it
fails on `1eab4f4` (main) 4/4 with one `trusted_vertex` node out of 37-38. On this
branch it fails or passes with the timing of the run, while the tapes are
identical. Whether the gate should exist is tracked separately; changing timings
does not fix it.

### 77.6 Retracted: the fold's graduation, and the `trusted_vertex` retirement

Both were made on evidence presented as complete. The first full CI run of the PR
showed it was not: `Python fast` failed 11 of 15,246 tests.

- **`DISCOPT_SUM_CANONICAL` default ON** caused 7 failures. Each fails with the fold
  on and passes with `=0`. The interval-Hessian walker refuses the folded array
  `Constant` (`test_interval_ad_vectorized_hessian` ×2). A sum-of-squares model
  routes to `pounce:nlp` instead of `pounce:qp-ipm`
  (`test_1679_pounce_routing[scalar]`). The binary-multilinear expansion declines
  with "non-scalar constant" and its budget instruments never fire
  (`test_binary_multilinear_work_budget` ×3). A deep-recursion fixture is
  flattened (`test_issue_1617`). The §77.3 panel was cert-clean on its 18
  instances, but none of them reached these consumers. Measured, the smoke suite
  folded in only 5 tests, all written for the flag, and that was the warning. Set
  back to default OFF and kept as a documented opt-in.
- **Retiring `trusted_vertex`** caused the other 4 failures (asin/acos in
  `test_relaxation_coverage`). On `main` they certify only through that arm
  (provenance `{'trusted_vertex': 2}`). Both node-LP columns are bounded: the
  generic (non-incremental) relaxation path computes no Neumaier-Shcherbina bound
  on a successful solve. The claim in the reverted commit (c057932), "0 of 66
  instances, nothing depends on it", came from the `.nl` corpus and the smoke suite, and neither holds these
  `relaxation`-marked tests. The retirement is reverted. What remains is the
  narrower sound change: the #654 root fallback asks `rigorous_only=True`. The
  real fix, an NS bound on the generic path's successful solves, is separate
  work. Until then, `test_1278_bound_provenance`'s corpus test stays
  load-sensitive, as on `main`, through the root LP probe.


## 78. #1712 follow-ups: the row-less node LP, and the fold's second graduation (2026-10-17)

### 78.1 `trusted_vertex` on asin/acos: the LP has no rows

§77.6 said the asin/acos nodes certify only through `trusted_vertex` because "the
generic relaxation path computes no Neumaier-Shcherbina bound on a successful
solve". That is true but does not explain why those nodes reach the generic path.
Instrumenting `MilpRelaxationModel.solve` on `min`/`max` of `asin(x)` and `acos(x)`
showed the reason: every trusted node's LP has **no rows** (`_A_ub is None`). The
relaxation is a cost over a box (`c = [0, -1]`, the epigraph column bounded by the
function's range). The warm simplex, which is the path that computes the NS bound,
requires rows, so the solve fell through to `solve_milp` and `_certify` found
`safe_bound=None`.

Over a box the LP optimum is closed form: `sum_j min(c_j lo_j, c_j hi_j)`. This is
also the NS bound for the zero dual, so for a row-less LP it is exact.
`_rowless_lp_safe_bound` computes it with each product, the `fsum` and the offset
rounded one ulp down. It returns `None` when a nonzero cost has no finite bound on
its improving side. The generic path attaches it as `safe_bound` on an optimal
row-less pure LP. Tests: never above the exact rational optimum on 2,000 random
boxes and always within 1e-9 relative of it; all four asin/acos solves certify
with `{'ns_safe_bound': n}` and no `trusted_vertex`.

Reach of the remaining arm. The smoke suite (2,282 passed) and the full fast suite
(15,146 passed, flag ON) were each run with a recorder on `BOUND_PROVENANCE`.
`trusted_vertex` fired once in each run: in
`test_1712_rigorous_root_bound.py::test_rigorous_only_declines_the_trusted_vertex`,
whose 5-row free-column LP is built to reach it. Nothing else in the suite
reaches the arm. It is kept: it is a free-variable conditioning path, and this
measurement alone does not justify a behaviour change for models outside the
suite.

**Retraction (§77.6, CLAUDE.md §11).** "`test_1278_bound_provenance`'s corpus
test stays load-sensitive, as on `main`" was measured on `main` *before* #1719
merged. #1719's root-fallback change (`rigorous_only=True`) is now on `main`. A
25-instance probe of that `main` under 4-way CPU load recorded 32 certified
nodes, all `ns_safe_bound`. With this section's change, the test passed 2/2
under 4-way load (159 s, 163 s). The load sensitivity was the #654 fallback,
and #1719 closed it.

### 78.2 `DISCOPT_SUM_CANONICAL` graduated

§77.6 named the exit: the three passes that refuse `dm.sum(C * x)` must read it as
they read the per-element sum, and then a panel must reach them.
`modeling.core.affine_array_sum` recognizes the full reduction `dm.sum(x)` or
`dm.sum(C * x)` with `C.shape == x.shape`; it rejects broadcasting, axis
reductions and `Parameter` coefficients. The three passes now use it:

- **Interval Hessian** (`interval_ad._affine_array_sum_ad`): the value uses the
  term walk's interval arithmetic entry by entry, the gradient entries are the
  exact coefficients, and the Hessian is zero. Before, it raised on the array
  leaf.
- **Sparse linear and quadratic extractors** (`problem_classifier`): one
  coefficient per entry. This puts the scalar-form sum of squares back into the
  affine-square proof, and so back onto `pounce:qp-ipm`.
- **Binary-multilinear expansion**: the sum is read as one linear polynomial in
  each walker (gate, expand, addends, interval). This also removes a quadratic
  accumulate. On `test_binary_multilinear_work_budget`'s 200-addend fixture the
  4,800-term *linear objective* alone exhausted the 1e7 work budget (4,472 adds,
  1+2+...+4,472). The fixture now builds that objective with
  `SumOverExpression` directly so it keeps measuring the accumulate.

Two fixtures relied on `dm.sum` staying term by term; both now build that shape
explicitly. `test_issue_1617`'s deep model uses Python's `sum`.

Each pass is tested on the hand-written vectorized form against the term-by-term
form (`test_1712_affine_array_sum.py`), independent of the flag.

**Full suite.** The fast suite with `DISCOPT_SUM_CANONICAL=1`: 15,146 passed,
7 failed. All 7 are missing packages in the measuring container (3 `cyipopt`,
4 `sympy`), the same 7 that fail with the flag off.

**Panel** (26 instances, separate processes, OFF/ON interleaved, 60 s). The §77.3
families are joined by four that reach the passes above: least squares 40x35 in
scalar form, binary cubic (48), `sin` of a wide sum times `y` (40), and a convex
`exp` row over a wide sum (40), each with seeds 1 and 2. Every ON run folded at
least once; every OFF run folded nothing.

- **Cert-clean:** 0 status or certificate differences, objective drift exactly
  0, all 26 ON incumbents verified on the *unfolded* model, and no ON bound
  crossing the OFF objective. Node counts are identical except on the two
  `trig_wide` runs, which hit the time limit uncertified in both arms. There ON
  explored 1.5% and 5.0% more nodes and finished with a slightly tighter bound
  (-0.848394 vs -0.848418; -0.844697 vs -0.844809).
- **Net-positive:** panel wall 130.6 s -> 129.5 s (flat: dominated by the four
  60 s time-limited runs). On the issue's 300x300 model, 3 interleaved runs per
  arm, load average ~1: `solve()` 9.01 s (sd 0.15) -> 2.72 s (sd 0.15). The
  build costs 1.07 s -> 1.57 s, so the total is 10.08 s -> 4.29 s. Objective,
  certificate and route (`highs-lp`) are identical.

Default ON; `=0` restores the term-by-term sum.

## 79. #1935: the node-LP gap to HiGHS on `pooling_bental5stp`, decomposed (2026-10-25)

Context: the #1935 warm-start work (`DISCOPT_NATIVE_WARM_START`, audit row in
`flag-retirement-audit.md`) left the in-house simplex within ~1.1-1.4x of
warm-started HiGHS per node LP on six of seven MINLPLib instances from the issue's
table, and 3.9x behind on `pooling_bental5stp` (same machine, identical LP
sequence, `issue1935_highs_node_lp_replay.py`).

**Instrument.** `issue1935_node_lp_pivot_harness.py` captures the 1,499
warm-started node LPs of a mode-2 tree with their exact start bases and re-solves
them, so variants are compared on identical inputs rather than on diverging trees.
It reproduces the in-tree pivot count on **1499/1499** LPs (the §6 check).

**Decomposition** (same 1,499 LPs):

| | pivots | note |
|---|---:|---|
| in-house, current | 74,331 | plus uncounted pivots of stalled probes (degenerate dual pivots alone: 77,655) |
| HiGHS from the **same** start basis | 46,016 | algorithm gap ~1.6x |
| HiGHS from **its own** parent bases | ~29,500 | start-basis gap ~1.6x |

Per-pivot cost was ~1.9x HiGHS's, and LU was ~47% of LP time.

**Falsified: perturbing costs from the first pivot (HiGHS's policy).** Measured as
a temporary knob, not committed. Fixed inputs: degenerate dual pivots -75%, total
pivots -7%, time unchanged. In-tree: *slower*, LP time 11.0 -> 15.3 s and median
3.1 -> 4.7 ms per LP, because every LP then runs a perturbed solve plus a clean-up,
each refactorizing. Also measured: perturbation off is 20x the pivots (1,495,081)
with 10 LPs `Numerical`; perturbation size 1e-5 / 1e-4 changes nothing.

**Shipped (bound-neutral): skip the discarded AMD analysis.** Since feral 0.16
(§18i) `SparseLu::factor`'s default Markowitz pivoting reads the symbolic only for
its dimension, yet both `FeralLU` sparse sites still ran `SparseLuSymbolic::analyze`
(AMD on AᵀA) before every factorization. They now pass
`SparseLuSymbolic::natural(m)` on that route (`linsolve.rs::symbolic_for`);
`GilbertPeierls` keeps AMD. Evidence:

- fixed inputs: pivots and verdicts identical on 1499/1499; `LuSymbolic`
  2,646 ms -> 5 ms; `LuNumeric` unchanged;
- interleaved A/B (two saved extensions swapped per run, load ~1.0, n = 4 each):
  11.97 s (sd 0.57) -> 9.23 s (sd 0.25), **1.30x**;
- whole-solve exact comparison, 24 solves across native-spatial, spatial-bb,
  MIP-NLP and MIQP routes: all **21 certifying solves bit-identical** in
  `node_count`, objective and bound; the 3 that hit the 120 s limit explore more
  nodes in the same time with identical incumbent and bound;
- `cargo test -p discopt-core`: 877 lib tests and all integration tests pass.

**Measured, not built: a slack peel.** 75% of these bases' basic columns are
slacks; factorizing only the structural nucleus (`examples/issue1935_lu_nucleus.rs`,
300 bases x 20 reps) is 3.9x cheaper (1.017 -> 0.263 ms, m 755 -> nucleus 183).
§18g's peel lost bchoco06's bound and §18i records that Markowitz already
triangularizes, so this is reported as a measurement, not proposed as a flag.

**What remains.** The algorithm gap from the same start (~1.6x) -- dual
steepest-edge pricing vs Devex is the standard lever -- and the start-basis gap
(~1.6x), which is about which optimal vertex a parent ends on.

### 79a. Dual steepest-edge pricing: measured, not worth building yet (2026-10-25)

Prototype (local worktree, not merged): Forrest–Goldfarb dual steepest-edge
weights `w_i = ||e_iᵀB⁻¹||²` in place of the dual Devex approximation, with the
exact `w_r` from the pivot row already computed and one extra ftran per pivot for
`τ = B⁻¹ρ_r`. Measured with `examples/issue1935_dse_bench.rs` (prototype only) on
captured node LPs from their exact start bases; it reproduces the in-tree pivots
on every LP with the prototype off.

| instance (LPs) | Devex | DSE, unit start | DSE, exact start |
|---|---:|---:|---:|
| `pooling_bental5stp` (1,499) | 74,331 | 68,919 | 55,193 (−26%) |
| `st_e31` (1,499) | 17,831 | 18,943 | 14,222 (−20%) |
| `nvs20` (267) | 4,945 | 5,298 | 4,555 (−8%) |
| `pooling_adhya1stp` (1,270) | 23,204 | 24,765 | 23,148 (−0.2%) |

Unit-start DSE is worse than Devex on three of four. Exact start needs `m` btrans
per solve, which doubles LP time (`pooling_bental5stp` 7.6 → 16.9 s). The extra
ftran costs ~20% per pivot, so even with exact weights for free (inherited from the
parent) the projected net is ~0.9x–1.2x LP time across the four: neutral to
negative. Kill criterion met for now; it would reopen if the per-pivot cost falls
(e.g. hypersparse ftran/btran) or a free source of exact weights is shown to
survive the child's coefficient changes. Objectives agreed with Devex on every LP
where both returned `Optimal`.

### 79b. Correctness finding: a false `Optimal` on a tiny-coefficient column (2026-10-25)

Found by that comparison. On captured `pooling_adhya1stp` node LP 1221 the default
engine (cold, warm, and warm with the bound-flip repair alike: 165 pivots each)
returns `Optimal` at −538.904 with `Ax = b` to 1.5e-13 but a structural basic column
below its lower bound by **0.0179** (x₀ = 7.6169, l₀ = 7.635). The LP is
infeasible: DSE returns a Farkas-certified `Infeasible`, HiGHS agrees, and dropping
the 20 entries with |a| ≤ 1e-12 makes the engine return `Infeasible` too. Column 0
mixes entries of 7.1e-14 and 1.7e-9 with O(1) ones. Hypothesis, not yet verified:
geometric-mean equilibration scales that column by ~10⁶, so the violation passes
the feasibility audit in scaled space. The node's safe bound stays valid (it holds
for any multipliers, and the region's true bound is +inf); the risk is the
infeasible LP point reaching incumbent acceptance.

**Verified and fixed (same day).** The regression test
`scaled_optimal_is_audited_against_the_original_lp` (fixture
`testdata/adhya1stp_tiny_coef_false_optimal_lp.json`) confirms the mechanism:
column 0's equilibration factor exceeds 1e5 and its scaled lower bound is below
1e-4, so the audit's absolute floor (1e-6 in scaled units) admits ~0.1 in original
units. Every equilibrated entry point in `lp/simplex` (`solve_lp`,
`solve_lp_cols_scaled`, `solve_lp_warm`, `solve_lp_warm_csc`, `solve_lp_batch`)
now re-audits an `Optimal` point against the ORIGINAL LP after unscaling
(`primal::optimal_fails_original_audit`); a refused point is re-solved on the
exactly-restored unscaled matrix (#649's recovery), and if that decides nothing
the verdict is `Numerical`, which the trees branch on. Counters
`ScaledOptimalOriginalAuditFail` / `ScaledOptimalUnscaledRetryDecided`.

It is not rare. Refused / node LPs (retry decided): `nvs20` mode 2 32/266 (28),
`nous2` mode 2 21/514 (18), `st_e31` mode 0 55/3,559 (54), `pooling_adhya1stp`
mode 2 6/1,271 (6), `tanksize` mode 2 1/17,092 (1). Not bound-neutral, by design:
on the 24-solve exact set every certifying solve still certifies with an identical
objective; node counts shift where a refused LP now gets a different verdict
(`st_e31` 4,367 -> 4,191, `nous2` mode 2 599 -> 633). MINLPLib smoke (7 kernel
instances, 30 s, 77 checks against `minlplib.solu`): false 0, bad points 0, lost
0, certified 2/5/7 for modes 0/1/2.

**Not covered: the MILP driver.** It scales its working matrix itself
(`milp_driver.rs`) and, since #1287, verifies an integral LP vertex with
`rows_verified` -- row equalities of `[A | I]` only, so a negative slack or a
structural outside its box would still pass. A related gap, outside this change.

**Covered since #1945 (2026-10-25).**
- **Entry experiment** (`main` @ `e5812d0`, count-only counters).
  - Default route: the driver saw only 488 `Optimal` node LPs on 5 corpus instances, and 0 failed the original-space audit.
  - AMP route (whose MILP relaxations go through the driver): 314 of 18,930 failed, and 129 of them were integral vertices `rows_verified` accepted as incumbents.
  - Every violation was below 1e-3 relative; most were 1e-6–1e-5. Nothing like the fixture's 1.8e-2 appeared.
  - No published result was wrong: the Python gates (`_point_feasible`, the MILP-BB exit, the LP route) check bounds and refuse such a point.
- **Fix.** `lp::simplex::ScaledProblem` owns the original CSC, the `Scaling` and the scaled CSC, built once per batch.
  - Every driver node, strong-branch and dive solve goes through `ScaledProblem::verify`: audit the unscaled point against the original data, re-solve on the original data on failure, map a decided retry back into solve coordinates exactly, else `Numerical`.
  - `incumbent_verified` adds the audit's bound test (`primal::bounds_hold`) to `rows_verified` for node and dive incumbents.
  - A structural test fails if code outside `lp/simplex` builds a `Scaling` or scales a matrix.
- **Panel** (in-repo corpus, 70 instances × {default, AMP} × {`main`, branch}, 30 s, interleaved):
  - 0 certificates lost or gained (54/54 default, 22/22 AMP), 0 objective drift on both-certified pairs;
  - 133/140 pairs identical in node count and objective;
  - both-certified wall time: median ratio 0.987 (default) and 1.001 (AMP).
  - The 7 differing pairs all ran at or near the time limit. Two more interleaved runs per arm put 5 of them within `main`'s own spread; on cvxnonsep_psig30 only the branch's node count varies (621/675/622 against `main`'s 675×3), with identical objective and certificate.
  - One reproducible gain: nvs05 under AMP reaches the optimal incumbent 5.4709 in 3/3 runs, where `main` stalls at 7.7542 in 3/3.
  - Bounds that moved all got tighter and stay below the oracle: nvs05 4.319 → 5.089, tanksize 1.2610 → 1.2618, nvs14 (AMP) −40454.0 → −40379.6.
- **Counters** (branch, AMP, the 7 instances with driver failures):
  - unscaled retries decide most refusals (e.g. nvs06 56/59, st_e38 30/31), except nvs21 (63/459; the rest become `Numerical`, with the panel outcome unchanged);
  - `DriverIncumbentBoundsRefused` = 0 everywhere, so the incumbent bound check is defense in depth behind `verify`.

### 79c. DSE with inherited weights + hypersparse solves: in-tree, mixed; blocked by the scaled feasibility tolerance (2026-10-25)

Built in a local worktree (not merged): the dual loop's final steepest-edge
weights (keyed by variable) travel with each queued node's basis, including
through undecided nodes (`ISSUE1935_DSE=3`: exact weights by hypersparse `btran`
where nothing is inherited; `=4`: unit weights there), and the loop's `rho`, `alpha`
and `tau` solves can use feral's `btran_sparse`/`ftran_sparse` (`ISSUE1935_SPARSE=1`).

Entry measurements first. Rows of `B⁻¹` on 300 captured `pooling_bental5stp` bases
are 3.6% dense (27 of 755); all `m` exact weights cost 4.07 ms per LP with dense
`btran` and 1.37 ms with `btran_sparse` (identical on 226,500 weights). Mechanism
in-tree (`st_e31`, mode 2): 97% of start weights inherited (833,532 vs 29,017
computed); pivots 32,416 -> 24,289 (-25%); same certified objective. Sparse solves
alone follow an identical path (same nodes, same pivots).

In-tree, 7 MINLPLib instances from the #1935 table, warm-start mode 2, 30 s, one
solve at a time, variants interleaved; node-LP seconds base / sparse / DSE3 / DSE4:

| instance | base | sparse | DSE3 | DSE4 |
|---|---:|---:|---:|---:|
| `pooling_bental5stp` | 9.87 | 10.72 | **6.66** (nodes 1,766 -> 833, wall 13.5 -> 10.4 s) | 10.50 |
| `st_e31` | 2.36 | 2.40 | 2.26 | 2.19 |
| `nous2` | 0.77 | 0.80 | 0.99 | 0.89 |
| `ex2_1_9` | 1.65 | 1.86 | 1.95 | 2.14 |
| `hybriddynamic_var` | 1.39 | 1.56 | 1.69 | 1.66 |
| `pooling_adhya1stp` | 1.68 | 1.74 | 2.21 | 2.16 |
| `nvs20` | 0.60 | 0.65 | 26.57, **certificate lost** | 26.88, **lost** |

All objectives identical and all incumbents `verify_point`-clean; nothing ships.
Hypersparse solves as wired are 2-13% slower on every instance (conversion and
allocation outweigh the savings at m ~ 300-800). DSE wins once, is neutral once and
loses five times.

**Why `nvs20` collapses** (profiled, DSE4 vs base): `ScaledOptimalOriginalAuditFail`
32 -> 431, `DualColdFallbacks` 6 -> 865, `Phase1Pivots` 2,694 -> 166,306. DSE steers
the dual loop to vertices that are primal feasible to `tol` in SCALED units but not
in original units -- the §79b mis-scaled tolerance -- and each one the original-space
audit now refuses costs an unscaled cold re-solve. Devex stops at such points too
(32 on the base run), just less often. **Prerequisite for DSE, and a candidate win
for the default path on its own:** a scale-aware primal feasibility test inside the
dual loop (tolerance per basic variable in original units), so it does not stop at
points the audit will refuse.

### 79d. Scale-aware primal feasibility in the dual loop: works as designed, does not rescue DSE (2026-10-25)

Hypothesis from §79c: DSE collapses on `nvs20` because the dual loop stops at
points feasible to `tol` in scaled units but not in original units. Prototype
(local worktree, `ISSUE1935_SCALED_TOL=1`): `select_leaving` judges a basic column
against `max(min(tol, 1e-7 * (1 + |c_j * bound'|) / c_j), 1e-15)`, i.e. the
original-space audit's tolerance with a 10x margin; only columns scaled by more
than ~100x get a tighter test. `cargo test -p discopt-core --lib` passes with it on
(878).

`nvs20`, warm-start mode 2, 30 s:

| variant | status | node-LP s | refused `Optimal` | dual cold fallbacks |
|---|---|---:|---:|---:|
| Devex | optimal | 0.68 | 32 | 6 |
| Devex + scaled tol | optimal | 0.70 | 27 | 6 |
| DSE4 + sparse | time limit | 26.73 | 452 | 906 |
| DSE4 + sparse + scaled tol | time limit | 26.40 | 27 | 886 |
| DSE4 + scaled tol (dense solves) | time limit | 26.77 | 28 | 937 |
| DSE3 + scaled tol (dense solves) | time limit | 26.27 | 153 | 2 |

The test removes the refused points DSE was producing (452 -> 27), so that part of
§79c's diagnosis holds, but **the collapse survives it**: DSE4 still abandons the
dual loop ~900 times (not degeneracy: longest degenerate run 3; not the sparse
solves: same with dense), and DSE3 has almost no fallbacks yet takes 81,025 pivots
against Devex's 5,087. The remaining defect is in the inherited weights across
nodes. Untested hypothesis: each node re-derives its own equilibration, so a
parent's weights are in different units from the child's LP. On Devex the scaled
tolerance changes little (refusals 32 -> 27, time unchanged), so it does not pay for
an engine change by itself. Neither piece ships; the prototypes stay local.

## 80. #1944: SCIP's RLT rows, made reachable by the native kernel (2026-10-25)

Context: #1941's round-2 SCIP screen confirmed tln5, tln6, nous1 and nous2 as
failures. #1944 attributed their weak roots to SCIP's RLT separator (removing it
costs tln4 8.3 -> 5.9, nous1 0.345 -> -0.085).

**Entry experiment 1: which RLT rows SCIP applies.** These are the LP rows named
`rlt_cut_*` after `limits/nodes = 1` with default settings (SCIP 10.0,
pyscipopt 6.3.0). Every one is over products that already exist
(`maxunknownterms = 0`):

- nous1 (12 rows) and nous2: all *linear equality x variable*. Examples are the
  composition rows `x33 + x34 + x35 = 1` times a flow, and the flow balances
  times a quality. This is exactly `DISCOPT_RLT_LINEQ`'s family.
- tln4 (7 rows): all *linear inequality x bound factor*. Examples are
  `(5 - sum_k i_k) * i_j >= 0` and `(1900 - 330 i9 - ...) * (12 - i5) >= 0`.
  discopt has no family for these that reaches the kernel.

**Falsified: "SCIP's RLT separator alone closes the root."** With every other
separator off, SCIP's RLT root equals the separator-free root (nous1 -0.281,
tln4 3.05). Its 5 cuts found on nous1 are all rejected, and none is applied.
RLT pays only together with the other cuts. The issue's ablation measured
removing RLT, never adding it alone.

**Falsified: "the remaining nous gap is RLT."** With no separator, no presolve and
no OBBT, SCIP's root on nous1 is -0.415; discopt's is -0.847. The boxes are
identical, and discopt's is tighter on 14 columns. The difference is the
objective `(c + a'x) * x0`. discopt relaxes it as one affine-form product, while
SCIP distributes it, and `x2*x0`, `x3*x0` are the very products of the
constraints `x24 = x2*x0`, `x25 = x3*x0`.

**Built (all default-OFF; audit rows added):**

1. `DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS`: the canonicalizer distributes a product
   of two affine forms over disjoint variables. The result is never looser: summed,
   the scaled per-pair McCormick inequalities are the affine-form ones.
2. Kernel admission of the lineq rows. They were declined because
   `X_{36,j} == 0` (from `x36 == 0`) looked like a fifth envelope row of the
   product. They are now tagged `nonenvelope_rows`. This is a defect fix: with the
   flag OFF nothing changes.
3. `DISCOPT_RLT_INEQ`: inequality x bound-factor rows over existing products,
   built at the kernel's root box and carried as fixed rows. They are valid in
   every sub-box. The producer takes them from the real-box build, never the
   probe build, and a test pins that.

**Root LP at the presolved box (nous):**

| | off | +distribute | +lineq (existing products) | both |
|---|---:|---:|---:|---:|
| nous1 | -0.847 | -0.636 | -0.759 | **0.0795** |
| nous2 | -0.830 | -0.435 | -0.759 | **0.2384** |

Lifting new products for the lineq rows (`DISCOPT_RLT_LINEQ_MAX=4096`) gives the
same bound with 1,074 columns instead of 106. The kernel then runs 55 nodes in
120 s instead of 16,231. Use `DISCOPT_RLT_LINEQ_MAX=0`.

**Falsified: "the rows' losses are duplicate rows."** On the 225-instance panel
below, the bundle lost pooling_adhya1pq / 1tp / 2tp. Ablation pins all three on
the lineq rows. On adhya those rows duplicate no existing row and leave the root
LP *exactly* unchanged (-856.25062 both ways). What changes is the node LP:
adhya2tp's node-LP time goes 0.55 -> 19.2 s and undecided nodes 6 -> 2,618. The
kernel's cold primal ends `Numerical`/`IterLimit` on these equality-rich
relaxations, and an undecided node is bisected without bound gain. With
`DISCOPT_NATIVE_WARM_START=2` (#1935) or `DISCOPT_LP_COLD_DUAL_START=1`, undecided
is 0 and adhya2tp certifies in 433 nodes (387 off). The same mechanism is
behind tln below and behind nous1's frozen bound: 3,489 of 12,282 nodes are
undecided with distribution alone, and the 120 s and 600 s bounds were identical
(0.8745).

**Issue instances at 120 s** (current `main` incl. #1943, sequential, quiet
machine, load < 1.5. "Bundle" = distribute + lineq (`MAX=0`) + ineq):

| instance | default | bundle | bundle + warm start | SCIP |
|---|---|---|---|---|
| nous2 | bound 0.611 | **optimal 2.0 s** (41 nodes) | optimal 1.7 s (31 nodes; warm start alone 3.3 s) | 0.38 s |
| nous1 | bound 0.295 | bound 0.875 | bound **1.40** at the 100k-node limit (opt 1.567); 900 s / 525k nodes: 1.482 | 4.3 s |
| tln4 (unlifted) | 1.0 s | 12.4 s | **0.9 s** | 0.07 s |
| tln5 (unlifted) | 46.5 s | open, 10.22 | **2.2 s** | 0.21 s |
| tln6 (unlifted) | open, 12.88 | open, 15.04 | **36.3 s** | 0.29 s |

The tln cells use `DISCOPT_RLT_INEQ` only; tln has no affine product or
linear equality for the other two to act on. The warm start alone gives tln4
1.3 s and tln5 20.1 s, and leaves tln6 open
(14.72). The tln rows use the unlifted route. By default tln is lifted to a pure
MILP, where these rows do not exist (tln5 bound 5.8, tln6 6.2 at 120 s), and
`DISCOPT_IPX_CHEAP_FIRST` declines the lift only if its bounded probe certifies.
Before #1943 merged, ineq alone certified tln4/5/6 in 1.3 / 1.6 / 3.7 s. #1943's
strong branching solves child LPs cold, and on tln5 that leaves 4,943 of 11,869
nodes undecided. With `DISCOPT_KERNEL_PSEUDOCOST=0` it is 0 undecided and 842
nodes.

**Panel (§5), 225 MINLPLib instances**, selected by filter from
`instancedata.csv`: nonconvex, polynomial/quadratic only, at most 60 variables
and constraints, a proven optimum. Run at 30 s, OFF/ON interleaved per instance,
2 workers. Every incumbent was `verify_point`-ed on a freshly parsed model.
Instrument: `discopt_benchmarks/scripts/issue1944_rlt_panel.py`, which asserts in
every child that its arm's environment is the one it claims.

- **Cert-clean:** 1,350 checks, 0 bounds across the oracle, 0 wrong optimal
  verdicts, 0 unverified incumbents.
- **Not net-positive on its own:** 189 -> 188 certified. Gained ex5_2_5 (1 node,
  2.3 s) and nous2. Lost the three adhya instances (mechanism above).
  Uncertified bounds: 4 tighter (nous1 -0.825 -> 0.079, sssd08-04persp, nvs24,
  ex7_2_4) and 7 looser by tree path (tln5/6 on the lifted route, nvs19, nvs23,
  wastewater05m1/15m1, ex8_4_1). Total wall 1482.8 -> 1455.5 s; median over
  both-solved 0.46 -> 0.47 s.
- **Conditional on the warm start** (both arms `DISCOPT_NATIVE_WARM_START=2`, the
  same 225 instances and protocol):
  - Cert-clean: 1,350 checks, 0 problems.
  - **Net-positive: 189 -> 190 certified, 0 lost.** Gained ex5_2_5; nous2 is
    3.3 s / 973 nodes -> 1.7 s / 31 nodes.
  - Wall: total 1445.7 -> 1386.4 s (-4.1 %); over the 189 solved by both arms,
    377.3 -> 343.4 s (-9.0 %); median 0.46 s both.
  - Uncertified bounds: 5 tighter (nous1 0.411 -> 1.347), 6 looser by tree path
    at the limit. The largest looser one is nvs24 -2578.9 -> -2904.2 (opt -1033),
    a pure-integer QCQP the rows barely touch.

**Verdict.** The three gates stay default-OFF. They are cert-clean in both
panels, net-negative without the warm start and net-positive with it. They are
not graduated on their own, because the measured benefit depends on a flag that
is itself default-OFF. Graduation is sequenced behind #1935's
`DISCOPT_NATIVE_WARM_START`: once it graduates, the conditional panel above is
the graduation panel. Re-run it on that `main`.

**nous1 stays open, with a measured reason.** Its root is 0.0795 against SCIP's
0.345. The remaining gap is SCIP's other cuts (gomory/aggregation acting together
with RLT) and tree throughput: SCIP with no separators at all needs 40,782 nodes
and 33.7 s. discopt reaches 1.482 at 900 s. The flags-OFF path is bound-neutral: over the
in-repo corpus, 53 of the 54 instances certified by both arms are byte-identical in
node count and objective. The 54th, cvxnonsep_nsig30, is 316-320 nodes on `main`
itself across three runs, which is pre-existing wall-clock nondeterminism.

## 81. #1935/#1944: `DISCOPT_NATIVE_WARM_START=2` graduated (2026-10-25)

§80 found that #1944's RLT rows pay only on a node LP that does not start cold.
The kernel's cold primal ends `Numerical`/`IterLimit` on equality-rich
relaxations, and undecided nodes are bisected with no bound gain. The warm start
had passed both §5 bars on #1935's own 34-instance kernel panel and was pending
the owner's decision. The owner asked for it (#1944 follow-up). Before flipping
it, the panel was re-run wider and on current `main`, which now includes #1943's
pseudocost branching and #1945's LP verification.

**Panel.** `issue1944_rlt_panel.py --with-corpus --on-env
DISCOPT_NATIVE_WARM_START=2 --off-env DISCOPT_NATIVE_WARM_START=0`, 30 s, 2
workers, arms interleaved, each child asserting its own arm's environment.
Population: 270 instances, the 45 in-repo corpus instances with a proven optimum
plus the 225 of §80.

| | mode 0 (cold) | mode 2 (warm + flip repair) |
|---|---:|---:|
| checks / problems | 1,620 / 0 | |
| certified gained | | `tanksize`, `nous2` |
| certified lost | | none |
| nodes, both certify | 49,256 | 46,523 |
| wall, both certify | 539.7 s | 510.8 s |
| total wall | 1671.9 s | 1597.1 s |

Among the 36 instances neither arm certifies, 9 bounds are tighter with the warm
start. Examples: nous1 -0.049 -> 0.411, nvs19 -1196.8 -> -1099.0 (opt -1098.4),
nvs23 -1825.8 -> -1545.1, nvs24 -4371.2 -> -2906.3, wastewater15m1 1802.5 ->
1971.7. One is looser: tln4 7.9 -> 7.8, on the lifted MILP route the warm start
does not touch, so that is time-limit noise.

**Verdict: graduated.** The default is now `2`; `=0` restores the cold start and
mode 1 stays addressable. #1944's three gates are graduated on this `main` in the
next PR (§83).

## 82. #1940: the integer-bilinear lift is raced, not assumed (2026-10-25)

**Problem.** The integer-bilinear lift (`integer.bilinear`) was adopted whenever it
yields a pure MILP. It wins on every in-repo instance it is adopted on, but loses
5-30x on dense integer QPs and can end a time-limited solve with a worse incumbent
and a worse bound. Five structural separators are already measured dead (#1940:
lift size, product count, root-bound tightness, bit width, product location — the
last falsified by the #1937 PWL counterexample), and cheap-first (§72, un-lifted
probe first) costs 11.1x on the adopted corpus because the lift usually wins.

**Hypothesis.** The two arms' *relative gaps after a short slice* predict the
winner, so a lift-first race costs nothing where the lift wins quickly and recovers
most of the loss where it does not. Kill criterion: the gap at the slice disagrees
with the eventual winner on a decisive (non-tied) instance, or a simulated policy is
not net-positive over lift-only.

**Entry experiment** (39 instances, 30 s, lift vs no-lift in full plus each arm under
a short limit, `scratchpad` harness; numbers below are from this machine). At a 3 s
slice the policy simulated net-positive but `ex1265`'s lifted solve stops at 1.6 s
`feasible` under `time_limit=3` and certifies in ~1.9 s at every limit >= 4 s — the
native MILP engine sizes its stages from the limit — so 3 s is too short for the lift
arm. At 5 s: simulated total wall 303.0 s (lift) / 295.0 s (no lift) / **222.7 s
(race)**, certified 33 / 32 / **36** of 39; the 5 s gap picked the eventual winner,
or one of two tied arms, on every instance that reached the gap comparison. Not
falsified.

**Rule (shipped, `DISCOPT_IPX_RACE`, default ON, `=0` restores the legacy rule).**
`solver._ipx_lift_race`: a 5 s lifted slice (certifies -> answer); a 5 s un-lifted
slice (certifies -> answer); otherwise continue the arm with the smaller relative gap
(tie -> lift) on the rest of the budget. All results are merged by
`_merge_route_and_fallback` — best incumbent, tightest dual bound; both formulations
are exact, so each bound is valid for the caller's model. Each arm re-enters
`solve_model` with the arguments it received (`_ipx_entry_args = dict(locals())`),
so nothing is forwarded by name. Kept out of the race: `deterministic=True`, limits
below 15 s, callbacks / warm starts / lazy constraints, cheap-first, nested arms.

**Defect found by the first panel run** and fixed before the measurement below:
`Model.solve` grants its primary `incumbent_time_extension` (#917, the 35 %
`lp_spatial` reserve), and slices inherited it with the verbatim arguments. The 5 s
un-lifted slice on `arrqp_n15` ran 15.5 s, the continuation got a negative budget,
and the race returned uncertified an instance the lift certifies in 25 s (the one
certification regression of that run). Only the continuation now receives the
extension; slices run with `0`.

**Graduation panel** (`scripts/panel_1940_lift_race.py`, 43 instances, 30 s, ON/OFF
interleaved ABBA, 2 reps; incumbents re-verified on the original model, bounds checked
against the best certified objective; 533 checks, **0 failures**):

| | total wall | certified |
|---|---:|---:|
| always lift (OFF) | 330.0 s | 37 / 43 |
| race (ON) | **261.0 s** | **39 / 43** |

Faster: `dense_n15_s0` 24.5 -> 8.8 s, `dense_n18_s0` 23.6 -> 9.7 s, `sparse_n40`
20.1 -> 6.3 s, `denselin_n15` 23.3 -> 12.4 s, `arrqp_n15` 25.0 -> 17.1 s; newly
certified `dense_n20_s0` (21.7 s) and `denselin_n18` (15.7 s). On the four neither
rule certifies the race has the tighter bound on all four and the better incumbent
on three (`conge12` gap 0.05 % vs 11 %; `conge20` incumbent 72.06 vs 71.97, bound
61.3 vs 57.5). Slower: `conge15` 6.3 -> 13.1 s (arms tie; the restart is pure
overhead), `dense_n15_s1` 5.5 -> 6.8 s, `pwl_nx` 1.08 -> 1.37 s, and ~20-50 ms of
re-entry on every instance the lift certifies inside its slice (the detection and the
lift are built twice; `nvs02` 0.23 -> 0.28 s). The 12 adopted corpus instances all
certify inside the first slice: same certified objective and node count as OFF
(`test_1940_lift_race.py::test_bound_neutral_where_the_lift_certifies_in_its_slice`).

**Not done, and why.** The continuation restarts its arm; a slice's tree is thrown
away. Resuming would remove the `conge15` loss but needs a resumable B&B on both
engines. The race does not seed the continuation with a slice's incumbent: the `rsyn0840m`
measurement in `_merge_route_and_fallback`'s docstring shows a seeded fallback steers
its heuristics worse, and the merge already keeps the best point.

## 83. #1944: the lineq/ineq RLT rows graduated; distribution share-gated and kept opt-in (2026-10-25)

Context: §80 found the bundle net-positive only with a warm-started node LP, and
§81 made that the default (#1949). The bundle panel was re-run on that `main`:
`issue1944_rlt_panel.py --with-corpus --base-env DISCOPT_NATIVE_WARM_START=2`,
the same 270 instances, 30 s, interleaved.

**First run: one certificate lost.** Cert-clean (1,620 checks, 0 problems).
Gained ex5_2_5, but lost `tanksize`: the same ~19,000 nodes took 30 s instead of
11.6 s. Ablation with the warm start on put the whole loss on distribution:

| tanksize, 60 s | nodes | node-LP s |
|---|---:|---:|
| off | 19,039 | 7.9 |
| distribute | 37,709 | 24.6 |
| lineq (existing products) | 19,039 | 8.0 |
| ineq | 17,375 | 7.9 |

The root was *tighter* (0.8382 -> 0.8419), as the dominance argument requires,
but distribution had added 38 columns and 112 rows.

**Hypothesis: distribution pays only through column sharing.** Probe: for every
product distribution rewrites on the 270, count its pairs that the undistributed
model already has as products. Distribution fires on 14 instances:

- **Every gainer shares.** ex5_2_5: 180 of 180 pairs. nous1/nous2: 4 of 8.
  hda: 7 of 23 (its 30 s bound -64510 -> -7002). haverly: 2 of 2.
- **The loser shares nothing.** tanksize: 0 of 38.
- **The neutral ones share nothing.** ex1252/ex1252a, nvs05, st_e05.

Not falsified. Built: `_distribute_affine_pair` now requires at least one pair
that a distribution-off pre-pass of the canonicalizer found as a product. The
pre-pass runs only when the flag is on. Afterwards tanksize is 19,039 nodes,
the flag-off tree, and distribution fires on the 9 sharing instances.

**Second run (graduation panel), gate in:**

- Cert-clean: 1,620 checks, 0 problems.
- **Net-positive: gained ex5_2_5, lost none.**
- Wall where both certify: 523.9 -> 483.1 s (nodes 66,537 -> 62,237). Total:
  1596.9 -> 1527.9 s.

**Retracted (CI on #1950): distribution does not graduate.**
`test_hda_root_bound_is_not_the_loose_safe_bound` failed with the three-flag
bundle. It pins #671's row filter tightening hda's certified root bound at the
declared box, via `MccormickLPRelaxer.solve_at_node`:

| hda raw-box root | filter on | filter off |
|---|---:|---:|
| lineq on, distribution off | **-7,063** | -7.0e8 |
| lineq on, distribution on | -5.6e8 | -5.4e6 |
| lineq off, distribution off (old default) | -64,675 | -77,003 |
| lineq off, distribution on | -4.2e9 | -1.4e6 |

Without distribution the filter works, and the lineq rows give hda its best
raw-box root (-7,063 against an optimum of -5,964). With distribution the
filter's recovery inverts in both lineq settings. The real solve is unaffected:
the presolved root is -7002.39 either way. This contradicts no soundness claim,
because every arm is a valid bound, but it breaks a guarded mechanism for a
reason not yet understood, so distribution stays opt-in. Its docstring and audit
row say what would graduate it.

**Panel for what graduates**: `RLT_LINEQ` (`MAX=0`) + `RLT_INEQ`, OFF arm both
`=0`, distribution off in both arms, warm start in both:
- Cert-clean: 1,620 checks, 0 problems.
- Net-positive: no certificate gained or lost. Where both certify, nodes
  66,530 -> 63,066 and wall 558.8 -> 518.3 s (-7.2 %); total wall 1630.6 ->
  1588.6 s.
- Bounds on the 36 neither certifies: hda -64,510 -> -7,002 (opt -5,964), nous1
  0.41 -> 0.89, and tighter on nvs19, nvs23, wastewater05m1, ex5_2_5, ex7_2_4,
  ex8_4_1. Looser by tree path at the limit on nvs24, wastewater15m1 and nvs05
  (5.4668 -> 5.4660).
- Haverly 1-3 (q-formulation) close at the root: 59 / 125 / 67 nodes -> 1.

**Verdict: graduated.** `DISCOPT_RLT_LINEQ` and `DISCOPT_RLT_INEQ` default on,
and `DISCOPT_RLT_LINEQ_MAX` defaults to 0 (existing products only). Each `=0`
restores the legacy path; `DISCOPT_RLT_LINEQ_MAX=4096` restores lifting.
`DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS` stays off, with the sharing gate kept for
whoever takes up the hda interaction.

## 84. #1934 follow-up: array variables reach the native spatial kernel (2026-10-25)

**Retraction (CLAUDE.md §11).** §82, the #1948 PR body and the
`DISCOPT_INTEGER_PRODUCT_INDEXED` audit row said that under that flag "the race's
un-lifted arm runs the Python spatial tree, not the route the flag-OFF model takes".
That was never measured and is false. Traced on `arrqp_n15` (30 s): flag OFF and the
un-lifted arm with the flag ON take the **same** route, the Python spatial tree, in
~6.9 s. Two other suspicions were also checked and dropped. The lifted array model
and its scalar twin are identical (491 columns, 1695 rows) and take the same MILP
route in the same ~24 s; the `native-milp` label seen in a 5 s slice is that engine's
budget split, not a scalar/array difference.

**What the flag's dense loss actually was.** Two things:

1. The race's own overhead. The 5 s lift slice ends with no incumbent, the un-lifted
   arm needs ~6.5 s, so its 5 s slice stops and the continuation restarts it:
   5 + 5 + 6.3 = 16.7 s.
2. Array models never reached the native spatial kernel.
   `spatial_producer.build_spatial_kernel_spec` declined any model with a
   `shape=` variable ("vector variables shift the layout and are a follow-up"), so
   the un-lifted arm of an array model ran the Python tree (6.4 s on dense n=15) where
   its scalar twin ran the native kernel (1.2 s). That is a scalar/array gap
   independent of the indexed flag.

**Falsified: removing the race's restart.** Both attempts died on measurement.

- *Incumbent-extension slice* (the un-lifted slice gets the rest of the budget as a
  #917 extension when the lift slice held no incumbent). `arrqp_n15`: the extended
  slice ran 24 s **uncertified**, where the same arm with a plain 9.2 s limit
  certifies in 6.3 s. The spatial search sizes its root work from its *base*
  `time_limit`, so a 5 s solve that is later extended is a different, weaker search
  (the #1153 lesson).
- *Commit to the un-lifted arm when the lift slice held no incumbent.* The lift arm
  alone at short limits: `ex1265`, `ex1266` and `conge10` have **no incumbent at
  0.5 / 1 / 2 s** and certify at 5 s. On a machine ~3x slower than this one (CI), the
  lift slice would end empty on the corpus and the rule would hand `ex1265` (no
  un-lifted certificate) to the arm that cannot close it. Kill criterion met.

The restart is the price of the race's safety net and stays.

**Shipped: `DISCOPT_NATIVE_KERNEL_VECTOR_VARS` (graduated, default ON, `=0` opt-out).**
The kernel and its consumer already work on flat columns; only the producer assumed
one column per variable object. It now builds the spec over C-order flat columns:
`n_orig` is the element count, bounds come from `flat_variable_bounds`, and integrality
is set per element. The soundness argument is identity. An array model and its scalar
twin give **byte-identical** specs, so the array path is the scalar path. On the
native kernel the certified objective, dual bound and node count match the twin's
exactly (`test_native_kernel_vector_vars.py`).

Panel (`scripts/panel_native_kernel_vector_vars.py`, 30 s, OFF/ON ABBA):

- the 154 in-repo `.nl` files give identical specs OFF and ON;
- all 17 twin pairs are byte-identical;
- 50 array-variable models (the #1934 panel's 33 with brute-force oracles, dense
  integer QPs n = 10–20, non-uniform bounds, 2-D, scalars around arrays), 969 checks,
  0 failures:

| | total wall | certified |
|---|---:|---:|
| OFF | 151.4 s | 48 / 50 |
| ON | **61.5 s** | **50 / 50** |

35 faster, 0 slower. Dense QP n=15 6.3 → 1.0 s; `qp_n18_s1` and `qp_n20_s1` certify
(6.2 s, 8.8 s) where OFF ends uncertified at 30 s. Models outside the kernel's term
families (the `mixed_*` family) are declined as before and are unchanged.

**`DISCOPT_INTEGER_PRODUCT_INDEXED` re-panelled on top of both (still OFF).**
`scripts/panel_1934_indexed_integer_products.py --dense` (30 s, ABBA; the dense array
QPs n = 12–20 are new to the script): 590 checks, 0 failures, 41/41 certified in both
arms, so the n=20 certification loss is gone. Net effect is split by class:

| class | total OFF | total ON | SGM(1 s) OFF | SGM(1 s) ON |
|---|---:|---:|---:|---:|
| 33 small array models | 37.3 s | **2.2 s** | 0.652 | **0.066** |
| 8 dense array QPs | **20.4 s** | 66.7 s | **1.730** | 6.415 |
| all 41 | **57.6 s** | 68.9 s | 0.823 | **0.557** |

The dense loss is now purely the race's 5 s lift slice: with array models on the
native kernel the un-lifted arm certifies dense n=15 in ~0.9 s, so a race that first
spends 5 s on the lift loses ~6x. Scalar dense QPs pay the same cost by default since
#1948.

**Parity check, then graduated (owner decision, least surprise).** With the flag ON
and the default solve (race on), 23 array/scalar twin pairs were compared: the dense
QPs n = 10–20, non-uniform bounds, 2-D, scalars around arrays, integer products in
constraint rows, and integer × continuous products in rows. 178 checks, 0 failures.
Every pair agrees on:

- the product witness;
- the lifted model (row count, flat bounds);
- certification, the certified objective and the final route;
- the race's exact sequence of arms.

Node counts are identical wherever the outcome is clock-free: the 15 pairs certified
inside the lift slice, and those certified inside the un-lifted slice. The two that
reached the race's restart differ slightly (7393 vs 7085), as clock-dependent runs
do. The flag therefore makes the spelling of a model irrelevant, which is what it was
for. It is now **default ON** (`=0` opt-out). The dense-QP cost belongs to the race
and should be fixed there, for both spellings.

## 85. #1944: the lift race's no-incumbent tie goes to the tighter bound (2026-10-25)

**Problem.** `tln6` hit the time limit at 120 s on pure defaults, although its
un-lifted model certifies in about 36 s (#1944, after §83). Traced with every race
slice recorded (count-only probe around `solve_model`): **neither 5 s slice held an
incumbent**. Both relative gaps were `inf`, §82's tie rule handed the rest of the
budget to the lift, and the lifted MILP's bound stayed near 6.

**Hypothesis.** Without incumbents the gap cannot rank the arms, but the dual bounds
can. Both formulations are exact, so each slice's bound is a valid bound on the same
objective, and the tighter one predicts the arm that closes. Kill criterion: a race
that reaches the `inf`/`inf` tie where the arm with the looser bound is the one that
certifies, or where the change loses a certificate.

**Entry experiment.** The race probe ran over 148 instances at 30 s:
- §82's panel: its 31 synthetic models and its in-repo `ex1263`–`ex1266`, with the
  MINLPLib copies of its `nvs`/`prob` instances;
- every MINLPLib `IQP`/`IQCP`/`IQCQP`/`MIQP`/`MIQCP`/`MIQCQP`/`INLP` instance with at
  most 120 vars/cons;
- the `MIQCP`/`MIQP`/`MINLP` ones up to 300 vars (no `smallinv`/`ball_mk`/`cvxnonsep`).

51 instances raced. 5 reached the gap comparison, and 2 of those (`tln6`, `tln7`) reached it with
`inf`/`inf`:

| instance | lift slice bound | un-lifted slice bound | optimum |
|---|---:|---:|---:|
| tln6 | 5.7 | 15.2 | 15.3 |
| tln7 | 2.8 | 14.16 | 15.0 |

On the other 3 (`dense_n18_s1`, `dense_n20_s1`, `conge20`), only the un-lifted slice
had an incumbent, so the gap already chose it. The un-lifted bound was also the
tighter one. Not falsified, but the evidence is one family (`tln`). The rule rests on
the bounds' validity, not on that family.

**Rule (shipped, inside `DISCOPT_IPX_RACE`).** `solver._ipx_continuation_arm`:
- If either slice has an incumbent, the smaller gap continues (unchanged, tie →
  lift).
- If neither has one, the tighter dual bound continues: higher for min, lower for
  max. Equal or non-finite bounds keep the lift.

The rule changes behaviour only at the `inf`/`inf` tie. Of the 148 probed instances,
only `tln6` and `tln7` reach it, so every other race takes the same arms as before.

**Measured** (120 s, arms interleaved, `uptime` load < 1):

| tln6 | status | wall | bound |
|---|---|---:|---:|
| old rule (3 runs) | time limit | 120.0 / 120.0 / 122.2 s | 15.22 / 15.20 / 15.20 |
| new rule (3 runs) | **optimal** 15.3 | **57.8 / 56.1 / 56.3 s** (sd 0.9) | 15.3 |

`tln7` still finds no incumbent in 120 s under either rule. Its bound is 14.28 with
the un-lifted continuation, against 14.16 with the lift continuation at 30 s. That
instance is a primal-heuristic problem on the un-lifted arm, not a routing one.

## 86. #1959: the lift race's lift slice ends on the MILP engine's stall (2026-10-25)

**The cost, located.** On the #1940 dense integer QPs the race's 5 s lift slice is
two pieces. The native MILP engine runs first on its #291 stall budget (half of what
is left, ~2.3 s), stalls with **no incumbent** (`node_limit`, e.g. 1323 nodes on
dense n=15 s0), and defers. The legacy route then gives the rest of the slice
(~2.5 s) to the Python MILP tree on the same lifted model.

**Hypothesis, and how it was tested.** That second piece never produces anything the
race uses. Entry experiment: the lift arm alone at slices of 5, 1.67 and 1 s on the
12 adopted corpus instances, the dense QPs and `conge10/15`. Every one of the 11
Python-tree runs after a stall returned no incumbent and no certificate, including
`ex1265`/`ex1266` at 1.67 and 1 s. Kill criterion: any such run returning an
incumbent or a certificate. `scripts/panel_1959_race_stall_exit.py` records every one
in its OFF arm and fails on it: **77 of 77** returned neither (28 at 30 s, 49 in the
CI proxy). Not killed.

**Shipped: `DISCOPT_IPX_RACE_STALL_EXIT` (default ON, `=0` opt-out).** Inside a lift
SLICE only (not the continuation, not an ordinary solve), the engine's deferral ends
the slice, reporting `time_limit` with the engine's valid bound. The engine's own
budget is unchanged, so anything the engine certifies in the slice runs the same
tree to the same certificate.

Panel (#1940's 43 instances, ON/OFF ABBA, 2 reps, every incumbent re-verified on the
original model, every bound and certified objective cross-checked):

| run | checks | certified OFF / ON | total wall OFF → ON | faster / slower |
|---|---:|---:|---:|---:|
| 30 s, 5 s slices | 754, 0 fail | 42 / 42 | 177.3 → **145.5 s** | 11 / 0 |
| CI proxy: 10 s, 1.67 s slices | 765, 0 fail | 40 / 40 | 129.2 → **115.4 s** | 13 / 0 |

The issue's family at 30 s: dense n=15 s0 6.87 → 4.27 s, n=15 s1 6.51 → 4.01, n=18 s0
7.22 → 5.06, n=18 s1 17.45 → 15.28, n=20 s0 8.49 → 6.45, n=20 s1 19.99 → 18.04;
`arrqp_n15` 7.05 → 4.14. The corpus is unchanged at 30 s (all inside the engine's
run). In the CI proxy `ex1265`/`ex1266` do not certify inside the lift slice in
**either** arm, which corrects the issue's assumption that the adopted corpus
always certifies inside slice one: that holds at dev speed only. They certify in
the continuation, and are faster ON (5.08 → 4.20 s, 5.30 → 4.36 s).

**Re-run on top of §85's tie rule (#1961).** §85 hands an `inf`/`inf` tie to the arm
with the tighter bound, and the stall exit changes the bound a stalled lift slice
reports (the engine's alone, not merged with the Python tree's), so the panels were
re-run on the merge, with MINLPLib `tln6`/`tln7` (the §85 instances) added via
`--nl`. 45 instances: at 30 s 774 checks, 0 failures, certified 42 = 42, total wall
237.1 → 207.3 s, 11 faster / 0 slower; CI proxy 786 checks, 0 failures, certified
40 = 40, 151.2 → 137.2 s, 13 faster / 0 slower. 88 more post-stall Python-tree runs,
none with an incumbent or a certificate (165 of 165 in all). `tln6` at 120 s
certifies in both arms (OFF 60.8 s, ON 59.0 s, 2 reps each): the stall exit fires
there and the tie still goes to the un-lifted arm.

**Falsified, not shipped.**

- *A work-capped un-lifted probe first* (the issue's "order the arms by cost"). The
  un-lifted arm with `max_nodes=50` and the full 30 s limit costs 7.4–9.2 s on
  `ex1263`–`ex1266` (8.3–10.9 s at 500 nodes). Its setup does not scale with the
  node cap, so putting it first costs the corpus far more than it saves the dense
  QPs.
- *Giving the un-lifted slice what the lift slice did not use* (so both opening
  slices still sum to 10 s). `dense_n18_s1` got a 7.0 s un-lifted slice, still ended
  uncertified at 6.7 s (4081 nodes), and restarted anyway: 15.4 → 17.1 s (single runs). The spatial
  search sizes its root work from its limit (the §84 lesson again), so a longer slice
  is a different search, not more of the same one.

- *Running both arms concurrently* (entry experiment only; two threads, each arm on
  its own model copy, 30 s, "first certificate" assumes the loser is cancelled, which
  neither engine supports today). The dense family gains (n=15 s0 4.27 → 2.00 s,
  n=18 s1 15.28 → 9.55, n=20 s1 18.04 → 12.26), but every corpus lift win slows 2–3x
  from GIL and CPU contention with the un-lifted arm, whose kernel seeding is Python
  (5.6 s of `ex1265`'s 8.7 s un-lifted solve is `integer_local_search` sub-NLPs):
  `ex1265` 1.92 → 3.66 s, `ex1266` 1.42 → 4.57, `ex1263` 1.03 → 1.92, `ex1264`
  0.65 → 1.47. That fails "the lift must still win where it wins today", so not
  pursued as a plain concurrent race.
- *Root cuts as the reason the lift slice cannot shrink.* `DISCOPT_MILP_ROOT_CUTS=0`
  gives `ex1265` the identical tree (1883 nodes); its first ~0.7 s of engine time is
  reliability strong branching (39 calls, 2.07 s summed across threads at T=5). The
  ~1.8 s of engine work `ex1265` needs is intrinsic, not a budget-sized stage.

**What remains (now #1963).** The race now costs ~2.8 s per lost race, down from 5 s,
but not zero. That residue is the engine's stage-sized budget, which `ex1265` needs.
The restart on `dense_n18_s1`/`n20_s1` (un-lifted slice + continuation) is
untouched. #1959 was narrowed to the stall exit (owner's direction) and both
remaining costs moved to #1963, with the measurements above as its ruled-out list.

## 87. #1963: removing the race's remaining overhead — retired as measured (2026-10-26)

**Goal (#1963).** §86 left the lift race two costs where the lift loses: the lift's
head start (~2.8 s: lift setup plus the MILP engine's stall budget, which `ex1265`
needs) and the restart of the un-lifted arm when it outgrows its slice. Bar: a dense
QP race within ~1.5x of the better arm alone, and no corpus lift win slower beyond
2 sd and 1.2x. **Retired by the owner after the entry experiments below; no code
change.** Any lift-first schedule pays the head start before it can switch, so the
bar needs either a predictor or the un-lifted arm running alongside the lift; both
were measured and neither meets it.

**Predictor: lifted LP root vs un-lifted root — falsified.** On the 42 panel
instances the un-lifted root bound is at least as tight as the lifted LP root on
*every* instance, including `ex1263`–`ex1266`, which the lift wins (19.10 vs 19.06 on
`ex1263`). The size of the difference separates nothing: `prob02`, the lift's biggest
win (0.10 vs 4.2 s), has a lifted root of 6,898 against 110,244; `nvs11`/`nvs12` have
similar ratios and tie. The lift wins on combinatorics, not relaxation strength. (The
cross-formulation counterpart of #1236's lifted-root-vs-optimum finding.)

**Where concurrent contention comes from.** Lift arm alone vs next to a background
load (`ex1263` / `ex1265` / `ex1266` / `nvs02`, s):

| load | | | | |
|---|---:|---:|---:|---:|
| none | 1.05 | 1.94 | 1.35 | 0.26 |
| one thread holding the GIL | 1.72 | 3.20 | 2.80 | 0.84 |
| one GIL-free CPU burner | 1.12 | 2.03 | 1.64 | 0.28 |
| three GIL-free CPU burners | 2.12 | 3.11 | 2.46 | 0.41 |

The un-lifted arm uses about one core (CPU/wall 1.06–1.30) and is mostly Python. The
GIL cost is CPython's **convoy effect**, not the engine: `solve_milp_csc_py` runs
inside `allow_threads` and barely moves under the hog (`ex1266` 1.3 → 1.45–1.77 s),
but the lift's non-engine Python goes 0.2 → 1.37 s (`ex1266`) and 0.13 → 0.82 s
(`nvs02`), because each of its many short GIL-releasing calls hands the GIL to the
other thread for a full 5 ms switch interval. `sys.setswitchinterval(5e-4)` only
partly helps (`ex1266` 1.5 → 2.0 s, `nvs02` 0.28 → 0.45 s) and is process-global.

**Concurrent designs** ("first cert" assumes the loser is cancelled instantly, which
neither engine supports today, so these are optimistic lower bounds):

| | better arm alone | threads (un-lifted starts at lift engine entry) | spawned subprocess (cancel = kill) |
|---|---:|---:|---:|
| dense n=15 s0 | 1.28 s | 1.86 s (1.45x) | 2.13 s (1.66x) |
| dense n=15 s1 | 1.21 s | 1.58 s (1.31x) | 1.90 s (1.57x) |
| dense n=18 s0 | 1.89 s | 2.76 s (1.46x) | 2.87 s (1.52x) |
| dense n=18 s1 | 7.66 s | 9.10 s (1.19x) | 9.29 s (1.21x) |
| `arrqp_n15` | 1.11 s | 1.79 s (1.61x) | 1.98 s (1.78x) |
| `ex1263` | 1.03 s | 1.24 s (1.20x) | 1.29 s (1.25x) |
| `ex1266` | 1.42 s | **2.81 s (1.98x)** | 1.65 s (1.16x) |
| `nvs02` | 0.26 s | 0.36 s (1.38x) | 0.35 s (1.35x) |

Threads meet the dense bar but tax corpus lift wins up to 2x (convoy effect on the
lift's post-engine Python), and would also need cancel tokens in `milp_driver.rs` and
`spatial_tree.rs`, checkpoints in the un-lifted arm's Python and a thread-safety audit
of `solve_model`. A subprocess avoids the GIL, but the child's 0.46–0.72 s startup
(spawn plus import) both delays the dense answer and taxes the lift while it runs, and
a `from_nl` model must be re-parsed in the child (its pickle carries a marker that
refuses use).

**What would reopen it.** An un-lifted arm whose pre-kernel work is far cheaper or
GIL-free: dense n=15 s0's un-lifted solve is 1.28 s, of which 0.44 s is Rust, and
`ex1265`'s is 8.7 s, of which 5.6 s is the kernel's Python seed heuristics
(`integer_local_search` sub-NLPs). With that, the thread design above is the one to
re-measure.

## 88. #1962: per-node convex-quadratic separation and the integral-point probe in the native kernel (2026-10-26)

**Problem.** The native spatial kernel solved each node LP once. It relaxed every
product by its own McCormick envelope, so a *convex* quadratic form
`F(w) = Σ a_k w_k = xᵀQx + lᵀx + c` with `Q ⪰ 0` lost its convexity. On `main`
@ `1eba005` at 120 s:

| instance | status | dual bound | optimum |
|---|---|---:|---:|
| nvs23 | node limit (100k nodes) | -1254.8 | -1125.2 |
| nvs24 | time limit (88.7k nodes) | -1614.6 | -1033.2 |
| nous1 | time limit (63.6k nodes) | 1.207 | 1.567 |

**Mechanism.** `crates/discopt-core/src/bnb/convex_quad_cuts.rs` builds the form from
the spec (each quadratic lifted column is `w = (a₀ + aᵀx)(b₀ + bᵀx)`). It is built for
the objective and for each fixed `<=` row, restricted to their quadratic lifted
columns, with at least 2 and at most 300 variables.

- **Convexity is proven.** A Cholesky of `Q − cI` is run with `c` at least Rump's
  rounding bound. A semidefinite `Q` is certified as `Q + τI ≻ 0`; the cut then
  subtracts `τ·diam²` over the global box.
- **The cut.** At the node LP point it adds the tangent
  `−Σ a_k w_k + (2Qx̂ + l)ᵀx <= x̂ᵀQx̂ − c`. The right side is loosened by a `γ_n`
  bound on every rounding error over the global box.
- **The loop** (`spatial_tree.rs::separation_loop`). Each round re-solves warm, with
  the new slacks basic. The node keeps the best safe bound of any round. An
  undecided round is dropped.
- **Inheritance.** Children inherit the cuts that are binding at the node's final LP
  (`binding_cuts`). A cut whose slack is basic is dropped together with that slack,
  so the parent basis stays exact.
- **Probe.** The integral-point probe (`int_fix_probe`) handles an integral LP point
  at which some term is not tight. It fixes the integer columns and re-solves once
  per assignment. The resulting point goes through the normal acceptance test and
  pricing.

**E1 (nvs23/nvs24, kill criterion: no bound gain on both).** Passed, at 120 s:
- **nvs23** certifies -1125.2 in 211 nodes (14.7 s wall, 0.83 s of node LP), with 4
  forms, 653 rounds and 2,128 cuts.
- **nvs24** with the separator alone ends at the node limit. Its bound is
  -1033.20003 against an optimum of -1033.2, but its incumbent stays at the seed's
  -1031.8, because the kernel never reached a McCormick-tight vertex. That primal
  gap is what the probe is for. With the probe, nvs24 certifies in 467 nodes and
  17 s, and one probe found the optimum. `DISCOPT_NATIVE_NLP_PRIMAL=1` instead of
  the probe also certifies it (512 nodes).

**E2 (nous1: what SCIP's cuts buy).** pyscipopt 6.3 / SCIP 10. All separator plugins
were set to `freq=-1`, then switched back one at a time:

| SCIP setting | root bound | full solve |
|---|---:|---|
| default | 0.3451 | 4,269 nodes, 4.8 s |
| no separator plugins | -0.2814 | |
| RLT only | -0.2814 | |
| aggregation (c-MIR) only | -0.1145 | |
| aggregation + RLT | **0.3451** | |
| interminor only | -0.2361 | |
| aggregation off | 0.3451 | 5,259 nodes, 5.8 s |
| RLT off | | 29,798 nodes, 36.5 s |
| aggregation and RLT off | | 30,785 nodes, 37.7 s |
| nonlinear-handler branching off (`constraints/nonlinear/branching/external`) | | **44,731 nodes, 47 s** |

Every nlhdlr ablation (bilinear, quadratic, convex, concave, perspective, soc)
stays within 3,222–4,269 nodes.

**What E2 shows.**
- Aggregation + RLT reproduces SCIP's whole root gain.
- In the tree, aggregation is worth about 1.2× in nodes.
- SCIP's RLT is root-only (`separating/rlt/freq=0`, cuts go to the pool) and is
  worth 7×.
- The largest lever is the nonlinear handler's spatial-branching rule, at 10×.

**Re-scope.** nous1 is not a per-node-cut problem.
- **Family B (aggregation) is not built.** Even perfect c-MIR is a ~1.2× node lever
  on SCIP's own tree, against the ~100× node gap discopt has here (525k nodes at
  900 s against SCIP's 4.3k).
- **The remaining gap is spatial branching selection** (SCIP's violation-scored
  variable choice inside the nonlinear handler) **and root RLT.** discopt's kernel
  root (0.83 at 30 s after #1944's graduation) is already above SCIP's RLT-only root.
- nous1 has no convex quadratic form, so the separator does nothing on it
  (0 forms).

**Graduation panels** (`issue1944_rlt_panel.py --with-corpus`, 270 instances, 30 s,
interleaved, 2 workers, every incumbent `verify_point`-ed):

- **`DISCOPT_KERNEL_CONVEX_CUTS`** (ON `=1` against OFF `=0`):
  - **Cert-clean:** 1,620 checks, 0 problems.
  - **Where it fired:** the separator runs on 13 instances. 245 never reach the
    kernel, and the other 12 reach it with no convex form.
  - **Certificates:** gains nvs19 (time limit to 8.3 s) and nvs23 (time limit to
    14.3 s) and loses none.
  - **Nodes:** nvs13 349 → 23, nvs17 8,231 → 61 (6.5 → 3.6 s), nvs18 2,061 → 49,
    hydro 341 → 3, fuel 29 → 15.
  - **Bounds:** ex8_4_1's 30 s bound rises 0.588 → 0.598. nvs24's goes -3,243 →
    -1,033.20001.
  - **Noise on unreachable routes:**
    - The report also lists ex14_1_6 as gained. It is on a route the flag cannot
      reach.
    - sssd08-04persp (Python tree) moves too, on the same kind of route.
    - The headline "both certify" wall (571.9 → 591.6 s) is dominated by ex14_1_2
      (+15.9 s), which is also on a route the flag cannot reach.
    - The cause was load I added myself by running tests during the panel (§9).
      Re-measured idle: ex14_1_2 takes 1.8/1.9 s with the flag off and 2.0/1.8 s
      with it on.
  - **Graduated, default ON.**
- **`DISCOPT_KERNEL_INT_PROBE`** (both arms with the separator on; machine left
  idle):
  - **Cert-clean:** 1,620 checks, 0 problems.
  - **Where it fired:** 7 instances, 1–3 probes each.
  - **Certificates:** gains nvs24 (time limit to 16.5 s, 23,464 → 415 nodes) and
    loses none.
  - **Wall:** both-certify 594.1 → 595.2 s, total 1,640.4 → 1,627.5 s.
  - **Graduated, default ON.**

**Bound-changing, sound by construction.** Each cut holds at every feasible point. The
node bound stays the Neumaier–Shcherbina bound on the final LP's duals, and
`Infeasible` still needs a verified Farkas ray. Rust tests:
- `convex_quad_cuts::tests`: certification, and no feasible point on a 51×51 grid
  violating a cut, including the semidefinite case;
- `convex_cut_loop_tightens_root_and_certifies_the_same_optimum`, cold and warm;
- `binding_cuts_drops_basic_cut_rows_and_their_slacks`;
- `int_fix_probe_accepts_only_tight_points`.

Python: `test_1962_kernel_convex_cuts.py`. Its slow tests certify nvs23 and nvs24 on
defaults at 120 s.

## 89. #1970: spatial branching variable selection in the native kernel (2026-10-26)

**Hypothesis.** #1962's E2 measured that SCIP's nonlinear-handler branching rule is
worth 10x nodes on nous1 (`constraints/nonlinear/branching/external=True`: 4,269 ->
44,731), while the native kernel split the widest operand of the single term with
the largest absolute McCormick gap, at the LP value, with no spatial pseudocost.
Kill criterion (from the issue): the prototype must cut the nodes nous1 needs to
reach a bound of 1.40 by at least 3x against the gap rule.

**SCIP ablation first** (pyscipopt 6.3 / SCIP 10, nous1, nodes to optimal):
default 4,269; `pscostweight=0` 12,295; `violsplit=u` 4,532; `branching/midpull=0`
4,679; `midpull=0` and `clamp=0` 27,146; `pscostweight=0` and `midpull=0` 21,945.
The 10x is two things: pseudocosts (~3x) and a split point kept away from the box
bounds (~6x once both of SCIP's guards are off).

**Prototype** (`SpatialTreeConfig::spatial_score`, `spatial_pscost_weight`,
`spatial_midpull`): every operand of every violated term is a candidate; its
violation score is the sum of those terms' gaps split evenly over their operands;
a spatial pseudocost per side (bound gain per unit of width cut off, recorded as
each spatial child is solved; an unobserved side takes the mean) gives the product
of the two children's estimated gains; each component is divided by its maximum
over the candidates and the two summed. The split point is `m * mid + (1 - m) * lp`.

**Entry experiment, nous1 at 120 s** (default solve, 3 runs at a time on 4 cores):

| rule | result | bound | nodes |
|---|---|---:|---:|
| legacy | time limit | 1.2099 | 64,333 |
| legacy column, midpull 0.75 + clamp 0.2 | time limit | 1.2473 | 72,667 |
| violation score only | time limit | 1.4618 (with midpull) | 14,293 |
| score + pseudocost, LP-value split | time limit | 1.4973 | 21,328 |
| score + pseudocost + clamp 0.2 | **optimal**, 73.5 s | 1.56707 | 19,475 |
| score + pseudocost + midpull 0.75 | **optimal**, 32.4 s | 1.56707 | 11,921 |

The legacy rule never reaches 1.40 in 64k nodes; the full rule certifies in 11,921.
Not killed. The split point alone does nothing for the legacy column; the score
alone does not certify; together they do, as in SCIP. Midpull subsumes the clamp
(the point is then at least `m / 2` of the width from either bound), so only
midpull shipped.

**Shipped: `DISCOPT_KERNEL_SPATIAL_BRANCHING`, graduated default ON** (`=0` is the
legacy rule; score + pseudocost weight 1 + midpull 0.75). Section 5 panel
(`issue1944_rlt_panel.py --with-corpus --on-env DISCOPT_KERNEL_SPATIAL_BRANCHING=1`,
270 instances, 30 s, interleaved, every incumbent `verify_point`-ed; the rule fires
on 69 by `tree/spatial_score_picks`):

* cert-clean: 1,620 checks, 0 problems;
* certified +wastewater05m1 (162.26 -> certified 229.70 in 18.2 s), none lost;
* where both certify: nodes 100,642 -> 65,272, wall 631.8 -> 608.1 s (tanksize
  17,375 -> 519 nodes, 18.0 -> 2.5 s); total wall 1705.7 -> 1671.5 s;
* 30 s bounds on the fired instances neither certifies: tighter on nous1 (0.83 ->
  1.5668), ex5_2_5, nvs24, wastewater15m1; looser on ex8_4_1 (0.5886 -> 0.5854),
  nvs19 (-1154.1 -> -1161.4), nvs23 (-1633.6 -> -1643.7).

At 120 s on those 7 (interleaved): +nous1 (32.5 s), +wastewater15m1 (54.5 s); nvs19
certifies in both; ex5_2_5 -7,857 -> -7,291 (node limit); ex8_4_1, nvs23, nvs24
within 1%; none lost, no bound past its optimum. 24 instances where the rule never
fired show node drift between arms too (non-kernel routes, wall-clock-gated work),
so a node change on one instance is not by itself attributable to the flag.

`DISCOPT_SCALE_FREE_BRANCHING` (opt-in) also scales the score's gaps by the aux
columns' root widths, which keeps its units-invariance test exact under the new
rule (Haverly 2 in 1/10/100 barrels: 97/97/91 nodes without that, equal with it).

**Re-run on the merged base (with #1969's graduated convex cuts and integral-point
probe).** The panel above predates #1969, so it was run again after the merge,
`--off-env DISCOPT_KERNEL_SPATIAL_BRANCHING=0` (the flag is now default ON), same
protocol; the rule fires on 61:

* cert-clean: 1,620 checks, 0 problems;
* certified +ex8_4_1, +nous1 (23.9 s), +wastewater05m1 (16.6 s);
* the report lists `st_e40` as lost. It is not the flag's: it routes to the Python
  tree, the rule never runs (`spatial_score_picks` absent in both arms), and the
  OFF arm certified at 29.7 s of a 30 s limit. Re-run sequentially at 60 s, both
  arms certify in 9 nodes and 41-42 s (twice each);
* where both certify: nodes 93,360 -> 61,380, wall 477.6 -> 461.5 s (on the 56
  fired instances 38,094 -> 10,444 nodes, 121.0 -> 108.8 s; tanksize 17,375 ->
  519); total wall 1518.6 -> 1477.9 s;
* fired but uncertified at 30 s: ex5_2_5 -8,010.7 -> -7,766.8, wastewater15m1
  1,947.3 -> 2,382.9 (opt 2,446.4), both tighter.

nous1 on the merged base at 120 s: OFF time limit, bound 1.2411 after 78,459
nodes; ON optimal in 11,921 nodes, 23 s.

**#1970 status.** nous1 certifies at 120 s (Done item 1); the flag passed the
section 5 panel, on the merged base too, and graduated (Done item 2).

## 90. #1975: RLT against an unbounded factor's lower bound does not close prolog's root ray (falsified 2026-10-26)

**Question.** #1966 pinned an exact negative-cost recession ray of `prolog`'s root
McCormick LP: `c^T d = 3712 - fl(3340.8) - fl(371.2) = -1.7053e-13`. #1975 asked two
things. Does the nonlinear model itself follow the ray? And does hypothesis H remove
it? H multiplies each shared-budget row by the lower-bound factor `(x_k - l_k) >= 0`
of the product factor `x_k` that is unbounded above (`x0`, `x1`).

**Step 1: the nonlinear model is bounded below, by a thin margin.** Divide every open
column by `T = x7 + x8`, with `a = x7/T` and `u_k = x_k/T`. The bounded block
(`x2..x5`, `x9..x17`) stays O(1), and C7..C10 lose their constants. The asymptotic
objective slope is `cap(a) - P`, where `cap = 3712 a + 5000 (1-a)` and
`P = u0 (x2+x3) + u1 (x4+x5)`. If the minimum is positive, `f -> +inf` along every
unbounded sequence. If `T` stays bounded, `x18`, `x19`, `x0` and `x1` are bounded
too, and so is `f`.
- SCIP, solved globally: `min (cap - P) = +0.034901`, status optimal, primal = dual.
  It is attained at `a = 0.4998`, `u = (2.2708, 4.9847)`.
- Cross-check with HiGHS LPs at fixed `(u0, u1)`, where the limit is an LP: a 120x120
  grid gives 18.54. Three zooms on the ridge give 0.684, 0.0737 and 0.0403, which
  approach SCIP's value from above.

Both scripts are in `docs/dev/data/1975-prolog-limit/`. So prolog is **not**
uncertifiable over its doubles. But the margin is about 0.035 against a capacity of
about 4000, i.e. ~1e-5 relative.

**Step 2: H is falsified on the probe.** `test_1975_prolog_rlt_ray_survives.py`
builds the RLT rows generically from the captured root `MilpRelaxationModel`. It
names no prolog row or column. A row qualifies when every column it touches has a
finite box. A factor qualifies when it is a product factor that is open above. Where
a product `x_k x_j` was not lifted, it is lifted with McCormick in `x_k`'s
lower-bound factor only. The exact ray search is then re-run: a float vertex,
recomputed in rationals with active-set repair, then every row checked exactly.

| box | H as stated (2 rows) | every finite-box row x every open factor (10 rows) |
|---|---|---|
| FBBT | exact ray, `c^T d = -1.7053e-13` | exact ray, same cost |
| FBBT + root `run_obbt` | exact ray, same cost | exact ray, same cost |

A mutation that prices `x7` 1e-9 higher, so that the binary excess is gone, makes
all four arms fail with `c^T d = +1.0e-9`, so the probe is not vacuous. An
independent hand-built limit LP (`limit_rlt.py`, `exact_ray.py` in the same
directory) gives the same verdict. It covers the bare
McCormick LP, H, and the full family, on both boxes. Its slope reaches `0` in every
case, and an exact rational ray is found for each of the six with 288 exact row
checks.

**Why.** In the scaled limit the RLT rows bind `x0*x_j` to `u0 * z0` and `x1*x_j` to
`u1 * z1`. Here `z0` and `z1` are two **independent** points of the bounded
polytope. The nonlinear model forces `z0 = z1 = x`. The 0.035 margin lives entirely
in that shared point: with the points decoupled, both `x2 + x3` and `x4 + x5` can
take their individual maxima, and the slope reaches 0. No bound-factor RLT of
level 1 couples them. Doing so needs the products `x0*x1*x_j`, whose two factors are
both open.

**Kill criterion met at step 2.** No pass ships, and no flag or audit row is added.
Step 3 (the 120-instance class panel) was not run, because H fails on the probe it
was designed for. #1975 is closed with this record. A relaxation that certifies
prolog would have to keep the coupling `z0 = z1`, for example through a
perspective/projective reformulation in `1/T` that turns the recession problem into
a bounded one. It would also have to resolve a ~1e-5 relative margin. That is new
work, not this hypothesis.

## 91. #1978: the spatial stall on a bounded bilinear piece -- native fixed by #1970, Python tree fixed here (graduated 2026-10-26)

**Probe.** #1975's rescaled prolog outer piece: 21 bounded columns, products `u_k * x_j`
of narrow factors `u0, u1 in [0, ~5]` against wide partners `x2..x5 in [0, ~7000]`,
margin about 1e-5 relative. §90 measured discopt stalled at bound `-1e-12` after 1.17M
nodes, against SCIP's 10,243.

**Native kernel: already fixed by #1970** (default ON since this morning). `DISCOPT_KERNEL_SPATIAL_BRANCHING`:

| `=1` (default) | `=0` (legacy) |
|---|---|
| optimal, bound 0.03486, 3,579 nodes, 3.4 s | bound `-1.2e-12` after 100,000 nodes |

Native variants (`kwargs` overridden), all certify: score + pseudocost + midpull 3,579
nodes; score + midpull 71; score + pseudocost 481; **score alone 57**. The violation
share is what carries it.

**Python tree: the same stall, and it is the main spatial engine on this class.** A
5 s route census of the 287 panel instances: **154 run the Python spatial tree, 7 the
native kernel** (the rest are convex, MILP or other routes). The Python tree's
`select_spatial_branch_variable` bisects the widest column relative to its root range
across every continuous column, linear-only ones included.

*Port, three attempts.*
1. **Envelope spread at `result_sols`:** `result_sols` is usually the node NLP point.
   Fired 1,101 times, bound unchanged.
2. **Envelope spread at the node LP point** (a new per-node score-point channel):
   unchanged. The branch counts showed why: it split `u18`/`u19` most, which the model
   uses only linearly.
3. **The model's own terms.** The engine's `bilinear_map` also holds the products RLT
   lifts (#1944); scoring those gaps was the defect. Scoring the model's own terms
   (`NonlinearTerms`), it splits only `u0`/`u1`.

| Python tree | result |
|---|---|
| legacy | bound ~0 after 2,463 nodes / 120 s |
| score rule | bound 0.034931 in 75 nodes (tree exhausted); `optimal` at `abs_gap_tolerance=1e-3` in 71 nodes |

The residual gap at tight tolerances is not branching. The root fixpoint and OBBT ran
with a cutoff of 0.0349313, an incumbent below the native kernel's certified 0.0349502
that was later withdrawn (the reported incumbent is 0.0349575). The bound then stays at
that cutoff, honestly uncertified. The incumbent was most likely tolerance-feasible, the
same ill-conditioning as §90.

**Section 5 panel** (`flag_onoff_corpus_panel.py --flag DISCOPT_PY_TREE_SPATIAL_SCORE`,
287 instances, 20 s, interleaved; data in `docs/dev/data/1978-1982-panels/`):
- **Cert-clean:** 460 incumbent checks, 0 false bounds. The certification flips
  (`slay06m` +, `smallinvDAXr3b100-110` -) are on instances where the rule never fired;
  `smallinv` has an identical node count, 25,473, in both arms.
- **Fires on 31 instances.** Where both certify: nodes 218 -> 168, wall 73.1 -> 66.0 s.
- **Uncertified bound moves, replicated 3x:**
  - tighter 3/3: `chenery` (-1194.6 -> -1184.1..-1188.8), `pointpack06..14` (max;
    0.83 -> 0.49..0.69);
  - looser 3/3: `knp3-12` (max; 5.46 -> 7.72; dual best 2.28), `hybriddynamic_varcc`
    (-0.6%);
  - `nvs05` overlaps.

`knp3-12` packs 12 points on a sphere. Its gaps are spread over many symmetric squared
distances, where round-robin bisection suits the symmetry and a violation score
concentrates.

**Split point.** The panel above used #1970's midpull of 0.75. Smoke then failed two
`test_sign_envelope` certificates under it: a discontinuity at a box midpoint
(`sign(x) == 0` on `[-2, 2]`) never lands on a child boundary. The shipped rule splits
at the **midpoint**, which is the legacy split; the native score certifies without
midpull too (57 nodes).

**Re-run on the midpoint variant** (`panel1978_midpoint.jsonl`):
- **Cert-clean:** 460 checks, 0 false bounds. All four certification flips (+3 / -1)
  are on instances where the rule never fired.
- **Fires on 30.** Where both certify: nodes 215 -> 191, wall 66.6 -> 64.2 s.
- **Bounds:** tighter on `chenery`, `hybriddynamic_varcc` and `pointpack06..14`
  (0.82 -> 0.50 on `pointpack06`); looser on `knp3-12` (5.46 -> 7.86).

**Graduated** default ON; `=0` restores the longest-edge rule.

**#1978 is closed:** the stall is gone on both engines.

## 92. #1979-#1982: bounds through function domains, poles and fractional powers (graduated 2026-10-26)

**Probes.** #1975's census (§90) found 7 instances where SCIP's presolve closes a
negative-cost recession ray that discopt's root LP keeps (`chakra`, `wallfix`,
`ex8_5_2..6`), plus `ex8_5_1` and 3 with rays only on lifted columns (`hhfair`,
`launch`, `like`). Each fix below is general and was built against the probe, then
measured on the whole panel.

| issue | probe | mechanism (flag) | result |
|---|---|---|---|
| #1979 | `ex8_5_1..6` | affine domain rows of `log`/`sqrt`/fractional powers to the LP and OBBT, structural FBBT domain pass (`FBBT_SIGN_DOMAIN`); tangent half of a 1-D envelope at a closed-edge pole, one-sided negative power (`POLE_ENVELOPE`); Cauchy root bound of the cubic EOS (`POLY_ROOT_BOUND`); `x log x` atom on `[0, hi]` (`ENTROPY_ATOM`) | `None` -> finite on all six, every bound below MINLPLib's best |
| #1980 | `chakra` | verified monotone inversion of `x^p`, non-integer `p > 0`, in FBBT (`FBBT_SIGN_DOMAIN`) | `None` -> -183.88 (opt -179.13) |
| #1981 | `launch` | a power of a positive base enclosed `>= 0` (`POLE_ENVELOPE`): `x**-0.1959` on `[5, inf)` dipped to `-5e-324` | certifies 2257.79756 (= MINLPLib opt) in 5 nodes |
| #1981 | `hhfair` | product-equality rule takes a straddling factor's sign from an LP over the linear rows (`FBBT_SIGN_DOMAIN`) | `None` -> -109.68 (best -87.159) |
| #1981 | `like` | none: a Gaussian-mixture likelihood with `sigma >= 0` is unbounded below (-ln 10 per decade of `sigma`) | "no bound" is correct |
| #1982 | `wallfix` | non-integer power domain shipped; the one-sided product division **declined** | root LP still unbounded |

**#1982's product rule is the retired `DISCOPT_FBBT_ONE_SIDED_DIV`.** `x * y == 1`,
`y >= 0` => `x >= 0` is the #1616 rule, retired on 2026-10-05 after its 29-instance
panel lost two certificates at +11 % wall (audit row). The first bundle panel carried
it again; its only measured gain was `wallfix`'s bound. It was removed, and the bundle
re-measured without it. A narrower variant (tighten only an infinite side) was
measured against the audit row's 29 instances and retired too (§93).

**Section 5 panel** (`flag_onoff_corpus_panel.py` with all four flags, in-repo corpus
+ the 227-instance class = 287 instances, 20 s, interleaved; the 38 differing instances
replicated 3x; `docs/dev/data/1978-1982-panels/panel_bundle.jsonl`, `rep_bundle_*.jsonl`,
`aggregate_bundle.py`):
- **Cert-clean:** 463 incumbent checks, 0 bounds past a reference, 0 errors.
- **Reproducible gains (4/4 runs):** a bound where OFF has none on `chakra`,
  `ex8_5_1..6`, `hhfair` (8); `launch` certified (OFF 0/4); `prob07` 87,193 -> 134,073.
- **Reproducible loss:** `chenery` -1184.6 -> -1189.6 (0.4 %). Root bound identical
  in both arms (-1211.4994); node-limited at 50 the trees diverge (71 vs 57 nodes), so
  it is the search path, not a weaker relaxation.
- **Noise, not the bundle:** `ex14_1_2` certifies at 25-28 s in both arms at 60 s
  (identical bound, 3 nodes), so the 20 s limit splits it (OFF 1/4, ON 2/4); `slay06m`
  certifies 3/4 in both arms; the `autocorr_bern*`, `sssd*`, `smallinv*` differences
  flip both ways across replicates.

Graduated: all four default ON, `=0` opts out.

## 93. #1982 item 1: the narrowed one-sided product rule -- retired as measured (2026-10-26)

**Hypothesis.** The retired #1616 rule (`DISCOPT_FBBT_ONE_SIDED_DIV`, audit row) lost
gancns/waternd1 certificates by tightening *finite* sides. Restrict it to replacing an
*infinite* side of a scalar variable: `a * b = w`, `w` excluding 0 by more than `FEAS_TOL`,
`b` touching 0 from one side, so `a` gets its sign. `wallfix` (`objvar * x2 = 1`,
`x2 >= 0`, objvar free; root LP unbounded) would keep its root bound, and the 29 would not
be hurt. **Kill criterion:** it fires nowhere but `wallfix`, or it fails §5 on the 29.

**Entry experiment.** OFF vs ON root `fbbt_box` over all 1,609 MINLPLib `.nl` files at
120 s: 1,568 compared, 41 timeouts. It fires on **wallfix only**, and on none of the
29-instance #1616 set. The waterund22/25 loosening therefore cannot arise under this rule;
the narrowing sidesteps it rather than explains it.

**§5 panel** (109 instances, 30 s, interleaved, a subprocess per arm, 174 feasibility
checks):

- **Cert-clean.** 0 problems, certified 59 -> 59.
- **Gain.** One bound where none: `wallfix`, 0.0 against opt 1.0000047, uncertified in
  both arms.
- **Noise elsewhere.** Every other moved number is timing. A trace build counted 0 fires
  in full solves of the 7 instances that moved, against 5 on `wallfix`.
- **Wall.** 1749.4 -> 1724.4 s (paired sd 2.1 s/instance).

**Verdict: kill criterion met. Not shipped.** It is sound and costs nothing, but its whole
benefit is one named instance's uncertified root bound (CLAUDE.md §2). Rule and tests are
kept as `docs/dev/data/1978-1982-panels/free_sign_1982_retired.patch`.

**Reopen** when another corpus shows the free-sign product firing as a class, not as an
isolated instance.

## 94. #1995: the kernel's cutoff propagation collapsed node boxes to slivers (2026-10-26)

**Symptom.** `gdp.simplex` of `either_or([[x >= 4, y >= 1], [y >= 6, x >= 1]])`
(minimise `x + y`; 10 continuous columns) ended `time_limit` at 30 s after ~59k
nodes with bound 4.9721, where the source model certifies 5.0 at the root. The
issue's candidate causes (weight branching, envelope refinement on the weight
products) were measured first and are **not** the cause:

* The Python tree (`DISCOPT_NATIVE_SPATIAL_KERNEL=0`) certifies in 3 nodes; the
  kernel never does. A box of +-0.01 around the optimum still took the kernel 14k
  nodes, so the stall is not in x/y.
* 4.9721 is not a tree bound at all: the kernel exits *bound-less* and the number
  is #933's root-relaxation fallback. Every second node LP was undecided (2,257 of
  4,437 in a 4 s run; 38 of the first 40 `numerical`).
* Bisecting the kernel's options on the captured spec: `initial_incumbent` alone
  turns the root from `bounded 4.99999995` to `undecided`, and
  `run_propagation=false` certifies at node 1. The node FBBT applies the cutoff
  `x + y <= 5 + 1.5e-8` against `x >= 4, y >= 1`, leaving x/y with widths
  2.0e-8/1.7e-8 and two weights ~5e-9. The McCormick LP over that box ends
  `Numerical` (its objective at bail 4.99999999999993); the undecided arm branches
  a weight column and every child inherits the sliver.

This is #1983's class, a cutoff at the LP optimum collapsing the box, reached by a
different door: #1983 fixed the Python-side cutoff-OBBT box, and its root probe
runs without the incumbent, so it reports the box decided.

(An aside measured on the way: rewriting each clause `sum_j l_j p_j <= 0` as
`p_k + sum_{j != k} l_j (p_j - p_k)` under `sum_j l_j = 1` makes two of the four
clauses linear and certifies in 7 nodes. It sidesteps the sliver on this instance
only; not pursued.)

**Fix: `DISCOPT_KERNEL_UNDECIDED_RETRY`** (`SpatialTreeConfig::undecided_unpropagated_retry`).
An undecided node LP over a propagation-tightened box is re-solved over the box
the node was pushed with. That box contains the region (propagation removes only
points infeasible or no better than the incumbent), so its bound, Farkas proof and
McCormick-tight points hold for the region; the node is solved exactly as
`run_propagation=false` would solve it. Captured spec: 22,190 nodes / 11,133
undecided / bound-less at 10 s -> optimal at node 1. Fixed boxes with the
incumbent at the box optimum: 12 of 16 roots undecided OFF, all 16 decided ON,
every ON bound <= the closed-form box optimum and >= OFF.

**Section 5 panels** (30 s, interleaved, every incumbent `verify_point`-ed):

* `issue1944_rlt_panel.py --with-corpus --on-env DISCOPT_KERNEL_UNDECIDED_RETRY=1
  --fired-stat tree/prop_retries`, 271 instances, fires on 4: cert-clean, 1,626
  checks, 0 problems; certified +nous1; tighter 30 s bounds on the other three
  (ex5_2_5 -8030.0 -> -8024.4, tln6 15.2187 -> 15.2225, wastewater15m1 2269.6 ->
  2283.8). Re-run interleaved on an idle machine, 2 reps: nous1 OFF time limit
  (30.8/30.7 s), ON optimal (24.0/24.3 s, 20 retries). The listed loss
  `pointpack04` routes to the Python tree (probe absent in both arms); both arms
  certify in 29 nodes / 3.5-4.0 s on re-run -- its ON row ran while a test suite
  loaded the machine.
* `issue1995_gdp_panel.py`, 54 cases (every serialize bound-neutral case plus
  jobshop, ex1_linan_2023, small_batch under `gdp_method="simplex"`): cert-clean,
  424 checks, 0 problems; fires on #1995's case only (time limit -> optimal);
  the other 53 node-identical (171 -> 171); total wall 61.5 -> 34.9 s.

Graduated default ON; `=0` restores the legacy undecided arm. Note: since #1993
the `issue1944_rlt_panel.py` subprocess called `_solve_one` without its new
`stat` argument, so it would have crashed every row; fixed here (it now forwards
`--fired-stat`).

## 95. #1975 reframed: the 1/T outer piece, entry experiment (2026-10-26)

**Reframing.** After §90, #1975 was reframed. Under #1869 unbounded branching an
outer piece `T >= M` keeps its recession ray forever, so nothing ever prunes it.
The proposal is to rescale that piece by `x_open = T u`, `s = 1/T` in `[0, 1/M]`,
dividing each row by its leading power of `T`. The piece then becomes a **bounded**
problem in which no product is lifted against an infinite factor, and it is pruned
when its certified `min f/T` beats the incumbent. Kill criterion: fewer than 3
instances with (a) an uncertified root LP whose negative-cost ray lies on open
columns and (b) an outer piece the mechanism can fathom; or discopt cannot certify
prolog's transformed piece (step 4). The scripts and the per-instance census are in
`docs/dev/data/1975-prolog-limit/`.

**First, a retraction of a step-1 reading (§90).** §90's `+0.0349` is the
*asymptotic* slope, and it stands. But reading it as "f > 0 on any outer piece"
was wrong. In the original variables, SCIP finds points with `x7 + x8 >= 230` and
`f = -4.5e-8`. Measured exactly, such a point violates the budget rows C5/C6 by
7.4e-7, which is inside SCIP's 1e-6 feasibility tolerance. At its `u` the §90
limit LP is infeasible. The relative margin, `0.035 / 4356 = 8e-6`, is the same
order as a solver's feasibility tolerance. Further out, SCIP's best points do track
the slope:

| `x7 + x8 >=` | SCIP best point | `0.0349 T` | SCIP dual bound |
|---|---|---|---|
| 230 | ≈ 0 | 8 | ≈ 0 |
| 2.3e4 | 870 | 801 | 1.5e-8 |
| 2.3e6 | 80,300 | 80,120 | 9.5e-7 |

**SCIP's dual bound on the untransformed piece never leaves 0.** Its relaxation has
the same decoupling. With `numerics/feastol = 1e-9`, SCIP's LP solver aborted with
"unresolved numerical troubles". So SCIP on the raw piece is not an oracle for (b).

**Step 4 (prolog, the transformed piece; `prolog_projective*.py`).** The rescaled
piece, with `T = x7 + x8`, `M = 1e4` and 20 bounded variables:
- **SCIP:** optimal, `min f/T = +0.034912`, primal = dual, 10,243 nodes, 3.0 s. The
  mechanism is sound, and the piece certifies with a solver whose bilinear search is
  strong enough.
- **discopt:** incumbent 0.034952, but the bound is `-1e-12` after 1,172,339 nodes in
  300 s. The Python tree (`DISCOPT_NATIVE_SPATIAL_KERNEL=0`) stalls the same way:
  bound -1.2e-10 after 1,181 nodes in 60 s. The bound looks like the safe-rounded
  zero of a node LP that never improves.
- **Localisation at `s = 0`, on a 4x4 grid of `(u0, u1)` sub-boxes:** 15 of 16
  certify or are infeasible in seconds. The one containing the optimum stalls.
  Split 3x3, its 9 sub-boxes all certify a positive bound in seconds. One hit its
  20 s limit, but with bound 8.82 > 0.

So discopt's relaxation can see the margin once `(u0, u1)` is partitioned. What
fails is its branching on the whole box. My reading, not yet measured: it splits the
wide `x2..x5` (range ~7000) rather than `u0`/`u1` (range ~5). **Step 4 fails as
discopt stands.** This is a bounded 20-variable bilinear problem that SCIP closes in
10k nodes, so the defect is independent of #1975.

**Class census (`census_2026-10-26.jsonl`).** The class was rebuilt as every
MINLPLib instance with <= 200 vars/cons that keeps an unbounded continuous variable
after FBBT: **227** (#1869's local 120-instance list was unavailable). discopt at
30 s, in parallel, not a timing measurement: 95 certified (94 optimal, 1 infeasible),
132 not, and none disagree with `minlplib.solu`. Of the 132, the root LP over the
FBBT box (rays: float verdict when the cost is < -1e-7, rational otherwise):

| root LP | n | instances |
|---|---:|---|
| certified (the tree is the bottleneck) | 55 | |
| uncertified, no negative-cost ray found | 33 | mostly `autocorr_bern*` |
| root analysis timed out (300 s) | 29 | mostly `autocorr_bern*` |
| uncertified, ray cost >= 0 | 1 | `ex14_1_7` |
| **uncertified, negative-cost ray** | **14** | below |

The 14 split three ways. The test for the second and third group is the side the ray
moves toward, after SCIP's presolve (`ray_side.py`):
- **The ray is on lifted columns only** (a missing or infinite envelope; 1/T does not
  apply): `hhfair`, `launch`, `like`.
- **SCIP's presolve closes the ray's side, and discopt's FBBT does not** (a
  bound-inference gap; 1/T is not the first fix): `chakra` (all 20 ray columns),
  `wallfix` (`objvar*x2 = 1` with `x2 >= 0` gives `objvar >= 0`), and
  `ex8_5_2`..`ex8_5_6`. **7 instances.**
- **The ray's side stays open after SCIP's presolve** (the 1/T candidates): `prolog`
  (quadratic), `mhw4d` (polynomial), `shiporig` (signomial with sqrt), and `ex8_5_1`
  (log/div, which rescales only if each log is of a ratio). **4 instances.** Walking
  a SCIP-feasible point along the ray (`ray_walk.py`): prolog stays feasible, as its
  ray is tight. `mhw4d`, `shiporig` and `ex8_5_1` leave the feasible set at `t = 1`,
  so their rays are relaxation artefacts.

**Verdict.**
- (a) passes: 4 >= 3.
- (b) is measured only on prolog: the transform is sound (SCIP, 3 s).
- Step 4 fails: discopt stalls on the bounded piece.

Per the stated kill criterion, the 1/T piece is not built now. The census found two
larger general defects ahead of it, and each one is a prerequisite or a bigger win:
1. **Bound inference that closes the ray's side.** 7 of the 14 have a root ray that
   SCIP's presolve removes and FBBT does not. That is more instances than the 1/T
   class, at a much smaller cost.
2. **discopt's spatial branching on bounded bilinear problems.** prolog's transformed
   piece needs >1.17M nodes without progress, against SCIP's 10,243. The 1/T piece
   cannot work until this is fixed, and the defect is general.

**Retraction (2026-10-26, after #1970 and #1978): "Step 4 fails" no longer holds.**
The kill criterion above was met at step 4 *only* because discopt stalled on
prolog's bounded rescaled piece. That stall was the general bilinear-branching
defect named in point 2, and it is now fixed: in the native spatial kernel by #1970
(on `main`, default ON) and in the Python tree by #1978 (branch
`claude/fbbt-sign-domain-1982`, not yet merged). Re-run of
`prolog_projective.py 1e4 300` on this branch after merging `main` (merge commit
`802c6b7`; `discopt.__file__` checked to be this worktree):
- native kernel (default): **optimal, `min f/T = 0.034952`, bound `0.034861`,
  `gap_certified=True`, 3,579 nodes, 5.4 s** (SCIP: 0.034912, 10,243 nodes);
- Python tree (`DISCOPT_NATIVE_SPATIAL_KERNEL=0`, without #1978): still stalls,
  bound `-1.2e-10` after 2,389 nodes in 120 s, as before.

So with the default solver step 4 passes, the stated kill criterion is no longer
met, and the 1/T piece is built: §96.

## 96. #1975: the 1/T outer piece, built and measured; `DISCOPT_OUTER_PIECE` retired (2026-10-26)

**What was built.** The model is covered by two pieces. Let `T = sum_k sigma_k (x_k - r_k)`
range over the *generators* among the open columns, where `r_k` is the column's FBBT
bound and a free column enters as `|x_k|`.
- The **inner piece** `T <= M` boxes each generator to `M` from its finite side and
  is solved by the ordinary pipeline.
- The **outer piece** `T >= M` is rewritten exactly through `x_k = r_k + sigma u_k/s`,
  with `s = 1/T` in `[0, 1/M]` and the generators' shares summing to 1. A row of degree
  `D` in the open columns is multiplied by `s^D`. Sums, products, divisions by
  bounded expressions, positive powers (padded to an integer degree), `sqrt` and
  `abs` are rewritten. A degree-0 argument of any other function is kept. Anything
  else declines.
- The outer piece's certified minimum `c'` of `M^d s^d f` bounds `f >= c'` on
  `T >= M` when `c' >= 0` or `d = 0`. The result is `min(inner bound, c')`, and the
  inner piece's incumbent is re-verified on the original model.
- **Generators:** the minimal set of open columns (greedy, in model order) whose
  boxing lets FBBT bound every other open column. For prolog this is `{x7, x8}`.
  Summing all 7 open columns into `T` instead made the outer optimum sit at
  `s ~ 7.5e-9`, where a 1e-6 row tolerance in the rescaled model is ~1e2 in
  original units. The certified `c'` came out negative (-3.6e-4 at `M = 1e4`), and a
  mapped-back point violated row 14 by 1.25. This was measured, not hypothesised.
- **Pinned by tests:** the rewrite is an exact identity on every row and on the
  objective, on 40 random points of a toy with open-above, open-below and free
  columns. Feasible-point sampling on prolog: 20 feasible points far out on `T` map
  to feasible points of the outer model, at or above its certified bound.

**prolog: the mechanism works.** Through `Model.solve` with the flag, at a 30 s limit:
`M = 1e4`, outer bound `349.49` (= `0.03495 M`, SCIP's slope `0.0349`), inner piece
certified. Result: **optimal, objective 8.2e-7, bound -9.75e-8, 956 nodes, 11.9 s**.
With the flag OFF: `feasible`, **no bound**, 29.7 s.

**Coverage of the class (`outer_piece_accept_227.jsonl`, structural, no solve).**
The rewrite accepts **183 of 227**. Of the rest, 19 decline on a division by an
open column, 9 on a non-generator share that stays unbounded, 8 on `log` of an open
column, and 3 on SOS rows. Of the census's four 1/T candidates (§95):
- `prolog` and `chakra` are accepted;
- `mhw4d` declines (unbounded share), and `shiporig` and `ex8_5_1` decline (division
  by an open column). §95 already found the rays of these three to be relaxation
  artefacts (they leave the feasible set at `t = 1`).

**Trigger, measured three times** (each a §5 panel run; earlier runs stopped once
they showed the trigger was wrong):
1. *Fire on every model with an open column* (first 67 rows,
   `outer_piece_panel_alwaysfire_partial.jsonl`). Models that certify anyway lost
   wall: autocorr_bern20-03 0.4 -> 2.4 s, clay0303hfsg 4.9 -> 13.0 s. Where the inner
   piece had less time than the whole solve, the bound weakened: autocorr_bern25-06
   -3648 -> -4792.
2. *Fire when a root-only probe (`max_nodes=1`, 10 % of the limit) gives no bound*
   (96 rows, `outer_piece_panel_probe_v1_partial.jsonl`). On the clay models the
   probe ran out of time before its root finished. clay0303hfsg went 4.8 -> 16.7 s
   for the same certificate.
3. *The same, but only when the probe finished its root (`feasible`/`node_limit`)
   with no bound.* This is the final panel below.

**The §5 panel (final trigger).** `flag_onoff_corpus_panel.py` (from
`claude/fbbt-sign-domain-1982`, with the child's stats filter changed to
`outer_piece`) was run as:

    --flag DISCOPT_OUTER_PIECE --solu minlplib.solu --extra-dir <227 .nl>
    --extra-list class_227.txt --time-limit 30 --jobs 2

It covers the 66 in-repo corpus files plus the 227-instance class, **287 instances**,
OFF/ON interleaved with the arm order alternating, load ~2-3 on 4 cores, 5050 s.
Rows are in `outer_piece_panel_2026-10-26.jsonl`.
- **Cert-clean: yes.** No incorrect certified objective, no infeasibility claim
  against a MINLPLib solution, and no bound beyond the oracle. Objective drift is 0
  on the 139 instances both arms certify. 465 incumbent feasibility checks were
  executed and none failed.
- **Net-positive: no.** Certified **146 OFF -> 140 ON**: gained `prolog`, lost 7
  (`smallinvDAXr{2,3,4}b100-110`, `smallinvDAXr4b{150-165,200-220}`, `clay0304m`,
  `sssd12-05`). Total wall is 4908 vs 4833 s.
  - The pieces were built on 27 instances: 15 certified through them, 12 stayed open.
    Besides prolog, they certified 14 that OFF certifies too, each slower (e.g.
    smallinvDAXr1b010-011 9.1 -> 20.2 s).
  - The smallinvDAX losses are convex MIQPs. A root-only solve gives them no bound,
    but the default tree certifies them. The pieces took their time, and the inner
    piece did not finish.
  - `clay0304m` and `sssd12-05` lost to the probe's cost alone (15.8 s and 11.4 s
    OFF, against the 30 s limit with load).
  - `chakra` is the one other instance where the pieces produced something OFF does
    not: a bound of -183.88 where OFF had none (optimum -179.13), but no certificate.

**Verdict: retired** (CLAUDE.md §5, outcome 2). No trigger repairs this. Even a
perfect one, firing exactly where the default solve ends without a bound, has a
ceiling of **one certificate on 287 instances: prolog**. CLAUDE.md §2 rejects a
benefit confined to a named instance. The other genuine-recession candidates either
decline structurally or have rays that are relaxation artefacts (§95). So knowing
when to fire costs another solve, and nothing pays for it. `DISCOPT_OUTER_PIECE`,
`modeling/_outer_piece.py`, its `Model.solve` entry point and its tests are deleted.

**Kept as a probe:** `docs/dev/data/1975-prolog-limit/outer_piece_prototype.py` (the
module verbatim), `outer_piece_solve_one.py` (reproduces prolog: optimal, 12.0 s at
30 s), `outer_piece_accept.py`, and the panel rows.

**What would change this.** A class of instances, not prolog alone, that all of
these hold for:
- the default leaves them without a bound;
- the rewrite accepts them;
- their generator-scaled slope is positive.

`#1979` (`ex8_5_*`: `x7/(x5-x7)`, `log(x5-x7)`) would add a division rule. That is a
rewrite of a ratio of two degree-1 forms, which is degree 0 and keeps the `s = 0`
closure only where the denominator's leading form is bounded away from 0. It is
the most likely route to such a class.

## 97. #1990: ex1252a's integer-product objective — both levers measured, the bound loss found in the node LP (2026-10-26)

**Problem.** ex1252a's objective is `Σ_k (c_k + 1800·x_{15+k})·x_k·x_{3+k}·x_{18+k}`,
`x0..x5 ∈ {0..3}`, `x18..x20 ∈ {0,1}`. On `main` + #1988 a 120 s solve ended at
bound 19,389 (optimum 128,894); SCIP's root is 25,019. The issue named two levers.

**Lever 1, exact lift of the integer products — killed.** The lift already exists:
#707's `integer.multilinear` (binary expansion + exact n-ary AND hull). Measured
root LP bound of ex1252a (`MccormickLPRelaxer.solve_at_node`, scratch probe), plain
and after FBBT + OBBT with the incumbent cutoff:

| model | root LP | FBBT + OBBT(cutoff) |
|---|---:|---:|
| as parsed (24 cols) | 0 | 0 |
| #707 lift (75 cols) | 0 | 0 |
| #707 lift + #721 coupling RLT (90 cols) | 0 | 0 |

The AND hull over fractional bits still relaxes every product to 0 at
`x18 = x19 = x20 = 1/3`. Below the issue's kill criterion (10,000).

**Lever 2, implied bounds into the product envelopes — entry measured.** Hand-built
indicator-face McCormick rows for `w_k = x_k·x_{3+k}·x_{18+k}`, valid because
`x_k, x_{3+k} <= 3·x_{18+k}` (face `y = 0` is the point 0) and `x_{3+k} >= x_{18+k}`
(face `y = 1` has `x_{3+k} >= 1`): `w >= x_k`, `w >= 3x_k + 3x_{3+k} - 9y`,
`w <= 3x_k`, `w <= x_k + 3x_{3+k} - 3y`. Root LP **2,986**, **6,165** after OBBT,
against 0 without them. Also below 10,000 at the root.

**What the probes found instead.** FBBT on the face `x18 = 1` returned `x3 in [0, 3]`.
`x18 = 0.0025·x9·x3` at `x18 = 1` with `x9 <= 400` implies `x3 >= 1`, which OBBT
finds and FBBT did not: the backward `Mul` rule divided by a factor only when that
factor's interval excluded 0. Per configuration node (`x18..x20` fixed or free,
FBBT box, node LP), every node bounded at **0**; with `x3 >= 1` added, the
fully-fixed configurations bound at 6–9k. That is lever 2 at the node level, and it
is general: a product that excludes 0 bounds each factor even when the other one
touches or straddles 0.

**`DISCOPT_FBBT_EXTENDED_MUL`** (`presolve/fbbt.rs`, `extended_mul_preimage`): for
`z = a·b` with `z` excluding 0 and `b` containing 0, `a ∈ z / (b \ {0})`, a ray
per side of 0 that `b` reaches (two rays for a straddling `b`, intersected with
`a`'s box before the hull), rounded outward. It declines when `z` contains 0, when
`b` is the point 0 (the infeasibility verdict is left to the forward pass) and when
the hull is the whole box. FBBT on the face `x18 = 1` then gives `x3 >= 1`,
`x9 >= 133.3`, `x12 <= 238.9`, the same values OBBT finds, and the configuration
nodes bound at 13.6k–87.3k.

**The tighter box made the tree worse.** ex1252a at 300 nodes: bound **73,740
OFF → 23,694 ON**, twice. A node-level trace of the B&B tree showed why: on the same
branching box, `x2 ∈ [2,3], x3 = 3, x19 = 1`, OFF bounded at 44,047 and ON at
14,522. ON's LP box was strictly inside OFF's in every coordinate. Logging each
`solve_at_node` call showed that ON's weak nodes are exactly the ones where the
first node LP gave no certified verdict and the #671 row filter dropped ~140 rows
before re-solving. OFF hits the same filter on a different node (19,889 vs ON's
73,448). Transplanting the relaxer's attributes one at a time onto a fresh relaxer
narrows it to one: `_rlt_applicable`. The level-1-RLT LP of that box does not
certify, while the same box without RLT certifies 47,742. Which nodes fail is
effectively chaotic, so any change to the boxes reshuffles where the filter strikes.
This is the ex1252 plan's layer L5 (`docs/dev/ex1252-certification-plan.md` §1),
and a candidate explanation for #1616's looser bounds under a tighter box (see below).

**`DISCOPT_RLT_STRIP_RETRY`** (`mccormick_lp.py`): when the RLT-augmented node LP
gives no certified verdict, re-solve the node without the RLT rows before the #671
filter. The re-solve takes the cold path with no inherited pool, because the pool is
stated over the RLT layout. Its verdict is kept when it certifies (an optimum, or a
Farkas proof of emptiness). RLT rows only tighten a relaxation that is valid
without them, the C-42 argument for pool rows. Counted in
`rlt_strip/{retries,certified}` and `mccormick_lp.RLT_STRIP_TOTALS`.

**ex1252a, three arms, equal load:**

| | 300 nodes | 600 s (≈283 nodes) | row-filter invocations / rows dropped (600 s) |
|---|---:|---:|---|
| neither flag | 73,740 | 56,665 | 37 / 5,254 |
| strip retry | 90,370 | 87,589 | 4 / 310 (34 retries, 32 certified) |
| strip retry + extended FBBT | 98,067 | 92,254 | 8 / 522 (39 retries, 36 certified) |

The 120 s target is out of reach in this container: the root's heuristics alone
take about 60 s (feasibility pump 31 s, integer local search 29 s), and a tree node
costs 1.3–2 s, mostly square and convex separation (75 s and 62 s of 125 nodes).

**Section 5 panels** (`discopt_benchmarks/scripts/issue1990_panel.py`; 30 s,
interleaved, own subprocess per solve, every incumbent `verify_point`-ed). The
population is MINLPLib ≤ 200 vars/cons with a proven status (384 instances), plus
the 40 in-repo corpus instances outside it. Each screen keeps only the instances
the flag can act on.

* Extended FBBT. The screen digests the FBBT box on the root box, both end faces
  of every integer variable and both halves of every continuous variable, OFF vs
  ON. It changes **42** instances. A/B on all of them: cert-clean (252 checks,
  0 problems), no certificate gained or lost. `kall_congruentcircles_c41`
  195 → 143 nodes; one bound looser at the limit, nous1 1.5618 → 1.5531 (opt
  1.5671); every other uncertified bound is equal. Total wall
  219.4 → 214.6 s on the 31, 91.0 → 91.8 s on the 6 added at ≤ 200, and
  121.7 → 121.8 s on the corpus 5.
* Extended FBBT on #1616's population. The retired rule fired on 29 instances; the
  20 tractable here (gancns, nvs01, st_e02/e08/e16, waternd1/2,
  transswitch0009p/r and 0014p/r, waterund01/08/11/14/17/18/22/25/36) are best
  known primals, not all proven. Two runs: strip retry in both arms, and strip
  retry off. Both runs: cert-clean (120 checks each, 0 problems), no certificate
  lost (#1616 lost gancns and waternd1). Every waterund bound is equal or tighter,
  including **waterund22 246.44 → 246.86 and waterund25 289.03 → 289.80**, the two
  #1616 recorded as looser. waternd2 1.0240e6 → 1.0438e6; total wall 512.0 →
  504.9 s. The strip retry never fires on these, so the RLT mechanism is **not**
  what loosened #1616's bounds. On the current base those losses do not reproduce.
* Strip retry. The screen is one ON solve, kept when the retry ran. It fires on
  **4** of 424 at 30 s: haverly 7, mathopt3 1, nvs16 9, ex8_5_4 1. ex1252a never
  reaches its tree in 30 s here and fires at longer limits. A/B on those plus
  ex1252a: cert-clean (30 checks, 0 problems), nothing gained or lost; haverly
  57 → 69 nodes, nvs16 229 → 197. A solve where the retry never runs executes the
  OFF path, so the other 419 are unchanged by construction.

**Shipped: both graduated default ON**, `=0` each restores the legacy path
(`DISCOPT_FBBT_EXTENDED_MUL=0` is byte-for-byte the division-only rule). They ship
together: extended FBBT alone loses on ex1252a (73,740 → 23,694 at 300 nodes) for
the reason above, and the strip retry removes that loss. The strip retry's own
measured gain is confined to ex1252a, the one instance where it fires inside a
30 s panel and changes a bound. It graduates as a guard of the C-42 class, which
removes a fallback that costs certified bound, rather than as a broad speedup.
That is a judgement call, and the owner may reverse it.

**Interim status (2026-10-26, superseded below).** Not certified at that point:
ex1252a's 600 s bound was 92,254 against 128,894, limited by throughput (root
heuristics about 60 s, about 2 s a node on the Python tree).

### 97.1 The native kernel certifies ex1252a (2026-10-27)

**Profile of the Python tree** (merged base, 100 nodes, cProfile): 11,102 LP solves
took 107 s, about 10 ms each; the square and convex separators took 43 s and 37 s
over 74 node solves, and OBBT probes another 33 s. The incremental fast path
declines (`column-count mismatch`): the cold build has 81 columns on the probe box
and 66 on validation boxes touching zero, because 15 opaque lifted columns appear
only on boxes excluding zero. So every node cold-builds, and a fixed incremental
structure cannot cover it.

**Why the kernel never ran.** `build_spatial_kernel_spec` declines a relaxation
with trilinear or multilinear terms, and the factorable lift leaves three
4-factor products `aux_k * x_k * x_{3+k} * x_{18+k}`.

**Entry experiment** (the objective written by hand as bilinear chains
`w = x0*x3`, `v = w*x18`, `u = x15*v`, default solve, 120 s): the kernel runs
**85,741 nodes and its bound reaches 128,893.741, the optimum**; it does not
certify only because its incumbent stays at 139,191. The relaxation and the
search are fine; the primal side is not.

**`DISCOPT_KERNEL_MULTILINEAR_SPLIT`** (`_relax/multilinear_split.py`, call site in
`solver.py`): for the kernel attempt only, each product of three or more distinct
scalar variables becomes a chain of bilinear auxiliaries (binary, then integer,
then continuous factors, canonical within each group so prefixes are shared; aux
bounds are interval products; a factor at the `1e20` sentinel declines the pass).
Exact reformulation; points are verified on the split model and on the problem
posed; the result reports the caller's columns. Probe `tree/multilinear_split_cols`.

**`DISCOPT_NATIVE_NLP_PRIMAL`** (#1522's in-tree local NLP, default OFF, panel
owed) supplies the primal side: with both flags a default solve certifies ex1252a
at **128,893.741 in 33 s, 2,048 kernel nodes** (SCIP: about 1,900). Its first
panel failed, though: over 424 instances at 30 s it fired on 60, gained none and
**lost nous1 and genpooling_lee1**, wall +2 %. Per-call logs showed why. Each call
rounds the integer columns of the node's LP point and fixes them; at a fractional
point that rounding is a guess the NLP rarely repairs, at 1-3 s a call
(genpooling_lee1: 10 calls, 10 s of 30, none productive). On ex1252a the 8 calls
at fractional points failed and the one at a point integral on every integer
column found the optimum in 0.06 s.

**`DISCOPT_HOOK_INTEGRAL_POINTS`** (Rust `spatial_tree.rs`, default ON under the
hook; `=0` is the #1522 schedule): on a model with integer columns each
power-of-two call is held until the next node whose LP point is integral on every
integer column with an integer assignment not yet tried (SCIP's sub-NLP rule).
Continuous models keep the #1522 schedule, and accepted kernel incumbents are
still polished. At 30 s: ex1252a 33 -> 18.1 s, nous1 uncertified -> 27.5 s,
genpooling_lee1 uncertified (no incumbent) -> 21.7 s (OFF: 22.2 s and 26.6 s).

**Panels** (`issue1990_panel.py`, interleaved, own subprocess per solve,
`verify_point` on every incumbent):

* Split, screened over the 424 (one ON solve each, kept when
  `tree/multilinear_split_cols > 0`): fires on **4**, ex1252, ex1252a, st_e03,
  st_e38. A/B at 120 s with the hook ON in both arms: cert-clean (24 checks,
  0 problems); **certified +ex1252 (41.1 s) +ex1252a (18.3 s)**, none lost;
  st_e03 8.6 -> 0.7 s; st_e38 unchanged; total wall 249.6 -> 59.3 s. With the
  hook OFF in both arms: cert-clean, both ex1252 bounds reach the optimum
  (21,308 / 23,694 -> 128,893.74) but neither certifies, and the kernel's ex1252
  incumbent (151,116) is worse than the Python tree's (134,264): the split needs
  the hook.
* Hook with the integral-point schedule, OFF vs ON over the 424 at 30 s: fires on
  52; cert-clean (2,544 checks; the report's 4 "problems" are meanvar and
  st_e17, corpus-only instances with no reference value, certified identically in
  both arms); certified 0 gained, 2 listed as lost. tln6 is noise: the hook is
  called 0 times in the ON arm, and in 4 reruns per arm OFF certifies 1, ON 0,
  and at 60 s neither does, with equal bounds. nous1 is a real cost: ON
  certifies in 3/3 reruns at 30 s and at 60 s, but in ~28 s against ~21 s
  (15,160 vs 11,685 nodes), so the panel's 2-worker load pushed it past 30 s.
  genpooling_lee1 26.1 -> 21.5 s, cvxnonsep_psig30 28.5 -> 26.1 s, tln4/tln5
  slightly faster; both-certify wall 1160.2 -> 1152.5 s; total wall 3344.6 ->
  3361.6 s. (The #1522 schedule's panel had lost nous1 and genpooling_lee1 for
  real, wall +2 %.)

**Shipped: `DISCOPT_KERNEL_MULTILINEAR_SPLIT` and `DISCOPT_NATIVE_NLP_PRIMAL`
graduated default ON together**, `DISCOPT_HOOK_INTEGRAL_POINTS` default ON under
the hook; `=0` restores each legacy path. They ship together because the split
without the hook only raises the bound, and the hook's own gain at 30 s is a
wash (genpooling_lee1 faster, nous1 slower) while the pair certifies ex1252 and
ex1252a. nous1's 21 -> 28 s is the recorded trade-off.

**#1990 status: done.** A default `Model.solve()` of ex1252a certifies
128,893.741 in **19.3 s** (2,048 kernel nodes; issue: bound 19,389 at 120 s), and
ex1252 in 41 s. Pinned by `test_1990_multilinear_split.py::
test_ex1252a_certifies_by_default` (slow, correctness).

## 98. #2010: the #1940 lift race charged the DEFAULT node budget per slice (2026-10-27)

**Mechanism (code).** `_ipx_lift_race` passed `max_nodes - spent` to the un-lifted
slice and to the continuation, and returned early once `spent >= max_nodes`. With
the 100k default that number is no longer `_DEFAULT_MAX_NODES`, so
`_solve_milp_simplex` read it as a caller's cap (`_callers_node_cap`) and the #1874
full-budget rule stopped applying. A lift slice that spent the default in a few
seconds left the next arm 1 node and ended the race with the clock untouched.

**Fix.** The default passes through to every arm unchanged; an explicit
`max_nodes` keeps today's one-budget accounting. Pinned by
`test_1940_lift_race.py::test_the_default_node_budget_is_not_charged_per_slice`
(fails before) and `::test_a_callers_node_cap_is_one_budget_over_the_slices`.

**Measured (Linux container, 4 cores, load < 1.5).** On this machine the lift
slice stall-exits at ~23k nodes (~9k nodes/s; the issue's Mac exceeds 100k inside
the slice), so the cap never binds at the shipped 5 s slice: tln2/4/5/6 at 120 s,
2 reps, certify in both arms with the same status and objective. To reach the
issue's regime the slice was scaled (the #1959 CI-speed proxy, the other way):
`_IPX_RACE_SLICE_S = 30`, 120 s limit, base vs fix interleaved, 2 reps, arm-level
spy recording the `max_nodes` each arm received
(`scripts/issue2010_race_budget_probe.py`):

| instance | base | fix |
|---|---|---|
| tln4 | **feasible**, bound 7.7, 218,645 / 216,107 nodes, 30.8 / 30.9 s; un-lifted slice given **1 node** | **optimal** 8.3, 31.3 / 31.4 s (un-lifted slice: 100,000 budget, certifies in 880 nodes) |
| tln5 | **node_limit**, 12.5 / bound 9.66, 30.0 s (the issue's stage-2 signature) | **optimal** 10.3, 33.4 / 33.4 s |

Certified 0/4 -> 4/4; base leaves ~89 s of a 120 s budget unused.

**Bound-neutral on the #1940 panel** (43 instances, race ON, base vs fix, 30 s, one
subprocess per solve): certified 42 = 42, total wall 147.5 -> 146.4 s, 0 incumbent
violations, no slice's node cap reached in either arm. Node counts are identical
on all 23 instances the lift settles inside its first slice; they differ only on
instances that run timed slices, which are wall-clock dependent: three repeats per
arm on dense_n15_s1 give 1,048-1,228 nodes (base) vs 1,052-1,094 (fix), conge15
1,178-1,774 vs 1,428-1,636, all certified.

## 99. #2011: the native kernel takes a free column that enters only linearly (graduated 2026-10-27)

**Mechanism.** `build_spatial_kernel_spec` declined any spec with an infinite column
bound, a guard written for an unbounded FACTOR (a degenerate McCormick envelope,
#764). One free `.nl` column that appears in no lifted term (util,
sporttournament14) therefore sent the whole solve to the Python tree. (A column
declared through the modeling API with no bounds gets the finite default box
`+-9.999e19` and never reached the guard.)

**Change.** Under `DISCOPT_KERNEL_FREE_LINEAR` a free ORIGINAL column passes when it
is no lifted term's factor, touches no envelope row, and the real-box build has no
infinite coefficient; it reaches the kernel as the LP layer's `1e20` sentinel,
never `inf`, and is no OBBT candidate. Any infinite bound on a lifted column or a
factor still declines (elf). In Rust, `propagate_spec_fixpoint` now reads the
sentinel as a real infinity for the duration of the fixpoint (CLAUDE.md, Key
Constraints) and applies the single-infinite-contributor row deduction, which is
what gives a free column the finite bound the node LP's safe bound needs. Pinned:
`spatial_propagate.rs::sentinel_is_not_read_as_a_finite_bound_2011` (fails before:
the row `x + 0.5 y <= 1`, `x >= 0.001`, gave `y <= ~16,386` through cancellation
against `0.5 * -1e20`; now `y <= 1.998`), `::free_column_sentinel_single_infinite_
contributor_2011`, and `test_2011_kernel_free_linear_column.py` (spec, decline on a
free factor, kernel vs Python-tree objective, 12 seeded random boxes never bound
above the closed-form optimum).

**Census** (`discopt_benchmarks/scripts/issue2011_free_linear_census.py`, 410
MINLPLib instances <= 200 vars/cons with a proven status + the in-repo corpus;
the spec is built at the box the solver passes, OFF and ON): admitted 10 (util,
sporttournament14, st_e42, ex14_1_2, ex14_1_5, ex14_1_6, pointpack04,
autocorr_bern20-15, autocorr_bern25-19, autocorr_bern25-25); free factor 39
(contvar, demo7, elf, ex14_1_1/3/4/7/8/9, ex14_2_1..9, ex4_1_5, ex7_3_1, ex7_3_3,
ex9_1_1/2/5/8, gear4, haverly, heatexch_gen1/2, hybriddynamic_fixedcc/varcc,
korcns, launch, least, mathopt3, maxmineig2, prolog, tricp, wallfix); no spec 180;
same 181, with 0 OFF/ON disagreements. None of the 121 flag-OFF specs carries an
infinite or `>= 1e20` bound, so the Rust change runs the identical arithmetic on
every one of them (bound-neutral by construction off the admitted set).

**Section 5 panel** on the 10 (`issue1913_pseudocost_panel.py --flag
DISCOPT_KERNEL_FREE_LINEAR`, 60 s, OFF/ON interleaved, every incumbent
`verify_point`-ed on a fresh parse, every bound against `minlplib.solu`):

| instance | OFF | ON |
|---|---|---|
| util (opt 999.5788) | feasible, bound 999.5539, 291 nodes, 61.4 s | **optimal** 999.57875, 211 nodes, **5.5 s** |
| ex14_1_2 / 1_5 / 1_6 | optimal, 5 / 3 / 3 nodes, 5.7 / 0.9 / 4.3 s | optimal, 1 / 1 / 1 nodes, 1.6 / 0.9 / 1.6 s |
| pointpack04 | optimal, 7 nodes, 2.1 s | optimal, 3 nodes, 1.1 s |
| st_e42 | optimal, 1 node, 0.8 s | optimal, 1 node, 1.2 s |
| sporttournament14 (max, opt 96) | feasible 96, bound 106 | time limit, 94, bound **100** |
| autocorr_bern20-15 / 25-19 / 25-25 | bounds -198,352 / -508,536 / -375,232 | bounds **-49,344 / -132,223 / -105,008** |

Cert-clean (60 checks, 0 problems), certified +util, none lost; where both certify
nodes 19 -> 7, wall 10.7 -> 2.9 s; total wall 334.2 -> 249.0 s; the four that
neither arm certifies end with a tighter bound ON. Recorded trade-off: their
time-limit incumbents are slightly worse ON (sporttournament14 96 -> 94,
autocorr_bern20-15 -5,960 -> -5,808). **Graduated default ON; `=0` restores the
decline.** elf and the other 38 free-factor instances stay out of scope until
something bounds those factors; SCIP leaves elf's 27 unbounded too.

## 100. #2014: the parked zero-half separator on sporttournament14 -- entry experiment kills it (2026-10-27)

**Hypothesis (#2014).** The native {0,½}-CG separator (PR #427, parked) was inert on
graphpart because that root vertex is ⅓-valued; sporttournament14's root vertex is
½-valued and SCIP's root moves 97.75 -> 109 without zero-half, so the parked code
should close >= 3 of discopt's 120 -> 96 gap.

**Measured** (`discopt_benchmarks/scripts/issue2014_zerohalf_exact_entry.py`, the
relaxation at the box the solver hands the kernel producer, simplex vertex):

* root LP 120.0, and every integer column sits at exactly ½ -- the geometry the
  parked note asked for;
* the parked separator, ported onto main (its 4 soundness/property tests pass),
  returns **0 cuts**, with or without the binary-product aux columns marked
  integral;
* EXACT separation (Caprara-Fischetti as a MILP over all 673 rows plus the bound
  inequalities: integer columns' combined coefficients even, continuous columns'
  zero, combined rhs odd, minimum total slack) on the plain rows: minimum total
  slack **exactly 1.0**, i.e. no violated {0,½} cut exists. Counting the aux of a
  product of two binaries as integral (sound: it equals that product at every
  integer point): 10 violated cuts, one per round, root **120 -> 119**, then the
  minimum slack returns to 1.0. The kernel's build options give the same rows and
  the same numbers.

**Verdict: killed** by the issue's criterion (improvement < 3 points). Because the
separation was exact, no better heuristic recovers more from these rows. SCIP's
11.25 points come from zero-half over SCIP's own presolved formulation, not from
rows discopt's relaxation has; the separator stays unmerged (no dead flag on
main). sporttournament14's root bound stays 120 at default settings (100 at 60 s
after branching on the kernel, section 99), above the issue's <= 110 target; the
reason is this measurement.

## 101. #2012: an affine denominator bounded by its linear rows (graduated 2026-10-27)

**Mechanism.** minlphi stopped at the root, `feasible` with no bound, 1 node: the
tree fathomed the root as `bound_unresolved` because the objective's quotients
(`x8 / (x0 - x26)`, ...) divide by affine forms whose box interval holds 0, so
`t**-1` had no enclosure and the objective no bound. The linear rows keep those
forms away from 0 (`x0 - x26 >= 10`); the pole diagnostic computed exactly that
range but used it only for its message.

**Entry experiment** (minlphi, 60 s, monkeypatched): (a) `0 * unbounded = 0` in
`_interval_mul` alone -- unchanged (no bound, 1 node); (b) the LP-implied range
intersected into an affine node's interval -- **optimal, bound 582.202 <=
582.236, 3 nodes, 1.4 s**. (b) is the mechanism; (a) was not built.

**Change.** `_Builder.denominator_bounds`: the base of a negative power, when it is
an affine sum whose box interval holds 0, is intersected with the range the
model's linear rows imply over THIS build's box (every feasible point of the box
satisfies those rows). The range is proved by weak duality on HiGHS's duals
(`poles._LinearRows.safe_range`: any `y_ub <= 0`, `y_eq` gives a valid bound, so a
solver tolerance can only loosen it; an open reduced cost against an infinite
bound gives no claim) and cached per (node, box) in the model's analysis cache.
`DISCOPT_IMPLIED_DENOMINATOR`. Pinned by `test_2012_implied_denominator.py`:
`x / (a - b)` with `a - b >= 1` certifies `2 sqrt(0.1)` (no bound with the flag
off); with `a - b >= -1` the refusal still fires (the pole is feasible); and
`safe_range` encloses the LP range on 40 seeded random LPs.

**Census** (`issue2012_implied_denominator_census.py`, 410 MINLPLib instances <=
200 vars/cons + the in-repo corpus; root build at the declared box, flag ON): a
qualifying denominator exists in **3** instances (4stufen, beuster, minlphi); the
rows narrow it in 2 (beuster: `x14 - x22 ... x17 - x25` from `(-inf, inf)` to
`[0.01, inf)`; minlphi: 12). A node box is a sub-box of the declared box, so the
flag cannot act anywhere else.

**Panel** (`issue2012_implied_denominator_panel.py`, 60 s, 2 reps, arms
interleaved; bounds against `minlplib.solu` `=opt=`/`=best=`; every incumbent
`verify_point`-ed with its own objective): 16 checks, 0 failures.

| instance | OFF | ON |
|---|---|---|
| minlphi (opt 582.236) | feasible, **no bound**, 1 node (2/2) | **optimal**, bound 582.202, 3 nodes, 1.2 / 1.1 s (2/2) |
| 4stufen (open) | bound 19,713.04 | identical |
| beuster (open) | bound 6,365.20 | 6,352.06 |

beuster at 180 s: 10,144.414 OFF vs 10,144.419 ON with the same 31 nodes, so the
60 s difference is a search-path transient. On a quiet machine the ON run ends
7-21 s past the 180 s limit (3 runs; OFF 1.7 s), inside a node-NLP batch that
straddles the deadline (`faulthandler` at 184 s: `_solve_nlp_batch_by_deadline`);
the LP ranges themselves cost 0.28 s over 49 calls. Recorded as the trade-off.
**Graduated default ON; `=0` opts out.**

## 102. #2015: the three kernel declines on chakra, ex8_1_7 and rbrock (2026-10-27)

Each decline was traced at the box the solver hands `build_spatial_kernel_spec`
(the decline line found by tracing the producer's returns).

**rbrock -- fixed (`DISCOPT_KERNEL_DECLINE_EXACT`, graduated).** Not a producer
defect: the #1656 pricing callback declines when `c'x` at a McCormick-tight point
and the posed objective disagree past `1e-4 (1 + |v|)`. The acceptance test lets
each lifted term `mccormick_tol = 1e-6` (absolute) plus envelope slack, and the
objective coefficient 100 on `(x1 - x0**2)**2` multiplies it: beside the optimum
`c'x = -3.2e-4` against a true 6.4e-5 (measured), so an exact lift was declined
after ~1,800 nodes. Entry experiment: pricing such points honestly instead, the
kernel certifies rbrock in 1.6 s (2,863 nodes). Fix without moving any tolerance:
a disagreement is first re-checked on the spec's own node over a tight box around
the point (widths 1e-8..1e-5 relative; a point box is infeasible because the tight
point satisfies a reform column `x2 = x0**2` only to `mccormick_tol`), whose bound
is the lift's objective there; the kernel declines only if that disagrees too.
prob10 (spec without its `sin`, `c'x = 2.345` vs 3.446) still declines. Panel over
the 130 proven instances whose spec the kernel builds (30 s, interleaved, fired
stat `tree/decline_exact_kept`): 780 checks; fires on 1 (rbrock: 20 s uncertified,
bound -45 -> **optimal in 3.1 s**); certified lost none. The panel's only 2
"problems" are pooling_bental5tp crashing in `repair_point` (`LinAlgError: SVD did
not converge`) in BOTH arms -- reproduced on main 477701c4, unrelated, reported in
the PR.

**ex8_1_7 -- first decline fixed (`DISCOPT_KERNEL_BLF_FULL_SUPPORT`, graduated),
second recorded as deliberate.** (1) #861: the model constraint `x0*x3 == 2` lifts
to `w <= 2`, `-w <= -2`, rows inside the product's support, so the product
"claimed 6 rows" and the spec declined. On the probe box every McCormick row of
`w = A*B` has a nonzero coefficient on every factor column, so under the flag only
full-support rows are claimed and the rest stay fixed rows (still validated
box-independent). Census (410 MINLPLib + corpus): the kernel newly takes 11
instances, 0 disagreements elsewhere; panel on the 11 (30 s): 66 checks, 0
problems, certified 11 = 11, **wall 35.5 -> 17.8 s**, nodes 381 -> 299 (st_e05 3.5
-> 0.4 s, nvs21 3.2 -> 0.5 s, ex9_2_3 8.1 -> 2.7 s). (2) ex8_1_7 then declines
because `x2**3` sits on a sign-straddling root box (`x2 in [-2.88, 2.24]`), where
the Python build emits the 2-facet S-shaped hull and the kernel's
`monomial_rows` deliberately emits vacuous rows (`mccormick_patch.rs`); the
producer is meant to decline that term. **Deliberate decline**: the kernel has no
two-piece odd-power hull.

**chakra -- recorded as deliberate.** The decline line is the probe/real row-count
check, tripped by `x0` and `x20` being fixed (`[15, 15]`, `[46.16, 46.16]`): their
terms emit 4 rows on the probe box and 0 on the real box. But those terms are
`x_k ** 0.75`, a fractional-power family no kernel term map registers, so even
with the shapes matched their box-dependent rows fail the fixed-row validation:
**the kernel does not implement fractional powers**; that, not the fixed columns,
is why chakra stays on the Python tree. Root gap (Python tree -184.32 vs SCIP
-179.14): Kelley tangent separation at the root LP point for the 39 univariate
atoms, 10 rounds / 164 cuts, moves the bound at the solver's pre-OBBT root box from
-198.1983 to -198.1979 -- tangent density is **not** the mechanism; root OBBT closes
-198.2 -> -184.3, and the residual 5.2 points stay unattributed (SCIP: no single
component moves its root bound, it is the base relaxation). Recorded, open.

## 103. #2013: the convex-MINLP route's HiGHS master never separated at a fractional point (2026-10-27)

**Mechanism (code + measurement).** Since #1658 the routed `lp_nlp_bb` master is
always HiGHS, and `milp_highs.solve_milp_with_lazy_cuts` refuses `node_callback`:
HiGHS has no fractional-node hook, so the ECP rows `DISCOPT_OA_NODE_CUTS`
(#1141) gives the in-house master never reached it. OA rows arrived only at
integer incumbents. Entry experiment on smallinvDAXr2b200-220 (30 s): HiGHS
master 21,769 nodes, uncertified; the in-house master with its node hook optimal
in 9.8 s / 1,565 nodes; route OFF optimal in 19.5 s / 731 nodes.

**Change (flag `DISCOPT_HIGHS_MASTER_LP_CUTS`, default OFF).** Before each HiGHS
tree, up to 10 rounds: solve the master's LP relaxation (`solve_relaxation`),
call the same separator at that fractional point, add its rows (globally valid
supporting hyperplanes of certified-convex functions). Pinned by
`test_2013_highs_master_lp_cuts.py` (the rounds separate at a fractional point,
the optimum is unchanged, `node_callback` without rounds is still refused).

**Panel** (`issue2013_route_census.py`: 102 of 384 proven MINLPLib instances
<= 200 vars/cons take the route; `issue1913_pseudocost_panel.py --flag
DISCOPT_HIGHS_MASTER_LP_CUTS`, 30 s, interleaved, every incumbent verified):
612 checks, 0 problems; where both certify nodes 243,050 -> 60,804, wall
359.3 -> 199.4 s (smallinvDAXr3b200-220 21.5 -> 3.4 s, r4b200-220 25.1 -> 3.1
s, r1b050-055 17.7 -> 3.8 s); total wall 890.6 -> 603.8 s; certified +6
(smallinvDAXr1b100/150/200, r2b150/200, r5b200), **lost 3**: smallinvDAXr3b150-165
and r4b150-165 (OFF 21-24 s at ~1,400 nodes/s; ON ~390 nodes/s, 30 s) and
cvxnonsep_pcon30 (OFF 26.9 s). Variants on those: separating only before the
first tree keeps the b150 pair (20.7 / 20.1 s) but gives back most of the gain
(r2b200-220 21.6 s) and still loses pcon30; a cut cap of 100 changes nothing.
**Not graduated** (section 5: no certification regression); kept as a documented
opt-in with a flag-audit row.

**The other instances (measured, open).**
* p_ball_10b/20b: the bound stays at ~7e-7 under the HiGHS master with or without
  LP cuts and under the in-house master with node cuts (472 nodes); route OFF
  processes 0 nodes in 30 s. SCIP's root is 0 too and it wins in the tree; not
  attributed to a lever here.
* slay07m: the HiGHS master spends ~15 s in 8 restarts (25 lazy cuts, 173 nodes,
  a full tree per incumbent cut because HiGHS cannot take rows mid-tree), the
  #1066 progress guard abandons it with no bound, and the spatial fallback ends at
  61,757.14. Every arm (HiGHS, in-house master, route OFF) stops at that same bound
  in 30 s here, so the binding limit is shared, not the route's.
* portfol_classical050_1: every arm ends at -0.097774 (opt -0.094760).
* sssd12-05: certifies in both arms (12.9 / 15.3 s; nodes 7,912 -> 2,921).

#2013 stays open: the smallinvDAX mechanism is identified and fixed behind a flag
that cannot yet graduate, and p_ball, slay07m and portfol are measured but not
fixed.


### 103.1 The two smallinvDAX "losses" were the #1634 cross-solve's; it is fixed (2026-10-27)

**Retraction.** Section 103 attributed the smallinvDAXr3b150-165 / r4b150-165 losses
to a per-restart cost of the LP rounds at "~390 nodes/s". That rate divided 11.8k
nodes by the 30 s limit; the master had run only 8.5 s, at ~1,400 nodes/s, the same
as OFF. The LP rounds cost 0.04 s on r3b150 (124 rounds, 87 rows); they were not
where the time went. Measured by an instrumented re-run (every `Highs.run` timed as
LP or tree phase):

* r3b150-165 ON: after 15 restarts the driver's early exit fired at check-in bound
  88.09689 (gap 9.1e-5 to the NLP incumbent 88.10493). `_cross_check_lazy_master`
  then re-solved the master presolve-free at the master's `mip_rel_gap = 1e-4`, and
  that tree stopped on ITS gap against a weaker incumbent of its own with dual bound
  88.09371, which "lowered" the claim; the early exit was withdrawn, the route fell
  back with 20.8 s left, and the fallback did not certify. r4b150-165: the same
  (claim 88.09654, cross-solve 88.09556).
* cvxnonsep_pcon30: the master is stuck in BOTH arms (every tree 1 node, bound flat
  at -36.15628, lazy rows alternating 0/2). OFF certifies only because the #1066
  progress guard hands over to the fallback at 20.5 s (a nested `lp_nlp_bb` from
  the RENS incumbent then certifies in 3.1 s); ON's extra integer points keep the
  guard's gap test satisfied while the bound stays flat, so it never fires.

**Fix (unflagged).** A bound claim is confirmed when a presolve-free tree's dual
bound reaches it, so the cross-solve now runs at `mip_rel_gap = mip_abs_gap = 0` and
is interrupted the moment its dual bound reaches the claim (rounding slack 1e-9
relative); optimality below the claim (a refutation) and the time limit lower or
withdraw it as before, and the published bound is still `min(primary, cross)`. It
accepts no bound that a valid presolve-free dual bound has not reached. Pinned by
`test_1634_oa_master_presolve.py::test_lazy_cross_check_is_driven_to_the_claim_not_
to_its_own_gap` (a 60-variable MIP with a real integrality gap and a master at
`mip_rel_gap = 0.5`: the old cross-solve would have lowered the true optimum to the
root bound).

**Panel** (the same 102 routed instances, 30 s, interleaved, quiet machine;
compared with section 103's run, which had the old cross-solve):

| arm | certified | wall | |
|---|---|---|---|
| flag OFF (the default route), old -> new cross-solve | 82 -> **89** | 890.6 -> 772.6 s | gained smallinvDAXr1b100/150/200, r2b150/200, r5b150/200; lost none |
| flag ON, old -> new cross-solve | 85 -> 88 | 603.8 -> 512.5 s | gained r3b150, r4b150, r5b150; lost none |
| new cross-solve, OFF -> ON | 89 -> 88 | 772.6 -> 512.5 s | lost cvxnonsep_pcon30; both-certify nodes 462,275 -> 123,731, wall 503.3 -> 240.8 s |

612 checks per panel, 0 problems. The cross-solve fix ships on the default path:
+7 certificates on the route, none lost. `DISCOPT_HIGHS_MASTER_LP_CUTS` stays a
documented opt-in because of the single pcon30 loss, which belongs to the #1066
guard's timing (recorded in its docstring and the flag audit).


### 103.2 The #1066 guard judges bound progress; `DISCOPT_HIGHS_MASTER_LP_CUTS` graduates (2026-10-27)

**Mechanism (measured).** Traced every #1066 guard call on cvxnonsep_pcon30 (30 s).
In both LP-cut arms the `lp_nlp_bb` master's dual bound sits at -36.156283 (it moves
< 1e-7) for the whole route; only incumbents move the gap. OFF: the incumbents stall
at a relative gap of 0.0059, the gap test fires at ~19-20 s, and the fallback certifies.
ON: the incumbents arrive later and more slowly (gap 0.275 -> 0.011 by 25 s), so each
trailing window still shows the 25% shrink, the guard never fires, and the solve ends
`feasible`. A gap that only incumbents close cannot certify unless the stuck bound
already is the optimum, so the gap was the wrong quantity to judge.

**Change.** `DISCOPT_CONVEX_ROUTE_BOUND_STALL`: where the trend test would let the
route continue, the guard also requires the dual bound to have moved by more than
`_CONVEX_ROUTE_BOUND_STALL_FRACTION` (1e-3) of the current absolute gap across the
trailing window. The rule can only hand over earlier, never later. It acts only under
the #1066 trend policy (the `lp_nlp_bb` route; the #1143 decision point consults no
trend). Entry experiment on pcon30, 30 s: rule OFF -> ON, LP cuts off: optimal 25.4
-> 20.9 s; LP cuts on: feasible -> **optimal 24.2 s** (fired at the checkpoint).

**Panels** (the 102 routed instances re-derived by `issue2013_route_census.py`, 30 s,
interleaved, 2 workers, every incumbent verified on a fresh model; the panel script
now records each guard verdict that fired):

| panel | arms | checks / problems | certified | both-certify nodes | both-certify wall | total wall |
|---|---|---|---|---|---|---|
| A | stall rule OFF -> ON (LP cuts off) | 612 / 0 | 94 -> 94 | 464,179 -> 462,918 | 497.3 -> 493.7 s | 740.3 -> 736.2 s |
| B | LP cuts OFF -> ON (stall rule on) | 612 / 0 | 94 -> 94 | 463,000 -> **124,032** | 494.1 -> **246.1 s** | 735.2 -> **488.5 s** |

In A the rule fired on exactly one instance, pcon30 (25.0 -> 20.7 s). Every other
instance's guard verdict came from the unchanged gap test. Two uncertified rows ended
with a different bound: clay0305m (2145 -> 1320) and tls4 (1.897 -> 1.888). In both,
both arms handed over at the same instant through the old gap rule. Reruns of
clay0305m return 1320 / 1320 OFF and 2227 / 1320 ON, so that difference is the
time-limited fallback's variance. In B the only lower final bound is clay0205m
(neither certifies, 1320 -> 990). There ON finds the optimal incumbent 8092.5, where
OFF finds none, and so hands over ~3 s later (18 s vs 15 s). In 3 of 3 reruns ON ends
at 1320, the same as OFF, so the 990 is the fallback's timing tail.

**Verdict.** Both flags graduate to default ON (`=0` opt-outs kept). B is cert-clean and
net-positive: no certificate lost, wall halved where both certify. A on its own is
close to neutral. The stall rule ships because it is what removes the one certificate
B would otherwise lose (section 103), not for a gain of its own. The flag audit drops
to 51 live default-OFF solver-math gates.

**Still open on #2013 (unchanged by this section):** p_ball_10b/20b (bound ~7e-7 in
every arm), slay07m (every arm ends at 61,757.14) and portfol_classical050_1 (every arm
ends at -0.097774). These are the eight neither-certify rows above, along with
clay0205m/0305m and tls4.


### 103.3 The HiGHS master's in-tree check-in reported the current tree's bound, not the master's (2026-10-27)

**Mechanism (code + measurement).** `milp_highs.solve_milp_with_lazy_cuts` rebuilds
the HiGHS tree after every lazy cut. Its restart check-in and its final result carry
the running max of the trees' dual bounds. The in-tree (`kCallbackMipInterrupt`)
check-in passed the *current* tree's `mip_dual_bound`, which restarts at the rebuilt
tree's root. Two independent investigations found it from opposite ends:

* slay07m: a check-in read 62,121 right after a tree had finished at 64,215, so the
  #1066 guard saw "relative gap 0.0406 vs 0.0423" at ~15 s and abandoned a master
  whose bound had climbed 62,025 -> 64,215 (opt 64,748.8). Abandoning withdraws the
  route's bound, and the fallback ends at the root LP bound 61,757.14 (section 103's
  "every arm stops at 61,757.14").
* p_ball_10b_5p_2d_m: the guard's history alternated gap 1.0 / 0.2 and it fired on
  "relative gap 1 vs 1".

**Fix (unflagged).** The in-tree check-in reports `max(running bound, current tree
bound)`, the quantity the function already publishes. Rows are only ever added to
the master, so a finished tree's dual bound stays a valid lower bound on every later
tree. The early exit that reads the same snapshot is still confirmed by the #1634
presolve-free cross-solve. Pinned by
`test_2013_master_checkin_running_bound.py`, which fails before the fix.

**Panel** (the 102 routed instances, 30 s, interleaved, every incumbent verified;
A/B through a temporary local switch that was removed before commit): 612 checks,
0 problems; certified 94 -> **96** (p_ball_10b_5p_2d_m 21.2 s, slay07m 20.6 s), none
lost; total wall 502.7 -> 482.4 s; both-certify nodes 124,036 -> 123,905. The guard's
verdict changed on 8 instances. Among those that stay uncertified, no final bound is
lower: clay0305m 1320 -> 2145, tls4 1.879 -> 1.900, the rest equal.

**Still open on #2013**, each with a measured mechanism from the same investigation:
* p_ball_10b_5p_4d_m / 20b_5p_2d_m: the master has no row confining a point to its
  chosen ball (every tree's bound 0.0). Support-point tangent cuts lift the trees to
  55.9 -> 62.5 (opt 71.37), but the #1066 25%-per-window rule hands over a bound that
  rises 2-3 units per restart. With the guard off, 20b certifies in 43.9 s; on 4d the
  #1634 cross-solve, starting from a root bound of 0, exhausts the budget and
  withdraws a correct claim.
* slay08m-10m: HiGHS re-runs RINS/RENS sub-MIPs on every rebuilt tree (2.92 s of a
  3.49 s solve on one slay07m tree); disabling them halves slay04m-07m's wall but
  leaves 08m-10m uncertified.
* portfol_classical050_1: -0.097774 is the continuous relaxation optimum. z decouples
  from w (sum z = 1 << K = 10), so the master sits on a flat 19-dimensional face and
  every tree ends in 1 node. A diagonal-perspective (Frangioni-Gentile) strengthening
  of the dense risk row moves the relaxation to -0.096990 and makes sum z = 10 bind
  (entry experiment only; the existing perspective detector handles separable
  objective squares only).


### 103.4 p_ball: the master had no row confining a point to its chosen ball (2026-10-27)

**Mechanism (measured by the p_ball investigation).** p_ball assigns points to unit
balls through big-M rows `||x_p - c_b||^2 + M y_pb <= M + 1`. Linearised only at the
relaxation point (plus the points the lazy NLPs visit), the master has no row bounding
`x_p` once `y_pb = 1`. Every integer master point stacks the points on top of each
other at objective 0. On p_ball_10b_5p_4d_m (30 s), every one of 11 trees ends with
dual bound 0.0. SCIP gets the same information from either propagation or
separation; switching both off takes it from 1,551 to 12,108 nodes.

**Change (flag `DISCOPT_OA_SUPPORT_CUTS`, default OFF).** Before the first tree, for
each convex `<=` row allowed by `oa_cut_mask` with at most 16 nonlinear columns:
1. Split columns into linear and nonlinear by two Jacobian evaluations.
2. Set the linear columns to their tightest bounds (`y = 1` for a big-M row).
3. Minimise the row over its nonlinear columns.
4. Bisect from that centre to the boundary along each axis, and take the tangent at
   each boundary point through the ordinary `_add_oa_cuts`.

For a ball this gives its axis-aligned supporting planes, so fixing `y` in the master
yields the ball's box. Each row is a tangent of a certified-convex function at a finite
point, so no feasible point is cut off. The probe is bounded by a deterministic count of
50,000 evaluations (#912), with the caller's deadline as a backstop. Measured use:
6,417-13,845 evaluations, 0.08-0.24 s. Pinned by
`test_2013_pball_support_cuts.py`.

**Entry experiment** (this branch, after section 103.3; every certified point
verified):

| instance | limit | OFF | ON |
|---|---|---|---|
| p_ball_10b_5p_2d_m | 30 s | optimal 21.2 s, 3,637 nodes | optimal 12.9 s, 1,902 nodes |
| | 60 s | optimal 19.0 s | optimal 11.0 s |
| p_ball_10b_5p_4d_m | 30 s | feasible, bound 6.7e-7 | feasible (incumbent 71.372 = opt), **no bound** |
| | 60 s | feasible, bound 6.7e-7 | feasible, bound 24.0 |
| p_ball_20b_5p_2d_m | 30 s | feasible, bound 3.2e-7 | feasible (incumbent 2.4372 = opt), bound 3.2e-7 |
| | 60 s | feasible | optimal 37.3 s, 16,444 nodes |

The 4d / 30 s row loses its (trivial) bound. With the flag on, the route keeps making
gap progress until the #1066 guard abandons it at 26.8 s. Abandoning withdraws the
route's unconfirmed bound (#1634, #1658 B2), and the fallback's remaining ~3 s produce
none. The section 5 panel over the 102 routed instances decides the flag.

**Panel** (the 102 routed instances, 30 s, interleaved, every incumbent verified).
The first run was invalid: with the flag on, the probe passed a 47-entry
master-space point (model columns plus the objective epigraph) to a 46-column
evaluator, so on every model with a nonlinear objective the route raised and fell
back (batch 0.7 -> 14.2 s, batchdes, ex4, ravempb). The fix slices the model
columns and is pinned by
`test_support_probe_takes_the_model_columns_of_a_master_point`. A rerun after that
fix (no ON-arm route raised): 612 checks, 0 problems; certified 96 -> 96; both-certify
wall 296.6 -> 286.1 s; total wall 477.5 -> 467.1 s. Nearly all of the gain is
p_ball_10b_5p_2d_m (17.1 -> 9.8 s), which already certifies OFF. p_ball_10b_5p_4d_m
again loses its bound (6.7e-7 -> none).

**Verdict.** Not graduated: section 5 forbids the lost bound, and the gain at 30 s is
one instance. The flag's measured value is at 60 s (p_ball_20b_5p_2d_m feasible ->
optimal 37.3 s), and it is blocked downstream of the cuts. The #1066 guard abandons a
route whose bound is still rising, and abandoning withdraws an unconfirmed bound
(#1634) with too little budget left for the fallback to produce one.


### 103.5 A fallback reserve for routes that earn their budget to the wall (2026-10-28)

**Mechanism (measured).** The p_ball_10b_5p_4d_m bound loss in section 103.4 came
from the guard's timing, not from the support cuts. A simulated route that keeps
earning its budget (`earning_guard` probe: the trend test always passes) runs to the
wall in both arms. There the #1634 cross-solve has no time, so the route's bound is
withdrawn, and with less than the 1 s floor left no fallback runs: **no dual bound**.
Forced late handovers lose it as well. With 4.3 s or less left, the fallback produced
no bound in 6/6 runs (it spends ~1.3 s on setup before NLP-BB starts); with 5.3 s it
produced its root bound. portfol_classical050_1's fallback bounds with 2.4 s. The
support cuts only made the late case more likely.

**Change (flag `DISCOPT_CONVEX_ROUTE_FALLBACK_RESERVE`, default OFF).** Under the
#1066 trend policy, from the checkpoint on, the guard hands over once 20% of the
limit remains unless the route has converged. The earning route then hands over at
24.6 s and keeps its bound. Pinned by `TestFallbackReserve`.

**Panels** (102 routed instances, 30 s, interleaved, every incumbent verified):

| panel | arms | checks / problems | certified | both-certify wall | total wall |
|---|---|---|---|---|---|
| E | reserve OFF -> ON | 612 / 0 | 95 -> 95 | 350.0 -> 349.8 s | 562.4 -> 562.0 s |
| F | support cuts OFF -> ON (reserve on) | 612 / 0 | 96 -> 96 | 351.7 -> 335.5 s | 533.3 -> 517.3 s |

Panel E ran while ~75 s of local tests also ran, so its absolute walls are high; the
arms are interleaved per instance. The reserve fired once (a nested 2 s route inside
a fallback, with no effect). In F, p_ball_10b_5p_4d_m keeps its bound in both arms,
and no ON-arm route raised. The gains are p_ball_10b_5p_2d_m 25.2 -> 13.0 s and
clay0204m 8.9 -> 5.5 s; clay0303hfsg is slower (4.4 -> 7.4 s). Both bars are met at
30 s but the gain is concentrated, and the support cuts' clearest win
(p_ball_20b_5p_2d_m, optimal in 37.3 s) is beyond a 30 s limit. The decision is taken
on a 60 s panel of the pair.


### 103.6 Support cuts + fallback reserve at 60 s: kept as documented opt-ins (2026-10-28)

**Panel G** (the 102 routed instances, **60 s**, both flags toggled together,
interleaved, every incumbent verified): 612 checks, 0 problems; certified 96 -> 96;
both-certify nodes 127,560 -> 124,362, wall 376.8 -> 368.4 s; total wall 738.9 ->
729.3 s. No ON-arm route raised. The reserve fired only on p_ball_10b_5p_4d_m, which
keeps its bound (6.7e-7 in both arms). The only material gain is p_ball_10b_5p_2d_m
(23.9 -> 13.3 s), which certifies in both arms. p_ball_20b_5p_2d_m (optimal in 37.3 s
with the support cuts alone on a quiet machine) does not certify by the reserve's
48 s hand-over under panel load.

**Verdict.** Both bars are formally met (cert-clean, and faster in total), but the
benefit is one instance of the class the cuts were built for, which section 2
rejects as a default. Both flags are kept as documented opt-ins: the docstrings say
why they are not the default and what would change that (the p_ball remainder in
#2021).


### 103.7 #2021 section 2: the HiGHS master stops re-running sub-MIPs; `DISCOPT_HIGHS_MASTER_NO_SUBMIP` graduates (2026-10-28)

**Hypothesis.** `milp_highs.solve_milp_with_lazy_cuts` rebuilds the HiGHS tree after
every lazy cut, and HiGHS re-runs its RINS and RENS sub-MIPs on every rebuilt tree.
The incumbents they find are integer points the separator then vetoes. Switching
both off should cut slay04m-07m's wall by at least 25% without loosening any bound,
since heuristics never move a dual bound. **Kill:** no 25% cut on slay04m-07m, or
any bound with sub-MIPs off below the route-on default.

**Entry experiment** (`issue2021_submip_probe.py`, no library edit; arm C wraps
`highspy.Highs.passModel` process-wide, so the master and the cross-solve both get
the options; 60 s; arm order rotated per instance; every incumbent verified on a
fresh parse). The loaded tree was asserted to lack the `highs_options` parameter.

| instance | A route off | B route on | C route on, sub-MIPs off | restarts B / C |
|---|---|---|---|---|
| slay04m | 0.85 s | 0.67 s | 0.37 s | 5 / 6 |
| slay05m | 1.73 s | 1.59 s | 0.90 s | 5 / 8 |
| slay06m | 3.64 s | 3.89 s | 1.81 s | 9 / 9 |
| slay07m (3 reps) | 9.30-9.37 s | 6.17-6.26 s | 5.69-5.74 s | 9 / 10 |
| slay05h | 5.95 s | 3.14 s | 2.61 s | 7 / 7 |
| slay08m (3 reps) | 19.4-19.6 s | 29.4-29.6 s | 18.3-18.4 s | 16 / 13 |
| slay09m | optimal 43.3 s | feasible, bound 103,126 | feasible, bound 104,566 | 13 / 10 |
| slay10m | no incumbent | feasible, bound 119,090 | feasible, bound 119,090 | 6 / 7 |

Summed over slay04m-07m the wall falls 12.36 -> 8.81 s (-28.7%). Per instance the
cuts are -44 / -43 / -53 / -8%: **slay07m does not reproduce the issue's 9.93 -> 4.76 s**,
so on a strict per-instance reading the criterion fails for that one instance. The
aggregate reading was taken, and the panel below is the decision. Every C bound on
a certified run is within certification tolerance of B's: the largest shortfall is
slay08m, 3.6e-7 absolute (4e-12 relative), with both arms certified optimal.

**Change.** `solve_milp_with_lazy_cuts(highs_options=...)` appends caller options
to the master's option list; the HiGHS object is reused across restarts, so they hold
for every tree. `_cross_check_lazy_master(extra_options=...)` applies them before
its own presolve-off / zero-gap options, which win on a clash. `oa.py` passes
`_HIGHS_MASTER_NO_SUBMIP_OPTIONS` when the backend is HiGHS and the flag is on, and
the routed `SolveResult.solver_stats` now carries `oa/highs_no_submip` (the route's
stats had been only `oa/unverified_incumbent`, so no panel could count fires). The
stat reaches `Model.solve()` (checked on slay04m) but is dropped when the route
falls back, so "fired" undercounts by the fallback rows.

**Panel** (`issue1913_pseudocost_panel.py`, the 102 routed instances, 30 s, 2
workers, interleaved, every incumbent verified, each subprocess asserting the
change's marker via the new `--expect-marker`): 612 checks, 0 problems; certified
96 -> 97 (cvxnonsep_pcon30 gained), none lost; both-certify nodes 145,841 -> 160,255,
wall 125.5 -> 97.9 s; total wall 306.1 -> 265.9 s. 95 ON-arm results carry the stat
(the 5 presolve-infeasible ball_mk instances never route; cvxnonsep_pcon30 and
p_ball_20b_5p_2d_m fell back). Machine load was ~2 from system daemons on a 14-core
box throughout; the arms are interleaved per instance.

Two rows were rerun (3 reps each, interleaved):

- **cvxnonsep_pcon30** is a real gain. With sub-MIPs off, the route reaches the bound-stall
  hand-over at 15.0 s and the fallback certifies by 17.1 s (3/3). With them on, the
  guard never fires, the route runs to the wall, and no bound is returned (3/3).
- **tls4** (uncertified in both arms) has a looser bound with sub-MIPs off: 2.054 -> 1.946
  in 3/3 (optimum 8.3). It is the #1066 guard's allocation, not the master's bound.
  The faster master keeps shrinking its gap, so the guard hands over at 17.7 s
  instead of 15.0 s, and the fallback gets 2.7 s less. With the hand-over fixed at
  15 s (`DISCOPT_CONVEX_ROUTE_GUARD=0`, 2 reps per arm) the bound with sub-MIPs off is
  2.054 / 2.088 against 2.054 / 2.054 with them on, and the incumbent is better
  (9.3 vs 11.3).

**slay08m-10m (the issue's Done-when).** slay08m certifies in 18.4 s against the
route-off arm's 19.5 s. At 120 s (one interleaved rep each): slay09m
route-off certifies in 43.3 s. Route-on (flag on) is still `feasible` at 120 s
(bound 103,748), and the guard never hands over because the gap keeps shrinking
25% per window. slay10m certifies in neither arm: route-on has bound 119,090 and
incumbent 132,228, route-off has the same bound and no incumbent. The recorded
reason for slay09m is the restart loop itself. HiGHS 1.12 cannot add a row
mid-tree, so every lazy cut costs a full tree. 10-13 trees at 60 s did not reach the
bound a single spatial tree reaches in 43 s. That each rebuilt tree first re-proves
its predecessors' bound is an inference from the restart design; it was not measured. Removing the sub-MIPs cut the
per-tree cost, not the tree count. Closing slay09m needs either a master that keeps
its tree across cuts or a guard that compares the route's bound rate against the
alternative. The second is the bound-trend rule of #2021 section 1(a).

**Verdict.** Both bars pass: cert-clean (0 problems, none lost, every bound at or
below its reference) and net-positive across families (slay, smallinvDAX, sssd,
ravempb, cvxnonsep, p_ball_10b_5p_2d_m 9.8 -> 7.3 s). **Graduated** default ON in
the PR that introduced it; `=0` restores HiGHS's sub-MIPs.

**A pinned test moved.** `test_1537_row_scaling::test_row_equilibrated_fixed_nlp_converges_and_certifies_flay03m`
pins flay03m's bound within 1e-6 relative of the optimum. With the flag on, the bare
master stops at its own `mip_rel_gap` (1e-4) with bound 48.98962: gap 3.6e-6,
certified, below the optimum, 393 nodes in 0.28 s. With the flag off it reaches
48.989795 in 333 nodes and 0.49 s (2 reps each, identical). The test reads the tree
that runs past the gap tolerance, so it now pins `DISCOPT_HIGHS_MASTER_NO_SUBMIP=0`
as well, and its docstring records the flag-on reading. No tolerance was loosened.


### 103.8 #2021 section 1: neither p_ball remainder reproduces; the support cuts and the reserve graduate (2026-10-28)

The plan named two causes for p_ball_10b_5p_4d_m and p_ball_20b_5p_2d_m staying
uncertified under the pair: (b) the #1634 cross-solve re-proving the master's claim
from a root bound of 0, and (a) the #1066 guard handing over a bound that climbs
2-3 units per restart. Both were measured first, with no library edit
(`issue2021_pball_probe.py`). The tree was the section 2 branch, with
`DISCOPT_HIGHS_MASTER_NO_SUBMIP` default ON. The machine was quiet, with one worker.

**The premise of (b) does not reproduce.** 4d at 120 s with the guard off
(`DISCOPT_CONVEX_ROUTE_GUARD=0`) certifies in 29.1 s over 15 restarts. Its
cross-solve takes 2.8 s and 1,869 nodes and finishes optimal. With
`DISCOPT_HIGHS_MASTER_NO_SUBMIP=0` it certifies in 48.1 s over 21 restarts, and the
cross-solve takes 3.3 s. The issue's "final bound 33.9, cross-solve re-proves from
0" was not seen on 5702696c. Commit 36f4339c is a candidate cause, since it bounds
the support probe by an evaluation count and not a clock. That is an inference and
was not bisected.

`cross` mode reloads the captured final master. It then runs the cross-solve cold
and seeded with the accepted incumbent (`setSolution` right after `passModel`),
3 interleaved reps:

| instance | cold | warm |
|---|---|---|
| 4d | 3.12 s, 1,842 nodes | 3.34 s, 2,035 nodes |
| 20b | 1.62 s, 1,596 nodes | 0.97 s, 841 nodes |

All runs finished optimal. The warm start is slower on one instance and faster on
the other, and at most 0.65 s either way, so **(b) ships nothing**.

**(a) is killed by its own criterion.** 60 s, pair on, guard on, 2 reps per
arm, interleaved by flag:

| instance | `NO_SUBMIP=0` | `NO_SUBMIP=1` (default) |
|---|---|---|
| 4d | certified 48.0 / 47.8 s, 21 restarts | certified 28.8 / 28.8 s, 15 restarts |
| 20b | certified 9.6 / 9.6 s | certified 13.8 / 13.9 s |

The guard never handed over in these runs. The `replay` mode then replayed the
proposed rule offline on the recorded guard calls, with the solve's own limit and
reserve. The rule keeps the route only if the trailing-window bound rate projects
the bound onto the incumbent before `limit - reserve`. On 4d with `NO_SUBMIP=0` it
hands over at 30.3 s, but the measured route certifies at 48.0 s under the 25% gap
rule that is already in place. The other traces certify before the checkpoint, so
the rule is never consulted (EXECUTED 0). A rule that hands over a route 18 s before
it certifies is the kill criterion, so `DISCOPT_CONVEX_ROUTE_BOUND_TREND` was
**not built**.

**Retraction of section 103.6.** Section 103.6 said p_ball_20b_5p_2d_m "does not
certify by the reserve's 48 s hand-over under panel load". On the section 2 tree it
certifies in 13.8 s at one worker and in 13.9 s in the panel below. Panel G's 4d
bound of 6.7e-7 is likewise gone: 4d certifies. The remainder 103.6 named was
mostly the sub-MIP cost that section 103.7 removed.

**Panel G rerun** (`issue1913_pseudocost_panel.py`, the 102 routed instances,
60 s, 2 workers, both flags toggled together, interleaved, every incumbent
verified, each subprocess asserting the `oa/support_cuts` stat marker). Results:

- 612 checks, 0 problems, no verify failures.
- Certified 99 -> 100: p_ball_10b_5p_4d_m gained (60.1 s uncertified -> 29.2 s), none lost.
- Both-certify wall 197.3 -> 163.5 s over 99 instances; total wall 377.6 -> 313.0 s.
- The support rows reached the master on 33 instances (`--fired-stat oa/support_cuts`).
- All three p_ball instances gain: 10b_2d 7.3 -> 3.2 s, 20b_2d 40.6 -> 13.9 s.
- The other 30 instances where the cuts fire are neutral (56.1 -> 53.3 s summed).
  Over all 97 non-p_ball instances that certify in both arms, the wall is 149.3 -> 146.4 s.
- The guard fired on two instances in both arms, each time by the 25% trend rule
  and never by the reserve. portfol_classical050_1 hit it at 30.9 / 30.7 s, with the
  same bound. tls4 hit it at 35.2 / 42.5 s, with its bound 2.335 -> 2.140 (optimum
  8.3, uncertified in both): the same guard-allocation tail as section 103.7.

Load was 3.4-4.1 (two workers plus system daemons). The p_ball wall times match
the quiet one-worker runs above, within 0.4 s (4d and 20b).

**Verdict.** Both bars pass. The panel is cert-clean: 0 problems, none lost, and
every bound at or below its reference. It is net-positive: one certificate gained
and total wall down 17%. The benefit is now the whole p_ball class, not the one
instance that section 103.6 rejected, and the cuts are neutral where else they
fire. Both flags **graduate** default ON. `DISCOPT_OA_SUPPORT_CUTS=0` and
`DISCOPT_CONVEX_ROUTE_FALLBACK_RESERVE=0` restore the old paths. The audit marker
goes 53 -> 51.

### 103.9 #2021 section 1, CI: the support cuts certified a false bound under a false convexity certificate (2026-10-28)

CI on #2026 failed `test_1673_b4_false_convexity_infeasible.py`. That test feeds
LP/NLP-BB a deliberately false convexity certificate for
`x0**-3.5 - x2**2 <= 0` (true optimum 21.555). With highspy 1.15.1, the version
CI uses, `main` and #2026 both pass with `DISCOPT_OA_SUPPORT_CUTS=0` and both fail
with `=1`. The tangents of the concave `-x2**2` drove the master to `optimal`
9620.58 with a matching bound. With only the ordinary OA rows the run stayed
uncertified and fell back. (With highspy 1.12.0 the same tests fail on `main`
without the flag: that version alone mishandles this master.)

Fix: `_support_points_for_rows` keeps every value of the row it evaluates. Each
tangent is checked against those values (`_tangent_refutes_convexity`, relative
slack 1e-6). One tangent above a sample proves the row nonconvex. The row's
support points are dropped, and `solve_lp_nlp_bb` withdraws `master_bound_valid`
and `master_feasible_set_valid`, reported as `oa/convexity_refuted`. The check
reuses the probe's evaluations, plus 2 per tangent point.

Bound-neutral on true certificates: an A/B against the unfixed head (0a9b488e)
over the 102 routed instances, 60 s, interleaved, fresh process per solve, code
marker asserted, incumbents verified:

- 0 refutations; `oa/support_cuts` identical on all 32 instances where it fires.
- Certified 100 → 100 (none lost, none gained); total wall 271.8 → 271.1 s.
- 0 problems over 493 checks (each objective and bound checked against `.solu`).
- The one node difference among the instances both arms certify, `clay0305m`
  (22812 → 22909), is run-to-run noise: two reruns of the unfixed code gave 22964
  and 22965.
- `tls4` was missing from the batch run and was rerun on its own: no refutation,
  4 support rows in each arm, uncertified in each arm with bound ≤ 8.3.

`test_1658::test_lp_nlp_bb_never_certifies_an_unverified_incumbent` exceeded the
fast-lane budget. That was not a slowdown: with the support cuts the solve
certifies (8.7 s locally, against a 0.5 s uncertified exit without them), and it
reached its 30 s limit on CI. Its limit is now 8 s; it checks both exits.

### 103.10 #2021 section 3: a diagonal-perspective split of the coupled risk row; `DISCOPT_PERSPECTIVE_ROW_CUT` graduates (2026-10-28)

**Structure.** A convex row `0.5 x_S'Q_SS x_S + c'x + k <= 0` whose quadratic
columns are each defined by one linear `==` row, `x_S = F w + f0`, has quadratic part
`w'Mw` with `M = 0.5 F'Q_SS F`. On the `w_i` that are semicontinuous (`lb >= 0`, a
row `w_i <= U_i z_i`, `z_i` binary) take `D = t diag(M)`, with `t` bisected for
`M - D` PSD, multiplied by 0.999, and confirmed by a Cholesky of
`M - D - 1e-9 max(1, max|diag M|) I`. The OA tangent at `x^ = F w^ + f0` then gains
`-d_i w^_i^2` on `z_i` and on the right-hand side wherever `w^_i > 0`. That row is the
tangent of the PSD remainder plus the perspective cut of each `d_i w_i^2`. It is
valid at `z_i = 1` (the shift cancels) and at `z_i = 0` (`w_i = 0`), and it is
strictly stronger than the plain tangent whenever `z_i < 1`. Validity needs only
`M - D` PSD and the exact substitution, and the detector declines anything else:
an ambiguous or missing defining row, `|a_j| < 1e-6` times the row scale, `lb < 0`,
no indicator, an asymmetric `Q_SS`, or more than 500 columns. The portfolio risk
row `x'Sigma x <= sigma2` with `x_i = w_i` is the witness; the separable
`DISCOPT_PERSPECTIVE_DISAGG` path cannot touch it because `Sigma` is dense.

**Entry experiment** (`issue2021_perspective_row_probe.py`). No library edit: the
probe wraps `oa._append_master_cut` and replaces the risk-row cut. 30 s, 2 reps,
interleaved, load 3.5. EXECUTED 6, every ON solve applied the cut, and 0 id
mismatches.

| instance | `t` | OFF | ON |
|---|---|---|---|
| portfol_robust050_34 | 0.0774 | feasible -0.05524, 30.1 s (x2) | **certified -0.0720755, 13.9 / 14.1 s** |
| portfol_classical050_1 | 0.1257 | feasible -0.08975, bound -0.09777 (x2) | feasible **-0.09476 (the optimum)**, same bound (x2) |
| portfol_classical200_2 | 0.0047 | no incumbent; bound -0.13154 in rep 1 only (at 40.3 s) | no incumbent, no bound (x2) |

Not killed: one certificate, one optimal incumbent.

**Deviation from the plan: `_RootLP` is not wired.** The cut is wired into
`_add_oa_cuts` and `_add_ecp_cuts` of the `lp_nlp_bb` master. It is not wired into
`_RootLP`, which serves the NLP-BB route. No routed panel instance reaches that
route, so the panel could not have measured it there. Wiring it without a
measurement would be the unmeasured change section 4 forbids. Cut ids are evaluator
flat rows (`evaluator.constraint_row_map()`), and a runtime guard refuses to replace
a cut when the detector's plain tangent at the support point does not match the
cut it was handed (atol `1e-7` times the row scale). The guard counted 0 mismatches
in every run below.

**Panel** (`issue1913_pseudocost_panel.py`, the 102 routed instances, 30 s,
2 workers, interleaved, each subprocess asserting the
`discopt._relax.perspective:def perspective_row_terms` marker, load 2.6 at start):

| checks | problems | certified OFF -> ON | total wall | both-certify wall |
|---|---|---|---|---|
| 612 | 0 | 98 -> 98 (none gained, none lost) | 247.7 -> 247.7 s | 127.3 -> 127.3 s, 173,001 nodes both arms |

The cut fires on one instance (`--fired-stat oa/perspective_row_cuts`):
portfol_classical050_1, 299 cuts. The other two portfol instances in the index
(buyin, card) have no qualifying row. That instance again finds the optimum ON
(-0.09476) against -0.08975 OFF, at the same bound. The routed panel holds one
member of the class the cut targets, so it shows only that the cut is inert
elsewhere.

**Supplementary class run.** The index the panel builds from excludes the other
portfol instances, because their `gap` in `instancedata.csv` is not 0. They were
run directly through the library flag: 7 instances, 30 s, 2 reps, OFF/ON interleaved
with a fresh subprocess per arm. Every incumbent passed `verify_point` on a freshly
read model, every bound stayed at or below its `minlplib.solu` best value, and every
incumbent stayed at or above its best dual. EXECUTED 28, 0 soundness problems,
0 id mismatches. The run's own scratch script is `s3_supp.py`, a library-flag
variant of `s3_lib_check.py`, and is not committed.

| instance | applied | OFF (x2) | ON (x2) |
|---|---|---|---|
| portfol_robust050_34 | 276 | feasible -0.05524, 30.1 s | **certified -0.0720755, 14.0 / 14.1 s** |
| portfol_robust100_09 | 250 | no incumbent, bound -0.107954 | **incumbent -0.1050046 (the optimum)**, bound -0.107954 / -0.1079545 |
| portfol_classical200_2 | 23 | no incumbent, no bound | no incumbent, bound -0.13148 / -0.13165 (best dual -0.11619) |
| portfol_shortfall050_68, _100_04, _200_05, portfol_robust200_03 | 0 | identical | identical (no qualifying row) |

Summed over the 28 solves: certified 0 -> 2, incumbents 8 -> 10, bounds 8 -> 10,
wall 454.7 -> 441.7 s.

**Two qualifications.**

- **robust100_09's rep-2 ON bound is 7e-7 looser than OFF.** Its rep-1 bound is
  identical to OFF. Both are valid (the optimum is -0.10500). The same instrument
  measures run-to-run bound variation of 2.9e-6 on portfol_shortfall100_04, where
  the cut never fires: -1.1346660 vs -1.1346689 across OFF reps. The 7e-7 is
  within that noise.
- **classical200_2 is mixed, not a win.** Over the entry run and this one, a bound
  at the limit appears in 2/4 ON and 1/4 OFF solves. The arm that gets one overruns
  the 30 s limit to about 40 s in either arm: 40.3 s OFF in the entry run,
  40.9 / 41.0 s ON here. That overrun is a property of the late phase that produces
  the bound, not of the flag.

**Overlap disclosure.** One 3-instance detector timing probe ran during solves 26-27
of the supplementary run. Those two solves were on shortfall100_04 and
shortfall200_05, where the cut does not fire. The probe measured the detector at
0.07 s on classical200_2. Another project's pytest was also running on the machine,
which I did not start; load was about 2.

**Verdict.** The flag graduates. Cert-clean: 612 + 28 checks, 0 problems, no bound
past its reference, no certificate lost, every incumbent verified. Net-positive on
the class it targets, on more than one instance: a certificate on robust050_34
(4/4 reps), the optimal incumbent on robust100_09 (2/2 vs 0/2), and the optimal
incumbent on classical050_1 (3/3 vs 0/3). It is inert across the other 101 routed
instances. It graduates default ON; `DISCOPT_PERSPECTIVE_ROW_CUT=0` restores the
plain tangent. It is introduced and graduated in the same PR, so the audit marker
is unchanged at 51. classical050_1 still does not certify at 30 s: the bound
-0.09777 does not move in either arm, so the remaining gap there is the master's
bound, not the incumbent. At 120 s with the flag ON (one run, 548 cuts applied,
0 id mismatches, load 2.6) it is still uncertified. The bound reaches -0.097687
against the optimum -0.094760, a gap of about 3%. The issue's portfol item stays
open on that bound.

### 103.11 #827: `DISCOPT_TRIVIAL_PRIMAL` is retired -- it rescues incumbents and costs certificates (2026-10-28)

**What it was.** When no warm start was given, `solve_model` tried four trivial
points (origin projected into the box, box center, all lower bounds, all upper
bounds), checked each against the true constraints, and passed the best feasible one
as `initial_point`. Default OFF. The #1422 panel (66 vendored instances) measured
nothing, because no in-repo instance was both trivially feasible and without a
default-path incumbent. The audit row named the panel that would decide it: the
MINLPLib instances in that intersection.

**That panel.** Default configuration, 10 s limit, highspy 1.15.1 and pounce 0.14.0,
`discopt.__file__` and the flag's presence asserted per subprocess. Every incumbent
was re-checked with `verify_point` on a fresh parse; 0 failed, and 0 `optimal`
claims disagree with `minlplib.solu`. Data and scripts are in
`docs/dev/data/827-trivial-primal/`.

- **Screen** (no solve): 1516 instances with at most 5000 variables, 6064 candidate
  checks, 0 errors. A candidate passes the constraint check on 321. (The screen does
  not check integrality, so `ball_mk3_*`, which `.solu` lists as infeasible, pass on
  the non-integer box center. The solver correctly reports them infeasible on both
  arms.)
- **Gain.** On 49 of the 321, OFF returns no incumbent at 10 s. ON returns a
  verified one on 20 of those (`t1000` reaches `optimal`). At 60 s, OFF finds an
  incumbent on 12 of the 17 rescued instances it could be rerun on. ON is better
  by a wide margin on `hadamard_7` (32 vs 0, the optimum is 32), `sporttournament48`
  (1132 vs 0) and `sonet23v6` (7.10e6 vs 8.72e6). `torsion50` and `torsion75` stay
  without an incumbent OFF. ON finds 0.0 there, against optima near -0.418.
- **Cost.** ON was run at 10 s on the 272 instances where OFF already had an
  incumbent. The 11 regressions were rerun interleaved, OFF/ON alternated, 3
  repeats each. Every repeat agreed:

  | instance | OFF | ON |
  |---|---|---|
  | `nvs17` | optimal, 1 s, 75 nodes | feasible at 10 s, 7287 nodes |
  | `nvs19` / `nvs23` | optimal, 3 s / 6 s | feasible at 10 s, slightly worse incumbent |
  | `nvs24` | optimal -1033.2, 8 s | feasible -792.0 / -791.4 |
  | `sfacloc2_2_95` | optimal 19.58, 4 s | feasible 28.69 |
  | `ex4_1_5`, `pointpack06`, `rbrock`, `st_rv9` | optimal, 1-3 s | feasible at 10 s, same incumbent |
  | `nvs18` | optimal, 1 s | optimal, 9 s |
  | `sonet20v6` | time limit, incumbent 3.42e6 | time limit, no incumbent |

  Both arms run the same route (spatial B&B; `nvs17` checked). The seeded root
  point sends the search down a much larger tree. The mechanism is not
  root-caused here.

**Verdict: Retired (§5).** It is cert-clean: no false claim and no unverified
incumbent. It is not net-positive: 9 certificates lost and 0 gained at 10 s. The
incumbent rescues are real, but a seed that changes the root search this much
cannot be the default. The flag, the seed block, the #1422 panel script and its flag tests are
deleted. `python/tests/test_827_trivial_primal.py` now checks the two
showcase instances on the default path. Both certify without the seed:
`ball_mk2_30` with `nlp_bb=False`, and `chimera_k64ising-01` at 30 s.

**What would reopen it.** The 20-instance gain set above is a primal gap. A
heuristic that offers a trivial point as an incumbent *candidate*, without making it
the root's `initial_point`, should be judged against both lists: the gain set and
the 9 lost certificates.

### 103.12 #2021 section 3: the split row's perspective is disaggregated; `DISCOPT_PERSPECTIVE_ROW_DISAGG` graduates (2026-10-31)

Section 103.10 left portfol_classical050_1 uncertified, with the master bound stuck at
-0.09777. This section finds why the split cut does not move that bound, and fixes it in
the master. It does **not** certify the instance, for a second reason recorded below.

**Where the reported bound comes from** (probe wrapping `milp_highs.solve_milp_with_lazy_cuts`,
30 s, no library edit). The #1066 guard stops the master at 15.75 s (`abandoned`), and the
#1634 cross-solve then reports `withdrawn: no time budget left for the presolve-free
cross-solve`. The master's own bound is dropped. The published -0.0977738 is the continuous
relaxation bound, which the default-path fallback reproduces. The master's tree bounds at
that moment were near -0.0975. Withdrawing an unconfirmed bound at hand-over is the #1634
policy (the primary tree runs with presolve on) and is left alone here. It is not the
bottleneck anyway: -0.0975 is still 3% from the optimum -0.094760.

**Why the split cut does not close the root gap.** At each master LP point the split cut's
violation equals the plain row's to three digits (probe on `_add_ecp_cuts`: 127 points,
e.g. 7.547e-3 against 7.548e-3). The split cut is ONE row per reference. Each coordinate's
perspective tangent `d_i (2 r w_i - r**2 z_i)` therefore takes `r_i = w^_i`, which is the
tangent at `z_i = 1`. At a fractional `z^_i` the tight reference is `w^_i / z^_i`. The fix
is one column per coordinate, so each can take its own reference.

**Entry experiment** (no library edit; a Kelley loop on HiGHS LPs over the model's own linear
rows, with the solve's own split `t = 0.1257`, 50 coordinates):

| LP rounds | plain row | aggregate split cut | disaggregated |
|---|---|---|---|
| 40 | -0.105693 | -0.114526 | -0.098406 |
| 80 | -0.099512 | -0.105223 | -0.097138 |
| 400 | -0.097775 | -0.097474 | -- |
| converged | -0.0977741 | -0.0969912 (4000 rounds) | -0.0969913 |

The converged perspective bound reproduces the issue's -0.096990. The master gets about 127
separation rounds in a 30 s solve, so the aggregate form cannot reach it. Two cheaper
variants were measured in the solver first and rejected:

- Replacing the reference with `w^/z^` inside the single row: the master's LP rounds end at
  -0.1045 against -0.0975. A perspective tangent is homogeneous in `(w, z)`, so on its own
  it is a poor cutting-plane step.
- Adding that row next to the existing one: -0.097474 against -0.097499, no change.

**Change** (`DISCOPT_PERSPECTIVE_ROW_DISAGG`). The `lp_nlp_bb` master gets one column
`s_i >= 0` per split coordinate of each `PerspectiveRowTerm`, appended after every other
block (`_PerspectiveRowEpigraph`). Two kinds of rows are pooled:

- the remainder tangent `R-tangent(x) + sum_i s_i <= 0`, where `R = g - sum_i d_i w_i**2` is
  convex (`PerspectiveRowTerm.remainder_cut`, taken at the projected reference like the
  split cut);
- per-coordinate rows `2 d_i r w_i - d_i r**2 z_i - s_i <= 0` at `r = w^_i` and, where
  `0 < z^_i < 1`, at `r = min(w^_i / z^_i, U_i)` (`perspective_references`).

Every row is valid at `s_i = d_i w_i**2`. The rows at `r = w^` plus the remainder row sum
exactly to the split cut. The split cut itself stays in the master, so the block only adds
rows. The master's LP-relaxation rounds separate the block at every master point, and not
only when the original row is violated: past the plain bound, master points usually satisfy
`g <= 0` while still violating the perspective. At an incumbent, the block's rows ride only
on a restart something else already forces. A row violated only through `s` would
otherwise reject a feasible point and rebuild the HiGHS tree. Stats: `oa/perspective_row_disagg_{cols,pooled,separations,rows}`.

**On portfol_classical050_1** (marker asserted, every incumbent verified on a fresh parse):

| | OFF | ON |
|---|---|---|
| 30 s: last LP-round bound | -0.097499 | -0.097124 |
| 30 s: best HiGHS tree bound | -0.097376 | -0.096853 |
| 30 s: trees built | 15 | 8 |
| 120 s: best HiGHS tree bound | -0.097356 | -0.096817 |
| 120 s: reported bound (both arms) | -0.0977669 | -0.0977669 |
| incumbent (4/4 at 30 s) | -0.0947601 (the optimum) | -0.0943908 |

The master gets past the continuous perspective bound, because branching now gets the
perspective. The reported bound does not change, because the guard hands over and the
route's bound is withdrawn in both arms (above). ON builds fewer trees, finds fewer NLP
points, and its incumbent is 0.4% worse.

**Portfol class** (the four instances the split cut fires on; 30 s, 4 reps of which 3
interleaved with the arm order alternating; load ~1):

| instance | OFF | ON |
|---|---|---|
| portfol_robust050_34 | feasible, bound -0.0721484, 30.2-31.2 s (4/4) | **optimal, 16.5-18.6 s (4/4)** |
| portfol_robust100_09 | incumbent at the optimum, bound -0.10826 / -0.10825 / -0.10826 / -0.10836 | same incumbent, bound -0.10827 (3/4), no bound (1/4) |
| portfol_classical200_2 | no incumbent, no bound, 38.6-39.8 s (4/4) | incumbent -0.0961430, no bound, 45.3-49.0 s (4/4) |
| portfol_classical050_1 | as above | as above |

The bound-less robust100_09 run (1/4) is the #1066 guard's allocation tail, as for tls4 in
section 103.7. The slower ON master handed over 1.5 s later (16.84 s vs 15.30 s), and the
fallback needs about 24 s to publish a bound: OFF's ran to 39.4 s. The route's own tree
bound was -0.10792 in both arms. Both arms overrun on classical200_2; ON by 6-9 s more.

**Retraction of section 103.10's robust050_34 row.** Section 103.10 had the split-cut arm
certifying robust050_34 in 13.9-14.1 s at 30 s. On this tree (613d6b0) with highspy 1.15.1,
that arm (this section's OFF) is uncertified at 30 s in 5/5 runs. It is not #2054's
convexity subdivision: `DISCOPT_OA_CONVEXITY_SUBDIVISION=0` also leaves it uncertified.
Section 103.9 records the master behaving differently across highspy versions. That is a
candidate cause, not bisected.

**Panel** (`issue1913_pseudocost_panel.py`, the 102 routed instances from a fresh
`issue2013_route_census.py` run (identical list), 30 s, 2 workers, interleaved, every
subprocess asserting `discopt.solvers.oa:class _PerspectiveRowEpigraph`, load 0.5-1.2):

| checks | problems | certified OFF -> ON | both-certify | total wall |
|---|---|---|---|---|
| 612 | 0 | unchanged (none gained, none lost) | nodes 145,349 -> 145,337, wall 245.4 -> 247.8 s | 427.2 -> 428.9 s |

The block is built on one routed instance, portfol_classical050_1 (1,185 rows pooled).
The other 101 are untouched. Of the six that certify in neither arm, only clay0205m's bound
moved (990 -> 1320, optimum 8092.5), and the flag never fires there.

**Verdict.** Cert-clean: 612 panel checks plus 32 class solves, 0 problems, every bound at
or below its `.solu` value, every incumbent verified. Net-positive on the class it targets:
one certificate (robust050_34, 4/4) and one incumbent (classical200_2, 4/4), against a 0.4%
worse incumbent on classical050_1 (4/4) and a longer overrun on classical200_2. It is inert
on the rest of the routed panel. **Graduated** default ON in the PR that introduces it;
`=0` restores the aggregate-only master. The audit marker is unchanged.

**What is left on portfol_classical050_1.** Two things stand between the instance and a
certificate.

- The route's bound is not published. The guard abandons the route, and an abandoned master
  gets no #1634 cross-solve. That is a #1634/#1066 design question, not a relaxation one.
- More decisively, the master itself does not get there. With the guard off
  (`DISCOPT_CONVEX_ROUTE_GUARD=0`, 120 s, one run per arm) the route still hands over at its
  half-limit, 60 s, in both arms. Its best tree bound is -0.096817 ON (18 trees) against
  -0.097354 OFF (32 trees). That is still 2.2% from the optimum -0.094760.

HiGHS 1.15 cannot add a row inside a tree, so every lazy cut costs a full tree (section
103.7). The tree count, not the relaxation, now bounds this instance. Closing it needs a
master that keeps its tree across cuts (the in-house simplex master has the node hook,
#1141) or more separation per rebuilt tree. Both are outside section 3's scope, which was
the relaxation.

### 103.13 #2059: an abandoned route master confirms its bound; `DISCOPT_ROUTE_ABANDON_CROSS_CHECK` graduates; (a) and (c) killed (2026-10-31)

(Numbered after #2060's 103.12, which this section's measurements also ran on.)

**Defect.** When the #1066 guard hands the `lp_nlp_bb` route over, the HiGHS master's
termination hook answers `"abandon"` and `milp_highs.solve_milp_with_lazy_cuts` gave
the #1634 presolve-free cross-solve `time_left = 0`. The route's bound was therefore
withdrawn on every hand-over, and the solve published only the fallback's. That
withdrawal is correct policy for an *unconfirmed* bound; the defect was that no
budget was ever reserved to confirm one. On portfol_classical050_1 at 120 s this
published the fallback's continuous -0.097767 over a route tree bound of -0.096817
(opt -0.094760).

**Environment.** 4-core Linux container, highspy 1.15.1, extension built from the
tree under test. "Main" is `285d4d4`; "#2060" is `5fbc4f7`
(`DISCOPT_PERSPECTIVE_ROW_DISAGG` ON, the issue's tree) with the extension copied in,
asserted by `discopt.__file__` and a source marker in every probe. One run per arm
unless stated; load <= 1 at the start of each 120 s run except where noted.

**(b) entry experiment.** A probe wrapped `_cross_check_lazy_master`: when it was
called with no budget, it also ran the cross-solve with 600 s, timed it, and returned
the original withdrawn answer, so the solve itself was unchanged. EXECUTED 1 per tree.

| tree | claim at hand-over | cross-solve | time | nodes |
|---|---|---|---|---|
| main | -0.0973563 | optimal -0.0973559 (claim kept) | 2.52 s | 420 |
| #2060 | -0.0968172 | interrupted at the claim | 3.01 s | 71 |

About 57 s remained at hand-over, so both are inside the issue's kill criterion (10%,
about 5.7 s). Not killed.

**Change.** `solve_milp_with_lazy_cuts(abandon_cross_check_fraction=...)`: an
abandoned master's cross-solve gets that share of the remaining budget (0 keeps the
old behaviour). `solve_lp_nlp_bb` passes `oa._ABANDON_CROSS_CHECK_FRACTION = 0.10`
(the kill criterion, not a tuned value) under `DISCOPT_ROUTE_ABANDON_CROSS_CHECK`.
Soundness is unchanged: the cross-solve still stops at the claim (#2013), and a
claim it does not reach inside the share is lowered to its own dual bound or
withdrawn, exactly as before. The merge (`_merge_route_and_fallback`) already keeps
the tighter of the two valid bounds.

**End to end** (`solve(time_limit=120)`, flag OFF/ON, incumbents verified on a fresh
parse):

| tree | OFF bound | ON bound | ON cross-solve | wall OFF / ON |
|---|---|---|---|---|
| main | -0.0977738 | **-0.0973566** | optimal, 420 nodes | 120.3 / 120.6 s |
| #2060 | -0.0977738 | **-0.0968172** | reached claim, 71 nodes | 120.5 / 120.3 s |

The instance still does not certify: the gap is 2.2% on the #2060 tree, and it is
the master's bound, not the hand-over.

**Panel** (`issue1913_pseudocost_panel.py --flag DISCOPT_ROUTE_ABANDON_CROSS_CHECK`,
the 102 routed instances re-derived by `issue2013_route_census.py`, 30 s, 2 workers,
interleaved, every incumbent verified, marker
`discopt.solvers.oa:def _route_abandon_cross_check_fraction` asserted per subprocess):
612 checks, 0 problems, no certificate lost, total wall 460.4 -> 444.9 s,
both-certify nodes 144,156 -> 144,028. The guard handed over on 8 instances; the
bound moved on 4, all tighter:

| instance | OFF bound | ON bound | opt |
|---|---|---|---|
| clay0205m | 1320.0 | 4059.6 | 8092.5 |
| clay0305m | 1072.5 | 3996.3 | 8092.5 |
| tls4 | 1.863 | 2.6 | 8.3 |
| portfol_classical050_1 | -0.097774 | -0.097376 | -0.094760 |

p_ball_10b_5p_4d_m, p_ball_20b_5p_2d_m and cvxnonsep_pcon30 handed over in both arms
with identical results. The panel credited ON with a certificate on slay07m, where
the guard fired OFF only. That did not reproduce: in 3 interleaved reruns at 1 worker,
slay07m certified in both arms (1100 nodes, 17.6-19.7 s), so it is load noise and is
not counted. tls4's bound held in 3/3 reruns (ON 2.6 / 2.6 / 2.8, OFF 1.888 / 1.863 /
1.853).

**Verdict: graduated** (default ON; `=0` restores the withdraw-only hand-over). It is
cert-clean, and it is net-positive on three families (clay, tls, portfol) with no
wall cost. The guard-off path (`DISCOPT_CONVEX_ROUTE_GUARD=0`) is unchanged: there the
route runs to its own wall, so there is no remaining budget to share.

**(a) killed: the in-house simplex master** (`solver="mip-nlp"`,
`mip_nlp_method="lp_nlp_bb"`, `milp_solver="simplex"`, node cuts on; criterion: the
best master bound at 60 s must pass -0.0965):

| tree | 60 s bound | 120 s bound |
|---|---|---|
| main | -0.097206 | -- |
| #2060 | -0.096628 | -0.096485 (feasible, not certified) |

On the #2060 tree it beats the HiGHS master's -0.096817, but it misses the criterion,
and it does not certify at 120 s either.

**(c) killed: more LP separation rounds per rebuilt tree**
(`DISCOPT_HIGHS_MASTER_LP_CUT_ROUNDS`, default 10; #2060 tree, flag ON, 120 s):

| rounds | claim at hand-over | published (cross-solve did not reach it in its share) |
|---|---|---|
| 10 | -0.096817 | -0.096817 |
| 30 | -0.096696 | -0.097085 |
| 100 | -0.096666 | -0.097053 |

Neither run passes -0.0965. More rounds also make the final master harder to confirm
in 10% of the budget, so the published bound gets *worse*. The rows above also show
the cap working as designed: an unconfirmed claim is lowered, not published.

**State of #2059 at this point.** Item 2 (the bound is never published) is fixed.
Item 1 is not fixed by (a), (b) or (c).

> **Superseded 2026-10-31 (section 103.14).** This paragraph used to end "Closing the
> remaining 1.8-2.2% needs a master that is stronger per second than every arm here,
> and none of the measured routes is", and the first commit of #2059 reported the
> issue as not closable on that basis. Both are retracted. The premise of item 1
> ("the master is bounded by tree count") was also wrong: section 103.14 measures
> that the master is bounded by the *accuracy of its polyhedral approximation* of
> the risk row. A static Ben-Tal--Nemirovski outer approximation certifies the
> instance at 120 s.

### 103.14 #2059: the master was bounded by approximation accuracy, not tree count; `DISCOPT_OA_SOC_OUTER` graduates (2026-10-31)

**Re-reading the issue.** Item 1 says the `lp_nlp_bb` master is bounded by HiGHS
tree rebuilds. That diagnosis came from counting trees. These measurements say
something else.

**What the master is missing.** The model's own risk row is `sum_k x_k**2 <= 0.04`,
with free `x = S w` defined by 50 linear rows. It is a norm ball in `x`. The
master approximates it by tangents, one dense row at a time. A tangent-only master
of a quadratic row needs about `1/sqrt(eps)` tangents per direction for accuracy
`eps`. A 1e-4 certificate on this objective needs the risk row accurate to about
2e-4 relative (8e-6 absolute), and the master never gets near that.

**Entry experiments** (no library code; the instance read from its `.gms`; one
HiGHS MILP solve or a multi-tree OA loop; 4-core container, load < 1):

| arm | bound | time |
|---|---|---|
| aggregate tangents (the master's form), OA loop | -0.100072 | 120 s, 111 rounds |
| separable lift `s_k >= x_k**2`, per-term tangents, OA loop | -0.0947963 | 74 s |
| same + diagonal perspective of the remainder | -0.0947704 | 67 s |
| Ben-Tal--Nemirovski, `nu` = 6, one MILP solve | -0.0948591 | 10.9 s |
| BN, `nu` = 7 | -0.0947803 | 14.6 s |
| **BN, `nu` = 8** | **-0.0947649** (gap 5.0e-5 to opt) | **14.3 s** |
| BN, `nu` = 10 | -0.0947603 | 41.8 s |
| BN `nu` = 8 + perspective (rotated cones) | -0.0948084 | 39.5 s |

Optimum: -0.0947601179.

**The separable lift was built in the solver first and dropped.** It was wired into
the HiGHS master with per-term separation. The master's best tree bound improved
from -0.097356 to -0.095070 at 60 s, and to -0.094795 with an 81-point tangent grid
per term. It never reached 1e-4, because HiGHS cannot separate inside a tree. On
the in-house simplex master, which can, it reached -0.09598 at 60 s: the LP engine
is too slow. Handing every rebuilt tree the verified incumbent through
`Highs.setSolution` was measured too, and changed nothing. Neither ships.

**Change** (`_relax/soc_outer.py`). A scalar convex quadratic row whose linear part
lies on its quadratic support is a ball `||L x + v|| <= rho`:

- `Q - 1e-9*max|Q|*I` is factored (diagonal, or eigendecomposition, clipped);
- the square is completed;
- the residual is charged to `rho**2` over the box.

The HiGHS `lp_nlp_bb` master gets the Ben-Tal--Nemirovski outer approximation of
that ball once, at build. It is a binary tower of 2-D cones with `nu = 8` rotation
levels, written with no equality rows. Each `xi_j` is expanded and each cone has
one output column `r >= xi_nu`.

- **Equality-free form.** With HiGHS presolve off, which the #1634 cross-solve
  uses, the equality form took 42.8 s against 14.3 s with presolve on. The
  equality-free form takes 23.6 s against 19.8 s.
- **Validity.** It is an *outer* approximation: every point of the ball extends to
  the polyhedron, so the master stays a relaxation. This is tested on 2,160 random
  points, including the sphere.
- **Accuracy.** The LP reach is `1/cos(pi/512)**depth` times the radius: 1.0000753
  for 16 leaves, equal to theory.
- **What stays.** The rows' OA tangents stay in the master, so the block only adds
  rows.
- **Not built:** on other backends, under a SHOT profile or the slack heuristic,
  past `MAX_LEAVES = 128` leaves per master, or past 2.5e7 dense entries.

**On the issue's instance** (default solve, 120 s, 3 runs, incumbents verified):
`optimal`, objective -0.0947601177, bound -0.0947601178, in 86.8 / 86.8 / 89.1 s.
The second master tree closes at the incumbent. The #1634 cross-solve confirms the
bound (optimal, 614 nodes), and the route does not fall back. Before this, all
measured runs were `feasible` at 120 s.

**Panel** (`issue1913_pseudocost_panel.py --flag DISCOPT_OA_SOC_OUTER
--fired-stat oa/soc_outer_rows`, the 102 routed instances, 30 s, 2 workers,
interleaved, marker `discopt._relax.soc_outer:r >= xi_nu` asserted per
subprocess): 612 checks, 0 problems, certified unchanged (none gained, none lost),
total wall 463.3 -> 462.1 s, both-certify wall 281.8 -> 280.2 s.

- **Where it is built (6):** ball_mk2_10/30, nvs10/11/12 and
  portfol_classical050_1, all with the same result.
- **Why classical050_1 does not move at 30 s:** the #1066 guard hands it over at
  its checkpoint (half the limit), before the first tree, about 24 s, ends.
- **Rows that moved without the block:** tls4 2.6 -> 2.4 and p_ball_10b_5p_4d_m
  6.65e-7 -> 0.0. The block is not built on either, so this is run-to-run noise.

**Class run** (the MINLPLib portfol family, which the panel's index mostly excludes;
120 s, interleaved, arm order alternating, fresh subprocess, incumbents verified on
a fresh parse, every bound at or below its `.solu` reference):

| instance | leaves | OFF | ON |
|---|---|---|---|
| portfol_classical050_1 | 50 | feasible, bound -0.097356 | **optimal, 89.1 s** |
| portfol_robust050_34 | 50 | optimal, 40.0 s | **optimal, 9.5 s** |
| portfol_robust100_09 | 100 | feasible, bound -0.107933 | same |
| portfol_robust200_03 | 200 | feasible, bound -0.138382, 169.1 s | same bound, 120.8 s |
| portfol_classical200_2 | 200 | no incumbent, bound -0.124586, 137.8 s | incumbent -0.106587, **no bound**, 170.5 s |
| portfol_shortfall050_68 / 100_04 / 200_05 | -- | not a ball, never built | -- |

**classical200_2 is why the cap exists.** It ran with the first cap of 2,000 leaves.
A replay of its master (`writeModel`, then HiGHS alone with the master's options)
spends 102 s in the first root on a 4,388 x 2,590 LP. Most of that is root sub-MIP
heuristics that do not poll the interrupt; with RINS/RENS already off, the
reduced-cost heuristic is one of them. So the master overran, the cross-solve got
no time, and the bound was withdrawn. The OFF arm overruns too (137.8 s; also
recorded in section 103.12). `MAX_LEAVES = 128` excludes both 200-leaf rows, which
then run exactly as OFF. Every row the 30 s panel built the block on has at most
50 leaves.

**Verdict: graduated** (default ON; `=0` restores the tangent-only master).

- **Cert-clean:** 612 panel checks and 16 class solves, 0 problems.
- **Net-positive on the class it targets:** one new certificate, which is the
  issue's, and one 4.2x faster certificate.
- **Inert elsewhere.**
- **What would move the cap:** a master whose root does not stall on a larger
  block. One direction is lowering `nu` with tower depth; it is not measured.

#2059 can be closed: portfol_classical050_1 certifies at 120 s on the default
path.

### 103.15 #2059 on top of #2060: the outer approximation supersedes the split-row epigraph, and accepts points it bounds (2026-10-31)

**What the rebase broke.** Section 103.14 was measured on `285d4d4`, before #2060
merged `DISCOPT_PERSPECTIVE_ROW_DISAGG` (default ON, section 103.12). On the rebased
tree, the 120 s test failed. Both blocks were then in the master:

| `..._ROW_DISAGG` | first tree | its bound | incumbent | 120 s result |
|---|---|---|---|---|
| 1 (main's default) | 34.0 s | -0.0947735 | -0.0945259 | feasible: the guard abandons at 66 s |
| 0 | 27.5 s | -0.0947726 | -0.0947601 | optimal, 90.2 s |

**Diagnosis.**

- **The bound does not explain it.** With the outer approximation present, the
  split-row epigraph added nothing to the tree's bound (-0.0947735 vs -0.0947726)
  and cost 6.5 s per tree.
- **The incumbent does.** Logging every fixed NLP (`_solve_fixed_nlp_subproblem_attempt`)
  shows only 4 distinct supports in 60 s in either arm. With both blocks, the
  optimal support is never proposed. HiGHS is deterministic, so this is a property
  of the search path, not noise.
- **Even without the split-row block, the certificate raced the guard.** It needed
  two trees of ~27 s. The first ends when HiGHS's best point is about 4e-6 over the
  true risk row: the lazy separator cuts it, and the tree is rebuilt. While the
  second tree runs, the published bound sits still, and the #1066 bound-stall rule
  can abandon the route before that tree finishes. One rebased run did exactly
  that.

**Changes (all inside `DISCOPT_OA_SOC_OUTER`):**

1. **A row the block covers does not also get the #2021 split-row epigraph.** The
   aggregate split cut (`DISCOPT_PERSPECTIVE_ROW_CUT`) is a different mechanism and
   stays.
2. **An integer master point is accepted when the only original rows it violates
   are rows the block covers** (`_within_soc_outer`, counter
   `oa/soc_outer_accepted`). The block bounds such rows by construction, to
   `1/cos(pi/512)**depth`, so the tangent that would reject the point refines
   nothing the certificate needs, while the rejection costs a full HiGHS rebuild.
   - Why this is sound: the master stays a relaxation whatever HiGHS keeps as its
     incumbent, and `solve_lp_nlp_bb` takes its incumbent only from verified NLP
     points (`accept_incumbent`). The fixed NLP is still solved at every such point,
     and any other violated row, or a no-good cut, still rejects as before.
   - **Only with a linear objective.** Under an objective epigraph, the master's
     value under-estimates the objective at the point. A first version without this
     gate accepted points worth about -483 on nvs12, whose fixed NLP gave -437.8.
     HiGHS pruned with that value, the master ended `feasible` and handed over, and
     nvs12 went from 0.6 to 5.1 s (nvs11 0.3 -> 1.6 s). With the gate, both match
     OFF.
3. **With acceptance on, the HiGHS master stops at 0.1 x `gap_tolerance`.** Its
   incumbent can be an accepted point that sits below the verified incumbent by up
   to the approximation error. Without this, one run stopped with bound -0.0947726
   against incumbent -0.0947601 (gap 1.3e-4). The driver's 1 s check-in stops the
   master at the true certificate.

**Result on the issue's instance** (default solve, 120 s, 4 runs, incumbent verified):
`optimal`, bound -0.0947649 (gap 5.0e-5), in 58.1 / 56.3 / 55.6 / 52.3 s. That is
one tree, cross-solve confirmed (472 nodes), no fallback.

**Panel, retaken** (102 routed instances, 30 s, interleaved, incumbents verified,
marker `discopt.solvers.oa:soc_outer is not None and decomp.obj_is_linear`): 612
checks, 0 problems, certified unchanged, total wall 434.1 -> 436.8 s. The block is
built on 6 instances, with the same result on 5. On portfol_classical050_1 the 30 s
bound is looser: -0.097110 OFF against -0.097498 ON. At 30 s the guard hands over
at 15 s, before the single tree ends, and OFF's split-row epigraph gives the better
hand-over bound. This is the price at short budgets.

**Class run, retaken** (120 s, interleaved, incumbents verified, no bound past its
reference):

| instance | OFF (main, with #2060) | ON |
|---|---|---|
| portfol_classical050_1 | feasible, bound -0.096817 | **optimal, 52.3 s** |
| portfol_robust050_34 | optimal, 17.1 s | **optimal, 8.4 s** |
| portfol_robust100_09 | feasible, bound -0.1079171 | feasible, bound -0.1079333 |
| classical200_2, robust200_03, shortfall* | not built | identical |

robust100_09 is the other price. ON gives the same bound it gave before #2060; OFF
gained 1.6e-5 from the split-row epigraph, which ON now supersedes on that row.
Neither arm certifies.

**Verdict: the graduation stands.** It is cert-clean. On the target class it gains
a certificate (classical050_1) and halves another certificate's time
(robust050_34). Against that: robust100_09's bound is 1.6e-5 looser, and
classical050_1's 30 s bound is looser. Everything else is unchanged. The 120 s test
(`test_issue_2059_portfol_classical050_1_certifies_at_120s`) now runs on the merged
code.

**Review of #2064 (2026-10-31), acted on in the same PR.**

- **Soundness (`_factor`).** Eigenvalues in `[-margin, 0)` were dropped and not
  charged. On `x1**2 + x2**2 - 1e-10 x3**2 <= 1` with `x3 in [0, 1e5]`, the ball cut
  off the feasible point `(0.9, 0.9, 1e5)` (row -0.38, `||Lx||^2 = 1.62`); this was
  reproduced. The bound `L'L <= Q` is now proved:
  - a diagonal `Q` with any negative entry is declined;
  - any other `Q` must be shown `>= margin*I` by `rigorous_psd_shift` (#1682), and
    its factor's residual is bounded below `margin / 2`, so singular rows decline.

  None of the measured instances was affected: the portfol, ball and nvs rows are
  all diagonal with nonnegative entries.
- **Acceptance (`_within_soc_outer`).**
  - It now also requires the fixed NLP at the point's assignment to have
    succeeded, with its objective within `0.7 x gap_tolerance` of the master's
    value there. Before, an infeasible assignment could be accepted, and HiGHS
    pruned against a value no point attains.
  - Uncovered rows are judged per unit of their gradient's largest entry, as in
    #1658.
  - Rows an accepted point would have returned are deferred to the next
    rejection instead of being discarded.
- **Gap share.** The fixed 0.1x gap share became `1 - 0.7`. The acceptance bound
  makes the tree's stop provably within `gap_tolerance` of the verified incumbent,
  whatever the approximation error.
- **Smaller fixes.**
  - The dense-size cap now counts the master's full width.
  - The flags are read through `solver_tuning._env_flag`.
  - The master field is typed `Optional[SocOuterBlock]`.

**Re-measured after the review fixes.**

| instance | limit | result |
|---|---|---|
| portfol_classical050_1 | 120 s | optimal, 53.6 / 53.1 s, same bound and cross-check |
| ball_mk2_10, ball_mk2_30, nvs10/11/12 | 30 s | optimal in both arms, same objective |
| portfol_robust050_34 | 120 s | optimal, 17.7 -> 8.2 s |
| portfol_robust100_09 | 120 s | unchanged from the panel |

### 103.16 #2064 review: the OA / LP/NLP-BB masters are assembled sparse (2026-10-31)

**What was dense.** Every master builder stacked full-width `np.ndarray` rows and
handed the result to the backend:

- `_build_master_milp_data` (multi-tree OA and the `lp_nlp_bb` master);
- `_solve_regularized_master`;
- `_solve_integer_projection_mip` (FP).

`_decompose_model` also stored every linear row at full width. A model with `m`
linear rows and `n` columns therefore cost `8 m n` bytes twice before any solver
ran, whatever its sparsity. Every backend then converted the stack to CSR or CSC
itself: HiGHS, the in-house simplex and Gurobi through `sp.csr_matrix`, and POUNCE
by densifying again.

**Change.** The rows are now held sparse from end to end:

- **Decomposition:** linear rows are stored as `_SparseRow` (sorted nonzero
  columns and values plus the width). `__array__`, `__len__` and `__neg__` keep
  every reader of a dense vector working with identical values. `_state_fingerprint`
  (#1710) hashes them exactly instead of raising.
- **Mapping:** `_master_row_entries` maps a stored row into the master's columns
  without allocating the full width. The old `_stored_row_to_master_layout` is now
  a scatter over it, so there is one definition of the layout.
- **Assembly:** the builders collect rows in a `_MasterRows` and emit canonical
  CSR: same row order, no explicit zeros, sorted indices.
- **Helpers:** the binary-link, no-good and distance rows are emitted as entries.
- **Size cap removed:** the #2059 block's dense-entry cap guarded memory that the
  sparse master no longer spends. `MAX_LEAVES` (an LP-cost guard) stays.

**Bound-neutral check** (CLAUDE.md section 5, regime 1). A probe hooks every
backend entry point and hashes the dense form of
`(c, A_ub, b_ub, A_eq, b_eq, bounds, integrality)` for every MILP received. It
compared the old tree (`b83dca88`, a worktree) with the new one, both asserting
their own paths and the new one a source marker:

- **Coverage:** the 102 routed instances (default solve, 20 s), plus their 30
  fastest under `oa`, `oa` + `level_L1` and `fp` (10 s) — 192 pairs.
- **Deterministic pairs** (both under 60% of the limit): 178, covering 463
  masters. **Every master is bit-identical**, and status, objective and bound are
  identical on all 178.
- **The one node-count difference** (clay0204m, 902 vs 1006) is the 1 s
  check-in's clock. Three alternating reruns per tree gave 883 / 826 / 865 (old)
  and 855 / 874 / 837 (new), with the same master hash and result each time.
- **Clocked pairs:** 14 were time-limited and are listed separately. Their
  masters are identical too, up to where the clock cut them.
- **Disclosure:** the new arm's run started before the cap's removal was edited
  in. That cap cannot fire on these instances: at most about 1,000 x 700 against
  2.5e7 entries.

**Memory** (`mem_master.py`: 20,000 continuous columns, 8,020 five-term linear
rows, 20 binaries, one ball row; decomposition + master build; fresh process per
tree):

| | old (dense) | new (CSR) |
|---|---|---|
| peak RSS over the model | 3,619 MB | 117 MB |
| `_decompose_model` | 4.72 s | 4.63 s |
| `_build_master_milp_data` | 10.95 s | 0.05 s |

**Still dense.** This change does not cover:

- **OA cut rows** (`oa_A_rows`): one `n_vars` vector per cut. Their count grows
  with iterations, not with the model.
- **Per-row extraction:** `_extract_body_coeffs` still builds a dense vector per
  row, which is compressed immediately. That costs time, not memory.
- **POUNCE's MILP wrapper**, which densifies internally.

**Re-review of #2064 (2026-10-31, on `b83dca8`), acted on in the same PR.**

1. **Rank-deficient rows are no longer simply declined.**
   - A singular or near-singular PSD `Q` (a factor-model covariance `F F'`) is now
     factored as `Q + shift I`, with `shift = max(0, 2 margin - lambda_min)`.
   - `shift * max_box ||x_S||**2` is charged to `rho**2`, so a positive shift needs
     a bounded support.
   - A well-conditioned PD `Q` has shift 0 and still works on free columns.
   - A clearly indefinite `Q` (computed `lambda_min < -margin`) is still declined.
2. **The proof is the residual bound alone.** The `rigorous_psd_shift` call is gone,
   because `||Q + shift I - margin I - L'L||_2 <= margin/2` proves
   `L'L <= Q + shift I` by itself. The computed spectrum only chooses `shift`.
3. **Held rows also reach the LP rounds before each tree.** `_flush_deferred` is
   called from `node_callback` too, not only on the next rejection. Counters
   `oa/soc_outer_deferred_held` and `oa/soc_outer_deferred_flushed` are exported.
   A scripted master forces one acceptance and then one rejection (or one
   LP-round call): the held rows arrive in both cases. The LP-round case fails
   with the flush removed.
4. **The residual bound's Frobenius norms are inflated for their own rounding**,
   by `1/(1 - gamma_{N+2})`, and the sum by a further `8u`.
5. **The width estimate** was already gone with the sparse master (103.16).

**Re-measured.**

| instance | limit | result |
|---|---|---|
| portfol_classical050_1 | 120 s | optimal, 52.5 / 51.1 s |
| ball_mk2_10, ball_mk2_30, nvs10/11/12 | 30 s | identical in both arms |
| portfol_robust050_34 | 120 s | optimal, 16.9 -> 8.8 s |
| portfol_robust100_09 | 120 s | unchanged |

### 103.17 #2107: the in-house engine confirms lazy-master claims without SCIP; noise relaxation and c-MIR graduate (2026-11-03)

**Problem.** Since #2072 a HiGHS `lp_nlp_bb` master claim the driver would certify
on is re-derived by an independent engine: the in-house Rust MILP driver, then SCIP
only if `pyscipopt` happens to be installed. On the default install the in-house
engine was the only check, and it could not reach the claim on `m6`, `syn20m03m`,
`clay0204hfsg` or `rsyn0820m` (#2107: optimal in 3.6-14.1 s before #2072, `feasible`
at the 60 s limit after). POUNCE is no substitute: it is an NLP solver, and
`milp_pounce` is the same in-house tree. So the engine itself had to get stronger.

**Diagnosis, per final master (dumped from the live solve, SCIP 6.3 for reference).**

| master | SCIP | in-house | cause |
|---|---|---|---|
| `clay0204hfsg` | 766 nodes, 0.6 s with presolve, cuts and propagation all off | tree drains, `bound = -inf` | 9 OA gradient-noise entries (2e-14 .. 6.5e-11) on columns declared `[0, inf)`; the #1296 gate withdraws the certificate |
| `syn20m03m`, `rsyn0820m` | 36 / 161 nodes; 87k / 63k with separation off | stalls at 30 s under every cut profile | variable-bound rows `x <= M y` bound most continuous columns; GMI at any budget stops where SCIP's GMI-only root does (-4096 vs -4045, claim -2647) |
| `m6` | 115 nodes | default cut profile proves it (9009 nodes, 3.4 s); the #1066 escalation cuts it off at 5000 | 42 columns free on both sides (layout positions); thousands of rejected Farkas proofs |

**Fix 1 -- noise relaxation (`DISCOPT_MILP_NOISE_RELAX`, `milp_driver::relax_noise_entries`).**
The #1296 gate is measured over the FBBT-implied box of the caller's rows, and a noise
entry whose effect is at most 1e-6 of its row's scale is removed with its interval
absorbed into the row's slack bounds (a superset of the feasible set). A per-row
absolute cap of 1e-7 on the total relaxed effect was added after the full Rust suite
caught a defect in the first version: on the #1537 fixture `x - 1e12 z <= 0`,
`x in [0, 10]`, the relative-only cap relaxed `x` away and the driver returned
`x = 10, z = 0`, infeasible by 10, because the incumbent check runs on the rows the
search used. *Retracted:* the first commit's message claimed incumbents were
re-verified on the original rows; they are verified on the rows the search ran on.

**Fix 2 -- aggregated c-MIR (`DISCOPT_MILP_CMIR`, `crates/discopt-core/src/lp/cmir.rs`).**
Marchand-Wolsey aggregation (<= 2 steps over original standard-form rows), closest-bound
substitution over {l, u, VLB, VUB} with variable bounds read from 2-3 nonzero rows,
integer complementation under the C-4 integral-bound premise, MIR at
delta in {1, 1/|a_k|} x {1, 2, 4, 8}. Entry experiment (Python prototype, kill criterion
stated first: >= 70 % root closure on both and an in-house confirm <= 10 s): root
86 % / 60 % (`rsyn` misses the root bar), confirm 159 / 1171 nodes (passes). Native
separator, in-house engine alone on the dumped masters, seeded, 30 s:

| master | c-MIR on | c-MIR off |
|---|---|---|
| `syn20m03m` | optimal, -2646.9509, 14454 nodes, 10.0 s | stalled at -2847.3, 56050 nodes |
| `rsyn0820m` | optimal, -1150.30054, 11540 nodes, 5.1 s | stalled at -1203.5, 54496 nodes |

Soundness tests: feasible-point sampling on 40 random big-M fixed-charge models
(3622 cuts, 116522 checks, 0 violations), a 30-model differential solve (same certified
optimum on and off).

**Falsified on the way: escalation resume for `m6`.** Hypothesis: give the time a failed
#1066 strong attempt leaves to the legacy profile, uncapped. It proved the dumped `m6`
master (19.2 s) -- and the same master after a lossless MPS round trip, coefficients
equal to 5e-16, did not (bound 77.03, 58959 nodes, tree drained early). A benefit that
does not survive a 5e-16 perturbation is not a mechanism; the change was withdrawn. The
stable signal is `FarkasRejectOpen` (6.6k-9.9k per run): with columns free on both sides
a floating-point Farkas ray certifies only when `a^T y` is exactly zero on every one of
them. `m6` stays open.

**Panels** (CLAUDE.md section 5; 150 instances = the 66-file in-repo corpus, every 3rd by
name of the 234 MINLPLib instances with `convex = True`, integers, `nvars <= 250`,
`ncons <= 500`, and the four #2107 instances; 20 s; arms interleaved per instance;
`pyscipopt` blocked; bounds against `minlplib.solu`; incumbents verified with
`check_feasibility` at 1e-5):

| flag | checks | violations | certified OFF -> ON | gained | lost | wall OFF -> ON |
|---|---|---|---|---|---|---|
| noise relaxation (final cap, c-MIR off) | 755 | 0 | 98 -> 101 | `clay0203hfsg`, `clay0303hfsg`, `rsyn0815m`, `smallinvDAXr5b150-165` | `syn20m02m` | 1367.6 -> 1331.6 s |
| c-MIR (noise relaxation on) | 757 | 0 | 99 -> 102 | `launch`, `rsyn0820m`, `syn20m02m` | none | 1343.4 -> 1315.5 s |

Attribution with the cumulative profile counters: the relaxation fires on the two `clay`
gains (5 and 7 entries) and on **none** of the noise panel's other gains
(`rsyn0815m`, `smallinvDAXr5b150-165`), its lost instance or its looser bounds, in
either arm, so those are timing noise (an earlier run with the first cap had
`smallinvDAXr5b150-165` as its one loss; it certifies in 11.8 s in both arms alone).
Of the c-MIR panel's gains, `rsyn0820m` and `syn20m02m` separate c-MIR cuts (382 /
366; `syn20m02m` certifies in 7.5 s) and `launch` separates none (noise). c-MIR
separates no cut on 5 of the panel's 7 looser bounds; `syn20m03m` is tighter in
3/3 interleaved reps (2806-2838 vs 3402-3432, maximize). The one reproducible loss is
`m7` (28.75 vs 61.8-63.1, 3/3, uncertified both ways; on its master alone 38.7 vs 103.9
at 20 s): the extra rows raise the node LPs' rejected unbounded verdicts 5 -> 27 against
its free layout columns -- the `m6` defect, which c-MIR exposes more often rather than
causes. Both flags graduate default-ON with `=0` opt-outs.

**End to end, no `pyscipopt`, 60 s:** `syn20m03m` optimal 20.3 s, `rsyn0820m` optimal
20.3 s, `clay0204hfsg` optimal 26.9 s, `m6` still `feasible` at the limit.

## 104. #2115: the in-house MILP driver on translation-invariant masters (2026-11-03)

**The symptom.** With `pyscipopt` absent (the default install), `m6` ended
`feasible` at 60 s, bound 62.83 against an optimum of 82.2569. The #2069 independent
confirmation of the HiGHS master's claim has only the in-house Rust driver, and that
driver could not close `m6`'s final master (258 rows x 86 columns, 30 binary,
**42 columns free on both sides**: layout positions, so the master is
translation-invariant and has no bound on them).

**The issue's diagnosis is falsified.** #2115 attributed the floor to rejected
Farkas rays (`FarkasRejectOpen` 6.6k-9.9k per run). Measured on the captured master
(`python/tests/data/oa_masters/m6_final_master_2115.npz`):

- Almost all of those rejections are per-sign or pre-cleanup. They are rescued by the
  other sign or by the #1355 cleanup (`FarkasCleanupRescue` 2783). Only **9** rays
  reach a final rejection.
- An exact projection of those 9 rays (below, with `c = 0`) certified **all 9**, and
  changed **neither the node count (38 594) nor the bound (62.83)**. It was not kept.
- The tree does not stop on time. It drains at 33.5k nodes of the second #1066
  attempt with ~45 s of budget left, against an `unresolved_floor`.
- The 8 `LpVerdictNumerical` nodes are the #1595 sub-`tol` re-pricing entering a
  column with reduced cost -4e-16..-8e-15. Its room is infinite, the resulting ray
  has `c^T d = 0` exactly and is refused, and the dual's correct `Optimal` comes back
  `Numerical` (`WarmSubtolRepairFailed`). Fixing that (measuring the noise test
  against `||a_j||_1 ||y||_inf` instead of only the local terms) took them 8 -> 0 and
  moved **nothing** either: the floor then came from 6 other nodes. It is not on
  this issue's critical path; it shipped separately (see 104.1).
- The floor's actual source: **`NodeNsAbstain` 3194** of ~29k nodes. The node bound
  is the Neumaier-Shcherbina bound from the node dual. It is `-inf` as soon as an
  open column has a reduced cost that can take its open side's sign. A free variable
  reaches the LP as `x+ - x-`, two `[0, inf)` columns. A reduced cost that is zero
  in exact arithmetic is known only up to rounding, so these columns defeat the
  bound even under a perfect dual. The #1729 repair (zero a logical's `y_i`, then
  scale `y`) cannot fix a `c_j = 0` structural column with the wrong noise sign, nor
  a free pair, which needs `r_j = 0` exactly. Abstaining nodes with nothing left to
  branch fold their parent bound into `unresolved_floor`.

So the issue named the right *class* (open columns whose dual quantity is zero only
up to rounding) through the wrong instrument (the Farkas verifier instead of the
node NS bound).

**The fix** (`lp/simplex/project.rs`, the last rung of `node_ns_bound`'s ladder). It
builds an *enclosure* `y* in yhat +/- rad` of a dual with `c_j - a_j^T y* = 0`
**exactly** on the offending columns, then evaluates NS rigorously over the whole
enclosure:

1. **Exact zeroing.** Each single-entry `c = 0` column gets `y_i = 0`.
2. **Frozen columns.** A `c = 0` column whose `y` is already exactly zero on its
   support is left alone, and its rows take no correction.
3. **Verified block solve.** The rest get a correction from a block solve on rows
   chosen by row-pivoted elimination. It is verified by
   `||I - RK||_inf <= alpha < 1/2` and `||z* - z~|| <= || |R| rho || / (1 - alpha)`,
   with every sum bounded by `gamma_k`.
4. **Closure.** The candidate set is closed under the projection: a correction can
   push a previously safe open column onto its open side. On `m6` that happened to
   every projected bound until the closure was added.

Sound for any input: an enclosure that does not verify reports nothing.

**Entry experiment** (captured master, `DISCOPT_PROFILE=1`):

| | OFF | ON |
|---|---|---|
| status | `iteration_limit` | **`optimal`** |
| bound | 62.83 | 82.2568769 |
| nodes | 38 594 | 25 406 |
| `NodeNsAbstain` | 3194 | 0 |
| `NodeNsProjectRescue` | 0 | 665 |

The issue's own warning was that a benefit which does not survive a 5e-16
perturbation is not a mechanism (§103.17). So the master was
re-solved after perturbing every coefficient and right-hand side by
`{-1, 0, +1} x 5e-16` relative, 3 seeds plus the unperturbed one. ON certified
**4/4**, OFF **0/4**.

**Graduation panel** (`discopt_benchmarks/scripts/issue2115_graduation_panel.py`,
data `docs/dev/data/2115-ns-project/`). The setup:

- 91 instances: the in-repo corpus plus 17 MINLPLib layout / OA-master instances.
- 60 s per arm, default route, `pyscipopt` blocked.
- Arms in separate processes, interleaved.

Result:

- **cert-clean:** 952 checks, 0 violations.
- **net-positive:** certified 63 -> 64 (`m6` 60.4 s `feasible` -> 14.8 s `optimal`).
  Wall where the rung ran went 223.6 -> 161.6 s (`m7` 55.6 -> 44.3, `slay07m`
  28.8 -> 25.2). Abstentions there went 11 143 -> 7.
- **Bounds:** no bound is looser on any instance where it ran. The 4 looser bounds
  in the table all have `NodeNsProjectTry = 0` in the ON arm, which makes them
  time-limit noise.
- **Graduated**, default ON, `DISCOPT_NS_PROJECT=0` opts out.

Two earlier runs are recorded as superseded, and the reasons are worth keeping:

- **`deterministic=True`:** that route sends `m6` to 861 spatial nodes and never
  reaches the MILP driver.
- **`pyscipopt` importable:** the dev extras install it, and SCIP then does the
  #2069 confirmation, so the in-house driver barely runs.

Both are cert-clean and outcome-neutral. A panel for a flag in the MILP driver has to
put the driver on the critical path. Check that the counters fired (§6) *and* that
the configuration is the one the issue describes.

`m7` at 20 s: bound 58.93 with c-MIR on and off alike (OFF: ~0 in both), so the
c-MIR loss #2115 reported is gone. At 60 s `m7` certifies in 42-44 s.


### 104.1 The sub-`tol` noise test is measured against `y`'s scale; `DISCOPT_SUBTOL_NOISE_GLOBAL` graduates by owner decision (2026-11-03)

**Amends §104.** That section said this fix was "not kept". It now ships.

**The defect.** `subtol_scan` (#1595) calls a wrong-signed sub-`tol` reduced cost
real when `|d_j| > 1e-6 (|c_j| + sum_i |a_ij y_i|)`. For a single-entry column,
`d_j = -a y_i` is one term, so it is always "relative size 1", however small `y_i`
is. The error in `y = B^-T c_B` is relative to `||y||_inf`, not to the entries a
column touches. On the `m6` master the duals carry `y_i` of 1e-15 residue
(`||y||_inf` 12..192) on rows with open slacks:

- the re-pricing entered those columns, because their room is infinite;
- the unblocked ray had `c^T d = 0` exactly and was rightly refused;
- so the LP came back `Numerical` when its dual had already reached `Optimal`.

All 13 sub-`tol` pivots on that master were of this kind. `subtol_scan` now also
measures against `||a_j||_1 ||y||_inf`. A column below that is not dropped: it
becomes a #1953 *suspect*, settled by the NS bound and one step of dual
refinement. So a genuine sub-`tol` reduced cost still enters. The #1595 witness
shape stays a candidate under both arms (Rust unit test
`subtol_noise_is_measured_against_y_scale_2115`), and the #1595/#1953 suites pass
with the flag on.

**Measured on the captured `m6` master** (NS projection on in both arms):

| | OFF | ON |
|---|---|---|
| `LpVerdictNumerical` | 13 | 0 |
| `SubtolPivots` | 13 | 0 |
| `UnboundedRejectObjective` | 8 | 0 |
| status | `optimal`, 25 406 nodes | `optimal`, 25 392 nodes |

**Panel** (`issue2115_graduation_panel.py --flag DISCOPT_SUBTOL_NOISE_GLOBAL`):

- **Setup:** 91 instances, 60 s, default route, `pyscipopt` blocked.
- **cert-clean:** 951 checks, 0 violations, no bound looser where it ran.
- **Fired** 22 times on 4 instances (`m6` 13, `m7` 6, `prolog` 2, `ex14_1_7` 1).
- **Outcome-neutral:** certified 64 -> 64, wall flat. **It does not meet §5's
  net-positive bar.**

One instance was checked by tracing, because its `Numerical` count went **up**
(43 -> 99). On `ex14_1_7` the two arms make exactly one different decision:

- OFF pivots on a `d_j = -2.8e-10` column at objective -12.8061.
- The objective then got *worse* (-12.806087, on a minimisation), and that LP
  failed the bounds audit and came back `Numerical`.
- ON declines the pivot, and the LP returns `Optimal`.

The later counts differ because the LP sequence differs from there on: the next LP
is at -6.75 vs -12.8. Both arms certify the same optimum, and the counts are
deterministic across repeats. So the increase is path divergence, not the
mechanism.

**Decision: graduated by owner decision as a verdict fix**, default ON,
`DISCOPT_SUBTOL_NOISE_GLOBAL=0` opts out. This is an explicit override of §5's
net-positive bar, recorded in the flag audit. The rationale: OFF discards a correct
`Optimal` for a `Numerical` built on a pivot whose reduced cost is rounding residue.
ON settles that column through the existing verification instead.

## 105. #2142 item 3: cstr big-M's per-node propagation is exonerated (2026-11-04)

**Hypothesis (killed).** cstr big-M's dual bound gets less from per-node propagation than
SCIP's does: at the same node budget, ours is 35-40 % lower. With node propagation off,
both solvers collapse (ours 0.070, SCIP 0.110). The guess was that the kernel's
`propagate_spec_fixpoint` stops looser than a full FBBT, or looser than SCIP's
propagation, on the same box.

**Instrument (bound-neutral).** Two additions:

- `_rust.propagate_spec_py(spec..., lo, hi, cutoff, rounds)` runs the kernel's fixpoint
  on one box.
- The `node_observer` record now also carries:
  - `pre_lo` / `pre_hi`: the box as it was popped;
  - `lo` / `hi`: the box the LP was assembled over;
  - `cutoff`: the cutoff propagation ran under.

Pinned by `test_2142_propagate_spec_binding.py`. The observer copies the box only while
it is attached. cstr big-M at a deterministic 10k nodes gives bound
`0.970778897578354` with the observer and without it, the same as the pre-change baseline.

**Experiment.** The scripts are in `docs/dev/data/2142-propagation/` (raw logs removed; see its README).

1. Capture 187 node boxes from cstr big-M (`p1_capture.py`, every 100th node of a
   deterministic 20k-node run). The capture was taken with `DISCOPT_LP_DUAL_REBUILD`
   OFF, because that flag is retired; the run reproduces the OFF baseline bound of
   1.3432. The `rebuild10k_*` logs repeat the experiment on a flag-ON 10k capture, with
   the same conclusions.
2. On each pre-propagation box, under its cutoff, compute three boxes (`p2_compare.py`):
   - **K:** the kernel;
   - **R:** a numpy reference FBBT (`fbbt_ref.py`). It has the full textbook
     contractors, including extended division for a factor that straddles zero and the
     two-piece even-power reverse step. It runs to convergence with a 1e-12 margin.
   - **S:** SCIP 6.3 root propagation on the same spec (`scip_prop.py`). Presolve,
     separation, LP, heuristics, symmetry, conflict analysis, OBBT and redcost are all
     off; `numerics/boundstreps=1e-9`; `limits/nodes=1`.

| comparison (flag OFF, 187 boxes, 17,325 column comparisons) | result |
|---|---|
| `propagate_spec_py(pre, cutoff, 15)` == the tree's own post-propagation box | **187/187 bit-identical** (proves the probe fired) |
| boxes proven empty: K / R / S | 22 / 22 / 22 |
| K looser than S (>1e-6 rel.) | **0 columns** |
| S looser than K | 1,148 columns on 76 boxes |
| K looser than R | 184 columns on 26 boxes; width ratio R/K: median 0.999996, min 0.9973 |
| R run with the kernel's own `EPS` (1e-9 margin and change threshold) vs K (`p4_eps.py`) | **0 differences either way, 165/165 boxes** |

Two arms were also run:

- **SCIP's default `boundstreps=0.05`:** looser still. 6 of 11 empty boxes found on the
  flag-ON capture, and never tighter than K.
- **K at 100,000 rounds instead of 15:** it does not change the K-vs-R residual. The
  residual is entirely the `EPS = 1e-9` outward margin and change threshold acting on
  geometric-convergence tails.

**Verdict.** On every box, the kernel's propagation is at least as tight as SCIP's
propagation. It equals the reference FBBT up to the `EPS` tail, which is under 0.3 %
of a width. So propagation strength per box is not the gap.

- **Do not build:** lowering `EPS`, more rounds, a straddling-zero extended division,
  or the even-power union reverse step. None of them changes a box here.
- SCIP's in-tree propagation edge (§3 of the #2142 attribution) is therefore not
  stronger propagation. It must come from what propagation is fed: a tighter LP bound
  per node, which turns into more cutoff fathoming.

**Next candidate (entry measurement only, `p5_relax.py`).** This compares the node
relaxation at fixed boxes. For each of the 95 captured nodes with a finite bound, take
our node bound on its post-propagation box. Compare it with SCIP's root dual bound on
the same box, with separators off but LP and constraint enforcement on.

- SCIP is tighter by more than 1e-4 on **31 of 94** boxes: mean +0.014, max +0.31
  (0.27 -> 0.59). We are tighter on 7 boxes.
- SCIP proves 1 box infeasible that our LP bounds finitely.
- The flag-ON capture shows the same: 29 of 123 boxes, max +0.50.

The kernel relaxes each lifted `Q²` monomial with three fixed tangents, at `li`, the
midpoint and `ui` (`mccormick_patch::monomial_rows`). `detect_convex_quad_forms` finds no
cut form, so `tree/cut_forms = 0`. SCIP's nonlinear handler adds a tangent at the LP
point whenever enforcement finds it violated. The next entry experiment is therefore
**LP-point tangent (OA) cuts for convex lifted monomials** in the kernel's node
separation loop, measured at these fixed boxes before any tree run. That is still a
hypothesis; this section only measures the relaxation gap.

**Retraction (2026-11-04, CLAUDE.md §11; measured in §106).** The verdict above, "on every
box the kernel's propagation is at least as tight as SCIP's … so propagation strength per
box is not the gap", is wrong for the box the tree actually uses. The K-vs-S and K-vs-R
rows compared boxes started from the *pre*-propagation box. The tree stops at 15 rounds,
and its own `p2` log already shows that 15 rounds is looser than the converged kernel
fixpoint on 90 of 187 boxes (`k15_vs_kinf_looser_boxes: 90`); the "K at 100,000 rounds"
arm was read only against R. On the 95 finite-bound boxes, re-running the kernel's own
propagator to convergence closes **97.5 %** of the fixed-box SCIP-vs-ours LP gap (§106).
The kernel's contractors are exonerated. The 15-round cap on the per-node box is not.
"Do not build more rounds" also falls: in the tree, 1000 rounds is worth +36 % at 10k nodes
and +7.6 % at 20k (§106).

## 106. #2142 item 3: LP-point tangents falsified; the fixed-box gap is the propagation round cap (2026-11-04)

**Hypothesis (killed).** §105 found SCIP's fixed-box bound tighter than ours on 31 of 94
boxes. The guess was that SCIP's nonlinear handler gets this by enforcing an LP-point
tangent for each violated convex term. The kernel has no cut family here
(`tree/cut_forms = 0`). The 5 lifted `Q²` monomials get three fixed tangents each.

**Kill criterion:** tangent refinement closes less than 50 % of the summed SCIP-vs-ours gap
on the 31 boxes.

**Instrument.** `_rust.solve_spatial_node_py` runs `solve_spatial_node_with_cuts` on one box.
That is the tree's node solve, with no warm start, OBBT off, and an optional cut block.
It returns the NS safe bound. It is pinned by `test_2142_solve_spatial_node_binding.py`.

The scripts are in `docs/dev/data/2142-tangent/` (raw logs removed; see its README):

- `t1_capture_lp.py` re-captures the 20k-node `DISCOPT_LP_DUAL_REBUILD`-absent run. It
  reproduces the bound 1.3431805 and the 187 boxes of the §105 capture bit for bit.
- `t2_tangent.py` adds the tangent `s >= 2x0·x - x0²` at the LP point for every violated
  square, re-solves, and stops after 20 rounds or when nothing is violated.
- On these boxes the cold kernel re-solve reproduces the tree's node objective on 94/95.
  The 95th box is uncertified cold, and SCIP proves it infeasible.

There is nothing else to refine. Every other term is a single-column product `x_i·x_j`
(24 BLFs), and McCormick is already its exact envelope on the box. The secant of `x²` is
already its concave envelope.

| fixed-box arm (95 boxes, the §105 capture, 15-round tree boxes) | SCIP tighter > 1e-4 / ours tighter | Σ(SCIP − ours) over SCIP-tighter boxes |
|---|---|---|
| ours vs SCIP (p5 arm: LP + enforcement, separators off, `boundstreps=1e-9`) | 31 / 7 | 1.340 |
| **ours + LP-point tangents (≤ 20 rounds)** | tangents fire on 72 boxes (344 cuts), raise the bound > 1e-4 on 13 | closes **0.023 = 1.7 %** |
| SCIP with each `nlhdlr/*/enabled=False` (bilinear, convex, concave, quadratic, perspective, soc, quotient, signomial) | 31 / 7, every arm identical | 1.340 |
| SCIP `propagating/maxroundsroot=0` | 10 / 13 | 0.023 |
| SCIP `constraints/linear/propfreq=-1` | 9 / 14 | 0.023 |
| SCIP `constraints/nonlinear/propfreq=-1` | 18 / 16 | 0.046 |
| SCIP default `boundstreps=0.05` | 25 / 8 | 0.551 |

**Verdict: killed** (1.7 % against the 50 % criterion). No tangent separator was built. No
SCIP nonlinear handler contributes; the advantage disappears when SCIP's root
propagation is off. The kernel's own propagator explains why (`t3`–`t5`):

- Re-running `propagate_spec_py` on the tree's post-propagation box tightens it on 44/95
  boxes. SCIP's propagation of that same box tightens the same 44.
- Our node LP on SCIP's re-propagated box closes 97.5 % of the gap.
- From the pre-propagation box under the node's cutoff, the round cap sweeps as follows:

| rounds | 15 | 30 | 50 | 100 | 200 | 500 – 100,000 |
|---|---|---|---|---|---|---|
| gap closed | 0 % | 14.4 % | 38.6 % | 77.9 % | 96.5 % | **97.5 %** |
| propagation, ms/box | 0.38 | 0.49 | 0.68 | 0.99 | 1.64 | 3.1 |

Only 49/95 boxes reach their fixpoint within 15 rounds; 28 need 500–1000. The contraction
is geometric, with up to a 97.5 % width shrink beyond round 15.

Applied to the tree, the round cap is worth far less than at fixed boxes (`t6_tree.py`, deterministic, `propagation_rounds` injected):

| cstr big-M | 10k nodes | 20k nodes |
|---|---|---|
| 15 rounds (default) | 0.5568 (50.5 s) | 1.3432 (79.3 s) |
| 200 rounds | 0.7391 (54.3 s) | |
| 1000 rounds | 0.7581 (57.7 s) | 1.4448 (123.0 s) |
| SCIP default | 1.534 | 2.393 |

Inside the tree a child inherits its parent's propagated box, so the tail keeps contracting
with depth. That is why the fixed-box 97.5 % turns into +36 % / +7.6 %.

**Per-node relaxation is at parity once the box is converged.** On the 110 finite-bound
boxes of the 1000-round tree (`t1` with `PROP_ROUNDS=1000`, `t2_r1000.log`):

- SCIP is tighter on 14 boxes and we are tighter on 10.
- The summed SCIP edge is **0.037**.
- Tangents close 91.6 % of that residual.

Yet that tree's bound is 1.44 against SCIP's 2.39 at 20k nodes. **The remaining in-tree gap
is not the node relaxation on a given box. It is which boxes the search creates.**

That reopens branching *variable and point* selection. Integer-first, originals-only, and
node selection were falsified in the #2142 attribution, but SCIP's violation-based
candidate scoring and its branching point were not tested. `DISCOPT_SCALE_FREE_BRANCHING=1`
is still the only existing knob that moves this bound.

**Do not build:**

- LP-point tangent cuts for this class;
- any SCIP nonlinear-handler port.

**Candidate, not built.** Raise the per-node round cap, or replace it with a
progress-based stop. The measured price is +55 % wall at 20k nodes for +7.6 % bound. It
needs its own §5 panel, and on this evidence it is a small lever.

## 107. #2142 item 3: the branching point — slivers falsified, SCIP's point rule wins on cstr only (2026-11-04)

**Hypothesis (killed).** The kernel splits at the raw LP value with only a `1e-9·width`
interior margin, while SCIP keeps the point at least `branching/clamp = 0.2` of the width
from either bound. The guess was that we often split slivers near a bound, so one child
barely changes and the bound crawls.

**Kill criterion:** fewer than 10 % of spatial splits within 5 % of an edge.

**The premise was wrong for the default path.** The kernel's own default is
`spatial_midpull = 0`, but `Model.solve` passes `spatial_midpull = 0.75` (with
`spatial_score` and `spatial_pscost_weight = 1`) since #1970 graduated. A 0.75 midpull
puts every split at least 37.5 % of the width inside, so a sliver is impossible.

**Instrument (bound-neutral).** `s1_splits.py` reads the `node_observer` stream. A child's
pre-propagation box is its parent's post-propagation box with one coordinate overridden
(`QNode::into_box`), so each branching decision (column and value) is recovered exactly
whenever at least one child was solved. The run asserts that no child differs from its
parent in more than one coordinate. The observer leaves the bound unchanged: 0.5568486578
at 10k nodes and 1.3431805086 at 20k, both equal to the baseline.

| cstr big-M, default path | 10k nodes | 20k nodes |
|---|---|---|
| spatial / integer splits recovered | 4,982 / 14 | 9,980 / 14 |
| splits within 1 % / 5 % / 20 % / 35 % of an edge | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| relative position, min – max | 0.3754 – 0.6246 | 0.3752 – 0.6246 |
| position histogram, 0.35–0.65 in 0.05 bins | 1213 1329 1035 893 416 96 | 1410 2818 2613 2048 952 139 |
| split-domain width / root width: median (q25, q75) | 0.34 (0.15, 0.52) | 0.23 (0.11, 0.39) |
| share of splits on a domain narrower than half its root width | 73 % | 82 % |

**Verdict: killed** (0 % against the 10 % criterion).

**The converse.** SCIP's `branching/midpullreldomtrig = 0.5` means that `pyscipopt`'s
`libscip` describes the parameter as "multiply midpull by relative domain width if the
latter is below this value". That is a scaling, not an on/off switch. On a domain narrower
than half its global width, SCIP therefore splits nearer the LP value: at the median width
here (0.23), its effective midpull is about 0.17, against our fixed 0.75. Ours is the
over-centred rule.

**Step 2: SCIP's rule as kernel options** (commit `feat(kernel): #2142 item 3`):

- `SpatialTreeConfig::spatial_clamp` and `spatial_midpull_reldomtrig` both default to 0.
  At 0 they are bit-identical to the #1970 rule (Rust test over 30,000 points).
- The trigger uses the column's global width and is skipped when a global bound is the
  `1e20` sentinel. The clamp acts only on finite domains.
- The flag is `DISCOPT_SPATIAL_BRANCH_CLAMP` (clamp 0.2, trigger 0.5).
- Profile counters `SpatialSplits` and `SpatialSplitMoved` record each spatial split and
  each split whose point the rule moved.

Arms were injected into `solve_spatial_tree_py` (`s2_arms.py`, deterministic, at most 3
concurrent).

| cstr big-M arm | 10k nodes | 20k nodes |
|---|---|---|
| base (#1970: midpull 0.75) | 0.5568 (51.1 s) | 1.3432 (85.6 s) |
| clamp 0.2 | 0.5568 (50.3 s), bit-identical | 1.3432 (80.5 s), bit-identical |
| midpull 0.75 + trigger 0.5 | 1.1078 (52.5 s) | 1.6985 (82.5 s) |
| **clamp 0.2 + midpull 0.75 + trigger 0.5 (= SCIP)** | **1.1636 (47.5 s)** | **1.6787 (62.7 s)** |
| SCIP + `scale_free_branching` | 1.2697 (43.3 s) | 1.7740 (65.5 s) |
| midpull 0 + clamp 0.2 (LP value, clamped) | 1.0685 (43.3 s) | 1.4798 (58.4 s) |
| `scale_free_branching` alone | | 1.8436 (203.4 s) |
| SCIP 10 (PySCIPOpt 6.3) on the same spec (§105) | 1.534 | 2.393 |

The clamp alone is a no-op under a 0.75 midpull. The whole effect comes from splitting
narrowed domains nearer the LP value.

Nodes to certify, with a 150k cap:

| arm | result at the cap or at certification |
|---|---|
| base | **not certified**, bound 2.8697 at 150k nodes (2,946 s) |
| trigger alone | not certified, bound 3.0539 at 150k nodes (463 s) |
| **SCIP rule** | **certified at 119,015 nodes**, bound 3.06171 (368 s) |
| SCIP itself | ~38k nodes |

**Step 3: decision replay.** The 200 sampled nodes are spread evenly over the 9,994
branched parents of the default 20k tree (`s3_capture.py`). For each one, SCIP is run on
discopt's spec with:

- every column bounded to the node's post-propagation box;
- `setObjlimit` set to the node's cutoff;
- presolve, heuristics and root separation off;
- `limits/nodes = 1`.

SCIP's decision is read from the root's children with `getParentBranchings`, and its LP
value from an `LPSOLVED` event handler (`s3_scip.py`, `s3_analyse.py`).

- **On SCIP defaults, SCIP branches on only 82 of the 200 boxes.** It closes the other 118.
  Without the objective limit, 116 of those 118 are still infeasible: the box holds no
  feasible point. With `propagating/obbt/freq = -1`, 113 of the 118 stop being infeasible.
  With `propagating/maxroundsroot = 0`, all 118 do. So **SCIP's root OBBT proves 57 % of the
  boxes our 20k tree branches on empty.** SCIP runs OBBT at the root only (`freq = 0`), so
  this is an artefact of replaying a node as a fresh root, not something SCIP does at that
  node in its own tree. The kernel's OBBT was falsified as an in-tree lever in the #2142
  attribution. It is recorded here because the replay must switch it off to emulate an
  in-tree node.
- **With OBBT off (the in-tree emulation),** SCIP branches on 195 of the 200 boxes:
  - **Variable agreement is 27/195 = 13.8 %.**
  - SCIP picks a spec-original column 191 times; we do 170 times.
  - Where the column agrees, the point agrees too: median |Δ relative position| 0, 90th
    percentile 0.03. The LP value also agrees: median |Δ|/width 1e-4.
  - SCIP's point equals `0.75·mid + 0.25·lp` on 194 of 194 continuous picks. At a replay
    root, SCIP's global domain is the box, so its trigger never fires there.
- **Not run:** driving the kernel with SCIP's variable rule (violation-based, with violation
  split by midness, pseudocost, `highscorefactor`). The replay says that rule is the
  remaining difference: the point now matches, and the variable choice agrees on one
  decision in seven.

**Step 4: §5 panel.** `DISCOPT_SPATIAL_BRANCH_CLAMP` ON vs OFF. Each solve ran in its own
process under `DISCOPT_PROFILE=1` and `PYTHONHASHSEED=0`, deterministic, with arms
interleaved.

| panel | checks / violations | fired | outcome where it fired |
|---|---|---|---|
| in-repo corpus, 74 instances, `max_nodes=2000`, 120 s backstop, 2 jobs | 858 / 0; unfired bit-identical 57 checked, 16 at the wall backstop | **1 (tanksize)** | tanksize certified in both arms, **519 → 705 nodes** (+36 %) |
| `python/tests/data/minlplib` instances not in the corpus, plus nous1 and st_m2 (60 total), ON-only fire screen at 2000 nodes / 30 s (`s4_screen.py`) | — | 12 | — |
| those 12, same panel settings | 129 + 11 / 0 | 12 | certified 8 → 8, nodes on the 8 certified 700 → 720. Better: fuel 17 → 15, st_e07 29 → 25, st_z 23 → 17. Worse: nvs20 181 → 187, st_e03 263 → 267, st_e05 131 → 153. Node-limited bounds: st_e31 tighter, rbrock and ex1252a looser, **nous1 1.2849 → 1.2744** |
| nous1 to certification (`gap_tolerance=1e-4`) | certified in both arms | | **15,233 → 17,187 nodes** (+13 %), 36.1 → 38.2 s |
| GDP parity, 24 instances × {big-m, hull}, `max_nodes=5000`, 120 s backstop, 1 rep (96 solves, split over 3 processes by `--include`) | 0 incorrect, 0 crossings, 0 solved lost; unfired bit-identical 24 pairs checked (18 at the wall, 0 differ); kaibel and mod_hens error in both arms | **cstr only** (big-m, hull) | cstr big-M bound **0.2152 → 0.7584** at 5000 nodes; cstr hull wall-terminated in both arms, 437 → 658 nodes, bound 0.0940 in both. The one "solved-gained" row, `constrained_layout_clay0203` big-M (OFF 120.8 s at the wall, ON 119.1 s), is unfired (`SpatialSplits = 0`, 133 nodes in both arms), so it is wall noise and not the flag |

**Verdict: cert-clean, not net-positive. Retired.** The rule wins big only on the
motivating instance. On cstr it takes the tree from uncertified at 150k nodes to certified
at 119k. Beyond cstr it is mixed to harmful:

- tanksize +36 % nodes;
- nous1 +13 % nodes to certify (nous1 is #1970's probe);
- three of eight small certifiers worse and three better.

CLAUDE.md §2 rejects a change whose benefit is confined to one instance. The flag, the two
kernel options and the `SpatialSplit*` counters are removed (commit `revert(kernel): #2142
item 3`). The measured state is the commit before it.

**What this changes in the #2142 picture.**

- The branching **point** is not where SCIP's edge comes from in general. It does matter for
  cstr, whose splits fall 82 % on narrowed domains. That is a property of the instance,
  not a rule to ship.
- The replay localises the remaining difference to the branching **variable**: 13.8 %
  agreement at identical boxes, LP points and split points.
- The next entry experiment is a kernel scoring arm that follows SCIP's
  `constraints/nonlinear/branching/*`: violation split by midness, `highscorefactor = 0.9`,
  pseudocost weight 1 under SCIP's reliability rule. It must first replay at these 195
  boxes and show agreement well above 13.8 %, and only then be run as a tree arm.

**Do not build:**

- a clamp alone (a no-op under the 0.75 midpull);
- any further split-point tweak aimed at cstr.

Data: `docs/dev/data/2142-branching/` (see its README).

## 108. #2142: the branching variable — SCIP's violation measure reproduces its picks, wins on cstr, and is retired (2026-11-05)

**Hypothesis.** §107's replay found that SCIP and the kernel choose the same branching
variable on 27 of 195 identical boxes (13.8 %). The guess was that the difference is the
violation measure in #1970's spatial score, not the pseudocost. SCIP's `cons_nonlinear.c`
(v10.0.0 source, read for this entry) does three things differently:

- it scores a term by its *relative* violation, `|gap| / max(1, |f(x)|)`
  (`SCIPgetExprRelAuxViolationNonlinear`);
- it splits that score over the term's variables by midness, `max(0.05, min(x - lo,
  hi - x) / (hi - lo))` (`branching/violsplit = 'm'`), not evenly;
- it picks uniformly at random among candidates scoring `>= 0.9 x` the best
  (`branching/highscorefactor`). At a replay root there are no pseudocosts, so SCIP's
  replayed pick is violation-only.

**Kill criterion:** no offline rule reaches well above 13.8 % agreement (target >= 50 %)
on the replayed boxes.

**Entry experiment (offline, no tree runs).** `v1_rules.py` re-solves the kernel's node
LP on each of the 192 boxes that re-solve `optimal` (190 reproduce the tree's bound) and
scores candidate rules at that point. `v2_scip_lp.py` re-runs §107's replay (all 195
decisions reproduced) and also records SCIP's own LP point, so the rule can be separated
from LP-point differences. "In set" is SCIP's pick inside the rule's 0.9 set.

| rule (192 boxes) | top-1, our LP | in set, our LP | top-1, SCIP's LP | in set, SCIP's LP |
|---|---|---|---|---|
| #1970: absolute gap, even split | 17.2 % | 23.4 % | 26.6 % | 41.1 % |
| absolute gap, midness split | 19.8 % | 25.0 % | 31.8 % | 44.8 % |
| relative gap, even split (convex-square side skipped) | 44.3 % | 57.8 % | 54.2 % | 79.2 % |
| **relative gap, midness split (SCIP)** | **44.3 %** | **65.6 %** | **62.0 %** | **99.0 %** |
| relative gap, width split | 25.5 % | 30.7 % | 31.8 % | 38.0 % |

At SCIP's LP point the SCIP rule contains SCIP's pick on 99.0 % of boxes. The remaining
top-1 misses come from SCIP's random tie-break (mean set size 1.53). At our LP point,
LP-point degeneracy costs another 18 points. Leaving out convex squares whose aux lies
below `x²` (SCIP separates those) changes nothing. The relative scaling is the lever.
**Verdict on entry:** the rule is identified. The kill criterion is met on the in-set
measure (65.6 %, and 99.0 % at SCIP's LP point). Top-1 is 44.3 %, short of 50 % only by
SCIP's random pick and LP-point differences. Proceeded.

**Kernel option (commit `feat(kernel): #2142 — SCIP's violation measure`).**
`SpatialTreeConfig::spatial_viol_scip` changes only the violation component. The
pseudocost and the split point are unchanged. The flag is `DISCOPT_SPATIAL_VIOL_SCIP`.
The profile counters `SpatialViolScipPicks` / `SpatialViolScipChanged` record picks made
under the rule and those whose column differs from #1970's at the same point.

**cstr big-M arms** (`v3_arms.py`, deterministic, 3 concurrent processes):

| arm | 10k nodes | 20k nodes |
|---|---|---|
| base (flag OFF; bit-identical to §107's baseline) | 0.5568486578 (49.5 s) | 1.3431805086 (80.7 s) |
| **SCIP violation measure** | **1.3943 (81.8 s)**, 2,232 of 5,600 picks changed | **1.8051 (162.3 s)** |
| SCIP violation measure, pseudocost weight 0 | 0.4676 (63.7 s) | 0.8292 (102.6 s) |
| §107's SCIP point rule (retired) | 1.1636 | 1.6787 |
| SCIP 10 on the same spec | 1.534 | 2.393 |

The rule needs the pseudocost; without it the bound is below base. Per-node wall is
about 1.65-2x base in both runs. The walls are not load-gated, but the two arms ran side
by side. Nodes to certify: the ON tree stops at **117,675 nodes, bound 3.06171**
(incumbent 3.06201, `gap_certified=False`, 1,061 s). Base has bound 2.8697 at 150k nodes.

**§5 panel** (scripts as §107; deterministic, `max_nodes=2000`, 120 s backstop,
`PYTHONHASHSEED=0`, `DISCOPT_PROFILE=1`, arms interleaved; `--jobs 3`, load 6-10):

| panel | checks / violations | fired | outcome where it fired |
|---|---|---|---|
| in-repo corpus, 74 instances | 855 / 1 (see below); unfired bit-identical 57 checked, 16 at the wall | **tanksize only** | certified in both arms, **519 -> 771 nodes (+49 %)** |
| the one violation, cvxnonsep_psig30 "certification lost", and heatexch_gen1 looser | | **unfired** (0 picks in both arms) | both at the wall backstop under load 8-10. Re-run at load 2-3: identical status/bound/nodes in both arms (89 / 413 nodes). Load, not the flag |
| ON-only fire screen, §107's 60 extra instances | | 10 | |
| those 10 (9 + nous1), same settings | 105 + 11 / 0 | 10 | certified 6 -> 6. Better: nvs20 181 -> 151, st_e03 263 -> 241, st_e05 131 -> 125. Neutral: fuel, st_e07, st_z, rbrock. Looser node-limited bounds: **ex1252a** (128893 -> 128861; undecided node LPs 11 -> 68) and **nous1 1.2849 -> 0.8074** |
| nous1 to certification (`gap_tolerance=1e-4`) | certified in both arms | | **15,233 -> 34,581 nodes (+127 %)**, 39.8 -> 79.1 s |

The GDP parity panel was not run. The net-positive bar already fails by large margins on two of #1970's own probes
(nous1, its entry instance: +127 %; tanksize, its headline win: +49 %), and a GDP win cannot outweigh them under CLAUDE.md §2.

**Verdict: cert-clean, not net-positive. Retired.** SCIP's violation measure reproduces
SCIP's variable choice (99 % in-set at SCIP's LP point). It is worth more on cstr than
§107's point rule: 1.81 vs 1.68 at 20k nodes, and the tree reaches 3.0617 at 118k nodes.
Beyond cstr it is harmful on exactly the instances #1970 was tuned on.

The likely reason, not tested: the measure is calibrated for SCIP's pseudocost
normalisation. SCIP drops an unreliable pseudocost from a candidate's weighted score and
divides by the weights actually used. The kernel adds a mean-imputed pseudocost to every
candidate. Mixing the relative violation into the kernel's sum changes the balance of
the two components on instances whose gaps are large in absolute terms (nous1).

What a next attempt needs:

- SCIP's per-candidate weight normalisation with a reliability threshold
  (`branching/pscostreliable = 2`), measured as a pair with this measure, never alone;
- a check of the in-tree pick agreement against a SCIP *in-tree* trace. The replay
  roots have no pseudocosts, so they validate only the violation half.

The flag, the kernel option, the counters, the binding kwarg and the Rust test are
removed (commit `revert(kernel): #2142`). The measured state is the commit before it.

**Do not build:**

- the relative/midness violation measure alone on top of #1970's pseudocost sum;
- a pseudocost-free violation rule (0.83 at 20k nodes, below base).

Data: `docs/dev/data/2142-branching-var/` (see its README).

## 109. #2142: SCIP pseudocost normalisation — killed at the entry test

**Hypothesis (from §108):** the SCIP violation measure hurt nous1/tanksize because our
kernel adds a mean-imputed pseudocost to every candidate, whereas SCIP drops
unreliable pseudocosts and normalises each score by the weights it actually uses.
Pairing the measure with that normalisation should remove the harm.

**Kill criterion (stated before running):** stop if either arm is worse than base by
more than ~10% on nous1 nodes-to-certify (15,233) or tanksize nodes (519).

| arm (deterministic, to certification) | nous1 nodes | tanksize nodes |
|---|---|---|
| base | 15,233 (30.9 s) | 519 |
| measure + normalisation | 14,763 (32.5 s, −3%) | 589 (**+13.5%**) |
| normalisation alone | 13,609 (100.0 s, −11%) | 743 (**+43%**) |

All six runs certified with `executed assertions: 2`. Both arms fail the tanksize
criterion, so neither was taken to cstr or a panel, and no flag was committed. The
combination does remove most of §108's nous1 harm (34,581 → 14,763), which supports
the hypothesis's mechanism, but not enough of tanksize's. The criterion is not
relaxed after the fact (§4).

**Status of item 3 (branching):** three SCIP components have now been measured one at
a time — the point rule (§107), the violation measure (§108), the pseudocost
normalisation (this section). Each moves cstr toward certification and each costs a
reference instance of #1970. Data: `docs/dev/data/2142-pscost-norm/`.


## 110. #2142: the three SCIP branching components combined — killed at the entry test

**Hypothesis:** §107-§109 each measured one SCIP branching component and each helped
cstr while hurting a #1970 reference instance. SCIP uses them together; the harm of
each might come from pairing it with the other two components' #1970 counterparts, so
the combination (point rule + violation measure + pseudocost normalisation, one flag
`DISCOPT_SPATIAL_BRANCH_SCIP`) might keep the cstr gain without the reference cost.
This was the one final bounded test approved for the branching item.

**Kill criterion (fixed before running, not to be relaxed):** worse than base by more
than 10% in nodes to certification on either tanksize (519) or nous1 (15,233) → stop,
retire, no flag committed beyond a revert.

| arm (deterministic, to certification) | tanksize nodes | nous1 nodes |
|---|---|---|
| base (flag OFF; reproduces §109's base bit for bit) | 519 | 15,233 |
| all three SCIP components | 1,087 (**+109%**) | 11,603 (−24%) |

All four runs certified (`executed assertions` 1 OFF / 2 ON). With the flag on the
scored rule made 540 / 5,799 picks (475 / 5,223 differing from #1970's) and the point
rule moved 518 / 3,460 splits, so the arm was live. The combination is the best nous1
arm of the series, but tanksize is worse than any single component (§109's worst was
+43%): the components' tanksize costs compound rather than cancel. The criterion
fails, so cstr and the §5 panels were not run, and the flag was retired in the commit
after the one that introduced it (§5, *Retired*).

**Status of item 3 (branching):** closed as a direction. The point rule, the violation
measure, the pseudocost normalisation, and all three together have each been measured;
every arm that helps cstr costs a #1970 reference instance beyond the fixed bound.
Do not rebuild any of them, singly or combined, without a new mechanism that explains
the tanksize cost. Data: `docs/dev/data/2142-scip-branching/`.

## 111. #2142: mixed hull — big-M for rows the detector cannot prove convex — killed at the entry test (2026-11-05)

**Hypothesis.** Under hull, the eps-perspective of cstr's nonconvex disjunct rows has
`1/yhat` factors near 1e27, which makes the relaxation vacuous while any selector is
free. The proposed fix keeps the perspective only for rows that the convexity detector
proves convex. Every other nonlinear row would get big-M rows on its own columns,
with the shipped `_compute_big_m` and the same loud refusal. The disjunct's linear rows
would still be hulled on the disaggregated copies. The intended result was a bound above
both today's hull and big-M.

**Caveat, stated before running.** If the detector proves none of cstr's rows convex,
then the mixed form is "hull on the linear rows, big-M on the nonlinear rows". That form
can beat big-M only through the linear rows' hull.

**Kill criterion (fixed before running).** The mixed form's deterministic 20k-node bound
must be better than big-M's 1.3432.

**Convex fraction.** cstr has 75 disjunct rows in 10 hulled blocks. 70 are linear. The
other 5 are bilinear mole-balance equalities (`rate * V`). The detector proves **0 of
the 5** convex. A nonlinear equality cannot be convex in any case. The lowering moved all
5 to big-M and none to the perspective (`e0_classify.log`).

| arm (cstr, deterministic, `PYTHONHASHSEED=0`) | 1 node | 10k nodes | 20k nodes |
|---|---|---|---|
| hull (flag OFF) | 0.0 | 0.0940 (855.5 s) | not run (killed first) |
| big-M (reproduces §108 bit for bit) | -1e-12 | 0.5568486578 (46.8 s) | 1.3431805086 (§108) |
| **mixed hull** | -2e-11 | **0.5027153230** (90.1 s) | **1.1272313697** (142.7 s) |

All arms ran with `executed assertions: 4`. The mixed arm fired on 5 rows. It beats today's hull, 0.503 against 0.094 at 10k, and is about 9x faster per node, but it is below big-M.

**Verdict: killed.** At 20k nodes the mixed bound is 1.1272, below big-M's 1.3432, and
it is below big-M at 10k as well. Hulling cstr's 70 linear rows on disaggregated copies
does not make up for the larger model. The mixed form has the copies and their link
rows, and it does not get big-M's `gdp.bound_pretransformation` bound rows. On a model
whose nonlinear rows are all nonconvex equalities, the design cannot certify where
big-M cannot. As required, it was not taken to step 2, the soundness tests or the
panels. The flag and its implementation were removed in the commit after the one that
added them (§5, *Retired*). They never reached `main`. Commits: `8292ded9` / `d3d59a0f`
(flag), `bcdf1e61` (retirement).

**Do not build:** any hull variant that sends cstr's bilinear equalities to big-M while
keeping the rest of the hull. A cstr-hull fix has to change how the *nonconvex* rows are
relaxed at fractional selectors. Changing which lowering they get does not help: the
big-M one is already measured above. Data: `docs/dev/data/2142-hull-mixed/` (see its
README).


## 112. #2142 Part A: learned dual-proof (Farkas) rows — graduated (2026-11-05)

**Hypothesis** (`docs/dev/data/2142-scip-expert/findings.md`). SCIP's advantage on cstr
big-M comes entirely from the dual-proof constraints of its conflict analysis
(`conflict/useinflp=d` reproduces default bit for bit; conflict off costs 2.393 -> 1.854
at 20k nodes). Offline, appending 40 such rows, learned from discopt's own first 5k
nodes, certifies cstr big-M at 53,051 nodes. Base is uncertified at 150k.

**Implementation** (`DISCOPT_DUAL_PROOF_PROPAGATION`; Rust `bnb/dual_proof.rs`,
`SpatialTreeConfig::dual_proof_propagation`). It is general: nothing is keyed to cstr.

- **Source of the ray.** On a certified-empty node LP, take the verified Farkas ray the
  simplex returns. Use only its **global** rows: the fixed rows and the global cut block.
  The node-local envelope rows are dropped (SCIP `uselocalrows=false`).
- **Multipliers.** `λ_r = max(0, -σ y_r)` for both signs `σ`.
- **Rigour.** The rhs is rounded up and widened by each coefficient's aggregation error
  times the column's global magnitude. A column with an infinite global bound and
  nonzero error refuses the row.
- **Cleanup** (as `tightenDualproof`). A continuous column whose node bound equals its
  global bound is cancelled, and so are tiny coefficients.
- **Keep rule.** The row must cut the node by `1e-6 (1 + |rhs|)`, have
  nnz <= max(10, 15 % of columns), and not be a duplicate.
- **Fallback.** When the node ray, restricted to the global rows, does not cut the node,
  solve the feasibility LP over the global rows only on the same box and use its ray.
  This is the offline construction of `d2_proofs.py`.
- **Use.** A tree-global pool (LRU eviction at 2,000 rows) is propagated after the fixed
  rows at every node. It is never an LP row.
- **Counters.** `res["dual_proof"]` and `DualProof{Rays,GlobalLps,Learned,Tightenings,Fathoms}`.

**Soundness.**

- Every row is a nonnegative combination of valid rows, whatever the ray is.
- Rust tests (`bnb::dual_proof::tests`):
  - 190 learned rows on 400 random LPs, checked against 11,753 sampled feasible points
    of the global box;
  - outward rhs rounding;
  - refusal at an unbounded error;
  - envelope rows excluded;
  - pool dedupe and LRU.
- Python test `test_2142_dual_proof.py`: OFF is bit-identical to no kwarg; ON learns,
  tightens and lifts cstr's bound, staying below the optimum.

**Design pilot** (seed 0, 20k nodes, run before the entry test and disclosed as such):
the ray restricted to global rows alone gives 1.889 (12 rows); with the fallback it gives
2.788 (52 rows). The fallback was fixed as the design; the pilot switch was removed.

**Entry experiment** (pre-registered; cstr big-M, deterministic, 20k nodes, row-permutation
seeds as in the findings; kill: ON mean < 2.0 or any seed ON <= OFF). `entry_*.log`.

| seed | 0 | 1 | 2 | 3 | mean |
|---|---|---|---|---|---|
| OFF (reproduces the findings' seeds) | 1.3432 | 1.7656 | 1.0210 | 1.6908 | 1.455 |
| **ON** | **2.7875** | **2.8067** | **2.5952** | **2.6824** | **2.718** |
| rows learned / fallback LPs | 52 / 6,975 | 49 / 7,315 | 48 / 6,673 | 44 / 6,721 | |

**Passed.** ON is above the offline 40-proof arm (2.341) and SCIP default (2.393).

**cstr big-M to certification.**

| path | result |
|---|---|
| deterministic, cap 150k | **certified, 29,551 nodes, 80 s**, bound 3.06173, 54 rows |
| default path, `time_limit=300` (GDP parity budget) | **certified, 88 s**; after graduation, with no env set: 84.7 s, 29,551 nodes |
| default path, OFF | time limit at 300 s, bound 1.861 |

**cstr hull: no effect.** At 1,000 nodes there are 20 certified-empty LPs (167
undecided), 1 row learned and 0 tightenings, and the bound stays 0.094. See §113.

**§5 panels** (`panel/`; deterministic, 120 s backstop, `--assert-unfired-identical`,
`--jobs 2`, load 5-14 during the first three).

| panel | checks / violations | fired | outcome where it fired |
|---|---|---|---|
| in-repo corpus, 74, `max_nodes=2000` | 858 / 1 (below) | tanksize | certified both, **519 -> 461 nodes** |
| the violation, tls2 "certification lost" | | **unfired (0 rays)** | at the backstop under load 14 (OFF 103.7 s / ON 120.2 s); at load 1.5 both arms optimal, 143 nodes, identical (`rerun_tls2.log`) |
| §107's 12 extras (11 + nous1) | 150 / 0 | st_e31, nous1 | st_e31 identical bound; **nous1 1.2849 -> 1.2900** @2000 |
| fire screen, 59 non-corpus instances, ON only (`v4_screen.py`) | 59 runs, 0 errors | rows learned on carton7, nvs23, nvs24, st_e31 | rays without a row (tree unchanged) on ex1252a, nvs19, rbrock, st_e03, st_e07 |
| panel over the screen's new ones (carton7, nvs19, nvs23, nvs24) | 43 / 0 | carton7, nvs24 | nvs24 411 -> 409; **carton7 looser at the wall** (below) |
| GDP parity 24 x {big-m, hull}, `max_nodes=5000` | 96 solves, incorrect 0, crossings 0, solved-lost 0 | cstr big-m only | 0.215 -> 1.414 @5000; 19 unfired pairs at the wall, the rest bit-identical |

The remaining checks:

- **nous1 to certification:** 15,233 -> **12,359 nodes**. It takes 3,261 rays and 3,259
  fallback LPs for 21 rows, which make 44,845 tightenings and 16 fathoms.
- **carton7, three repetitions at 120 s:** OFF reaches 1317/753/1013 nodes with bounds
  50/32.5/50; ON reaches 410/430/349 nodes with bounds 26/26/40. Neither arm certifies,
  and ON has an incumbent where OFF has none. At an equal 1,300 nodes (`time_limit=3600`)
  the bound is identical (26.0) and ON's wall is +12 % (one sequential pair). ON's tree on
  this numerically pathological instance (~4.6 numerical node LPs per node) visits costlier
  nodes. Recorded as the known cost.
- **Timing (§9; interleaved, load-gated <= 1.5, 3 reps, all certified):**
  - tanksize 3.31 ± 0.12 -> 3.34 ± 0.06 s;
  - nous1 32.35 ± 0.29 -> 33.85 ± 0.52 s (+4.6 %, the fallback LPs).

**Verdict: graduated** (default ON, `=0` opts out to a bit-identical tree).

- *Cert-clean:* no false bound, no incumbent past an optimum, and no certification lost
  once the load artifact is re-run.
- *Net-positive:*
  - +1 certification at the GDP parity budget: cstr big-M, one of the three big-M
    instances Pyomo solves and discopt did not;
  - −11 % nodes on tanksize at neutral wall;
  - −19 % nodes on nous1 at +4.6 % wall;
  - a tighter node-limited bound on nous1.
- *Cost:* carton7's 120 s bound.
- Unlike §107-§110, it does not cost #1970's reference instances; it improves both.

Where it does not fire, the tree is OFF's bit for bit. That holds on 58 corpus and 24 GDP
pairs checked; the others hit the wall.

**Follow-ups, not built.**

- The fallback LP is solved on every certified-empty node whose own ray fails (~26 % extra
  LPs on nous1, ~36 % on cstr: 10,741 in 29,551 nodes) for a few dozen rows. A cheaper trigger is the obvious lever
  on nous1's +4.6 % wall. Measure it against this section's arms.
- carton7's throughput loss is unexplained beyond "a different, costlier tree".

Data: `docs/dev/data/2142-dual-proof/` (README).

## 113. #2142 Part B: the AffinePow reverse step — killed at the entry check (2026-11-05)

> **Retracted 2026-11-05 (§114):** the SCIP hull reference below is an artifact of
> SCIP's `numerics/infinity` = 1e20. With a perspective binary at 0 the spec needs
> a value of 1e24, so SCIP solved only the all-binaries-at-1 restriction. At
> infinity 1e30, SCIP reports a false optimum (3.1302 > oracle 3.0620). The
> "94/94 empty" record at the end of this section is explained in §114.

**Hypothesis** (`docs/dev/data/2142-scip-expert/findings.md`, "Hull"). SCIP certifies
discopt's captured cstr-hull spec in 1,772 nodes. With SCIP's nonlinear propagation off,
its emulation reproduces discopt's 0.0940 at 10k nodes exactly. The kernel propagates the
20 eps-perspective terms `w = ((1-1e-8) y + 1e-8)^-1` (`EnvTerm::AffinePow`, `p = -1`)
**forward only**. The guess was that the missing reverse step (w-bounds -> `y`) is the gap.

**Kill criterion (pre-registered in `PREREG.md` before any run).** On captured hull node
boxes, the reverse step must close at least 50 % of the kernel-vs-SCIP box gap. The
primary measure is at converged rounds:

- per box and arm, the excess is the summed root-normalised width over SCIP's box;
- a box SCIP proves empty counts every column, unless the arm also empties it.

**Implementation measured.** Flag `DISCOPT_AFFINE_POW_REVERSE` (Rust, read once, default
OFF), committed at `2d7d9c54`:

- on a sign-definite base interval, `t ∈ [w_hi^(-1/q), w_lo^(-1/q)]` (and the `t < 0`
  odd/even cases), with directed roots;
- it declines at the pole;
- a Rust test checks 20,000 sampled feasible points.

| cstr hull, 94 boxes (every 10th of the first 1,000 deterministic nodes) | 15 rounds | 100,000 rounds |
|---|---|---|
| boxes / columns the reverse step tightens (KR vs K) | 0 / 0 | 0 / 0 |
| closure of the gap to SCIP | **0.000** | **0.000** |
| boxes proven empty: kernel / kernel + reverse / SCIP | 0 / 0 / 94 | 0 / 0 / 94 |

**Verdict: killed.** The step has nothing to act on. On all 1,880 (term, box) pairs, any
nontrivial upper bound on a perspective `w` came from the forward step on the same `y`,
and `1/w_hi` never exceeds the base's lower bound (`b5_probe.log`). Nothing else in the
spec bounds `w` from above. The flag, the implementation and the Rust test were removed
in the commit after `8b552939` (§5, *Retired*); they never reached `main`.

**Recorded, unexplained.**

- SCIP 6.3 root propagation (`2142-propagation/scip_prop.py`) calls all 94 captured
  boxes empty. It does so with its nonlinear (93/94), linear or pseudo-objective
  propagator switched off.
- It also calls the first 10 boxes empty with **no cutoff at all**, while the global box
  stays open (`b6_scip_sanity.log`).
- So either the hull tree spends its first 1,000 nodes on regions with no point
  feasible for the exact lifted system, which the kernel cannot prove empty, or the
  instrument has an artifact on this spec. Settle that before any further hull-propagation
  work.
- Dual-proof learning (§112) does not reach hull: 20 certified-empty node LPs in 1,000
  nodes, 1 row learned, 0 tightenings, bound unchanged at 0.094 (`2142-dual-proof/hull_on_1k.log`).

**Do not build:** a reverse step for the AffinePow perspective terms as a cstr-hull fix.
Data: `docs/dev/data/2142-affinepow-reverse/`.

## 114. #2142: the 94 "SCIP-empty" cstr-hull boxes — SCIP's 1e20 infinity, a real kernel rounding gap, and a fix killed at entry (2026-11-05)

**Question (§113, recorded unexplained).** SCIP 6.3's root propagation called all 94 captured
cstr-hull node boxes empty, ten of them with no cutoff, while the global box stayed open. Are the
boxes truly empty, or is this an artifact of the SCIP instrument? Data:
`docs/dev/data/2142-hull-empty/` (README). Every script verifies points with an evaluator of the
spec that does not use SCIP (`specio.py`).

**Verdict: both, for different reasons.**

1. **SCIP's verdict was an instrument artifact.** SCIP's default `numerics/infinity` is 1e20. The
   instruments also passed every spec bound >= 1e19 as infinite. When a perspective binary is 0,
   its eps-perspective is `w = 1e8`, and the spec's lifted product of three such terms is
   `1e8^3 = 1e24` (col 313; global bound 1.0000000000000012e24). SCIP cannot represent that
   value, so it calls every configuration with a perspective binary at 0 infeasible:
   - With binary 8 fixed to 0, SCIP returns "infeasible" in presolve at 1e20 (`c5`). At
     infinity 1e30 it returns a point that passes the independent check (residual 8.5e-7,
     objective 3.1336).
   - Minimal empty set: one column, col 318 = w316·w317 in [~1e16, 1e16] (`c4`).
   - The emptiness is not a thin-box effect. Widening every box by up to 1e-4 leaves 94/94 empty
     (`c3`).
   - Boxes 0 and 2 contain points that pass the independent check (`c6`), yet §113's
     instrument called both empty.
2. **91 of the 94 boxes are nevertheless truly empty**, for an exact and checkable reason
   unrelated to SCIP (`c10`). The method:
   - round the binaries to the box's integral range;
   - forward-evaluate every lifted column whose operands are fixed;
   - compare the result with the box.

   In 91/94 boxes a forced value lies outside the box. For example, in box 4 binary 6 = 0 forces
   `w296 = 1e8`, but the box has `w296 ∈ [9.517e7, 9.585e7]`.

   The other three boxes: box 2 has a verified witness, and boxes 0 and 1 have free binaries
   (box 0 has c6's witness).

   SCIP at infinity 1e30 also calls exactly 91 empty. That agreement is consistent but not
   independent.
3. **Why discopt misses them: a rounding boundary case in the kernel.** In step 5 of
   `propagate_spec_fixpoint`, the integer-rounding test is `floor(hi + 1e-6) < hi - EPS`, with
   `EPS = 1e-9`. `cap_hi(.., 0)` pads a tightened upper bound of 0 to exactly
   `EPS·(1 + 0) = 1e-9`. The test therefore compares `0 < 1e-9 - 1e-9`, which is false, so the
   binary stays at `[0, 1e-9]`. Across the 94 boxes, 560 integer columns have a non-integral
   bound.

   The perspective `1/((1-1e-8) y + 1e-8)` turns that 1e-9 into `w ∈ [9.09e7, 1e8]`, a 10 %
   range instead of the point 1e8. The tree then branches on it.

   With the integer bounds rounded before the call, the unchanged kernel propagation empties
   **91/94** (`c11`).

**Retraction (§11).** The following statements are retracted:

- `2142-scip-expert/findings.md` ("SCIP on the HULL spec", "Hull" table);
- §113 ("SCIP certifies discopt's captured cstr-hull spec in 1,772 nodes"; "SCIP with its
  nonlinear propagation off reproduces discopt's 0.0940");
- §112 ("See §113").

They no longer hold as comparisons. At infinity 1e20, SCIP's 1,772-node "certification"
certified a **restricted** problem in which every perspective binary is 1. The true optimum lies
in that restriction (x* has all four perspective binaries = 1, `c1`), so the objective matched
by coincidence. At 1e30, SCIP default reports **"optimal 3.1302" after 0 nodes**. That is wrong:
the oracle is 3.0620073, and `c1`'s x* passes the independent check with residual 8.9e-7
(`c7_default_big1e29.log`). At 1e30 the emulation reaches dual **0.0** at 10k nodes, with SCIP's
nonlinear propagation on or off (`c7_emu10k_*`). **There is no valid SCIP reference on this
hull spec.** One SCIP setting excludes half the problem, and the other returns a false optimum.

**Fix tried: `DISCOPT_INT_ROUND_EXACT`** (Rust, read once, default OFF). Step 5 snaps an integer
bound on any strict improvement. Rounding to the integral range is exact. Rust tests:

- the rule itself;
- 200,000 sampled intervals, none of whose integer points was cut.

Counter: `IntRoundExactSnaps`. Registered in both §5 panels.

**Entry (pre-registered in `PREREG.md` before any run):**

| check | kill | OFF | ON |
|---|---|---|---|
| E1: the 94 boxes, 15 rounds, no cutoff, no pre-rounding | ON < 85 empty | 0/94 | **91/94** (passed) |
| E2: cstr hull, deterministic, 10k nodes | ON bound < 1.0 | 0.0940000 (479 undecided, 1022 s) | **0.0940000** (3,539 undecided, 839 s) |

**Killed at E2.** The flag fires: 77 snaps in 1,000 nodes, and the tree differs. The bound does
not move, because these boxes are not what pins it. At 1,000 nodes (`d1_pin_f{0,1}.log`, run
concurrently, so node counts only):

- **every node's LP bound is <= 0.0941**:
  - OFF: 752 of 753 LP-optimal nodes, plus all 167 numerical and all 20 infeasible nodes;
  - ON: 647 of 670 LP-optimal nodes, plus all 248 numerical nodes and the 1 infeasible node;
- OFF has 6,089 `LpVerdictNumerical` against 2,827 optimal LP verdicts, and 21,836 Farkas rays
  rejected on margin.

The hull relaxation of this spec is near-uninformative on every box the tree reaches. Its
eps-perspective products carry `w` up to 1e8 and lifted columns up to 1e24 (global bounds up to
1e27, above the LP's 1e20 sentinel). Refuting the empty boxes earlier only moves the tree onto
other boxes with the same LP floor.

**Retired** in the commit after the E2 data (§5): the flag, `snap_integer_bounds`, the counter
and the Rust tests. Kept: the panel entries, marked retired, and all scripts and logs. No §5
panel was run; none is owed after a pre-registered entry kill.

**What this implies for the hull gap.**

- The question §113 left open is settled. Neither a missing propagation step nor a SCIP-only
  deduction is the lever: corrected, SCIP is no better (0.0 at 10k) or is wrong.
- The gap is the formulation. The eps-perspective `1/yhat` enters every product of the rate law
  (#2142 Problem A).
- Direction 2 of the issue is the measured next step. Replace the eps-approximation by the exact
  perspective / conic hull of the rate law, which takes `1/yhat` out of the products.
- The integer-rounding boundary case is real. It is recorded here; nothing ships for it, because
  its one measured consumer showed no gain.
- **Do not build:** more kernel propagation for cstr hull, or any comparison against SCIP on this
  spec without a representable-magnitude check (`c5`).

**#2142 status.** Big-M certifies (§112). Hull does not, and nothing in §113 or §114 changes that.
The issue's "done means" (both formulations certify) is unmet, so the issue stays open on hull's
Problem A.

## 115. #2142: the division-free hull (`DISCOPT_HULL_EXACT_PERSPECTIVE`) — built, bound-neutral to its prototype, cert-clean, not net-positive, kept OFF (2026-11-05)

**What was built.** `_relax/gdp_reformulate.py` `_homogenized_hull_row` (with
`_polynomial_monomials`), gated by `SolverTuning.hull_exact_perspective`
(`DISCOPT_HULL_EXACT_PERSPECTIVE`, default OFF). Under `gdp_method="hull"`, a disjunct row
that is a polynomial and that `classify_constraint` does not prove convex is emitted as

    sum_m c_m prod_{i in m} v_i * y^(d-|m|)  <sense>  rhs * y^d     (d >= 1)

instead of the eps-perspective. A polynomial here means `+ - *`, `neg`, `Σ`, or an integer
`**` <= 8, with no Parameter. The emitted row has no division, no eps and no aux column. It is
exact at `y ∈ {0,1}` (proof: `2142-exact-hull/proposal.md` §3), and an off disjunct's rows are
exactly `0.0`. Convex rows keep the eps-perspective or cone, and so do non-polynomial rows.
`_HULL_EXACT_STATS` counts rows homogenized, left convex, and declined. Tests:
`python/tests/test_2142_exact_hull.py`:

- flag OFF: sha256 fingerprints taken on the parent commit, byte-identical;
- monomial unit test;
- routing of each row class;
- fixed-selector exactness, including off-disjunct rows exactly 0;
- the differential battery on three new bilinear/cubic shapes;
- certified optima equal to big-M under 4 objectives;
- cstr (slow): spec max |bound| <= 1e4, and the 2,000-node bound equal to the prototype's.

**Bound-neutral against the prototype** (`arm.py flag` against `arm.py homog`, cstr,
deterministic, `PYTHONHASHSEED=0`):

| run | prototype `homog` | shipped flag |
|---|---|---|
| 2,000 nodes | 0.38595045554133645 | **0.38595045554133645** (also under `PYTHONHASHSEED=1`) |
| 10,000 nodes | 1.6107840610272945 | **1.6107840610272945** |
| `LpVerdictNumerical` @10k | 1,122 | 1,122 |
| spec max \|bound\| | 1e3 | 1e3 |

The kernel records, node-status histograms and counters are identical line for line. The
convexity gate changes nothing on cstr, because none of its 5 rows is proven convex.

**§5 panel** (data `docs/dev/data/2142-exact-hull/panel/`). Load was 5-10 on 4 cores: a
concurrent agent's SCIP and arm runs were on the machine. The deterministic node-limited cells
do not depend on that load; the wall-limited ones are compared only as reported.

- **Corpus** (`issue2115_graduation_panel.py --deterministic --max-nodes 2000 --time-limit 120
  --assert-unfired-identical`, 74 instances). A `.nl` instance carries no disjunction, so the
  flag cannot run there:
  - 861 checks, **0 violations**;
  - 60 instances bit-identical; 14 at the wall backstop;
  - certified 59 -> 59;
  - the one bound difference (4stufen, tighter) is at the backstop.

  Verdict: INCONCLUSIVE (never fired), by construction.
- **GDP parity** (`issue1917_gdp_flag_panel.py`, hull). Fire phase:
  - fires on 6 of 22 lowerable instances. Homogenized rows per instance: cstr 5, gdp_col 126,
    hda 49 (1 convex kept), methanol 18, syngas 21, ex_633 4;
  - identical on 16;
  - 2 lowering errors, in both arms (kaibel, mod_hens: no ipopt).

  The fired 6 were solved deterministic, 5,000 nodes / 120 s, 1 rep:

| instance | OFF | ON |
|---|---|---|
| cstr | bound 0.0940, 496 nodes | **0.6641**, 4,130 nodes |
| gdp_col | no incumbent, bound 1000.0 | **incumbent 22959.8**, bound **8736.8** (3 nodes) |
| pyomo.ex_633_trespalacios | optimal, 75 nodes, 22.6 s | optimal, **47 nodes, 11.4 s** |
| hda | root bound **121140.98** | 118678.93 (looser, 3 nodes each) |
| methanol | -4699.665 | -4699.665 |
| syngas | 4347.803 | 4347.803 |

**Cert-clean: passes.** The ON arm has 0 incorrect, 0 bound crossings and 0 solved lost.
Every incumbent is verified in the Pyomo model (max relative violation <= 2.8e-14).

**Net-positive: fails.**

- 3 instances gain, 1 loses and 2 are neutral. No certification is gained. SGM wall goes
  93.2 -> 86.2 s.
- The loss is hda's root bound. It is deterministic, and it is exactly the pair (118678.9 vs
  121141.0) that killed the retired `DISCOPT_HULL_LIFTED_PERSPECTIVE` (audit). Both
  division-free forms lose the same amount there.
- The cause is the one the proposal predicted in §3.4. The homogenized row is relaxed by
  McCormick on the copies' *global* boxes. On hda's rows that is weaker than the
  eps-perspective, which these rows tolerate.

**cstr at the parity budget** (default path, `time_limit=300`, flag ON, load 5-9): 11,854
nodes, bound **0.939**, incumbent 3.0620146, **not certified**. Hull OFF reaches 0.094 at
120 s. The prototype at load 3 reached 30,246 nodes and 1.58 (`proposal.md` §5). The
difference in node count is the machine load, not the code: the two are bit-identical at
equal nodes. SCIP certifies the same lowered model in 7,470 nodes (`proposal.md` §0a).

**Decision.** Not graduated, because §5 requires both bars. The flag is **kept as a documented
opt-out**, default OFF, not retired. It is the only hull lowering of cstr with bounded
magnitudes (1e3 against 1e27), and the formulation that SCIP certifies. That makes it the base
the next hull lever builds on. What would graduate it: a perspective-aware kernel envelope of
the homogenized products (on the box of `t = v/y`, `proposal.md` §3.5) that removes the hda
loss, followed by a re-run of this panel. Audit row: `docs/dev/flag-retirement-audit.md`.

**#2142 status.** Unchanged in kind. Big-M certifies (§112). Hull ON is far better than hull
OFF on cstr (bound 0.094 -> 0.94 at 300 s under load), but it does not certify. Per §0a, the
remaining gap is in discopt's tree on this model, not in the formulation.

**Verification run.**

- `pytest -m smoke python/tests`: 4,578 passed, 17 skipped.
- `pytest -m slow python/tests/test_adversarial_recent_fixes.py`: 19 passed.
- `test_2142_exact_hull.py`: 33 fast tests and 2 slow tests passed (the cstr fixture takes 55 s).
- `mypy python/discopt/`: clean. `ruff check python/`: clean.
- `ruff format --check`: clean except a pre-existing `skills/.../SKILL.md` that this branch did
  not touch.
- With the flag forced ON, the hull and nesting suites pass, except for 3 tests that assert the
  eps-perspective shape (`/` in the row). The soundness batteries on those same shapes pass.

## 116. #2142: discopt certifies cstr on SCIP's presolved hull model; the homogenized hull graduates; hda's "loss" was a tighter bound (2026-11-05)

### 116.1 Entry: discopt's tree on SCIP's presolved model — passes

Data: `docs/dev/data/2142-scip-presolved/` (`PREREG.md`, `findings.md`).

SCIP's transformed problem of the homog-hull kernel spec has 110 vars and 174 conss
(`presolved_homog.cip`). `translate.py` translates it back into a kernel spec over the same
column indices. Eliminated columns are recovered by SCIP's affine maps. The translation is
checked against two fidelity gates:

- SCIP solves the translation to the oracle (9,367 nodes);
- both directions of the point maps verify to within SCIP's feastol. The PREREG gate was
  1e-6 and is amended to 1e-5, because SCIP's own optimum of the original has residual
  9.7e-7.

`arm_pre.py` swaps the translation into a real cstr hull solve through a spy. It expands
every point back and verifies the incumbent on the original spec. Deterministic results:

| arm | 10k nodes | 20k node cap |
|---|---|---|
| base (control) | 1.6107840610272945 (bit-identical to §115) | 2.1886 (§115) |
| **SCIP-presolved model** | **2.8834** | **certified, 12,931 nodes, 43 s kernel** |
| + all original rows mapped back | | certified, 18,943 |
| + discopt's own root-FBBT box | | certified, 12,087 |

The pre-registered kill was a 20k bound <= 2.7875 with no certificate in 300 s. It **does not
fire**. The gap to SCIP is in the model handed to the kernel, not in discopt's tree.

**Retraction (§11).** This partly retracts §0a of `2142-exact-hull/proposal.md` and the
§115 status line, both of which said "the gap is in discopt's tree".

What carries the effect:

- **Not** the deleted rows, and **not** SCIP's bound tightening; the two ablations above
  show it.
- It **is** the column eliminations beyond the 106 doubleton identities that `arm_aggr`
  emulated (2.43 @20k):
  - products with a fixed factor are linearised;
  - non-identity aggregations into term and BLF outputs;
  - 8 multi-aggregations;
  - negated binaries;
  - a product with two definitions is merged.

SCIP ablations on the original spec: `cons_linear` presolve off takes 60,371 nodes (against
7,470); varbound presolve off 12,617; probing presolve off 11,274.

Scope decision (owner, via coordinator): the presolve is **not** built on #2142. The design
for it is `2142-scip-presolved/followup_issue.md` (drafted, not filed).

### 116.2 hda MAXIMIZES: §115's net-positive verdict is retracted

§115 kept `DISCOPT_HULL_EXACT_PERSPECTIVE` OFF for one reason: hda's root bound went from
121140.98 to 118678.93 and was recorded as "looser". hda's objective sense is `maximize`. Its
dual bound is an upper bound, so **118678.93 is 2.0 % tighter**.

The pure McCormick LP of each lowering at the declared box, with no tree, reproduces the
pair exactly (`docs/dev/data/2142-hda-root/lp.py`). The 37 degree-2 rows carry the change.

**Retracted (§11):**

- §115's "not net-positive" and its "what would graduate it" (a perspective-aware envelope
  to remove the hda loss): there was no loss.
- The same misreading is in the retirement record of `DISCOPT_HULL_LIFTED_PERSPECTIVE`
  (audit), whose "hda loss" is the identical pair. That flag stays retired (its code is
  gone), but its record is corrected here: on hda it tightened the bound. Re-opening it
  would need its own entry experiment.

Tried and not shipped (`2142-hda-root/README.md`):

- **Keep the eps row alongside the homogenized row.** On cstr this brings the 1e27
  magnitudes back: 7 nodes in 120 s, bound 0.
- **Linear perspective-McCormick rows.**
  - hda: tighter again, 117453.
  - gdp_col: neutral.
  - cstr: worse at 5,000 deterministic nodes, 0.455 against 0.728.

**Defect fixed on the way.** `_relax/convexity/patterns.py`'s declared-box memo kept the
model size from before the hull lowering appended variables, because the homogenized row
calls `classify_constraint` mid-lowering. hda's whole-model classification then raised
`IndexError` and the solver marked the model convexity-unknown. The memo is now invalidated
when the variable count changes. Regression test:
`test_patterns_declared_box_cache.py::test_cache_invalidated_when_the_model_grows`.
hda's bound is unchanged by the fix.

### 116.3 §5 panel re-run and graduation

Data: `docs/dev/data/2142-exact-hull/panel2/`; arm OFF is `=0`, arm ON is `=1`; load 2-3 on
4 cores.

**GDP parity, hull** (`issue1917_gdp_flag_panel.py`, deterministic, 5,000 nodes / 120 s,
1 rep):

- Fire phase: fires on 6 of 22 lowerable instances. kaibel and mod_hens fail to lower in both
  arms (no ipopt).
- **Cert-clean:**
  - 0 incorrect, 0 bound crossings, 0 solved lost;
  - every incumbent verified in Pyomo (max relative violation 2.8e-14).

| instance | sense | OFF | ON |
|---|---|---|---|
| cstr | min | 0.0940, 591 nodes | **0.7226**, 4,568 nodes |
| gdp_col | min | no incumbent, bound 1000.0 | **incumbent 22959.8**, bound **8736.8** |
| hda | **max** | UB 121140.98 | **UB 118678.93** |
| pyomo.ex_633_trespalacios | min | optimal, 75 nodes, 21.9 s | optimal, **47 nodes, 10.8 s** |
| methanol | min | -4699.665321805 | -4699.665321838 (neutral) |
| syngas | min | 4347.8025834920 | 4347.8025834920 (neutral) |

**Net-positive:** 4 gains, 0 losses. SGM wall goes from 92.88 to 85.81 s.

Big-M is unaffected by construction: the flag acts only inside the hull lowering. cstr big-M
is re-checked below.

**Corpus** (`issue2115_graduation_panel.py --deterministic --max-nodes 2000 --time-limit 120
--assert-unfired-identical`, 74 instances): no `.nl` instance reaches a hull lowering. 813 checks, **0 violations**; 60 bit-identical OFF vs ON, 14 at the wall backstop; certified 59 -> 59; no bound tighter or looser. Verdict INCONCLUSIVE (never fired), by construction, as in §115. The same run checks the convexity-memo fix: this run's OFF arm against §115's OFF arm (before the fix) is bit-identical (status, objective, bound, nodes, `gap_certified`) on all 59 instances where neither hit the backstop (`panel2/off_vs_section115.py`).

**Decision: graduated, default ON.** `=0` restores the eps-perspective lowering byte for byte;
`test_2142_exact_hull.py::test_flag_off_is_byte_identical_to_before` checks this against the
pre-flag fingerprints.

Tests that assert the eps-perspective shape are pinned to `=0`:

- `test_1917_hull_plain_equality.py::test_nonlinear_equalities_keep_the_perspective`
- `test_1917_hull_plain_equality.py::test_retired_flag_is_inert`
- `test_2142_hull_lifted_perspective_retired.py::test_rows_keep_the_eps_perspective`

`test_cstr_hull_reaches_the_native_kernel` (slow) now pins the default route:

- the spec is accepted;
- it has no `AffinePow` terms;
- every finite global bound is <= 1e4.

`test_cstr_eps_hull_reaches_the_native_kernel` keeps the `=0` route (20 `AffinePow` terms).
The audit row is updated, and the live-gate count goes from 49 to 48.

### 116.4 cstr at the gdp_parity budget, default path (no `DISCOPT_*` env), 300 s

Data: `docs/dev/data/2142-exact-hull/final/`.

| method | status | incumbent | bound | nodes | wall |
|---|---|---|---|---|---|
| big-m | **optimal** | 3.0620146 | 3.0617346 | 29,551 | 89.6 s |
| hull | time_limit | 3.1301981 | 1.6671 | 33,735 | 300 s |

Hull reaches the native kernel with bounded magnitudes: the spec max is 1e3, against 1e27
for the eps-perspective. It does not certify. Full hull certification moves to the follow-up
(`2142-scip-presolved/followup_issue.md`).

**#2142 status against the owner's revised target:**

- big-M certifies cstr on default: done.
- hull reaches the native kernel with bounded magnitudes on the default path: done.

**Verification run:**

- `pytest -m smoke python/tests`: 4,578 passed, 17 skipped.
- `pytest -m slow` on `test_adversarial_recent_fixes.py`, `test_2142_exact_hull.py` and
  `test_1917_hull_plain_equality.py`: 23 passed.
- The non-slow hull / GDP / nesting / convexity / patterns suites: 2,229 passed and 1 failed.
  The failure is `test_ipopt_backend_active_constraint_gradient`, a `ModuleNotFoundError:
  cyipopt` in this environment, unrelated.
- `test_1345_flag_retirement_audit.py`: 11 passed.
- `mypy python/discopt/`: clean. `ruff check python/`: clean.
- No Rust was touched.

## 117. #2143 stage 2: root heuristic budget hygiene; the in-root LOA proposer is falsified at 120 s (2026-11-04)

**Context.** GDPlib `syngas` under `gdp_method="hull"` ends its 120 s with no incumbent.
The #2143 diagnosis showed the `DISCOPT_SUBNLP_REDUCED` sub-NLP is not the gap: no root
heuristic proposes a feasible disjunct configuration, and much of the budget goes to
heuristics re-solving fixings already shown to fail. Probes and data for this section:
`scratchpad/stage2/` of the session (`probe_memo_kill.py`, `probe_pump_kill.py`,
`probe_tierb_entry.py`, `probe_loa_entry.py`, `e2e.py`). All runs: one probe at a time,
`OMP_NUM_THREADS=1`, on a 4-core box shared with another session's panel (load1 1.5-2.9
for the probes, 3.6-8.7 for the end-to-end pairs).

**What shipped, default OFF** (rows in `flag-retirement-audit.md`):

- `DISCOPT_HEUR_FIXING_SCREEN`. ILS keeps a per-call memo of failed fixings. A fixing
  refuted by a box proof is skipped from any start. A bit-identical start that failed
  on any status except `TIME_LIMIT` is skipped too. The budget is charged as if the
  solve ran. The pump also screens each round with `subnlp`'s two refutations before
  its NLP and repair.
  - Kill experiments, legacy arm: 976 ILS sub-NLPs, of which 357 are refuted repeats
    and 43 identical-start repeats. **None** of them later succeeded. Pump: 46
    candidates, 9 screened, **0** of the screened verified.
  - Converged failures are memoized by the whole start, not by the integers alone. A
    local NLP's failure depends on its start, so an integer-keyed memo would skip
    starts it has no evidence about. The sweep saw only 2 repeats of that kind
    (`ex1225`, same integers after a converged failure, different start), and neither
    succeeded. That is too few to justify the wider key.
  - Effect on `syngas` LOA: ILS 5.3 s -> 0.56 s, with 23 of 24 poses skipped. LOA
    certifies 4669.0235 in 46.6 s ON vs 83.1 s OFF. The LOA trajectory changed, 2
    vs 3 iterations.
  - Effect on `syngas` hull: the root pump took 0.25 s instead of 29.1 s.
- `DISCOPT_ROOT_WARMSTART_FIRST`. The root warm-start `subnlp` is posed before the
  other root heuristics. On `syngas` hull warm-started from the big-M optimum, the
  incumbent 4669.0235 appeared at 50.1 s. The diagnosis had no incumbent at 120 s.
  The run ends `feasible`: bound 4347.80 after 3 nodes.

**End-to-end** (`gdp_baseline.py --worker` scored by `gdp_baseline.score`, all three
#2143 flags ON vs all OFF, interleaved, 2 reps, 120 s):

| instance | arm | rep 0 | rep 1 |
|---|---|---|---|
| `syngas` hull | OFF | no incumbent, bound 4347.80, 3 nodes, 120.1 s | same, 120.2 s |
| `syngas` hull | ON | no incumbent, bound 4347.80, 3 nodes, 121.7 s | same, **144.8 s** |
| `ex_633_trespalacios` hull | OFF | optimal 4.4603676, 75 nodes, 33.3 s | 75 nodes, 33.1 s |
| `ex_633_trespalacios` hull | ON | optimal 4.4603676, 75 nodes, 29.6 s | 75 nodes, 28.3 s |
| `modprodnet` hull | OFF | feasible 3592.924, bound 3594.53858, 57 nodes | 77 nodes |
| `modprodnet` hull | ON | feasible 3592.924, bound 3594.53858, 57 nodes | 69 nodes |

- Every incumbent passed the worker's Pyomo re-check: max relative violation 0.0 /
  2.1e-25.
- **No cell gained or lost an incumbent or a certificate.**
- The 144.8 s is the overrun below, not solver math.

**Falsified: Tier B, an LOA configuration proposer as a root heuristic.** Entry
experiment (probe-level prototype, no product code): when the root configuration wave
returns nothing, run `gdp.algorithms.loa.LOA` on the source GDP for the rest of the
budget. Its first verified point would be mapped to the lowered model
(`complete_initial_point`) and posed through `subnlp`.

- Standalone LOA, with the memo, needs ~44 s to its first feasible subproblem:
  - convexity pass 9.5 s;
  - seed cuts 4.3 s;
  - iterations 16.7 s and 13.2 s.
- Inside the hull solve the wave ends at 61.7 / 62.5 s (2 reps). LOA then gets 55.3 /
  54.5 s. Both reps reached iteration 3, the optimal configuration (master bound
  4668.809), at 117.0 s, but its subproblem did not finish.
- **No incumbent in either rep.**
- The in-root LOA runs a smaller default subproblem cap (0.1 x 55 s against 12 s
  standalone) and takes 3 iterations, against 2 standalone.

Per the entry discipline Tier B was not built. What stands in its way is the time the
hull root spends before any heuristic runs. That makes A3 below the prerequisite, not
an alternative.

**Leads, not results:**

- **A3**: the root presolve cap. 30 s of `syngas` hull's 120 s goes to
  `run_root_presolve` before the root LP, which bounds 4347.80 in every presolve
  variant. This is bound-changing, so it needs its own §5 panel. It is also what would
  give an in-root LOA proposer room (~83 s instead of ~55 s).
- **Pump repair overrun.** `_repair_to_feasible`'s pounce QP is checked against the
  deadline only between QPs. On `syngas` hull with the flags ON, the
  NLP-relaxation-seeded second pump gets the time the first pump no longer wastes.
  Its single repair then ran 19-21 s from ~5 s before the deadline: the solve ended
  at 128-145 s of 120. This is pre-existing (the stage was simply not reached before)
  and wants a cost-aware entry gate for the repair.

## 118. #2143 stage 3: deadline adherence, the root presolve stop, the in-root LOA proposer (2026-11-04)

Probes and data: `scratchpad/stage3/` of the session. Box: 4 cores, nothing else of
ours running unless stated; load is recorded beside every timing.

### 118.1 A root heuristic's sub-solve stops at the solve's deadline (default ON)

**Reproduced first.** GDPlib `syngas`, `gdp_method="hull"`, 120 s, the three stage-2
flags ON, every heuristic, NLP and QP entry point wrapped and timed
(`probe_overrun.py`, load 0.2-0.8). Four runs ended at **127.0, 124.1, 160.1 and
123.6 s**. Two different sub-solves outlived the deadline:

- **A POUNCE NLP that ignores its own `max_wall_time`.** The pump's seed multistart
  ran one start from 86.0 s with `max_wall_time=30` that returned `OPTIMAL` at 159.8 s:
  1,984 iterations, 21,587 of its callbacks after its cap. A pump fix-and-solve capped
  at 3.0 s ran 7.95 s (116.0 -> 123.9 s, status 2) and 9.6 s in another run. Callback
  gaps were at most 0.14 s, so this is not one expensive iteration. POUNCE keeps
  iterating past the cap.
- **One QP of the pump's repair.** It ran from 105.95 s to 123.48 s. pounce 0.15.0's
  `project_to_feasible` takes no time limit and calls back into Python only between
  QPs, so `_DeadlineCallbacks` could not stop it. The stage-2 write-up (§117) had
  attributed the overrun to this QP. That is confirmed for that run shape. Offline,
  an earlier pump's repair on the same model took 10 QPs of 1.1-1.9 s each
  (`probe_repair_qp.py`, 12.4 s in all), so the cost of one QP varies by an order of
  magnitude with the rounding.

**Fix.**

- `solvers/_nlp_hard_stop.py`: every public primal heuristic in `primal_heuristics.py`
  (and the pump's seed multistart in `solver.py`) arms a hard stop at the live
  solve's ROLE-1 deadline (`solver_tuning.ROLE1_DEADLINE`).
  - `nlp_pounce.solve_nlp` and `nlp_ipopt.solve_nlp` then hand the solver an
    `intermediate` hook. It returns `False` once that deadline passes, which ends the
    solve with `User_Requested_Stop`, reported as `TIME_LIMIT`.
  - A solve due after the deadline is not started.
  - Only the user's `time_limit` is used, never a stage's or a heuristic's own earlier
    deadline. So the stop truncates only work past the solve's deadline.
  - Node NLPs are never armed.
- `_project_to_feasible_until`: pounce's projection loop, step for step, with
  `time_limit = deadline - now` on each QP. While the deadline does not bind its point
  is bit-identical to pounce's (`test_2143_deadline_adherence`, 4 starts). Without a
  deadline the repair still calls pounce.

**After** (same probe and flags, load 0.06-0.72): **120.16 s**. The repair QP
started at 118.73 s and stopped at 120.13 s, and the post-deadline ILS solve was not
started.

**Bound-neutral regime.** Code-version A/B (`ab_code_panel.py`): HEAD exported
(no `_nlp_hard_stop`, asserted absent) against the worktree (asserted present). It
covers the 76 in-repo `.nl` plus `ex_633`, `eight_process`, `nonconvex_hen`,
`clay0203`, `small_batch` hull and `eight_process` big-M, at 60 s with jobs=2, load
2.0-3.6.

- 80 pairs, 62 where neither arm's deadline bound (optimal/infeasible in under 45 s):
  **60 exactly equal** in node count and objective. Every GDP cell is identical
  (ex_633 75 nodes, eight_process 59 / 27, nonconvex_hen 13, clay0203 111,
  small_batch 3).
- The two others are `cvxnonsep_nsig30` / `psig30`, with identical objectives and
  node counts 4368 / 4157 and 3640 / 3894. A rerun of both arms twice each, at jobs=1
  and load about 2.1, gave:
  - base `nsig30` 4198 and 4401, new 4386 and 4190;
  - base `psig30` 4102 and 4102, new 4288 and 4330.

  Base against itself already spans 3640-4102 and 4198-4401. The spread is run-to-run
  noise, not the change.
- The one status change is `ex8_5_3`: optimal at 57.6 s (base) against feasible at
  60.1 s (new), a cell where the deadline binds.

Kept residuals: an in-flight factorization or IPM iteration is not interrupted
(pounce: "expiry can overshoot by one such operation").

**Not changed here, and why.** Two budget defects do not outlive the deadline, but
they spend most of `syngas` hull's root:

- `_solve_root_node_multistart` replaces the caller's per-start cap with the whole
  time left for every start after the first. Its comment says "shrink". The pump
  seed's `min(3.0, ...)` thus became 30 s, and two starts took 24 + 22 s.
- POUNCE overruns `max_wall_time` well before the deadline.

Honouring either changes which incumbents are found where the deadline does not
bind, so it is §5 bound-changing work. It is not part of a deadline fix, and is
recorded as a lead.

### 118.2 The root presolve stops at its marginal fixed point (`DISCOPT_PRESOLVE_MARGINAL_STOP`, RETIRED)

> **Retired 2026-11-04 in #2155, before merge.** Its §5 panels were cert-clean but met its pre-registered kill criterion (not net-positive in wall: gdp_parity SGM 35.33 -> 35.57 s, corpus certified 114 -> 113). The flag and its Rust implementation were deleted; the measurements below stand as the record. §118.3's all-flags-ON run included this flag and has not been repeated without it.

**What the 30 s on `syngas` hull bought.** Per pass and per sweep
(`probe_presolve_passes.py`, `probe_presolve_sweeps.py`), the run hit `TimeBudget`
after 4 sweeps:

- `probing` cost 6.9, 7.3, 7.6 and 0.5 s (cut off) per sweep and tightened 195, 355,
  45 and 16 bounds.
- `implied_bounds` tightened 436, 70, 118 and 21 at 2 ms per sweep.
- `eliminate` + `factorable_elim` cost 1.3-2.4 s per sweep and found **nothing** on
  any sweep.
- Measured by magnitude, the later sweeps' changes are real: 375, 132, 29 and 45
  blocks shrank, nearly all by more than 10 % of their width.
- **Without probing**, one cycle never settles. 15-18 blocks shrink by 3.4 % per
  sweep, sweep after sweep, so legacy runs all 16 sweeps to `IterationCap` (25.7 s).
  The same shape shows on `bchoco06/07/08` and `beuster` (`IterationCap` in
  0.4-3.0 s).

The decisive fact is in `solver.py`, not in the orchestrator.
`propagate_bounds_to_model` adopts the presolve box only under
`DISCOPT_PRESOLVE_BOUND_PROPAGATION`, which is default OFF. By default the solve
keeps only the returned repr, that is the rewrites. That explains why the root LP
bound was 4347.80 under every presolve variant the diagnosis tried.

**Rule.**

- Probing (the one *exhaustive* pass) runs in sweep 0 only.
- A later sweep counts as progress only if it moved something the solve keeps:
  - by default, a rewrite or a newly fixed block, because a fixing can feed a
    rewrite in the next sweep;
  - with the box adopted, also a 5 % width shrink or a newly finite side.
- Nothing in it is keyed to an instance. It is "do not pay for work whose product
  is discarded", plus a cost rule for the one pass that redoes all its work every
  sweep.

**Entry experiment** (`probe_presolve_rules.py`: `run_root_presolve` alone,
solver.py's kwargs, 30 s budget, one process; the returned repr fingerprinted by
shape, declared bounds and per-row rhs/sense/expression id):

| arm | instances | model identical to legacy | total wall | `syngas` hull | others moved |
|---|---|---|---|---|---|
| legacy | 81 | -- | 54.2 s | 30.0 s `TimeBudget` | |
| `rel=inf` (no probing rule) | 81 | 81/81 | 32.4 s | 20.5 s | |
| `rel=inf` + probing once (**the flag, default path**) | 81 | **81/81** | **21.1 s** | **11.3 s** | hda 8.6 -> 4.1, beuster 2.6 -> 0.26, 4stufen 1.2 -> 0.12 |
| `rel=0.05` (box adopted) | 88 | 88/88 | 138.0 of 151.5 s | 30.0 s | |
| `rel=0.05` + probing once (**the flag, box adopted**) | 88 | **88/88** | **81.7 of 151.5 s** | 22.0 s | gdp_col hull 30.0 -> 15.1, syngas big-M 28.0 -> 2.1, methanol hull 6.9 -> 3.1 |

The box was looser than legacy's on 13 (default-path rule) and 18 (5 % rule)
instances. The default path never adopts that box.

On the default path, then, the flag changes no model the search sees. What it
changes is time: the solve starts its root ~19 s earlier on `syngas` hull. Its
§5 panels therefore measure what that time does downstream (results in 118.4).

### 118.3 Tier B rerun: the root LOA proposer reaches an incumbent on `syngas` hull (`DISCOPT_GDP_LOA_PROPOSER`, default OFF)

**Entry experiment redone.** This is stage 2's prototype (`probe_tierb_entry.py`,
probe-level), now on top of 118.1 and 118.2. All flags were ON:

- `DISCOPT_SUBNLP_REDUCED`, `DISCOPT_HEUR_FIXING_SCREEN`,
  `DISCOPT_ROOT_WARMSTART_FIRST`;
- `DISCOPT_PRESOLVE_MARGINAL_STOP`.

Two reps, load 1.1-1.7:

| rep | wave ends | LOA budget | LOA | incumbent in the hull solve | end |
|---|---|---|---|---|---|
| 0 | 44.2 s | 72.8 s | optimal 4669.0235, 2 iterations, 83.5 s | **4669.0235 at 84.7 s** | feasible, bound 4347.80, 3 nodes, 120.5 s |
| 1 | 44.2 s | 72.8 s | optimal 4669.0235, 2 iterations, 81.5 s | **4669.0235 at 82.6 s** | same, 120.5 s |

In stage 2 the wave ended at 61.7 / 62.5 s and LOA's third iteration never
finished, so there was no incumbent. The 17-18 s the presolve stop frees is what
lets LOA finish here. The entry bar was an incumbent within 120 s. It **passed**,
so the proposer was built.

**Built behind the flag.**

- `_gdp_loa_root_proposal` runs LOA on the source GDP:
  - with 90 % of the time left;
  - until its first verified incumbent (`GDPAlgorithm(stop_at_first_incumbent=True)`).
- The point goes onto the lowered model:
  - the source columns are its prefix;
  - LOA's disjunct choice is written onto the lowering's selectors, through a new
    record of them, `_gdp_disjunct_selectors`;
  - the other appended columns come from the root relaxation point.
- It is posed through `subnlp`.

Two defects found while building it, both fixed before measuring:

1. **Recursion.** LOA solves each configuration's subproblem with a nested
   `Model.solve`, and the proposer fired again inside it. A second LOA on a
   subproblem took 8.8 s of the outer one's budget, and that run ended with no
   incumbent. A context variable now keeps the proposer out of its own LOA.
2. **Placement.** `complete_initial_point`'s generic completion cannot place hull
   selectors. It left both selectors of the toy's disjunction at 1, because the
   disaggregated copies sat at their defaults. Its default for a factorable
   auxiliary was 5e7, and the sub-NLP failed from it. Hence the selector record
   and the relaxation-point start. On `syngas` the indicators are user variables,
   so they are part of the source prefix ("0 selectors placed"). On the toy's
   `either_or` the record places them.

**Product code, all flags ON** (`probe_proposer_e2e.py`, load 1.6): the proposer
started at 47 s with 65.8 s of budget. LOA took 3 iterations this time, not 2,
and proved 4669.0235 optimal. The hull solve had the incumbent **4669.0235 at
100.0 s** and ended `feasible`: bound 4347.80, 3 nodes, 120.5 s.

**What stays open.** The proposer gives `syngas` hull its incumbent. It does not
certify. The hull B&B explores 3 nodes in what is left, and its root bound 4347.80
is 7 % below the optimum. LOA itself proves 4669.0235 optimal (master bound
4668.809 against 4669.0235), but that bound is LOA's. Using it as the hull solve's
dual bound would be a bound-changing step that needs its own soundness argument,
since LOA's bound rests on OA cuts certified convex on the source model. It is not
done here.

Under hull the proposer's sub-NLP needs `DISCOPT_SUBNLP_REDUCED`. On the toy, the
legacy pose fails on the right configuration (status ERROR) and the reduced pose
returns 2.0.

### 118.4 `syngas` hull certifies: the LOA proposer's bound reaches the search (`DISCOPT_GDP_LOA_PROPOSER_BOUND`, `DISCOPT_ROOT_PUMP_SKIP_WITH_INCUMBENT`)

**Where the 120 s went after 118.3.** The panels of 118.3 (all #2143 flags ON, 120 s)
left `syngas` hull `feasible`: the incumbent 4669.0235 at about 67 s, bound 4347.80,
3-7 nodes. Wall attribution without cProfile (`time_probe`, outermost inclusive calls):

| stage | OFF pump skip | ON |
|---|---|---|
| root presolve (3 calls; the first hits its 30 s cap, 24.7 s of it probing) | 34.0 s | 34.0 s |
| config wave (`one_hot_config_subnlp`, 48 sub-NLPs, 0 feasible) | 12.6 s | 12.6 s |
| root pumps + the NLP multistart seeding the second | 15.0 + 23.9 s | skipped |
| root fixpoint (OBBT with the cutoff) | 12.8 s | 12.8 s |
| node relaxations (`solve_at_node`) | 3.9 s, 5 nodes | 23.8 s, 25 nodes |
| result | bound 4347.80, 7 nodes | bound 4666.75, 29 nodes |

Two levers were measured and dropped:

- **Curvature-certificate cache: nothing to gain.** A direct count over a full certifying
  600 s run gives 9,396 `_curvature_cert` calls in 8.4 s, of which 489 fresh proofs take
  1.8 s; the rest are already answered by the existing inheritance/abstain/witness caches.
  The "22 s of 32 s rebuilds" quoted on #2143 came from cProfile's overhead on the
  recursive interval walk, and is retracted.
- **Root presolve: not reopened.** Its 30 s yields no reduction the solve keeps (the box
  is dropped by default, `DISCOPT_PRESOLVE_BOUND_PROPAGATION` OFF), but the stop rule
  that would end it, `DISCOPT_PRESOLVE_MARGINAL_STOP`, was retired on its panel (118.2).

**The missing piece was a bound already proved.** The proposer's LOA on the source GDP
reports `optimal after 2 iteration(s)` at about 66 s: master bound 4668.809 against
4669.0235, relative gap 4.6e-5. That is discopt's own certificate (`gdp/algorithms/base.py`:
`optimal` only with a valid LB, nothing unresolved, gap within tolerance; LOA cuts only
certified-convex rows and solves subproblems globally). The hull tree, at 600 s, ends at
bound 4668.80896982951 after 27 nodes -- the same number, re-derived for 2-3 minutes after
the proposer had it. 118.3 left it out ("needs its own soundness argument"); the argument:
the lowering is exact at integer selectors, so the lowered model's optimum is no better
than the GDP's, and LOA's GDP bound floors it. Checked against `_relax/gdp_reformulate.py`:
big-M takes M from finite variable bounds and refuses an infinite one rather than clamp it;
the hull's nonlinear rows use the Furman-Sawaya-Grossmann form
`yhat g(v/yhat) - eps g(0) (1 - y) <= 0`, `yhat = (1 - eps) y + eps`, which is the row
itself at `y = 1` and `eps g(0) - eps g(0) = 0` at `y = 0` (copies pinned to 0), and a row
whose `g(0)` is not finite gets the eps-free lifted perspective, exact by construction, or is
refused.

`DISCOPT_GDP_LOA_PROPOSER_BOUND` installs it through `PyTreeManager.seed_root_bound` (the
hook for externally proved root bounds), after two guards: LOA's objective and the
verified point posed from it must agree to 1e-6 relative in internal sense (catches a
sign, offset or scale between the source and lowered objectives), and a bound above the
incumbent is refused with a WARNING. Entry (syngas hull, 120 s): bound 4668.80896819
installed at 66.2 s, `optimal` at 71.5 s, 3 nodes.

**Panels** (GDPlib parity set, 24 instances x {hull, big-m} x 2 reps x 120 s; in each the
flag under test toggles and the other #2143 flags are ON in both arms; data
`docs/dev/data/2143-four-flag-panel/`):

| flag | incorrect | bound crossings | solved lost | solved gained | SGM wall |
|---|---|---|---|---|---|
| `DISCOPT_ROOT_PUMP_SKIP_WITH_INCUMBENT` | 0 | 0 | 0 (spectralog hull 1 reported; re-run at low load 4/4 both arms, 793 nodes) | 0 | 31.14 -> 30.94 s |
| `DISCOPT_GDP_LOA_PROPOSER_BOUND` | 0 | 0 | 0 | 1 (syngas hull 0/2 -> 2/2) | 30.76 -> 30.05 s |

Pump skip, in-repo corpus (default config, 60 s, 2 reps): certified 118 -> 118, 272
incumbent checks, 0 errors, total wall 2102 -> 2092 s; it rarely fires there, since the
pumps usually run before any incumbent exists.

Own panels for the two stage-2 flags that had none, the five other #2143 flags ON in
both arms (`screen_*`, `warmstart_corpus.*`):

- `DISCOPT_HEUR_FIXING_SCREEN`: GDP 192 solves, incorrect 0, bound crossings 0, solved
  lost 0; syngas hull 91.8 -> 71.5 s, big-M 76.2 -> 59.7 s; SGM 30.87 -> 30.52 s. Corpus:
  certified 118 -> 118, 268 incumbent checks, 0 errors.
- `DISCOPT_ROOT_WARMSTART_FIRST`: the in-repo corpus solved from each file's own `.nl`
  `x`-segment start (`flag_onoff_corpus_panel.py --from-start`, new; 114 of 148 rows carry
  a start): certified 116 -> 116, 268 incumbent checks, 0 errors, wall 2253 -> 2249 s.
  Cert-clean and neutral.

**Graduated** (owner's #2143 rule: syngas hull certifies within 120 s and nothing is lost,
modprodnet hull 2/2 in every arm): `DISCOPT_SUBNLP_REDUCED`, `DISCOPT_HEUR_FIXING_SCREEN`,
`DISCOPT_ROOT_WARMSTART_FIRST`, `DISCOPT_GDP_LOA_PROPOSER`,
`DISCOPT_ROOT_PUMP_SKIP_WITH_INCUMBENT`, `DISCOPT_GDP_LOA_PROPOSER_BOUND`, each with
`=0` kept. Default build, no flags set, 120 s, load 3.4-3.8: syngas hull `optimal` at
73.3 s, big-M `optimal` at 52.7 s (was ~99 s), bound 4668.808968 in both.

## 119. #2168: a column-eliminating presolve of the kernel spec — entry passes at the kernel level, stage 4 removed (2026-11-05)

Data: `docs/dev/data/2168-kernel-presolve/` (`PREREG.md`, `README.md`). Code:
`python/discopt/_relax/spatial_presolve.py`, behind `DISCOPT_KERNEL_PRESOLVE` (default OFF)
on the MAIN kernel call of `_try_native_spatial_kernel` only.

**Hypothesis (§116 follow-up).** §116 showed discopt's tree certifies cstr hull on SCIP's
presolved model (12,931 nodes) and that the lever is SCIP's column eliminations, not its
deleted rows or its box. The issue's stages 1-3 (root-propagation fixings, fixed-factor
linearisation, doubleton aggregation choosing the representative so that outputs, integers
and objective columns survive, through term inputs, BLF sides and product outputs) should
transfer most of it.

**Harness (a deviation from the issue's entry, recorded).** GDPlib's `cstr` is not in the
PyPI `gdplib` and the from-source install was refused in this container, so the entry runs
on the captured homog kernel spec (`2142-exact-hull/scip/cstr_homog_spec.npz`) with the
solver's own main-call options (`kernel_arm.py`), and `initial_incumbent` set to the value
of the verified incumbent the full solve's NLP seed finds (no hook, no pricer). The harness
tracks the full solve [**retracted below**, "Full-solve runs"]: SCIP's presolved model reaches 2.9144 @10k here (2.8834 in the full
solve) and certifies at 12,049 nodes (12,931).

**Result (deterministic):**

| arm | 2k | 10k | 20k |
|---|---|---|---|
| original spec | 0.3421 | 1.4385 | 1.9044 |
| **presolved (stages 1-3)** | 0.3412 | **2.2822** | **2.7936** |
| SCIP's presolved model (control) | | 2.9144 | certified, 12,049 |

The presolve fixes 51 columns (SCIP: 51), aggregates 112 (SCIP: 115 + 9 negated), rows
779 -> 292, free columns 234 -> 122 (SCIP: 110), in 0.03 s. **Passes the pre-registered kill
line** (20k > 2.7875), by 0.006, and does not certify at 20k. At 10k it closes 57 % of the
gap to SCIP's model. Flipping the representative tie-break to SCIP's (keep the higher index)
is neutral (2.2766).

**Stage 4 (multi-aggregation) — built, falsified, removed.** SCIP's eight
multi-aggregations on cstr eliminate an implied-free BLF *output* into its linear context
(`w := x62 - x67 - 0.99`). The kernel cannot express that (a BLF has one output column). Its
expressible variants, 10k seeded: a non-output column into rows and BLF sides 0.1719 (the
side's interval becomes a sum of column intervals, loosening every envelope on it); into
rows only 1.7415; implied-free columns only, SCIP's rule: none qualifies. All below stages
1-3 alone (2.2822). Removed in the same PR (the arms ran at 921b450). What would reopen it:
kernel support for a BLF whose output is an affine form.

**What the gap still is.** Beyond the multi-aggregations, SCIP's model has 4 probing-derived
aggregations (`x107 = 1 - x2` class, implied by branching on the binary, not by any row) and
its row reductions (§116's `prerows` arm: certified at 18,943 nodes with the original rows
mapped back, vs 12,931). Neither is in this presolve's scope.

**§5 corpus panel** (`issue2115_graduation_panel.py --flag DISCOPT_KERNEL_PRESOLVE
--deterministic --max-nodes 2000 --time-limit 120 --assert-unfired-identical --jobs 2`, 74
in-repo `.nl` instances, run in two parts after a background time limit stopped the first;
`docs/dev/data/2168-kernel-presolve/panel/corpus_all_summary.txt`): 800 checks, 0
violations; certified 57 -> 57; the presolve applied on 5 instances (nvs06 7 columns
eliminated, nvs21 5, st_e38 5, tanksize 3, st_e13 fixings only), each certifying the same
optimum; tanksize 461 -> 391 nodes, the others node-identical; 53 unfired instances
bit-identical; 16 at the 120 s wall backstop, among them tspn08 / tspn12, the two "looser"
rows (presolve not applied there: a timing artifact). Cert-clean; net-positive not
established on this corpus, which rarely reaches the kernel with equality structure.

**Status: default OFF, panel owed.** The GDP parity panel (big-M + hull) and the full-solve
cstr hull entry need gdplib from source; they decide graduation or retirement (audit row).

**Verification run:**

- `pytest -m smoke python/tests`: 4,523 passed, 25 skipped, 1 failed. The failure is
  `test_gdp_bigm_argument_split.py::test_stranded_gas_lowers_by_big_m`: the PyPI `gdplib`
  in this container ships without `stranded_gas/data.xlsx` (`FileNotFoundError`), unrelated.
- `pytest -m slow python/tests/test_adversarial_recent_fixes.py`: 19 passed.
- `python/tests/test_kernel_presolve.py`: 29 passed (the cstr entry test is env-gated,
  `DISCOPT_RUN_2168_ENTRY=1`); `test_1345_flag_retirement_audit.py` and
  `test_relax_module_status.py`: 31 passed.
- `cargo test -p discopt-core --release`: ok (the only Rust change is a doc comment in
  `discopt-python`).
- `mypy python/discopt/`: clean. `ruff check python/`: clean.

**Review fixes (#2171).** (1) A fixing that cascades (a term or BLF whose input became
constant fixes its output while the outer substitution still held it) raised `KeyError`:
reproduced on `x * x**2` and on a two-BLF chain, both with `x` fixed. Fixings are now queued
and drained after the substitution, the inputs are re-read until the column is in none, and
the rows go last. (2) Parallel-row pairing compared coefficients rounded to 12 digits; it is
now exact, so the soundness claim holds as written. (3) A sqrt argument whose box dips below
0 by rounding is moved inward to its domain; the kernel otherwise drops that term's envelope
rows for the box. (4) Hook points are told apart from LP points by the incumbent value the
hook returned, not by length and bytes. (5) The presolve is no longer charged to the `jax`
timer. The reduced cstr spec is bit-identical before and after (so the entry stands), and the
5 applied panel instances reproduce their ON rows exactly (`panel/corpus_review_fix.*`).
Smoke after the fix: 4,523 passed, the same environmental `stranded_gas` failure.

**Full-solve runs and the GDP parity panel (owner, `ee66d8d0`, on `ad416e98` with gdplib from
source; `docs/dev/data/2168-kernel-presolve/gdp_panel/`, pre-registered in its `PREREG.md`).**

| full `Model.solve(gdp_method="hull")`, cstr | 10k det | 20k det | uncapped, 1800 s |
|---|---|---|---|
| OFF | 0.6624 | 0.9314 | node limit (100k), bound 2.6136 |
| ON | 1.6168 | 2.2395 | **certified 3.0620146 at 41,949 nodes, 374 s** |

**Retraction (§11).** This section claimed the seeded kernel harness "tracks the full solve"
and that the entry passed the kill line at 20k (2.7936 > 2.7875). The control arm matched; the
presolve arms did not: the full solve reaches 2.2395 at 20k, below the kill line. The entry
therefore passes only on the pre-registration's "or certifies" branch (it does certify, at
41,949 nodes), not on the bound line. The harness's numbers stand as harness measurements and
nothing more.

GDP parity (24 instances x {big-M, hull}, 5,000 nodes, deterministic): cert-clean (0 incorrect,
0 crossings, 0 solved lost, 27 unfired pairs bit-identical, 17 more at the wall). Fired on 4
cells: cstr big-M better (1.4281 -> 1.4712), cstr hull worse at 5,000 nodes (0.4782 -> 0.2133;
ON overtakes OFF by 10k), syngas big-M and hull identical (certified at 3 nodes). Solved gained
0; better minus worse = 0 against the pre-registered >= 2. **Not graduated**: cert-clean, the cstr
bar passes, the GDP-panel net-positive bar fails. The choice between retiring the flag (§5's
default) and keeping it as a documented opt-out (its gain is one instance, §2, but the instance
#2168 targets) is the owner's.

**Decision (owner, 2026-11-05): RETIRED**, superseding the opt-out recorded below the same day. Cert-clean but not net-positive beyond cstr, and §2 rejects a gain confined to one instance; the opt-out would have been a stalled graduation, not an alternative route. The flag, `_relax/spatial_presolve.py`, the solver wiring and `test_kernel_presolve.py` are deleted; the data stays; the code is on branch `archive/2168-kernel-presolve`. What this section does establish: column elimination of the kernel spec takes cstr hull from uncertified at 100k nodes to certified at 41,949, so a presolve is the right lever for that instance; what it lacked is reach. A successor needs SCIP's multi-aggregation of BLF outputs (a kernel BLF with an affine output) and a panel beyond cstr.

*Superseded:* **Decision (owner, 2026-11-05): kept as a documented opt-out.** Default OFF, `=1` opts in; the
docstring (`SolverTuning.kernel_presolve`) and the audit row state why it is not the default and
what would change that.

## 120. #2182: the small-GDP per-solve cost against Pyomo + SCIP; the root-share fix graduates; the native kernel declines every lowering (2026-11-06)

Data: `docs/dev/data/2182-root-ski/` (task 2) and `docs/dev/data/gdp_g61_2182/` (the G6.1
re-run). Write-up: `docs/dev/gdp-parity-baseline.md`, "#2182 task 1/2". Host: a 4-core Linux
VM, main `63910b2`.

**The gap.** On the small `pyomo.*` and GDPlib instances Pyomo + SCIP finishes in 0.1-0.2 s
and discopt in 1-15 s. With the §1.2 gate's 1 s SGM shift, those instances dominate the
big-M (3.42) and hull (4.05) ratios; instances both sides leave unsolved at 300 s contribute
nothing. Under big-M the root is 79-90 % of the solve on the smallest instances (3-13 nodes).
Under hull, 30-65 % on the `pyomo.*` models, where the trees run 2-4x the big-M node counts.

**Where it goes (cProfile, eight_process hull).** No single owner: primal heuristics 23 %,
Python node FBBT 19 % (mostly `tighten_nonlinear_bounds`, 269 calls over 59 nodes), node
LPs 17.5 %, root OBBT 15 % (1246 LP probes on 44 variables), the GDP-config constructor 6 %.
On ex_633 big-M (6 variables) the constructor alone was 58 %.

**H1, killed.** "The constructor spends its grant after its last improvement." On ex_633 it
re-solved its 4 configurations 14 times (57 sub-NLPs). But an all-configurations-seen stop
fires on 1 of 15 instances, and a stagnation stop loses late finds (1.1-1.5 s on 4).

**H2, graduated.** The ski-rental rule for the constructor's root share
(`DISCOPT_GDP_CONFIG_ROOT_SKI`, default ON). Entry: SGM -11.4 % over 90 pairs. Pre-registered
§5 panel: GDP SGM 0.799 / 0.818 per rep, corpus neutral, cert-clean. It takes about 1.4 s
off the smallest solves; it does not close the gap.

**The lead: none of these lowerings reaches the native spatial kernel.** All six (ex_633,
eight_process, nonconvex_hen × {big-M, hull}) report `spatial-bb ... (Python tree)`. A
`sys.setprofile` trace of `build_spatial_kernel_spec` during the real solve
(`probes/kernel_decline_probe.py`, `kernel_decline.jsonl`) names the decline site in each:

| cell | `spatial_producer.py` | why |
|---|---|---|
| ex_633, eight_process (big-M) | :311 | a univariate atom other than `sqrt` (the disjuncts' `exp` / `log`) |
| ex_633 (hull) | :304 | an infinite bound on a lifted column (the perspective auxiliaries) |
| eight_process (hull) | :283 | the probe-box build dropped a row (`shape_placeholder_rows`) |
| nonconvex_hen (big-M) | :565 | a pass-through row's coefficients differ between the probe and real boxes (box-dependent) |
| nonconvex_hen (hull) | :531 | the probe- and real-box builds differ in shape |

So the per-node work profiled above is the Python tree's, which the kernel exists to
replace. That makes kernel coverage of GDP lowerings the obvious next lever, ahead of
further Python-path tuning. Covering `exp` / `log` atoms and box-dependent big-M rows would
reach the first and fourth rows. **Not measured:** what the kernel would cost on these
models once admitted. The next entry experiment should admit one class (e.g. `exp` / `log`
atoms) behind a flag and compare per-node wall and certified objectives on the 15
both-solved instances, before any build-out.

**Controls on the gate itself** (recorded so the G6.1 numbers are not misread):
- main vs the #2149 build `1f16c936` on the same host: new/old 0.95 over 86 cells;
- the `--jobs 3` inflation is asymmetric here (discopt 1.63x serial, Pyomo 1.20x);
- Pyomo's `scip_direct` / SCIP 10.2 solves two hull instances its SCIP-executable route does
  not.

The gate's ratios moved 1.97 -> 3.42 (big-M) on environment alone, and its CI clause sits
about 1.6x above the point estimate on this 24-instance panel. #2182 closes on that basis
(the decision is in `gdp-parity-baseline.md`).

## 121. #2202: the nous1 "dual-proof stall" is an undecided-node-LP cascade; the slack-basis re-solve (2026-11-07)

**Claim under test (#2202).** On macOS/arm64, MINLPLib `nous1` stopped certifying with
`DISCOPT_DUAL_PROOF_PROPAGATION` on (time limit at 150 s, bound 1.345713), bisected to
#2169; Linux still certified (25.5 s). The issue's own first hypothesis was an
interaction with #2165's changed `Numerical` handling.

**Re-framed by measurement.** #2169 is the PR that *introduced* dual proofs, so the bisect
found the flag, not a regression inside it, and #2169's §112 panel ran on Linux (the
`/home/user/discopt` paths in `docs/dev/data/2142-dual-proof/`): there is no evidence the
flag ever certified nous1 on macOS. A platform-only stall with a bit-identical final bound
across two runs pointed at a path effect, so the entry experiment perturbed only the
order of floating-point work on Linux: the kernel's fixed rows permuted by a seed
(`docs/dev/data/2202-node-lp-slack-retry/perm_probe.py`, the `e1_arm.py` technique).

| perm seed | dual proof | before (120 s) | undecided nodes |
|---|---|---|---|
| 0 (as shipped) | ON | certified 40.3 s | 82 |
| 5 | ON | **time limit, bound 1.4852** | **1,336–1,361** |
| 5 | OFF | **time limit, bound 1.4920** | **1,367** |
| 12 | ON | certified 62.9 s | 323 |
| 12 | OFF | **time limit, bound 1.4487** | **1,423** |
| 4, 9 | ON | certified 72.3 / 53.8 s | 305 / 203 |

So the stall reproduces on Linux **with the flag on or off**, and wall time tracks one
counter: the kernel's undecided nodes (an LP that ended `Numerical` / `IterLimit` and was
branched with its parent's bound). The flag is a path perturbation, not the cause.

**Mechanism.** A `node_observer` capture of seed 5 (OFF, 60 s) gives 589 `numerical` + 1
`iter_limit` node LPs, every one warm-started, median 26 ms against ~1 ms for a decided
node (17.2 s of the 60 s). They are benign: `m = 368`, `n = 472`, `|a_ij| <= 300`, bounds
`<= 300`. Replayed offline (40 captured):

| start | decided | agreement with HiGHS |
|---|---|---|
| inherited parent basis (warm dual, then cold-primal fallback) | **0 / 40** | — |
| cold two-phase primal | 0 / 40 | — |
| `DISCOPT_PRIMAL_EXPAND_RESET=1` (#956 T2′ EXPAND-free retry) | 16 / 40 | objectives to 6 digits |
| `DISCOPT_SIMPLEX_NO_EXPAND=1` + `DISCOPT_PRIMAL_XB_REFRESH=1` | 21 / 40 | — |
| **sign-matched slack basis (warm dual)** | **40 / 40** | **36 optimal + 4 infeasible = HiGHS's split; objectives to 6 digits** |

Falsified on the way: exact-duplicate rows and fixed columns (removing both changes
nothing), explicit zeros in the CSC (dropping them changes nothing), and narrow boxes
(smallest positive width 0.075). The primal's counters on these LPs are #956 T2′'s:
`Phase1EndBoxViolated` with `Phase1DriftDominates`, then `RefacFtFail` /
`PrimalExitRefacFail`. This is the measurement §15b / the #956 follow-through plan named
as decisive ("dump one of these node LPs and hand it to HiGHS: if HiGHS solves it, the fix
belongs in phase-1 feasibility maintenance"). HiGHS solves them. The engine-level repair is
still that; what this section ships is the node-level consequence: an undecided verdict
from one start is not a property of the LP.

**The fix (`DISCOPT_NODE_LP_SLACK_RETRY`, `SpatialTreeConfig::node_lp_slack_retry`).** A
node LP that ends `Numerical` / `IterLimit` is solved once more from
`cold_dual_start_basis` (slacks basic, each structural at the bound its objective sign
selects) through `solve_lp_warm_csc`, the same entry, equilibration, final audit and
Farkas verification as every node LP. Only `Optimal` / `Infeasible` replaces the first
verdict. A node whose first solve already started there is not retried. Every in-tree
node-LP call passes the flag (node, #1995 re-solve, integral probe, strong-branching init,
separation rounds). Counters: profile `NodeLpSlackRetry{,Decided}`, `solver_stats`
`tree/slack_retries`, `tree/slack_retry_decided`.

**Entry result (nous1, 120 s, flag ON, interleaved pairs).**

| perm seed | retry OFF | retry ON |
|---|---|---|
| 5 | time limit, bound 1.4852, 1,361 undecided | **certified 47.9 s, 1 undecided** |
| 12 | certified 62.7 s, 323 undecided | certified 29.3 s, 0 undecided |
| 0 | certified 40.3 s, 82 undecided | certified 28.1 s, 0 undecided |

Seeds 1–12 × dual proof {ON, OFF} with the retry: **24 / 24 certified**, 0–1 undecided
each (`sweep_retry_on.log`). Without it, 3 of those cells time out (seed 5 both arms,
seed 12 OFF). These pairs ran two at a time on 4 cores (load ~2); they are node and
certification evidence, not timing claims.

**§5 panels (all on the final build; `docs/dev/data/2202-node-lp-slack-retry/panel/`).**

* *Corpus* (74 instances, `--deterministic --max-nodes 2000 --time-limit 120
  --assert-unfired-identical --jobs 2`): **cert-clean, 812 checks, 0 violations**; fires
  on one instance (st_e38, identical result); 59 unfired instances bit-identical, 14
  skipped at the wall backstop (all non-kernel routes, identical where they finished);
  certified 59 → 59.
* *Fire screen* (ON only, 2000 nodes, the 58 non-corpus `python/tests/data/minlplib`
  instances plus nous1): acts on 6 — nous1, carton7, ex1252, ex1252a, nvs20, st_e31.
* *Acting set, deterministic 2000 nodes, oracle `minlplib.solu`*: **cert-clean (51 + 11
  checks)**. carton7 OFF hits the wall at 528 nodes (bound 26.0, 144 undecided), ON
  completes 2000 nodes (bound 85.9); ex1252 OFF wall at 1,022 nodes (bound 104,762), ON
  completes 2000 nodes in 48.6 s (bound 128,890.9, below the 128,893.7 optimum); ex1252a
  128,893.15 → 128,893.74 (undecided 11 → 1); nvs20 and st_e31 identical. nous1 at the
  equal 2000-node budget is 1.3278 → 1.3190, a path effect at an arbitrary cut-off; its
  time to certification is the measurement below.
* *Acting set, default path, 120 s, `--jobs 1`, load ≈ 1*: **cert-clean (55 checks),
  certified 3 → 4**: ex1252 OFF time limit with **1,550 undecided nodes**, ON **optimal
  in 34.2 s**; carton7 bound 26.0 → 69.4 (undecided 135 → 2); ex1252a 19.3 → 16.9 s;
  nvs20, st_e31 identical. Wall over the set 268.5 → 181.8 s.
* *nous1 to certification, default path, interleaved, load-gated (< 1.5), 3 reps*:
  OFF **39.94 ± 0.24 s** (16,903 nodes, 82 undecided) → ON **27.84 ± 0.19 s** (12,745
  nodes, 0 undecided, 20 retries decided).

**Graduated default ON in the PR that introduced it** (cert-clean on every panel;
net-positive: +1 certification, two looser-than-necessary bounds tightened, nous1 30 %
faster and robust to row order). `DISCOPT_NODE_LP_SLACK_RETRY=0` restores the tree
before it bit for bit (the Rust default is off).

**What it does not fix.** The LP engine still cannot decide these LPs from the inherited
start: the primal's phase-1 drift (#956 T2′) is untouched, and every retry costs a second
solve on exactly the nodes that already cost ~26 ms. The retry removes the tree-level
consequence; the engine-level fix stays #956's. Also measured and not shipped:
`DISCOPT_PRIMAL_EXPAND_RESET` decides 16/40 of these LPs (it remains default OFF, and
has no row in `flag-retirement-audit.md`, which this section does not settle).

## 122. #2289: the phase1 `interop_overhead` miss is real; the instrument was leaking native time into it (2026-11-22)

The `phase1` gate's `interop_overhead` criterion (`python_orchestration_fraction`
<= 0.05, the per-instance mean of `python_time / wall_time`) failed at ~0.49 on every
release run. The issue offered two readings: the target is right and Python
orchestration is too large, or the metric is stale for small instances whose fixed
Python overhead dominates a ~0.1 s solve.

**Measured** (Linux, 4 cores, tree `0c7ae245` plus this change; `run_benchmarks.py
--suite phase1` then `--gate phase1`; 80 instances, 78 solved and proved, 0 incorrect
in both runs):

| | before | after |
|---|---|---|
| `python_orchestration_fraction` (gate, per-instance mean) | 0.4919 | 0.3871 |
| wall-weighted `sum(python_time) / sum(wall)` | 0.4993 | 0.2981 |
| instances whose status, node count or objective changed | | 0 of 80 |

**The small-instance hypothesis is falsified.** Before the change, the per-instance
Python fraction was 0.53 / 0.49 / 0.51 / 0.44 / 0.44 in the wall buckets
[0, 0.1) / [0.1, 0.5) / [0.5, 2) / [2, 10) / [10, inf) s, and the wall-weighted figure
(0.499) equalled the unweighted mean. Restricting the metric to instances above a
minimum wall time (>= 1 s: 0.394; >= 5 s: 0.450) would not have changed the verdict.
The metric is not re-specified.

**But the instrument was wrong.** `python_time` is a residual: wall minus the
FFI-boundary counters of `discopt/_timing.py`. Only one of the eight
`solve_lp_warm_csc_py` call sites was inside a `charge("rust")` region. OBBT's probe
LPs (2.47 s of a 10 s `nvs05` solve, cProfile), the node-LP warm solve, the
standard-form LP engine, the dual-bound refinement LPs, every `solve_milp_csc_py` /
`solve_milp_relu_csc_py` / `solve_lp_batch_py` / `solve_convex_tree_py` call, and two
one-node kernel calls were all reported as interpreted Python. `nvs02`, `prob02` and
`nvs14` reported 0.996-0.998 Python. They are 0.175, 0.251 and 0.311. #2289 charges
all fifteen sites. The Python callbacks that native solves invoke (the lazy-MILP
separator, node and debug hooks, and the spatial kernel's primal hook and incumbent
pricer) now run under `_timing.interpreted()`, so they stay in the residual instead
of being billed to Rust. Guard: `python/tests/test_2289_native_time_charged.py`.
Against the pre-fix tree, six runs measured 3.10-4.67 s inside 157-354 native calls,
with 0.000 s charged every time; the call count varies with the route the 4 s solve
takes.

A retraction from the same investigation: from cProfile shares I first bounded the
correction at "at most ~0.07" (all `_rust` self time was 7 % of profiled time). It
was 0.105. cProfile's per-call overhead inflates interpreted frames, which shrank
every native share it reported. Use the solver's own counters for this metric, not a
profiler.

**Where the remaining 0.39 goes** (cProfile self time on the same 80 instances,
60 s cap, each instance weighted equally like the gate): native/builtin 0.50 (POUNCE
is most of it), numpy/scipy Python wrappers 0.11, then a long flat tail. No discopt
module exceeds 0.04: `_relax/nonlinear_bound_tightening.py` 0.039,
`_relax/term_classifier.py` 0.026, `_relax/convexity/interval.py` 0.024,
`_timing.py` 0.020 (profiler-inflated), `_tape_nlp_evaluator.py` 0.019,
`_relax/convexity/rules.py` 0.018, `_relax/uniform_relax.py` 0.018,
`modeling/core.py` 0.017. No local fix reaches 0.05. The target describes an
architecture in which per-node FBBT, convexity/interval reasoning and the relaxation
build are native. That is the plan's direction (certification-gap-plan: 0.42 ->
<= 0.10 -> 0.05 on global50). Until then the criterion is a measured FAIL, and the
release notes say so, as RELEASE.md already requires.

## 123. #2422: root bound inference cannot admit the open-box kernel declines; the entry experiment is falsified (2026-12-03)

#2422 listed 50 MINLPLib instances the native kernel producer declines because a
column is still unbounded at the producer call (33), or because the objective has no
finite box floor (17), and proposed OBBT over the root LP on the open columns before
the producer runs. Its kill criterion: if most instances stay unbounded, stop and
re-scope. **Most stay unbounded, under every arm, so the flag was not built.**

**Instrument.** `scripts/issue2422_bound_inference_probe.py` solves each instance at
`time_limit=3` and intercepts the first `build_spatial_kernel_spec` call, so every arm
starts from the box the solver really passes: after root FBBT, the nonlinear forward
tightening, the linear-subsystem bootstrap (`bootstrap_finite_bounds`) and root OBBT.
It then rebuilds the producer's own relaxation at that box, which keeps every
envelope row the finite bounds allow (strictly more than the linear bootstrap sees),
and min/maxes each open column, up to 4 rounds. Measured on `2363990`, Linux, 4
cores, the 50 `.nl` files from minlplib.org; LPs are scipy HiGHS (an experiment, not
an adopted tightening). Executed probes: 4,574 (`obbt`), 4,748 (`cutoff`), 77
(`ceiling`).

| arm | reaches producer | box fully finite | producer then accepts |
|---|---|---|---|
| `obbt`: relaxation OBBT, open columns only | 47 | 2 (launch, nvs16) | **0** |
| `cutoff`: same plus `c'x <= z* + 1e-4 max(1, abs(z*))`, `z*` the reference optimum | 48 | 8 (ex7_3_1..5, launch, lnts50, nvs16) | **1** (ex7_3_3) |
| `ceiling`: every open bound replaced by an ARTIFICIAL +-100 / +-1000 (unsound) | 47 | n/a | **17** |

`cutoff` is the best case for optimality-based tightening: no seed incumbent is better
than the optimum. ex8_3_13, heatexch_spec3 and hvycrash no longer reach the producer
on this tree (a local-NLP or no-relaxation route); heatexch_spec3 reached it once, in
the `cutoff` run, which ran 3-way parallel and so changed the 3 s solve's path.

**What the ceiling says.** 30 of 47 are declined at an arbitrary finite box, so no
bound inference can admit them. By the first reason the ceiling run reports:

- 10 use a term family the kernel does not implement: trilinear (ex7_3_1, ex7_3_4,
  mathopt3, shiporig, wager), ratio (ex8_5_3, ex8_5_4, wallfix, wager), `exp`
  (ex8_4_6), `sin`/`cos` (lnts50, mathopt3).
- 4 keep a lifted column infinite on a finite box, at a domain pole (`log(x0)` at
  `x0 = 0` in ex8_5_3, examined) or similar (ex8_4_5, ex8_6_1, like, ortez, not
  attributed further).
- 4 have the objective bound refused on a finite box: nvs16 by the #248 garbage-floor
  cap (its box is already finite; the `x1**6` lift spans `[0, 6.4e13]`), ex8_1_4,
  ex8_1_5 and mhw4d (at +-1000 only) not attributed further.
- 12 pass all of that and are declined by a later producer check (envelope-row
  claims, the `sqrt` tangent at 0, the probe/real row-shape match): chenery, deb10,
  ex7_3_2, ex7_3_5, heatexch_spec2, korcns, lakes, launch, prob07, tricp, water,
  waterx. Not attributed further.

The issue's two-site split is the first check the producer happens to hit, not the
reason the instance is out of reach.

**Why the 17 stay open.** Where examined, the open columns are free in the feasible
set, not merely unproven. haverly's one open column is the pool quality `x2`, which
enters only as `x2*(x0 + x1)`, `x2*x0` and `x2*x1`: at zero pool flow any quality is
feasible. In ex9_1_1 the open columns are the multipliers of a complementarity system
(`x5*x0 == 0`, `x6*x1 == 0`), tied by `x5 + 3 x6 + x7 - x8 + x9 == 1` with
`x8 >= 0` free to grow. ex4_1_5 has no constraints and a half-open box. The other 13
were not attributed. maxmineig2 is the closest case: relaxation OBBT finitizes 172 of
its 199 open originals, but 27 stay open and the finitized widths reach ~4.5e6, where
the envelopes are vacuous.

**Re-scope.** A sound bound that the feasible set does not have cannot be inferred, so
#2422 as posed is closed by this measurement. What would admit the 17 is one of two
different pieces of work, neither of them bound inference: (a) a kernel term that
takes a factor with one infinite side and emits only the McCormick rows its finite
side supports (the issue's own direction rules this out, and it would need a
soundness design of its own), or (b) optimality-preserving reductions, such as
restricting haverly's quality to the range of its source qualities, which remove
feasible points and therefore need a proof that an optimum survives. The kill
criterion ends the issue; neither (a) nor (b) is a follow-up it commits to.

### 123.1 The clamp-and-slab cover: the kernel on a finite box, the rest proved by LP (2026-12-04)

The re-scope above asked for a *bound* the feasible set does not have. A cover does not
need one. Clamp every open side at `+-C` (`C = 1e3`), so the producer sees a finite box
`B_C`, and cover the rest of the original box `B` with one slab per open side,
`{x in B : x_j >= C}` or `{x in B : x_j <= -C}`. The slabs keep every other open side
open. Then `min_B f >= min(b_K, min_s L_s)`, where `b_K` is the kernel's dual bound on
`B_C` and `L_s` is a rigorous floor on slab `s`: the dual bound of the uniform
relaxation LP over the slab (`MilpRelaxationModel.solve`), or `+inf` for a slab whose
LP is infeasible with a verified Farkas ray. When every `L_s >= b_K`, the kernel's run
holds for `B` unchanged: its incumbent lies in `B_C` and is feasible in `B`, and its
bound is global. `DISCOPT_KERNEL_CLAMP_SLABS` (`solver._try_native_kernel_clamped`,
`_relax/clamp_slabs.py`; graduated default-ON on the panels below, `=0` opts out).

**Entry experiment** (scratch `slab_probe.py`, scipy HiGHS, reference optimum as the
cutoff, the 17 instances the ceiling arm admits): every slab prunes on one root LP for
elf (27 slabs), ex7_3_3 (7), feedtray2 (1) and haverly (1). Of these, only elf is
uncertified on the default path. On the clamped box the kernel certifies elf in 6.2 s,
and the Python tree on the same clamped box takes 39.8 s. hybriddynamic_fixedcc/varcc,
water4 and waterz keep slabs at their clamped root floor even after per-slab
`bootstrap_finite_bounds` plus 3 rounds of cutoff OBBT (`slab_probe2.py`, 270 LPs). Their
outer slabs keep the same open columns as the whole box, so one LP cannot close them.

**The first wiring harmed water4, and is retracted.** Run uncapped, the kernel used all
60 s on water4's clamped box. The run was then discarded, because the kernel's bound rose
past a slab floor that had cleared the prescreen by 6e-11 (195.7521225427935 vs
195.75212254273495). The Python tree started with nothing left: 0 nodes and no bound,
where OFF reaches bound 214.2 in 479 nodes. Two fixes:

- the prescreen lifts the clamped root floor by `1e-6 * max(1, |root|)` before comparing,
  which decides only whether to try; acceptance stays exact;
- the clamped run gets half the remaining budget and is kept only when it certifies,
  so a discarded run leaves the Python tree at least half the budget.

**#2422 panel** (the 50 instances, 60 s, 3-way parallel, `2363990` + this change, ON vs
the OFF baseline). The flag fires on 50. 27 have the clamped box declined too (a term
family, as section 123 found), and 7 have no open original column left by the producer
call. Final code on the 16 that get further:

| instance | OFF | ON |
|---|---|---|
| elf | feasible, bound 0.0400 at 60 s | **optimal 0.191667 in 7.9 s** (27 slab LPs, accepted) |
| haverly | optimal, 3.03 s | optimal, 0.70 s (accepted) |
| ex7_3_3 | optimal, 0.58 s | optimal, 0.50 s (accepted) |
| 13 others | | slab refused at the screen; same status, same or better bound (waterz 23.1 -> 24.5, run-to-run), wall within +0.6 s except demo7 6.7 -> 8.1 s |

Certified 21 -> 22. No bound crosses its reference. The 7 ex9_* rows that the first
wiring accepted cost +0.5 to +1.9 s each. Their slab floors equal the optimum, so they now
stop at the screen.

**maxmineig2 is infeasible in exact arithmetic.** This explains the "false optima" of
0.849/0.788/0.697 that an earlier, unpublished probe in this investigation blamed on
the incremental LP's warm Farkas check. Constraints 97 and 98 are identical except for
the coefficient of `x199` (`-0.1` and `0.9`), so their difference forces `x199 = 0`.
Constraint 44 reads `x199 = x99 + sum x_a x_b` with `x99 >= 1e-8`, nine factors
`>= 1e-8` and nine `>= 0.01`, so `x199 >= 1.09e-8`. The ray the warm solve returned uses
exactly those two rows: `g0 = 2.18e-8 > 0`, re-checked in rational arithmetic. The Farkas
check is right. The MINLPLib value 0.3955069 belongs to points feasible only to about
`5e-9`, and any run that reasons exactly can prune them. Bounds on maxmineig2 above its
reference are therefore not evidence of an unsound bound.

**Not shipped: repairing an injected incumbent** (`DISCOPT_INJECT_REPAIR_PRICE`,
measured, then reverted). This change routed a Python-tree candidate that fails the row
arbiter through `repair_point` and priced it at the repaired point. Over the 50 at 60 s
it certified hybriddynamic_fixedcc (optimal 1.4737778 in 3.6 s). Its only other status
change was maxmineig2 "optimal" at 0.39617, above the reference, which per the paragraph
above is the model's exact infeasibility and not this change. It needs a regression test
on a fixture-sized model before it can ship.

**Section 5 panel, in-repo corpus** (`flag_onoff_corpus_panel.py --flag
DISCOPT_KERNEL_CLAMP_SLABS --time-limit 20 --jobs 3`, 74 instances, interleaved): 0
problems, certified 57 -> 57, none gained or lost, 134 incumbent feasibility checks,
wall ratio ON/OFF 0.98 over the 57 both-certified rows (sd of the log ratio 0.28). The
route changes only on haverly (3.1 -> 0.8 s, accepted). The other rows with node or
bound drift are noise from this flag's point of view: re-run with the counters, nvs05 and tspn12
have no open side (`no_open_side`), cvxnonsep_psig30 never reaches the kernel (convex
route), contvar has its clamped box declined, and prolog stops at the screen after one
LP. Both bars pass, cert-clean and measurably helpful (elf), so the flag graduates
default-ON in the PR that introduces it.

### 123.2 #2421 on the clamped box: real powers, aux bases and `abs` reach the kernel; the flag stays OFF (2026-12-04)

Of the 28 open-box instances that #2422's cover left uncertified, 8 were blocked by
#2421: the producer's probe-box build and real-box build disagree on rows that no
kernel term claims. Attributing each mismatched row to the emitter that wrote it found
four causes:

* **Powers that were never kernel terms.** #2142 registered only negative integer
  powers of an original column. A fractional power (`x**0.6`) or a power of an aux
  (`(x30*x4)**-0.674` in chenery) left its envelope as fixed rows, and those rows
  depend on the box.
* **A row count that depends on the box.** `_emit_1d` drops a tangent at a vertical
  edge (`t = 0` for `0 < p < 1`), so the probe build and the real build have
  different shapes.
* **`abs`.** Its secant depends on the box and the kernel had no term for it (water).
* **The log-space band.** Its `ln`/`exp` rows run through columns the kernel has no
  term for (chenery).

The fix, under `DISCOPT_KERNEL_REAL_POW`:

* `AffinePow` takes a real exponent, and its base may be any single column. The
  kernel's curvature rule mirrors `_pow_curv`.
* The 1-D emitter keeps 4 row slots, with placeholders for dropped rows.
* A new `AffineAbs` term regenerates the `abs` secant; its rows are checked against
  the graph in Rust tests.
* The producer's builds leave out the log-space band. The Python tree keeps it.

Re-checked on the clamped box, 8 of the 8 are now admitted by the producer.

Recoveries at 60 s:

* **chenery** is certified at -1058.91986 in 13.4 s on the kernel. The reference is
  -1058.919856; OFF stays uncertified, with bound -1177.8.
* **The other seven are not recovered.** The obstacle is no longer #2421:
  * For waterx, water, prob07 and ex7_3_5, the uniform relaxation's LP floor on a
    slab lies below the optimum at every clamp width tried. For example, waterx at
    `C = 1e5` has a slab floor of 145 against an optimum of 909, and prob07 at
    `C = 1e7` has 87,187 against 154,990.
  * lakes has no valid slab floor at all.
  * deb10 has 117 open sides, more than the cover's cap of 64.
  * heatexch_spec2's cover is provable (slab floor 1.77e6 against an optimum of
    634,978), but the kernel did not certify it even with the whole 600 s budget
    (bound 623,510).

**The incumbent hand-on.** When the cover discards a clamped run, the Python tree
gets half the budget, and the run's incumbent used to be dropped. The incumbent is a
point of the clamped box, so it is also a point of the original box. It now goes to
the tree as a warm start, which re-verifies it before use. Interleaved A/B with the
flag ON:

| instance | budget | hand-on | dropped |
|---|---|---|---|
| heatexch_spec3 | 20 s | 497,417 | no incumbent |
| heatexch_spec2 | 20 s | 727,628 | 779,147 |
| heatexch_spec2 | 60 s | 681,195 | 779,147 |
| heatexch_spec3 | 60 s | 489,510 | 466,380 (one sample) |

**Section 5 panel** (`flag_onoff_corpus_panel.py --flag DISCOPT_KERNEL_REAL_POW
--time-limit 20 --jobs 3`, 117 instances: the in-repo corpus plus the 50 #2422
declines, final code at `13ce0f3`):

* **Cert-clean.** 0 problems, certified 72 -> 72, 210 incumbent feasibility checks.
* **Speed.** The wall ratio ON/OFF over the 72 rows certified in both arms is 0.968
  (sd of the log ratio 0.29). These move to the kernel and get faster:

  | instance | OFF | ON |
  |---|---|---|
  | ex1221 | 0.57 s | 0.24 s |
  | ex1225 | 1.35 s | 0.99 s |
  | ex1226 | 1.81 s | 0.44 s |
  | nvs08 | 1.08 s | 0.29 s |
  | ex7_3_2 | 1.55 s | 1.36 s |

* **Harm.** casctanks moves to the kernel. Its NLP seed finds no point (0 candidates
  in 12.4 s), and nothing runs after the seed the way the feasibility pump and
  integer local search do in the Python tree (where they find 26.44 at 48 s and
  9.2076 at 60 s). ON ends with no incumbent. At 20 s it also ends with no bound,
  because the seed runs against the whole deadline; at 60 s its bound is better
  (-73.2 against -90.2). heatexch_spec3 at 20 s loses its incumbent in 1 of 3 runs
  under load: the clamped run did not find one in its half budget.

The flag was held default-OFF on that run.

**The casctanks fix.** Measured over the 19 kernel-route corpus instances at 20 s:
casctanks is the only one whose seed fails (the others seed in 0.02-4.2 s, elf the
slowest). A feasibility pump from the root LP point was tried as a kernel-route
fallback and dropped: the root LP is degenerate, the in-solve vertex differs from a
standalone solve by 0.90, and the pump fails from it and from the NLP relaxation
point. The fix is a routing rule, part of the flag: when the seed finds no verified
point on a model with integer variables, the kernel route declines and the Python
tree runs, with its pump and integer local search. The seed is held to half the
remaining budget so the tree has time. casctanks ON then matches OFF: 9.2076 at
60 s (retracted for the merged tree in section 123.4), and at 20 s bound 6.39 (OFF 6.04), with no incumbent in either arm on this run.
elf, tanksize, ex1221, ex1225, ex1226 and nvs08 still certify on the kernel.

**Panel rerun** (same command, 117 instances): 0 problems, certified 72 -> 72, 212
feasibility checks, no incumbent lost or gained, wall ON/OFF 0.924 over the 72 rows
certified in both arms (sd of the log ratio 0.275). ex1221, ex1225, ex1226 and nvs08
are faster, as before. Bounds differ on six uncertified rows. On nvs05, prob07 and
ex8_5_4 the sign flips between runs (noise). chenery's 20 s bound is looser ON in all
three runs (-1189.6 against -1177.8), but ON certifies it at 60 s and OFF does not.
heatexch_spec2 and casctanks have tighter bounds ON. **Graduated default ON**; `=0`
restores the #2142 producer and the old seed routing.

**Merged with the parallel #2421 branch (2026-12-04).** A second session solved the
same issue on `claude/great-rubin-vqfkv5`, with the same flag name. Head-to-head on
the 117 instances (20 s, both branches at defaults): the same 57 corpus instances
certified, theirs faster (wall ratio 0.844, sd 0.52) because more models reach the
kernel (st_e36 9.8 -> 1.95 s, nvs01 3.8 -> 0.44 s). On the open-box list, elf
certified only here (#2422's clamp cover) and ortez only there. The merge keeps
their pieces of the overlap: `UniTerm` over any affine form, tangent placeholders,
and the log-space band decided on the real box instead of omitted. Dropped from this
section's change: the aux-base `AffinePow`, the 4-slot `_emit_1d` padding, and the
band omission. Kept: `AffineAbs`, the integer-no-seed decline, and #2422. An earlier
reading had demo7 certified only on their branch. That was retracted: demo7
certifies on both when the machine is idle and on neither under load; see the
section on the demo7 load cliff.

The merged tree, on the same 117 instances (20 s, jobs 2, against both branches
interleaved): corpus certified 57 / 57 / 57 (merged / theirs / this section's
branch), the open-box list 17 / 15 / 15 (the merged tree has elf, ortez and
chenery). No errors, no infeasible incumbents.

### 123.3 The demo7 load cliff: a root probe that times out drops the relaxer (2026-12-04)

**Symptom.** demo7 (MINLPLib, `time_limit=20`) certifies in 3 nodes on an idle
machine and stays at bound -5.3e6 after ~400 nodes under load (load average 6 on 4
cores). Both #2421 branches show it, so it is not a merge artifact.

**Root cause, measured.** On the Python spatial path the root McCormick probe
decides whether `_mc_lp_relaxer` is the bound source for the whole solve. Its grant
is `max(0.1 * time_limit, 2 s)`. Idle, the probe takes 0.27 s and returns
lb -1589354. Under load it takes 2.2-2.7 s, returns `uncertified` with
`lower_bound=None` (bound verification declines once the grant is spent), and
`_probe_useful` is False, so `_mc_mode = "none"` and the tree runs on interval
bounds. A probe that ran out of time was treated the same as one that proved the
relaxer useless. `RAYON_NUM_THREADS=1` makes no difference.

**Falsified on the way.**
- *Box repair.* Projecting incumbent and probe points into the variable box before
  the probe fired 124 times on demo7 and changed nothing. Reverted.
- *Retry the probe with a second grant.* Lost the incumbent in 2 of 3 runs at
  load 6 (the retry eats the time the heuristics needed). Dropped.

**Fix.** `DISCOPT_ROOT_PROBE_KEEP_ON_TIMEOUT` (default ON, `solver.py`
`_root_probe_keep_on_timeout_enabled`, counter `ROOT_PROBE_TIMEOUT_STATS`): a probe
that returns no bound, is not `infeasible`, and used at least its whole grant keeps
the relaxer. The relaxer still only ever supplies verified bounds per node; the flag
changes which bound source runs, never what a bound means. `=0` restores the drop.
Test: `test_root_probe_keep_on_timeout.py` forces a timed-out probe on haverly (ON:
relaxer kept, optimal -400; `=0`: dropped after one call).

**demo7 at 20 s.** Load 6: ON certifies 2 of 3 (the third ends at bound
-1589042.45, no incumbent), `=0` certifies 0 of 3. Load 3: both arms certify in all
runs; ON was slower in runs with a fixed arm order, which reads as order noise.

**Panel** (`flag_onoff_corpus_panel.py --flag DISCOPT_ROOT_PROBE_KEEP_ON_TIMEOUT`,
117 instances, 20 s, jobs 3, interleaved): 0 problems, certified 73 -> 74 (chenery
gained), none lost, 206 incumbent feasibility checks, no incumbent lost or gained,
wall ON/OFF 0.983 (sd of the log ratio 0.185). Bound drift on casctanks and chenery
was checked directly: the counter shows the flag did not fire on either, and the
`=0` arm swings by the same amount across runs, so it is spread. **Graduated default
ON** (measurably helpful under load, cert-clean).

**Boundary notes, no change made.**
- chenery at 20 s sits on the clamp cover's half-budget boundary: the kernel needs
  about 9.3 s of its ~9.6 s, so it certifies or not by run.
- heatexch_spec3 at 20 s found an incumbent in about half the runs on the pre-merge
  branch. On the merged tree it found none in 5 runs at load below 2, under the old
  decline (2 runs) and the trial below (3 runs), with the same bound (44217.18) in
  every run. The pre-merge "2 of 2 with the decline, 0 of 2 without" does not carry
  over to the merged tree.

### 123.4 The unseeded-integer decline becomes a capped kernel trial (2026-12-04)

**Merge check that caught it.** The other #2421 session sent its 226-instance
cross-run (its branch 21ea7c0 against this one before the merge, 30 s): 148 against
143 certified, with seven instances only on its side. Five of them (ex8_1_7, ex8_4_4,
hhfair, himmel16, kall_congruentcircles_c63) certify on the merged tree at 30 s.
batch_nc and batch0812_nc did not: no incumbent, Python tree route. Run interleaved
at load ~1, its tree certified batch_nc on the kernel in 3.5 s (twice) while the
merged tree reached the 30 s limit with bound 166224 (twice).

**Cause.** The integer-no-seed decline (section 123.2) sent both to the Python tree:
their seed finds no verified point either, but the kernel finds its own incumbent.
Patching `_kernel_seed_gate_enabled` to False: batch_nc optimal on the kernel in
3.0 s. The decline assumed that a failed seed meant the kernel would also fail. That
held only for casctanks.

**Fix.** Under the same flag, an integer model with no verified seed runs the kernel
with half of what remains and without the #844/#917 reserve extensions. The result
is kept if it certifies or has an incumbent. Otherwise it is discarded and the Python
tree runs on the other half. Counter `KERNEL_SEED_GATE_STATS` (`trial`, `trial_kept`,
`declined`). Tests: `test_2421_kernel_real_powers.py` (seed patched to fail on
ex1221: kernel kept; the same with the kernel's incumbent stripped: Python tree,
trial grant <= half). Both fail on the old rule.

**Measured on the merged tree, load ~1.**

| instance | limit | old decline | trial |
|---|---|---|---|
| batch_nc | 30 s | no incumbent, Python tree | optimal 3.1 s, kernel |
| batch0812_nc | 30 s | no incumbent, Python tree | optimal 10.3 s, kernel |
| casctanks | 60 s | no incumbent, bound -90.18 | no incumbent, bound -90.18 |
| casctanks | 20 s | - | no incumbent, bound 6.39 |
| heatexch_spec3 | 20 s | no incumbent, bound 44217.18 (2/2) | the same (3/3) |

The gate fires only on integer models whose seed fails. On the 117- and 226-instance
lists that is these four, so no wider panel was run for this change.

**Retraction.** Section 123.2's "casctanks ON then matches OFF: 9.2076 at 60 s" was
measured on the pre-merge branch. On the merged tree casctanks finds no incumbent
at 60 s under either rule (table above).

### 123.5 The aux-bound declines: a wide floor is admitted; poles inside the box are not (2026-12-04)

**Question.** Of the 51-instance open-box list, 14 were declined by the producer's
two aux-bound checks: no valid objective bound (9) or a lifted column with an
infinite bound on the clamped box (5).

**Entry experiment** (probe on `_Builder.new_aux`, recording each aux created with
an infinite bound and the node that made it, on the clamped box):
- 5 instances had **no** infinite aux. ex4_1_5, ex8_1_4, ex8_1_5, mhw4d and nvs16
  were refused by the #248 garbage-floor cap: the clamp at +-1e3 makes `x**4` and
  `x**6` aux ranges reach 1e12-1e18, so the finite floor is below -1e10. With the
  cap removed in the producer builds, 4 of the 5 are admitted (mhw4d declines
  elsewhere).
- 9 had infinite aux from a **pole inside the box**: `x * y**-1` and `r**-1` (ex8_4_5,
  ex8_4_6, ex8_6_1, wager, wallfix), `log` and products of them (like), `sqrt`
  (shiporig), a ratio (ex8_5_3, ex8_5_4). ex8_4_5 and ex8_4_6 are closed boxes
  (`no_open_side`): e.g. `0.01 + 0.1*x14 + x15` spans 0 on x14, x15 in [-0.29, 0.29].
  The clamp cannot help; the box contains the singularity. Of these, ex8_5_3,
  ex8_5_4, wallfix and wager also carry ratio terms and shiporig and wager
  trilinear ones, which the kernel declines separately.

**Fix for the first group.** `uniform_relax` records the refusal reason
(`_objective_bound_refusal`: `free_cost`, `inf_floor`, `garbage_floor`), and under
`DISCOPT_KERNEL_WIDE_FLOOR` the producer accepts `garbage_floor` only. A free cost
column or a -inf floor still declines.

**Measured.** Build-only scan of 472 instances (the in-repo corpus and 398 MINLPLib
instances), 214 of which reach the producer: 5 newly admitted, none lost. The open-box
three then reach the clamp cover and stop at `slab_unprovable`: outside the clamp,
`-2.1*x**4` and `x*y` have no finite LP floor, so ex8_1_5 is unchanged (ex4_1_5 and
ex8_1_4 already certify on the Python tree). The gain is on closed boxes. Panel
(`flag_onoff_corpus_panel.py --flag DISCOPT_KERNEL_WIDE_FLOOR`, 118 instances, 20 s,
jobs 2, load 3-11): certified 75 -> 75, 209 feasibility checks, route changed only on
ex4_1_2 (3.45 -> 1.43 s) and nvs16 (0.89 -> 0.41 s), same optima; SGM(wall+1) over
the 74 rows certified in both arms 0.991 (sd 0.118). The panel's one flagged row was
chenery `certification lost ON` at load 11.8: the flag never fires on chenery, and
both arms certify it at load 2 (2 runs each). **Graduated default ON.**

**The pole group is not fixed.** The kernel needs a finite bound on every lifted
column at the root. The Python tree instead carries a free aux column with its rows
dropped until branching makes the operand sign-definite. Giving the kernel the same
(an aux bound recomputed per node, vacuous rows while the operand box contains the
pole, branching on the operand's columns) is the general fix. All five instances
checked are uncertified on the Python tree at 60 s (ex8_4_5 bound 4.8e-5 against
3.07e-4; ex8_4_6 0 against 1.1e-3; ex8_6_1 -45 against -28.4; like and mhw4d no
bound), so the class has room to gain, but no experiment yet shows that the kernel
would close those gaps. (Built in section 123.7: ex8_4_5 now certifies; the others are blocked elsewhere.)

### 123.6 Trilinear products reach the native kernel; no target changes route yet (2026-12-04)

**Hypothesis.** The producer's trilinear decline (`rel.trilinear_map` in
`spatial_producer._attempt`) is the only thing keeping ex7_3_1, ex7_3_4 and mathopt3
(1-2 trilinear terms each) off the kernel, and the kernel needs a new term for them.

**What the code says.** The cold build has no trilinear envelope. `_fold_product`
lowers `x*y*z` to `t = x*y` (an intermediate aux) and `w = t*z`, two
`_emit_mccormick` calls, and each records a `bilinear_linform_specs` entry; the RLT
cube lift (`_lift_pair`) does the same. Both products are `BlfTerm`s the kernel
already regenerates per box, with `t`'s enclosure from its propagation.
`trilinear_map` is metadata for the Python tree's OBBT and separators (the
multilinear separator's arity cap of 4 means it never fires on a trilinear term).
The `DISCOPT_TRILINEAR=meyer|exact` tuning fields have no reader. So the second half
of the hypothesis is false: no new `EnvTerm` is needed.

**Entry experiment** (`tri_scan.py` and `entry_probe.py`, scratch). Scan: of the
in-repo corpus and 445 MINLPLib instances <= 300 vars/cons with a nonlinear function,
29 record a trilinear product and no higher-arity one (at the declared box, open
sides clamped as in #2422). The producer ran at the box the solver hands it (captured
in a 3 s solve), with the decline as shipped and with `trilinear_map` emptied. 6 go
from decline to admit: ex7_3_1, ex7_3_4, ex8_4_8_bnd, kport40, transswitch0009p and
transswitch0014p. In each, every trilinear output is a `BlfTerm` output. mathopt3
still declines: its `sin`/`cos` over x in [-1000, 1000] has no single curvature and
no `UniTerm`, which is separate work.

**Change.** `DISCOPT_KERNEL_TRILINEAR`: under it the decline is lifted, and each
trilinear output must be a claimed `BlfTerm` output in both builds, or the model
declines. Every other row of the lowering is still checked box-independent with the
fixed rows. Rust fixtures: the kernel's 8 rows for `min x*y*z + x` equal the build's
`_A_ub`/`_b_ub` exactly. 80,000 row-vs-true-point checks over 200 sub-boxes found none
cut, with `t`'s box either propagated or left at the root. Python: the kernel root LP
equals the cold-build LP, and on `max xyz s.t. x + 2y + z <= 4` the kernel and the
Python tree certify -32/27.

**Panel** (`flag_onoff_corpus_panel.py --flag DISCOPT_KERNEL_TRILINEAR`, 20 s, 2 jobs,
97 instances: the corpus plus the 29, load 9-11 from a concurrent session): 0 problems,
169 incumbent feasibility checks, certified 60 -> 61 (cvxnonsep_nsig30, no trilinear
term: run-to-run), none lost, SGM(wall+1) 0.995, total wall 875 -> 872 s. Rerun of 20
instances x 2 reps at load ~1 (the targets plus the rows in flight while a test
briefly swapped the producer file): 0 problems, 68 checks, 20 = 20 certified, SGM
0.988.

**Why no route changes at 20 s.** The solver traced at its own box, flag ON:

| instance | producer | outcome |
|---|---|---|
| ex7_3_1 | admit (clamped open box) | kernel certifies the clamp; a slab floor is below its bound, so the run is discarded (`bound_below_slab`); its incumbent is handed on: 1.1 -> 0.7 / 0.8 s |
| ex7_3_4 | admit (clamped open box) | slab floor unprovable (`slab_unprovable`); Python tree, same bound |
| kport40 | admit | unseeded-integer kernel trial finds no incumbent, discarded (`KERNEL_SEED_GATE_STATS` trial 1, declined 1) |
| ex8_4_8_bnd | decline | a `BlfTerm` claims != 4 rows (the #861 rule) at the presolved box |
| transswitch0009p/0014p | decline | probe and real builds differ in shape |
| mathopt3 | decline | `sin`/`cos` over a multi-period box |

**Verdict.** Cert-clean and neutral. Graduated default ON under bar 2(b) as a
prerequisite: no kernel route for a trilinear model exists without it, and each row
above names the follow-up that would use it (the slab cover's acceptance on ex7_3_1,
the seed trial on kport40). `=0` restores the decline. Not pursued here, for the next
session: `multilinear_map` (arity >= 4) is lowered by the same `_fold_product` chain,
so its decline is likely metadata too (bchoco06-08, nvs09, hmittelman, ex7_3_6,
autocorr_*, hadamard_* record one). That needs its own entry check.

### 123.7 Lifted columns at a pole reach the native kernel; ex8_4_5 certifies (2026-12-04)

**Question.** Section 123.5 left the pole group: the producer declines a model with
a lifted column whose real-box bound is infinite because its operand box holds a pole.
Can the kernel do what the Python tree does (an open aux, no rows while the operand box
holds the pole, rows once branching moves it off)?

**Entry experiment.** On ex8_4_5 with the denominators pinned positive (a sub-box,
col3 >= 0.1), the kernel certified in 2.3 s against 14.2 s on the Python tree, so the
kernel closes the gap once the rows exist. With a first version of the flag on the
full box, ex8_4_5 was admitted (16 sentinel columns) and certified on the kernel in
5.2 s (bound 3.06486e-4 <= bestdual 3.074847e-4); flag off it was uncertified at
60 s, bound 5.77e-5.

**Implementation** (`DISCOPT_KERNEL_POLE_AUX`):
- `uniform_relax`: under `keep_pole_shape`, an `_emit_1d` atom whose operand box
  holds a pole emits no row but holds its 4 slots (`_Builder.hold_pole_slots`), and the
  caller records it as a `UniTerm` (`held_pole_at`), so the probe and real builds keep
  one row shape and the kernel owns the atom. A curvature-free box is held only at a
  real pole (`t**p`, `p < 0`, over a base straddling 0: `_emit_1d(pole=)`, passed by
  `_build_power` and `_factor_value`) or an open base. `log`/`sqrt` whose operand
  crosses the domain edge hold and record in `_build_call`.
- `spatial_producer`: such a column is admitted when it is a claimed term output and
  every real-box row is finite; it carries the `1e20` sentinel. `_uni_root_ok` admits
  a root base that reaches the pole or the domain edge.
- `spatial_kernel.rs` `assemble_lp_rows`: `open_box` reads `|v| >= 1e20` as an infinite
  bound before the envelope generators run. Without it, a McCormick row over a
  sentinel factor has finite-looking coefficients (the CLAUDE.md `INF` trap): the
  Rust test `sentinel_factor_builds_no_mccormick_row` builds 4 such rows on the old
  code. `univariate_form_rows` already emits nothing at a non-finite endpoint or an
  undefined curvature.

**Three defects found on the way and fixed.** The first two before the panel:
1. An odd power over a straddling base held 4 slots and then took its two-piece hull
   (2 rows + 2 placeholders): 8 slots per atom, ex8_6_1 real build 1350 rows against
   the probe's 1170. The hold now fires only at a pole.
2. The first hold fired on *any* curvature-free box (a straddling `sin`, a fractional
   power below 0). It recorded the atom, and the root check then declined it, where
   the legacy build left a bounded interval floor: deb10, ex14_1_4, mathopt4 and prob10
   lost admission in the first scan. Restricting the hold to a real pole or an open
   base restored all four.
3. After the panel, with the default ON, smoke's
   `test_negative_power_of_lifted_sum_solves` (`(x + y)**-0.5 <= z`, optimum next to
   the pole) hit `node_limit` at 100,000 nodes, bound 0.987 against 1. The Rust aux
   enclosure `affine_pow_aux_bounds` returned `(-inf, inf)` for any negative power of
   a base box holding 0, so a node box at the corner left `w` unbounded below at every
   depth and was never pruned. It now gives the one-sided enclosure
   (`neg_pow_pole_bounds`: `[t_hi**p, +inf)` on `[0, t_hi]`, the `_neg_pow_touching_zero`
   rule, and for a non-integer `p` over any box reaching `t <= 0`, since `t**p` is real
   only for `t > 0`): 0.37 s, optimal. Rust test
   `neg_pow_pole_bounds_contain_every_true_point` (over 10,000 true points on 36 boxes).
   The change reaches only pole-admitted models (a straddling negative power declined
   at the root before), so the panel was re-run on the 8 newly admitted instances x 2
   reps: 0 problem rows, 32 feasibility checks, certified 6 -> 8 (ex8_4_5 both reps),
   none lost, the same rows as before.

**Measured.** Build-only scan, 484 instances (the in-repo corpus and MINLPLib), 233
reach the producer: 8 newly admitted (ex1224, nvs09, st_e29, ex8_4_5, ex8_4_6;
ex8_6_1, least, shiporig on the clamped open box), 0 lost. Panel
(`flag_onoff_corpus_panel.py --flag DISCOPT_KERNEL_POLE_AUX`, in-repo corpus plus the
8, 79 instances x 2 reps, 20 s, jobs 2, load 2.7-6.7): 0 problem rows, 284 incumbent
feasibility checks, certified 114 -> 116, none lost.

| instance | ON vs OFF (both reps) |
|---|---|
| ex8_4_5 | certifies on the kernel, 4.9 s; OFF uncertified at 20 s (bound 1.4e-5) |
| ex8_4_6 | kernel, bound stays at 0 (OFF 0); uncertified both arms |
| ex8_6_1 | clamped spec builds, but the #2422 slab cover cannot accept: the slab floor can never beat the root floor (-45, the sum of the pair-energy minima). Python tree, unchanged |
| least, shiporig | admitted at build, unchanged at 20 s |
| nvs09 | kernel, 1 node, 10.4 s against 5.6 s: 9.7 s is the kernel seed's sub-NLP integer enumeration (431 sub-NLPs) |
| ex1224, st_e29 | kernel, 1.5-2.0 s against 0.8-1.0 s, the same seed cost |

SGM(wall+1) over the 114 rows certified in both arms 1.019 (sd 0.104); total wall
1065 -> 1044 s. **Graduated default ON** (measurably helpful: a certificate gained on
both reps, no certificate lost, no broad regression). `=0` restores the decline.

**Not fixed here.** like, ex8_5_3 and ex8_5_4 decline at `_bound_usable`: the cost
sits on a pole aux (`free_cost` refusal), so the root LP may be unbounded; admitting
that needs the kernel to treat an unbounded node LP as bound `-inf` and branch, which
is its own soundness question. wallfix still declines (section 123.5 names its ratio
terms; not re-traced here). The seed cost on nvs09/ex1224/st_e29 is the kernel seed's
bracket enumeration over the free integers (`_native_kernel_seed_candidates`): on
nvs09 it runs 431 sub-NLPs (9.7 s) before a kernel solve that closes at the root in
0.01 s. Why it does not stop sooner is not yet traced; it applies to any integer
model on the kernel route, not only to pole models.

### 123.8 The rest of #2421's probe/real declines: nine admission flags; #2422 closes on its slab measurement (2026-12-05)

**Question.** Section 123.7 left #2421's tail: models whose probe and real builds differ
in row shape for reasons other than a pole column. What does each need, and what does
the clamp-and-slab cover (section 123.1) leave of #2422?

**Attribution.** Each of #2421's 84 instances was traced to the first row whose probe
and real builds differ (`rowdiff`/`shapediff`, a 30 s capture for the 8 whose root probe
needs it). Every reachable instance falls into one of these classes. Each class has its
own flag, so each admission can be attributed (`test_2421_kernel_admission_flags.py`
turns them on one at a time):

| flag | class | mechanism | probe |
|---|---|---|---|
| `DISCOPT_KERNEL_RATIO` | a quotient of originals (`ratio_map`) | the cold build already lowers it to `y**-1` (a `UniTerm`/`AffinePow`) and a McCormick `BlfTerm`; the decline treated metadata as a row. Each registered output must be a claimed `BlfTerm` output in both builds | wallfix |
| `DISCOPT_KERNEL_XLOGX` | `x*log(x)` (entropy) | new kernel atom `Univariate::XLogX` (code 9): convex, secant and tangents per box; the call builder records the presolved `entropy` node too | ex8_5_3 |
| `DISCOPT_KERNEL_POLE_COST` | objective cost on a pole column (`free_cost`/`inf_floor` refusal) | the root LP may be unbounded; the tree already reads an unbounded node LP as `Undecided` and branches (`verdict_for`), and node propagation bounds the column once the operand leaves the pole | ex8_5_3 |
| `DISCOPT_KERNEL_BLF_ROWS` | a model row over exactly a product's support (#861) | claim the 4 rows `_emit_mccormick` appended (`blf_emit_rows`), not every row on the support; the rest stay fixed rows and pass the box-independence check | contvar |
| `DISCOPT_KERNEL_BLF_HOLD` | a McCormick row over an open factor bound; a monomial payload past `_BIG` | the build holds the slot (`blf_held_rows`); the kernel's `BlfTerm` emits nothing over an open bound (`open_box`), and `monomial_rows_dropping_big` drops what the cold build drops | heatexch_gen1/2, ex8_1_3 |
| `DISCOPT_KERNEL_EXP_RANGE` | `exp` base past `t = 40` | the cap was a margin on the `_BIG` row drop, which the kernel applies per row; the admission test is now `|c| exp(t_hi) < 1e18` | contvar |
| `DISCOPT_KERNEL_CURV_HOLD` | `sin`/`cos` over more than one curvature region | hold the 4 slots and record the `UniTerm`; the kernel emits no row until branching narrows the operand | mhw4d, ex8_1_2 |
| `DISCOPT_KERNEL_ABS_FORM` | `|t|` of a multi-column affine form | new atom `Univariate::Abs` (code 10): the two tangents are box-independent fixed rows; the kernel regenerates the secant | primary |
| `DISCOPT_VAR_POWER_ODD_HULL` | `x**n` (odd `n >= 3`) over a box straddling 0, reached through `_relax_var_power` | the two-piece hull `_build_power` already gives `x**3` written as a power; before, the same monomial got only the interval floor by this path (ex8_1_3: 18 atoms). Bound-changing: on `x**3*y`, `x in [-2, 1.5]`, floor -16.0 -> -10.5625 (true minimum -9.75) | ex8_1_3 |

**A tenth flag, retired.** `DISCOPT_KERNEL_LIFT_ATOMS` claimed an atom the default build
lifts to an exact convex OA aux (`lift_certified_cols`, `sqrt` of a sum of squares) as a
plain `UniTerm`. The kernel's secant/tangent rows are looser than the lift: on the
10-flag panel tspn05 lost its certificate on both reps (OFF optimal, 21 nodes, 2.1 s;
ON `time_limit` at 20 s, 23,436 nodes, bound 191.089 vs 191.255). **Retraction:** an
earlier note in this work said tspn05/tspn08 were unaffected by this flag; that was
measured before `DISCOPT_KERNEL_BLF_ROWS` let tspn05 reach the check, and it is wrong
with both on. The flag and its code were deleted (bar 1, a certification loss); the
decline stands. The instances it admitted (nvs05, nvs22, eq6_1, ex8_6_2, maxmin, the tspn family, contvar's clamped box) need a
kernel term for the convex lift itself, not the generic atom.

**A defect found on the panel and fixed.** With `CURV_HOLD`, ex8_1_2 hit the 100,000-node
limit at bound -1.553 (OFF: optimal, -1.07093). The `cos` term was
held while its operand box spans more than one curvature region, so the kernel emitted no row for it and its aux kept the `[-1, 1]` enclosure; the branching rules scored the term by its gap at the LP point and kept splitting other columns, never the operand that would give the term rows. `spatial_tree.rs` `uni_branch_gap` now scores a `Sin`/`Cos`
`UniTerm` with no curvature on the node box as an infinite gap, so its operand is split
first (both in the legacy rule and in `spatial_score_pick`). ex8_1_2 with the flag:
optimal, -1.07086, bound -1.07096, 2,065 nodes, 0.6 s.

**A second defect, found by smoke after graduation, and fixed.** #2192's reproducer
(`k ((x - 1)**2 / (k (1 + x**2))) + 0.5 x`, `k = 2**-1000`) hit `node_limit` at
100,000 nodes, bound -1.5 vs optimum 0.1, under `BLF_HOLD`. The aux `1/(k (1 + x**2))`
is >= 1.07e300 on every box: finite, but past the `1e20` sentinel, so the kernel reads
it as open at every node, no envelope over it ever forms, and branching cannot change
that. The producer now declines a spec with a column whose whole interval lies past the
sentinel (`global_lo >= 1e20` or `global_hi <= -1e20`); a wide interval that only reaches
past it (`x**8` over `[-1e3, 1e3]`) still admits, since branching narrows it. The
reproducer certifies 0.1 in 3 nodes on the Python tree again
(`test_a_column_wholly_past_the_sentinel_declines`). The other five smoke failures were
the opt-out arms of earlier tests that a new flag now also admits by a second route; each
now pins that flag off too: nvs14 (`BLF_HOLD`, 3 -> 1 node, same certified objective),
the straddling odd power with `ODD_POW_HULL=0` (`BLF_HOLD` holds the hull's slots; 16
box/exponent variants solved on both engines, all agree, bounds valid), `x*y == 2` with
`BLF_FULL_SUPPORT=0` (`BLF_ROWS`), and two pole-in-box models (`POLE_COST`).

**Build-only scan** (484 instances, the in-repo corpus and MINLPLib, every flag off vs on,
60 s cap per build, the second run after the retirement and the sentinel decline): 247
never reach the producer (another route takes them, or the capture times out); of the
237 that do, 169 are admitted either way, 53 are newly admitted, 15 still decline with
every flag on, and 0 are lost (admitted with the flags off, declined with them on). A first scan with
`LIFT_ATOMS` also on admitted 66; the 13 it alone admitted (nvs05, nvs22, eq6_1,
ex8_6_2, maxmin, contvar on its clamped box, tspn05/08/10/12/15 and two that timed out at
capture on the second run) went with the retirement.

**Panel** (`flag_onoff_corpus_panel.py --flag <the nine>`, in-repo corpus plus the 55
admitted instances outside it, 129 instances x 2 reps, 20 s, jobs 3): 0 problem rows, 476 incumbent
feasibility checks, no certificate lost on any row. Certified rows 154 -> 174:

| instance | OFF (rep 0 / rep 1) | ON |
|---|---|---|
| ex6_1_1, ex6_1_3, ex6_2_6, ex6_2_8 | uncertified at 20 s | native kernel, optimal in 1.2-5.4 s |
| ex8_5_2, ex8_5_5, ex8_5_6 | uncertified at 20 s | native kernel, optimal in 0.9-7.0 s |
| inscribedsquare01, inscribedsquare02 | uncertified at 20 s | native kernel, optimal in 1.4-6.3 s |
| ex6_1_4, ex8_5_4 | optimal at 15.0 / 16.6 s on one rep, uncertified on the other | optimal in 0.5-1.7 s |
| parallel | incumbent 924.2956, bound -57,563 | incumbent 924.3811, bound 924.125, uncertified at 20 s (it certified on the 10-flag run) |
| ex8_1_2 | optimal, 1.5 / 2.1 s | optimal, 0.6 / 0.9 s (the `uni_branch_gap` fix) |
| minlphi | optimal, 0.9 / 1.3 s | optimal, 3.6 / 5.1 s (kernel route) |

Over the 154 rows certified in both arms, SGM((ON wall + 1)/(OFF wall + 1)) 0.882
(sd of the log ratio 0.436); total wall 2407 -> 1895 s; load 0.1-7.4 (4 cores, jobs 3).
The run was cut by a container restart at row 152; the 106 instances without a second
repetition were re-run as their own panel, so every instance has 2 rows. heatexch_gen1/2,
mhw4d and wallfix are open-box models: the producer now builds their clamped spec, and
the run still ends on the Python tree, so the #2422 slab cover did not accept it (mhw4d:
none of its 10 slab LPs gives a floor; the others not traced here). contvar is admitted
on its full box but declines on its clamped one (the `lift_certified_cols` decline, see
`LIFT_ATOMS` below).

**Graduated default ON**, all nine (bar 1 clean; bar 2 measurably helpful: 9 instances
gain a certificate on both reps, none lost, no broad slowdown; minlphi is the one slower
row, 4x on both reps, still certified). Each keeps its `=0` opt-out, which restores the
decline.

**#2422.** Section 123.1's cover accepts a clamped kernel bound only when every slab's LP
floor beats it. Measured on the 24 open-box instances the cover still declines (one
relaxation LP per open side, 339 slab LPs, 20 s each, against the MINLPLib optimum):
3 pass the slab test (ex9_1_1, ex9_1_5, ex9_1_8; what declines them is elsewhere and
not traced here), 8 can never (the slab floor is below the optimum, so no single-LP slab
rule closes them: ex7_3_4, ex7_3_5, ex9_1_2, ex9_2_5, hybriddynamic_fixedcc, prob07,
water4, waterx), and 13 have at least one slab whose LP gives no floor (unbounded or
undefined: demo7, ex4_1_5, ex8_1_4, ex8_1_5, ex8_1_3, feedtray2, hybriddynamic_varcc,
launch, mhw4d, prolog, shiporig, water, waterz). The issue's kill criterion is met: no
root-bound inference over slabs admits the remainder; what remains needs branching on
the open sides, which the Python tree already does. #2422 closes on this measurement.
