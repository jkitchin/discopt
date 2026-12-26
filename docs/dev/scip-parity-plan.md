# SCIP parity plan: solved-instance count on MINLPLib at 30 s

Status: draft for the loop, 2026-12-10. Measured on `v0.15.0`, `main` at five commits
after it, and `d899cbc76` (HEAD, #2507 graduated). SCIP is pyscipopt's bundled SCIP,
one thread, `limits/gap=1e-4`.

Goal (owner): discopt solves at least as many MINLPLib instances as SCIP at a 30 s
per-instance limit. "Solved" means status optimal with the objective within
abs 1e-6 / rel 1e-4 of the `minlplib.solu` reference, or infeasible where the
reference is `=inf=`. A wrong answer is never worth a solved one (CLAUDE.md §1).

This file is loop-executable. One iteration takes one item from §4, follows the
protocol in §0, and writes its outcome into §5 (scoreboard) and §6 (falsification
log) in the same PR. Run data never enters the repo; numbers go into this file's
prose and the PR description.

## 0. Loop protocol

**Owner requirement (2026-12-10), binding on every iteration.** Each iteration must
show newly solved instances, by general means:

- **Show a solve-count gain.** An item counts as done only when its PR shows at
  least one instance that goes from not solved to solved. Measure it on the
  item's property-selected set, flag ON vs OFF (or before vs after), at 30 s and
  two repetitions per arm. Solved means solved in both ON repetitions and in
  neither OFF repetition, scored against `minlplib.solu`. Each newly solved
  incumbent must pass `verify_point` on a fresh parse.

  An item that is sound but converts nothing is not done. Record it in §6 and
  either retire it or keep it as a documented prerequisite (CLAUDE.md §5 bar 2).
  Then move to the next item. The only exception is SP-0, which is the
  measuring stick; ship it with the first item that uses it.
- **Keep the mechanism general.** The change must fire on a structural property
  of the model (row types, integrality, curvature, route, measured phase
  timings), never on an instance name, family name, dimension, or any constant
  fitted to one instance. Before opening the PR, grep the diff for every instance
  name in §1. A hit outside tests, docs or comments blocks the PR.

  The gain must appear on the property-selected set, not on a hand-picked list.
  If the instances it converts all share one family prefix, re-check that the
  selection rule and the trigger condition are structural. State in the PR the
  structural property the change keys on and how many instances outside the
  converted family it fires on.
- **Report the net change.** Every PR states the net solved-count change: newly
  solved minus newly lost on the selected set and on the protect panel (§0 step 7).

Each iteration, in order:

1. **Pick.** Take the first item in §4 whose status is `open` and whose
   prerequisites are `done`. Execution order: SP-0, SP-1, SP-2, SP-3, SP-4,
   SP-5, SP-7, SP-8, SP-9, SP-10, SP-11, SP-6, SP-12, SP-13 (SP-6 moved last
   after the oracle probe in §1.5 capped its gain; SP-12 and SP-13 were drawn
   from the 2026-12-13 SP-0 row). If SP-0 has not
   run on the current `main`, run SP-0 first.
2. **Re-check relevance.** Re-read the item against the current tree and the
   scoreboard. Run the item's selection rule on the newest SP-0 data. If the
   selected set is smaller than the item's `min set` value, mark the item
   `stale`, record why in §6, and pick the next one. Do not build.
3. **Entry experiment.** Run the item's entry experiment on real corpus
   instances before writing implementation code. End every probe with an
   executed-comparison count and a non-zero exit when the count is zero
   (CLAUDE.md §6). Assert `discopt.__file__` and a marker string of the build
   under test (§8). Check `uptime` first; at most 3 solver processes on this
   4-core machine, each with `RAYON_NUM_THREADS=1`.
4. **Kill or go.** If the kill criterion fires, mark the item `falsified`, write
   the measurement into §6 and into `docs/dev/performance-plan.md` in its house
   style, and stop the iteration. Do not rescue a killed item by loosening its
   criterion.
5. **Build.** Feature branch, one item per PR. Bound-changing work goes behind a
   `DISCOPT_*` flag, default OFF, with a row added to
   `docs/dev/flag-retirement-audit.md` in the same PR. A regression test that
   fails before and passes after is required. A bug found while building is fixed
   in the same PR.
6. **Verify.** Use the regime the item names:
   - *Bound-neutral*: `node_count` and certified `objective` exactly unchanged on
     a certifying panel. Any drift means the change is wrong.
   - *Bound-changing*: differential bound test on fixed boxes (new bound >= old
     bound and <= true box optimum), feasible-point sampling (no valid point
     cut), then the flag panel:
     `python -u discopt_benchmarks/scripts/flag_onoff_corpus_panel.py --flag <FLAG> --solu <minlplib.solu> --time-limit 30 --jobs 3 --max-load 3.5 --out <scratch>/<flag>.jsonl`
     Both bars: cert-clean (`incorrect_count = 0`, no bound above its reference,
     no certified instance regressing to uncertified, incumbents
     feasibility-verified) and not harmful (no broad regression in nodes, wall or
     bound beyond run-to-run spread).
   - Always: `pytest -m smoke`,
     `pytest -m slow python/tests/test_adversarial_recent_fixes.py`, and
     `cargo test -p discopt-core` when Rust changed. `maturin develop --release`
     from the repo root after any change under `crates/`.
7. **Protect gate.** Run the protect panel (SP-0 step 3). No instance on the
   protect list may go from solved to not solved in both of two repetitions. One
   such loss blocks the graduation until explained.
8. **Graduate, retire or keep.** Three outcomes only (CLAUDE.md §5). A flag that
   passes both bars goes default ON with its `=0` opt-out. A flag that is
   unsound or harmful is deleted with its implementation in one PR.
9. **Record.** Update §5 and §6 here, set the item's status, and state in the PR
   whether the item is finished. Then run SP-0 if a flag graduated.

Stop and escalate to the owner, without building, when:

- any run shows a wrong answer (optimal or infeasible contradicting the
  reference, or a dual bound crossing a proven optimum) on either arm,
- a done criterion can only be met by weakening a validation, a fallback, a
  certificate guard or a tolerance,
- an item needs a hardcoded instance name or shape to show its gain,
- an entry experiment contradicts a number in §1 by more than the run-to-run
  spread (re-measure §1 first; the measurement wins),
- two consecutive items are falsified with no solved-count gain (the bucket
  model in §1 is then wrong and needs re-deriving before more work).

Rules that hold for every item:

- Select instances by a measured property (route, integrality, node count, gap,
  phase wall), never by name. Names in this file are gate probes and evidence.
- Never propose something §7 lists as falsified without new evidence that
  addresses the recorded reason.
- A timing claim needs a load gate, an interleaved A/B and a spread.
- Do not write an issue-closing keyword next to a negation.

## 1. Gap decomposition (measured)

### 1.1 Corpus totals, 1609 instances, 30 s

| solver | solved | feasible, not certified | no result | wrong |
|---|---|---|---|---|
| SCIP | 790 | 619 | 193 | 7 |
| discopt v0.15.0 | 682 | 720 | 207 | 0 |
| discopt main (5 commits later) | 679 | 710 | 220 | 0 |

SCIP's 790 includes 6 where its point beats the `.solu` reference. SCIP's 7 wrong
answers: emfl050_5_5, st_qpc-m3b, glider50, glider100, glider200 (false
infeasible), ex8_5_3, ex8_5_4. The run-to-run edge between two discopt builds is
about 5 instances (5 solved only on v0.15.0, 2 only on main).

| split (v0.15.0) | count |
|---|---|
| both solve | 620 |
| SCIP only | 170 |
| discopt only | 62 |
| neither | 757 |

Net deficit: 108. Parity needs a net +108 while keeping the 62.

On HEAD `d899cbc76` the 170 were re-run with route recording: 3 now solve
(kan_peaks_h1_n2_g3, t1000, wastewater15m1), 0 wrong, 0 errors. That is inside
the run-to-run edge; treat the 170 as current.

### 1.2 The 170 by failure mode

- **A. No feasible point (26).**
  - 20 have a bound: 17 gastrans582 variants, carton9, crudeoil_lee4_05, wager.
  - 4 have neither: arki0003 (error), ibs2, watercontamination0202,
    watercontamination0303.
  - 2 are reference-infeasible and not proven: ex7_3_6, gastrans582_freezing27.
- **B. Incumbent optimal, bound open (49).** 46 with a finite bound short of the
  optimum, 3 with no bound.
- **C. Incumbent suboptimal, bound open (86).** 80 with a finite bound, 6 with
  none.
- **D. Incumbent suboptimal, bound already at the optimum (9).** crudeoil_lee1_06,
  kan_peaks_h1_n2_g24, kan_peaks_h1_n2_g3, maxcsp-geo50-20-d4-75-36, maxmineig2,
  pooling_foulds3stp, pooling_foulds4stp, pooling_foulds5stp, sssd15-06.
- **E. Killed or crashed (1).** arki0003, counted in A.

Problem type: MBNLP 49, MBQCP 35, MINLP 31, NLP 17, MBQP 13, QCP 11, BQP 6.
Convex 65, nonconvex 105.

The deficit is dominantly dual-bound closure. In bucket C (80 with a bound) the
median dual gap is 16.1% and the median primal gap 2.4%; the primal gap is the
smaller one on 59 of 80. In bucket B (46) the median dual gap is 16.2%. The dual
gap is under 1% on 12 of C and 11 of B.

It is mostly not raw speed. At 45 s, 23 of the 170 solve (13.6%). SCIP's wall on
the 170: median 10.9 s, 14 within 1 s, 39 within 5 s, 115 within 15 s. On the
620 both solve, the shifted geometric mean wall ratio discopt/SCIP is 2.45
(medians 2.05 s vs 0.57 s); discopt is more than 5x slower on 131 and more than
5x faster on 4.

### 1.3 The 170 by route on HEAD (route x integrality x bucket)

- **`mip-nlp/lp_nlp_bb`** (convex route, in-house lazy master): 64, all with
  integer variables. 15 in B, 49 in C. 10+ "did not certify, fell back to the
  default path".
- **`native-spatial`** (Rust kernel): 49, 34 integer and 15 continuous. 2 solve,
  1 has no point, 19 are in B, 29 in C or D. (These sum to 51, not 49; one of
  the counts is off and was not re-measured.)
- **`spatial-bb`** (Python tree): 41, 27 integer and 14 continuous. 21 with no
  point (18 gastrans: root takes 18-20 s, then 3 nodes); 31 of 41 finish with
  <= 20 nodes.
- **`highs-milp`**: 7, all integer. All return at about 20 s with "HiGHS
  kTimeLimit", 10 s unused (cause measured in §6 SP-1: the #844 reserve).
- **`native-milp`**: 3, all integer. edgecross20-040, lop97icx, tln6.
- **No route recorded**: 4, all integer. ibs2, johnall, watercontamination0202
  and 0303; walls 36-41 s.
- **`local-nlp`**: 1, continuous. arki0003.
- **`convex-nlp`**: 1, continuous. emfl050_3_3, iteration limit at 29 s.

Other measured facts used below:

- 50 of 170 finish with <= 20 nodes; root time exceeds 10 s on 33.
- Root gap closed by the tree: native-spatial median 0.48; spatial-bb median 0.00.
- Convex route families: rsyn*m (14) end with dual gaps 16-63% after 500-3000
  nodes, where SCIP certifies in 200-2300 nodes; p_ball_*_m (8) have the bound
  stuck at about 0 (dual gap 1.0), all fall back; fo7/m7/no7 (11) end at dual gap
  10-30% where SCIP needs 6.5k-45k nodes at about 1800 nodes/s against the
  master's about 300 nodes/s; batchs (4) end at 0.6-1.7%; squfl (8), slay (5),
  clay (3), portfol (3), sssd (2), pedigree (2), flay04h, stockcycle,
  syn40m04m, tls4.
- Early uncertified exits with time left: alkyl 1.4 s (certificate withdrawn at
  gap 1.0014e-4 against tolerance 1e-4), ex8_5_1 6.2 s (withdrawn), maxmineig2
  6-7.6 s (tree exhausted, incumbent misses the exit gate by 1.857e-05 while the
  bound equals the optimum).

### 1.4 What SCIP's components are worth on this set (measured)

26 of the 170, chosen by rule (SCIP wall <= 20 s, discopt had a point, every 4th
convex and every 5th nonconvex by name), 30 s, one SCIP component family off:

- Default: 26 of 26.
- All separators off (`setSeparating(OFF)`): 10 (convex 4 of 12, nonconvex 6
  of 14).
- All heuristics off: 20.
- OBBT off: 25.
- Symmetry off: 26 (2 instances 2-4x slower).
- Conflict analysis and restarts off: 25.

Without separators SCIP's node counts grow 10-100x (rsyn0805m04m 601 to more
than 28956, stockcycle 90 to more than 36979, tln6 10 to more than 148402).

Then on the 16 cut-dependent ones, one separator family off at a time:

- **Aggregation, c-MIR, flow cover, knapsack cover off: 14 of 16.**
  chp_shorttermplan1a and rsyn0830m02m lost; squfl020-050 5 s to 29 s;
  blend721 11 s to 23 s.
- **Gomory, GMI, strong-CG off: 16.** slay08h 11 s to 21 s.
- **Implied bounds, clique, zero-half, MCF off: 16.** None lost or slowed.
- **RLT, minor, intobj, closecuts, eccuts off: 13.** crudeoil_pooling_ct4,
  powerflow0009r and tln6 lost.
- **Constraint-handler separation off** (linear, knapsack, setppc, varbound,
  ...): **16.** None lost or slowed.

Reading: cuts as a whole are the largest SCIP component here (16 of 26 depend on
them), but no single family carries it. The families are redundant with each
other. The aggregation/MIR family and the RLT/minor family are the two whose
removal loses instances. A plan that ports one separator and expects the full
effect is wrong; the lever is a working cut loop with several families.

### 1.5 Oracle-incumbent probe (is the primal side the limit?)

SCIP's optimal point was injected as discopt's early seed after `verify`, 30 s,
on 46 SCIP-only instances from the kernel and Python-tree routes. 41 seeds
verified (4 failed verification, 1 has no SCIP point). With the optimum in hand
from the first second, **5 of 41 certify**: pooling_foulds3stp 8.6 s,
pooling_foulds4stp 16 s, pooling_foulds5stp 22 s, wastewater05m2 17.6 s, tln6
16.6 s. The other 36 end with the bound still open: sfacloc2 x4 at dual gap
51-98%, edgecross x2 at 74-85%, carton7/9 at 63-70%, chp_shorttermplan1a 25%,
lop97icx 17%, unitcommit2 15%, eniplac 8%, blend and crudeoil_pooling at 3-7%,
crudeoil_lee1 x4 at 0.31%, crudeoil_lee4_05 at 0.03%.

Reading: on these two routes a perfect primal heuristic is worth about 12% of
the bucket. The bound is the limit, and it is far off on the facility-location,
edge-crossing and carton families.

### 1.6 Instances discopt solves and SCIP does not (protect list, 62)

alkylation, ann_compressor_tanh, ann_fermentation_tanh, ann_peaks_tanh, arki0019,
arki0020, arki0021, ball_mk4_10, chem, cvxnonsep_nsig20, cvxnonsep_nsig30,
cvxnonsep_nsig40, cvxnonsep_pcon40, cvxnonsep_psig30, cvxnonsep_psig40, ex1252,
ex6_1_1, ex6_1_3, ex7_2_1, ex8_5_3, ex8_5_4, ex8_5_5, fin2bb, kall_circles_c7a,
kall_circlespolygons_c1p12, kall_diffcircles_8, kall_diffcircles_9, korcns,
kriging_peaks-full050, kriging_peaks-full100, kriging_peaks-red010,
kriging_peaks-red020, kriging_peaks-red030, kriging_peaks-red050, ndcc12persp,
portfol_roundlot, rsyn0815m03hfsg, rsyn0815m04hfsg, rsyn0820m02hfsg,
rsyn0830m02hfsg, rsyn0840m02hfsg, smallinvDAXr1b150-165, smallinvDAXr1b200-220,
smallinvDAXr4b150-165, squfl015-060, sssd12-05persp, sssd15-04persp,
sssd18-06persp, sssd20-04persp, sssd25-04persp, st_e36, st_qpc-m3b, syn20m03hfsg,
syn20m04hfsg, syn30m04hfsg, syn40m02hfsg, syn40m03hfsg, syn40m04hfsg, tricp,
tspn05, tspn08, tspn10.

SCIP on these: feasible 52, no result 7, wrong 3. Types: NLP 21, MBNLP 16,
MINLP 8, MBQCP 6, QCP 5. Fourteen are fragile (discopt wall above 20 s):
cvxnonsep x6, ex8_5_4, fin2bb, kriging_peaks-full100, ndcc12persp,
rsyn0815m03hfsg, squfl015-060, syn40m04hfsg, tspn10. A change that adds root
work to the convex route or the kernel puts these at risk first.

The list is regenerated by SP-0, not maintained by hand. It is printed here so a
reader can see what kind of instance it holds.

### 1.7 Near misses that neither solver solves (19, gap under 1e-2)

hhfair, kriging_peaks-red100, pooling_digabel19, squfl020-150persp,
sssd15-06persp, sssd15-08, sssd15-08persp, sssd16-07persp, sssd18-08,
sssd18-08persp, sssd20-08, sssd20-08persp, sssd22-08, sssd22-08persp, sssd25-08,
sssd25-08persp, ex7_2_3, waterund01, waterund11. The sssd family sits at gap
3e-4 to 2e-3. These count toward the goal as well as SCIP-only ones do, because
the goal is a count.

## 2. Levers, ranked by expected solved-count gain per unit cost

Expected gains are estimates, not measurements. Each is a range with the
reasoning stated; the entry experiment is what turns it into a number.

Each entry gives the bucket it draws from, the expected gain and the cost.

1. **Budget and exit defects (SP-1, SP-2, SP-3).** 7 on `highs-milp`, 3 early
   exits, 6 with no search. Estimated 5-10, low cost (days). **Measured at
   about 0** (§6: SP-1 and SP-3 falsified, SP-2 stale).
2. **Convex-route master bound: cut loop strength (SP-4).** 64 on
   `lp_nlp_bb`. 10-20, medium.
3. **MIP cut separation in the native spatial kernel (SP-5).** 34
   mixed-integer on `native-spatial`. 8-15, high. **Measured at about 0** (§6:
   SP-5 falsified; SP-7 moves no instance to the kernel).
4. **Python-tree instances: kernel admission and root cost (SP-7, SP-8).** 41
   on `spatial-bb`. 5-12 (0-17 more if gastrans yields), medium to high.
   **Measured at about 0** (§6: SP-7 falsified; SP-8 falsified, no setup
   phase holding half the wall on 15 of 16 rows probed).
5. **p_ball family bound (SP-9).** 8. 4-8, cost unknown until diagnosed.
   **Measured at about 0 for this item's mechanism** (§6: SP-9 falsified; SP-4
   already moved 1 of the 8).
6. **Time to first node and constant factors (SP-10).** 23 that convert at
   45 s; overlaps the others. 6-12, medium.
7. **sssd last-mile gap, beyond SCIP (SP-11).** 2 SCIP-only + 13 neither.
   5-10, medium.
8. **Primal completion where the bound is already there (SP-6).** 9 in bucket
   D; oracle ceiling 5 of 41. 3-6, medium.

Sum of midpoints, after discounting overlap between rank 6 and the rest: about
55-80 as first estimated, about 50-70 with rank 1 at its measured 0. The
deficit is 108. This plan as measured does not reach parity unless
most levers land in the upper half of their range. §8 says where the rest would
have to come from.

### 2.1 What SCIP does and what discopt has, per lever

**Rank 1, budget and exit defects.**
SCIP: one time budget, one search, stops at the limit.
discopt: the pure-MILP route runs a HiGHS primary and a presolve-free
cross-solve (`solvers/lp_milp_highs.py`, `PRESOLVE_CROSS_BUDGET_FACTOR`,
`PRESOLVE_CROSS_MIN_BUDGET`, `_cross_check_presolve`, #1634/#1655/#1920); all 7
SCIP-only instances on that route return at about 20 s of 30. That 20 s exit is
not the cross-solve: `Model.solve` withholds the 35% #844 `lp_spatial` fallback
reserve, and HiGHS has no #917 reclaim point (measured, §6 SP-1). The certificate
guard (`solver.py`, `_recertify_gap_closed`, #1383) and the exit gate
(`_passes_exit_gate`, #1659) withdraw a result and return with time left. Both
guards are correct and stay; what is missing is using the remaining time.

**Rank 2, convex-route master bound.**
SCIP: LP-based branch and cut with gradient cuts from the nonlinear handler,
plus the full MIP separator set on the linear part (aggregation/c-MIR
`Marchand2001`, flow cover, knapsack cover, Gomory, implied bounds, clique,
zero-half), restarts, conflict analysis `achterberg2007conflict`, reliability
branching `Achterberg2005`; described in `Bestuzheva2023`, `Vigerske2018`.
LP/NLP-BB itself is `Quesada1992`; OA is `Duran1986`.
discopt: `solve_lp_nlp_bb` on the in-house lazy master
(`solvers/milp_simplex.py`), root cuts from `_lazy_root_cut_kwargs`
(`DISCOPT_MILP_LAZY_ROOT_CUTS`: 500 cuts, 50 rounds; Gomory, knapsack cover and
c-MIR, per §6 SP-4), with
`DISCOPT_MILP_CUT_LP_LAZY`, `DISCOPT_MILP_LAZY_HEUR`,
`DISCOPT_LP_NLP_BB_MASTER_PRIMAL`, `DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD`. The Rust
side has `lp/cmir.rs`, `lp/cover.rs`, `lp/gomory.rs`, `lp/mir.rs`,
`lp/cut_select.rs` and the HiGHS port `lp/highs_cutgen/` (`separators.rs`,
`clique.rs`, `modk.rs`, `vbound.rs`). Not measured yet: how much of the root gap
the master's cut loop closes against SCIP's on the same instance. That is the
entry experiment.

**Rank 3, MIP cuts in the native spatial kernel.**
SCIP: the same separator set runs on every problem class; RLT and minor cuts on
bilinear terms (`Bestuzheva2023`).
discopt: `bnb/spatial_kernel.rs`, `bnb/spatial_tree.rs` and
`bnb/spatial_propagate.rs` contain no reference to `cmir`, `gomory`, `cover` or
`highs_cutgen` (grep count 0). The kernel has convex outer-approximation cuts
(`DISCOPT_KERNEL_CONVEX_CUTS`, `bnb/convex_quad_cuts.rs`,
`DISCOPT_KERNEL_CUT_ROUNDS_ROOT`/`_NODE`), RLT rows and binding cuts. A
mixed-integer nonconvex model on the kernel is solved by branching and
propagation alone on its linear integer structure.

**Rank 8, primal completion.**
SCIP: about 50 primal heuristics; on MINLP the ones that matter are sub-NLP,
RENS `Berthold2014`, undercover `BertholdGleixner2014`, RINS `Danna2005`, ALNS
`Hendel2022`, feasibility pump `Fischetti2005`, `Bonami2009fp`, NLP diving
`BonamiGoncalves2012`. Its ablation above: 6 of 26 lost without heuristics.
discopt: `_early_primal.py` (#2471), the heuristics-first phase
(`solver._heur_first_point`, `_HEUR_FIRST_SCHEDULE`),
`_relax/lp_feasibility_pump.py`, `_relax/lns.py` (DINS, GINS, crossover, ALNS,
RINS, RENS), `_relax/nlp_diving.py`, undercover, MPEC, consensus multistart. The
stack is broad. The gap is in-tree: the kernel's incumbent improves only from
node LP points and the up-front phase. #2490 measured the up-front budget as
zero-sum on time.

**Rank 4, Python tree.**
SCIP: one engine for every class.
discopt: a model the kernel declines (`spatial_producer.py`,
`scripts/kernel_decline_scan.py`, `docs/dev/kernel-decline-families.md`) runs on
the Python tree at 10-15 nodes/s. 14 continuous and 27 mixed-integer SCIP-only
instances are there.

**Rank 5, p_ball.**
SCIP solves p_ball_15b_5p_2d_m in about 4 s with or without separators, so its
bound does not come from MIP cuts. Diagnosed in SP-9 (§6): SCIP's root dual
bound is 0, as discopt's is, in every ablation arm on all 7 unsolved rows, and
its presolve leaves the big-M coefficients unchanged. The difference is in the
tree (node propagation and separation together), not the root.

**Rank 6, time to first node.**
SCIP reaches its first node in well under a second on most of these. discopt's
median on jointly solved instances is 3.6x SCIP's.

**Rank 7, sssd.**
SCIP does not solve these either; a gain here is beyond parity.

## 3. Work already falsified in this repo (binding)

Do not re-propose without new evidence addressing the recorded reason. Section
numbers refer to `docs/dev/performance-plan.md`.

- In-tree diving, node selection and plunging variants on layout NLP-BB (§124);
  best-first beside plunging, stall trigger, [0,1] integer tightening, earlier
  primal trigger (§124.2-124.5).
- `DISCOPT_HIGHS_SEARCH_LAZY`: built, measured harmful on the bound, retired
  (§133.1). #2494 re-proposes a HiGHS-design search under lazy hooks; it needs
  evidence on the bound loss before it is an item here.
- Skip-all hand-overs, running-best hook bound, restart around the primal phase
  (§136).
- Infeasible-assignment no-good cuts, twice (§25.7, §137).
- Probing useless-limit and shared setup budget; "presolve probing keeps search
  from starting" (§138).
- HiGHS as the default OA master: fails bar 2 on syn/rsyn (#2237). SOC outer
  block on the in-house master: harmful (§135).
- Kernel branching levers, node OBBT, RLT rows, zero split (§126-132.3). The
  remaining gap there was attributed to tree size and throughput.
- SCIP branching rules ported (§107-110); zero-half on sporttournament14 (§100).
- `DISCOPT_TRIVIAL_PRIMAL` as up-front injection on the Python tree (§103.11).
- squfl model rewrite and spatial row separator (§19.3-19.4).
- Pump reorder and the McCormick-MILP objective variant (#2496).
- Raising the heuristics-first budget: zero-sum on time (#2490).

## 4. Work items, in execution order

Status values: `open`, `in progress`, `done`, `falsified`, `stale`.

Shared definitions for selection rules. `PANEL` is the newest SP-0 result file;
each row has `name`, `ver`, `status`, `objective`, `bound`, `wall`, `nodes`,
`route` (from `SolveResult.algorithm_route`), `root_time`. `SCIP_ONLY` is the set
SCIP solves and discopt does not. `nint` is `nbinvars + nintvars` from
`instancedata.csv`.

---

### SP-0. Standing measurement and protect panel

Status: done (2026-12-11, §6). Prerequisite: none. Runs first, then after
every graduation.

Purpose: one reproducible number for the scoreboard, the bucket table, the
protect list and the selection sets of every other item.

Step 1, harness (first iteration only). The scripts this plan was measured with
live in a session scratchpad and will not survive. Commit one script,
`discopt_benchmarks/scripts/scip_parity_panel.py`, extending
`discopt_benchmarks/scripts/scip_wins_screen.py` (which already runs discopt and
pyscipopt per instance in subprocesses, resumes, and verifies every discopt
incumbent with `verify_point`). Required behaviour:

- every instance solved by every arm before the next instance, arm order
  shuffled per instance (interleaving), `--workers 3`, `--max-load 3.5`,
- environment `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  RAYON_NUM_THREADS=1`; SCIP with `parallel/maxnthreads=1`, `limits/gap=1e-4`,
  `limits/absgap=1e-6`,
- hard kill at `time_limit + 60` s and an RSS cap of 4.5 GB per process,
- per-row fields listed above, plus `discopt.__file__`, version and git commit,
- SCIP status `gaplimit` scored as optimal,
- classification `solved / wrong / feasible / other` against `minlplib.solu`
  with abs 1e-6, rel 1e-4; a finite bound crossing a proven optimum is `wrong`
  at any status,
- `analyze` prints: the four-way split, the §1.2 bucket table, the §1.3 route
  table, the protect list, wall overruns above `time_limit + 5`, and an
  executed-row count; exits non-zero on zero rows or on any discopt `wrong`,
- `--names-file` for subsets, `--arms discopt,scip` and `--env KEY=VAL` per arm
  so a flag A/B uses the same driver.

SCIP results are reused across iterations when the pyscipopt version is
unchanged (record it); re-run only the discopt arm then.

Step 2, full measurement. 1609 instances x 30 s x 1 arm on 3 workers: about
3.5 to 4.5 hours for discopt alone, about the same again for SCIP the first
time. Run it in the background with `python -u`, per-item progress lines, stderr
kept. Confirm liveness with `pgrep` and a growing log. No other solver job on
the machine during the run; check for stray processes you started before and
after.

Step 3, protect panel (every item, before graduation). The discopt-only set plus
every jointly solved instance with discopt wall above 20 s, two repetitions,
interleaved base vs candidate. About 110 instances, about 40 minutes.

Step 4, record. Update §5 with the commit, the date, the four-way split and the
per-bucket and per-route counts.

Procedure (setup, resuming, the movers check before believing a delta):
`docs/dev/minlplib-benchmark-runbook.md`.

Done when: the script is merged with a smoke test on 3 tiny instances (marked
`requires_highs` or `importorskip("pyscipopt")` as needed), and §5 has a row for
current `main`.

Verification regime: not a solver change. The script must fail loudly on a
missing oracle, a missing `.nl`, or a subprocess crash; no bare `except`.

Expected gain: none. It is the instrument.

---

### SP-1. Pure-MILP route returns at two thirds of the time limit

Status: falsified (2026-12-10, §6). Prerequisite: SP-0.

Hypothesis: on `highs-milp`, the primary HiGHS solve is given about two thirds
of `time_limit` so that the presolve-free cross-solve has a reserve, and when the
primary hits its own limit the reserve is not spent on search. Giving the
unused reserve back to the primary (or continuing the primary when no cross-check
is owed because nothing was certified) solves more instances with no change to
any certificate.

Evidence: all 7 SCIP-only instances on the route (autocorr_bern20-10,
autocorr_bern30-04, autocorr_bern35-04, edgecross10-050, graphpart_3g-0444-0444,
graphpart_3pm-0344-0344, graphpart_3pm-0444-0444) plus graphpart_clique-30,
cardqp_iqp, sonetgr17 and sonet22v5 return at about 20 s with "HiGHS
kTimeLimit". Four of the route's instances solve at a 45 s limit.

Selection rule: `PANEL` rows with route containing `highs-milp`, status not
optimal, `wall < 0.8 * time_limit`.

Entry experiment: for each selected instance log (a) the time limit passed to
the primary, (b) the primary's wall, (c) whether the cross-solve ran and its
wall, (d) total wall. Then run the same instances with `time_limit=45` to learn
how many solve when the primary gets 30 s.
Kill criterion: the primary already receives at least 90% of `time_limit` on
the selected set (the 20 s exit has another cause; diagnose that instead and
rewrite the item), or fewer than 2 of the selected solve when the primary gets
the full 30 s.

Implementation sketch: in `python/discopt/solvers/lp_milp_highs.py`, find where
the primary's limit is derived from the caller's budget (near
`_cross_check_presolve`, the #1920 concurrent arm, `PRESOLVE_CROSS_MIN_BUDGET`).
Keep the rule that a certificate needs the cross-check. Change only the case
where the primary stops at a limit uncertified: nothing is being certified, so
the reserve has no claim to protect; spend it on the primary, warm-started from
its own incumbent. Record the split in `algorithm_route`.

Flag: `DISCOPT_MILP_PRIMARY_FULL_BUDGET`, default OFF until the panel.
Verification regime: bound-changing in effect (more search), though no bound
computation changes. Panel over every `PANEL` instance on a MILP route, both
bars. Check specifically that no instance certified today loses its certificate
(the cross-check must still run on every certified exit) and that total wall
stays within `time_limit + 5`.
Done criterion: flag graduated or retired; selected instances with unused budget
reduced to zero.
Expected gain: 2-5 solved (4 of 7 convert at 45 s on this route).
min set: 4.

---

### SP-2. Uncertified exit with time left: withdrawn certificate or failed exit gate

Status: stale (2026-12-10, §6). Prerequisite: SP-0.

Hypothesis: when the certificate guard withdraws `gap_certified` or the exit
gate rejects the incumbent, and wall time remains, the solve can close the last
gap by spending that time (re-polish the incumbent to the gate's tolerance,
re-open the node whose bound defines the gap, or re-run the bound at the
incumbent's box) instead of returning.

Evidence: alkyl returns at 1.4 s with gap 1.0014e-4 against 1e-4; ex8_5_1 at
6.2 s; maxmineig2 at 6-7.6 s with the bound equal to the optimum and the
incumbent missing the gate by 1.857e-05. Seeding alkyl with SCIP's optimum still
ends in a withdrawal, so the incumbent repair step (#1537 E) is what moves the
point.

Selection rule: `PANEL` rows with status not optimal, `wall < 0.5 * time_limit`,
a finite incumbent and a finite bound, and relative gap below 1e-2.

Entry experiment: for each selected instance, record from the solver log which
guard fired, the gap before and after the guard, and the remaining budget. Then
by hand, outside the solver: take the returned incumbent, run a local NLP polish
from it with integers fixed, and check with `verify_point` whether the polished
point passes the exit gate and closes the gap against the returned bound.
Kill criterion: on fewer than 2 of the selected instances does a polished point
both pass the gate and close the gap (the residual gap is then real bound gap,
which belongs to SP-5, not here).

Implementation sketch: `python/discopt/solver.py`, the withdrawal site near
`_recertify_gap_closed` and the gate helpers `_passes_exit_gate`,
`_polish_keeps_exit_gate` (#1659, #1870). On withdrawal with budget left: run
the terminal polish under the gate's own row test, and if the gap is still open
re-enter the tree with the remaining budget instead of returning. The guards'
tolerances and tests are not touched.

Flag: `DISCOPT_EXIT_RESUME`, default OFF.
Verification regime: bound-changing panel, both bars, on the full in-repo
corpus. Add a regression test per guard that asserts the guard still fires on
its original reproducer.
Done criterion: flag graduated or retired.
Expected gain: 2-3.
min set: 3.

---

### SP-3. Solves that end without a search, or overrun

Status: falsified (2026-12-10, §6). Prerequisite: SP-0.

Hypothesis: a handful of instances lose the whole budget before any tree node:
setup that exceeds the limit, a route that ends in an error, or a local solve
with no global fallback.

Evidence: ibs2 (40.6 s wall, no route), johnall, watercontamination0202 and 0303
(36 s, no route), arki0003 (error on `local-nlp`), emfl050_3_3 (`convex-nlp`
iteration limit at 29 s; SCIP solves it), oil2 at 35.2 s. Open issue #2504
records heuristics overrunning `time_limit`.

Selection rule: `PANEL` rows with (`route` empty or `nodes` in (0, None)) and
status not optimal; plus every row with `wall > time_limit + 5`.

Entry experiment: for each selected instance, a phase profile: wall at entry to
presolve, classification, heuristics-first, root relaxation, first node. Use a
timing wrapper at the phase boundaries, and `faulthandler.dump_traceback_later`
only with `os._exit` at the end (CLAUDE.md §10).
Kill criterion: none of the selected instances has a single phase holding more
than 60% of the wall (no one cause; close as stale and hand the rows to SP-10).

Implementation sketch: depends on the profile. Expected shapes: a phase with no
deadline (give it one from the shared budget; #2504), a convex NLP that hits the
iteration limit (warm restart, or fall through to the convex route's bound
instead of returning `iteration_limit`), an error on `local-nlp` (root-cause it).
Each cause is its own small PR.

Flag: none for deadline fixes (they change when work stops, not what is
computed); a flag if a fallback route is added.
Verification regime: bound-neutral for deadline plumbing (node count and
objective unchanged on a certifying panel where the deadline does not bind);
bound-changing panel for a new fallback.
Done criterion: no selected instance ends with zero nodes and an unspent or
overrun budget, or each remaining one has a recorded cause.
Expected gain: 1-3.
min set: 3.

---

### SP-4. Convex route: how much root gap does the master's cut loop close?

Status: done 2026-12-10 by `DISCOPT_OA_NODE_CUT_CAP_SCALE` (graduated); see §6
SP-4. The separator-family work below was not built; it moved to SP-12,
which restates it on the 2026-12-13 data and owns it now (rsyn*m, clay,
no7, sssd are not moved by the cap).
Was: open. Prerequisite: SP-0. This is the largest single bucket (64).

Hypothesis: on convex MINLPs the in-house lazy master closes less of the root
integrality gap than SCIP's separation does, so its tree is larger at equal or
lower node throughput. Running more separator families from the existing Rust
set on the master at the root (and on new OA rows as they arrive) closes enough
gap to certify within 30 s.

Evidence: 64 of the 170 are on this route. rsyn*m: discopt ends at dual gap
16-63% after 500-3000 nodes; SCIP certifies in 200-2300 nodes. SCIP with
separators off solves 4 of 12 convex instances in the ablation and its node
counts grow 10-100x. Removing SCIP's aggregation/MIR/flow-cover/knapsack family
alone loses rsyn0830m02m and slows squfl020-050 from 5 s to 29 s. The master's
root loop runs Gomory, knapsack cover and c-MIR (`_lazy_root_cut_kwargs`;
the first draft said c-MIR only, corrected in §6 SP-4).
Counter-evidence to respect: HiGHS as OA master failed bar 2 on syn/rsyn
(#2237), and the protect list holds 11 syn/rsyn "hfsg" instances and 5 sssd
"persp" instances solved on this route today.

Selection rule: `SCIP_ONLY` rows with route containing `lp_nlp_bb`. For the
entry experiment take every third by name (about 21).

Entry experiment (measure, no solver change):
1. For each selected instance record discopt's master bound after the root cut
   loop and at the end, the incumbent, and node count. Use the route's existing
   labels; add a log line if the root bound is not exposed.
2. Record SCIP's root dual bound (`getDualboundRoot()`) and its bound with
   `limits/nodes=1`, default settings and separators off.
3. Compute root gap closed, `(root_bound - lp_bound) / (opt - lp_bound)`, for
   discopt, SCIP default and SCIP no-cuts.
4. Re-run discopt on the same set with each already-available lazy-master cut
   setting varied one at a time (rounds, cut cap, families enabled through
   existing options or env flags), to see which of the existing Rust separators
   move the root bound.
Kill criterion: discopt's median root gap closed is within 0.10 of SCIP's
default on the selected set. Then the cut loop is not the gap; record it and
re-attribute the bucket to node throughput (SP-10) and branching.
Also record per family how many instances SCIP's bound depends on, since §1.4
shows the families are redundant.

Implementation sketch: `python/discopt/solvers/milp_simplex.py`
(`_lazy_root_cut_kwargs`, the lazy root loop), `crates/discopt-core/src/lp/`
(`cover.rs`, `gomory.rs`, `mir.rs`, `cut_select.rs`, `highs_cutgen/`). Add the
families the entry experiment shows moving the bound to the lazy master's root
loop, in the order the experiment ranks them; re-separate after each batch of OA
rows at the root, since OA rows change the LP the cuts are derived from. Every
cut is derived from rows valid for the whole problem (model rows and OA rows of
convex constraints); a cut derived with an OA row is valid because the OA row
is.

Flag: `DISCOPT_LP_NLP_BB_ROOT_SEPARATORS` (a selector listing families),
default the current set (Gomory, knapsack cover, c-MIR).
Verification regime: bound-changing. Differential bound test at the root on the
selected set (new root bound >= old, <= optimum). Feasible-point test: the
reference optimum from SCIP's solution must satisfy every added cut (assert
with a counter). Flag panel on the whole convex-route population of the corpus,
both bars, plus the protect panel twice.
Done criterion: flag graduated or retired, with the root-gap-closed table in
`performance-plan.md`.
Expected gain: 10-20 of 64. The low end is the batchs, squfl and slay rows
whose dual gap is already under 2%; the high end needs the rsyn*m family (14).
The 11 layout instances (fo7, m7, no7) are not expected from this item.
min set: 30.

---

### SP-5. Native spatial kernel: MIP cut separation on linear integer rows

Status: falsified 2026-12-10 by its kill criterion (§6 SP-5); nothing built.
and its harness is reused).

Hypothesis: mixed-integer nonconvex models on the native kernel lose because
the kernel's node LP carries no MIP cuts. Adding root-level separation over the
model's linear rows (and McCormick rows) with the existing Rust separators
closes the integer part of the gap that branching alone does not.

Evidence: 34 mixed-integer SCIP-only instances run on `native-spatial`; 25 of
them end with a suboptimal incumbent and an open bound. The kernel sources
contain no MIP separator call (grep). SCIP without separators solves 6 of 14
nonconvex instances in the ablation; blend721, chp_shorttermplan1a,
crudeoil_pooling_ct4, sfacloc2_3_90, powerflow0009r and tln6 are among the
losses. Removing only SCIP's RLT/minor family loses crudeoil_pooling_ct4,
powerflow0009r and tln6, and discopt already has RLT rows, so part of this
bucket may be about RLT separation strength instead of MIP cuts.
Counter-evidence: §126-132.3 attribute the remaining kernel gap to tree size
and throughput, and the kernel's spatial row separator was falsified on squfl
(§19.4).

Selection rule: `SCIP_ONLY` rows with route containing `native-spatial` and
`nint > 0` and `nlincons > 0`.

Entry experiment (no kernel change):
1. For each selected instance, record the kernel's root bound and SCIP's root
   bound, default and separators off, and root gap closed as in SP-4.
2. Offline proxy: build the kernel's root LP (the lifted McCormick LP that
   `MccormickLPRelaxer` produces), solve it, and run the existing Rust
   separators on that LP from Python through the bindings the MILP path already
   uses, adding cuts for a fixed number of rounds. Measure the bound movement.
   Check every cut against SCIP's optimal point lifted to the LP's space (cut
   must not exclude it; count the checks).
3. Compare with SCIP's per-family ablation on the same instances.
Kill criterion: the offline proxy closes less than 10% of the remaining root
gap on the median instance, or on fewer than 6 instances closes more than 25%.
Then MIP cuts at the root are not the lever for this bucket; record it, and
test the RLT/minor reading instead (SCIP's `norltminor` arm on the full
selected set) before any build.

Implementation sketch: `crates/discopt-core/src/bnb/spatial_kernel.rs` and
`spatial_tree.rs` for a root cut loop over rows marked globally valid;
`crates/discopt-core/src/lp/` separators; `python/discopt/solver.py` near the
`DISCOPT_KERNEL_CONVEX_CUTS` wiring for the flag and round limits. Soundness
rule: a cut may be derived only from rows valid on the root box, and it is a
root cut; McCormick rows are box-dependent, so a cut derived from them is valid
only on the box it was derived on and its descendants. Start with root-only cuts
from model linear rows plus root-box McCormick rows, which are valid for the
whole tree. Integer-rounding arguments need the integrality of the lifted
columns to be the model's, never an auxiliary's.

Flag: `DISCOPT_KERNEL_MIP_CUTS`, default OFF; audit row added.
Verification regime: bound-changing, full: differential bound on fixed boxes,
feasible-point sampling against reference solutions and sampled feasible points,
flag panel on every kernel-route instance of the corpus, protect panel twice.
Done criterion: flag graduated or retired, with the measurement.
Expected gain: 8-15 of 34. This is the item with the widest uncertainty: the
ablation says SCIP needs cuts here, the repo's own history says the kernel's gap
is throughput.
min set: 15.

---

### SP-6. Primal completion in the tree when the bound is already at the optimum

Status: falsified 2026-12-11 by its step-1 kill criterion (§6 SP-6); nothing built.

Hypothesis: a set of instances have a bound at or near the optimum and fail
only because the incumbent is not optimal. A local NLP solve started from node
relaxation points at the nodes whose bound is within tolerance of the best
bound (rather than only up front) finds the optimum.

Evidence: 9 instances in bucket D. The oracle probe: with SCIP's optimum
seeded, pooling_foulds3stp, pooling_foulds4stp, pooling_foulds5stp and
wastewater05m2 certify inside 30 s, and so does tln6. On the pooling_foulds
instances the kernel ends with incumbent 0.0 and bound -8, the optimum. SCIP
loses 6 of 26 without heuristics.
Ceiling, measured: the oracle probe certifies 5 of 41 (§1.5). This item is
small and is kept only because the 5 are cheap if the start points exist.
Counter-evidence: up-front heuristic budget is zero-sum (#2490); in-tree diving
variants were falsified on layout NLP-BB (§124). This item is about where the
start points come from and when, not about more up-front budget.

Selection rule: `PANEL` rows with status not optimal, finite incumbent and
bound, bound within rel 1e-3 of the reference optimum, incumbent not within
tolerance. Extend with every instance the oracle probe converts.

Entry experiment:
1. Oracle probe on the selected set with the committed harness: inject the
   reference optimum as the early seed (monkeypatch `discopt._early_primal.run`
   to return an `EarlySeed` built from SCIP's solution after `verify_point`;
   map SCIP variables with `sorted(m.getVars(), key=lambda v: v.getIndex())`,
   since `getVars()` is ordered by type). Count how many certify. This is the
   ceiling of the item.
2. For the ones that certify with the seed: log, during an unseeded run, the
   node LP points of the 20 best-bound nodes at the time limit; run a local NLP
   from each (integers rounded and fixed when integral); count on how many
   instances one of them reaches the optimum.
Kill criterion: step 1 certifies fewer than 5, or step 2 reaches the optimum on
fewer than half of those step 1 certifies. In the second case the start points
are the problem and the item is rewritten around start generation with the
measurement recorded.

Implementation sketch: the kernel's incumbent callback path in
`python/discopt/solver.py` (`_native_kernel_early_seed`, the kernel's NLP
hand-over) and `bnb/spatial_kernel.rs` node loop. Trigger: best-bound node
whose LP point has not been tried, at a stride tied to node count, with a
deadline taken from the shared budget and a cap on total heuristic share (10%
of wall, the same cap style as `_HEUR_FIRST_SCHEDULE`). Every candidate goes
through the existing incumbent verification.

Flag: `DISCOPT_KERNEL_BESTBOUND_NLP`, default OFF.
Verification regime: bound-changing panel (an incumbent changes pruning). The
soundness risk is a falsely accepted point; require independent
`verify_point` on every panel incumbent.
Done criterion: flag graduated or retired.
Expected gain: 3-6.
min set: 5.

---

### SP-7. Small continuous NLPs on the Python tree: kernel admission

Status: falsified (2026-12-11, §6). Prerequisite: SP-0.

Rewritten 2026-12-11 (§6). The entry experiment found that the largest decline
family is the #2422 clamp-and-slab cover: the producer declines the open box,
accepts the clamped box, and the cover then rejects the run because a slab
outside the clamp has no rigorous floor at or above the kernel's bound. The
cover is a soundness guard, so by the kill criterion below the item became
"fix the slab-floor defect". That defect has three causes: the clamped box is
infeasible, the slab relaxation has no valid objective floor, or the slab floor
equals the root floor and lies below the optimum. Its experiment was an
interleaved A/B at 30 s of the two cheap fixes, the separable objective floor in
`relaxation_floor` and a 1e5 clamp, on the six instances of the first two
causes. The criterion was the owner's: newly solved instances. 0 of 6 converted
(ex8_1_6 passes the cover and then fails to certify in its half budget), and
FBBT on the slab box changes no floor of the third cause, so the rewritten item
is falsified too. The text below is the item as first written.

Hypothesis: continuous nonconvex models that SCIP solves in seconds stay
unsolved because the native kernel declines them and the Python tree runs at
10-15 nodes/s. Removing the decline reason for the commonest family moves them
to the kernel, which solves them.

Evidence: 14 continuous SCIP-only instances on `spatial-bb` (ex6_2_14, ex7_3_4,
ex7_3_5, ex8_1_5, ex8_1_6, mhw4d, prob07, wallfix, prolog, hybriddynamic_varcc,
ann_peaks_exp among them); root gap closed by that tree has median 0.00. Two
decline reasons seen in logs: ex6_2_14 "declined after 2647 nodes: lifted and
model objectives disagree at a McCormick-tight point (#1656)"; ex7_3_6 "root LP
infeasible; seed skipped". For the others the reason was not logged at INFO.

Selection rule: `SCIP_ONLY` rows with route containing `spatial-bb` and
`nint == 0`; then the same with `nint > 0` excluding rows with
`root_time > 10` (those belong to SP-8).

Entry experiment:
`python -u scripts/kernel_decline_scan.py <names.txt> <scratch>/decline.jsonl`
on the selected set; map return lines to decline sites per
`docs/dev/kernel-decline-families.md`; tabulate instances per decline reason.
Then, for the largest family, check that SCIP-solved members are small enough
for the kernel's throughput to matter: estimate nodes needed from SCIP's node
count.
Kill criterion: no decline reason covers at least 4 selected instances (then
there is no class to fix; record the table and close), or the largest family is
a soundness guard (for example the #1656 objective-disagreement check). A guard
is not removed; the item is then rewritten to fix the relaxation defect the
guard detects, with that defect's own entry experiment.

Implementation sketch: `python/discopt/_relax/spatial_producer.py` at the
decline site found; possibly a missing univariate atom or an unbounded-variable
case in the lifted form. General fix for the family, with a differential test:
kernel bound vs Python-tree bound on fixed boxes for the newly admitted class.

Flag: per family, `DISCOPT_KERNEL_ADMIT_<FAMILY>`, default OFF.
Verification regime: bound-changing (a new class enters a different engine).
Differential bound on fixed boxes against the Python tree's relaxation,
feasible-point sampling, flag panel over every instance whose route changes,
protect panel.
Done criterion: flag graduated or retired; decline table recorded in
`kernel-decline-families.md`.
Expected gain: 4-8.
min set: 8.

---

### SP-8. Python-tree instances that spend the budget at the root

Status: falsified (2026-12-11, §6): no setup phase holds half the wall on 15
of the 16 rows probed. Prerequisite: SP-3 (shares the phase profiler), SP-7
(takes the ones that can move to the kernel).

Hypothesis: for the instances that end with <= 20 nodes on the Python tree, one
root phase holds most of the wall, and SCIP's corresponding phase takes a small
fraction of that. Capping or replacing that phase lets the search start.

Evidence: 31 of the 41 `spatial-bb` SCIP-only instances finish with <= 20
nodes. 18 are gastrans582 variants (17 with optimum 0; freezing27 is
reference-infeasible): root time 18-20 s, then 3 nodes, no feasible point; 19 of
the 27 mixed-integer ones have no point. SCIP solves the gastrans
variants in seconds. Related open work: #2491, #2492, #2493, PR #2496 (revised
LP pump; its per-instance diagnosis puts 18 instances in "integer assignment"),
#2487.
Counter-evidence: "presolve probing keeps search from starting" was falsified
(§138), so the dominant phase is something else; measure it.

Selection rule: `PANEL` rows with route containing `spatial-bb`, status not
optimal, `nodes <= 20`.

Entry experiment: phase profile as in SP-3 on the selected set, grouped by
family. For the family with the most instances, also record what SCIP does on
one representative with `display/verblevel=4`: presolve reductions, root LP
time, which heuristic finds the first point.
Kill criterion: no phase holds more than 50% of wall on at least 10 selected
instances; or the dominant phase is the relaxation build itself at a size the
Python tree cannot handle in budget (then the item is "admit to the kernel",
which is SP-7's rule with `nint > 0`; move the rows there).

Implementation sketch: unknown until the profile. Likely sites:
`python/discopt/solver.py` root phase ordering and deadlines, `_relax/`
relaxation build caching, the heuristics-first phase deadline (#2504).

Flag: decided by the change. Deadline plumbing needs none.
Verification regime: bound-neutral for deadlines and caching (assert node count
and objective unchanged where the deadline does not bind); bound-changing panel
otherwise.
Done criterion: selected set with `nodes <= 20` and unsolved reduced by half,
or the cause recorded per family.
Expected gain: 1-4 outside gastrans; 0-17 more if the gastrans family has one
cause. Plan on the low figure.
min set: 15.

---

### SP-9. p_ball family: bound stuck at zero on the convex route

Status: falsified (2026-12-11, §6). Prerequisite: SP-4 entry experiment (uses
its root-bound harness).

Hypothesis: on convex MIQCPs with big-M ball-assignment structure the master's
bound stays at the trivial value because the OA rows of the big-M quadratic
constraints are weak at fractional assignment values; SCIP gets its bound from
presolve coefficient tightening or from its relaxation of the same rows, not
from MIP separators.

Evidence: 8 p_ball_*_m instances end with bound about 0 (dual gap 1.0) after
670-1570 nodes and fall back; SCIP solves p_ball_15b_5p_2d_m in 3.9 s by
default and 3.8 s with separators off.

Selection rule: `SCIP_ONLY` rows on `lp_nlp_bb` whose final bound is within
1e-6 of the root LP bound.

Entry experiment: on the selected set compare, at the root, discopt's master
bound against SCIP's root bound under: default, presolve off, separators off,
`constraints/nonlinear` propagation off. Find which SCIP switch drops its root
bound to discopt's level. Read SCIP's presolved model
(`writeProblem(trans=True)`) on the smallest instance and diff big-M
coefficients against the original.
Kill criterion: no single SCIP switch explains the root bound difference, and
the transformed model's coefficients equal the original's. Then the cause is in
branching or node propagation; record and re-plan.

Implementation sketch: depends on the finding. If coefficient tightening:
`crates/discopt-core/src/presolve/` (big-M tightening from variable bounds on
quadratic rows, in the style of `Achterberg2020`). If relaxation strength:
perspective or disaggregated OA rows in the convex route's row generation.
Fix the class (indicator-style big-M on convex quadratic rows), selected
structurally.

Flag: named after the mechanism found, default OFF.
Verification regime: bound-changing, full.
Done criterion: flag graduated or retired.
Expected gain: 4-8.
min set: 5.

---

### SP-10. Time to first node and constant factors

Status: falsified (2026-12-11, §6): no phase before the first node holds more
than 4.4% of the selected set's wall. Prerequisite: SP-3, SP-8 (their
profiler). Run after the
bound-side items so it measures what remains.

Hypothesis: a fixed share of the 30 s goes to work before the first tree node
(model build, classification, presolve, heuristics-first, relaxation build),
and that share is what separates the instances that solve at 45 s from solving
at 30 s.

Evidence: 23 of 170 solve at 45 s (convex route 10, kernel 8, `highs-milp` 4,
Python tree 1). On jointly solved instances discopt's median wall is 2.05 s
against SCIP's 0.57 s; discopt is more than 5x slower on 131. Solved in the
last third of the budget: discopt 33, SCIP 36.

Selection rule: `PANEL` rows unsolved at 30 s that solve at 45 s (SP-0 run with
`--time-limit 45` on the unsolved set only), minus those already taken by SP-1.

Entry experiment: phase profile on the selected set plus 40 jointly solved
instances sampled evenly by wall. Interleaved, two repetitions, with spread.
Rank phases by total seconds across the set.
Kill criterion: no phase before the first node holds more than 15% of total
wall on the selected set (the time is in the search itself; close and record).

Implementation sketch: the top phase from the profile. Each is its own PR and
bound-neutral: caching, avoiding a repeated parse or relaxation build,
replacing a Python loop with the existing Rust call.

Flag: none.
Verification regime: bound-neutral, strictly: node count and certified
objective exactly unchanged on a certifying panel; any drift means the change
is wrong. Timing claim with load gate, interleaved A/B and standard deviation.
Done criterion: pre-first-node time on the selected set cut by at least 30%,
measured as above.
Expected gain: 6-12, overlapping the other items; count only what SP-0 shows.
min set: 10.

---

### SP-11. sssd family last-mile gap (beyond SCIP)

Status: open. Prerequisite: SP-4 (same route; its cut work may close these).

Hypothesis: the sssd service-system-design instances end at relative gap 3e-4
to 2e-3, three to twenty times the tolerance, because the last gap closes
slowly under the current branching and OA row schedule, and a targeted change
(tighter OA rows at the incumbent, or reduced-cost fixing at the root with the
final incumbent) closes it.

Evidence: 13 sssd instances in "neither" at gap under 1e-2, 2 in SCIP-only
(sssd15-06 solves at 45 s); 5 sssd "persp" instances are on the protect list,
so the route already handles the family's easier members.

Selection rule: `PANEL` rows on `lp_nlp_bb`, status not optimal, incumbent
within tolerance of the reference, relative gap in (1e-4, 1e-2].

Entry experiment: on the selected set, log the bound trajectory against wall
and node count; fit the remaining time to tolerance from the last third of the
run. Run with `time_limit=120` to see how many close and when. Test two
existing levers one at a time through their flags (root cut rounds, OA row
refresh at the incumbent).
Kill criterion: fewer than 4 of the selected close at 120 s (the gap is not
last-mile; it is a plateau).

Implementation sketch: in `solve_lp_nlp_bb`: reduced-cost fixing on the master
at the root after the incumbent improves; OA rows regenerated at the incumbent
for the active nonlinear rows.

Flag: named after the mechanism, default OFF.
Verification regime: bound-changing, full; protect panel is critical here
because the protect list's sssd and syn/rsyn members share the route.
Done criterion: flag graduated or retired.
Expected gain: 5-10, of which up to 2 are SCIP-only and the rest are new.
min set: 8.

---

### SP-12. Convex route, open bound: separator families on the lazy master

Status: falsified (2026-12-14, §6); nothing built. Drawn 2026-12-13 from
the §5 row for main b075204dc.
Prerequisite: SP-0. This is the part of SP-4 that was not built, restated
on the newest data with its own selection rule.

Hypothesis: on the convex route the bucket that stays SCIP-only after SP-4
is bound-limited, not throughput-limited: discopt reaches a node count
comparable to the one SCIP needs to certify, and its dual bound is still
open. More separator families on the lazy master's root loop (and on new
OA rows at the root) close enough of that gap to certify at 30 s.

Evidence: 59 of the 162 SCIP-only rows are on `lp_nlp_bb`, 20 in bucket B
and 39 in C. 38 of them satisfy the rule below. On 30 of the 38, discopt's
30 s node count is at or above the node count SCIP certifies with (rsyn*m:
discopt 673-3672 nodes, SCIP 197-2326; batchs*m: 137-1702 vs 127-1259),
so more nodes alone are not the missing piece there. SP-4's root table
(§6) has discopt closing a median 0.513 of the root gap against SCIP's
0.648, and SCIP's aggregation/MIR/flow-cover/knapsack family alone holds
rsyn0830m02m (§1.4).
Counter-evidence to respect: §8.3 (SCIP's families cover for each other,
so one family may read as neutral) and §8.4 (the protect list's syn/rsyn
"hfsg" and sssd "persp" rows share the route).

Selection rule: `SCIP_ONLY` rows with route containing `lp_nlp_bb`, bucket
B or C, relative dual gap under 1 (the p_ball rows at gap 1 belong to
SP-9's finding), and fewer than 5000 nodes at 30 s (the layout rows that
§8.2 assigns to node throughput run 7000-11000). 38 rows on b075204dc.

Entry experiment (measure, no solver change):
1. For each selected row record the lazy master's bound after the root cut
   loop, the final bound and the node count, and SCIP's root dual bound with
   default settings and with `separating/aggregation`, `separating/mcf`,
   `separating/flowcover` and `separating/knapsackcover` each turned off one
   at a time.
2. Rank the families by the number of selected rows whose SCIP root bound
   moves by more than 1e-4 relative when that family is off.
3. For the top family that has a Rust separator in `crates/discopt-core/src/lp/`
   but is not called by the lazy root loop, run it offline on the master LP at
   the end of the root loop (same rows, same OA cuts) and record the root gap
   closed before and after.
Kill criterion: the best family's offline addition closes a median under
0.05 of the remaining root gap on the selected set, or moves the bound on
fewer than 5 rows. Then the bucket is not cut-limited in the families
discopt has; record it and stop.

Implementation sketch: as SP-4 (`_lazy_root_cut_kwargs` in
`python/discopt/solvers/milp_simplex.py`, the Rust separators under
`crates/discopt-core/src/lp/`), adding only the families step 2 ranks.
Flag: `DISCOPT_LP_NLP_BB_ROOT_SEPARATORS` (selector, default the current
set), with a row in `docs/dev/flag-retirement-audit.md`.
Verification regime: bound-changing, full; the feasible-point check uses
SCIP's solution vector against every added cut; the protect panel twice.
Done criterion: flag graduated or retired, with the per-family table in
`performance-plan.md`.
Expected gain: 3-10. The low end is the batchs, slay, squfl and portfol rows
at dual gap under 5%; the rsyn*m rows (12) are the high end.
min set: 20.

---

### SP-13. Native spatial kernel, open bound: where the node time goes

Status: falsified (2026-12-14, §6); built, measured, retired before
merge (`DISCOPT_KERNEL_ANCHORED_ROWS`, branch
`claude/sp13-anchored-rows-1797211915`, commit a6ebc2bca). Drawn
2026-12-13 from the §5 row for main b075204dc.
Prerequisite: SP-0.

Hypothesis: the native-spatial rows that explore under 200 nodes in 30 s
lose on per-node cost, not on tree size: SCIP certifies several of them in
fewer nodes than discopt's 30 s count, so a node that costs what SCIP's
costs would certify them. One phase of the kernel's node (LP solve, FBBT,
OBBT, local NLP for the upper bound, cut separation) holds most of that
cost.

Evidence: 51 of the 162 SCIP-only rows are on `native-spatial`, 49 of them
with a point (buckets B, C, D). 21 of those explore under 200 nodes in 30
s. On 6 of the 21, SCIP certifies with fewer nodes than discopt explored
(crudeoil_lee1_05 1 vs 112, crudeoil_lee1_06 40 vs 112, crudeoil_lee1_07
46 vs 94, crudeoil_lee2_05 1 vs 22, chp_shorttermplan1a 3 vs 82,
unitcommit2 3 vs 49). SP-10 measured the
pre-node phases on another selection and found them at 13% of wall; it did
not measure the node itself. §3 records the kernel's remaining gap as
"tree size and throughput" (performance-plan §126-132.3) without splitting
the two.
Counter-evidence to respect: on 15 of the 21 SCIP needs more nodes than
discopt explored, sometimes many more (watertreatnd_flow 12481 vs 136,
crudeoil_pooling_ct2 1868 vs 56), so for those a faster node is necessary
and not sufficient.

Selection rule: `SCIP_ONLY` rows with route `native-spatial`, bucket B, C
or D, and fewer than 200 nodes at 30 s. 21 rows on b075204dc.

Entry experiment (measure, no solver change):
1. Run each selected row at 30 s with the kernel's phase timers (the
   per-phase wall the kernel already reports in its stats; add a log line
   for any phase it does not) and record, per row, the share of node wall
   in each phase and the wall per node.
2. Record SCIP's wall per node on the same rows from its 30 s run.
Kill criterion: on fewer than 6 of the 21 does a single phase hold more
than half of the node wall, or discopt's median wall per node is within
3x of SCIP's. Then there is no one phase to fix; record the table and
stop.

Implementation sketch: decided by step 1. If the phase is OBBT or the
local NLP, the lever is a work limit tied to the measured gain per call
(the house style of the #2013 stall guard), not a constant.
Flag: named after the mechanism, default OFF, audit row in the same PR.
Verification regime: bound-neutral if the change only reschedules or caps
a phase whose result the node does not depend on for its bound; otherwise
bound-changing, full.
Done criterion: flag graduated or retired.
Expected gain: 2-6 (the 6 rows where SCIP's node count is within reach).
min set: 10.

---

### Not planned, with reason

- Symmetry handling for the binary polynomial and graph-partition instances
  (`pfetsch2019computational`, `margot2010symmetry`, `ostrowski2011orbital`):
  SCIP with symmetry off still solves all 26 of the ablation set; it is slower
  on 2. Not a count lever at 30 s on this evidence. `bnb/milp_symmetry.rs`
  exists.
- OBBT changes (`Gleixner2017`): SCIP loses 1 of 26 without it.
- Conflict analysis and restarts (`achterberg2007conflict`,
  `witzig2017experiments`): SCIP loses 1 of 26 without them.
- Layout instances fo7, m7, no7, o7 (11): see §8.
- A HiGHS-design search under lazy hooks (#2494): retired once as harmful on
  the bound (§133.1); needs new evidence first.

## 5. Scoreboard

The loop appends an entry after every SP-0 run. Counts are instances.

Solved counts (four-way split is both / SCIP only / discopt only / neither):

- **2026-12, v0.15.0 (baseline).** discopt 682, SCIP 790; split 620 / 170 /
  62 / 757; discopt wrong 0.
- **2026-12, main (v0.15.0 + 5).** discopt 679, SCIP 790; split 618 / 172 /
  61 / 758; discopt wrong 0. Run-to-run edge about 5.
- **2026-12-11, main 4c0b6c6ab (solver 64c6d5ae5), SP-0 harness.** discopt
  682, SCIP 790; split 623 / 167 / 59 / 760; discopt wrong 0; 1394
  incumbents returned, all `verify_point`-clean; 7 rows killed at 90 s, their
  incumbents unknown (scored `other`).
  First row from `scip_parity_panel.py`: every discopt solve single-threaded
  (`RAYON_NUM_THREADS=1`), so it is not directly comparable to the rows above,
  which did not pin discopt's threads. SCIP rows reused (pyscipopt 6.3.0).
  Median solved wall 2.7 s; 79 discopt walls above 35 s (46 up to 40 s, 21 at
  40-60 s, 12 above 60 s, 7 of them the hard kill at 90 s).
- **2026-12-13, main b075204dc (solver 77b28049e, #2550), SP-0 rescore.**
  discopt 691, SCIP 790; split 628 / 162 / 63 / 756; discopt wrong 0; 1441
  incumbents returned, all `verify_point`-clean; 2 rows killed (densitymod
  at 90 s, acopf_caseactivsg70k_qcqp on RSS). Protect list 85 (87 on
  4c0b6c6ab; 16 left, 14 entered, listed in §6 2026-12-13). Median
  solved wall 2.1 s; 76 walls above 35 s (48 up to 40 s, 24 at 40-60 s, 4
  above 60 s). Same harness, settings and SCIP rows as the 2026-12-11 row.
  **The +9 is not a gain.** Against the 2026-12-11 row, 13 instances moved
  in and 4 out. All 17 re-run interleaved, old build (436954802) vs this
  one, 2 reps each at 30 s, 68 rows, every incumbent verified: 1 clean gain
  (sssd15-06persp, solved 0/2 -> 2/2), 0 clean losses, 16 at the edge
  (both builds solve both reps, or one rep only). The 12-11 run is the one
  that read low; 15 of the 17 finish at 20-30 s. §8.8's edge of about 5 is
  too small for a full run: use 15. Does not include #2553, #2555 or #2560.
- **2026-12-19, v0.17.0 release panel (rc 742901bf6, solver fd7478f4c), SP-0
  harness, three arms in one run.** All 1,610 instances at 30 s, 9 workers,
  every child single-threaded. **SCIP was re-run** (SCIP 10.0, pyscipopt 6.2.1)
  rather than reused, so the SCIP count is not comparable to the rows above.
  - v0.17.0: discopt 801, SCIP 827; split 698 / 129 / 103 / 680; discopt wrong
    0; 1,487 incumbents returned, all `verify_point`-clean.
  - v0.16.0 (0d0cbe42d), same run: 727; split 668 / 159 / 59 / 724; wrong 0;
    1,463 of 1,463 verified.
  - Against v0.16.0, 79 gained and 5 lost. All 5 losses were re-run
    interleaved, 2 reps at 30 s. Three are timing (pointpack08, slay09m and
    tspn10 solve in both builds at about the same wall). Two are real:
    oil2 (#2648, #2629's tangent cuts, 25 s to 120 s) and maxmineig2 (#2649,
    #2593, 2.5 s to 19 s).
  - SCIP wrong 8 and SCIP rows without a result line 16 (5 `.nl` read errors,
    7 RSS, 4 timeouts; scored unsolved since #2646).
  - Median solved wall 1.35 s, total wall 7.94 h (v0.16.0: 1.33 s, 8.38 h).
    40 walls above 35 s (23 up to 40 s, 10 at 40-60 s, 7 above 60 s). Protect
    list 136.
  - Run data: scratchpad only (`rel017/minlplib_panel`), per the no-run-data rule.
- **2026-12-23, v0.18.0 release panel (release/v0.18.0 at 60ef97997 and
  145bd4c44, which differ only in two docstrings), SP-0 harness, three arms in
  one run.** All 1,610 instances at 30 s, 6 workers, `--max-load 11`, every
  child single-threaded (`DISCOPT_MILP_THREADS=1`). The two discopt arms differ
  only in `DISCOPT_LP_ENGINE` (`rust`, the 0.18.0 default, vs `highs`). SCIP 10.0
  (pyscipopt 6.2.1) was re-run. 37 rows that ran during an outside load spike
  (21:05-21:26) were dropped and re-run before scoring.
  - rust: 823 solved, 0 wrong; split vs SCIP 717 / 116 / 106 / 671; 1,481
    incumbents returned, all `verify_point`-clean. Median solved wall 1.20 s,
    total 7.81 h; 56 walls above 35 s; protect list 135.
  - highs: 824 solved, 0 wrong; split 718 / 115 / 106 / 671; 1,493 of 1,493
    verified. Median 1.23 s, total 7.76 h; 47 walls above 35 s.
  - rust vs highs, paired: wall ratio geomean 0.992 [0.980, 1.004] over the 819
    both certify. Rust only: batchs151208m, blend721, rsyn0820m03m, tln6. HiGHS
    only: crudeoil_lee1_08, gastrans582_freezing30, gastrans582_freezing30_95,
    gastrans582_warm31_95, st_e32. One rep each, so edge rows are not resolved.
  - SCIP 833 solved, 8 wrong (glider50/100/200/400 reported infeasible;
    emfl050_5_5, ex8_5_3, ex8_5_4 past the best dual bound; st_qpc-m3b at -1e-6
    on an optimum of 0), 16 rows without a result line.
  - Against v0.17.0 (801, SCIP 827 in its own run): +22 on the rust arm. Not
    re-run interleaved, so the delta is not attributed.
  - Run data: scratchpad only (`rel018_run/minlplib`), per the no-run-data rule.

SCIP-only by bucket (A no point / B optimal incumbent, bound open / C
suboptimal, bound open / D suboptimal, bound at optimum):

- **2026-12, v0.15.0.** 26 / 49 / 86 / 9.
- **2026-12-11, main 4c0b6c6ab.** 29 / 57 / 76 / 5.
- **2026-12-13, main b075204dc.** 21 / 63 / 72 / 6. Open-bound rows (B + C)
  by route: lp_nlp_bb 59, native-spatial 43, spatial-bb 16, highs-milp 9,
  other 8. SP-12 and SP-13 are drawn from the first two.
- **2026-12-19, v0.17.0 (SCIP re-run).** 15 / 43 / 66 / 5.
- **2026-12-23, v0.18.0, rust arm (SCIP re-run).** 19 / 35 / 57 / 5.

SCIP-only by route (lp_nlp_bb / native-spatial / spatial-bb / highs-milp /
native-milp / none / other):

- **2026-12, d899cbc76.** 64 / 49 / 41 / 7 / 3 / 4 / 2.
- **2026-12-11, main 4c0b6c6ab.** 62 / 47 / 38 / 11 / 2 / 4 / 3 (other:
  local-nlp, convex-nlp, one #2469 heuristics-first exit).
- **2026-12-13, main b075204dc.** 59 / 51 / 34 / 9 / 2 / 3 / 4 (other:
  local-nlp, convex-nlp, two #2469 heuristics-first exits).
- **2026-12-19, v0.17.0 (SCIP re-run).** 40 / 50 / 21 / 2 / 2 / 11 / 3 (other:
  convex-nlp, two #2469 heuristics-first exits).
- **2026-12-23, v0.18.0, rust arm (SCIP re-run).** 36 / 36 / 18 / 0 / 4 / 18 / 4
  (other: convex-nlp, three #2469 heuristics-first exits).

Item status board (status; flag; outcome; solved delta from SP-0):

- **SP-0.** done; no flag; harness committed
  (`discopt_benchmarks/scripts/scip_parity_panel.py`); latest §5 row is
  main b075204dc (2026-12-13), protect list 85 instances (§6).
- **SP-1.** falsified; `DISCOPT_MILP_PRIMARY_FULL_BUDGET` not built; 0 of 6
  certify with the full budget (§6).
- **SP-2.** stale; `DISCOPT_EXIT_RESUME` not built; 2 rows selected, below
  `min set` 3 (§6).
- **SP-3.** falsified; nothing built; 0 of 8 convert (§6).
- **SP-4.** done (graduated); `DISCOPT_OA_NODE_CUT_CAP_SCALE`; +2 new
  (squfl020-040, squfl025-025), 0 lost; separator families not built. SP-0
  rerun 2026-12-13; separator families moved to SP-12.
- **SP-5.** falsified; `DISCOPT_KERNEL_MIP_CUTS` not built; root MIP cuts close a
  median 0.04 of the root gap on 33 instances, and the RLT/minor reading explains 4 (§6).
- **SP-6.** falsified; `DISCOPT_KERNEL_BESTBOUND_NLP` not built; the seeded
  optimum converts 3 of 11 that do not already solve (§6).
- **SP-7.** falsified; `DISCOPT_KERNEL_ADMIT_*` not built; the largest decline
  family is the #2422 slab-cover guard (11 of 12), and the two cheap levers under
  it convert 0 of 6 (§6).
- **SP-8.** falsified; nothing built; a phase holds half the wall on 1 of 16
  rows probed (hvb11); gastrans582 (17 with optimum 0) needs one feasible point
  that neither engine finds at 120-240 s (§6).
- **SP-9.** falsified; nothing built; SCIP's root bound is 0 too, and lifting
  the #2013 stall guard converts 0 of 7 (§6).
- **SP-10.** falsified; nothing built; the largest pre-node phase is 4.4% of
  wall on the selected set, all of them together 13% (§6).
- **SP-11.** falsified; nothing built; 3 of 10 corrected rows certify at 120
  s, below the kill bar of 4; node cut rounds 4: 0 new, 1 lost (§6).

- **SP-12.** falsified; `DISCOPT_LP_NLP_BB_ROOT_SEPARATORS` not built; no
  family SCIP's bound depends on is missing from the lazy master's root
  loop (§6).
- **SP-13.** falsified; `DISCOPT_KERNEL_ANCHORED_ROWS` built and retired
  before merge; the node LP got 0.13x cheaper per node on the 21 rows,
  and the 49-row panel shows 0 newly solved, 0 lost (§6).

Defects fixed along the way (no flag; not plan items):

- **Box clip vs exit gate** (#2523, merged). +1 new (maxmineig2), 0 lost. The
  funnel projection and the #1537 E repair no longer trade a point the exit
  gate passes for one it refuses (§6).

## 6. Falsification log and measurement record

House style: date, what was claimed, what was measured, the command, the commit,
what changes in the plan. Newest last.

- **2026-12-10, PLAN-1. "The deficit is speed."** Falsified. 23 of 170
  SCIP-only instances solve at 45 s. SCIP's median wall on the 170 is 10.9 s.
  The plan ranks bound closure first.
- **2026-12-10, PLAN-2. "The deficit is missing incumbents."** Mostly
  falsified. 26 of 170 have no point; 9 are purely primal-limited; 135 have an
  open dual bound, and where both gaps exist the dual gap is the larger on 59
  of 80.
- **2026-12-10, PLAN-3. "One SCIP separator family explains its advantage."**
  Falsified. With all separators off SCIP solves 10 of 26; with any one family
  off it solves 13 to 16 of the 16 cut-dependent ones. The families are
  redundant; SP-4 and SP-5 are written around a cut loop, not one separator.
- **2026-12-10, PLAN-4. Instrument error, retracted.** The first oracle-seed
  run mapped SCIP's solution by `getVars()` order, which is sorted by variable
  type; 37 of 46 seeds failed verification and were discarded. Only the 8
  all-continuous rows were valid. Fixed by sorting on `getIndex()`.
- **2026-12-10, ORACLE-2. "A better incumbent would certify the kernel and
  Python-tree instances."** Mostly falsified. With SCIP's optimum seeded at the
  start, 5 of 41 certify in 30 s; 36 keep an open bound (§1.5). Probe:
  monkeypatched `discopt._early_primal.run`, HEAD `d899cbc76`, 3 workers. SP-6
  dropped from rank 4 to rank 8 and its gain from 5-9 to 3-6; the evidence for
  SP-5 (kernel bound) is stronger for it.

- **2026-12-10, SP-1. "Giving the MILP route its full budget converts 2-5."**
  Falsified by its kill criterion; nothing built. Selection (v0.15 rows,
  uncertified with an incumbent, wall < 24 s) gave 15 rows, 7 on `highs-milp`.
  graphpart_clique-30 already certifies on main (16.9 s), leaving 6. The 20 s exit
  is real (HiGHS got `time_limit=19.19` of 30), but its cause is not the #1634
  cross-solve that the item named. `Model.solve` withholds the 35% #844
  `lp_spatial` fallback reserve because the original binary QP is in scope. The
  reformulated MILP then goes to HiGHS, which has no #917 incumbent-gated reclaim
  point (`incumbent_time_extension` is not passed to `_solve_milp_highs`).
  Entry run with `DISCOPT_LP_SPATIAL_FALLBACK=0` (HiGHS gets the whole budget),
  2 reps per arm, `d899cbc76`-based main at `0f1b0415e`: certified in both
  full-budget reps on 0 of 6; graphpart_3pm-0344-0344 certified in 1 of 2. Kill
  criterion "fewer than 2 of the selected solve with the full 30 s" fires. These
  instances are bounded by HiGHS's search on the linearized binary QP, not by
  the withheld 10 s. The missing reclaim point is a real budget defect, but by the
  owner rule it ships only with a solved instance; record it, do not build it
  here. Next: SP-2.

- **2026-12-10, SP-2. Stale.** Selection rule on v0.15 rows and re-measured on main
  (`0f1b0415e`): 2 rows (alkyl, gap 1.00e-4; maxmineig2, 1.68e-3), below
  `min set` 3. ex8_5_1 misses the rule (absolute gap 1.4e-6 at an optimum near
  zero, so relative gap 0.78). Not built.
- **2026-12-10, SP-3. "Removing one setup cause converts 1-3."** Falsified for
  solve count at 30 s. Selection: v0.15 rows with zero nodes or wall > 35 s that
  SCIP solves, 8 rows. Re-measured on main, all 8 still unsolved. Per-instance
  entry results:
  - johnall: the #2462 generic cone pre-gate holds 26 of 31 s
    (`extract_quadratic_support` distributing products of 16M terms). A degree
    gate in `cone_candidate` (abstain when `_expression_degree > 2`, 190 rows)
    removes it, but the solve still ends with 0 nodes. Factorable-work scan 12 s,
    convexity termwise rules 6 s, objective convexity 5 s, OBBT 4 s and
    `validate` 4 s follow.
  - ibs2: the convex kernel's tree holds 30 s and returns no point.
    `DISCOPT_CONVEX_KERNEL=0` gives the convex route: feasible, 4 nodes, gap open.
    The route pre-check also raised `RecursionError` (logged, not fatal).
  - emfl050_3_3: `convex-nlp` POUNCE solve ends at its iteration limit; no
    alternative NLP solver is installed here to test.
  - arki0003: `local-nlp`, no dual bound by design, no point in 30 s.
  - watercontamination0202: setup spread over heuristics-first 15 s, kernel trivial
    point 8 s (`verify_point` 4 s per call), linear rounding 7.5 s, degree profile
    6 s; no single phase above 60%.

  The defects are real (an unbounded pre-gate, a `RecursionError` in a pre-check,
  per-call `verify_point` cost), but none converts an instance on its own. By the
  owner rule, nothing ships. SP-1 and SP-3 are two falsified items in a row, a §0
  escalation: the bucket estimate "budget and exit defects, 5-10" (§2) is
  wrong, now measured at about 0. The cut-closure buckets behind SP-4 and SP-5
  are not contradicted by this.

- **2026-12-10, escalation after SP-3.** SP-1 and SP-3 were two falsified items in
  a row, a §0 escalation; the loop stopped and reported. The owner then restarted
  it at SP-4 ("restart the loop at SP-4"), with the falsified-in-a-row counter
  starting fresh there. The SP-4 build that followed was that deliberate restart,
  not a skipped escalation.

- **2026-12-10, SP-4. "The master's cut loop closes less root gap than SCIP's."**
  Confirmed, and one cause converts instances. Root gap closed on 19 pairs:
  median 0.513 (discopt) vs 0.648 (SCIP default); kill criterion not met. The
  statement above that the lazy master's root loop is c-MIR only is wrong: it
  runs Gomory, knapsack cover and c-MIR. Entry step 4 (existing knobs) found the
  lever: the fractional-node ECP row cap is a flat 500 rows per solve, while the
  hook cuts each nonlinear row and each disaggregated epigraph column
  separately. Built `cap = max(500, 8 * n_objects)` (unchanged at 62 objects or
  fewer), not the `ROOT_SEPARATORS` selector the item proposed. Panels (30 s, 2
  reps, OFF vs ON, every incumbent verified): the 39 instances the rule fires on
  (by a census of the corpus), solved runs 27 -> 33, newly solved squfl020-040
  and squfl025-025, none lost, 0 wrong; protect panel (81), 157 -> 158, none
  lost. Graduated default ON. Measurement in `performance-plan.md` §143. The
  remaining SP-4 bucket (rsyn*m, clay, no7, sssd, the layout instances) is not
  moved by this; the separator-family part stays open in SP-4. Next: SP-5.

- **2026-12-10, SP-5. "The kernel loses mixed-integer nonconvex models for lack
  of MIP cuts."** Falsified by its kill criterion; nothing built. Premise checked:
  `spatial_kernel.rs` and `spatial_tree.rs` call no MIP separator. Selection
  (SCIP-only, `native-spatial`, integer columns, linear rows): 33 rows. Offline
  proxy, per instance: the uniform McCormick relaxation on the Rust FBBT root box
  (`build_milp_relaxation` with `bound_override` from `tightening.fbbt_box`),
  its LP bound, then the in-house MILP driver at `max_nodes=1` with the strong
  root budget (500 cuts, 50 rounds, selection, c-MIR; Gomory, knapsack cover and
  c-MIR families). 27 rows measurable (6 had no finite LP bound or a zero gap),
  27 checks that the cut bound stays at or below the reference optimum, 0
  violations. Root gap closed: median **0.04**; above 0.25 on 8 (eniplac 0.96,
  unitcommit2 0.89, chp_shorttermplan1a 0.64, blend531 0.59, ghg_1veh 0.59,
  ex1233 0.58, blend721 0.34, edgecross14-039 0.25); 0 on the crudeoil_lee*,
  sfacloc2_* and watertreatnd rows. The median clause fires.
  The plan's fallback, SCIP's `norltminor` arm (rlt, minor, interminor, intobj,
  closecuts, eccuts off) on the same 33 at 30 s, one thread: default solves 33
  (`optimal` or `gaplimit` at 1e-4), `norltminor` solves 29, losing
  crudeoil_pooling_ct2, crudeoil_pooling_ct4, ex1233 and forest; carton7 and
  watertreatnd_conc take about 4x the nodes; on 18 the node count is identical,
  so the family never fired there. RLT strength explains at most about 6 of 33.
  Instrument note: `scip_abl2.py` prints no objective, so the generic classifier
  scored every ablation row "other"; re-scored from SCIP's status. Neither
  reading is this bucket's lever; the plan's counter-evidence (tree size and
  node throughput, performance-plan §126-132.3) stands. The 8 instances with high
  proxy closure are a candidate set for a later, narrower item. Falsified count:
  1 (SP-4 shipped). Next: SP-6.

- **2026-12-11, SP-6. "Start points at best-bound nodes find the optimum where
  the bound is already there."** Falsified at step 1; nothing built. Selection
  (SCIP-only, bound within rel 1e-3 of the reference, incumbent not within
  tolerance): 11 rows. Oracle probe (`plan/oracle_one.py`, SCIP's solution as the
  #2471 early seed, 2 reps at 30 s, tree at `1d7bbbb6c`; the 4 missing SCIP
  solutions generated with `scip_sol.py`, 120 s): the seed verifies on 10 of 11
  (maxcsp's is rejected), and 6 certify in both reps: kan_peaks_h1_n2_g3, maxcsp,
  pooling_foulds3stp, pooling_foulds4stp, pooling_foulds5stp and sssd15-06.
  Unseeded control on the same tree, 2 reps: maxcsp and sssd15-06 certify in
  both, kan_peaks_h1_n2_g3 in 1 of 2. So the seed converts 3 instances cleanly
  (the pooling_foulds*stp family) and 1 partly, below the criterion's 5. This
  reads "certifies" as "certifies because of the seed"; counting the 2 that
  certify without it would give 6 and pass, which measures nothing about the item.
  Finding on the way, not shipped (it converts nothing): on kan_peaks_h1_n2_g24
  a verified seed (-5.1022) is declined by the kernel (its model's row 169
  allows 1.1e-6 and the point is off by 2.0e-6, while the declared model accepts
  it), and `Model.solve` adopts the early seed only when the route returned no
  incumbent (`modeling/core.py`, #2471 block). The route returned 2.2991, so the
  better verified point was dropped and the worse one published. The block's
  premise "when the route has one, it already saw the seed or found better" is
  false whenever the kernel declines a seed. Falsified count: 2 in a row (SP-5,
  SP-6), a §0 escalation: the loop stops and reports.

- **2026-12-11, escalation after SP-6.** SP-5 and SP-6 were two falsified items
  in a row, a §0 escalation; the loop stopped and reported. The owner then said
  to fix defects found along the way and to take the next step most likely to
  increase solves. The seed-adoption defect found in SP-6 shipped as #2518 (with
  #2520), and the loop resumed at SP-7, the next item in execution order, with
  the falsified-in-a-row counter starting fresh there.

- **2026-12-11, SP-7. "Removing the commonest kernel decline moves small
  continuous models to the kernel, which solves them."** Falsified; nothing built.
  Selection (SCIP-only, route `spatial-bb`, `nint == 0`): 14, plus 10
  mixed-integer rows with root under 10 s. Instrument defect found and fixed in
  this PR: `scripts/kernel_decline_scan.py` traced only
  `build_spatial_kernel_spec`, which since the #2421 refactor returns through
  the nested `_attempt`, so every decline read as the outer `return spec` line;
  the scan now records `_attempt`'s return lines, and takes a time limit
  (`--time-limit`, default 3 s) because a 3 s solve never reaches the producer
  on a model with a longer setup (gastrans582: 0 calls at 3 s, accepted at 30 s).
  Its executed count also counted crashed children, so a run where every child
  failed printed `EXECUTED 3` and exited 0; it now counts traced records only.
  Result, all 24 rows (decline sites at `spatial_producer.py` as of
  `d258a152a`; the 10 rows with no producer call at 3 s re-scanned at 30 s):
  - Open box, the #2422 clamp-and-slab cover (13). The first producer call sees
    infinite bounds and declines: a free column is a lifted term's factor
    (line 1561: ex7_3_4, ex7_3_5, ex8_1_5, ex8_1_6, hybriddynamic_varcc, prolog,
    wager, product2), an affine power on an open column (1031: prob07,
    wallfix), an unclaimed tangent placeholder (1531: mhw4d), an objective
    column unbounded in its cost direction (1543: maxmineig2), or, at 3 s, the
    build deadline (933: sepasequ_convent, 41 open columns). The clamp retry is
    then accepted by the producer and rejected by the cover. Probed at 30 s on
    12 of the 13 (all but product2): 11 end `slab_unprovable`; maxmineig2 has
    199 open sides, above the cover's 64, so the cover never prices it.
  - Accepted by the producer, lost after it (6): ex6_2_14 (the kernel declines
    after its tree starts, #1656), ex7_3_6 (reference-infeasible; ends
    `unknown` at about 10 s), chp_shorttermplan2a, crudeoil_lee4_05 and
    watertreatnd_flow (the Python tree runs after the #2421 seed gate, as on
    gastrans582 in SP-8), carton9 (on the kernel at 30 s on main).
  - Other producer declines (2): ann_peaks_exp (probe placeholder row, line
    930, then the sub-box retry fails the `exp` root check, 1682), t1000
    (trilinear and multilinear maps, 978).
  - Never ask the producer (3): chimera_mis-01 and -02 (HiGHS MILP route; both
    certify on main at 30 s, so they are no longer SCIP-only), hvb11 (nonlinear
    tightening holds 18.7 of 31 s; no call at 30 s).
  The largest family is the cover, a soundness guard, so by the kill criterion
  the item is rewritten to the defect it detects: no rigorous floor on a slab
  outside the clamp. Per slab (`fbbt` and relaxation-floor probes, tree at
  `d258a152a`) it has three causes: (a) the clamped box itself is infeasible
  (prob07, wager), (b) the slab relaxation has no valid objective floor
  (ex8_1_5, ex8_1_6, mhw4d, prolog), (c) the slab floors equal the root floor
  and lie below the optimum (ex7_3_4 0 vs 6.27, ex7_3_5, wallfix 0 vs 1,
  hybriddynamic_varcc, and sepasequ_convent: root floor 18.29 against a best
  known 482.5, 12 of its 41 slabs floor at the root value and 13 slab LPs do
  not finish at a 5 s cap). Running FBBT on the slab box before the floor
  changes no floor on (c). Interleaved A/B at 30 s on (a)+(b), 1 rep (rep 2
  stopped once
  rep 1 converted nothing): the separable objective floor in `relaxation_floor`
  (it skips it, unexplained) admits ex8_1_6, whose clamped kernel run then fails
  to certify in its half budget; a 1e5 clamp leaves prob07 and wager unprovable.
  0 of 6 convert. What would: native open-column support in the kernel, or a
  slab branch and bound; neither is a class fix of this item's size.
- **2026-12-11, SP-8. "One root phase holds most of the wall on the Python-tree
  instances."** Falsified; nothing built. Selection (v0.15 rows, SCIP-only,
  route `spatial-bb`, not optimal, `nodes <= 20`): 31, of which 17 are
  gastrans582 variants and 14 are others. (SCIP-only holds 18 gastrans582
  variants; the eighteenth has more than 20 nodes. 17 have reference optimum 0;
  freezing27 is reference-infeasible.) Phase probe without a profiler
  (`perf_counter` wrappers on the setup phases, each split by whether it ran
  inside `solve_model`; main at `dbfa490e0`, 30 s, one at a time) on all 14
  others and two gastrans variants: only hvb11 has a phase above 50% of the
  wall (nonlinear tightening, 18.7 of 31.0 s inside `solve_model`, 0 nodes). The
  kill criterion needs 10. The two gastrans variants split identically
  (cold13 and mild10: heuristics-first 9.0 s, relaxation builds 7.2 s, kernel
  probe 3.0 and 2.4 s, 3 nodes), which is the evidence that one stands for the
  family. gastrans582_cold13 in full: wall 30.8 s; outside `solve_model` 11.7 s
  (heuristics-first 9.0, early primal 1.9, nonlinear tightening 0.7); inside it
  19.1 s (relaxation builds 7.2, kernel probe 3.0, convexity classification
  2.3, cone pre-gate 1.0, nonlinear tightening 0.7, tree and the rest 4.9).
  Shares are of the solve's wall. An earlier cProfile of the same instance
  showed 0 nodes where this shows 3; the profiler's overhead is the difference.
  The family is a pure feasibility problem with its bound already optimal: one
  point certifies each of the 17. More time does not help: no point at 120 s (7
  nodes) or 240 s (31 nodes). The kernel accepts the model (0 infinite bounds
  at 30 s), but its root probe hits its cap at node 1 and the #2421 seed gate
  skips the trial (`trial_skipped`); given 90 s the trial runs 16.8 s, 15
  nodes, no point. SCIP (60 s limit, one thread): presolve to 598 vars (78
  binary) and 1007 rows, root 11.5 s, first point from `shifting` at node 23,
  depth 20, optimal in 11.8 s. The gap is presolve size reduction, node
  throughput and LP rounding in a dive together; none is a cheap class fix.
  Findings on the others, not built: hvb11's nonlinear tightening (18.7 s, no
  tree); maxmineig2 returns `feasible` at 6.0 s of 30 with gap 1.7e-3 and the
  rest of the budget unspent; chimera_mis-01 and -02 now certify on main.
  Falsified count: 2 in a row (SP-7, SP-8), counted from the resume recorded
  under "escalation after SP-6": a §0 escalation, so the loop stops and
  reports.
- **2026-12-11, escalation after SP-8.** SP-7 and SP-8 were two falsified items
  in a row; the loop stopped and reported. The owner said "resume it", and the
  loop resumed at SP-9 with the counter starting fresh.
- **2026-12-11, SP-9. "The p_ball bound is a root gap that one SCIP switch
  explains."** Falsified; nothing built. Re-measured on main (`dbfa490e0`, 30 s):
  the v0.15 rows are stale. SP-4's cap scaling already certifies
  p_ball_10b_5p_3d_m and lifts p_ball_10b_5p_4d_m (bound 65.0 of 71.4) and
  p_ball_15b_5p_2d_m (4.37 of 6.60); five end at bound -1e-12 after 1900-3200
  nodes (10b_7p_3d, 20b_5p_2d, 20b_5p_3d, 30b_5p_2d, 30b_5p_3d), all incumbents
  verified. Structure: ball centres in [0,10]^d, binary point-to-ball
  assignments in big-M convex quadratic rows, an L1 objective over centre
  pairs; at a fractional assignment every big-M row relaxes away, so the root
  bound is 0. Selected set: the 7 SCIP-only rows on `lp_nlp_bb` that main
  leaves uncertified at 30 s (the rule in the item; all 7 end with the final
  bound at the root bound except 10b_5p_4d and 15b_5p_2d, which SP-4 lifted).
  SCIP ablation on all 7 (60 s, one thread, six arms: default, presolve off,
  separators off, propagation off, nonlinear propagation off, both off; 42
  runs): every arm certifies every row except 3 runs in the weakest arms
  (20b_5p_3d both off; 30b_5p_3d propagation off and both off), and the root
  dual bound is 0.0 in every run that reports one (two report SCIP's 1e20 "no
  root bound" value). Nodes, default / presolve off / separators off /
  propagation off / nonlinear propagation off / both off: 20b_5p_2d 2212 /
  2368 / 3154 / 9647 / 10653 / 40260; 15b_5p_2d 1708 / 1457 / 2328 / 5025 /
  5223 / 17795; the other five scale the same way. The kill criterion's second
  half, on the smallest row (p_ball_15b_5p_2d_m, `writeProblem` before and
  after presolve): presolve fixes 5 assignment binaries to 0 and drops their 5
  rows; the other 70 big-M rows keep the same M and right-hand side to 1e-9.
  So no switch explains a root difference (there is none) and presolve does not
  tighten the big-M rows; by the kill criterion the cause is in the tree: node
  propagation and separation together. On 20b_5p_2d discopt runs 3045 nodes in
  30 s on main and 3319-3543 in the four A/B runs below, between SCIP's
  default and its weakest arm. Two tree-side checks: more node cuts
  (`DISCOPT_OA_NODE_CUT_ROUNDS=6`, `DISCOPT_OA_NODE_CUT_CAP=8000`) leave 20b at
  bound 0 and halve the node rate; and the route stops at about 14 s of 28 s on
  the #2013 bound-stall guard (dual bound flat over 6.9 s) and falls back. An
  interleaved A/B of `DISCOPT_CONVEX_ROUTE_BOUND_STALL` 1 vs 0 on the 7
  unsolved, 2 reps at 30 s (28 runs, all incumbents verified): 0 of 7 certify in
  either arm; the five stay at bound -1e-12 with the full budget on the route,
  and on the two partly lifted ones the guard-on arm's bound is higher in 3 of
  4 runs (10b_5p_4d: 66.5 vs 15.6 and 65.0 vs 9.3; 15b_5p_2d: 4.84 vs 1.36,
  then -1e-12 vs 0.89). The guard is
  not the cause. What would move this class: propagating a fixed assignment's
  convex row into a box on the ball centre at master nodes (SCIP's nonlinear
  propagation) together with node separation; a master-node propagator for
  convex rows is an engine project. Falsified count since the resume: 1.

**Defect fixed along the way: box clip vs exit gate (2026-12-11, #2523).** The
SP-8 phase probe flagged maxmineig2 exiting `feasible` at 6 s of 30. The
NLP-relaxation pump's point verifies at the optimum (0.3955067), but 47 columns
sit ~1e-12 under a 1e-8 lower bound. Clipping them puts row 38 1.857e-5 out,
which is inside the search's 1e-4 test and outside the 1e-6 exit gate. Two
places took the clip anyway. First, the #2483 incumbent funnel: the tree closed
against the clipped point and the exit gate refused it. Second, the #1537 E
repair, which then moved 61 columns by up to 0.036 and published 0.39617.
Either fix alone leaves the instance uncertified; both are in #2523.

Panels, main vs branch on one built extension, arms interleaved:
- Near-miss set (SCIP-only rows `feasible` with gap at most 1e-2 at 30 s; 13
  rows, 30 s, 2 reps): maxmineig2 certified in both ON reps and neither OFF rep,
  incumbents verified. The other 12 are unchanged.
- Protect panel (74 in-repo instances, 20 s): 59 certified in both arms, no
  status, certificate or objective changes.

Of the two SCIP-only rows that showed the exit-gate message, this was the
convertible one; ex7_3_6 is reference-infeasible.

- **2026-12-11, SP-10. "A fixed share of the budget before the first node
  separates the 45 s solves from the 30 s ones."** Falsified; nothing built.
  Selected set: the 23 SCIP-only rows that solved at 45 s and not at 30 s on
  v0.15, plus 40 jointly solved instances sampled evenly by wall. Phase
  profile (`perf_counter` wrappers around the setup phases, no profiler), 30 s,
  main `d96790a31`, 2 reps, 126 runs; none crashed and every run's hooks fired.
  - Selected set, 1260 s of wall: relaxation build 4.4%, convexity
    classification 3.2%, early primal 2.3%, SOC rewrite gate 2.1%, nonlinear
    tightening 0.9%, heuristics-first 0.4%; together 13%. The native kernel's
    tree (18%) is the search, not setup. The kill criterion (no pre-node phase
    above 15%) fires.
  - Jointly solved 40 (336 s): classification 6.5%, SOC gate 5.4%, early
    primal 4.2%.
  - Two selected rows are setup-bound, each alone: t1000 (relaxation build 22
    of 32 s) and st_e32 (root bound at 21 s). Five of the 23 already certify at
    30 s on main in both reps, and squfl025-040persp in one of two.
  - A class below the bar: the `persp` squfl rows and emfl100_5_5 spend about
    12 of 31 s before the OA search (squfl030-100persp, squfl040-080persp,
    emfl100_5_5; 3.5 s on squfl025-040persp). On squfl030-100persp:
    classification of the original model inside the SOC rewrite's pre-gate,
    4.3 s; the rewrite itself, which turns all 3000 rows to norm form, 6.8 s
    including that pre-gate; then a second classification of the rewritten
    model, 2.1 s. The cost is per-row classification (9,100 rows; the
    fractional-epigraph pattern alone 2.7 s self time over 3000 calls).
    Reusing the first classification for rows the rewrite leaves alone, and a
    cheaper pattern check, is bound-neutral and the lever for this class; it
    is not an SP-10 implementation under the criterion.
- **2026-12-11, escalation after SP-10.** SP-9 and SP-10 are two falsified
  items in a row since the resume; the loop stops and reports.
- **2026-12-11, SP-10 addenda (owner review of #2525).** Three corrections to
  the SP-10 entry. The SP-1 subtraction was not applied: graphpart_3g-0444-0444
  is in both selected sets. Without it (22 rows) the largest pre-node phase is
  relaxation build at 4.56% in both reps, and all pre-node phases 13.84% /
  13.68%. The reps were not interleaved: rep 1 over all 63 names, then rep 2
  (2 workers, one arm). Spread with the 23 rows as run: relaxation build 4.42%
  / 4.42%, all pre-node 13.41% / 13.26%. The kill verdict stands.
- **2026-12-11, persp pre-search cost (owner-directed after the escalation).**
  Claimed in the SP-10 entry: cheaper classification is "the lever for this
  class". Retracted: it is real, but it converts nothing at 30 s. Two exact
  shortcuts were built:
  - `classify_fractional_epigraph_constraint` needs exactly two scalar
    variable objects but listed all of them for every row, which made a model
    classification quadratic. One classification of squfl030-100persp went
    from 2.55 s to 1.43 s (3 interleaved reps, sd 0.37 / 0.20), same verdict.
    The SP-10 figure of 2.7 s for this pattern was cProfile time.
  - The squared-SOC pass classified the whole caller's model for the generic
    detector's pre-gate even when every cone row is structural. The generic
    detector then has no row it can act on. A pre-check now decides that
    exactly first. Corpus check, all 1609 MINLPLib instances, rewritten model
    with and without the pre-check: the shortcut fires on 18 (squfl*persp,
    emfl*), all 18 identical (rows, forms, untouched rows by identity, new
    bodies). The rewrite fell from 0.4-9.1 s to 0.09-2.2 s (squfl040-080persp
    6.0 s to 1.3 s, emfl100_5_5 8.1 s to 1.0 s).
  - End to end, 8 affected instances, 30 s, 2 reps, old/new interleaved, all
    incumbents verified: wall to the first OA cut 2.2 s less on average (sd
    1.7, n 12), 3 to 6 s on the large ones. Certifying rows unchanged in node
    count and objective (squfl010-025persp 1, squfl010-080persp 8,
    squfl025-025persp 14, emfl100_5_5). Newly solved: 0.
  - Why 0: with the whole budget, squfl025-040persp certifies at 52 s;
    squfl030-100persp (gap 2e-4) and squfl040-080persp (gap 9e-4) are open at
    60 s after 4 nodes. After about 20 s of set-up, a node costs about 9 s:
    fixed NLP 35%, master LP tree 20%, the HiGHS primal phase 20%, ECP and OA
    cut generation the rest (in-process stack samples, 154 over 40 s). The
    lever for this class is the per-node cost of the OA search, not set-up.
    With the freed time, squfl030-100persp now finds 363.0939 (reference
    363.0938) in both reps at 30 s, where it ended at 1515.0.
- **2026-12-11, SP-11. "The sssd gap is last-mile."** Falsified by its kill
  criterion; nothing built. Main `3988b739d`. Every figure below is from runs
  made one at a time (a solve uses about 3.4 cores; two at a time inflated
  walls about 2x, which first put three rows that certify at 30 s into the
  open set; corrected on review of #2529).
  - Selection as written (§4 SP-11) on the v0.15 panel: 19 rows, of which 3
    are open on `lp_nlp_bb` on main at 30 s (squfl020-150persp,
    squfl025-040persp, squfl030-100persp), below `min set` 8. The clause
    "incumbent within tolerance of the reference" removes the family the
    item is about: 14 sssd rows were `feasible` on v0.15 at gap 3e-4 to 7e-3,
    all with an incumbent 1e-4 to 6e-3 above the reference.
  - Corrected set: those 14 at 30 s on main, 2 reps. Four certify in both
    (sssd15-06 17.6 s, sssd15-06persp 24.4 s, sssd16-07persp 24.0 s,
    sssd15-08persp 24.0 s; open on v0.15, not attributed to one change); 10
    are open in both.
  - Kill criterion, the 10 at 120 s: 3 certify (sssd15-08 59.7 s, sssd16-07
    57.1 s, sssd18-08persp 84.5 s), fewer than 4, so it fires. The bound still
    moves on the other 7 (its gap to the reference at 30 s / 119 s: 2.1e-4 /
    7.1e-5 down to 6.1e-4 / 4.5e-4), and 4 of them also hold incumbents 2e-4
    to 7.4e-4 above the reference: a primal gap as well as a bound tail.
  - Levers, for the record. 120 s, single runs two at a time (walls inflated
    as above): `DISCOPT_OA_NODE_CUT_ROUNDS=4` and `DISCOPT_OA_NODE_CUT_CAP=2000`
    certify 6 and 5 of 13. Interleaved check of the first, 30 s, 2 reps, one
    run at a time, 14 rows, incumbents verified: 0 new and 1 lost
    (sssd15-08persp certifies at 24 s by default and in neither rep with 4).
    Neither is adopted.
  - What would move the 7: both halves at once, a better incumbent (4 rows)
    and a faster bound tail. The item's sketch (reduced-cost fixing with the
    NLP incumbent, OA rows at the incumbent) addresses the bound only.
- **2026-12-11, resume after SP-10.** SP-9 and SP-10 were two falsified items
  in a row; the loop stopped and reported. The owner said "speed up the
  perspective family, then sp-11": the persp pre-search work (#2528, not a
  plan item) ran first, and the loop resumed at SP-11 with the counter
  starting fresh.
- **2026-12-11, after SP-11.** Falsified count since the resume: 1, so §0
  does not stop the loop. The next item in the execution order is SP-0, the
  one item still open.
- **2026-12-11, SP-0.** Harness committed and run on main 4c0b6c6ab (solver
  code 64c6d5ae5, #2528), 1609 instances x 30 s, 3 workers, discopt
  single-threaded; SCIP rows reused from the plan's first run (pyscipopt
  6.3.0). The classifier was ported from the scorer the plan was measured
  with and agrees with it on all 1609 SCIP rows. Result: discopt 682, SCIP
  790, split 623 / 167 / 59 / 760, discopt wrong 0. Every incumbent
  returned passes `verify_point` (1394); 7 rows were hard-killed at 90 s, 6
  of them before any result line, so their incumbents are unknown and they
  score `other`. 21 instances have no row in `minlplib.solu`; neither
  solver solves one, so they move no count. Against the v0.15.0 row (682, split 620 / 170 / 62 / 757)
  the SCIP-only set is 3 smaller, within the run-to-run edge of about 5 and
  under a different thread setting, so this row does not by itself confirm
  the loop's 3 newly solved instances; their A/B runs (§6 SP-4, #2523) do.
  The test solves 3 tiny instances end to end (ex1221, nvs01, st_e13), as
  the done clause asks.
  The container restarted at 1128 rows; the run resumed from its results
  file. A duplicate runner overlapped 3 instances for about 10 s; they were
  re-run alone with unchanged outcomes. Of the 79 walls above 35 s, most is
  parse and verification time, but 15 solves overrun the 30 s limit on their
  own clock (`wall_time` up to 75.5 s, junkturn; 63.8 s,
  acopf_case13659pegase_qcqp; 48.8 s, pedigree_sim2000). junkturn printed
  its result line (`time_limit`, no incumbent, so nothing to verify) and was
  then killed during interpreter teardown, which is why its row carries both
  a status and the kill. Every plan item
  is now done, falsified or stale; the loop has no open item.
- **2026-12-13, SP-0 rescore and two new items.** Run on main b075204dc
  (solver 77b28049e), 1609 x 30 s, 3 workers, discopt single-threaded, SCIP
  rows reused (pyscipopt 6.3.0). The container restarted twice (at 817 and
  1036 rows); the run resumed from its results file each time. Result in
  §5: 691 vs 682 two days earlier, 13 in and 4 out. Claim checked before
  recording: the 17 movers re-run interleaved against a build of the 12-11
  commit (436954802), 2 reps each. One clean gain (sssd15-06persp), no clean
  loss, 16 edge rows; kall_circlesrectangles_c1r13, which went from 12.6 s
  certified to a time-out, certifies in both reps on both builds (11-14 s).
  So run-to-run spread between two full SP-0 runs is about 15 instances,
  not the 5 §8.8 states; a full-run delta under 15 says nothing by itself.
  New items drawn from the open-bound buckets: SP-12 (lp_nlp_bb, 38 rows,
  bound-limited: 30 of the 38 already reach SCIP's certifying node count)
  and SP-13 (native-spatial, 21 rows under 200 nodes in 30 s; SCIP
  certifies 6 of them in fewer nodes). Both open, entry experiments not run.
  Protect list 87 -> 85. The list is the discopt-only set plus every jointly
  solved row with discopt wall above 20 s, so it moves with wall. 16 left:
  14 still solved by both, now under 20 s (ann_fermentation_exp, clay0204hfsg,
  clay0304hfsg, clay0304m, ex8_4_1, gsg_0001, m7_ar25_1, parallel, slay06h,
  slay08m, squfl010-080, squfl015-080persp, squfl020-050persp, syn40m03m);
  arki0021 (discopt-only before, unsolved in this run) and t1000 (34.3 s
  before, past the limit now), both edge rows in the A/B above. 14 entered:
  11 of the 13 movers (the other two, nous1 and maxcsp-geo50-20-d4-75-36,
  solve under 20 s), plus three jointly solved rows that crossed 20 s:
  cvxnonsep_psig20 (19.9 -> 20.1 s), kall_diffcircles_6 (18.8 -> 23.9 s)
  and gastrans040 (11.0 -> 26.7 s). gastrans040 was not re-run; a
  regression on it was once retracted as a timing artifact, so it needs
  the interleaved A/B before anyone reads it as one.
- **2026-12-14, SP-12. "The convex route's open bound is missing separator
  families."** Falsified at step 3; nothing built. Selection: 38 rows as
  stated (b075204dc). Step 1, SCIP root (`limits/nodes=1`, one thread)
  with all separators, none, and each of 11 families off one at a time
  (aggregation, cmir, flowcover, knapsackcover, mcf, gomory+gomorymi,
  zerohalf, impliedbounds, mixing, strongcg, clique): 494 runs, 2 with no
  result (the no-cut arm of squfl030-100persp and squfl040-080persp), 38
  rows compared. Step 2, rows whose root bound weakens by more than 1e-4
  relative with the family off: cmir 24, aggregation 23, gomory 22,
  flowcover 12, clique 10, impliedbounds 9, mixing 9, zerohalf 8,
  knapsackcover 5, strongcg 1, mcf 0. The median root gap each one alone
  costs is at most 0.010 (the §8.3 redundancy). Step 3 has no candidate:
  the lazy master's root loop is the ported HiGHS separation
  (`DISCOPT_MILP_ROOT_CMIR=highs`, the default), which already runs
  aggregation c-MIR with lifted covers, tableau GMI, cliques, implied
  bounds and mod-k. Of the families SCIP's bound depends on, only mixing
  has no Rust separator, and alone it costs a median 0.0. The kill clause
  "moves the bound on fewer than 5 rows" fires with 0.
  What the root gap is, measured (discopt root = first progress check-in
  of a 30 s solve, gap closed against SCIP's no-cut root): median 0.591
  against SCIP's 0.710 on 36 rows; discopt at or ahead on 12, behind by
  more than 0.05 on 16. Those 16 are 11 rsyn*m rows (0.09-0.44 behind),
  squfl025-040 and squfl020-050 (0.48, 0.43), netmod_kar1, clay0305m and
  syn40m04m. On rsyn*m SCIP's aggregation family alone is worth 0.13-0.32
  of the root gap, and discopt's own aggregation fires: on the 11 rsyn
  rows `DISCOPT_MILP_ROOT_CMIR=0` drops its median from 0.589 to 0.320,
  and `DISCOPT_MILP_LAZY_ROOT_CUTS=0` to below SCIP's no-cut root. So the
  rsyn deficit is the strength of a family discopt has, not a missing
  one. On the two squfl rows SCIP's families explain at most 0.014; its
  0.98 root comes from somewhere other than a separator. Neither reading
  is this item's mechanism; both are recorded for a narrower item.
  Measurement in `performance-plan.md` §156. Falsified count since the
  resume: 2 in a row (SP-11, SP-12), a §0 escalation: the loop stops and
  reports.
- **2026-12-14, resume at SP-13.** The owner said "pick up the next step
  in the loop"; the loop resumed at SP-13 with the falsified counter fresh.
- **2026-12-14, SP-13 entry experiment. "One phase holds the node time."**
  Passed; nothing built. 21 rows as selected, main b075204dc, 30 s, one
  thread. Step 1 by sampling (py-spy, native, 50 Hz; Python frames name
  the phases, the kernel's own `tree/node_lp_s` gives the LP inside the
  Rust tree): the Rust tree holds 0.31-0.87 of the wall on 19 rows, and
  inside it the node LP holds 0.55 to all of it on 19 of 21 (0.22 on
  crudeoil_pooling_ct2, 0.45 on watertreatnd_flow; the sampler reads up
  to 19% low, so a few ratios exceed 1). The pre-tree seed search holds
  0.12-0.23 on the crudeoil and chp rows. Step 2: discopt's wall per node
  is a median 6.3x SCIP's (SCIP wall over SCIP nodes from its 30 s run).
  Neither kill clause fires.
  Why the node LP is slow, measured on the same rows: pivots per LP are a
  median 6.9x SCIP's LP iterations per LP (1-2x on crudeoil_lee*, 8-53x
  on pooling_foulds*stp, kan_peaks, edgecross14-039, chp, oil2), at
  0.1-2.4 ms per pivot. The warm start helps but leaves most of the work:
  with `DISCOPT_NATIVE_WARM_START=0` pivots per LP rise by a median 2.4x,
  so a warm-started child still costs 0.41 of a cold solve. The
  weak-dual cold retry is not the cause (`DISCOPT_NODE_LP_DUAL_RETRY=0`:
  pivots per node a median 1.02x). Each node LP is assembled anew from
  the node's box (`assemble_node_lp_with_cuts`), so the envelope
  coefficients the parent's basis was optimal for have changed. SCIP's
  child keeps its parent's rows, which stay valid on the sub-box, and
  adds cuts. That is the hypothesis a build would test; it is an engine
  change to the kernel's node LP, not a work limit, so it waits for the
  owner.
- **2026-12-14, SP-13 build. "A child that keeps its parent's rows makes
  the node LP cheap enough to certify."** The owner said "build the node
  LP change for SP-13". Built as `DISCOPT_KERNEL_ANCHORED_ROWS` (default
  OFF): envelope rows on an ancestor's box, each child adds rows refreshed
  on its own box for the terms reading the branched column (and any
  column whose open side closed), and starts from its parent's basis with
  the new rows' slacks basic. Valid because rows built on a containing box
  hold on the sub-box (Rust tests: feasible-point sampling, bound never
  above the per-box bound, equal to it with every term refreshed).
  Interleaved A/B on the 21 rows, 30 s, one rep: refreshing every column
  propagation narrowed to 0.9 of its width was worse than OFF (pivots per
  LP 1.12x, wall per node 1.17x); at 0.5, 0.80x and 0.82x; the branched
  column only, 0.47x and 0.13x (chp_shorttermplan1a 73 -> 773 nodes). The
  re-anchor cap (2x, 8x, unbounded) moved both medians under 2%.
  Panel (§0): the 49 `SCIP_ONLY` native-spatial rows in buckets B-D (the
  21 plus those over 200 nodes), OFF vs ON, 2 reps, 30 s, `verify_point`,
  196 solves: **0 newly solved, 0 lost**, no wrong answer. Edge only:
  crudeoil_lee1_05 (ON 2/2, OFF 1/2), sfacloc2_3_95 (ON 1/2, OFF 0/2),
  kall_circlesrectangles_c1r13 (OFF 2/2, ON 1/2), kan_peaks_h1_n2_g3
  (OFF 1/2, ON 0/2). Nodes in 30 s a median 1.68x OFF; bound at the
  limit tighter on 19 rows, looser on 18, equal on 11. Why it buys no
  certificate: the rows a node keeps from its ancestor are weaker, so
  the cheaper node bounds less, and outside the 21 the node LP is not
  most of the node (wall per node 0.13x on the 21, nodes only 1.68x on
  the 49). The plan's counter-evidence held: SCIP needs more nodes than
  discopt explored on 15 of the 21. Falsified; the owner chose to retire
  the flag. Nothing merged; the code stays on the branch above.
  Not run: the corpus flag panel and the protect panel. Measurement in
  `performance-plan.md` §157. Falsified count since the SP-13 resume: 1.
- **2026-12-14, v0.16.0: the 35 `SCIP_ONLY` rows on the Python tree.**
  The owner asked why 35 end there. On v0.16.0 at 30 s: 20 never reach
  the native kernel (gastrans582 x17, chp_shorttermplan2a, hvb11,
  portfol_robust100_09), 2 reach it in some runs (product2, t1000), 12
  are declined by it (free-column clamp 8, sqrt at 0 2, placeholder rows
  2), 1 runs it and has its result rejected (ex6_2_14). On gastrans582
  (py-spy, the phase off): the kernel attempt took 10.4 s and handed
  over on "no verified seed ... budget spent" on all 18 entries; the
  Python tree's LP is over the dense cap and runs with no LP bound.
  Retracted from the same session: a cProfile phase table (pure-Python
  passes 3-4x inflated) and "convexity 6.6 s run twice" (1.1 + 1.5 s).
- **2026-12-14. "The heuristics-first phase's budget keeps gastrans582
  from the kernel."** Entry experiment on the 20 that never reach it, 30
  s: default, no extension, phase off. 0 solved in every arm.
  Falsified: the budget is not the lever. What is: the phase finds no
  point. Its relaxed NLP from the box midpoint does not converge in 25 s
  with the exact Hessian (787-1043 iterations, every option tried; 900
  finite-difference Hessian columns checked, 0 wrong); L-BFGS converges
  in 2.2 s, and the zero start in 4.3 s. With an L-BFGS backend,
  `oa_rounding` finds a verified point on 6 of the 20 in 25 s (exact: 1).
  Its time is in the rounding MILP, through `solve_milp`'s #1634
  presolve-free cross-check (3.72 s / 29.3 s on two captured MILPs,
  1.47 s / 11.17 s through `solve_milp_point`). Not yet a build.
- **2026-12-14, constant objective. "A verified point of a constant
  objective is not certified."** 27 MINLPLib instances have a constant
  objective (`objtype`, all 0). gastrans582_cold13 seeded with a
  verified point ran 30 s and returned `feasible`, no bound; camcns,
  gancns, gastrans135 ended `time_limit` holding a verified point.
  Fixed: `Model.solve` certifies a verified incumbent of a `Constant`
  objective (bound = objective = the constant), and stops before the
  search when a pre-setup finder (#2471, #2469) already verified one, or
  the caller's `initial_solution` / `warm_start` passes `verify_point`.
  A verified caller point is also adopted into any result without a
  better one: seeded with its optimum, gancns had returned `time_limit`
  with no point (the review on #2579). Seeded at 30 s after the fix:
  camcns 0.09 s, gancns 0.11 s, gastrans135 2.1 s, gastrans582_cold13
  8.4 s, all `optimal` with no search. Plus
  the heuristic rounding MILP goes through `solve_milp_point` (it reads
  only the point). Interleaved A/B on the 27, v0.16.0 vs the branch, 2
  reps, 30 s, every incumbent verified: **3 newly solved (camcns,
  gancns, gastrans135), 0 lost**; korcns 14 s -> 0.8 s, gastrans040 12 s
  -> 2.6 s; gastrans582_warm31 1 of 2 new reps. The other 19 gastrans582
  still find no point in 30 s. Entry experiment on them, on this branch:
  L-BFGS for the heuristics-first phase's NLPs only, 1 rep, 30 s: 2 of
  20 certified (both verified) vs 0 of 20. Weak: `oa_rounding` still
  stops on its time limit on 30 of its 40 calls, so the phase's time,
  not the NLP alone, bounds this family. Not built.

- **2026-12-26, #2925, G1: is the convex rows' gap a weak root?** The 17 `SCIP_ONLY` rows on
  `mip-nlp/lp_nlp_bb`, discopt's bound at 30 s against SCIP's root bound, one thread, three at a
  time, on `9284cb1` plus the nonconvex changes of `performance-plan.md` section 269.
  - *Ten layout models* (`clay0205hfsg`, `clay0305hfsg`, `flay05m`, `fo7_*`, `fo8_*`, `no7_*`):
    the bound at 30 s is far above SCIP's root (`fo7_ar2_1` 20.86 against 15.47, `clay0205hfsg`
    5,964 against 1,010, `no7_ar5_1` 44.3 against 21.0). What is left is tree search.
  - *Four `p_ball`:* the root bound is 0 in both solvers, as SP-9 found.
  - *Three where the master is slow or weak:* `portfol_shortfall050_68` (-1.09883 after 152 nodes;
    SCIP's root -1.0985, optimal in 4.2 s), `portfol_robust100_09` (-1.0 after 0 nodes; SCIP's root
    -0.108) and `nd_netgen-3000-1-1-b-b-ns_7` (15,000 variables, no root LP within the limit).

  Falsified: a weak root explains 3 of 17 at most. Decision: nothing built for G1. The layout rows
  are node throughput and branching (section 8), and SP-4 and SP-12 already falsified separators.
  Since #2914 these models go to the crate's convex method first, so the three outliers need a
  new measurement there before any work. The `SCIP_ONLY` count was not re-measured: the last one
  is 75, on `86e390372` (issue #2925), so section 5 has no new row.

## 7. Standing gates (every PR from this plan)

- `incorrect_count = 0` on every panel, both arms.
- No bound above its reference optimum; no certified instance loses its
  certificate.
- Protect panel: no repeated loss.
- `pytest -m smoke`; the adversarial suite; `cargo test -p discopt-core` for
  Rust changes; ruff and mypy clean.
- New default-OFF solver-math flag: a row in
  `docs/dev/flag-retirement-audit.md`.
- No run data in the repo.

## 8. Risks: where matching SCIP at 30 s on one thread may not be feasible

1. **The arithmetic.** The deficit is 108. The items' midpoints sum to about
   55-80 after overlap as first estimated, about 50-70 with rank 1 at its
   measured 0 (§2). Parity needs most items at the top of their range, or
   SP-5 and SP-8 to pay off at their high ends (gastrans582: 18 SCIP-only
   variants, 17 with optimum 0 and freezing27 reference-infeasible). The cheap
   items (SP-1 to SP-3) converted nothing (§6). Both unknowns this risk named
   are now answered (§6, 2026-12-11): the kernel bucket is not mainly root cuts
   (SP-5), and gastrans has no single cause (SP-8; it needs presolve reduction,
   node throughput and dive rounding together). SP-4 is the only item that has
   converted instances (+2); SP-5 to SP-9 converted none. Counting only
   conversions attributed to loop items, the deficit is about 106. Since the
   SCIP-only list was drawn, five more certify on main at 30 s:
   p_ball_10b_5p_3d_m (SP-4's cap scaling, found in SP-9's re-measure, not in
   SP-4's panel), maxmineig2 (#2523, a defect fix), and chimera_mis-01, -02 and
   carton9 (other work). Counting those, it is about 101. The levers left in
   §2 are engine projects, not loop items.
2. **Layout instances (fo7, m7, no7, o7; 11).** SCIP solves them by raw node
   throughput, 6.5k-45k nodes at about 1800 nodes/s. The lazy master runs about
   300 nodes/s. Every search-side lever on this family is already falsified
   (§124 to §124.5, §133.1, §136, §137). They need a 6x faster node, which is an
   engine project, not a loop item. Expect to lose these.
3. **Redundant cuts.** SCIP's advantage comes from several separator families
   that cover for each other. Porting them one at a time can read as neutral
   until several are in (the lesson recorded in CLAUDE.md §5 bar 2 for
   `DISCOPT_LP_DUAL_SPARSE_SOLVES`). SP-4 and SP-5 may need two or three
   families before the panel moves; the "neutral graduates if it is a faithful
   reference component or a prerequisite" clause applies and should be used.
4. **The protect list shares routes with the gains.** 16 of the 62 discopt-only
   instances are syn/rsyn "hfsg" and sssd "persp" on the convex route, and 14
   are within 10 s of the limit. Root work added by SP-4 or SP-11 can cost as
   many as it gains. HiGHS as master already failed there (#2237).
5. **Zero-sum budgets.** Heuristic time comes out of search time (#2490). SP-6
   has to pay for itself inside a 10% share.
6. **Certificate cost.** discopt verifies certificates SCIP does not (the
   presolve-free cross-solve, the exit gate, the withdrawal guard). SCIP has 7
   wrong answers on this corpus; discopt has 0. Some of the 2.45x wall ratio is
   that verification, and it is not negotiable. SP-1 and SP-2 targeted only the
   part that is idle time, and converted nothing (§6).
7. **Single thread.** The benchmark pins `RAYON_NUM_THREADS=1`. The batched
   search uses about 3.4 of 4 cores by default, so the product's default
   behaviour is better than this comparison shows; the comparison stays
   single-thread because SCIP's is.
8. **Run-to-run edge.** About 5 instances move between two discopt builds with
   no relevant change (about 15 between two full SP-0 runs, §6
   2026-12-13; one pair of runs, so a working figure, not a measured
   spread). A gain under 15 from one SP-0 run is not a gain; use two
   repetitions on the item's selected set to claim it.
9. **SCIP's count is soft at the edges.** 6 of its 790 beat the reference and 7
   more answers are wrong. The target is 790 as scored, but 3 of its wrong
   answers are on instances discopt solves correctly.

## 9. Not verified while writing this plan

- The Crucible knowledge base was not consulted: the `crucible` CLI is not
  installed in this environment. Literature keys come from
  `docs/references.bib` only.
- Statements about what SCIP does internally beyond the two ablations rest on
  `Bestuzheva2023` and `Vigerske2018` and general knowledge, not on reading SCIP
  logs per instance.
- The cause of the 20 s exit on `highs-milp` (SP-1) was first a hypothesis
  from the code's budget constants. It is now measured (§6 SP-1): the #844
  reserve, not the cross-solve.
- Decline reasons for the Python-tree NLPs (SP-7) were first obtained for 2 of
  14; the SP-7 entry experiment (§6, 2026-12-11) obtained them for all 24
  selected rows.
- The claim that the native kernel has no MIP separators rests on a grep of
  three files for separator names.
- Every expected gain is an estimate.
- The ablations cover 26 and 16 instances; the family-level conclusions are
  indicative.
