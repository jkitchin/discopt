# Would an agent that picks solver options beat default discopt? (2026-12-22)

**Verdict: not on this evidence; not built.** Perfect selection among 12 non-default
configurations, 30 s each, solved 5 of 60 instances that default discopt fails at 30 s.
Default given 120 s solved 8 of the same 60. Only 1 instance was solved by a configuration and
not by the longer default run. The rule fixed in advance was: 2 or fewer, stop.

This is a result about **choosing options, on short runs, at one commit**. The section
"What could invalidate this" lists what it does not cover and what would justify a retry.

## The idea

On the MINLPLib comparison with SCIP (30 s): run default discopt first and keep its answer if it
solves. Otherwise an agent reviews the problem and proposes up to three attempts with
non-default options. Before building the agent we measured its ceiling, the best any selector
could do over a fixed menu.

## What was run

- Commit `630f6b5` (0.17.1.dev0), HiGHS 1.16.1, POUNCE 0.24, no cyipopt; SCIP 10.0 through
  pyscipopt 6.3.0. Four-core cloud container (Xeon 2.1 GHz), 3 solves at a time, one thread each,
  4.5 GB memory cap, killed 60 s past the limit.
- "Solved" is `scip_parity_panel.classify`; every discopt point was checked by
  `_verify_incumbent`.
- **Stage 1:** default at 30 s on 200 random instances with a reference value: 82 solved, 118 not.
- **Stage 2:** 60 of the 118, the first 20 in draw order of each failure type, on 15 arms
  (900 solves).
- **Confirmation:** each apparent win repeated once, with one more default run.
- A *win* is solved in both runs of a configuration while default failed all three 30 s runs. A
  *new win* is also unsolved by default at 120 s. Fixed before any result: at most 2 new wins,
  stop; 3 to 5, ambiguous; 6 or more, build the agent.

| failure type | in the 118 | tested |
|---|---|---|
| A: no feasible point | 27 | 20 |
| B: best-known point, bound still open | 31 | 20 |
| C: worse point, bound still open | 60 | 20 |

The arms and their change from default, all at `time_limit=30` unless stated:

- `default_b`: none (repeat, for noise)
- `default120`: `time_limit=120`
- `py_bb`: `DISCOPT_NATIVE_SPATIAL_KERNEL=0`
- `rlt_full`: `rlt=True`
- `best_est`: `strategy="best_estimate"`
- `amp`: `solver="amp"`
- `nlpbb_on`, `nlpbb_off`: `nlp_bb=True`, `nlp_bb=False`
- `oa_highs`: `solver="mip-nlp"`, `mip_nlp_method="oa"`, `milp_solver="highs"`
- `cuts_lean`: `DISCOPT_KERNEL_CUT_ROUNDS_ROOT=5`, `DISCOPT_KERNEL_CUT_ROUNDS_NODE=0`, and the
  same for `DISCOPT_KERNEL_UNI_CUT_ROUNDS_ROOT` and `DISCOPT_KERNEL_UNI_CUT_ROUNDS_NODE`
- `cuts_deep`: the same four variables at 100 (root) and 10 (node)
- `heur_off`: `DISCOPT_HEUR_FIRST=0` and 32 named `DISCOPT_HEUR_*` heuristics `off`
- `engine_swap`: `DISCOPT_LP_ENGINE=rust`, `DISCOPT_CONVEX_ROUTE_OA_MASTER=highs`
- `bounds_plus`: `=1` for each of
  - `DISCOPT_SHOR_SDP_ROOT_BOUND`
  - `DISCOPT_RLT1_ROOT_BOUND`
  - `DISCOPT_INTEGER_MULTILINEAR_REFORM`
  - `DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS`
  - `DISCOPT_G_CONVEX_CUTS`
- `scip`: SCIP defaults

## Results

No wrong answer and no unverified discopt point in any stage.

| on the 60 failures | A | B | C | total |
|---|---|---|---|---|
| any of the 12 configurations, confirmed | 0 | 2 | 3 | **5** |
| of those, new | 0 | 0 | 1 | **1** |
| default at 120 s | 0 | 5 | 3 | **8** |
| SCIP at 30 s | 0 | 3 | 4 | 7 |

The confirmed wins (wall time, first run / repeat):

- `crudeoil_lee1_08` (type C): `oa_highs` 32 / 32 s. Default at 120 s: not solved.
- `smallinvDAXr1b020-022` (type C): `nlpbb_off` 6 / 7 s; also `nlpbb_on`, `rlt_full`, `best_est`
  and `oa_highs`. Default at 120 s: solved in 63 s.
- `smallinvDAXr1b050-055` (type C): `nlpbb_off` 17 / 17 s; also `engine_swap` and `oa_highs`.
  Default at 120 s: solved in 70 s.
- `kriging_peaks-full100` (type B): `cuts_lean` 23 / 23 s. Default at 120 s: solved in 47 s.
- `squfl040-080persp` (type B): `oa_highs` 18 / 19 s. Default at 120 s: solved in 68 s.

Other findings:

- `tls5` is not a win: default itself solved it in 2 of 3 runs at 30 s.
- One fixed fallback, `oa_highs`, has 4 of the 5 wins, so there was little left to select.
- The `crudeoil_lee1_08` certificate was checked by reading the code: OA cuts only rows certified
  convex, the other 256 of 2,059 rows are dropped from the master, so the master is a relaxation.
  Its bound equals the reference optimum, 79.75.
- Pooling the best point and best bound over a problem's 30 s discopt runs closed no gap that a
  single run had not closed.
- On the 52 instances default did not solve at 120 s, the best configuration's gap at 30 s was
  clearly smaller (by 5% or more) on 7, about the same on 16 and larger on 10; on 19 neither side
  had a usable gap (17 of them type A).

## What could invalidate this

Roughly in order of how much each could change the verdict.

1. **Configurations only got 30 s.** Only default had a longer run, so a configuration that starts
   slowly and pays off later was not seen. `flay05m` (gap 3% at 30 s with `nlpbb_off`, 8% for
   default at 120 s) and `waterund01` (0.2% with `bounds_plus`, 0.4%) are the likeliest cases. For
   type A the data say nothing either way.
2. **Only option choice was tested.** Not tested: an agent that reformulates the model, supplies
   starting points, tightens bounds or adds valid cuts, or composes options outside the 12
   bundles. Types A and C are where those would act. Any of them needs its own ceiling
   measurement, and must respect the rule that LLM output never reaches solver math unverified.
3. **The solver has moved.** The commit is a snapshot. Work after it on finding feasible points
   (`performance-plan.md` sections 207-210) bears directly on type A, where every arm scored 0.
   New routes, or options that now do more, change the menu.
4. **Many arms did nothing on many instances.** Compared with `default_b`, on the 59 instances
   where neither run was killed, objective, bound and node count were identical on 25 to 27 for
   `cuts_lean`, `cuts_deep`, `bounds_plus` and `nlpbb_off` (instances where neither run produced
   any result count as identical). The cut variables act only in the native kernel, which ran 19
   of the 60. So "12 configurations" is fewer than 12 real alternatives per instance; a menu
   built per problem class would be a stronger test.
5. **Several arms change the engine, not one option.** `rlt_full`, `best_est` and `nlpbb_on` took
   a different route from default on about half the instances, because such options bypass the
   native kernel (`solver.py`, `_native_kernel_bypass_reasons`). Their results cannot be credited
   to RLT or node selection. If those options come to work inside the kernel, retest them.
6. **Small sample.** For 1 new win in 60 the 95% interval reaches about 9% of failures. Two of the
   five wins are one family. The sample takes 20 per type, not the types' true shares; weighted
   to those shares, the wins are about 12 of the 118 failures and default at 120 s about 17.
7. **Thirty seconds defines the failures.** Of the 60, default solved 8 at 120 s, in 29 to 99 s.
   At a longer limit there are fewer, harder failures and an agent's thinking time costs
   relatively less. No agent time was charged here, which favours the agent.
8. **Timing noise near the limit.** Stage 1 ran without a load gate (load above 3.5 on 144 of 200
   solves, peak 6.6). Stage 2 waited for load below 3.5 before each solve (peak 5.3). The two
   later default runs guard against a stage 1 failure caused by load, but near-limit instances
   can still flip, as `tls5` did.

## If someone picks this up

- **Fair test for longer runs:** equal total time. Default for 120 s, then `oa_highs`, `nlpbb_off`
  and `cuts_lean` for 120 s each, against default alone for 480 s, on the 52 unsolved instances.
  At most about 4 hours with 3 workers. Those three cover all five wins but were chosen with
  hindsight: a poor result counts against option switching, a good one needs fresh instances.
- Check that every arm changes something on the instances it is run on before counting it.
- Keep a longer default run and one fixed fallback as controls. An agent has to beat both.
- Hide instance names from the agent; MINLPLib solutions are public. Do not let it change
  tolerances, time limits or verification, or call another solver. `suggest_solver_params` in
  `discopt.llm` allows the first two, so it is not usable as is.
- Do not reuse these 60 instances to tune and to judge.

## Leads that do not need an agent

None of these has been investigated beyond what is stated.

- **Convex routing.** The `smallinvDAX` instances are certified convex and sent to `lp_nlp_bb`. The
  native spatial kernel (`nlp_bb=False`) was 4 to 10 times faster on the two tested. A rule needs
  the whole family and a wider convex panel first.
- **Time limits.** Default on `dtoc5` was still running 60 s past its limit at both 30 and 120 s.
  By its own reported time, default overran by 17 s on `pedigree_sim2000`, 9 s on
  `acopf_case6468rte_qcqp` and 7 s on `powerflow2736spr` at 30 s. On those three, only `amp` or
  `oa_highs` ran 60 s over. The `dtoc5` time includes reading the model and was not broken down.
- **Solved only by SCIP:** `sfacloc2_4_95` (7 s) and `crudeoil_pooling_ct2` (25 s), by no discopt
  arm, default at 120 s included.
  Followed up in #2847 (performance-plan section 217): `sfacloc2_4_95` is now certified in about 30 s;
  `crudeoil_pooling_ct2` in 56 to 75 s (what is left: #2858).

## The 60 instances

- **A:** crudeoil_lee3_05, transswitch0118r, unitcommit_200_100_2_mod_8, arki0006, primary,
  arki0014, hvycrash, waterful2, powerflow2736spr, acopf_case6468rte_qcqp, arki0013,
  nd_netgen-3000-1-1-b-b-ns_7, gams04, gabriel05, pedigree_sim2000, gabriel04, dtoc5,
  transswitch0039r, gabriel07, powerflow0300p
- **B:** kriging_peaks-full100, waterund27, flay06h, p_ball_30b_7p_2d_m, crudeoil_lee4_06,
  flay05m, squfl040-080persp, wastewater13m1, sfacloc2_4_95, bayes2_30, pricing050, ex6_2_11,
  rocket200, st_e35, torsion25, tls5, elec25, multiplants_stg1c, p_ball_20b_5p_2d_m, waterund01
- **C:** portfol_shortfall200_05, crudeoil_lee1_08, pooling_sppa9stp, ringpack_20_3,
  netmod_dol1, squfl015-080, pooling_sppb2stp, crudeoil_lee2_07, pooling_sppa5tp, waste,
  crudeoil_pooling_ct2, chimera_rfr-01, slay10h, watersym2, csched2, smallinvDAXr1b050-055,
  transswitch0118p, qapw, p_ball_20b_5p_3d_h, smallinvDAXr1b020-022

Raw run data is not kept in the repository, by policy.
