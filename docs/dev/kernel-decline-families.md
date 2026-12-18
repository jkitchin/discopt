# Native spatial kernel: decline families (scan of 2026-12-03)

Status: worked, 2026-12-05. All four tracking issues are closed:

- #2420 (family 1): PR #2426, merged 2026-12-04. Adds `exp`, `log`, entropy,
  `tanh`, `sin` and `cos` atoms, their composition over lifted columns, and
  powers and `sqrt` of affine forms. PR #2428 later merged this with its own
  `UniTerm` and kept the latter.
- #2421 (families 2 and 4): PR #2428, merged 2026-12-05. 83 of the 84
  instances are admitted by default. contvar stays declined: the term built
  for it was harmful on its panel and was retired.
- #2422 (family 3): closed by PR #2428 on its measurement
  (`performance-plan.md` §123.8), not by admitting the family. 24 open-box
  instances still decline after the clamp-and-slab cover; they need branching
  on the open sides, which the Python tree does.
- #2423 (families 5-8): PR #2429, merged 2026-12-05, on top of #2428's
  coverage (`sqrt` at 0, pinned monomials, squares with model rows).

The counts below are from the 2026-12-03 scan and predate those PRs. No full
re-scan after them is recorded here; the SP-7 section at the end is a later,
partial one (24 rows). Re-run the scan before treating any list below as
current. Family 9 was never re-scanned.

## What was measured

- Commit: `fd0361dfd` (branch `feat/kernel-multicol-affine-square`, PR #2419);
  `spatial_producer.py` last changed at `c924fd23f`.
- Population: 594 MINLPLib instances with at most 300 variables and 300
  constraints that an earlier raw-box scan flagged as declined. Instances the
  raw-box scan accepted are not in it, so this list can miss a model that
  presolved bounds make the producer decline.
- Instrument: `scripts/kernel_decline_scan.py`. It solves each instance for 3 s
  and traces the first `build_spatial_kernel_spec` call made by the solve, with
  the solver's own (presolved) bounds. 594 of 594 records, 0 errors.

The first version of this scan called the producer on the raw `.nl` box. That
overstated the "unbounded column" decline (374 of 594 there) because real solves
pass presolved bounds, and because many of these models never reach the kernel.
Use only the in-solve numbers below.

## Where the 594 go

- 234 never ask the kernel. Mostly the convex OA route (161) and HiGHS MILP (31).
  This routing is correct and none of them are kernel work.
- 112 are accepted now. #2419 (multi-column affine square) and presolved bounds
  account for them.
- 221 are declined. They are the backlog below.

Names marked `*` still had an infinite bound in what the solver passed to the
producer.

## Families (221)

### 1. Univariate atoms other than sqrt (54) -- #2420

Worked by PR #2426 and #2428 (see Status). SP-7 below still finds one
`exp` decline (ann_peaks_exp).

The producer accepts only `sqrt` univariate atoms. Kernel terms are needed for
exp, log, entropy (`x*log(x)`), sin/cos and tanh. This is the largest single
family, and the entropy instances (`ex6_*`) form one coherent group.

- entropy: ex6_1_1, ex6_1_2, ex6_1_3, ex6_1_4, ex6_2_5, ex6_2_6, ex6_2_7,
  ex6_2_8, ex6_2_9, ex6_2_10, ex6_2_11, ex6_2_12, ex6_2_13, ex6_2_14
- exp: ann_fermentation_exp, csched1, csched1a, csched2a, ex1222, ex14_1_3\*,
  ex14_1_4\*, ex14_1_7\*, ex3pb, ex8_2_1b, ex8_4_4, ex8_4_7,
  kriging_peaks-red010, kriging_peaks-red020, pricing050, procsel, st_e36,
  st_e37
- log: cvxnonsep_nsig40r, etamac, ex1224, gkocis, nvs09, oaer, ramsey, st_e29
- sin/cos: ex8_1_1, ex8_1_2, inscribedsquare01, inscribedsquare02,
  inscribedsquare03, mathopt5_2, mathopt5_3, mathopt5_6, trig
- exp and sin: mathopt5_1, mathopt6
- tanh: ann_compressor_tanh, ann_fermentation_tanh, ann_peaks_tanh

### 2. A fixed row differs between the probe box and the real box (37) -- #2421

Worked by PR #2428 (see Status).

Some relaxation row has box-dependent coefficients and no kernel term claims it,
so it cannot be frozen. The term that emits these rows has not been identified
yet; that is the first step for this family.

batch0812_nc, batch_nc, chain50, eq6_1, ex1221, ex1225, ex1226, ex1233,
ex14_1_9\*, ex14_2_1\* through ex14_2_9\* (9 instances), ex5_4_3, ex5_4_4,
ex7_2_2, ex7_2_4, filter, heatexch_spec1\*, hhfair, kport20, kport40, maxmin\*,
nvs01, nvs04, nvs05, nvs08, nvs22, st_e15, st_e16, st_e41, synheat\*

### 3. Unbounded columns after presolve (50) -- #2422

Not admitted. #2422 closed on the slab measurement; 24 instances still
decline (see Status and SP-7 below).

Two decline sites, both because a column stays infinite in the bounds the solver
passes:

- An aux column, or an original column the free-linear rule cannot admit, is
  unbounded (33): chenery\*, deb10\*, elf\*, ex7_3_1\* through ex7_3_5\*,
  ex8_3_13, ex8_4_5, ex8_4_6, ex9_1_1\*, ex9_1_2\*, ex9_1_5\*, ex9_1_8\*,
  ex9_2_5\*, feedtray2\*, haverly\*, heatexch_spec2\*, heatexch_spec3\*,
  hybriddynamic_fixedcc\*, hybriddynamic_varcc\*, korcns\*, lnts50\*, ortez,
  prob07\*, tricp\*, wager\*, wallfix\*, water\*, water4\*, waterx\*, waterz\*
- The objective has no finite box floor, so `_objective_bound_valid` is False
  (17): demo7\*, ex4_1_5\*, ex8_1_4\*, ex8_1_5\*, ex8_5_3, ex8_5_4, ex8_6_1\*,
  hvycrash\*, lakes\*, launch\*, like\*, mathopt3\*, maxmineig2\*, mhw4d\*,
  nvs16, prolog\*, shiporig\*

The candidate fix is stronger bound inference before the producer (FBBT/OBBT to
finite aux ranges), not admitting infinite columns into the kernel.

### 4. Probe and real relaxations differ in shape (47) -- #2421

Worked by PR #2428 (see Status).

The relaxation built on the probe box and the one built on the real box do not
line up. Three sites:

- Different row count or A shape (27): chakra, ex14_1_1\*, ex4_1_1, ex4_1_4,
  ex4_1_7, ex7_3_6, ex8_1_7, ex8_4_2, ex8_6_2, gsg_0001, himmel16,
  kall_congruentcircles_c41, lip, mathopt5_4, otpop, powerflow0009p,
  powerflow0009r, st_e04, st_e12, st_e21, st_e35, transswitch0009r,
  wastepaper3, wastepaper4, wastepaper5, wastepaper6, waternd1
- Placeholder rows in the probe build, #2142 (10): 4stufen, contvar\*,
  ex14_1_8\*, ex8_2_4b, ghg_1veh, heatexch_gen1\*, heatexch_gen2\*, least\*,
  primary, st_e32
- Probe build has no `A_ub` or an invalid objective bound (10): elec25, ex4_1_2,
  ex8_1_3\*, ex8_1_6\*, ex8_5_1, ex8_5_2, ex8_5_5, ex8_5_6, mathopt5_5, minlphi

### 5. Bilinear-form terms that claim other than 4 rows (9) -- #2423

Worked by PR #2428 and #2429 (see Status).

The #861 rule declines a BLF term whose envelope does not claim exactly four
rows: mathopt2, st_e09, st_e11, st_e40, tspn05, tspn08, tspn10, tspn12, tspn15.

### 6. Lifted families with no kernel term (7) -- #2423

Worked by PR #2428 and #2429 (see Status). SP-7 below still finds t1000
declining on its trilinear and multilinear maps.

- ratio: gear, gear2, gear3, gear4\*, parallel\*, windfac
- trilinear: transswitch0009p

Several instances in other families also carry ratio or trilinear maps and
would hit this site once their first decline is removed.

### 7. sqrt argument can reach zero (4) -- #2423

Admitted by PR #2429 (`DISCOPT_KERNEL_SQRT_ZERO`, default ON).

`f'(t) = 0.5/sqrt(t)` diverges at `t = 0`, so the producer requires a positive
lower bound on the argument: kall_ellipsoids_tc02b, kriging_peaks-full010,
kriging_peaks-full020, kriging_peaks-full030.

### 8. Single cases (2) -- #2423

Both admitted by PR #2429: hs62 (`DISCOPT_KERNEL_SQUARE_ROWS`) and
orth_d3m6 (`DISCOPT_KERNEL_PINNED_MONOMIAL`).

- hs62: the multi-column affine-square claim fails (not exactly four rows).
- orth_d3m6: a monomial claim fails.

### 9. Not a family: out of time (11) -- no issue; re-scan under #2421/#2422

autocorr_bern25-25\*, autocorr_bern30-23\*, autocorr_bern30-30\*,
autocorr_bern35-18\*, autocorr_bern40-20\*, autocorr_bern50-13\*,
autocorr_bern55-14\*, autocorr_bern60-15\*, hadamard_7\*, sonet23v4, sonet24v5.
The relaxation build hit the deadline (`RelaxationBuildAborted`). That is an
artifact of the 3 s budget. Re-scan these at a realistic limit before
classifying them.

## Python-tree SCIP-only rows (SP-7 of the SCIP-parity plan, 2026-12-11)

Population: the 24 rows SCIP solves at 30 s and discopt v0.15 ran on the Python
tree (14 continuous, 10 mixed-integer with root under 10 s). Measured on main
at `d258a152a` with the fixed scan, 3 s, and at 30 s for the 10 rows that made
no producer call at 3 s. Lines are `spatial_producer.py` at that commit. Full
measurement and the experiment on the largest family: `scip-parity-plan.md` §6,
SP-7.

- Open box, then the #2422 clamp-and-slab cover rejects the clamped run (13).
  This is family 3 above, reached through the cover:
  - a free column is a lifted term's factor (1561): ex7_3_4, ex7_3_5, ex8_1_5,
    ex8_1_6, hybriddynamic_varcc, prolog, wager, product2;
  - an affine power on an open column (1031): prob07, wallfix;
  - an unclaimed tangent placeholder row (1531): mhw4d;
  - an objective column unbounded in its cost direction (1543): maxmineig2,
    whose 199 open sides exceed the cover's 64;
  - the build deadline at 3 s (933): sepasequ_convent (41 open columns; at 30 s
    it reaches the cover).

  11 of the 12 probed end `slab_unprovable` (product2 was not probed).
- Accepted by the producer, lost after (6): ex6_2_14 (#1656 decline inside the
  kernel), ex7_3_6 (reference-infeasible), chp_shorttermplan2a,
  crudeoil_lee4_05, watertreatnd_flow (Python tree after the #2421 seed gate),
  carton9 (on the kernel on main).
- Other declines (2): ann_peaks_exp (probe placeholder 930, then the `exp`
  root check 1682 on the sub-box retry), t1000 (trilinear and multilinear maps,
  978; family 6).
- No producer call (3): chimera_mis-01, chimera_mis-02 (HiGHS MILP route),
  hvb11 (setup outlasts 30 s).

## Re-running

```bash
python -u scripts/kernel_decline_scan.py names.txt out.jsonl [--time-limit T]
```

The producer declines inside its nested `_attempt` (since #2421), so the decline
site is in `attempt_lines` (one entry per declining attempt: the probe box, then
the sub-box retry), with each attempt's lifted maps and atoms in `attempts`. The
outer `line` is the same for every decline and says nothing. An exception that
leaves `_attempt` is in `attempt_exceptions`, not counted as a decline. A record
with `ncalls == 0` never reached the producer: either the route does not ask the
kernel, or setup outlasted the limit, so raise `--time-limit` before classifying
it (gastrans582: 0 calls at 3 s, accepted at 30 s). The script exits non-zero
when no child traced to the end.

The lines move when `spatial_producer.py` is edited. Map them to decline sites
before comparing runs across commits, and keep the output in the scratchpad (no
run data in the repo).
