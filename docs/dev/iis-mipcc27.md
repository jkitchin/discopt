# MILP IIS engine and the MIPcc27 entry program

Branch `feat/iis-mipcc-entry`. The MIP Competition 2027 ("Explainability and Small
Infeasible Subsystems") asks for a small infeasible subsystem of an infeasible MIP, with
optional feasibility certificates; a run scores only if the official checker passes it.
This note records how to run discopt's entry, what was measured, and which hypotheses
were falsified on the way. The competition kit (checker, `smallset` of 50 instances with
Gurobi reference solutions) is not vendored here.

## Running the entry

```bash
MIPCC_TIME_LIMIT=3600 MIPCC_THREADS=8 python -m discopt.mipcc INSTANCE.mps.gz OUT.json
python -m mipcc_iis_checker --solver highs -i INSTANCE.mps.gz -s OUT.json   # the kit's checker
```

`discopt/mipcc.py` reads the MPS with HiGHS straight into arrays (no `Model`), runs the
default deletion-order portfolio through `_iis_milp.milp_iis_arrays`, re-checks every
certificate against the checker's rule with a safety margin (others within 0.5e-5, the
certified element violated by more than 2e-5; the checker uses 1e-5 for both), and writes
the solution atomically. The whole model is written first and stays the answer if the
engine fails or runs out of time; a watchdog exits 0 before the limit. The answer is
then re-solved with the checker's own settings (`mipcc._checked_answer`, in a window kept
from the engine's budget: 40 s of 600, 115 s of 3600). A set that solve rejects (feasible
within 1e-5, or a solve error) is never written. One that only runs out of time gives way
to the best fallback the same solve finds infeasible, else to the whole model if that is
found infeasible, else it stays; the candidates are solved in parallel. The library API is
`compute_iis(model, include_integrality=True, portfolio=..., portfolio_wait="fast"|"all")`.

The submission is a container image: `docker/mipcc27/` holds the `Dockerfile`, a build
script that records the commit in the image, and a README covering build, run and the
run contract.

## The rule that is not relaxed

Every returned subsystem is proven infeasible twice (#1634): by presolve-on HiGHS and by
an independent second route. The competition checker accepts a presolve-on proof alone;
the owner decided (2026-11-03) to keep the two-route rule anyway. Second routes, tried in
this order inside `_Engine.confirm_infeasible`:

1. a mod-2 (parity) certificate over integer equality rows (`_parity_infeasible`);
2. **the exact reduction** (`discopt/_iis_reduce.py`, below) followed by presolve-free
   HiGHS on the reduced model;
3. presolve-free HiGHS on the raw set;
4. the rational decider (`discopt/_iis_exact.py`) for small sets.

## What changed, with the measurement behind each

| Change | Measured effect (MIPcc27 smallset, official checker PASSED) |
|---|---|
| Entry program (`discopt.mipcc`) | 50 instances at 600 s: 49 pass the checker (no-ip-65059: even the checker cannot prove its full model in 1000 s), 42 complete, 36 at or below Gurobi's size, 39 fully certified |
| Post-passes on every complete member answer, re-hold, add-one from both starts (`iis/remaining-gaps`) | 50 instances at 600 s, 6 threads: 50/50 checker PASSED, 48 proven minimal; vs the best main size on record 9 smaller, 0 larger (stein45inf 229 -> 225, jjliu_clique 279 -> 255, normalized-sumineqArity4houseP016 276 -> 225, neos-942886 45 -> 37, jnh10 83 -> 79, bell3binf, bell5inf, normalized-3_4_13, neos859080); vs Gurobi 49 at or below, 1 above (stein45inf 225 vs 213) |
| Block master (#2348) | no-ip-65059, which neither HiGHS nor the checker could prove in 1000 s: 513 kept (297 rows, 72 bounds, 144 integralities; Gurobi 4604), checker PASSED, minimal, 513/513 certificates; reproduced on the `iis/remaining-gaps` branch at 600 s with the same counts |
| Checkpoint 0 gets its own budget (not the 30 s probe cap) | dives and neos-1461051: no answer -> a checker-passing answer |
| Rolling checkpoints inside phases | anytime answers follow the row/bound phases (dives 9500 -> 8706 at 600 s) |
| An unfinished run answers with its smallest confirmed set | fixed dijle answering 8005 instead of 6282 |
| `portfolio_wait="fast"` default (others stop clamp(t, 10, 30) s after the first member completes) | 100-200 s earlier on neos859080 / mod008inf / hole10 / jjliu_clique; jjliu_clique 277 vs 266 |
| Exact reduction as a second-route pre-pass (`_iis_reduce`) | dijle path sets: presolve-free undecided at 300 s -> confirmed in 1-11 s; dingo / dives captured sets: 0.3 s / 0.0 s |
| Confirmation budgets sized from confirmations (R2) | no effect alone (falsified); needed by the reduction route |
| Integrality phase relaxes whole columns (integrality + bounds) | dijle 6282 -> 3961 (reduction) -> **2426** at 600 s (Gurobi 2402); neos-942886 47 -> 38; dell 158 -> 157; misc05inf 126 -> 127 |
| Order flag `i` + `ICB-i` portfolio member (tried, reverted) | misc05inf back to 126, but bell3ainf 124 -> 126: `ICB-i` finishes it so early that the fast-wait window closes before `CIB-l` delivers 124 (126 twice with 6 workers, 124 twice with 5); net one element worse, one more core |
| Order flag `g` + `CIB-g` portfolio member (`_iis_grow`): start from rows grown out of an empty model | public set, 600 s, 8 threads, with it vs without: model 15 549 vs whole model, model 16 239695 vs whole model (1682 when run alone on the machine), 10 / 17 smaller by 14 / 1, 18 same. Smallset: 48 of 50 sizes the same, misc05inf 124 vs 127 (`CIB-g` won), neos859080 260 vs 262 (`ICB` won both) |

Regression panel for the column-relaxing phase (20 completing smallset instances, 600 s, checker PASSED on all): sizes unchanged except neos-942886 47 -> 38, dell 158 -> 157, misc05inf 126 -> 127. On this 4-core machine the full portfolio gives dijle 4322 at 600 s (its CIB member alone: 2426) -- members share cores here; the competition gives >= 8 threads.

dingo at 3600 s (2 workers): 4464 (Gurobi 1867). Its limit is the cost of each removal
probe (12.6 s, the same 7838-node tree every time), not confirmation.

## Soundness of the exact reduction

Five rules over `fractions.Fraction`, each preserving "the feasible set is nonempty" in
both directions with zero objective: propagation with integer rounding; redundant rows
and fixed columns; dominated columns; coefficient tightening of binaries in one-sided rows;
aggregation `u := c0 + c1 x` of a column every row but one prefers in one direction. The
export scales each row to integer coefficients and rounds bounds and sides outward (a
relaxation), and declines (no conclusion) when a magnitude exceeds 1e9. Only infeasibility
is ever concluded. Checked against HiGHS on 599 random models with 0 disagreements;
`python/tests/test_iis_reduce.py` keeps a 150-model version and asserts the route never
concludes on a feasible set.

## Falsified on the way (binding; do not retry without new evidence)

* The final confirmation fails on dijle/dingo/dives because of the 30 s probe cap: with
  80-92 s it still failed.
* Integrality-phase checkpoints give smaller answers: relaxing an integrality turns the
  column's bounds into counted elements; mid-phase sets count more than the base set.
  (A retraction of an earlier claim in the same session.)
* discopt's Rust MILP as a second route: 0 of 3 captured sets decided in 60 s.
* Re-implementing HiGHS presolve as an exact proof by propagation + Farkas: presolve never
  returns `kInfeasible` on these sets; the proof is reduction plus a tree (943-7838 nodes).
* A cut-free exact branch-and-bound as a third route: 69k nodes undecided on a model HiGHS
  proves in 943; 41% of float Farkas rays fail the exact check.
* Presolve-surviving rows as an IIS candidate on dingo: they cover 8% of Gurobi's IIS rows.
* Dropping the reducer's "redundant" rows as one batch on dingo: the rest is feasible
  (redundancy found sequentially is interdependent).

## Out of reach for now

* stein45inf to Gurobi's size: 225 vs 213, minimal and fully certified, so a smaller IIS needs a
  different starting point, not more reduction.
* neos-1461051: the reduction does not apply; presolve-free confirmation of its sets takes
  more than the budget; Gurobi's reference is not a proven IIS.
* dingo / dives to Gurobi's size: needs cheaper removal probes (HiGHS exposes no proof
  support to batch deletions with).
