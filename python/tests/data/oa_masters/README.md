# OA master MILPs captured from real solves

Two outer-approximation master MILPs, marshalled exactly as
`discopt.solvers.milp_simplex.solve_milp` received them during a default
`Model.solve()` on the named MINLPLib instance, written by
`scratchpad/issue1066/capture_master.py`.

They are here because they are the two *classes* the #1066 root-cut escalation
has to tell apart, and neither is reproducible from a synthetic generator — the
distinguishing structure is the OA cuts the loop had already accumulated:

| file | rows x cols | legacy budget (16/1) | raised budget (200/10/select) |
|---|---|---|---|
| `tls2_master0.npz` | 52 x 37 | **optimal in 241 nodes, 0.0 s** | feasible only, still open at 60 s |
| `rsyn0830m_master0.npz` | 915 x 250 | optimal in 529 573 nodes, 49.2 s | **optimal in 1 197 nodes, 0.3 s** |

Neither budget dominates: that measurement is what killed the "just raise the
budget" fix and produced the probe-then-escalate policy instead. See
`docs/dev/performance-plan.md` §23.

Both rows are the 2026-08-29 measurement. Re-measured 2026-12-06: the legacy budget
closes `rsyn0830m_master0` in 822 nodes / 0.56 s and `tls2_master0` in 10 nodes, so
the probe answers both and neither escalates (`performance-plan.md` §23.7). The
escalation's win is now pinned on `portfol_roundlot_master20_1066.npz` (below).


## `fac2_master0.npz` (#1236)

A third master, captured the same way (from a default `Model.solve()` on
`fac2.nl`), for a different reason: it is the instance on which the in-house
MILP driver returned a **certified false `optimal`**.

| file | rows x cols | integers | note |
|---|---|---|---|
| `fac2_master0.npz` | 418 x 67 | 12 | 27 nodes to a wrong `optimal`, pre-#1236 |

It carries two extra arrays the #1066 pair does not:

- `z_star` — a point verified feasible for this master (rows, bounds,
  integrality), and
- `z_star_objective` — its objective, `331837498.17693394`.

Before #1236 the driver reported `optimal` at `331845337.439685`, i.e. **7839
above a point feasible for the very problem it was handed**; HiGHS and POUNCE
both found `z_star`'s value. The witness is what makes the defect assertable
without an external oracle, so `test_1236_gmi_drops_no_term.py` re-verifies
`z_star`'s feasibility before using it (CLAUDE.md §6) rather than trusting the
fixture.

Tolerances against this fixture must be **absolute**. `|z_star|max` is 3.3e8, so
a scale-relative gate at 1e-9 is a slack of 0.86 — larger than the 0.017 cut
violation that caused the defect, which is exactly how it was missed once.

The rule was then broken by the very tests that cite it (#1280 review, finding
9): `1e-6 * abs(attained)` reads as tight and is **331.8** here, catching the
7839 objective defect with only a 24x margin. The slacks now used are measured on
this fixture, not chosen — against `z_star_objective = 331837498.17693394` the
backends land at `auto` −1.67e-4, `simplex` −1.67e-4, `highs` −1.64e-4 (all
*below* it, i.e. no excess at all) and `pounce` +0.32, the worst legitimate
excess. Hence **1.0** for the in-house driver and **10.0** for the cross-backend
comparison, a detection margin of ~800x rather than 24x.

If you add a check here, state the number in objective units and say what
measurement it came from. "1e-6" of anything is not a tolerance on a 3.3e8
objective, it is a scale factor wearing one.


## `m6_final_master_2115.npz` (#2115)

The final `lp_nlp_bb` master of a default `Model.solve()` on MINLPLib `m6` with
`pyscipopt` absent, captured where `milp_highs._run_simplex_engine` receives it for
the #2069 independent confirmation (the HiGHS claim is 82.2568769; MINLPLib's
optimum is 82.2568769100).

| file | rows x cols | integers | free on both sides |
|---|---|---|---|
| `m6_final_master_2115.npz` | 258 x 86 | 30 | 42 |

The 42 free columns are layout positions: the master is translation-invariant and
no bound on them exists. The in-house driver's node NS bound abstained on 3194 of
~29k nodes for it (`NodeNsAbstain`), the abstaining nodes floored the tree at 62.83,
and the engine stopped at `iteration_limit` after 38 594 nodes. With
`DISCOPT_NS_PROJECT=1` it certifies the master in 25 406 nodes. Carries
`gap_tolerance` and `mip_start` (the seed the confirmation hands the engine) as
well as the arrays of the format above. Used by `test_2115_ns_projection.py`.


## `portfol_roundlot_master13.npz` (MILP presolve cancellation)

The 14th master (0-based call 13) of an OA solve of `portfol_roundlot.nl` at
`max_nodes=14` (`test_oa_exit_gate_verifies_incumbent.py`'s instance), captured at
the `lp_backend.get_milp_solver` boundary during the HiGHS-stack graduation.

| file | rows x cols | integers | note |
|---|---|---|---|
| `portfol_roundlot_master13.npz` | 28+9 x 17 | 8 | presolve certified a bound 4.6e-8 above `z_star` |

Structure: weights `x_j` linked to integer lots `n_j = a_j x_j` (`a_j` up to 1e5),
`sum x = 1`, objective `t` above OA cuts. MILP presolve aggregates the `x_j` out;
the cancellation in the substituted cut rows left ~1e-12 coefficients on integers
up to 1e5, which presolve deleted as zero without relaxing the row. The reduced
problem then cut off a point feasible for this master, and the solve certified a
dual bound of 0.0282902567 against `z_star_objective = 0.028290210887251116`; the
OA run on top never closed (300 s, against 4.3 s before presolve was on).

`z_star` is the integers `[87462, 0, 0, 0, 0, 8478, 1793, 624]` with the continuous
part solved exactly (rows met to 2.3e-13). `test_presolve_cancellation_bound.py`
re-verifies it before use. The test's slack, 1e-8, is absolute and measured: the
fixed solve lands 2.4e-10 below `z_star_objective`.


## `portfol_roundlot_master20_1066.npz` (#1066, re-captured)

The 20th `solve_milp` call (1-based) of a default-settings OA solve of
`portfol_roundlot.nl` (`solver="mip-nlp", mip_nlp_method="oa", time_limit=30`) on the
#2434 branch, i.e. with the MILP presolve substituting doubleton equations first.

| file | rows x cols | integers | legacy budget (16/1) | escalation (probe, then 200/10/select) |
|---|---|---|---|---|
| `portfol_roundlot_master20_1066.npz` | 40+9 x 17 | 8 | optimal in 29 278 nodes, 2.0 s | **optimal in 11 619 nodes, 0.84 s** |

Node counts are deterministic (identical at `RAYON_NUM_THREADS=1` and 4). It replaced
`rsyn0830m_master0` in `test_issue_1066_milp_cut_budget.py` when that master stopped
escalating. A sweep of the 1 221 OA masters met on the 59 in-repo OA-route instances
found two that still escalate, both on `portfol_roundlot`; this is the one where the
escalation pays most (the other, call 18, takes 7 959 nodes at the legacy budget
and 5 000 with the escalation). The `.npz` carries the
call's `gap_tolerance` and `time_limit` too, but the test's loader passes neither,
and the numbers above are at the default 1e-4 gap.


## `portfol_roundlot_master4_2451.npz` (#2451)

The 5th `solve_milp` call (0-based call 4) of an OA solve of `portfol_roundlot.nl` at
`max_nodes=6` with OA's exit gate forced to refuse (the refusal case of
`test_oa_exit_gate_verifies_incumbent.py`), captured at the `lp_backend` MILP-solver
boundary.

| file | rows x cols | integers | without the RENS retry | with it | HiGHS 1.16.1 |
|---|---|---|---|---|---|
| `portfol_roundlot_master4_2451.npz` | 10+9 x 17 | 8 | 1 708 nodes (161 726 with the #2445 dive reset) | **1 node** | 1 to 17 nodes (presolve off, 10 seeds) |

Its first RENS neighbourhood is integer-infeasible (HiGHS proves it at node 0), so the
search has no incumbent until HiGHS's retry (half the dive depth, half the fixing rate)
reaches a feasible one. `z_star` is a witness HiGHS found at zero gap and a 1e-9
feasibility tolerance (one lot, `n_7 = 78000`), objective `0.028290618639996105`;
`test_2451_rens_retry.py` re-verifies it before use.
