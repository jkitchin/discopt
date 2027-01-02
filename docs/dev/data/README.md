# Data that tests and benchmark scripts read

The files below have a reader. The other files here are older written notes (`.md`) and the
patches that made recorded fixtures. Output of a run does not go in the repository
(`CLAUDE.md`, Workflow).

| File | Read by |
|---|---|
| `cert-baseline.jsonl`, `cert-baseline-meta.json` | `check_cert_neutrality.py`, `gen_cert_baseline.py`, CI; explained in `README-1204-calibration.md` |
| `cert-optima.json` | `run_benchmarks.py`, `reference_optima.py`, the panel scripts, tests |
| `claim-baseline.jsonl` | `test_claim_baseline_neutral.py`, `gen_claim_baseline.py` |
| `perf-baseline.jsonl` | `discopt_benchmarks/perf/gate.py` |
| `pf-baseline.json` | `pf_panel.py --vs` |
| `graduation-ledger.jsonl` | `graduation_gate.py` |
| `shot-parity-baseline.json` | `scripts/shot_parity_baseline.py` |
| `gdp_g61/` | `gdp_g61_score.py` |
| `highs-parity/baseline-dcdac02/` | `miplib_panel.py`, `p40_reentry_entry.py`, `lp_route_profile.py`, `p20_scalar_affine_ab.py` |
| `highs-parity/d2-analysis/`, `python-milp-retirement/` | `test_d2_flag_panel_bars.py` |
| `2142-exact-hull/scip/`, `2168-kernel-presolve/` | `test_kernel_presolve.py` |

The data and scripts behind older measurements were deleted in January 2027. A path here that a document
or docstring cites and that is not in the tree is at commit
[`28cdb5736`](https://github.com/jkitchin/discopt/tree/28cdb5736185d8512e18ef6c331eb952157b3492/docs/dev/data).
