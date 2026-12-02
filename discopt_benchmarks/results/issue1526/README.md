# POUNCE Gate-1 reduced flash comparison

`pounce_gate1_smoke_v2.json` is the schema-valid cross-repository artifact for
DiscOpt #1526 and the final Gate-1 item in POUNCE #776. It preserves a real
POUNCE route-matrix result and adds GDP, SOS1, and Scholtes records at 250,
268, 300, 324, and 350 K.

The artifact was executed against:

- POUNCE `7c550f0192fde407e644c4f9f75898c79297f83f` (the companion
  `pounce-flash-results/2` schema commit, PR #972);
- DiscOpt `ac5dcf760b5e65aae58c9b8ac6a5bb66378d97cd` (the implementation
  commit immediately preceding this generated artifact).

**The exact arms are seeded from the POUNCE point.** Every GDP/SOS1 solve is
warm-started from POUNCE's point once `accept_local_incumbent` accepts it. The
objective is identically zero, so that incumbent meets the bound at the root:
the one-node certificates below are a feasibility and regime check of POUNCE's
point, not an independent exact cross-validation. That is also why the exact
records sit about `1e-12` from the oracle. In review of jkitchin/discopt#1532 the
exact GDP was run unseeded: 300 K and 324 K certified in one node, while 250 K
hit the 60 s limit after 419 nodes, uncertified. Those cold-start runs are not
in this artifact.

All ten GDP/SOS1 cells are globally certified at one node. All five Scholtes
cells are `local_optimal`, with `bound=null`, `gap=null`, and
`gap_certified=false`. Every cell matches the POUNCE regime and algebraic root
branches. Across all 15 cells, the worst errors/residuals are:

| measurement | maximum |
|---|---:|
| beta error versus oracle | `4.054e-7` |
| material balance / normalization | `6.260e-13` |
| isofugacity | `2.712e-14` |
| active-root EOS | `1.565e-13` |
| root selection | `1.256e-12` |
| source complementarity | `6.490e-9` |

The zero objective and zero exact gap are not performance evidence. The
comparison is decided by the physical point, explicit root-count and
nontriviality identities, regime, and source residuals. Lowered-row residuals
are retained separately in every record.

Regenerate the DiscOpt half from the tracked version-2 artifact (or substitute a
fresh POUNCE version-1 artifact). Run output stays out of the repository, so
write it outside the tree:

```bash
python discopt_benchmarks/scripts/issue1526_pounce_flash.py \
  discopt_benchmarks/results/issue1526/pounce_gate1_smoke_v2.json \
  /tmp/pounce_gate1_smoke_v3.json --cold
```

The output is `pounce-flash-results/3` (jkitchin/pounce#1282). Pass `--full` for
POUNCE's 34-temperature path. The runner refuses a missing POUNCE point rather
than substituting an unstamped oracle seed, gates every exact warm start through
`accept_local_incumbent`, marks every seeded record `start: "pounce"`, and
validates the output against POUNCE's packaged version-3 schema before writing
it. A POUNCE without that schema (0.19.0 and earlier) is refused, not downgraded
to version 2, because a version-2 file cannot say which records were seeded.

The tracked `pounce_gate1_smoke_v2.json` is the version-2 artifact as it was
produced for #1526, kept as the runner's input and as a test fixture.

## Cold (unseeded) exact arm (#2395)

With `--cold` the runner also solves the GDP and SOS1 cells **without** the
POUNCE incumbent, so a certificate there is an independent exact solve rather
than a check of POUNCE's point. Those cells go in the same file, as
`comparison.cold`, with `start: null`, the time limit and the hardware the result
is stated for. Every cold cell is kept: a timeout is a `failed` cell with no
objective, bound or gap. Without `--cold` the arm is recorded as `not_run` with a
reason. (Until jkitchin/pounce#1282 added version 3, the version-2 schema closed
`comparison` and every record, so this arm was written to a separate
`discopt-flash-cold-arm/1` file; that format is gone.)

The cold solves rest on two changes, each necessary:

- the fixture bounds every Peng--Robinson root variable (`three_root_z`,
  `one_root_z`, `compressibility`) to an interval-arithmetic enclosure of the root
  it can take at the model's T and P (`root_enclosures`), padded by 1% of its
  width; without them the root variables sit at `[1e-4, 1.5]` behind big-M rows
  and propagation never tightens them;
- `one_hot_config_subnlp` treats the SOS1 lowering's `sum(binaries) <= 1` rows as
  selection groups (member choices before "none"), and a candidate whose zero
  start lies on a `log` singularity takes its single solve from the box midpoint
  (#2396).

Measured 2026-12-01 on this change (branch `claude/discopt-issue-2395-07sc6n`),
4-core Intel Xeon @ 2.10 GHz container, Linux, Python 3.13, solves run one at a
time, `time_limit=60` s, `deterministic=True`:

| T (K) | regime | GDP | SOS1 |
|---|---|---|---|
| 250 | liquid | certified, 1 node, 12.7 s | certified, 1 node, 12.2 s |
| 268 | liquid | certified, 1 node, 11.0 s | certified, 1 node, 11.5 s |
| 300 | two_phase | certified, 1 node, 11.4 s | certified, 1 node, 11.1 s |
| 324 | vapor | certified, 1 node, 11.3 s | certified, 1 node, 11.5 s |
| 350 | vapor | certified, 1 node, 11.1 s | certified, 1 node, 11.7 s |

Every cell matches the oracle regime and root branches and has an empty
`comparison_record_failures`. Worst over the ten: beta error `1.35e-14`, x/y error
`1.40e-14`, compressibility error `1.55e-15`, any source residual `1.72e-15`,
lowered row `3.67e-16`.

Ablation (same machine, three solves sharing it, 60 s, certified cells of 10): the
root boxes alone 3, the solver changes alone 6, both 10. Without either, `main`
certifies 4 (GDP at 268 and 300 K, SOS1 at 268 and 324 K, two of them within
2 s of the limit).

Regenerate with the `--cold` command above.
