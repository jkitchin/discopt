# MINLPLib benchmark runbook (discopt vs SCIP, 30 s)

How to run the full-corpus MINLPLib comparison behind the scoreboard in
`docs/dev/scip-parity-plan.md` §5, and how to read its numbers without
fooling yourself. The harness is
`discopt_benchmarks/scripts/scip_parity_panel.py`; its docstring lists the
measurement rules. This file is the procedure around it.

For the three-way comparison with BARON, see CLAUDE.md, "The 3-way
head-to-head". BARON does not go through this harness.

## 1. What you need

**The corpus.** Download three files from minlplib.org into one directory,
`$M`, and unzip the `.nl` archive there:

```bash
mkdir -p $M && cd $M
curl -LO https://www.minlplib.org/minlplib_nl.zip
curl -LO https://www.minlplib.org/minlplib.solu
curl -LO https://www.minlplib.org/instancedata.csv
unzip -q minlplib_nl.zip
```

Pass the directory that holds the `<name>.nl` files as `--corpus`. With the
2026-12 archive that is `$M/minlplib/nl`, 1609 instances. `minlplib.solu` is
the oracle, and `instancedata.csv` gives each instance's objective sense.
Instances with no row in `minlplib.solu` (21 in 2026-12) are never scored
as solved.

The local copy of the corpus described in CLAUDE.md
(`~/Dropbox/projects/discopt-minlp-benchmark/`) also works, if it is
current.

**A discopt build per commit you measure.** Give each commit its own
worktree and its own venv, so an arm can never import the wrong tree:

```bash
git worktree add ../wt-<ver> <commit>
python3.12 -m venv ../venv-<ver> && . ../venv-<ver>/bin/activate
cd ../wt-<ver> && pip install -e ".[dev,pounce,ipopt,highs]" maturin
maturin develop --release        # from the worktree root, never crates/
python -c "import discopt; print(discopt.__file__)"   # must name the worktree
```

A release build takes 15-25 minutes on one core. Every result row records
`discopt.__file__` and the git commit, so check them before you believe a
run.

**pyscipopt for the SCIP arm**, in any venv: `pip install pyscipopt`. Rows
record the pyscipopt version, and `analyze` refuses to mix versions.

**A quiet machine.** The runs below use 3 workers on 4 cores. Start nothing
else that competes for CPU, and check `uptime` and `pgrep -fa python`
first.

**One thread per solve.** Set `DISCOPT_MILP_THREADS=1` whenever more than one worker runs
(#2868). By default the Rust MILP engine takes up to four cores for one solve, so several
workers would compete for them, and walls would not compare with runs made before 2026-12-23.
The number of threads also changes the tree, and `auto` depends on the machine's CPU count:
any check of an exact `node_count` on a MILP needs `DISCOPT_MILP_THREADS=1` or
`deterministic=True`. A single-worker panel may keep `auto`; state which one was used.

## 2. The full run

The command takes one arm (discopt) and reuses the SCIP rows from an
earlier run:

```bash
python -u discopt_benchmarks/scripts/scip_parity_panel.py run \
    --out <out> --corpus $M/minlplib/nl --arms discopt \
    --python discopt=$(realpath ../venv-<ver>/bin/python) \
    --time-limit 30 --workers 3 >> <out>/run.log 2>&1
```

- **Time:** about 4.5 hours for the discopt arm at 3 workers, and about the
  same again for SCIP.
- **Progress:** one line per instance in `run.log`. "No output" is not
  "dead": check `pgrep -f scip_parity_panel` and whether
  `<out>/results.jsonl` is growing.
- **Resuming:** results are appended as each arm finishes. Rerunning the
  same command skips the rows already done. A killed run, or a container
  that restarts, loses at most the instances in flight.
- **Cloud sessions:** an idle cloud container is reclaimed, and the run
  dies with it. The 2026-12-13 run died twice this way. Start it with
  `setsid nohup ... &` and keep a background task waiting on it, for
  example `while pgrep -f scip_parity_panel; do sleep 60; done`, so the
  session stays active.

**SCIP rows.** Run the SCIP arm only when the pyscipopt version changes, or
when the earlier SCIP results file is gone. Use the same command with
`--arms scip --python scip=<venv with pyscipopt>/bin/python`. SCIP rows are
run data, so they are not in the repo; keep the file somewhere durable. The
first SCIP export, a CSV, was converted with `import-scip-csv --csv <file>
--pyscipopt-version <v> --out <dir>`.

## 3. Scoring

```bash
python discopt_benchmarks/scripts/scip_parity_panel.py analyze --out <out> \
    --solu $M/minlplib.solu --sense-csv $M/instancedata.csv \
    --scip-from <scip-dir>/results.jsonl
```

It prints:
- the solved and wrong counts;
- the four-way split (both, SCIP only, discopt only, neither);
- the SCIP-only buckets: A no point, B optimal incumbent but open bound,
  C suboptimal and open bound, D suboptimal with the bound at the optimum;
- the SCIP-only routes;
- the protect list (written to `<out>/protect_discopt.txt`);
- wall overruns, and the incumbent verification count.

It exits non-zero on zero rows, on any discopt `wrong`, and on any discopt
incumbent that fails `verify_point`. Any of those stops the work.

## 4. Before you believe a change in the count

Two full runs of builds with no relevant difference can disagree by about
15 instances. The figure comes from one pair of runs (scip-parity plan §6,
2026-12-13), and about 15 of the movers finish at 20-30 s. A full-run delta
is therefore not a result. To check one:

1. List the instances whose classification changed between the two runs
   (`classify` in the harness module scores a row).
2. Re-run only those, both builds side by side, interleaved, 2 reps each:

   ```bash
   for rep in 1 2; do
     python -u discopt_benchmarks/scripts/scip_parity_panel.py run \
       --out <ab>/r$rep --corpus $M/minlplib/nl --arms old,new \
       --python old=<old venv>/bin/python --python new=<new venv>/bin/python \
       --names-file movers.txt --time-limit 30 --workers 3
   done
   ```

3. Count an instance as gained only if it is solved in both `new` reps and
   in neither `old` rep, with the incumbent verified. A loss is the reverse.
   Anything else is the edge.

On 2026-12-13 this turned a "+9" (13 in, 4 out) into 1 gained and 0 lost.

## 5. Flag A/B

- **Quick look:** the same driver takes two arms on one build:
  `--arms base,cand --env cand:DISCOPT_X=1`.
- **Graduating a flag:** use `flag_onoff_corpus_panel.py` (the command is
  in the scip-parity plan, §0 step 6) with both bars from CLAUDE.md §5.
- **Protect panel:** run the protect panel (`protect_discopt.txt` from the
  latest full run) twice; no instance on it may lose in both reps.

## 6. Recording

- Add a row to the scip-parity plan, §5. It should give:
  - the commit measured and the solver commit;
  - the split, the wrong count, and how many incumbents were returned and
    verified;
  - kills, the protect-list size, the median solved wall, and the overruns;
  - the bucket and route rows;
  - the result of the movers check from §4.
- Log anything surprising in §6.
- Keep `results.jsonl`, logs and analyze output out of the repo (CLAUDE.md,
  "Do not add run data to the repo"). Put the numbers and the commands in
  the plan or the PR.

## 5. Two discopt arms on a short list

To compare two discopt configurations (two LP engines, a flag on and off), use
repetitions on permuted copies and one core per worker:

```bash
python -u discopt_benchmarks/scripts/scip_parity_panel.py run --out <out> \
    --corpus $M/minlplib/nl --names-file names.txt --arms highs,rust \
    --env rust:DISCOPT_LP_ENGINE=rust --reps 4 --permute --pin \
    --workers 3 --max-load 6 --time-limit 30
```

```bash
python discopt_benchmarks/scripts/scip_parity_panel.py compare --out <out> \
    --solu $M/minlplib.solu --base highs --cand rust
```

- Repetition 0 is the file as given. Repetition `r` is a copy with rows and columns
  reordered by seed `r`, the same copy for every arm. A deterministic solve gives the
  same path twice, so repeating it unpermuted measures machine noise only.
- `--pin` matters when one arm uses HiGHS, whose worker threads ignore
  `OMP_NUM_THREADS`. Rows from pinned and unpinned runs are not comparable.
- Keep `--max-load` above the worker count, or the run spends most of its time waiting
  for its own load to fall. Leave one core free.
- Read the interval, not only the geometric mean. Under "certified less often", an
  instance one repetition apart is within the noise.

## 7. Release figures

Each release redraws the performance and data profiles in
`docs/_static/benchmarks/` from its full run (RELEASE.md §4):

```bash
for m in solve wall; do
  python discopt_benchmarks/scripts/minlplib_profiles.py --out <out> \
      --solu $M/minlplib.solu --sense-csv $M/instancedata.csv \
      --arm <discopt arm> --metric $m [--baron-from <baron out>/results.jsonl]
done
```

- With `--baron-from`, BARON is a third curve (§8), and `--cli-from` adds the
  `discopt-solver` command (§9). Without them the figures are
  discopt and SCIP only.
- Scoring is `classify` from the harness, so the curves end at `analyze`'s solved
  counts; a `wrong` answer is never plotted as solved.
- `solve` uses each solver's own clock and leaves out interpreter start-up,
  the import, the `.nl` read and discopt's incumbent re-verification. `wall` is the
  child process wall and charges those to the solver; on v0.18.0 that was a median
  0.37 s per instance for discopt and 0.10 s for SCIP, which dominates the ratios on
  easy instances. Show both.
- `--scip-from` takes SCIP rows from an earlier run when this one reused them.

The solved share by problem class comes from the same rows and the same scoring:

```bash
python discopt_benchmarks/scripts/minlplib_class_figures.py --out <out> \
    --solu $M/minlplib.solu --instance-csv $M/instancedata.csv \
    --arm <discopt arm> [--baron-from <baron out>/results.jsonl]
```

- `minlplib_class_dots` is the figure to read values from (paper, docs).
  `minlplib_class_radar` is an overview for a talk or a web page; the area inside an
  outline depends on the order of the spokes and has no meaning.
- A class is continuous or integer, quadratic or general, convex or nonconvex.
  MINLPLib marks no continuous instance as convex, so six of the eight occur.
- The class counts add up to the counts of `minlplib_profiles.py`, less any instance
  printed as `LEFT OUT` because `instancedata.csv` does not have it (`netmod_kar2`).

## 8. BARON on the full corpus

BARON does not go through the panel. The AMPL `baron` binary is demo-licensed (10
variables, 10 constraints) and refuses anything larger. The full license is the
one inside GAMS, and GAMS reads `.gms`, not `.nl`. The driver for the full corpus
is `discopt_benchmarks/scripts/minlplib_baron_panel.py`:

```bash
python -u discopt_benchmarks/scripts/minlplib_baron_panel.py --out <baron out> \
    --corpus $M/minlplib/nl --time-limit 30 --fetch
```

What it does:
- runs `gams <name>.gms minlp=baron optcr=1e-4 optca=1e-6 reslim=30 threads=1`
  per instance. Those are the panel's SCIP gap settings, so both solvers stop on
  the same gap.
- reads the GAMS trace record and writes panel rows (`arm="baron"`). Model status
  1 is `optimal`; 4, 10 and 19 are `infeasible`. Anything else keeps its point
  and bound but claims nothing.
- checks every listing for the full license and stops (exit 3) on the demo
  license, so a size-biased run cannot pass for a result.
- runs serially, because each job takes a seat of the floating network license.
  Rerunning with the same `--out` resumes.

The `.gms` sources come from `minlplib.org/gms/<name>.gms` and are cached in
`reports/gms_cache/` (ignored by git). `--fetch` downloads missing ones with
the User-Agent `discopt-bench`; set `DISCOPT_BENCH_UA` to add a contact. Never
hardcode a personal address in a script.

To score it, pass `--baron-from <baron out>/results.jsonl` to
`minlplib_profiles.py` (§7). It scores BARON with the same `classify` as the
other arms, so a bound past the oracle counts as `wrong` for BARON too.

Timing caveats:
- BARON's `wall` includes GAMS start-up and compilation. `solve_wall` is
  BARON's own `SolverTime`.
- The discopt and SCIP rows and the BARON rows usually come from different
  runs. Record the load of each, and do not read small time differences
  between them as results.


## 9. The `discopt-solver` command on the full corpus

The command (`crates/discopt-solver`, the Python-free Rust solver) does not go through
the panel either. It is one process per instance, timed as SCIP is, by
`discopt_benchmarks/scripts/minlplib_cli_panel.py`:

```bash
cargo build --release -p discopt-solver --target-dir <target>
python -u discopt_benchmarks/scripts/minlplib_cli_panel.py \
    --bin <target>/release/discopt-solver --corpus $M/minlplib/nl \
    --out <cli out> --time-limit 30 --workers 3 --commit $(git rev-parse HEAD)
```

What it does:
- runs `discopt-solver -q <name>.nl time_limit=30 threads=1 rel_gap=1e-4` and
  reads the result block (`status:`, `objective:`, `bound:`, `nodes:`, `time:`)
  into panel rows (`arm="cli"`). `solve_wall` is the `time:` line.
- kills a process 30 s past the limit (`--grace`) and keeps the row as
  `killed`; a run with no `status:` line is an `error` row with stderr's tail.
- appends each row as it ends; rerunning with the same `--out` resumes.

Build the binary from the commit under test, outside `maturin develop`, and pass
that commit: the label in the figures is the first nine characters of it.

Pass `--cli-from <cli out>/results.jsonl` to `minlplib_profiles.py` (§7). With
`--arm cli` the command is the discopt curve; with `--arm rust` it is a fourth
curve beside the Python route. Either way a `wrong` command row makes the script
exit 1, as a wrong discopt row does. The release figures are drawn with
`--arm cli --cli-from ... --baron-from ...`.

Measured 2026-12-26 at 30 s on `fafc96c88` (3 workers, 2.2 h; load 5–7 as it ended):
- the command solved 865 of 1610, 1 wrong (`p_ball_30b_5p_2d_m`, an incumbent
  inside the row tolerance taken as optimal; it certifies the true optimum on
  `e1ce1bb3f`), median solve time over solved 0.14 s;
- the Python route (`--arm rust`, discopt 0.18.0) solved 823, 0 wrong;
- SCIP solved 833 (8 wrong) and BARON 795 (10 wrong).

## 10. The fair three-way comparison

The figures in `docs/comparison.md` come from this procedure. It replaces §9's
separate runs of the command and of SCIP, which ran at different times under different
loads and called SCIP through PySCIPOpt.

discopt-solver and SCIP's own binary, paired:

```bash
cargo build --release -p discopt-solver --target-dir <target>
python -u discopt_benchmarks/scripts/minlplib_paired_panel.py \
    --bin <target>/release/discopt-solver --corpus $M/minlplib/nl \
    --out <paired out> --time-limit 30 --workers 4 --commit $(git rev-parse HEAD)
```

Each worker takes one instance and runs both solvers back to back, in an order drawn
from `--seed` and the instance name. The pair therefore shares whatever load the
machine has, and neither solver always runs first.

Both get the same rules:
- the same `.nl` file;
- one fresh process;
- one thread;
- the time limit, relative gap `1e-4` and absolute gap `1e-6`;
- a kill at the limit plus `--grace`, or past `--rss-cap-mb`.

The script writes `scip.set` (time, gaps and threads, nothing else) into the output
directory, so the settings SCIP ran with are kept with its rows. Rows record
`cli_version` and `scip_version`.

BARON runs separately (§8). Its full license lives only inside GAMS, so it reads the
`.gms` source, not the `.nl`, and runs serially. That difference is stated next to
the figures; it cannot be removed.

Drawing the figures:
- **Profiles.**
  `minlplib_profiles.py --out <paired out> --arm cli --baron-from <baron out>/results.jsonl`
  with `--metric solve` and `--metric wall`. Pass `--versions "<text>"` to print the
  software and machine as a footnote.
- **Venn diagram.**
  `minlplib_venn.py --arm discopt-solver=<paired>/results.jsonl:cli`
  `--arm SCIP=<paired>/results.jsonl:scip --arm BARON=<baron>/results.jsonl:baron`
  `--solu $M/minlplib.solu --meta <instancedata.csv> --versions "<text>"`.
  It also prints every `wrong` row with the size of its miss. Copy those into
  `comparison.md`: none is dropped, and the scoring is not loosened to clear one.
  A reference is replaced only where exact arithmetic proves it wrong, for every solver at
  once (`PROVED_MINIMA` in `scip_parity_panel.py`, so far the four `emfl` models).

Measured 2026-12-30 at 30 s on `7dab128ec` (0.19.0), the run the docs show:
- **Load.** Four workers, 3.4 h, with a load average of 8.3 at the start and 6.3 at the end.
- **discopt-solver**: 913 solved, 0 wrong, median solve time 0.15 s; none killed.
- **SCIP 10.0.2**: 837 solved, 9 wrong, median 0.34 s; 6 killed at the grace and 2 at the
  memory cap.
- **Scored again** in January 2027: both counts were one lower, and one wrong higher, when
  `emfl050_5_5` was compared with MINLPLib's value.
- **BARON**: the rows of 2026-12-26, reused.
- **Cores.** `threads=1` does not limit the sparse factorization in discopt-solver;
  `RAYON_NUM_THREADS=1` does. On the 189 instances proved in 2 s or more, rerun at the same
  commit with four at a time: 186 proved by default and 182 held to one core.

Measured 2026-12-27 at 30 s on `5c2243d95`:
- **Load.** Four workers, with the load average between 6 and 14 on 14 cores, about
  3.5 h. A serial BARON run shared the machine.
- **discopt-solver**: 876 solved, 0 wrong, median solve time 0.15 s; 4 runs killed
  at the grace.
- **SCIP 10.0.2**: 836 solved, 10 wrong, median 0.34 s; 6 runs killed at the grace and
  2 at the memory cap.
- **BARON 25.12.10** at 30 s (§8): 795 solved, 10 wrong.
- **Start-up.** The median of wall minus solve time was 0.006 s for the command, 0.04 s
  for SCIP and 0.42 s for BARON under GAMS.
