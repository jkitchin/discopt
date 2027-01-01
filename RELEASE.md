# Release Checklist

This is the authoritative procedure for cutting a discopt release. Copy this
checklist into the release tracking issue/PR and tick items as you go. Do not
skip steps -- CI gates are defense-in-depth, not a substitute for working
through this list.

For each release, fill in:

- `vX.Y.Z` -- the target version
- `vA.B.C` -- the previous released version

The next planned release is **`v0.19.0`** (minor bump on top of `v0.18.0`: new
public API -- `Model.solve(solver="rust")` and the `discopt-solver` crate (#2610), the
debugger for it (#2933), the oximo backend (#2948), and complementarity without bounds on
its sides (#2974) -- changed defaults (most models are solved by the Rust crate, #2610 and
#2914), and correctness fixes for false certificates and bounds (#2927, #2942, #2943,
#2973)). The `[Unreleased]` section of `CHANGELOG.md`
and the files in `changelog.d/` have the full list.

---

## 1. Pre-flight

- [ ] Working tree is clean (`git status`) and on `main`, up to date with `origin/main`.
- [ ] No open issues tagged `release-blocker` on GitHub.
- [ ] Decide the version bump (major / minor / patch) against SemVer; record the rationale in the release tracking issue.
- [ ] Create a release branch: `git checkout -b release/vX.Y.Z`.

## 2. Correctness and tests (must all pass -- zero tolerance)

- [ ] `cargo test -p discopt-core` -- all Rust tests green.
- [ ] `JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 pytest python/tests/ -v` -- full Python suite green.
- [ ] `pytest python/tests/ --cov=discopt` -- coverage >= 85%.
- [ ] `pytest discopt_benchmarks/tests/ -v` -- benchmark suite green. **Read the
      skip count, not just the exit code.** As of v0.8.0 this suite reported
      `321 passed, 118 skipped`, and all 118 were unconditional-skip stubs in
      `tests/test_correctness.py` and `tests/test_interop.py` that had never
      executed (#1050) -- not optional-dependency gates. Both are resolved:
      `test_correctness.py`'s 109 now solve real instances, and `test_interop.py`
      was deleted (it tested 14 `discopt._rust` helpers that never existed; its
      real intent is covered by `python/tests/test_batch_dispatch.py`).
      A skip count is still worth reading, but a *stub* skip now fails the
      session outright -- see the no-op suite guard in `tests/conftest.py`.
- [ ] `pytest discopt_benchmarks/tests/test_correctness.py -m correctness -v` --
      **the `-m` is required**, for the same reason as the `python/tests` item
      below: that file is now marked `correctness`, which the root `addopts`
      deselects, so the bare command above silently collects and deselects all 109.
      This is the lane that checks the reported objective against MINLPLib's
      `.solu`, that no dual bound exceeds a known optimum, that incumbents are
      feasible and integral, and (`TestDeterminism`) that a `deterministic=True`
      solve reproduces run to run. Instances resolve from
      `python/tests/data/minlplib_nl/` and then from the MINLPLib snapshot named
      by `DISCOPT_MINLPLIB_NL`; anything absent skips with that reason. Raise
      `DISCOPT_BENCH_TIME_LIMIT` (default 30 s) for a release-grade run -- at the
      default, instances that do not reach optimality in time skip rather than
      assert.
- [ ] `pytest python/tests/ -m "correctness" -v` -- **`incorrect_count == 0`**.
      Non-negotiable per `CLAUDE.md`. **The `-m` is required, not optional.**
      `pyproject.toml`'s `addopts` defaults to
      `-m 'not slow and not correctness and not ...'`, so the obvious command
      `pytest python/tests/test_correctness.py -v` collects 83 items, deselects all
      83, and exits 5 ("no tests collected") having asserted nothing. Passing `-m`
      overrides that filter and selects the real 498-test tier.
- [ ] Dispatch the **slow** correctness lane in CI: `gh workflow run ci.yml --ref
      release/vX.Y.Z`. The `python-correctness-slow` job is `workflow_dispatch`-only
      and its own comment in `ci.yml` says to run it "deliberately, before a release
      or when touching the certificate path" -- it is the only lane that exercises
      `-m "correctness and slow"`, which neither the PR jobs nor a default local
      `pytest` run reaches.
- [ ] `make bench-smoke` -- smoke benchmark passes.
- [ ] Phase gates relevant to this release. The evaluator was repaired by
      [#1420](https://github.com/jkitchin/discopt/issues/1420) (it had been ignoring each criterion's
      declared `suite`, so criteria naming `nlp_cutest`, `lp_netlib`, `full` and `comparison` were
      all scored against whichever single results file was loaded, and two `phase1` criteria
      observably reported the identical number). A `--gate phaseN` verdict is now evidence.
      **Read the three statuses as three different things:** `PASS`/`FAIL` are measured solver
      results; `NOT MEASURED` means the criterion's panel does not exist on this machine, and it
      blocks the gate exactly as a failure does. Do not clear a `NOT MEASURED` by deleting the
      criterion — produce the panel, or record in the release notes that the gate is unmet.
      Measured 2026-09-22 on this tree: `phase1` = 3 PASS / 1 FAIL (`interop_overhead` 0.6267 vs
      ≤ 0.05, a real miss) / 4 NOT MEASURED, and `phase4` (the release gate) = 1 PASS / 1 FAIL
      (`beats_couenne` 0.8571) / 5 NOT MEASURED. Four of those unmeasured criteria need corpora
      with no loader in this tree (Netlib, SuiteSparse) or their own harness (CUTEst, via
      `scripts/run_cutest_benchmarks.py`); the rest need a `full` corpus run. Certification
      evidence for v0.9.0 therefore still comes from the `global50` panel plus the corpus
      correctness lane, both of which are sound and independently reported.
      Each `--gate phaseN` check reads the most recent results in `reports/` for **each suite its
      criteria declare** (use `--suite-results SUITE=PATH` when a panel was saved under a
      different name). These runs are expensive (each suite uses a 3600 s per-instance time
      limit and `run_benchmarks.py` exposes no `--time-limit` override) and are typically a
      CI-only step for patch releases. Re-measured 2026-09-24 against the current corpus:
      `phase1` filters to **73** instances and `phase3` to **106**, not the 35/55 this file
      previously recorded, so the `instances x cap` worst case is ~179 h rather than the ~90 h
      quoted here before. Treat that as a bound, not an estimate: it assumes every instance
      burns its full hour, which is not how either suite behaves -- the real cost is set by the
      tail of instances that do NOT solve quickly, and `--workers` is ignored by the figure
      entirely. Measure the tail before planning around either number:
  - [ ] `python discopt_benchmarks/run_benchmarks.py --suite phase1 && python discopt_benchmarks/run_benchmarks.py --gate phase1`
  - [ ] `python discopt_benchmarks/run_benchmarks.py --suite phase3 && python discopt_benchmarks/run_benchmarks.py --gate phase3`
  - [ ] `phase4` is the release gate and needs **no** `[suites.phase4]` entry — every one of its seven criteria names
        `full` or `comparison` (see `[gates.phase4.criteria]`), and since #1420 the gate loads those suites directly, so
        it runs with no arguments once the panels exist:
        ```bash
        python discopt_benchmarks/run_benchmarks.py --suite full
        python discopt_benchmarks/run_benchmarks.py --gate phase4
        ```
        (Earlier revisions of this checklist said to skip phase4 "until a `[suites.phase4]` entry is added". That was a misreading of
        `_run_gate_check`, which accepts `--output` in place of the same-named suite; corrected 2026-09-20 for v0.9.0.)
  - [ ] Review `reports/phase*_gate_report.md` -- no regressions vs. the previous release.

## 3. Lint, format, types

- [ ] `pre-commit run --all-files` -- clean. This runs `ruff` (lint + format), `mypy`, and `cargo fmt`.
- [ ] Confirm `ruff` version in `.pre-commit-config.yaml` and `.github/workflows/ci.yml` still match (currently pinned to `0.14.6`).

## 4. Documentation

- [ ] `README.md` reviewed -- install commands, feature list, minimum Python/Rust versions, and badges all accurate.
- [ ] `jupyter-book build docs/` -- **zero warnings** (project rule per `CLAUDE.md`; fix any that appear).
- [ ] New features since the last release have a notebook or tutorial entry under `docs/notebooks/` and are linked from `docs/_toc.yml`.
- [ ] New citation keys added to `docs/references.bib`; rendered page `docs/references.md` still builds.
- [ ] `make notebooks` -- every notebook in `docs/notebooks/` and `manuscript/` executes end-to-end without error (600 s timeout per notebook).
      **This needs the `discopt-doe` plugin installed**, and nothing in the repo
      declares that: `docs/notebooks/cstr_fit_doe_optimize.ipynb` does
      `from discopt import doe`, which `discopt` has not provided since
      [#410](https://github.com/jkitchin/discopt/pull/410) extracted it to the
      standalone `discopt-doe` distribution (`discopt` is a namespace package, so
      installing the plugin restores the `discopt.doe` import path unchanged). CI
      never runs `make notebooks`, so nothing catches this before a release. If
      that one notebook is the only failure, check the plugin before reaching for
      the notebook:
      ```bash
      python -c "from discopt import doe"   # ImportError => install the plugin
      ```
      Measured 2026-09-22: an *editable* plugin install whose source tree had been
      moved presented exactly as a broken notebook -- `pip show discopt-doe`
      reported it installed and healthy while `import` failed, because the
      editable finder still mapped `discopt.doe` to a path that no longer existed.
      `pip show` is not evidence that a plugin imports; run the import.
- [ ] `docs/intro.md` landing page reflects the headline features of this release.
- [ ] MINLPLib performance curves redrawn from this release's full panel. Run the
      full corpus first (`docs/dev/minlplib-benchmark-runbook.md` §2, 30 s, the
      release build against SCIP), then overwrite the four figures in
      `docs/_static/benchmarks/` (they are shown in `docs/comparison.md`):
      ```bash
      for m in solve wall; do
        python discopt_benchmarks/scripts/minlplib_profiles.py --out <out> \
            --solu $M/minlplib.solu --sense-csv $M/instancedata.csv \
            --arm <discopt arm> --metric $m
      done
      ```
      Draw the solved share by problem class from the same run with
      `minlplib_class_figures.py` (runbook §7).
      To add BARON, run `minlplib_baron_panel.py` (runbook §8, about 6-8 h serial)
      and pass `--baron-from <baron out>/results.jsonl`. The docs show the
      `discopt-solver` command as the discopt curve: run `minlplib_cli_panel.py`
      (runbook §9, about 2.5 h with 3 workers) on the release commit and pass
      `--arm cli --cli-from <cli out>/results.jsonl`.
      Labels come from the rows (`discopt_version`, `scip_version`, the command's
      `solver_commit`), so check the
      legend names this release. The solved counts it prints must equal `analyze`'s,
      and it exits non-zero on zero rows or a discopt `wrong`. Commit the PNGs only;
      `results.jsonl` stays out of the repo. Update the commit and counts in the
      caption in `docs/comparison.md`.
- [ ] API docs (`autoapi`) regenerated as part of the Jupyter Book build -- spot-check that a few new public symbols appear.

## 5. Manuscript

The manuscript source of truth is `manuscript/discopt.org` (org-mode). The
`discopt.tex` file is **generated** from the .org file -- never edit `.tex`
directly; always re-export from org.

- [ ] `manuscript/discopt.org` reviewed -- narrative covers any new features in this release.
- [ ] Re-export `discopt.org` -> `discopt.pdf` from the shell using the `scimax` CLI
      (the `scimax-vscode` CLI; verify it is on `PATH` with `scimax --help`):

      ```bash
      scimax export manuscript/discopt.org --format pdf
      ```

      Full CLI signature:
      ```
      scimax export <file.org> [--format html|latex|pdf] [--exporter <id>] [--output <path>] [--json]
      ```

      Notes:
      - `--format pdf` runs the org-mode LaTeX export *and* compiles the `.tex` to a
        fresh `.pdf` in a single step.
      - `--format latex` stops at the `.tex` (useful for inspecting before
        compilation, or for arXiv tarball preparation in the last item below).
      - `--output <path>` overrides the default output location (defaults to the
        source file's directory; e.g. `manuscript/discopt.pdf`).
      - `--json` emits structured output including any export warnings/errors;
        useful in CI but not required for a manual release.
      - `--list-exporters` shows custom exporters; the discopt manuscript uses the
        default LaTeX exporter (no `--exporter` flag needed).
      - The `C-c C-e l p` keybinding from inside Emacs / scimax produces the same
        result if you prefer the interactive workflow.
- [ ] Confirm no LaTeX warnings about undefined references or missing citations in
      the export output. Re-run with `--json` if you want machine-readable warnings.
- [ ] Re-execute manuscript notebooks against current code:
  - [ ] `manuscript/benchmark_lp_qp_speedup.ipynb`
  - [ ] `manuscript/minlplib_smoke_test.ipynb`
  - [ ] `manuscript/piecewise_gap_reduction.ipynb`
- [ ] Numbers and figures in `discopt.pdf` match the latest phase gate reports in `reports/` and the refreshed manuscript notebooks above.
- [ ] Author list, affiliations, and acknowledgments still correct.
- [ ] Citation keys resolve against `manuscript/references.bib`.
- [ ] If preparing an arXiv submission for this release: build a tarball with `discopt.tex`, `references.bib`, `manuscript/figures/`, and `discopt.bbl`, then compile once in a clean directory to confirm it builds standalone.

## 6. Roadmap and project tracking

- [ ] `ROADMAP.md` updated -- completed phases/items marked, next phase highlighted.
- [ ] `tasks.org` reconciled (if used).
- [ ] Any `reports/*.md` that describe project state refreshed for this release.

## 7. Changelog

- [ ] `python scripts/collect_changelog.py` has moved the entries of `changelog.d/` into `## [Unreleased]`, and only its `README.md` is left there.
- [ ] `CHANGELOG.md` has a new `## [X.Y.Z] - YYYY-MM-DD` section with entries grouped under **Added / Changed / Deprecated / Removed / Fixed / Security**.
- [ ] Everything previously under `## [Unreleased]` has been moved into the new version section.
- [ ] Entries cite PR numbers / commit hashes where helpful.
- [ ] Compare-link footnotes at the bottom of `CHANGELOG.md` updated:
  `[X.Y.Z]: https://github.com/jkitchin/discopt/compare/vA.B.C...vX.Y.Z`

## 8. Version bump

- [ ] `pyproject.toml` -- bump `version = "X.Y.Z"`.
- [ ] `python/discopt/__init__.py` -- bump `__version__ = "X.Y.Z"`.
- [ ] `CITATION.cff` -- bump `version: X.Y.Z` to match the tag. (`.zenodo.json` carries no version; Zenodo derives it from the git tag when the GitHub release is archived.) Note this file tracks the **last released** version, so finding the previous version here before this step is correct, not stale. The file currently carries no `date-released:` key -- add one set to the tag date while you are here.
- [ ] Grep for hard-coded version strings that might have been missed:
  `rg -n '\bA\.B\.C\b' --glob '!CHANGELOG.md' --glob '!docs/_build' --glob '!target'`
  (substitute the previous version `A.B.C`).
- [ ] Rebuild the Rust extension locally (`make build`, or `maturin develop --release` from the repo root) and re-run `pytest python/tests/ -m "not slow"` to confirm the bump didn't break imports.
- [ ] `python -c "import discopt; print(discopt.__version__)"` prints the new version.
- [ ] Restage the browser wheel at the new version: `crates/discopt-wasm/build-wheel.sh`,
      then `crates/discopt-wasm/build-wheel.sh --check`. It replaces
      `crates/discopt-wasm/web/wheels/discopt-A.B.C-*.whl` and rewrites
      `discopt-wheel.json`; commit the rename. (v0.12.0 did this in the release commit;
      the step was missing from this list.)

### Rust crates

`discopt-core`, `discopt-solver` and `oximo-discopt` go to crates.io with the release (§10). They have
versions of their own, in `crates/*/Cargo.toml`, not the version of the wheel.

- [ ] Look at what is published: `curl -s -H "User-Agent: discopt-release" https://crates.io/api/v1/crates/discopt-core`
      (without a `User-Agent` every crate looks unpublished), and the same for the other two.
- [ ] Bump each crate that changed since its last publication. Before 1.0 a breaking change is a minor
      bump (`0.2.0` -> `0.3.0`), and anything else a patch.
- [ ] A crate whose dependency got a new minor version changes too: `discopt-solver` names the version
      of `discopt-core`, and `oximo-discopt` that of `discopt-solver`. Update these, then `Cargo.lock`
      (`cargo check --workspace`).
- [ ] First publication only: the READMEs become the pages on crates.io and cannot be changed without a
      new version. Replace "not on crates.io" and the `git = ` dependency in
      `crates/oximo-discopt/README.md` and `docs/oximo.md` by `oximo-discopt = "0.1"`, and
      `cargo install --path crates/discopt-solver` by `cargo install discopt-solver` in `README.md`,
      `crates/discopt-solver/README.md` and `docs/discopt_solver.md`.
- [ ] `cargo package -p discopt-core -p discopt-solver -p oximo-discopt` -- each crate builds from its
      package alone. CI's `Rust crates package` job runs the same.

## 9. Review and merge

- [ ] Open a PR from `release/vX.Y.Z` -> `main`, titled `release: vX.Y.Z`.
- [ ] CI green on the PR (all matrix cells).
- [ ] At least one reviewer approval.
- [ ] Merge into `main` (squash or merge-commit, per project convention).

## 10. Tag and publish

- [ ] `git checkout main && git pull`.
- [ ] `git tag -a vX.Y.Z -m "discopt vX.Y.Z"` -- annotated tag on the merge commit.
- [ ] `git push origin vX.Y.Z` -- this triggers `.github/workflows/release.yml`.
- [ ] Watch the release workflow: one `abi3` wheel builds per platform -- Linux (x86_64 + aarch64), macOS (x86_64 + aarch64), Windows (x64) -- sdist built; the **Verify wheel coverage** step passes; PyPI upload succeeds.
- [ ] Verify on PyPI that `https://pypi.org/project/discopt/X.Y.Z/` exists and lists **6 files**: five `cp3NN-abi3` wheels plus the sdist.
      *Green build jobs are not evidence of coverage.* v0.8.0 published with macOS
      and Windows wheels for 3.12 only against `requires-python = ">=3.10"`, and
      every job was green (#1055). The workflow now runs
      `.github/scripts/check_wheel_coverage.py` on the collected artifacts before
      uploading; if that step is ever removed or skipped, check the file list by
      hand:
      `curl -s -H "User-Agent: <you>" https://pypi.org/pypi/discopt/X.Y.Z/json | python -c "import json,sys; [print(u['filename']) for u in json.load(sys.stdin)['urls']]"`
- [ ] In a clean virtualenv: `pip install discopt==X.Y.Z` then `python -c "import discopt; print(discopt.__version__)"`. Do this on the **oldest** supported Python, not the newest -- an ABI gap shows up there first.

- [ ] Publish the crates, from the tag and only after PyPI has the wheels. **This cannot be undone**: a
      version can be yanked, but neither removed nor uploaded again. In this order, since each needs the
      one before (`cargo login` first, with a token that may publish new crates and updates; leave out a
      crate whose version did not change):
      ```bash
      git checkout vX.Y.Z && git status --short   # prints nothing
      cargo publish -p discopt-core
      cargo publish -p discopt-solver
      cargo publish -p oximo-discopt
      ```
- [ ] In an empty directory outside the repository: `cargo install discopt-solver`, then solve a `.nl`
      file with it. Check that https://docs.rs/discopt-solver built.

## 11. GitHub Release

- [ ] Draft a GitHub Release for tag `vX.Y.Z`.
- [ ] Title: `discopt vX.Y.Z`.
- [ ] Body: a short "Highlights" section, then the new `CHANGELOG.md` section —
      **unless it does not fit.** A GitHub release body is capped at 125,000
      characters and the whole section must fit under that, headings and all.
      Measure before pasting (`awk '/^## \[X\.Y\.Z\]/,/^## \[/' CHANGELOG.md | wc -c`);
      v0.9.0's section was 145,684 characters and could not be pasted at all.
      When it does not fit, publish Highlights plus a permalink to the section at
      the release tag — `https://github.com/jkitchin/discopt/blob/vX.Y.Z/CHANGELOG.md`
      — and say in the body how large the full changelog is, so the link reads as
      a deliberate choice rather than an omission. Link the *tag*, never `main`:
      `main` moves, and §12 adds an `## [Unreleased]` header to it minutes later.
- [ ] Attach any relevant phase gate reports or benchmark plots.
- [ ] Publish the release (not draft).

## 12. Post-release

- [ ] Bump `pyproject.toml` and `python/discopt/__init__.py` to the next dev version (e.g. `X.Y.(Z+1).dev0`) on a follow-up commit to `main`.
- [ ] Add a fresh `## [Unreleased]` header to `CHANGELOG.md`.
- [ ] Announce the release on the project's usual channels.
- [ ] Close the release tracking issue.
- [ ] Open issues for any known gaps surfaced during the release that were not blockers.
