# Contributing to discopt

Thank you for your interest in contributing to discopt. This document explains how contributions are scoped and reviewed, how to set up your development environment, run tests, and submit changes.

All participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).

## Before You Start: Propose First

Before taking on a contribution, please file a feature request / proposal
issue on the [issue tracker](https://github.com/jkitchin/discopt/issues) so
we can track and discuss it. This avoids duplicated or misdirected effort:
it lets us agree on whether the idea is a good fit, where it belongs (see
[Scope](#scope-core-vs-plugins) below), and what the best way to build it is
— before you invest time in code.

Small, well-formed projects are quite easy to implement, and if a proposal
is a good fit, the maintainer is happy to collaborate on it as time and
resources allow.

## Scope: Core vs. Plugins

There is a dividing line between core contributions and plugin / contrib
contributions:

- **Core contributions** are expected to be of general utility to MINLP
  modeling and solving — for example, the GDP, DAE, and NN embedding type
  modules.
- **Plugin / contrib contributions** are more domain-specific tools built on
  top of discopt — for example, the DOE package
  ([discopt-doe](https://github.com/jkitchin/discopt-doe)) or a
  microkinetic modeling language. These should be externally maintained as
  their own packages that depend on discopt: publish a namespace subpackage
  (`discopt.<name>`, see discopt-doe/discopt-mkm for the pattern) and, for CLI
  surface, register a subcommand in the `"discopt.cli"` entry-point group —
  the entry-point name is the subcommand and the value is a module exposing
  `add_subparser(subparsers)` and `run(args)` (protocol documented in
  `python/discopt/cli.py`).

The line is not always obvious, and we are open to discussion on where a
contribution might fall and what the best way to build it is. Raise this in
your proposal issue.

## LLM-Assisted Development

The maintainer almost exclusively uses Claude for development and for review
of issues and PRs. The project has a [CLAUDE.md](CLAUDE.md) that is used for
development; if you use Claude Code (or a similar tool), it will pick up the
project conventions from there.

LLM-generated code is welcome and will be considered, with the same bar as
any other contribution:

- It will be reviewed for consistency with the codebase and for correctness.
- It will be adversarially tested.
- Tests are expected for all contributions — LLM-generated or not. See
  [Running Tests](#running-tests) for the marker conventions and coverage
  requirements.

You remain responsible for the code you submit: review it yourself before
opening a PR, and be prepared to discuss and revise it.

## Development Setup

Prerequisites:

- Rust 1.89+ (`maturin develop --release --features pyo3/extension-module` leaves out the
  Rust solver, which is quicker to build; `Model.solve()` then uses the engines behind it)
- Python 3.12+
- Ipopt (optional cyipopt fallback only; `brew install ipopt` on macOS)

```bash
# Clone the repo
git clone https://github.com/jkitchin/discopt.git
cd discopt

# Create a Python virtual environment
python -m venv .venv && source .venv/bin/activate

# Install Python dependencies. The `pounce` extra pulls in POUNCE
# (pure-Rust Ipopt port, the default single-solve NLP backend); the
# `ipopt` extra adds the optional cyipopt fallback. JAX is the optional
# `jax` extra for users (#1873); `dev` includes it so the whole suite runs.
pip install -e ".[dev,pounce,ipopt,highs]"

# Build Rust-Python bindings (from the repo root, not crates/discopt-python/)
maturin develop --release
```

## Running Tests

### JAX is optional

`jax`/`jaxlib` are the `discopt[jax]` extra, not core dependencies (#1873).
A test that needs JAX must still pass on a JAX-less install, by skipping:

- a module that imports JAX (or a JAX-only `discopt` module) at collection time
  calls `pytest.importorskip("jax", reason=...)` before that import;
- a test that reaches JAX only at run time carries `@pytest.mark.requires_jax`,
  which `python/tests/conftest.py` turns into a skip when JAX is absent.

Library code that needs JAX calls `discopt._optional_jax.require_jax(feature)`
before importing it, so the user gets an `ImportError` naming the feature and the
extra. CI's `Python without JAX` job runs `pytest -m smoke` with JAX uninstalled,
plus the corpus-wide guard in `python/tests/test_1873_jax_optional.py`.

The Python suite is tiered so you can pick the right cost/coverage point.
Prefer the Make targets — they pin flags consistent with CI.

```bash
# Rust tests. discopt-solver, the default engine, is not a default member of the
# workspace, because POUNCE takes long to build: name it.
cargo test -p discopt-core
cargo test -p discopt-solver
cargo clippy -p discopt-solver -- -D warnings

# PR-fast (matches CI; excludes slow/correctness/integration/manual/cyipopt
# markers, includes pr_correctness; target <10 min).
make test

# Dev inner loop: unit + smoke markers only (~60 s).
make test-quick

# Subject-area slices (PR-fast filter applied within the slice).
make test-modeling   make test-solvers   make test-amp
make test-nn         make test-convexity make test-jax    make test-llm

# Long tail: only slow-marked tests.
make test-slow

# Known-optima validation (heavy).
make test-correctness

# Everything (slow + correctness + every marker).
make test-all

# Coverage (>=85% required); add to any pytest invocation.
pytest python/tests/ --cov=discopt
```

### Marker conventions

| Marker | Meaning | Runs in PR? |
|---|---|---|
| *(unmarked)* | Default solver/feature tests; <3 s each | yes |
| `unit` | Pure logic; no solver, no JAX trace beyond cached; <0.1 s | yes |
| `smoke` | One solve per code path on a tiny instance; <1 s | yes |
| `slow` | Backend cross-product, mid-size instances, ML training | nightly |
| `correctness` | Known-optima validation; usually also `slow` | nightly / pre-release |
| `pr_correctness` | Curated 5-instance correctness subset; <30 s total | yes |
| `integration` | End-to-end workflows (CUTEst, GAMS) | nightly / manual |
| `amp_benchmark` | AMP Alpine, MINLPTests, or incidence benchmark coverage | manual |
| `requires_cyipopt` | Requires the optional cyipopt/Ipopt solver stack | manual |
| `requires_pounce` | Requires the optional POUNCE (pure-Rust Ipopt port) solver | manual |

When adding a test, default to no marker for normal feature tests; add
`slow` if it routinely costs more than ~3 s, and `unit` or `smoke` if it
fits the budgets above. Never weaken `correctness` checks.

## Code Style

- Python: ruff v0.14.6 (pinned), line-length 100, target Python 3.12+
- Rust: standard rustfmt
- Type checking: mypy

```bash
ruff check python/
ruff format --check python/
mypy python/discopt/
cargo fmt --check
```

Pre-commit hooks are configured. Install with:

```bash
pip install pre-commit
pre-commit install
```

## Pull Request Process

1. File (or link to) a proposal issue describing the change (see
   [Before You Start](#before-you-start-propose-first)).
2. Create a feature branch from `main`.
3. Write tests for new functionality.
4. Ensure all tests pass and coverage stays >= 85%.
5. Run `ruff check` and `ruff format` before committing.
6. Keep commits focused; use descriptive commit messages.
7. Open a PR against `main` with a clear description that links the proposal issue.
8. Add a changelog entry as a file of its own, `changelog.d/<issue or PR number>-<words>.<group>.md` (`added`, `changed`, `fixed`, etc.; see `changelog.d/README.md`). Do not add it to `CHANGELOG.md`: open PRs would conflict there.

## Releasing

Releases are cut by following [`RELEASE.md`](RELEASE.md), which is the
authoritative checklist for tests, documentation, manuscript, changelog,
version bump, tagging, and PyPI publication. Tagging `vX.Y.Z` triggers
`.github/workflows/release.yml`, which builds wheels and publishes to PyPI.

## Project Structure

- `crates/discopt-core/` -- Rust solver engine (expression IR, B&B tree, presolve)
- `crates/discopt-solver/` -- the Python-free global solver: discopt-core plus POUNCE. It is the
  default engine of `Model.solve()` for most models, `solver="rust"`, the command
  `discopt-solver`, and the debugger (`src/debug/`). `cargo build` at the root leaves it out
- `crates/discopt-python/` -- PyO3 bindings
- `crates/discopt-wasm/` -- the browser page and the build of its wheel (no Rust crate)
- `python/discopt/` -- Python package (modeling API, numpy relaxation layer, solver orchestrator)
- `python/tests/` -- Python test suite
- `docs/` -- Jupyter Book documentation (notebooks live in `docs/notebooks/`)

## Reporting Issues

Use the GitHub issue tracker: https://github.com/jkitchin/discopt/issues
