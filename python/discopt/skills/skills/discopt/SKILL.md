---
name: discopt
description: Build, solve and interpret optimization models with discopt, a global MINLP solver (Python API, Rust core). Use when the user wants to formulate an LP, MILP, NLP or mixed-integer nonlinear problem in Python, solve it with discopt, read a SolveResult, find out why a solve is slow or finds nothing, or import/export .nl and GAMS models.
license: EPL-2.0
compatibility: Requires Python 3.12+ and the discopt package (`pip install discopt`); see the Setup section.
---

# discopt

discopt is a mixed-integer nonlinear programming (MINLP) solver. It finds
**certified global optima** by spatial branch and bound over convex relaxations,
so a result marked `optimal` comes with a proved bound, not only a good point.

## Setup (check before writing code)

Before building or solving anything, confirm discopt is importable in the
user's environment:

```bash
python -c "import discopt; print(discopt.__version__)"
```

If that fails with `ModuleNotFoundError`, discopt is not installed. Tell the
user, then install it (ask before modifying their environment):

```bash
pip install discopt          # or: uv pip install discopt  /  uv add discopt
```

- Requires **Python 3.12 or newer**. On older Python pip reports "no matching
  distribution"; the fix is a newer interpreter (e.g. `uv venv --python 3.12`),
  not a source build.
- Prebuilt wheels cover macOS (Intel and Apple silicon), Linux (x86_64,
  aarch64) and Windows, so no Rust toolchain is needed. If pip starts compiling
  Rust, the platform has no wheel; building from source needs `rustup` and is
  rarely what a new user wants, so stop and say so.
- Install into the same interpreter that will run the model (a virtualenv, a
  notebook kernel, `uv run`). Installing into one Python and running another is
  the most common "installed but can't import" cause.
- Verify with `discopt test`, which imports the Rust extension and solves a tiny
  model. `discopt about` lists versions and optional dependencies.

The base install solves LP, MILP, NLP and MINLP. Extras are needed only for
specific features:

| extra | for |
|---|---|
| `discopt[pyomo]` | using discopt from Pyomo (`SolverFactory("discopt")`) |
| `discopt[jax]` | sensitivity (`Model.sensitivity`, `solve(sensitivity=True)`), `dm.custom`/`implicit`/`argmin`, differentiable layers |
| `discopt[mcp]` | `discopt mcp`, a server that lets an AI client solve and debug models |
| `discopt[nn]` | embedding ONNX neural networks; `[torch]` / `[ml]` for PyTorch / scikit-learn models |
| `discopt[ipopt]` | the optional cyipopt NLP backend |
| `discopt[llm]` | LLM-assisted features |

A feature that needs a missing extra raises an `ImportError` naming the extra
to install. Design of experiments is a separate package: `pip install discopt-doe`.
So is the elimination of variables that equations define:
`pip install discopt-aggregation`.

## Build a model

```python
import discopt.modeling as dm

m = dm.Model("example")
x = m.continuous("x", lb=0, ub=5)
y = m.continuous("y", lb=0, ub=5)
z = m.binary("z")
# also: m.integer("n", lb=0, ub=10), and shape=(n,) for arrays

m.minimize(x**2 + y**2 + z)  # or m.maximize(...)
m.subject_to(x + y >= 1, name="cover")
m.subject_to(x**2 + y <= 3, name="cap")

m.validate()  # catch modeling errors before solving
result = m.solve(time_limit=60, gap_tolerance=1e-4)
```

Guidelines:

- Give every variable **finite bounds** whenever the problem allows it. Global
  solvers relax nonlinear terms over the variable box, so tight bounds give
  tighter relaxations and faster certificates.
- Name every constraint (`name=...`); diagnostics refer to them by name.
- Use `dm.exp`, `dm.log`, `dm.sqrt`, `dm.sin`, ... and `dm.sum(...)` instead of
  `numpy` or `math` functions on decision variables.
- Vectorize with `shape=` and `@` instead of Python loops over scalars.
- Start with no other options than `time_limit` and `gap_tolerance`. `solve` gives nearly
  every model to discopt's Rust solver; most other options (`rlt`, `psd_cuts`, `threads`,
  `nlp_solver`, ...) switch to an older engine, so set them one at a time and compare.

## Read the result

| field | meaning |
|---|---|
| `status` | `optimal`, `feasible`, `infeasible`, `unbounded`, `time_limit`, `node_limit`, `iteration_limit`, `error`, `no_feasible_point`, `unknown`, or a local status (`local_optimal`, `local_limit`, `local_infeasible`) |
| `objective` | objective value of the best point found (`None` if none) |
| `bound` | proved dual bound (lower bound for minimization) |
| `gap_certified` | `True` only when the gap between `objective` and `bound` is proved |
| `x` | dict of variable name to value (numpy arrays) |
| `node_count`, `wall_time` | search effort |
| `algorithm_route` | which method answered: `rust-linear`, `rust-convex`, `rust-spatial`, ... |

Interpretation rules:

- Only `optimal` (with `gap_certified=True`) is a global optimality claim.
  `feasible` and the limit statuses make no claim that the point is optimal. Either
  part can be missing: check `x` and `bound` for `None`, and report the gap if both
  are there.
- `local_optimal` and `local_infeasible` come from a local solver and carry no
  global claim. In particular, `local_infeasible` is **not** a proof that the
  model is infeasible.
- If no bound is reported, part of the model could not be relaxed (for example an
  opaque external function). Say so rather than presenting the point as optimal.

## Slow or stuck

Look before you try options. `result.algorithm_route` says which engine ran: if it does not
start with `rust-`, drop the options that switched it. Then record a short run and read what
holds it back:

```python
from discopt import debug

result = m.solve(solver="rust", time_limit=20, debug=debug.record("run.jsonl", page="run.html"))
trace = debug.Trace("run.jsonl")
for finding in trace.diagnose():
    print(finding["code"], "-", finding["message"], finding["next"])
print("\n".join(trace.run("viz terms").output))   # any debugger command works on the record
```

- `open_variable`, `same_term`, `bound_stalled`: give the named variables tighter bounds, or
  rewrite the named term.
- `no_incumbent`: the constraints named are the ones that the points break. Pass a feasible
  point if you know one: `m.solve(initial_solution={x: 1.0, y: 0.5})`.
- An infeasible model: `discopt.compute_iis(m).summary()` lists constraints that conflict.

`run.html` is a page for the user to look at. With `discopt mcp` connected, the tools
`debug_start`, `debug_command` and `debug_viz` do the same in a live solve; in Claude Code
`/debug` guides through it. Details: `docs/debugger.md` and `docs/mcp.md` in the repository.

At a shell, `discopt report model.nl --explain` does this and writes a page: the solution, or
where the solve is stuck, or the constraints that contradict each other. `discopt review model.nl`
names the structure that a special method could use. For a model that stays open, the agent
`minlp-strategy-expert` goes on from there.

## Models made of pieces

When a model is several hard pieces tied by a few linear rows (bins, cutting patterns,
machines, vehicles, plants sharing a feed) and the default solve stalls, try
branch-price-and-cut:

```python
from discopt.decomposition.dantzig_wolfe import detect_dw_structures

for s in detect_dw_structures(m)[:3]:  # which rows could link the pieces?
    print(s.summary())
m.mark_coupling("demand")  # optional: choose the linking row(s) by name
result = m.solve(decomposition="dantzig_wolfe", time_limit=60)
print(result.solver_stats["dantzig_wolfe"])
```

The result means the same as for any other solve. Compare with the plain `m.solve()`, which is
often faster on small models. `decomposition="auto"` picks this route when all pieces are
knapsacks in identical copies (bin packing with one or several bin sizes, cutting stock). Two-stage models fit `decomposition="benders"` instead.

## Files and other formats

```python
m = dm.from_nl("problem.nl")   # AMPL .nl (MINLPLib, AMPL, Pyomo exports)
m.to_nl("copy.nl")             # also to_gams, to_lp, to_mps
```

discopt also reads GAMS (`dm.from_gams`), `.lp`, `.mps` and QPLIB files. Pyomo users can
call it via `SolverFactory("discopt")` (`pip install discopt[pyomo]`).

## Going further

In Claude Code, `uvx knowhow add jkitchin/discopt --all` (or
`discopt install-skills`) also installs task-specific slash commands
(`/formulate`, `/diagnose`, `/reformulate`, `/convert`, `/explain-model`,
`/estimate`, `/debug`, `/benchmark-report`) and expert subagents.

Documentation: https://github.com/jkitchin/discopt
