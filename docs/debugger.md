# Debugging a slow or stuck solve

A branch-and-bound solve that does not finish says little by itself: the gap is what it is.
The debugger opens the solve up. It pauses at a node, shows the tree, the relaxations, the boxes
and the terms behind them, draws them, and says what holds the solve back. It works on the solve
that you would get without it: same nodes, same value, same bound.

There are four ways in, all with the same commands:

| You are | Start with |
|---|---|
| in Python | `m.solve(debug=True)`, or `debug.record(...)` to look at it afterwards |
| at a shell | `discopt-solver model.nl --debug` |
| an agent, over MCP | the tool `debug_start` of `discopt mcp` |
| writing a program | `discopt-solver model.nl --debug-json` or `m.solve(debug="json")` |

{doc}`notebooks/debug_stuck_solve` follows one stuck solve from the first look to the fix.
{doc}`notebooks/interactive_debugger` shows the Python API.

## Start here

```text
$ discopt-solver wallfix.nl --debug
── discopt-dbg ── spatial search · node 0 @iter_start  bound none  best 1  open 0  0.01s
discopt-dbg> run 200
── discopt-dbg ── spatial search · node 200 @iter_start  bound 0  best 1  gap 100.0%  open 193  0.69s
discopt-dbg> diagnose
[warning] bound_stalled: The bound has stood at 0 for the last 199 nodes (0.67 s) with a gap of
    100.0%; 193 open nodes. The term 1/x0 is the furthest from its function in most relaxations.
    Tighter bounds on x0 make its relaxation better.
    see viz progress, viz open, viz terms, print node 8
[warning] open_variable: 4 variables in nonlinear terms have no finite range at the root: x1, x2,
    x3, x4. The relaxations of those terms are weak or missing there. Any valid bounds help.
    see print var x1, viz box
```

`diagnose` is the command to know. Each finding rests on numbers from this solve, and names the
commands that show them:

| Finding | What it says | What often helps |
|---|---|---|
| `no_bound` | nothing is proved about the value, and which part of the objective is to blame | a bound on the variable that it names |
| `bound_stalled` | the bound stands still, and the terms the relaxation loses most on | tighter bounds on their variables, or another form of the term |
| `no_incumbent` | no feasible point yet, and the constraints that the points break | a start point; a look at those constraints |
| `same_variable`, `same_term` | most splits, or most of the loss, are in one place | a tighter bound there |
| `open_variable` | a variable in a nonlinear term has no finite range | any valid bound |
| `narrow_nodes` | nodes too narrow to split, whose bounds are still too weak | a looser gap, better scaling |
| `lp_uncertified` | relaxations that ended in numerical trouble | scaling, a smaller box |
| `time_outside_tree` | most of the time went elsewhere than into the tree | `print time` says where |

## Commands

`help` lists them, and `help COMMAND` has examples. Tab completes commands and names.

- **Go on:** `step`, `stepi` (to the next pause within a node), `continue`, `run N` (until N
  nodes), `run +N` (N more), `detach`, `quit`. Ctrl-C pauses a solve that runs.
- **Stop at:** `break 50`, `break if gap<0.05 && nodes>=100`, `break on new_incumbent`,
  `break var x1` (where the search splits it), `tbreak`, `stop-at CHECKPOINT`, `watch gap`.
- **Look:** `info`, `print` with `node`, `path`, `box`, `relax`, `var`, `term`, `terms`,
  `equation`, `objective`, `point`, `open`, `time` and more, `diff` (what a node changed).
- **Explain:** `diagnose`; `viz tree`, `progress`, `terms`, `term`, `box`, `branching`, `open`,
  `lp`, `time`; `ask QUESTION --prompt-only` (text for a language model, sent nowhere).
- **Again:** `goto N` solves again up to node N, `restart`, `resolve NAME=VALUE` (with other
  settings). Nodes come in the same order each time.
- **Keep:** `save run.html`, `save run.json`.

A node passes these checkpoints: `iter_start`, `after_select` (its box is known),
`before_import` (its relaxation is solved), `after_process` (it is split or closed). The others
are `incumbent_found`, `search_ended`, and `terminated` at the end of the solve, where every
command that looks still works.

### Which solves

The Rust solver, which takes most models, has all of this, for its three searches: nonconvex,
convex and mixed-integer linear. A pause there takes nothing from `time_limit`. The searches in
Python have a smaller engine: `step`, `break`, `print`, `watch`. A model that the Rust solver answers
without a search tree, such as an LP, has one pause, at its end. A method in Python without one has
none, and `solve` warns of it.

In Python, another method can go on where the Rust solver ended without an answer. The debugger has
then seen only the first search, and `solve` warns of it. `m.solve(solver="rust", debug=...)` keeps
to the Rust solver.

Some settings keep a model from the Rust solver, for example any `DISCOPT_HEUR_*` variable. A
nonconvex model can then go to the native kernel, which has no pauses, so with a debugger attached
it goes to the search in Python instead. The nodes and the bound can differ from those of the solve
without a debugger; `algorithm_route` in the result names the search that ran.

`discopt_solver` as a Rust crate has the same debugger as an API, `discopt_solver::debug`.

## Keep a solve, and look at it later

```bash
discopt-solver model.nl --trace run.jsonl --view run.html
discopt-solver --replay run.jsonl
```

```python
from discopt import debug

m.solve(debug=debug.record("run.jsonl", page="run.html"))

trace = debug.Trace("run.jsonl")
trace.diagnose()  # the findings as data
trace.show("progress")  # one picture, in a notebook
trace.viz("branching")  # the numbers behind it
print(trace.run("print node 7"))  # any command
```

Neither pauses the solve. A replay has all commands that look. In a notebook, `trace` alone shows the
whole page.

The page is one HTML file without links to anything else, so it can be sent to someone. It holds
the names, the formulas and the numbers of your model.

A trace has one JSON object per line, a line per node, written as the solve goes. So the trace of
a solve that was killed is good up to that point. The first line has `"trace": "discopt-trace/1"`
and the model; the events are `search`, `enter` and `leave` (stages of the solve), `terms`,
`objective`, `point` (a better point), `node`, `drop` (a node closed without being taken up),
`steer`, `end` (of a search) and `done`.

## For agents

`discopt mcp` ({doc}`mcp`) has these tools. Each session is a process of its own.

| Tool | What it does |
|---|---|
| `debug_session_guide` | how to go about it; read it first |
| `debug_start` | starts a solve from a file, Python source or a trace, and pauses at once |
| `debug_command` | any command above; one that takes longer than its `timeout` pauses the solve |
| `debug_viz` | a picture as text and numbers, and the page for a person |
| `debug_state`, `debug_sessions`, `debug_close` | where a session stands, all of them, the end of one |

Long answers are cut, with `truncated` saying where and `full` naming a file with the whole.

## For programs

`--debug-json` and `debug="json"` speak one JSON object per line on standard input and output.
The first one is `hello`, with the commands, checkpoints, settings and capabilities, so a client
needs no list of its own. After a `pause` event, send a command as text or as
`{"cmd": "print node 7", "id": 3}`. Its `result` has the `request_id`, `ok`, `output` (lines of
text), `data` (the same as numbers) and `resumed`. While the solve runs, `pause` and `progress`
work, where `capabilities.commands_while_running` says so.

`viz` answers with the path of a file, and with the data itself after `artifacts inline`. With
`$DISCOPT_DBG_VIEWER` set to a program, `viz` starts it with that file.

(steering-a-search)=
## Steering a search

Two commands change the search. `inject x=1 y=2` offers a point, which counts only if it meets
the model and is better than the best one. `hint x` asks for a split of this node at `x`.

```{warning}
Steering changes the search. It can take longer, end at a limit without a proof of optimality,
and give another tree than a plain solve, so the run does not show what a plain solve does.
```

It cannot make a wrong answer look proved: bounds come from the relaxations as always, and no
command changes a node's box or bound. The result says what was done, in
`result.solver_stats["debug/steered"]` and on the page.

Steering is off unless a person turns it on: `--allow-steer` for `discopt-solver`,
`python -m discopt.debug` and `discopt mcp`, or `allow_steer=True` in Python. The prompt of
`m.solve(debug=True)` has a person at it, so it is on there. No tool or command inside a session turns
it on.
