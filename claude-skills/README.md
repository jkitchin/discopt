# discopt Claude Code Skills

The project's shareable Claude Code slash commands, agent personas and
Agent Skill live **inside the Python package** at `python/discopt/skills/`,
so they ship with the wheel and are available to anyone who has
`pip install`ed discopt.

## Install with knowhow (no discopt install needed)

The repository root has `commands/`, `agents/` and `skills/` symlinks into
`python/discopt/skills/`, which is the layout
[knowhow](https://github.com/jkitchin/knowhow) (v0.3+) discovers:

```bash
uvx knowhow add jkitchin/discopt --list          # 8 commands, 19 agents, 1 skill
uvx knowhow add jkitchin/discopt --all           # install everything
uvx knowhow add jkitchin/discopt --skill discopt # just the overview skill (any agent)
uvx knowhow check / update / remove ...          # lock-file managed
```

The `discopt` skill follows the Agent Skills spec, so knowhow installs it for
any supported agent (Claude Code, Codex, Cursor, opencode, ...). Commands
and subagents are Claude Code only. On Windows, clone with
`git config core.symlinks true` or the root links are plain files; installing
from the subpath (`jkitchin/discopt/python/discopt/skills`) works either way.

## Install with the discopt CLI

```bash
# Install into ~/.claude/ (affects every Claude Code project)
discopt install-skills

# Or install into the current project's .claude/
discopt install-skills --project-scope

# Symlink instead of copy (edits show up live; useful with pip install -e)
discopt install-skills --dev

# Overwrite existing files
discopt install-skills --force
```

A legacy wrapper `bash claude-skills/install.sh` is kept for backward
compatibility and simply forwards to `discopt install-skills --project-scope`.

## What ships

### Skill (`~/.claude/skills/discopt/`)

`discopt`: an overview skill covering how to build a model, solve it, read a
`SolveResult` (what `optimal`, `gap_certified` and the local statuses do and do
not claim) and load `.nl`/GAMS files. It loads when the task needs it.

### Slash commands (`~/.claude/commands/`)

| Command | What it does |
|---------|--------------|
| `/formulate`        | Natural-language problem → runnable discopt model |
| `/debug`            | Find out why a solve is slow, stuck or wrong, with the solver's debugger; also broken setups and models |
| `/diagnose`         | Interpret a `SolveResult` and recommend next steps |
| `/reformulate`      | Strengthen relaxations / exploit structure for a faster solve |
| `/explain-model`    | Generate a formal math write-up of a model |
| `/convert`          | Translate a model to/from Pyomo, GAMS, AMPL, JuMP (and file formats) |
| `/estimate`         | Fit model parameters to experimental data |
| `/benchmark-report` | Narrative performance report from benchmark JSON |

An agent can also look into a running solve without these files: `discopt mcp` is an MCP
server whose `debug_*` tools start, stop and inspect a solve (`pip install "discopt[mcp]"`,
see [`docs/mcp.md`](../docs/mcp.md) and [`docs/debugger.md`](../docs/debugger.md)).

(The `/adversary` command, for work on discopt itself, is in this repository's
`.claude/commands/` and not in the package bundle. The `/discopt-doe` skill and the
DoE expert agents are provided by the [discopt-doe](https://github.com/jkitchin/discopt-doe)
plugin: `discopt-doe-install-skill`.)

### Agents (`~/.claude/agents/`)

19 subagents: 17 domain experts covering modeling and the solver stack,
`amp-expert`, `benchmarking-expert`, `convex-relaxation-expert`,
`convexity-detection-expert`, `differentiability-expert`, `estimation-expert`, `heuristics-expert`,
`highs-expert`, `ipopt-expert`,
`llm-feature-expert`, `minlp-solver-expert`,
`modeling-expert`, `multiobjective-expert`, `ml-embedding-expert`,
`presolve-expert`, `robust-opt-expert`, `scip-expert`, the generalist
`discopt-expert`, and `minlp-strategy-expert`, which works on one hard problem.

`discopt-expert` knows the codebase as a whole: where things live, which engine
`Model.solve()` gives a model to, how a result traces back to code, and the rules in
`CLAUDE.md`. It routes a question to the specialist that owns it. For POUNCE's own
internals it points to the `pounce-expert` agent, which ships from
[pounce](https://github.com/jkitchin/pounce) (`uvx knowhow add jkitchin/pounce --subagent
pounce-expert`).

`minlp-strategy-expert` takes a model that a default solve leaves open, or a problem that has
only a statement and data. It finds the structure, asks the debugger where the gap comes from,
tries a reformulation, a start from simpler problems or an algorithm of its own, and writes a
report. Ask it to *explain*, and the report becomes a tutorial on the choices that it made. What it
learns goes into a [Crucible](https://github.com/jkitchin/crucible) knowledge base as general
methods: see [`docs/strategy.md`](../docs/strategy.md).

The source of truth for these files is `python/discopt/skills/commands/`,
`python/discopt/skills/agents/` and `python/discopt/skills/skills/`. Edit them there; downstream users
pick up updates on the next `pip install --upgrade discopt`.
