# When a model is hard

Most models end with a proof and need nothing from this page. It is for the others: the solve stops
at its time limit, finds no point, or says that there is no solution. Three tools help, and an agent
that uses them.

## A report

```bash
discopt report model.nl --time-limit 60 --out report.md
```

This solves the model with the {doc}`debugger <debugger>` listening, and writes down what one needs to
know afterwards:

| The solve | The report has |
|---|---|
| ended with a proof | the solution, and the constraints without room left, with their multipliers |
| did not end | the best point and the bound, what the debugger found in the way, how fast the bound still moves, the terms with the loosest relaxation, and where the time went |
| has no solution | constraints and bounds that contradict each other, and that do not once any one is left out |

The point is checked on the model as it was given. Add `--trace run.jsonl --page run.html` to keep
what the debugger saw, and `--json` for a program. A trace is enough for a report, also one of a Rust
program ({doc}`oximo`) or of a solve that was killed: `discopt report run.jsonl`.

A point from somewhere else, such as your own heuristic or another solver, goes in by
`--point point.json`, a file with a value for each variable by its name. It is checked, and the solve
starts from it. `--save-point best.json` writes the best point of a solve in that form, so that the
next one can go on from there. That can help more than a longer limit, as some steps of the solver
use the best point that they find at the time.

In Python it is `discopt.solve_report.report_on(model, time_limit=60)`.

### With explanations

```bash
discopt report model.nl --explain
```

adds what the words mean and why the solver did what it did: what a bound is and how it differs from
a point, why this method was chosen, what is behind each finding, how an irreducible set of
constraints was found and how to read it. The numbers are the same.

## The structure

```bash
discopt review model.nl
```

names what a special method could use, without a solve. For a pooling model:

```text
  [quadratic] every function is at most quadratic
  [two-sided-products] 2 variables (x0, x1) are only multiplied by 2 others (x2, x3)
  [linear-after-fixing] with 2 of 10 variables fixed the rest is linear: x0, x1
```

These are observations, and no option or bound follows from them. What was not looked at is said as
well. In Python it is `discopt.structure_review.review_structure(model)`.

## What is known on a structure

The repository of discopt has a knowledge base made with
[Crucible](https://github.com/jkitchin/crucible), in the folder `.crucible/`. Its articles on methods
have the tags of the review and the findings of the debugger, so each leads to what was seen to work
on it, and to what was not:

```bash
pip install crucible-llm
crucible search --tag two-sided-products
crucible search --tag no-incumbent
```

Outside of a checkout, `crucible clone https://github.com/jkitchin/discopt` gets it, and
`crucible search --all` looks there too. The articles are about kinds of problems. What was measured,
and on which models, is in sealed records that the articles cite.

## The agent

`discopt install-skills` puts `minlp-strategy-expert` among the agents of Claude Code. Give it a
model, or a problem in words with its data:

> Use minlp-strategy-expert on plant.nl. The default stops at 8 % after ten minutes.

It reads the model and the knowledge base, solves once by default and once with four times the time,
and asks the debugger where the gap comes from. Then it makes a few hypotheses, looks for the class
of problem in the literature, and tries the cheapest experiment first. What follows can be bounds, a
reformulation, a start from a simpler problem, a decomposition, or an algorithm of its own. Points are
checked on the original model, and bounds by a second program.

Say *explain* to get a tutorial: the clue that it found, the idea on a toy problem that runs in
seconds, the choices that it had and why it took one, the attempts that failed, and how to recognise
such a problem next time.

It writes each attempt into the Crucible as a record, and what holds in general into an article. So the
next session starts from there, and the knowledge can be read, corrected and shared as any other file
of the repository.

Two things to know:

- *Trying options is not what it is for.* The best of twelve configurations for each model solved 5 of
  60 that the default had left open, and the default with four times the time solved 8
  (`docs/dev/agent-config-headroom-2026-12-22.md`).
- *What it says is not a certificate.* A proof by discopt is one. A bound from an algorithm of the
  agent is as good as its argument, which the report has to give.
