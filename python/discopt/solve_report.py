"""A report on a solve: the solution, where it is stuck, or why there is none.

:func:`report_on` solves a model with the debugger listening and writes down what a person
needs to know afterwards:

* solved: the optimum, the proof, the decisions, and the constraints without room left;
* not finished: the best point and the bound, what the debugger found in the way, whether
  more time would help, and the terms whose relaxation is the loosest;
* infeasible: constraints and bounds that contradict each other, and that do not once any one
  of them is left out (:meth:`Model.compute_iis <discopt.Model.compute_iis>`).

Each number comes from a program and not from who writes the report: the point is checked on
the model as it was before the solve, the findings are those of :mod:`discopt.debug`, and what
was not looked at is said. Below it stands what :func:`~discopt.structure_review.review_structure`
sees in the model.

>>> import discopt.modeling as dm
>>> from discopt.solve_report import report_on
>>> m = dm.Model("plan")
>>> x = m.continuous("x", lb=0, ub=4)
>>> y = m.continuous("y", lb=0, ub=4)
>>> m.subject_to(x + y <= 5, name="hours")
>>> m.maximize(x + 2 * y)
>>> r = report_on(m, time_limit=10)
>>> r.verdict, r.facts["solution"]["active"][0]["row"]
('solved', 'hours')

:func:`report_on_trace` does the same for a solve that is over, such as one of a Rust program.

At a shell: ``discopt report model.nl --out report.md``, or ``discopt report run.jsonl``.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Optional

import numpy as np

if TYPE_CHECKING:
    from discopt.modeling.core import Model

#: What :attr:`SolveReport.verdict` can be.
VERDICTS = ("solved", "stuck", "infeasible", "unbounded", "failed")

#: Entries of a list that the text shows; the data has up to ``_KEEP``.
_SHOWN = 15
_KEEP = 2_000
#: A bound of this size stands for none.
_OPEN = 1e15


def _number(value: Any) -> str:
    return "none" if value is None else f"{value:.8g}"


def _cell(text: Any) -> str:
    """Text for a cell of a table."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def _short(text: Any, most: int = 90) -> str:
    s = " ".join(str(text).split())
    return s if len(s) <= most else s[: most - 3] + "..."


#: Findings that no method for a kind of model answers, and so no article has them as a tag.
_NO_METHOD = ("lp_uncertified", "time_outside_tree", "steered")


class PointError(ValueError):
    """A given point that has not a value for each variable of the model."""


@dataclass(frozen=True)
class SolveReport:
    """The result of :func:`report_on`: a verdict, a headline and the facts behind them."""

    name: str
    verdict: str
    headline: str
    facts: dict[str, Any]
    #: The best point: for each variable by name a number, or a list for an array.
    point: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        """The report as plain data, for JSON."""
        return {
            "name": self.name,
            "verdict": self.verdict,
            "headline": self.headline,
            **self.facts,
        }

    def markdown(self, explain: bool = False) -> str:
        """The report as a page of Markdown.

        ``explain`` adds what the words mean and why the solver did what it did, for someone
        who has not read about global optimization. The facts are the same.
        """
        f = {**self.facts, "explain": explain}
        out = [f"# {self.name}: {self.verdict}", "", self.headline, ""]
        s = f["solve"]
        out += ["| | |", "|---|---|"]
        for key, label in (
            ("status", "status"),
            ("objective", "best value"),
            ("bound", "proved bound"),
            ("gap", "gap"),
            ("nodes", "nodes"),
            ("seconds", "time, s"),
            ("route", "method"),
        ):
            value = s[key]
            if value is not None:
                text = _number(value) if isinstance(value, float) else value
                out.append(f"| {label} | {_cell(text)} |")
        out += [f"| point checked | {_cell(s['checked'])} |"]
        out += [""] + [f"- {_short(w, 400)}" for w in s["said"]] + [""] * bool(s["said"])
        if explain:
            out += _lesson_text(self.verdict, s)
        for part in (_iis_text, _stuck_text, _solution_text, _point_text, _structure_text):
            out += part(f)
        out += ["## How this was made", ""]
        out += [f"- {line}" for line in f["made"]]
        return "\n".join(out) + "\n"


def _table(head: list[str], rows: list[list[Any]], total: int) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows[:_SHOWN]]
    if total > _SHOWN:
        out.append(f"\n{total - _SHOWN} more are not shown.")
    return [*out, ""]


def _lesson_text(verdict: str, s: Mapping[str, Any]) -> list[str]:
    """How to read a result, with its own numbers."""
    from discopt import _explanations as words

    out = ["## How to read this", ""]
    better = "above" if s["sense"] == "maximize" else "below"
    out.append(
        "A solver of this kind answers two questions. *How good is the best point that was "
        "found?* Anyone can check that: put its values into the constraints. *How good could a "
        "point be at all?* That is the bound, and it takes a proof, as it speaks of points that "
        "nobody has looked at."
    )
    out.append("")
    if s["objective"] is not None and s["bound"] is not None:
        out.append(
            f"Here the point has {_number(s['objective'])}, and nothing lies {better} "
            f"{_number(s['bound'])}. "
            + (
                "The two are as close as the tolerance asks for, so the point is an optimum."
                if verdict == "solved"
                else "What is between them is open. The point may be the optimum already and the "
                "bound too careful, or a better point may be there. The gap alone does not say "
                "which."
            )
        )
    elif verdict == "infeasible":
        out.append(
            "Here the proof says that there is no point at all. It is not that none was found."
        )
    elif s["objective"] is not None:
        out.append("Here there is a point and no bound, so nobody knows how good the point is.")
    elif s["bound"] is not None:
        out.append("Here there is a bound and no point, so a solution may or may not exist.")
    return [*out, "", "## Why this method", "", words.of_method(s["route"]), ""]


def _iis_text(f: dict[str, Any]) -> list[str]:
    iis = f.get("iis")
    if iis is None:
        return []
    out = ["## Why there is no solution", ""]
    if "none" in iis:
        return [*out, f"No conflicting set was found: {iis['none']}", ""]
    out.append(
        f"These {len(iis['members'])} contradict each other. "
        + (
            "Without any one of them the rest has a solution, so a repair has to change at "
            "least one. Another set may be in conflict as well: run this again after the repair."
            if iis["irreducible"]
            else "Some of them may not be needed for that: a limit ended the search for a "
            "smaller set."
        )
    )
    if f["explain"]:
        out += [
            "",
            f"They were found by leaving things out. In {iis['solves']} solves, one part of the "
            "model after the other was taken away. What is still infeasible without a part does "
            "not need it, so the part stays out. Read the list as one argument: each line is true "
            "of every solution, and together they cannot be. Then ask which line is wrong about "
            "the real thing. It is often a bound or a unit.",
        ]
    out += ["", *(f"- {m['kind']}: {m['says']}" for m in iis["members"][:_SHOWN])]
    if len(iis["members"]) > _SHOWN:
        out.append(f"- and {len(iis['members']) - _SHOWN} more")
    return [*out, ""]


def _stuck_text(f: dict[str, Any]) -> list[str]:
    from discopt import _explanations as words

    stuck = f.get("stuck")
    if stuck is None:
        return []
    out = ["## Where it is stuck", ""]
    if "none" in stuck:
        return [*out, f"The debugger has nothing on this solve: {stuck['none']}", ""]
    for x in stuck["findings"]:
        out.append(f"- **{x['code']}** ({x['severity']}): {x['message']}")
        if f["explain"]:
            out.append(f"  {words.FINDINGS[x['code']]}")
        if x["next"]:
            out.append(f"  Look at: {', '.join(f'`{c}`' for c in x['next'])}")
    if not stuck["findings"]:
        out.append("The debugger names no cause.")
    out += ["", *stuck["pace"], ""]
    if stuck["terms"]:
        out += ["The loosest relaxations, over the nodes where they were among the worst:", ""]
        if f["explain"]:
            out += [
                "A relaxation stands in for a term. At the point of a node it says one value, and "
                "the term has another. The gap is the difference, and where it is large the bound "
                "of the node is too careful.",
                "",
            ]
        rows = [[f"`{_short(t['term'])}`", t["nodes"], _number(t["mean"])] for t in stuck["terms"]]
        out += _table(["term", "nodes", "mean gap"], rows, len(rows))
    if stuck["time"]:
        out += ["Where the time went:", ""]
        rows = [[t["part"], f"{t['seconds']:.2f}", t["calls"]] for t in stuck["time"]]
        out += _table(["part", "s", "calls"], rows, len(rows))
    return out


def _solution_text(f: dict[str, Any]) -> list[str]:
    sol = f.get("solution")
    if sol is None:
        return []
    out = ["## The solution" if f["solve"]["proved"] else "## The best point", ""]
    out.append(
        f"{sol['nonzero']} of {sol['variables']} variables are not 0, and {sol['at_bound']} are "
        f"at a bound. {len(sol['active'])} of {sol['inequalities']} inequalities hold with "
        f"equality; there are {sol['equations']} equations besides."
    )
    out.append("")
    if sol["active"]:
        out += ["Inequalities that hold with equality:", ""]
        duals = any(a["dual"] is not None for a in sol["active"])
        if f["explain"]:
            out.append(
                "These have no room left. The others could be a little stricter and nothing would "
                "change, so to get more, look here first."
                + (
                    " The multiplier is what the objective gains or loses, per unit, when the "
                    "constraint is given a little more room. It holds for small changes."
                    if duals
                    else ""
                )
            )
            out.append("")
        rows = [
            [a["row"], f"`{_short(a['says'])}`", *([_number(a["dual"])] if duals else [])]
            for a in sol["active"]
        ]
        out += _table(
            ["constraint", "says", *(["multiplier"] if duals else [])], rows, len(sol["active"])
        )
    shown = [v for v in sol["values"] if v["value"] != 0 and v["at"] != "fixed value"]
    if shown:
        out += ["Variables that are not 0:", ""]
        rows = [[v["name"], v["kind"], _number(v["value"]), v["at"] or ""] for v in shown]
        out += _table(["variable", "kind", "value", "at its"], rows, sol["free_nonzero"])
    return out


def _point_text(f: dict[str, Any]) -> list[str]:
    point = f.get("point")
    if point is None:
        return []
    rows = [[v["name"], _number(v["value"])] for v in point["values"]]
    return [
        "## The solution" if f["solve"]["proved"] else "## The best point",
        "",
        f"{point['nonzero']} of {point['variables']} variables are not 0:",
        "",
        *_table(["variable", "value"], rows, point["nonzero"]),
    ]


def _structure_text(f: dict[str, Any]) -> list[str]:
    from discopt import _explanations as words

    review = f.get("structure")
    if review is None:
        return []
    out = ["## What the model is made of", ""]
    if f["explain"]:
        out += [
            "Structure is what a special method can use and a general one may not see. These "
            "are candidates: each says what it allows, and not that it pays here.",
            "",
        ]
    for x in review["findings"]:
        use = f" *What it allows:* {words.STRUCTURES[x['tag']]}." if f["explain"] else ""
        out.append(f"- `{x['tag']}`: {x['says']}.{use}")
    if not review["findings"]:
        out.append("Nothing special seen.")
    out += [f"- not looked: {x['what']} ({x['why']})" for x in review["not_looked"]]
    if f["solve"]["verdict"] == "stuck":
        codes = [x["code"] for x in f["stuck"].get("findings", [])]
        found = [c.replace("_", "-") for c in codes if c not in _NO_METHOD]
        tags = [*found, *(x["tag"] for x in review["findings"])]
        out += [
            "",
            "Methods for such models, in a Crucible that has them (that of discopt does): "
            f"`crucible search --tag TAG`, with TAG one of {', '.join(tags) or 'lesson'}.",
        ]
    return [*out, ""]


def _flat(model: Model, x: Mapping[str, Any]) -> np.ndarray:
    """The point ``x``, by names, in the order of the columns of ``model``."""
    missing = [v.name for v in model._variables if v.name not in x]
    if missing:
        raise PointError(f"the point has no value for {', '.join(missing[:5])}")
    parts = []
    for v in model._variables:
        value = np.asarray(x[v.name], dtype=float).ravel()
        if value.size != v.size:
            raise PointError(f"the point has {value.size} values for {v.name}, which has {v.size}")
        parts.append(value)
    return np.concatenate(parts) if parts else np.zeros(0)


def _solution(model: Model, x: np.ndarray, result: Any) -> dict[str, Any]:
    """What stands out at the point ``x``."""
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.decomposition.graph.element import ElementGraph
    from discopt.modeling.core import VarType

    ev = make_evaluator(model)
    graph = ElementGraph.from_model(model, ev)
    lb, ub = (np.asarray(b, dtype=float) for b in ev.variable_bounds)
    near = 1e-6 * np.maximum(1.0, np.abs(x))
    at = np.where(np.abs(x - lb) <= near, "lower bound", "")
    at = np.where(np.abs(x - ub) <= near, "upper bound", at)
    at = np.where(ub - lb <= near, "fixed value", at)
    zero = ((lb == 0) & (at == "lower bound")) | ((ub == 0) & (at == "upper bound"))
    clean = np.where(zero | (np.abs(x) <= 1e-9), 0.0, x)
    kinds = [model._variables[int(p)].var_type for p in graph.col_var]
    # Decisions first, and the larger numbers before the smaller.
    order = sorted(range(x.size), key=lambda j: (kinds[j] == VarType.CONTINUOUS, -abs(clean[j])))
    values = [
        {
            "name": graph.col_label(j),
            "kind": {VarType.BINARY: "0/1", VarType.INTEGER: "integer"}.get(kinds[j], "continuous"),
            "value": float(clean[j]),
            "at": str(at[j]),
        }
        for j in order[:_KEEP]
    ]
    active: list[dict[str, Any]] = []
    inequalities = equations = 0
    if ev.n_constraints:
        row = np.asarray(ev.evaluate_constraints(x), dtype=float)
        r, c = (np.asarray(a) for a in ev.jacobian_structure())
        size = np.ones(row.size)
        np.maximum.at(size, r, np.abs(np.asarray(ev.evaluate_jacobian_values(x)) * x[c]))
        duals = getattr(result, "constraint_duals", None) or {}
        for start, stop, con in ev.constraint_row_map():
            if con.sense == "==":
                equations += stop - start
                continue
            inequalities += stop - start
            price = np.asarray(duals.get(con.name, ()), dtype=float).ravel()
            for i in range(start, stop):
                if abs(row[i]) <= 1e-6 * size[i]:
                    known = price.size == stop - start
                    active.append(
                        {
                            "row": graph.row_label(i),
                            "says": f"{con.body} {con.sense} {con.rhs:g}",
                            "dual": float(price[i - start]) if known else None,
                        }
                    )
    active.sort(key=lambda a: -abs(a["dual"] or 0.0))
    return {
        "variables": int(x.size),
        "nonzero": int(np.count_nonzero(clean)),
        "free_nonzero": int(np.count_nonzero(clean[at != "fixed value"])),
        "at_bound": int(np.count_nonzero(at != "")),
        "values": values,
        "active": active[:_KEEP],
        "inequalities": int(inequalities),
        "equations": int(equations),
    }


def _pace(progress: Mapping[str, Any], seconds: float, stands: Optional[float]) -> list[str]:
    """Whether more time would help, from the bound and the points of the last search.

    ``stands`` is the bound that the solve ended with. It can be from a step before the search.
    """
    out = []
    points = progress.get("points") or []
    if points:
        out.append(
            f"The best point came after {points[-1]['seconds']:.1f} s of {seconds:.1f} s"
            + (f", the last of {len(points)}." if len(points) > 1 else ".")
        )
    clock = np.array(progress["seconds"], dtype=float)
    bound = np.array([np.nan if b is None else b for b in progress["bound"]], dtype=float)
    best = progress["best"][-1] if progress["best"] else None
    known = np.flatnonzero(np.isfinite(bound))
    if not known.size:
        return [*out, "No bound was there at any time, so more of the same will not give one."]
    half = clock[known[0]] + (clock[-1] - clock[known[0]]) / 2
    early = known[clock[known] <= half][-1]
    moved = abs(bound[known[-1]] - bound[early])
    if best is None:
        return [*out, "There is no point yet, so the gap has no size."]
    left = abs(best - bound[known[-1]])
    if left <= 0:
        return out
    if stands is not None and abs(best - stands) < 0.99 * left:
        out.append(
            f"The bound {_number(stands)} is from a step before the search. The search was at "
            f"{_number(bound[known[-1]])} at the end, so until it gets past the other the bound "
            "stands still. Such a step may have used the best point of its time. If a better one "
            "came after it, solve again from that one with the same time limit: "
            "`discopt report --save-point best.json`, then `--point best.json`, or "
            "`initial_solution` in Python."
        )
        return out
    if moved <= 1e-3 * left:
        out.append(
            "In the second half of the time the bound stood still, so more time will not help: "
            "a tighter relaxation, a reformulation or another method has to."
        )
    else:
        out.append(
            f"In the second half of the time the bound closed {100 * moved / (left + moved):.0f} % "
            f"of what was open. At that pace the rest takes {left / moved:.1f} times as long as "
            "that half; a search tends to get slower."
        )
    return out


def _stuck(path: str, seconds: float, stands: Optional[float]) -> dict[str, Any]:
    """What the debugger knows about a solve that did not end with a proof."""
    from discopt import debug

    try:
        trace = debug.Trace(path)
    except (OSError, ValueError, RuntimeError) as exc:
        return {"none": str(exc)}
    out: dict[str, Any] = {"findings": trace.diagnose(), "pace": [], "terms": []}
    out["time"] = sorted(trace.viz("time")["parts"], key=lambda p: -p["seconds"])[:5]
    if trace.summary.get("search") is None:
        out["pace"] = ["It ended before any search."]
        return out
    out["pace"] = _pace(trace.viz("progress"), seconds, stands)
    terms = [t for t in trace.viz("terms")["terms"] if t["mean"] is not None]
    terms.sort(key=lambda t: -t["among_worst"] * t["mean"])
    out["terms"] = [
        {"term": t["term"], "nodes": t["among_worst"], "mean": t["mean"]} for t in terms[:8]
    ]
    return out


def _conflict(model: Model, time_limit: float) -> dict[str, Any]:
    """Constraints and bounds that contradict each other, in an infeasible model."""
    from discopt.modeling.core import VarType

    whole = any(v.var_type != VarType.CONTINUOUS for v in model._variables)
    try:
        try:
            iis = model.compute_iis(include_integrality=whole, total_time_limit=time_limit)
        except NotImplementedError:  # integrality can be left out of linear models only
            iis = model.compute_iis(total_time_limit=time_limit)
    except (ValueError, TimeoutError) as exc:
        return {"none": str(exc)}
    members = [{"kind": "constraint", "says": _said_by(c), "name": c.name} for c in iis.constraints]

    def element(v: Any, index: tuple) -> str:
        return f"{v.name}[{', '.join(map(str, index))}]" if index else str(v.name)

    for v, side, index in iis.bound_elements:
        bound = np.broadcast_to(np.asarray(v.lb if side == "lower" else v.ub), v.shape)[index]
        sign = ">=" if side == "lower" else "<="
        name = element(v, index)
        members.append({"kind": "bound", "says": f"{name} {sign} {float(bound):g}", "name": name})
    for v, index in iis.integrality_elements:
        name = element(v, index)
        members.append({"kind": "integrality", "says": f"{name} is whole", "name": name})
    return {
        "members": members,
        "irreducible": bool(iis.proven_irreducible and iis.complete),
        "solves": int(iis.n_solves),
    }


def _said_by(con: Any) -> str:
    text = f"`{_short(con.body, 160)} {con.sense} {con.rhs:g}`"
    return f"{con.name}: {text}" if con.name else text


def _headline(verdict: str, s: Mapping[str, Any]) -> str:
    best, bound = _number(s["objective"]), _number(s["bound"])
    most = "more" if s["sense"] == "maximize" else "less"
    if verdict == "solved":
        return f"The optimum is {best}. It is proved: no feasible point has {most} than {bound}."
    if verdict == "infeasible":
        return "The model has no solution. That is proved."
    if verdict == "unbounded":
        return "The objective has no end: there are feasible points as good as one likes."
    if verdict == "failed":
        return "The solve did not give an answer that can be used; see below."
    if s["objective"] is not None and s["bound"] is not None:
        return (
            f"Not finished. The best point has {best}, and no point has {most} than {bound}. "
            "The optimum is somewhere in between, both ends included."
        )
    if s["objective"] is not None:
        return f"Not finished. The best point has {best}, and nothing is proved about a better one."
    if s["bound"] is not None:
        return (
            f"Not finished. There is no feasible point yet. One would not have {most} than {bound}."
        )
    return (
        "Not finished. There is neither a feasible point nor a bound, nor a proof that none exists."
    )


def report_on(
    model: Model,
    *,
    time_limit: float = 60.0,
    options: Optional[Mapping[str, Any]] = None,
    point: Optional[Mapping[str, Any]] = None,
    trace: Optional[str | os.PathLike[str]] = None,
    page: Optional[str | os.PathLike[str]] = None,
    structure: bool = True,
    source: Optional[str] = None,
) -> SolveReport:
    """Solve *model* and report on it.

    Parameters
    ----------
    time_limit : float
        Seconds for the solve, and as many again for the conflict of an infeasible model. The
        looks at the structure take up to 10 s more.
    options : mapping, optional
        More arguments for :meth:`Model.solve <discopt.Model.solve>`.
    point : mapping of str to array, optional
        A point by the names of the variables, from any other method. It is checked as the
        solver's own is. If it is feasible the solve starts from it, and it is described where
        the solver has none that is better. It proves nothing: bounds come from the solver alone.
    trace, page : path, optional
        Where to keep the trace of the debugger and its page (``.html``).
    structure : bool
        Whether to look at the structure too.
    source : str, optional
        Where the model is from, for the last section.
    """
    import discopt
    from discopt import debug
    from discopt.modeling.core import ObjectiveSense
    from discopt.validation.feasibility import verify_point

    clean = model.clone()  # a solve may rewrite the model it is given
    given = None if point is None else _flat(clean, point)
    asked = dict(options or {})
    if point is not None and verify_point(clean, given):
        start = {
            v: np.asarray(point[v.name], dtype=float).reshape(v.shape) for v in model._variables
        }
        asked.setdefault("initial_solution", start)
    maximize = clean._objective is not None and clean._objective.sense == ObjectiveSense.MAXIMIZE
    begun = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        kept = os.fspath(trace) if trace is not None else os.path.join(folder, "solve.jsonl")
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            result = model.solve(
                time_limit=time_limit, debug=debug.record(kept, page=page), **asked
            )
        seconds = time.perf_counter() - begun
        solve: dict[str, Any] = {
            "status": result.status,
            "objective": None if result.objective is None else float(result.objective),
            "bound": None if result.bound is None else float(result.bound),
            "gap": None if result.gap is None else float(result.gap),
            "proved": bool(result.gap_certified),
            "sense": "maximize" if maximize else "minimize",
            "nodes": int(result.node_count),
            "seconds": round(seconds, 3),
            "route": getattr(result, "algorithm_route", None),
            "checked": "there is none",
            "said": list(
                dict.fromkeys(
                    str(w.message) for w in told if not str(w.message).startswith("debug: ")
                )
            ),
        }
        x = None
        sound = True
        if result.x is not None and result.objective is not None:
            x = _flat(clean, result.x)
            seen = verify_point(clean, x, with_objective=True)
            sound = bool(seen)
            solve["checked"] = (
                f"feasible, with the value {_number(seen.objective)}"
                if seen
                else f"NOT feasible: {seen.reason}"
            )
        facts: dict[str, Any] = {"solve": solve}
        if given is not None:
            x = _take(clean, given, x if sound else None, solve, verify_point)
        if result.status == "infeasible":
            verdict = "infeasible"
        elif result.status == "unbounded":
            verdict = "unbounded"
        elif result.status == "error" or not sound:
            verdict = "failed"
        elif result.status == "optimal" and solve["proved"]:
            verdict = "solved"
        else:
            verdict = "stuck"
        solve["verdict"] = verdict
        if verdict == "infeasible":
            facts["iis"] = _conflict(clean.clone(), time_limit)
        if verdict in ("stuck", "failed"):
            facts["stuck"] = _stuck(kept, seconds, solve["bound"])
    if x is not None and sound:
        facts["solution"] = _solution(clean, x, result)
    if structure:
        from discopt.structure_review import review_structure

        review = review_structure(clean)
        facts["structure"] = {k: review.to_dict()[k] for k in ("size", "findings", "not_looked")}
    made = [f"model: {source or clean.name}", f"discopt {discopt.__version__}"]
    made.append(f"time limit {time_limit:g} s on {os.cpu_count()} processors")
    if options:
        made.append("options: " + ", ".join(f"{k}={v}" for k, v in options.items()))
    if trace is not None:
        made.append(f"trace: `{kept}`; `discopt.debug.Trace` in Python looks at it again")
    if page is not None:
        made.append(f"page of the debugger: `{os.fspath(page)}`")
    facts["made"] = made
    best = None
    if x is not None and sound:
        ends = np.cumsum([v.size for v in clean._variables])[:-1]
        best = {
            v.name: part.reshape(v.shape).tolist()
            for v, part in zip(clean._variables, np.split(x, ends))
        }
    return SolveReport(clean.name, verdict, _headline(verdict, solve), facts, best)


def report_on_trace(path: str | os.PathLike[str]) -> SolveReport:
    """Report on a solve that is over, from the trace of the debugger.

    For a solve that :func:`report_on` did not start: one of ``discopt-solver MODEL --trace``,
    of a Rust program (``oximo`` or ``discopt_solver``, by ``debug::solve``), or one that was
    killed. A trace has the formulas and the best point of the model and no model to ask, so
    the point is not checked a second time, and there is no conflict for an infeasible one.
    """
    import discopt
    from discopt import debug

    kept = os.fspath(path)
    trace = debug.Trace(kept)
    with open(kept, encoding="utf-8") as file:
        first = json.loads(file.readline())
    end = trace.summary
    point = trace.run("print point").data or {}
    values = {k: v for k, v in (point.get("values") or {}).items()}
    status = end.get("status") or "interrupted"
    solve: dict[str, Any] = {
        "status": status,
        "objective": end["incumbent"],
        "bound": end["bound"],
        "gap": end["gap"],
        "proved": status == "optimal",
        "sense": first["form"]["sense"],
        "nodes": int(end["nodes"]),
        "seconds": round(float(end["elapsed"]), 3),
        "route": (end.get("search") or {}).get("method"),
        "checked": "by the program that solved the model, not here" if values else "there is none",
        "said": [],
    }
    verdict = {
        "optimal": "solved",
        "infeasible": "infeasible",
        "unbounded": "unbounded",
        "error": "failed",
    }.get(status, "stuck")
    solve["verdict"] = verdict
    facts: dict[str, Any] = {"solve": solve}
    if verdict == "infeasible":
        facts["iis"] = {
            "none": "a trace has no model to solve again. Ask the model: compute_iis is there "
            "in Python and in oximo."
        }
    if verdict in ("stuck", "failed"):
        facts["stuck"] = _stuck(kept, solve["seconds"], solve["bound"])
    if values:
        order = sorted(values, key=lambda k: -abs(values[k]))
        facts["point"] = {
            "variables": int(point["variables"]),
            "nonzero": int(point["not_zero"]),
            "values": [{"name": k, "value": float(values[k])} for k in order[:_KEEP]],
        }
    facts["made"] = [
        f"from the trace `{kept}` of {first.get('solver', 'the Rust solver')}",
        f"discopt {discopt.__version__}",
        *(f"{name} = {value}" for name, value in first.get("settings") or []),
    ]
    name = str(first.get("file") or os.path.basename(kept))
    return SolveReport(name, verdict, _headline(verdict, solve), facts, values or None)


def _take(
    model: Model,
    given: np.ndarray,
    own: Optional[np.ndarray],
    solve: dict[str, Any],
    verify_point: Any,
) -> Optional[np.ndarray]:
    """The better of the solver's point and the one given, which is checked first."""
    seen = verify_point(model, given, with_objective=True)
    if not seen or seen.objective is None:
        solve["said"].append(f"The given point is not feasible: {seen.reason}")
        return own
    value = float(seen.objective)
    solve["said"].append(
        f"The given point is feasible, with the value {_number(value)}. The solve started there."
    )
    if solve["status"] == "infeasible":
        raise RuntimeError(
            f"the given point is feasible, with the value {value!r}, and the solver says that the "
            "model has no solution: one of the two is wrong, or the constraints contradict each "
            "other by less than a point may miss them by. Check the point by hand, and report it "
            "as a bug if it holds."
        )
    sign = -1.0 if solve["sense"] == "maximize" else 1.0
    bound = solve["bound"]
    if bound is not None and sign * (value - bound) < -1e-6 * max(1.0, abs(bound)):
        raise RuntimeError(
            f"the given point has {value!r}, which is beyond the bound {bound!r} of the solver: "
            "one of the two is wrong. Check the point by hand and report it as a bug."
        )
    if own is not None and sign * (value - solve["objective"]) >= 0:
        solve["said"].append("The solver's own point is as good or better.")
        return own
    solve["objective"] = value
    solve["gap"] = None if bound is None else abs(value - bound) / max(abs(value), 1e-10)
    solve["checked"] = f"feasible, with the value {_number(value)}; it was given, not found"
    return given


__all__ = ["VERDICTS", "PointError", "SolveReport", "report_on", "report_on_trace"]
