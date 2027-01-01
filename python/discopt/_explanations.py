"""What the words of a report mean: the text of ``discopt report --explain``.

Written for someone who has a model and has not read about global optimization. Each table has
an entry for everything that can come up, which ``test_solve_report.py`` checks: the methods of
``algorithm_route``, the findings of the debugger, and the tags of the structure review.
"""

from __future__ import annotations

from typing import Optional

#: By the beginning of ``algorithm_route``, the longer ones first: why the method was chosen,
#: and what it does.
METHODS: tuple[tuple[str, str], ...] = (
    (
        "rust-lp",
        "All functions are linear and there are no integers. Such a model has a best point at a "
        "corner of the region that the constraints leave, and the simplex method walks along its "
        "edges to one that no edge improves. The prices of the constraints at that corner are "
        "the proof.",
    ),
    (
        "rust-linear",
        "All functions are linear, and some variables are whole numbers. Without that last "
        "condition the model is a linear program, whose optimum bounds the real one. Cuts make "
        "that bound better, and a tree splits a variable with a fraction, as `x <= 3` and "
        "`x >= 4`, until no part can hold a better point.",
    ),
    (
        "rust-convex: discopt-solver, one local solve",
        "The model was proved convex, and there are no integers. Then a point that no small "
        "step improves is the best of all, so one local solve is enough, and its multipliers "
        "prove the answer.",
    ),
    (
        "rust-convex",
        "But for the integers the model was proved convex. A tangent of a convex function is "
        "nowhere above it, so tangents turn the model into a linear one with integers that "
        "allows no less. A tree on the integers solves that one, and gets new tangents wherever "
        "its points break the real constraints.",
    ),
    (
        "rust-geometric",
        "The model is a geometric program: sums of products of powers of positive variables. It "
        "is not convex as written, but it is in the logarithms of the variables. So it is solved "
        "there, and one local solve is a proof.",
    ),
    (
        "rust-logic",
        "The model has declared logic, such as either-or, indicators or ordered sets. It is "
        "written as ordinary constraints with 0/1 variables first. What that leaves goes to the "
        "method for its kind.",
    ),
    (
        "lagrangian-convex",
        "The model is quadratic and not convex, but at the right prices of the constraints its "
        "Lagrange function is convex. The least value of that function is a bound, here one that "
        "the best point reaches. So no search was needed.",
    ),
    (
        "rust-spatial",
        "The model was not proved convex, so a local solver could stop at a point that is only "
        "the best of its surroundings. Spatial branch and bound replaces each nonlinear term by "
        "linear limits on both sides of it. The model that results is easy and allows too much, "
        "so its optimum is a bound. Splitting the range of a variable brings the limits closer "
        "to the term on each half, and the bound closer to the best point.",
    ),
    (
        "rust",
        "Only the Rust solver was asked, which picks its method by the kind of the model.",
    ),
    (
        "spatial-bb",
        "Spatial branch and bound, in the older version in Python. The default solver takes most "
        "models, so an option or a function that it does not have sent the solve here. This "
        "version is often slower.",
    ),
    (
        "nlp-bb",
        "Branch and bound in which each node is a nonlinear problem. It was asked for. Its bounds "
        "hold where the model is convex but for the integers.",
    ),
    (
        "amp",
        "Adaptive partitioning was asked for. It divides the ranges of multiplied variables into "
        "pieces with a 0/1 variable each, and refines the pieces around the last point.",
    ),
    (
        "mip-nlp",
        "A decomposition was asked for: a linear model with integers proposes the integers, a "
        "nonlinear one finds the rest for them, and its tangents improve the first.",
    ),
    (
        "highs",
        "The linear solver HiGHS was asked for, or the own one gave no answer. What it says is "
        "checked before it counts as a proof.",
    ),
    (
        "scip",
        "The solver SCIP was asked for. Its bound is what it says and is not checked here, so "
        "nothing counts as proved.",
    ),
    (
        "gurobi",
        "The solver Gurobi was asked for.",
    ),
)

_OTHER_METHOD = (
    "The name of the method is in the table above. `docs/dev/solve-routing.md` has the order in "
    "which methods are tried."
)

#: By the code of a finding of ``diagnose``: what is behind it, and what one can do.
FINDINGS: dict[str, str] = {
    "no_bound": "A search can only end with a proof when each open part has a bound. A term "
    "whose variables have no finite range has no limits, and then there is none. Most often a "
    "bound follows from the other constraints, or from the value of the best point: what is "
    "worse than that needs no look.",
    "bound_stalled": "Splitting goes on and the bound does not follow. Either the splits are on "
    "variables that do not matter for the gap, or the relaxation lacks something that no split "
    "gives, such as a constraint that only a product of two others shows. More time does not "
    "change that.",
    "no_incumbent": "The search has a bound and no point. Points come from local solves and from "
    "rounding, and equations with integers are hard for both. A start from a simpler model helps "
    "more than time does. If none turns up, look whether the model has a solution at all.",
    "same_variable": "Nearly all splits are of one variable. Good if its gap shrinks with that. "
    "If not, the variable has the largest share of a gap that comes from another one.",
    "same_term": "One term accounts for much of the gap. Its limits depend on the ranges of its "
    "variables alone. So give these tighter bounds, or write the term in another way. The same "
    "function can have a much better relaxation as one piece than as the sum of its parts.",
    "steered": "A person put points or splits into this search. It does not show what a plain "
    "solve does.",
    "open_variable": "The linear limits of a term are as good as the range of its variables is "
    "narrow. Without a range they are missing or weak. A valid bound is the cheapest help there "
    "is, and physics often has one.",
    "narrow_nodes": "The open parts are tiny and not closed. Often the best point lies there, "
    "and the gap is a matter of tolerance or of a flat or degenerate optimum, and not of a "
    "better point somewhere else.",
    "lp_uncertified": "The linear programs of some nodes gave no reliable answer, so their "
    "parents' bounds stay. Large numbers beside small ones do that: change the units so that the "
    "values are near 1.",
    "time_outside_tree": "The time went into the preparations and not into the search. That is "
    "work on the size of the model. So a smaller formulation helps more than a better bound.",
}

#: By the tag of a structure: what one can do with it.
STRUCTURES: dict[str, str] = {
    "convex": "a local optimum is the optimum",
    "nearly-convex": "all of the difficulty is in the few constraints that are named",
    "geometric": "take logarithms of the variables, and it is convex",
    "quadratic": "semidefinite relaxations and products of constraints apply",
    "separable": "put prices on the constraints, and each variable can be solved by itself",
    "two-sided-products": "hold one side and solve for the other, in turn; branch on one side only",
    "linear-after-fixing": "branch on these few variables, and the rest is a linear program",
    "linear-after-fixing-integers": "the choice of the integers is all there is to search",
    "independent-blocks": "solve each part by itself and add up",
    "few-linking-rows": "put prices on these rows, and the parts can be solved one by one",
    "few-linking-variables": "fix these variables, and the parts can be solved one by one",
    "identical-blocks": "solve one part for all of them, and search no exchanged copy twice",
    "chain": "go along it stage by stage with a table of the best cost so far",
    "low-width": "remove one variable after the other, with a table over its neighbours",
    "symmetric": "put equal variables into an order, so that each solution is searched once",
    "scale-invariant": "divide the scale out: one variable and its products go",
    "homogeneous-terms": "such a function is least at 0 or at the far ends, so search only these",
    "nonlinear-equations": "no equation of this kind is convex; ask which side of it matters",
    "one-sided-equations": "leave out the side that does not matter, and a convex model may remain",
    "few-degrees-of-freedom": "search only the free ones and compute the others",
    "pure-binary": "methods for 0/1 polynomials apply",
    "few-cases": "solve each case",
    "on-off": "the constraints can be made tight for the case that is switched on",
    "open-variables": "find a valid range before anything else",
}


def of_method(route: Optional[str]) -> str:
    """Why the method of ``algorithm_route`` was chosen and what it does."""
    name = (route or "").split("] ", 1)[-1] if (route or "").startswith("[") else (route or "")
    # The name in a trace is that of the search alone.
    name = {"linear": "rust-linear", "convex": "rust-convex", "spatial": "rust-spatial"}.get(
        name, name
    )
    for start, text in METHODS:
        if name.startswith(start):
            return text
    return _OTHER_METHOD
