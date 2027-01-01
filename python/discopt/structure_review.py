"""What a model is made of: structure that a special method could use.

:func:`review_structure` looks at a model without solving it and names what it finds by
tags: variables that only meet in linear rows (``separable``), stages in a row (``chain``),
a few variables that leave a linear model once they are fixed (``linear-after-fixing``), and
so on (:data:`TAGS`). The method articles in the Crucible of discopt (``.crucible/`` in its
repository) have the same tags, so ``crucible search --tag separable`` leads from a structure to
what was seen to work on it, and to what was not.

It is a tool for a person or an agent that looks for a method. Nothing here reaches the
solver: no bound, no cut and no option follows from it. A tag says what was seen in the
patterns of the derivatives, at a few points for the numerical ones, and is no proof.

What could not be looked at is listed in :attr:`StructureReview.not_looked`, with the
reason. A structure that is in neither list was looked for and not found.

>>> import discopt.modeling as dm
>>> from discopt.structure_review import review_structure
>>> m = dm.Model("budget")
>>> x = m.continuous("x", lb=0, ub=10, shape=(30,))
>>> m.maximize(dm.sum(x * dm.exp(-x)))
>>> m.subject_to(dm.sum(x) <= 12, name="budget")
>>> "separable" in review_structure(m).tags
True
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

if TYPE_CHECKING:
    from discopt.modeling.core import Model

#: Every tag that :func:`review_structure` can give, and what it says.
TAGS: dict[str, str] = {
    "convex": "proved convex (the relaxation, if there are integers)",
    "nearly-convex": "all but a few constraints are proved convex",
    "geometric": "convex in the logarithms of the variables",
    "quadratic": "every function is at most quadratic",
    "separable": "no two variables meet in a nonlinear term",
    "two-sided-products": "the multiplied variables split into two sides; holding one side "
    "makes the products linear",
    "linear-after-fixing": "fixing a few variables leaves a linear model",
    "linear-after-fixing-integers": "fixing the integers leaves a linear model",
    "independent-blocks": "the model falls into parts that share nothing",
    "few-linking-rows": "without a few rows the model falls into parts",
    "few-linking-variables": "with a few variables fixed the model falls into parts",
    "identical-blocks": "several of those parts look the same",
    "chain": "the variables can be put in a row in which few reach across any place",
    "low-width": "eliminating the variables one by one keeps every table small",
    "symmetric": "many variables look alike and may be exchangeable",
    "scale-invariant": "scaling some variables together scales every row",
    "homogeneous-terms": "scaling variables together scales every nonlinear function",
    "nonlinear-equations": "there are equations that are not linear",
    "one-sided-equations": "every nonlinear equation is convex on one of its two sides",
    "few-degrees-of-freedom": "the equations fix nearly all continuous variables",
    "pure-binary": "all variables are 0/1",
    "few-cases": "the integers have few combinations",
    "on-off": "0/1 variables switch continuous ones on and off",
    "open-variables": "variables in nonlinear terms have no finite range",
}

#: Columns and rows together up to which the steps that are not near-linear are taken.
_DENSE_LIMIT = 1_500
_ELIMINATION_LIMIT = 20_000
#: A table of more variables than this is not small for any elimination.
_WIDTH_LIMIT = 12


@dataclass(frozen=True)
class Finding:
    """One structure: its tag, what was seen, and the numbers behind it."""

    tag: str
    says: str
    numbers: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StructureReview:
    """The result of :func:`review_structure`."""

    name: str
    size: dict[str, int]
    findings: tuple[Finding, ...]
    #: ``(what, why)`` for each look that was not taken or did not end.
    not_looked: tuple[tuple[str, str], ...]

    @property
    def tags(self) -> tuple[str, ...]:
        """The tags of the findings, in order."""
        return tuple(f.tag for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        """The review as plain data, for JSON."""
        return {
            "name": self.name,
            "size": dict(self.size),
            "findings": [
                {"tag": f.tag, "says": f.says, "numbers": dict(f.numbers)} for f in self.findings
            ],
            "not_looked": [{"what": w, "why": y} for w, y in self.not_looked],
        }

    def summary(self) -> str:
        """The review as text."""
        s = self.size
        lines = [
            f"{self.name}: {s['variables']} variables ({s['binaries']} 0/1, "
            f"{s['integers']} other integers), {s['rows']} rows ({s['equations']} equations, "
            f"{s['nonlinear_rows']} nonlinear), {s['nonlinear_variables']} variables in "
            "nonlinear terms"
        ]
        lines += [f"  [{f.tag}] {f.says}" for f in self.findings] or ["  no structure found"]
        lines += [f"  not looked: {what} ({why})" for what, why in self.not_looked]
        return "\n".join(lines)


class _View:
    """A model as scalar rows and columns with the patterns of its derivatives."""

    def __init__(self, model: Model) -> None:
        from discopt._tape_nlp_evaluator import make_evaluator
        from discopt.decomposition.graph.element import ElementGraph
        from discopt.modeling.core import VarType

        model.validate()
        self.ev = make_evaluator(model)
        graph = ElementGraph.from_model(model, self.ev)
        self.graph = graph
        self.n, self.m = graph.num_cols, int(self.ev.n_constraints)
        self.cliques = [c for c in graph.row_cliques if c.size]
        self.lb, self.ub = (np.asarray(b, dtype=float) for b in self.ev.variable_bounds)
        kinds = [model._variables[int(p)].var_type for p in graph.col_var]
        self.binary = np.array([k == VarType.BINARY for k in kinds], dtype=bool)
        whole = np.array([k == VarType.INTEGER for k in kinds], dtype=bool)
        # A file may declare a 0/1 variable as an integer between 0 and 1.
        self.binary |= whole & (self.lb >= 0) & (self.ub <= 1)
        self.integer = self.binary | whole
        self.sense = np.empty(self.m, dtype=object)
        for start, stop, con in self.ev.constraint_row_map():
            self.sense[start:stop] = con.sense
        self.jr, self.jc = (np.asarray(a) for a in self.ev.jacobian_structure())
        hr, hc = (np.asarray(a) for a in self.ev.hessian_structure())
        self.hr, self.hc = hr, hc
        self.points = self._points()
        self.jac = [np.asarray(self.ev.evaluate_jacobian_values(x)) for x in self.points]
        self.linear_row = np.ones(self.m, dtype=bool)
        if self.jr.size and self.jac:
            first = self.jac[0]
            moved = np.zeros(first.size, dtype=bool)
            for other in self.jac[1:]:
                scale = 1e-11 * np.maximum(1.0, np.abs(first))
                moved |= ~(np.abs(other - first) <= scale)  # a NaN counts as moved
            self.linear_row[self.jr[moved]] = False
        gradients = [np.asarray(self.ev.evaluate_gradient(x)) for x in self.points]
        self.objective_bent = any(
            not np.allclose(g, gradients[0], rtol=1e-11, atol=1e-11) for g in gradients[1:]
        )
        weights = np.linspace(0.7, 1.9, max(self.m, 1))[: self.m]
        hess = [np.asarray(self.ev.evaluate_hessian_values(x, 1.0, weights)) for x in self.points]
        self.quadratic = all(np.allclose(h, hess[0], rtol=1e-9, atol=1e-11) for h in hess[1:])
        self.nonlinear = np.zeros(self.n, dtype=bool)
        self.nonlinear[hr] = True
        self.nonlinear[hc] = True
        pairs = hr != hc
        self.pairs = np.stack([hr[pairs], hc[pairs]], axis=1).astype(np.int64)
        self.curved = np.zeros(self.n, dtype=bool)
        self.curved[hr[~pairs]] = True

    def _points(self) -> list[np.ndarray]:
        """Points inside the bounds where the functions are likely to be defined."""
        rng = np.random.default_rng(0)
        lo = np.where(np.isfinite(self.lb) & (np.abs(self.lb) < 1e15), self.lb, -np.inf)
        hi = np.where(np.isfinite(self.ub) & (np.abs(self.ub) < 1e15), self.ub, np.inf)
        out = []
        for _ in range(6):
            x = rng.uniform(0.5, 1.5, self.n)
            both = np.isfinite(lo) & np.isfinite(hi)
            x[both] = lo[both] + rng.uniform(0.2, 0.8, self.n)[both] * (hi[both] - lo[both])
            only = np.isfinite(lo) & ~both
            x[only] = lo[only] + x[only]
            only = np.isfinite(hi) & ~both
            x[only] = hi[only] - x[only]
            out.append(x)
        return out

    def label(self, j: int) -> str:
        return self.graph.col_label(int(j))

    def row_label(self, i: int) -> str:
        return self.graph.row_label(int(i))

    def named(self, cols, most: int = 6) -> list[str]:
        return [self.label(j) for j in list(cols)[:most]]


def _components(n: int, cliques: list[np.ndarray], pairs: np.ndarray) -> np.ndarray:
    """A component number for each of ``n`` columns that ``cliques`` and ``pairs`` join."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a = [np.full(c.size - 1, c[0]) for c in cliques if c.size > 1]
    b = [c[1:] for c in cliques if c.size > 1]
    if pairs.size:
        a.append(pairs[:, 0])
        b.append(pairs[:, 1])
    if not a:
        return np.arange(n)
    i, j = np.concatenate(a), np.concatenate(b)
    joined = coo_matrix((np.ones(i.size, dtype=np.int8), (i, j)), shape=(n, n))
    return np.asarray(connected_components(joined, directed=False)[1])


def _curvature(model: Model, v: _View, time_limit: float):
    report = model.convexity(time_limit=time_limit)
    if report.is_convex is None:
        raise _NotLooked(f"no verdict within {time_limit:g} s")
    if report.is_convex:
        yield Finding("convex", "proved convex" + (", but for integers" * bool(v.integer.any())))
        return
    bad = [name or f"c{i}" for i, (name, ok) in enumerate(report.constraints) if not ok]
    few = min(max(5, len(report.constraints) // 20), len(report.constraints) // 3)
    if report.objective_convex and 0 < len(bad) <= few:
        names = [str(b) for b in bad[:6]]
        yield Finding(
            "nearly-convex",
            f"{len(bad)} of {len(report.constraints)} constraints are not proved convex: "
            + ", ".join(names),
            {"not_proved": len(bad), "constraints": len(report.constraints)},
        )
    from discopt.gp import is_log_convex

    if is_log_convex(model):
        yield Finding("geometric", "convex in the logarithms of the variables")


def _one_sided(model: Model, v: _View, time_limit: float):
    """Nonlinear equations that look convex or concave at the sampled points."""
    rows = np.flatnonzero((v.sense == "==") & ~v.linear_row)
    if not rows.size:
        return
    if rows.size > 400:
        raise _NotLooked(f"{rows.size} nonlinear equations, more than 400")
    straight = 0
    for i in rows:
        weight = np.zeros(v.m)
        weight[i] = 1.0
        low = high = 0.0
        for x in v.points:
            h = np.asarray(v.ev.evaluate_hessian_values(x, 0.0, weight))
            if not np.isfinite(h).all():
                raise _NotLooked("a function is not defined at the sample points")
            at = np.flatnonzero(h)
            if not at.size:
                continue
            cols, place = np.unique(np.concatenate([v.hr[at], v.hc[at]]), return_inverse=True)
            if cols.size > 200:
                raise _NotLooked("a nonlinear equation reads more than 200 variables")
            dense = np.zeros((cols.size, cols.size))
            r, c = place[: at.size], place[at.size :]
            dense[r, c] = dense[c, r] = h[at]
            value = np.linalg.eigvalsh(dense)
            value = value / np.abs(value).max()
            low, high = min(low, value[0]), max(high, value[-1])
        straight += low >= -1e-7 or high <= 1e-7
    if straight == rows.size:
        yield Finding(
            "one-sided-equations",
            f"each of the {rows.size} nonlinear equations is convex or concave at "
            f"{len(v.points)} sampled points, so it is convex as one of its two inequalities; "
            "the model may be convex where it matters",
            {"rows": int(rows.size)},
        )


def _kinds(model: Model, v: _View, time_limit: float):
    if v.nonlinear.any() and v.quadratic:
        yield Finding("quadratic", "every function is at most quadratic")
    if v.binary.all() and v.n:
        yield Finding("pure-binary", "all variables are 0/1")
    elif v.integer.any():
        span = v.ub[v.integer] - v.lb[v.integer] + 1
        bits = float(np.sum(np.log2(np.maximum(span, 1)))) if np.isfinite(span).all() else np.inf
        if bits <= 12:
            yield Finding(
                "few-cases",
                f"the {int(v.integer.sum())} integers have at most {round(2**bits)} combinations",
                {"combinations": round(2**bits)},
            )
    curved_eq = (v.sense == "==") & ~v.linear_row
    if curved_eq.any():
        yield Finding(
            "nonlinear-equations",
            f"{int(curved_eq.sum())} equations are not linear, e.g. "
            + ", ".join(v.row_label(i) for i in np.flatnonzero(curved_eq)[:3]),
            {"rows": int(curved_eq.sum())},
        )
    free = int((~v.integer & (v.lb < v.ub)).sum())
    equations = int((v.sense == "==").sum())
    if 0 < free and equations and free - equations <= max(5, free // 20):
        yield Finding(
            "few-degrees-of-freedom",
            f"{free} continuous variables and {equations} equations: "
            f"about {max(free - equations, 0)} are free",
            {"continuous": free, "equations": equations},
        )
    far = v.nonlinear & ((v.lb <= -1e15) | (v.ub >= 1e15))
    if far.any():
        yield Finding(
            "open-variables",
            f"{int(far.sum())} of {int(v.nonlinear.sum())} variables in nonlinear terms have "
            "an open side: " + ", ".join(v.named(np.flatnonzero(far))),
            {"variables": int(far.sum())},
        )
    switched = set()
    for c in v.cliques:
        if c.size == 2 and v.binary[c].sum() == 1 and not v.integer[c].all():
            switched.add(int(c[~v.binary[c]][0]))
    if switched:
        yield Finding(
            "on-off",
            f"{len(switched)} continuous variables stand in a row with one 0/1 variable alone: "
            + ", ".join(v.named(sorted(switched))),
            {"variables": len(switched)},
        )


def _products(model: Model, v: _View, time_limit: float):
    """How the nonlinear terms hang together."""
    used = np.flatnonzero(v.nonlinear)
    if not used.size:
        return
    near: dict[int, set[int]] = {int(j): set() for j in used}
    for a, b in v.pairs:
        near[int(a)].add(int(b))
        near[int(b)].add(int(a))
    meeting = [j for j in near if near[j]]
    if not meeting:
        yield Finding(
            "separable",
            f"each nonlinear term reads one variable ({used.size} variables)",
            {"variables": int(used.size)},
        )
        return
    # Two sides: a two-colouring of the graph of the products, if no variable is curved alone.
    if not v.curved.any():
        side: dict[int, int] = {}
        two = True
        for s in meeting:
            if s in side:
                continue
            side[s] = 0
            stack = [s]
            while stack and two:
                j = stack.pop()
                for k in near[j]:
                    if k not in side:
                        side[k] = 1 - side[j]
                        stack.append(k)
                    elif side[k] == side[j]:
                        two = False
        if two:
            left = [j for j, s in side.items() if s == 0]
            right = [j for j, s in side.items() if s == 1]
            yield Finding(
                "two-sided-products",
                f"{len(left)} variables ({', '.join(v.named(left, 3))}) are only multiplied "
                f"by {len(right)} others ({', '.join(v.named(right, 3))})",
                {"sides": [len(left), len(right)]},
            )
    if v.integer.any():
        rest = ~v.integer
        open_pairs = (rest[v.pairs[:, 0]] & rest[v.pairs[:, 1]]).any() if v.pairs.size else False
        if not open_pairs and not (v.curved & rest).any():
            yield Finding(
                "linear-after-fixing-integers",
                f"every nonlinear term reads at most one continuous variable, and that "
                f"linearly, next to integers ({int(v.integer.sum())} integers)",
                {"integers": int(v.integer.sum())},
            )
    # A cover: curved variables, then greedily the one that is in most products.
    cover = {int(j) for j in np.flatnonzero(v.curved)}
    left_over = {j: near[j] - cover for j in near if j not in cover}
    import heapq

    heap = [(-len(ns), j) for j, ns in left_over.items() if ns]
    heapq.heapify(heap)
    while heap:
        d, j = heapq.heappop(heap)
        if j in cover or not left_over[j]:
            continue
        if -d != len(left_over[j]):
            heapq.heappush(heap, (-len(left_over[j]), j))
            continue
        cover.add(j)
        for k in left_over[j]:
            left_over[k].discard(j)
        left_over[j] = set()
    share = len(cover) / v.n
    if share <= 0.35:
        fixed = np.zeros(v.n, dtype=bool)
        fixed[list(cover)] = True
        inner = [c[~fixed[c]] for c in v.cliques]
        comp = _components(v.n, inner, np.zeros((0, 2), dtype=np.int64))
        parts = np.unique([comp[c[0]] for c in inner if c.size]).size
        yield Finding(
            "linear-after-fixing",
            f"with {len(cover)} of {v.n} variables fixed the rest is linear"
            + (f" and falls into {parts} parts" if parts > 1 else "")
            + f": {', '.join(v.named(sorted(cover)))}",
            {"fixed": len(cover), "variables": v.n, "parts": int(parts)},
        )


def _blocks(model: Model, v: _View, time_limit: float):
    """Parts that few rows or variables hold together."""

    def parts(keep: list[np.ndarray], fixed: np.ndarray | None = None):
        pairs = v.pairs
        if fixed is not None:
            keep = [c[~fixed[c]] for c in keep]
            pairs = pairs[~fixed[pairs[:, 0]] & ~fixed[pairs[:, 1]]] if pairs.size else pairs
        comp = _components(v.n, keep, pairs)
        alive = np.ones(v.n, dtype=bool) if fixed is None else ~fixed
        return comp, np.bincount(comp[alive], minlength=int(comp.max()) + 1)

    def good(sizes: np.ndarray) -> bool:
        sizes = sizes[sizes > 0]
        return sizes.size >= 2 and sizes.max() <= max(1, 0.5 * sizes.sum())

    if v.n < 4 or not (v.cliques or v.pairs.size):
        return
    comp, sizes = parts(v.cliques)
    if (sizes > 1).sum() >= 2:
        yield Finding(
            "independent-blocks",
            f"{int((sizes > 1).sum())} parts share no row and no term, the largest with "
            f"{int(sizes.max())} variables",
            {"parts": int((sizes > 1).sum())},
        )
        return
    length = np.array([c.size for c in v.cliques])
    found = None
    for cut in sorted(set(length.tolist()), reverse=True)[:12]:
        linking = length >= cut
        if linking.sum() > max(5, 0.2 * length.size):
            break
        keep = [c for c, out in zip(v.cliques, linking) if not out]
        comp, sizes = parts(keep)
        if good(sizes):
            found = (int(linking.sum()), comp, sizes, keep)
            break
    if found:
        k, comp, sizes, keep = found
        big = sizes[sizes > 0]
        yield Finding(
            "few-linking-rows",
            f"without the {k} longest of {length.size} rows there are {big.size} parts with "
            f"at most {int(big.max())} variables",
            {"rows": k, "parts": int(big.size), "largest": int(big.max())},
        )
        yield from _alike_parts(v, comp, time.monotonic() + time_limit)
        return
    degree = np.zeros(v.n, dtype=np.int64)
    for c in v.cliques:
        degree[c] += 1
    order = np.argsort(-degree, kind="stable")
    for k in (1, 2, 3, 5, 8, 12, 20):
        if k > 0.1 * v.n:
            break
        fixed = np.zeros(v.n, dtype=bool)
        fixed[order[:k]] = True
        comp, sizes = parts(v.cliques, fixed)
        if good(sizes) and (sizes > 1).sum() >= 2:
            yield Finding(
                "few-linking-variables",
                f"with {k} variables fixed ({', '.join(v.named(order[:k], 4))}) there are "
                f"{int((sizes > 1).sum())} parts with at most {int(sizes.max())} variables",
                {"variables": k, "parts": int((sizes > 1).sum()), "largest": int(sizes.max())},
            )
            return


def _alike_parts(v: _View, comp: np.ndarray, deadline: float):
    colour = _colours(v, deadline)
    groups: dict[tuple, int] = {}
    order = np.argsort(comp, kind="stable")
    for part in np.split(order, np.flatnonzero(np.diff(comp[order])) + 1):
        if part.size > 1:
            key = tuple(sorted(colour[part].tolist()))
            groups[key] = groups.get(key, 0) + 1
    most = max(groups.values(), default=0)
    if most >= 2:
        yield Finding(
            "identical-blocks",
            f"{most} of the {sum(groups.values())} parts with more than one variable look the same",
            {"alike": most, "kinds": len(groups)},
        )


def _mix(a: np.ndarray) -> np.ndarray:
    """A 64-bit hash of each number (splitmix64)."""
    z = a.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _bits(a: np.ndarray) -> np.ndarray:
    """Numbers that agree to nine digits as the same 64 bits."""
    a = np.asarray(a, dtype=np.float64)
    with np.errstate(all="ignore"):
        size = np.where(a == 0, 1.0, 10.0 ** (8 - np.floor(np.log10(np.abs(a)))))
        r = np.where(np.isfinite(a), np.round(a * size) / size, a)
    r = np.where(np.isnan(r), 1.2345e300, r) + 0.0
    return r.view(np.uint64)


def _colours(v: _View, deadline: float) -> np.ndarray:
    """A colour per column. Columns that some symmetry of the model exchanges have the same.

    Colour refinement on rows and columns. The labels are derivatives at points where all
    variables are equal, as every exchange of variables leaves these points where they are.
    The reverse does not hold: columns of one colour may still not be exchangeable.
    """
    labels = []
    for value in (0.7, 1.3):
        x = np.full(v.n, value)
        labels.append(
            (
                _bits(np.asarray(v.ev.evaluate_gradient(x))),
                _bits(np.asarray(v.ev.evaluate_constraints(x))) if v.m else np.zeros(0, np.uint64),
                _bits(np.asarray(v.ev.evaluate_jacobian_values(x))),
                _bits(np.asarray(v.ev.evaluate_hessian_values(x, 1.0, np.ones(v.m)))),
            )
        )
    with np.errstate(over="ignore"):
        col = _mix(_bits(v.lb) + _mix(_bits(v.ub)) + v.integer.astype(np.uint64))
        row = _mix(np.array([ord(str(s)[0]) for s in v.sense], dtype=np.uint64))
        edge, pair = np.zeros(v.jr.size, np.uint64), np.zeros(v.hr.size, np.uint64)
        for grad, val, jac, hess in labels:
            col, row = _mix(col + grad), _mix(row + val)
            edge, pair = _mix(edge + jac), _mix(pair + hess)
        classes = 0
        # Each round carries a difference one row further, so a long chain takes many.
        for _ in range(v.n + v.m + 1):
            if time.monotonic() > deadline:
                raise _NotLooked("the time was up")
            new_row, new_col = row.copy(), col.copy()
            np.add.at(new_row, v.jr, _mix(edge ^ col[v.jc]))
            np.add.at(new_col, v.jc, _mix(edge ^ row[v.jr]))
            np.add.at(new_col, v.hr, _mix(pair ^ (col[v.hc] * np.uint64(3))))
            off = v.hr != v.hc
            np.add.at(new_col, v.hc[off], _mix(pair[off] ^ (col[v.hr[off]] * np.uint64(3))))
            row, col = _mix(new_row), _mix(new_col)
            now = np.unique(col).size + np.unique(row).size
            if now == classes:
                break
            classes = now
    return np.unique(col, return_inverse=True)[1]


def _symmetry(model: Model, v: _View, time_limit: float):
    if v.n < 2:
        return
    colour = _colours(v, time.monotonic() + time_limit)
    count = np.bincount(colour)
    alike = int(count[count > 1].sum())
    if alike >= 0.3 * v.n:
        top = np.argsort(-count)[:3]
        yield Finding(
            "symmetric",
            f"{alike} of {v.n} variables look like another one; the largest groups: "
            + "; ".join(
                f"{int(count[c])} ({', '.join(v.named(np.flatnonzero(colour == c), 3))})"
                for c in top
                if count[c] > 1
            ),
            {"alike": alike, "groups": int((count > 1).sum())},
        )


def _width(model: Model, v: _View, time_limit: float):
    """Chains and small widths, without the few rows that read everything."""
    if v.n < 8 or not (v.cliques or v.pairs.size):
        return
    if v.n + len(v.cliques) > _ELIMINATION_LIMIT:
        raise _NotLooked(f"more than {_ELIMINATION_LIMIT} rows and columns")
    length = np.array([c.size for c in v.cliques])
    long_rows = length > max(20, 0.2 * v.n)
    degree = np.zeros(v.n, dtype=np.int64)
    for c in v.cliques:
        degree[c] += 1
    hubs = degree > max(20, 0.2 * len(v.cliques))
    if long_rows.sum() > 3 or hubs.sum() > 3:
        return
    sets = [c[~hubs[c]] for c, out in zip(v.cliques, long_rows) if not out]
    sets += [p[~hubs[p]] for p in v.pairs]
    sets = [s for s in sets if s.size > 1]
    if not sets:
        return
    aside = {"rows_over_all": int(long_rows.sum()), "variables_over_all": int(hubs.sum())}
    without = ""
    if hubs.any() or long_rows.any():
        over = [f"{k} {w} over all" for k, w in zip(aside.values(), ("rows", "variables")) if k]
        without = f" (without {' and '.join(over)})"
    across = _reach(v.n, sets)
    if across <= 8 and v.n >= 5 * across:
        yield Finding(
            "chain",
            f"in one order of the variables at most {across} of them reach across any place"
            + without,
            {"across": across, **aside},
        )
    width = _elimination_width(v.n, sets, time.monotonic() + time_limit)
    if width is not None and v.n >= 3 * max(width, 1):
        yield Finding(
            "low-width",
            f"eliminating the variables one by one meets at most {width} others at a time"
            + without,
            {"width": width, **aside},
        )


def _reach(n: int, sets: list[np.ndarray]) -> int:
    """How many variables have a partner on the other side of a place, at the worst place of
    the best order tried: an upper bound on the pathwidth."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    k = len(sets)
    r = np.concatenate([np.full(s.size, i) for i, s in enumerate(sets)])
    c = np.concatenate(sets)
    a = coo_matrix((np.ones(r.size, dtype=np.int32), (r, c)), shape=(k, n)).tocsr()
    best = n
    for graph, first in (((a.T @ a).tocsr(), 0), (_both_ways(a), k)):
        order = reverse_cuthill_mckee(graph, symmetric_mode=True)
        place = np.empty(order.size, dtype=np.int64)
        place[order] = np.arange(order.size)
        spot = np.argsort(np.argsort(place[first : first + n]))
        for where in (spot, n - 1 - spot):
            last = where.copy()
            ends = np.zeros(k, dtype=np.int64)
            np.maximum.at(ends, r, where[c])
            np.maximum.at(last, c, ends[r])
            change = np.zeros(n + 1, dtype=np.int64)
            np.add.at(change, where, 1)
            np.add.at(change, last, -1)
            best = min(best, int(np.cumsum(change).max()))
    return best


def _both_ways(a):
    """The graph whose vertices are the rows and then the columns of *a*."""
    from scipy.sparse import bmat

    return bmat([[None, a], [a.T, None]], format="csr")


def _elimination_width(n: int, sets, deadline: float) -> int | None:
    """An upper bound on the treewidth by least degree first, or ``None`` above the limit."""
    import heapq

    near: list[set[int]] = [set() for _ in range(n)]
    for s in sets:
        if len(s) > _WIDTH_LIMIT + 1:
            return None
        members = [int(j) for j in s]
        for j in members:
            near[j].update(members)
    for j in range(n):
        near[j].discard(j)
    heap = [(len(near[j]), j) for j in range(n)]
    heapq.heapify(heap)
    done = [False] * n
    width = 0
    while heap:
        d, j = heapq.heappop(heap)
        if done[j] or d != len(near[j]):
            continue
        if d > _WIDTH_LIMIT:
            return None
        if time.monotonic() > deadline:
            raise _NotLooked("the time was up")
        width = max(width, d)
        done[j] = True
        for a in near[j]:
            near[a] |= near[j]
            near[a].discard(a)
            near[a].discard(j)
            heapq.heappush(heap, (len(near[a]), a))
    return width


def _scaling(model: Model, v: _View, time_limit: float):
    """Degrees ``d`` with ``g_i(t^d x) = t^k_i g_i(x)`` in every row and the objective.

    By Euler's identity these are the null vectors of the rows
    ``sum_j d_j x_j dg_i/dx_j = k_i g_i``, taken at enough points. Ends of variables are left
    out: they become rows in the scale when it is divided out. Where the whole model has no
    such scale, the nonlinear functions alone may have one.
    """
    if v.n + v.m > _DENSE_LIMIT:
        raise _NotLooked(f"more than {_DENSE_LIMIT} rows and columns")
    if not v.nonlinear.any():
        return
    bent = np.append(~v.linear_row, v.objective_bent)
    for rows, tag in ((np.ones(v.m + 1, dtype=bool), "scale-invariant"), (bent, "")):
        if tag == "" and (v.quadratic or not bent.any()):
            return  # products scale, which says nothing new
        degrees = _degrees(v, rows)
        moved = np.zeros(v.n, dtype=bool)
        if degrees.size:
            moved = np.abs(degrees).max(axis=0) > 1e-7
        if not (moved & v.nonlinear).any():
            continue
        ways = int(np.linalg.matrix_rank(degrees[:, moved], tol=1e-7))
        names = ", ".join(v.named(np.flatnonzero(moved & v.nonlinear)))
        if tag:
            yield Finding(
                tag,
                f"{int(moved.sum())} of {v.n} variables can be scaled together so that every "
                f"row is only multiplied ({ways} independent ways), but for the ends of the "
                f"variables: {names}",
                {"variables": int(moved.sum()), "ways": ways},
            )
        else:
            yield Finding(
                "homogeneous-terms",
                f"the nonlinear functions are only multiplied when {int(moved.sum())} variables "
                f"are scaled ({ways} independent ways): {names}",
                {"variables": int(moved.sum()), "ways": ways},
            )
        return


def _degrees(v: _View, rows: np.ndarray) -> np.ndarray:
    """A basis of the degrees of the variables, one per line, for the functions in *rows*."""
    rng = np.random.default_rng(1)
    keep = np.flatnonzero(rows)
    reads = np.zeros(v.n, dtype=bool)
    unknowns = v.n + keep.size
    blocks = []
    for _ in range(unknowns // keep.size + 4):
        x = rng.uniform(0.6, 1.7, v.n)
        g = np.append(np.asarray(v.ev.evaluate_constraints(x)), v.ev.evaluate_objective(x))
        jac = np.zeros((v.m + 1, v.n))
        np.add.at(jac, (v.jr, v.jc), np.asarray(v.ev.evaluate_jacobian_values(x)))
        jac[v.m] = np.asarray(v.ev.evaluate_gradient(x))
        reads |= (jac[keep] != 0).any(axis=0)
        blocks.append(np.hstack([jac[keep] * x, -np.diag(g[keep])]))
    system = np.concatenate(blocks)
    if not np.isfinite(system).all():
        raise _NotLooked("a function is not defined at the sample points")
    norm = np.linalg.norm(system, axis=1)
    system = system[norm > 0] / norm[norm > 0][:, None]
    # The null space by the small square matrix; its eigenvalues are squares.
    value, vector = np.linalg.eigh(system.T @ system)
    null = vector[:, value <= 1e-13 * max(float(value[-1]), 1e-300)].T[:, : v.n].copy()
    null[:, ~reads] = 0.0  # a variable that no function reads scales freely
    return null


class _NotLooked(Exception):
    """A look that was not taken; the message says why."""


_LOOKS: tuple[tuple[str, Callable], ...] = (
    ("convexity", _curvature),
    ("kinds of terms and rows", _kinds),
    ("sides of the equations", _one_sided),
    ("products", _products),
    ("blocks", _blocks),
    ("chains and width", _width),
    ("symmetry", _symmetry),
    ("scaling", _scaling),
)


def review_structure(model: Model, *, time_limit: float = 10.0) -> StructureReview:
    """Name the structure of *model* that a special method could use.

    Parameters
    ----------
    model
        The model; it is not solved and not changed, but for
        :meth:`~discopt.modeling.core.Model.validate`, which every solve calls too.
    time_limit
        Seconds for each of the two looks that can take long, the proof of convexity and
        the width.

    Raises
    ------
    ValueError
        If the model has no objective: give it a constant one.
    """
    if getattr(model, "_objective", None) is None:
        raise ValueError("the model has no objective; for a feasibility problem minimize 0")
    v = _View(model)
    findings: list[Finding] = []
    skipped: list[tuple[str, str]] = []
    for what, look in _LOOKS:
        try:
            findings.extend(look(model, v, time_limit))
        except _NotLooked as why:
            skipped.append((what, str(why)))
    for f in findings:
        assert f.tag in TAGS, f.tag
    return StructureReview(
        name=str(getattr(model, "name", "") or "model"),
        size={
            "variables": v.n,
            "binaries": int(v.binary.sum()),
            "integers": int((v.integer & ~v.binary).sum()),
            "rows": len(v.graph.row_cliques),
            "equations": int((v.sense == "==").sum()),
            "nonlinear_rows": int((~v.linear_row).sum()),
            "nonlinear_variables": int(v.nonlinear.sum()),
        },
        findings=tuple(findings),
        not_looked=tuple(skipped),
    )


__all__ = ["TAGS", "Finding", "StructureReview", "review_structure"]
