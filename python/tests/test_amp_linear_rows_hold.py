"""Every linear row that AMP adds to its MILP lies below the function it stands for (#2942).

AMP adds three kinds: a tangent of a row proved convex, a tangent of a convex objective, and a
tangent of the alpha-BB underestimator of a nonconvex quadratic row. The last holds only over
the box it is made for, and AMP goes on to other boxes and other partitions with it.

Each MILP that AMP builds is intercepted, and its rows are compared with the functions at points
all over the box of that MILP, so a row used over a box it was not made for shows here.
"""

import discopt._relax.cutting_planes as cutting_planes
import discopt._relax.milp_relaxation as milp_relaxation
import discopt.modeling as dm
import discopt.solvers.amp as amp
import numpy as np
from discopt._relax.model_utils import flat_variable_bounds
from discopt._tape_nlp_evaluator import make_evaluator


class Watch:
    """Compare the rows of every MILP with the functions, at ``samples`` points of its box."""

    def __init__(self, monkeypatch, samples=300, seed=0):
        self.samples = samples
        self.rng = np.random.default_rng(seed)
        self.evaluators = {}
        self.seen = set()
        self.alphabb = set()
        self.first_box = {}
        self.wrong = []
        self.n = dict.fromkeys(
            ["compared", "tangent", "objective", "alphabb", "other box", "other partition"], 0
        )
        build = milp_relaxation.build_milp_relaxation
        make = cutting_planes.generate_alphabb_quadratic_oa_cuts_from_evaluator

        def watched_build(model, terms, disc_state, *args, **kw):
            assert len(args) < 2, "oa_cuts is passed by name"
            box = kw.get("bound_override") or flat_variable_bounds(model)
            self.check(model, kw.get("oa_cuts") or [], disc_state, *box)
            return build(model, terms, disc_state, *args, **kw)

        def watched_make(*args, **kw):
            cuts = make(*args, **kw)
            self.alphabb |= {(a.tobytes(), b) for cut in cuts for a, b in cut.le_rows()}
            return cuts

        for module in (milp_relaxation, amp):
            if hasattr(module, "build_milp_relaxation"):
                monkeypatch.setattr(module, "build_milp_relaxation", watched_build)
        monkeypatch.setattr(
            cutting_planes, "generate_alphabb_quadratic_oa_cuts_from_evaluator", watched_make
        )

    def points(self, lb, ub):
        """All over the box: uniform, on its faces, and close to one corner after another."""
        lb, ub = np.clip(lb, -1e3, 1e3), np.clip(ub, -1e3, 1e3)
        u = self.rng.random((self.samples, lb.size))
        third = self.samples // 3
        u[:third] = np.where(
            self.rng.random((third, lb.size)) < 0.5, np.round(u[:third]), u[:third]
        )
        near = np.round(self.rng.random((third, lb.size)))
        u[third : 2 * third] = np.abs(near - u[third : 2 * third] * 10.0 ** -self.rng.uniform(0, 6))
        return lb + u * (ub - lb)

    def check(self, model, cuts, disc_state, lb, ub):
        lb, ub = np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)
        box = (lb.tobytes(), ub.tobytes())
        partition = tuple(sorted((k, len(v)) for k, v in disc_state.partitions.items()))
        new = []
        for a, b in cuts:
            row = (a.tobytes(), b)
            made_for = self.first_box.setdefault(row, (box, partition))
            self.n["other partition"] += made_for[1] != partition
            if (row, box) not in self.seen:
                self.seen.add((row, box))
                self.n["other box"] += made_for[0] != box
                new.append((a, b, row))
        if not new:
            return
        if id(model) not in self.evaluators:
            self.evaluators[id(model)] = (model, make_evaluator(model))
        evaluator = self.evaluators[id(model)][1]
        x = self.points(lb, ub)
        with np.errstate(all="ignore"):
            f = np.array([evaluator.evaluate_objective(p) for p in x], dtype=float)
            g = np.array([evaluator.evaluate_constraints(p) for p in x], dtype=float)
        g = np.where(np.isfinite(g), g, np.inf)  # where a function has no value nothing is lost
        for a, b, row in new:
            of_value = a.size == lb.size + 1
            linear = x @ a[: lb.size]
            room = 1e-7 * (1.0 + abs(b) + np.abs(x) @ np.abs(a[: lb.size]))
            if of_value:
                kept = ~np.isfinite(f) | (linear + a[-1] * f <= b + room)
                holds, kind = bool(kept.all()), "objective"
            else:
                over = (linear - b - room)[:, None]
                # Below one and the same function everywhere, ``g`` or (``>=``) ``-g``.
                holds = bool((over <= g).all(axis=0).any() or (over <= -g).all(axis=0).any())
                kind = "alphabb" if row in self.alphabb else "tangent"
            self.n["compared"] += len(x)
            self.n[kind] += 1
            if not holds:
                self.wrong.append((kind, a, b, lb, ub))


def _nonconvex_quadratic(g, n=3, bounded=True):
    """A nonconvex row, a convex one and a convex objective; the origin is feasible.

    The rows are written term by term, which is the form that alpha-BB reads. Without
    ``bounded`` only the objective's cutoff gives the box its size.
    """
    m = dm.Model("rows")
    lb, ub = (-g.uniform(1, 4, n), g.uniform(1, 4, n)) if bounded else (-1e20, 1e20)
    x = m.continuous("x", shape=n, lb=lb, ub=ub)
    y = m.integer("y", lb=0, ub=2)
    q, c, at = g.uniform(-2, 2, (n, n)), g.uniform(-1, 1, n), g.uniform(-3, 3, n)
    square = [float(q[i, j]) * x[i] * x[j] for i in range(n) for j in range(i, n)]
    line = [float(c[i]) * x[i] for i in range(n)]
    m.subject_to(sum(square[1:], square[0]) + sum(line[1:], line[0]) <= 0.4 * y + 0.2)
    m.subject_to(dm.exp(0.5 * x[0] - 0.3 * x[1]) + x[2] ** 2 <= float(g.uniform(2, 5)))
    away = [(x[i] - float(at[i])) ** 2 for i in range(n)]
    m.minimize(sum(away[1:], away[0]) + 0.3 * y)
    return m


def _linked(g):
    """``z = x0 + x1`` with no bounds given: the cutoff of the objective bounds ``x``, and only
    then do the rows bound ``z``. So the row made for that box is used with a new box."""
    m = dm.Model("linked")
    x = m.continuous("x", shape=2, lb=-1e20, ub=1e20)
    z = m.continuous("z", lb=-1e20, ub=1e20)
    a, b, c = (float(v) for v in g.uniform([-2, 1, 1], [2, 3, 3]))
    m.subject_to(z - x[0] - x[1] == 0)
    m.subject_to(a * z * x[0] - b * z * z + x[1] * x[1] + c <= 0)
    m.minimize(x[0] ** 2 + x[1] ** 2)
    return m


#: Seeds that AMP takes less than a second for, of 60 with each value of ``bounded``.
_QUICK = [(s, True) for s in (4, 7, 8, 10, 11, 13)] + [(s, False) for s in (7, 13, 14)]


def test_the_rows_hold_over_every_box_they_are_used_for(monkeypatch):
    watch = Watch(monkeypatch)
    models = [_nonconvex_quadratic(np.random.default_rng(s), bounded=b) for s, b in _QUICK]
    models += [_linked(np.random.default_rng(s)) for s in range(8)]
    for k, m in enumerate(models):
        options = {"obbt_with_cutoff": True} if k % 2 else {"alphabb_cutoff_obbt": False}
        r = m.solve(solver="amp", time_limit=60, max_iter=4, **options)
        assert r.objective is not None
    assert not watch.wrong, watch.wrong[:3]
    n = watch.n
    assert min(n["tangent"], n["objective"], n["alphabb"]) >= 10, n
    # They were used again after the box and the partitions had changed.
    assert n["other box"] >= 10 and n["other partition"] >= 10, n


def test_the_watch_sees_a_row_that_cuts(monkeypatch):
    """The comparison is not empty: a tangent moved up by 0.1 is reported."""
    watch = Watch(monkeypatch)
    m = dm.Model("wrong")
    x = m.continuous("x", shape=2, lb=-1, ub=1)
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= 1)
    m.minimize(x[0])
    disc = milp_relaxation.DiscretizationState()
    lb, ub = flat_variable_bounds(m)
    for shift, wrong in [(0.0, 0), (0.1, 1)]:  # at (1/2, 0): x0 - 1/4 - 1 <= x0^2 + x1^2 - 1
        watch.check(m, [(np.array([1.0, 0.0]), 1.25 - shift)], disc, lb, ub)
        assert len(watch.wrong) == wrong
