"""#2430 entry experiment: is orth_d3m6's dual bound stuck in the relaxation or in the tree?

orth_d3m6 (MINLPLib) places six unit vectors ``u_k`` in R^3 with frame weights ``w_k``
(``sum_k w_k u_k u_k^T = I``) and minimizes ``t >= |det(u_i, u_j, u_k)|`` over all
triples. The model is rebuilt here from minlplib.org's ``orth_d3m6.gms`` with the
GAMS variable names, so the published solution ``orth_d3m6.p1.sol`` maps onto it
directly. The ``.nl`` file reorders its columns and carries no names.

Arms (``--arm``):

``boxes``
    The McCormick LP bound on boxes of half-width ``d`` around the published optimum,
    ``t`` left free on ``[0, 1]``. A relaxation that is loose everywhere stays near 0
    on small boxes; one that is only loose on wide boxes climbs to 0.7071.
``root``
    The issue's three root candidates, each added as redundant model rows:
    ``sphere_rlt`` (``u_ka * (|u_k|^2 - 1) = 0``), ``frame_rlt`` (each frame row times
    each weight), ``ball`` (``|u_k|^2 <= 1``), and ``obbt`` (``obbt_tighten_root``).
    For each: the root bound, and how 100 random sign-orthant boxes (each free
    vector component restricted to ``[-1, 0]`` or ``[0, 1]``) classify into
    infeasible / zero bound / positive bound.
``knuth``
    Knuth's (1975) random-dive estimate of how many nodes a bisection B&B must
    expand before its global bound passes ``1e-6``: the nodes whose relaxation bound
    is still <= 1e-6. Widest vector component, bisected. No per-node FBBT/OBBT, so
    it overestimates what the native kernel needs. ``--signs x11,x13`` restricts the
    named columns to ``>= 0``; for those two this is valid, because reflecting every
    vector's y (resp. z) component maps the model onto itself (``u_1`` and ``u_2`` have
    pinned zeros there, the frame rows with right-hand side 0 change sign, and each
    ``+det``/``-det`` row pair swaps).

Every LP is ``MccormickLPRelaxer.solve_at_node``, the relaxation the Python tree uses.
Prints an executed-LP count and exits non-zero when it is 0.

Usage::

    python scripts/issue2430_orth_bound_probe.py --arm boxes
    python scripts/issue2430_orth_bound_probe.py --arm root
    python scripts/issue2430_orth_bound_probe.py --arm knuth --dives 60
    python scripts/issue2430_orth_bound_probe.py --arm knuth --dives 60 --signs x11,x13
"""

from __future__ import annotations

import argparse
import collections
import itertools
import sys

import discopt._relax.mccormick_lp as _mlp
import discopt.modeling as dm
import numpy as np
from discopt._relax.mccormick_lp import MccormickLPRelaxer
from discopt._relax.model_utils import flat_variable_bounds
from discopt._relax.obbt import obbt_tighten_root

# The six vectors and weights, by their names in minlplib.org's orth_d3m6.gms.
U = [
    ("x2", "x3", "x4"),
    ("x6", "x11", "x5"),
    ("x7", "x12", "x13"),
    ("x8", "x14", "x15"),
    ("x9", "x16", "x17"),
    ("x10", "x18", "x19"),
]
W = ["x20", "x21", "x22", "x23", "x24", "x25"]

# minlplib.org orth_d3m6.p1.sol (objective 0.707106781187849); omitted names are 0.
OPT = {
    "objvar": 0.707106781187849,
    "x2": 1.0,
    "x6": 0.4999999999998,
    "x7": 0.500000000000363,
    "x8": 0.499999999999739,
    "x9": 0.499999999999359,
    "x10": 2.19e-12,
    "x11": 0.866025403784722,
    "x12": -0.288675134594397,
    "x13": 0.816496580928957,
    "x14": -0.866025403784745,
    "x15": 5.5e-14,
    "x16": 0.288675134593722,
    "x17": -0.816496580929088,
    "x18": 0.577350269190616,
    "x19": 0.816496580929014,
    "x20": 0.500000000003419,
    "x21": 0.500000000000631,
    "x22": 0.499999999998861,
    "x23": 0.499999999999292,
    "x24": 0.49999999999862,
    "x25": 0.499999999999176,
}
OPT_VALUE = 0.707106781187849


def build(extra: tuple[str, ...] = ()) -> dm.Model:
    m = dm.Model("orth_d3m6")
    v = {f"x{i}": m.continuous(f"x{i}", lb=-1, ub=1) for i in range(2, 20)}
    v.update({n: m.continuous(n, lb=0, ub=1) for n in W})
    t = m.continuous("objvar", lb=0, ub=1)
    # e1..e9: the model's own symmetry breaking.
    m.subject_to(v["x2"] == 1)
    m.subject_to(v["x3"] == 0)
    m.subject_to(v["x4"] == 0)
    m.subject_to(v["x5"] == 0)
    m.subject_to(v["x6"] >= 0)
    m.subject_to(v["x7"] - v["x8"] >= 0)
    m.subject_to(v["x8"] - v["x9"] >= 0)
    m.subject_to(v["x9"] - v["x10"] >= 0)
    m.subject_to(v["x10"] >= 0)
    u = [[v[n] for n in tri] for tri in U]
    w = [v[n] for n in W]
    for k in range(6):  # e10..e15: unit vectors
        m.subject_to(u[k][0] ** 2 + u[k][1] ** 2 + u[k][2] ** 2 == 1)
    frame = []
    for a in range(3):  # e16..e21: the frame condition
        for b in range(a, 3):
            if a == b:
                row = dm.sum([u[k][a] ** 2 * w[k] for k in range(6)])
            else:
                row = dm.sum([w[k] * u[k][a] * u[k][b] for k in range(6)])
            frame.append((row, 1.0 if a == b else 0.0))
            m.subject_to(row == frame[-1][1])
    m.subject_to(dm.sum(w) == 3)  # e22

    def det(p, q, r):
        return (
            p[0] * (q[1] * r[2] - q[2] * r[1])
            - p[1] * (q[0] * r[2] - q[2] * r[0])
            + p[2] * (q[0] * r[1] - q[1] * r[0])
        )

    for i, j, k in itertools.combinations(range(6), 3):  # e23..e62
        d = det(u[i], u[j], u[k])
        m.subject_to(d - t <= 0)
        m.subject_to(-d - t <= 0)
    if "sphere_rlt" in extra:
        for k in range(6):
            nk = u[k][0] ** 2 + u[k][1] ** 2 + u[k][2] ** 2
            for a in range(3):
                m.subject_to(u[k][a] * nk - u[k][a] == 0)
    if "frame_rlt" in extra:
        for row, rhs in frame:
            for j in range(6):
                m.subject_to(w[j] * row - rhs * w[j] == 0)
    if "ball" in extra:
        for k in range(6):
            m.subject_to(u[k][0] ** 2 + u[k][1] ** 2 + u[k][2] ** 2 <= 1)
    m.minimize(t)
    return m


class Probe:
    def __init__(self, extra: tuple[str, ...] = ()):
        self.model = build(extra)
        self.names = [x.name for x in self.model._variables]
        lb, ub = flat_variable_bounds(self.model)
        self.lb = np.asarray(lb, float).copy()
        self.ub = np.asarray(ub, float).copy()
        self.relaxer = MccormickLPRelaxer(self.model)
        self.n_lp = 0
        self.ucols = [self.names.index(n) for tri in U for n in tri]
        # vector components not pinned by e1..e4
        self.free = [self.names.index(n) for tri in U[1:] for n in tri if n != "x5"]

    def solve(self, lo, hi):
        res = self.relaxer.solve_at_node(lo.copy(), hi.copy())
        self.n_lp += 1
        if res.status == "optimal":
            # a dual bound above the known optimum would be a false certificate
            assert res.lower_bound <= OPT_VALUE + 1e-6, res.lower_bound
        return res


def arm_boxes(_args) -> int:
    p = Probe()
    x = np.array([OPT.get(n, 0.0) for n in p.names])
    it = p.names.index("objvar")
    for d in (1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.001):
        lo = np.maximum(p.lb, x - d)
        hi = np.minimum(p.ub, x + d)
        lo[it], hi[it] = p.lb[it], p.ub[it]
        r = p.solve(lo, hi)
        print(f"half-width {d:6}: {r.status} bound {r.lower_bound:.6f}", flush=True)
    return p.n_lp


_LP_ROWS: list[int] = []
_BUILD = _mlp.build_milp_relaxation


def _counting_build(*a, **k):
    milp, varmap = _BUILD(*a, **k)
    _LP_ROWS.append(int(milp._A_ub.shape[0]))
    return milp, varmap


def arm_root(args) -> int:
    # Record the LP's row count, so a candidate whose rows never reach the LP shows
    # up as an unchanged count rather than as "no effect".
    _mlp.build_milp_relaxation = _counting_build
    n = 0
    for arm in ("", "sphere_rlt", "frame_rlt", "ball", "obbt"):
        p = Probe(tuple(a for a in (arm,) if a and a != "obbt"))
        lo, hi = p.lb.copy(), p.ub.copy()
        r = p.solve(lo, hi)
        rows = _LP_ROWS[-1] if _LP_ROWS else "?"
        line = f"{arm or 'baseline':>10}: {rows} LP rows, root {r.status} bound {r.lower_bound:.3g}"
        if arm == "obbt":
            nc = obbt_tighten_root(p.model, lo.copy(), hi.copy(), rounds=5, time_limit_per_lp=1.0)
            moved = int(np.sum((nc.lb > lo + 1e-6) | (nc.ub < hi - 1e-6)))
            lo, hi = nc.lb.copy(), nc.ub.copy()
            r = p.solve(lo, hi)
            line += f"; OBBT moved {moved} bounds, root after {r.lower_bound:.3g}"
        rng = np.random.default_rng(args.seed)
        tally: collections.Counter = collections.Counter()
        for _ in range(args.orthants):
            l2, h2 = lo.copy(), hi.copy()
            for j in p.free:
                k = rng.integers(2)
                l2[j] = max(l2[j], -1.0 + k)
                h2[j] = min(h2[j], float(k))
            if np.any(l2 > h2):
                tally["empty box"] += 1
                continue
            r = p.solve(l2, h2)
            if r.status == "infeasible":
                tally["infeasible"] += 1
            else:
                tally["positive" if r.lower_bound > 1e-6 else "zero"] += 1
        print(f"{line}; orthants {dict(tally)}", flush=True)
        n += p.n_lp
    return n


def arm_knuth(args) -> int:
    p = Probe()
    for name in filter(None, args.signs.split(",")):
        p.lb[p.names.index(name)] = 0.0
    rng = np.random.default_rng(args.seed)

    def zero(lo, hi) -> bool:
        if np.any(lo > hi):
            return False
        r = p.solve(lo, hi)
        return r.status == "optimal" and r.lower_bound <= 1e-6

    ests = []
    for dive in range(args.dives):
        lo, hi = p.lb.copy(), p.ub.copy()
        est, mult, depth = 1.0, 1.0, 0
        while True:
            j = p.ucols[int(np.argmax(hi[p.ucols] - lo[p.ucols]))]
            mid = 0.5 * (lo[j] + hi[j])
            kids = []
            for side in (0, 1):
                l2, h2 = lo.copy(), hi.copy()
                if side == 0:
                    h2[j] = mid
                else:
                    l2[j] = mid
                if zero(l2, h2):
                    kids.append((l2, h2))
            if not kids:
                break
            mult *= len(kids)
            est += mult
            depth += 1
            lo, hi = kids[rng.integers(len(kids))]
        ests.append(est)
        print(f"dive {dive}: depth {depth}, estimate {est:.3g}", flush=True)
    e = np.asarray(ests)
    print(f"signs {args.signs or '-'}: mean {e.mean():.3g}, median {np.median(e):.3g} nodes")
    return p.n_lp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", choices=("boxes", "root", "knuth"), required=True)
    ap.add_argument("--orthants", type=int, default=100)
    ap.add_argument("--dives", type=int, default=60)
    ap.add_argument("--signs", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    n = {"boxes": arm_boxes, "root": arm_root, "knuth": arm_knuth}[args.arm](args)
    print(f"executed LPs: {n}")
    return 0 if n > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
