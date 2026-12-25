"""Exact two-sided enclosure of the optimum of MINLPLib's ``emfl*`` models (#2893).

discopt's certified bound on ``emfl050_5_5`` (18.91363) lies above MINLPLib's best
value (18.91165). This script settles which is right without trusting a solver: the
models minimise ``sum w_i t_i`` over ``t_i >= |v_i|`` with ``v_i`` affine in free
centres, so

* any ``u_i`` with ``|u_i| <= 1`` that cancels the centres gives the lower bound
  ``sum w_i u_i . v_i`` (a constant), and
* any centres with ``t_i >= |v_i|`` give an upper bound.

Clarabel only proposes the ``u_i`` and the centres. Both are then repaired and
checked in rational arithmetic, so a poor guess widens the enclosure and nothing else.
"Exact" is for the model as discopt reads it from the ``.nl`` file.

    python issue2893_emfl_exact_optimum.py <dir with .nl files> emfl050_3_3 emfl050_5_5 \
        emfl100_3_3 emfl100_5_5
"""

from __future__ import annotations

import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import clarabel
import numpy as np
import scipy.sparse as sp
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.modeling.core import from_nl

CONE = re.compile(r"\(0 - \(\((x\d+) \*\* 2\) - \(\((x\d+) \*\* 2\) \+ \((x\d+) \*\* 2\)\)\)\)")


def read(path: Path):
    """``(w, cones, base, aff)``: ``v_j = sum(coef * centre) + const`` in ``aff[j]``."""
    m = from_nl(str(path))
    index = {v.name: i for i, v in enumerate(m._variables)}
    n = len(index)
    lb = [float(v.lb) for v in m._variables]
    ev = make_evaluator(m)
    zero = np.zeros(n)
    jac = sp.csr_matrix(ev.evaluate_jacobian(zero))
    g0 = np.asarray(ev.evaluate_constraints(zero))
    w = np.asarray(ev.evaluate_gradient(zero)).ravel()
    pt = np.random.default_rng(0).normal(size=n)
    assert ev.evaluate_objective(zero) == 0  # linear objective, no constant
    assert abs(ev.evaluate_objective(pt) - w @ pt) < 1e-9 * (np.abs(w) @ np.abs(pt))

    cones, aff_rows = [], []
    for k, c in enumerate(m._constraints):
        assert float(c.rhs) == 0.0
        if c.sense == "<=":
            hit = CONE.fullmatch(str(c.body))
            assert hit, str(c.body)
            cones.append(tuple(index[hit[i]] for i in (1, 2, 3)))
        else:
            assert c.sense == "=="
            row = jac.getrow(k)
            coefs = {
                int(j): Fraction(float(v)) for j, v in zip(row.indices, row.data, strict=True) if v
            }
            aff_rows.append((coefs, Fraction(float(g0[k]))))

    ts = {t for t, _, _ in cones}
    vs = {j for _, p, q in cones for j in (p, q)}
    assert len(ts) == len(cones) and len(vs) == 2 * len(cones) and not ts & vs
    assert all(w[t] >= 0 and lb[t] == 0 for t in ts)
    assert all(float(v.ub) >= 1e19 for v in m._variables)
    base = [j for j in range(n) if j not in vs and j not in ts]
    assert all(w[j] == 0 for j in [*vs, *base])

    aff = {}
    for coefs, const in aff_rows:
        (j,) = [k for k in coefs if k in vs]
        assert j not in aff
        aff[j] = ({k: -x / coefs[j] for k, x in coefs.items() if k != j}, -const / coefs[j])
    assert set(aff) == vs
    return [Fraction(float(w[t])) for t, _, _ in cones], cones, base, aff, lb


def propose(w, cones, base, aff):
    """Clarabel's primal centres and dual vectors: guesses only."""
    pos = {j: i for i, j in enumerate(base)}
    nb, nc = len(base), len(cones)
    rows, cols, data, rhs = [], [], [], np.zeros(3 * nc)
    for i, (_, p, q) in enumerate(cones):
        rows.append(3 * i), cols.append(nb + i), data.append(-1.0)
        for s, j in ((1, p), (2, q)):
            coefs, const = aff[j]
            rhs[3 * i + s] = float(const)
            for k, x in coefs.items():
                rows.append(3 * i + s), cols.append(pos[k]), data.append(-float(x))
    a = sp.csc_matrix((data, (rows, cols)), shape=(3 * nc, nb + nc))
    cost = np.r_[np.zeros(nb), [float(x) for x in w]]
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-10
    quad = sp.csc_matrix((nb + nc, nb + nc))
    sol = clarabel.DefaultSolver(quad, cost, a, rhs, [clarabel.SecondOrderConeT(3)] * nc, st)
    out = sol.solve()
    return np.array(out.x)[:nb], np.array(out.z).reshape(nc, 3)


def lower_bound(w, cones, base, aff, dual) -> Fraction | None:
    pos = {j: i for i, j in enumerate(base)}

    def combine(u):
        grad, const = [Fraction(0)] * len(base), Fraction(0)
        for i, (_, p, q) in enumerate(cones):
            for s, j in enumerate((p, q)):
                coefs, c0 = aff[j]
                f = w[i] * u[i][s]
                const += f * c0
                for k, x in coefs.items():
                    grad[pos[k]] += f * x
        return grad, const

    for e in range(9, 4, -1):  # shrink u a little, to leave room for the repair
        u = []
        for i in range(len(cones)):
            ui = [
                Fraction(-dual[i, s] / float(w[i])).limit_denominator(10**14)
                if w[i]
                else Fraction(0)
                for s in (1, 2)
            ]
            sq = ui[0] ** 2 + ui[1] ** 2
            if sq > 1:
                h = Fraction(math.sqrt(float(sq)) * (1 + 1e-14))
                ui = [x / h for x in ui]
            u.append([x * (1 - Fraction(1, 10**e)) for x in ui])
        grad, _ = combine(u)
        for k, centre in enumerate(base):  # cancel the rest on cones of this centre alone
            own = [
                (i, s, aff[j][0][centre])
                for i, (_, *v) in enumerate(cones)
                for s, j in enumerate(v)
                if w[i] and set(aff[j][0]) == {centre}
            ]
            total = sum(w[i] * abs(c) for i, _, c in own)
            for i, s, c in own:
                u[i][s] -= grad[k] / total * (1 if c > 0 else -1)
        grad, const = combine(u)
        if all(x == 0 for x in grad) and all(a * a + b * b <= 1 for a, b in u):
            return const
    return None


def upper_bound(w, cones, base, aff, lb, centres) -> Fraction:
    at = {j: Fraction(float(x)) for j, x in zip(base, centres, strict=True)}
    at = {j: max(x, Fraction(0)) if lb[j] == 0 else x for j, x in at.items()}
    total = Fraction(0)
    for i, (_, p, q) in enumerate(cones):
        sq = sum((sum(c * at[k] for k, c in aff[j][0].items()) + aff[j][1]) ** 2 for j in (p, q))
        t = Fraction(math.sqrt(float(sq)) * (1 + 1e-14) + 1e-300)
        assert t * t >= sq
        total += w[i] * t
    return total


def main() -> int:
    proved = 0
    for name in sys.argv[2:]:
        w, cones, base, aff, lb = read(Path(sys.argv[1]) / f"{name}.nl")
        centres, dual = propose(w, cones, base, aff)
        lo = lower_bound(w, cones, base, aff, dual)
        hi = upper_bound(w, cones, base, aff, lb, centres)
        assert lo is None or lo <= hi
        proved += lo is not None
        shown = "none" if lo is None else f"{float(lo):.9f}"
        print(f"{name}: {len(cones)} cones, optimum in [{shown}, {float(hi):.9f}]", flush=True)
    print(f"enclosures proved: {proved} of {len(sys.argv) - 2}")
    return 0 if proved and proved == len(sys.argv) - 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
