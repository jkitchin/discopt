"""Presolve differential fuzz for the Rust MILP engine: presolve ON vs OFF.

Small MILPs are built to sit at tolerance distance: row sides at a vertex's activity
shifted by 0, 1e-13, 1e-12, 1e-9 or +-5e-7, coefficients that include 1e-8, 2e-9 and
1e-7, and column ranges down to 5e-4. Each is solved with ``DISCOPT_MILP_PRESOLVE=1``
and ``=0``. A case is a FALSE_BOUND when the ON arm's dual bound exceeds the objective
of OFF's point, after that point (integers rounded, values within 1e-9 of a bound
snapped to it) is proved feasible in exact rational arithmetic. Cases where OFF's point
is only tolerance-feasible, or ON's point is worse but its bound is valid (inside the
MIP gap), are AMBIGUOUS and not counted.

Measured 2026-12-12 (seeds 0..12000): 18 FALSE_BOUND on main at 8cb4572, from forcing
rows, column stuffing and the implied-bound domination fixing; 0 after making those
fixings exact. The cases are in ``python/tests/test_presolve_exact_fixings.py``.

    python -u discopt_benchmarks/scripts/presolve_exactness_fuzz.py --seed 0 --count 2400

Prints one JSON line per flagged case and ends with the number of instances checked;
exits non-zero when it checked none or found a false bound.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from fractions import Fraction

import numpy as np


def instance(rng: np.random.Generator):
    n = int(rng.integers(2, 6))
    m = int(rng.integers(1, 4))
    ig = (rng.random(n) < 0.5).astype(np.int32)
    lb = np.zeros(n)
    ub = np.where(ig == 1, rng.integers(1, 4, n), rng.choice([1.0, 10.0, 1e-3, 5e-4], n))
    amat = np.zeros((m, n))
    coefs = [1.0, -1.0, 2.0, 0.5, 3.0, 1e-8, -1e-8, 2e-9, 1e-7, 1.0 + 1e-7]
    for i in range(m):
        k = int(rng.integers(1, n + 1))
        for j in rng.choice(n, k, replace=False):
            amat[i, j] = rng.choice(coefs)
    x0 = np.where(rng.random(n) < 0.5, lb, ub)
    act = amat @ x0
    eps = rng.choice([0.0, 0.0, 1e-13, 1e-12, 5e-7, -5e-7, 1e-9], m)
    kind = rng.integers(0, 2, m)
    c = rng.choice([1.0, -1.0, 1e4, -1e4, 0.0, 3.0], n)
    rows, rhs = [], []
    for i in range(m):
        if kind[i] == 0:
            rows.append(amat[i])
            rhs.append(act[i] + eps[i])
        else:
            rows.append(-amat[i])
            rhs.append(-(act[i] - eps[i]))
    return c, np.array(rows), np.array(rhs), list(zip(lb, ub, strict=True)), ig


def solve(c, a_ub, b, bounds, ig, presolve: str):
    from discopt.solvers.milp_simplex import solve_milp

    os.environ["DISCOPT_MILP_PRESOLVE"] = presolve
    r = solve_milp(c=c, A_ub=a_ub, b_ub=b, bounds=bounds, integrality=ig)
    return getattr(r.status, "value", r.status), r.objective, r.x, r.bound


def exact_objective(c, a_ub, b, bounds, ig, x):
    """The snapped point's exact objective, or None when it is not exactly feasible."""
    xs = []
    for j, v in enumerate(x):
        lo, hi = bounds[j]
        if ig[j]:
            v = float(round(v))
        elif abs(v - lo) <= 1e-9 * (1 + abs(lo)):
            v = lo
        elif abs(v - hi) <= 1e-9 * (1 + abs(hi)):
            v = hi
        if not (Fraction(lo) <= Fraction(v) <= Fraction(hi)):
            return None
        xs.append(Fraction(v))
    for i in range(a_ub.shape[0]):
        if sum(Fraction(a_ub[i, j]) * xs[j] for j in range(len(xs))) > Fraction(b[i]):
            return None
    return float(sum(Fraction(c[j]) * xs[j] for j in range(len(xs))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--count", type=int, default=1000)
    a = ap.parse_args()
    logging.disable(logging.WARNING)
    checks = false_bounds = 0
    for s in range(a.seed, a.seed + a.count):
        c, a_ub, b, bounds, ig = instance(np.random.default_rng(s))
        on = solve(c, a_ub, b, bounds, ig, "1")
        off = solve(c, a_ub, b, bounds, ig, "0")
        checks += 1
        flag = None
        if on[0] == "optimal" and off[0] == "optimal" and on[1] > off[1] + 1e-6 * (1 + abs(off[1])):
            ex = exact_objective(c, a_ub, b, bounds, ig, off[2])
            if ex is not None and on[3] is not None and on[3] > ex + 1e-6 * (1 + abs(ex)):
                flag = "FALSE_BOUND"
            else:
                flag = "AMBIGUOUS"
        elif on[0] == "infeasible" and off[0] == "optimal":
            flag = "FALSE_INFEAS"
        if flag:
            false_bounds += flag != "AMBIGUOUS"
            row = {"seed": s, "flag": flag, "on": [on[0], on[1], on[3]], "off": [off[0], off[1]]}
            print(json.dumps(row), flush=True)
    print(f"checked {checks} false {false_bounds}", flush=True)
    return 1 if checks == 0 or false_bounds else 0


if __name__ == "__main__":
    sys.exit(main())
