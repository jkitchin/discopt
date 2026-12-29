"""``DISCOPT_ENTROPY_FORMS`` on fixed boxes: the bound with it is no looser than without it, and
lies at or below the value of every feasible point sampled.

Two engines read the canonical form: the LP of the uniform relaxation and a node of the kernel
for spatial branch and bound. ``docs/dev/performance-plan.md``, section 284, has the wide run.
"""

import math
import random

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._relax.uniform_relax import build_uniform_relaxation
from discopt._rust import solve_spatial_node_py

LOGS = {"log": 1.0, "log2": math.log(2), "log10": math.log(10)}


def _lp(m, lo, hi):
    r = build_uniform_relaxation(m).model.solve(backend="simplex")
    assert r.status in ("optimal", "infeasible", "unbounded"), r.status
    return {"optimal": r.bound, "infeasible": math.inf, "unbounded": -math.inf}[r.status]


def _node(m, lo, hi):
    s = build_spatial_kernel_spec(m, bounds=(lo, hi))
    if s is None:
        return None
    s = {k: v for k, v in s.items() if k != "obj_floor" and not k.startswith("meta_")}
    none = {"cut_ptr": np.zeros(1, np.int64), "cut_cols": np.zeros(0, np.int64)}
    none |= {"cut_coeffs": np.zeros(0), "cut_rhs": np.zeros(0)}
    out = solve_spatial_node_py(**s, lo=s["global_lo"].copy(), hi=s["global_hi"].copy(), **none)
    bound = -math.inf if out["bound"] is None else out["bound"]
    return math.inf if out["status"] == "infeasible" else bound


def _entropy(rng):
    """``f`` for expressions and for arrays: ``c * t * log(d * t)`` in one of its spellings."""
    name = rng.choice(["log"] * 4 + ["log2", "log10"])
    c, d, p, q = (round(rng.uniform(0.1, 6), 2) for _ in range(4))
    k = rng.choice([0.0, 0.0, 0.1])
    c = -c if rng.random() < 0.3 else c
    t = rng.choice([lambda x, y: x + k, lambda x, y: x + p * y + k, lambda x, y: q * x + p * y])
    log = getattr(dm, name)
    spelled, (m, e) = rng.choice(
        [
            (lambda t: c * t * log(t), (c, 1)),
            (lambda t: t / c * log(t), (1 / c, 1)),
            (lambda t: log(d * t) * t, (1, d)),
            (lambda t: c * t * log(d * t), (c, d)),
            (lambda t: t * c * log(t / d), (c, 1 / d)),
        ]
    )

    def value(x, y):
        v = t(x, y)
        # The limit at 0 is 0.
        return m * v * np.log(np.where(v > 0, v, 1.0) * e) / LOGS[name] * (v > 0)

    return (lambda x, y: spelled(t(x, y))), value


@pytest.mark.parametrize("seed", range(3))
def test_the_bound_is_no_looser_and_below_every_point(seed, monkeypatch):
    rng = random.Random(seed)
    checks = tighter = first = 0
    for _ in range(12):
        expression, value = _entropy(rng)
        lo = np.array([rng.choice([0.0, 0.0, 1e-9, 0.3]) for _ in "xy"])
        hi = lo + [rng.choice([0.3, 1.0, 3.0, 20.0]) for _ in "xy"]
        at = np.concatenate([np.linspace(0, 1, 41), np.logspace(-9, -2, 15)])
        xs, ys = np.meshgrid(*(a + (b - a) * at for a, b in zip(lo, hi)))
        f = value(xs, ys)
        a, b = rng.uniform(-1, 1), rng.uniform(-1, 1)
        level = float(f.flat[rng.randrange(f.size)])
        for kind in ("min", "max", "<=", ">="):
            least = {
                "min": lambda: f.min(),
                "max": lambda: (-f).min(),
                "<=": lambda: (a * xs + b * ys)[f <= level].min(),
                ">=": lambda: (a * xs + b * ys)[f >= level].min(),
            }[kind]()
            bounds = {}
            for on in "01":
                monkeypatch.setenv("DISCOPT_ENTROPY_FORMS", on)
                m = dm.Model("box")
                x = m.continuous("x", lb=lo[0], ub=hi[0])
                y = m.continuous("y", lb=lo[1], ub=hi[1])
                e = expression(x, y)
                if kind in ("min", "max"):
                    m.minimize(e if kind == "min" else -e)
                else:
                    m.minimize(a * x + b * y)
                    m.subject_to(e <= level if kind == "<=" else e >= level)
                bounds[on] = [engine(m, lo, hi) for engine in (_lp, _node)]
            for old, new in zip(bounds["0"], bounds["1"]):
                if old is None or new is None:
                    continue  # The kernel declines a model without a nonlinear column.
                checks += 1
                scale = max(1.0, abs(least))
                assert new <= least + 1e-7 * scale, (kind, new, least)
                # A node takes its margin for rounding off the bound: 3e-6 of it was seen.
                assert new >= old - 1e-5 * scale, (kind, old, new)
                tighter += new > old + 1e-6 * scale
                first += math.isfinite(new) and not math.isfinite(old)
    assert checks > 60 and tighter > 5 and first > 0, (checks, tighter, first)
