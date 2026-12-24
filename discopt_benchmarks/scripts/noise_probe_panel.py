"""OFF/ON panel for ``DISCOPT_MILP_NOISE_PROBE`` (#2897) on the Rust MILP engine.

    python discopt_benchmarks/scripts/noise_probe_panel.py [seeds]

Generated big-M models at M = 1e2..1e8. ``relu1``/``relu2``: ReLU nets with one or two
hidden layers and some near-zero weights. ``fixed``: a fixed-charge flow whose small
entries mostly can move their rows, so the gate should keep withdrawing it. ``sched``: one machine,
four jobs, nothing that implies a smaller M (performance-plan section 229). The oracle is the same
model with tight big-Ms, solved by HiGHS. Exits non-zero when nothing was compared.
"""

import logging
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import discopt.modeling as dm
import numpy as np

FLAG = "DISCOPT_MILP_NOISE_PROBE"
WITHDRAWN = "milp/certificate_withdrawn_"


def relu(big_m, seed, tight, layers):
    rng = np.random.default_rng(seed)
    n = 5
    m = dm.Model("relu")
    prev = m.continuous("x", shape=(2,), lb=-1, ub=1)
    lo, hi = -np.ones(2), np.ones(2)
    for layer in range(layers):
        k = len(lo)
        w = rng.normal(size=(n, k))
        w[rng.random((n, k)) < 0.3] *= 10.0 ** rng.uniform(-9, -4)
        b = rng.normal(size=n) * 0.3
        up = np.maximum(np.maximum(w, 0) @ hi + np.minimum(w, 0) @ lo + b, 0) + 1e-6
        down = np.maximum(-(np.maximum(w, 0) @ lo + np.minimum(w, 0) @ hi + b), 0) + 1e-6
        on, off = (up, down) if tight else (np.full(n, big_m), np.full(n, big_m))
        h = m.continuous(f"h{layer}", shape=(n,), lb=0, ub=on)
        z = m.binary(f"z{layer}", shape=(n,))
        for i in range(n):
            pre = dm.sum(float(w[i, j]) * prev[j] for j in range(k)) + float(b[i])
            m.subject_to(h[i] >= pre)
            m.subject_to(h[i] <= pre + float(off[i]) * (1 - z[i]))
            m.subject_to(h[i] <= float(on[i]) * z[i])
        prev, lo, hi = h, np.zeros(n), up
    v = rng.normal(size=n)
    m.maximize(dm.sum(float(v[i]) * prev[i] for i in range(n)))
    return m


def fixed(big_m, seed, tight):
    rng = np.random.default_rng(1000 + seed)
    n = 8
    m = dm.Model("fixed")
    f = m.continuous("f", shape=(n,), lb=0, ub=60 if tight else big_m)
    y = m.binary("y", shape=(n,))
    s = m.continuous("s", lb=0, ub=100)
    leak = 10.0 ** rng.uniform(-9, -5, size=n)
    c = rng.uniform(1, 3, n)
    k = rng.uniform(5, 30, n)
    for i in range(n):
        leaked = float(leak[i]) * s + float(leak[i - 1]) * f[i - 1]
        m.subject_to(f[i] - leaked <= (61.0 if tight else big_m) * y[i])
    total = dm.sum(f[i] for i in range(n))
    m.subject_to(total >= 50)
    m.subject_to(total <= 60)
    m.subject_to(s >= 1 + 0.01 * f[0])
    m.minimize(dm.sum(float(c[i]) * f[i] + float(k[i]) * y[i] for i in range(n)) + 0.1 * s)
    return m


def sched(big_m, seed, tight):
    rng = np.random.default_rng(seed)
    n = 4
    p, r, w = rng.uniform(0.5, 3, n), rng.uniform(0, 4, n), rng.uniform(0.1, 3, n)
    w[rng.random(n) < 0.3] *= 1e-7
    horizon = float(r.max() + p.sum())
    m = dm.Model("sched")
    t = m.continuous("t", shape=(n,), lb=0, ub=horizon if tight else 1e6)
    off = horizon if tight else max(big_m, horizon)
    for i in range(n):
        m.subject_to(t[i] >= float(r[i]))
        for j in range(i + 1, n):
            y = m.binary(f"y{i}{j}")
            m.subject_to(t[i] + float(p[i]) <= t[j] + off * (1 - y))
            m.subject_to(t[j] + float(p[j]) <= t[i] + off * y)
    m.minimize(dm.sum(float(w[i]) * t[i] for i in range(n)))
    return m


def build(family, big_m, seed, tight):
    if family == "sched":
        return sched(big_m, seed, tight)
    if family == "fixed":
        return fixed(big_m, seed, tight)
    return relu(big_m, seed, tight, int(family[-1]))


def job(key):
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    ref = build(*key, True).solve(milp_backend="highs", time_limit=20)
    arms = []
    os.environ["DISCOPT_LP_ENGINE"] = "rust"
    for arm in ("0", "1"):
        os.environ[FLAG] = arm
        t = time.perf_counter()
        r = build(*key, False).solve(time_limit=20)
        why = [k for k in (r.solver_stats or {}) if k.startswith(WITHDRAWN)]
        arms.append((r.status, r.objective, r.bound, r.node_count, why, time.perf_counter() - t))
    del os.environ["DISCOPT_LP_ENGINE"], os.environ[FLAG]
    return key, (ref.objective, ref.bound), arms


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    families = ("relu1", "relu2", "fixed", "sched")
    keys = [(f, m, s) for f in families for m in (1e2, 1e4, 1e6, 1e8) for s in range(seeds)]
    checks = no_oracle = drift = 0
    bad = [0, 0]
    wall = [0.0, 0.0]
    certified = {f: [0, 0] for f in families}
    gained = lost = withdrawn = 0
    with ProcessPoolExecutor(3) as ex:
        for key, (obj, bnd), arms in ex.map(job, keys):
            if bnd is None or abs(obj - bnd) > 2e-4 * max(1.0, abs(obj)):
                no_oracle += 1
                print("no oracle", key, obj, bnd)
                continue
            sg = 1.0 if key[0] in ("fixed", "sched") else -1.0  # the ReLU nets are maximized
            for k, (status, o, b, _nodes, _why, dt) in enumerate(arms):
                wall[k] += dt
                certified[key[0]][k] += status == "optimal"
                wrong = status == "infeasible"
                if b is not None:
                    checks += 1
                    wrong |= sg * b > sg * obj + 1e-6 + 2e-6 * abs(obj)
                if o is not None:
                    checks += 1
                    wrong |= sg * o < sg * bnd - 1e-5 * max(1.0, abs(obj))
                if wrong:
                    bad[k] += 1
                    print("WRONG", ("OFF", "ON")[k], key, status, o, b, "oracle", obj, bnd)
            off, on = arms
            gained += off[0] != "optimal" and on[0] == "optimal"
            lost += off[0] == "optimal" and on[0] != "optimal"
            withdrawn += bool(off[4])
            drift += not off[4] and off[:4] != on[:4]
    print(
        f"models {len(keys)} no-oracle {no_oracle} checks {checks} wrong OFF/ON {bad}\n"
        f"certified OFF/ON {certified} gained {gained} lost {lost}\n"
        f"withdrawn OFF {withdrawn}, drift on the others {drift}; "
        f"wall OFF/ON {wall[0]:.2f}/{wall[1]:.2f} s"
    )
    return 0 if checks and withdrawn else 1


if __name__ == "__main__":
    sys.exit(main())
