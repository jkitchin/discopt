"""#2793: the classical branch-and-price test sets, Dantzig-Wolfe against the default solve.

Families: OR-Library GAP (``gap*.txt``, maximization) and bin packing (``binpack1.txt``,
first items of each instance), generated cutting stock and capacitated lot sizing, and
CVRPLIB / Solomon routing (first customers of each file). Each instance runs in every arm
back to back, in a rotated order and one process per solve, ``--reps`` times. One JSON line
per solve; the summary gives certified counts, median time over solved, total wall and the
per-instance spread, and fails when two certified arms disagree or a bound crosses the best
certified optimum:

    python discopt_benchmarks/scripts/dw_classical_panel.py OUT.jsonl --data DIR \
        [--families gap,binpack,cutstock,lotsize,cvrp,vrptw] [--arms default,dw,scip] \
        [--time-limit 10] [--reps 1] [--count 4]
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import multiprocessing as mp
import os
import statistics
import sys
import tempfile
import time

import numpy as np


def _gap(data, count):
    import discopt.modeling as dm

    def build(path, which):
        t = [int(v) for v in open(path).read().split()]
        pos = 1
        for _ in range(which + 1):
            m, n = t[pos : pos + 2]
            c = np.array(t[pos + 2 : pos + 2 + m * n], float).reshape(m, n)
            a = np.array(t[pos + 2 + m * n : pos + 2 + 2 * m * n], float).reshape(m, n)
            b = t[pos + 2 + 2 * m * n : pos + 2 + 2 * m * n + m]
            pos += 2 + 2 * m * n + m
        mod = dm.Model("gap")
        x = mod.binary("x", shape=(m, n))
        for j in range(n):
            mod.subject_to(dm.sum(x[:, j]) == 1)
        for i in range(m):
            mod.subject_to(sum(a[i, j] * x[i, j] for j in range(n)) <= b[i])
        mod.maximize(sum(c[i, j] * x[i, j] for i in range(m) for j in range(n)))
        return mod, []

    files = sorted(
        glob.glob(os.path.join(data, "gap", "gap[0-9]*.txt")),
        key=lambda p: int("".join(ch for ch in os.path.basename(p) if ch.isdigit())),
    )
    for p in files[:: max(1, len(files) // count)][:count]:
        yield os.path.basename(p)[:-4] + "_1", lambda p=p: build(p, 0)


def _packing(w, C, K, demand=None):
    import discopt.modeling as dm

    n = len(w)
    m = dm.Model("pack")
    x = m.binary("x", shape=(n, K)) if demand is None else m.integer("x", (n, K), lb=0, ub=20)
    y = m.binary("y", shape=(K,))
    for i in range(n):
        e = dm.sum(x[i, :])
        m.subject_to(e == 1 if demand is None else e >= float(demand[i]))
    for k in range(K):
        m.subject_to(sum(float(w[i]) * x[i, k] for i in range(n)) <= float(C) * y[k])
    m.minimize(dm.sum(y))
    return m, []


def _first_fit(w, C):
    bins = []
    for v in sorted(w, reverse=True):
        for k, r in enumerate(bins):
            if r >= v:
                bins[k] -= v
                break
        else:
            bins.append(C - v)
    return len(bins)


def _binpack(data, count):
    lines = open(os.path.join(data, "gap", "binpack1.txt")).read().split("\n")
    pos = 1
    for q in range(count):
        C, n, _ = (int(float(v)) for v in lines[pos + 1].split())
        w = [float(v) for v in lines[pos + 2 : pos + 2 + n]]
        pos += 2 + n
        size = 20 + 10 * (q % 3)
        w = w[:size]
        yield f"u120_{q:02d}_first{size}", lambda w=w, C=C: _packing(w, C, _first_fit(w, C))


def _cutstock(data, count):
    for s in range(count):
        r = np.random.default_rng(1000 + s)
        n = 5 + s % 4
        w, d = r.integers(150, 500, n), r.integers(2, 9, n)
        K = _first_fit([v for v, k in zip(w, d) for _ in range(k)], 1000)
        yield f"cs_{s}_n{n}", lambda w=w, d=d, K=K: _packing(w, 1000, K, d)


def _lotsize(data, count):
    import discopt.modeling as dm

    def build(s, P, T):
        r = np.random.default_rng(2000 + s)
        d = r.integers(5, 40, (P, T)).astype(float)
        st, h = r.integers(50, 300, P).astype(float), r.uniform(0.5, 2, P)
        top = float(d.sum())
        m = dm.Model("clsp")
        q = m.continuous("q", shape=(P, T), lb=0, ub=top)
        i = m.continuous("s", shape=(P, T), lb=0, ub=top)
        y = m.binary("y", shape=(P, T))
        cap = float(np.ceil(1.15 * np.max(np.cumsum(d.sum(0)) / np.arange(1, T + 1))))
        for t in range(T):
            m.subject_to(dm.sum(q[:, t]) <= cap)
        for p in range(P):
            for t in range(T):
                m.subject_to((i[p, t - 1] if t else 0) + q[p, t] - i[p, t] == d[p, t])
                m.subject_to(q[p, t] <= min(cap, float(d[p, t:].sum())) * y[p, t])
        m.minimize(sum(st[p] * y[p, t] + h[p] * i[p, t] for p in range(P) for t in range(T)))
        return m, []

    for s in range(count):
        P, T = 4 + 2 * (s % 3), 8
        yield f"clsp_{s}_{P}x{T}", lambda s=s, P=P, T=T: build(s, P, T)


def _routing(xy, dem, Q, K, d, win=None, serv=None):
    """Three-index model: load (CVRP) or time (VRPTW) variables."""
    import discopt.modeling as dm
    from discopt.decomposition.dantzig_wolfe.routing import RouteOracle, flat_columns

    n = len(dem)
    m = dm.Model("vrp")
    ub = np.broadcast_to(1.0 - np.eye(n), (K, n, n)).copy()
    x = m.binary("x", shape=(K, n, n))
    if win is None:
        v = m.continuous("u", shape=(K, n), lb=np.tile(dem, (K, 1)), ub=float(Q))
    else:
        ub[:, (win[:, :1] + serv[:, None] + d > win[None, :, 1])] = 0.0
        lo, hi = np.tile(win[:, 0], (K, 1)), np.tile(win[:, 1], (K, 1))
        v = m.continuous("t", shape=(K, n), lb=lo, ub=hi)
    x.ub = ub
    for i in range(1, n):
        m.subject_to(dm.sum(x[:, i, :]) == 1)
    for k in range(K):
        m.subject_to(dm.sum(x[k, 0, 1:]) <= 1)
        for i in range(n):
            m.subject_to(sum(x[k, i, j] - x[k, j, i] for j in range(n) if j != i) == 0)
            for j in range(1, n):
                if i == j or ub[k, i, j] == 0:
                    continue
                if win is not None:
                    step = serv[i] + d[i, j]
                    big = max(0.0, float(win[i, 1] + step - win[j, 0]))
                    m.subject_to(v[k, j] >= v[k, i] + step - big * (1 - x[k, i, j]))
                elif i:
                    m.subject_to(v[k, j] >= v[k, i] + dem[j] - float(Q) * (1 - x[k, i, j]))
        if win is not None:
            m.subject_to(
                sum(dem[i] * x[k, i, j] for i in range(1, n) for j in range(n) if i != j) <= Q
            )
    m.minimize(sum(d[i, j] * dm.sum(x[:, i, j]) for i in range(n) for j in range(n) if i != j))
    cols = {"load_columns" if win is None else "time_columns": flat_columns(v)}
    if win is not None:
        cols.update(travel=d, windows=win, service=serv)
    return m, [RouteOracle(flat_columns(x), demand=dem, capacity=float(Q), **cols)]


def _cvrp(data, count):
    def build(path, size):
        t = open(path).read().split("\n")
        at = {ln.split()[0].rstrip(":"): i for i, ln in enumerate(t) if ln.strip()}
        Q = int(t[at["CAPACITY"]].split(":")[1])
        full = int(t[at["DIMENSION"]].split(":")[1])
        n = min(size, full)
        c0, d0 = at["NODE_COORD_SECTION"] + 1, at["DEMAND_SECTION"] + 1
        xy = np.array([[float(v) for v in t[c0 + i].split()[1:]] for i in range(n)])
        dem = np.array([float(t[d0 + i].split()[1]) for i in range(n)])
        dist = np.round(np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)))
        K = int(np.ceil(dem.sum() / Q))
        while _first_fit(dem[1:].tolist(), Q) > K:
            K += 1
        return _routing(xy, dem, Q, K, dist)

    jobs = [("P-n16-k8", 16), ("A-n32-k5", 16), ("B-n31-k5", 16), ("X-n101-k25", 21)]
    for name, size in jobs[:count]:
        path = os.path.join(data, "vrp", name + ".vrp")
        yield f"{name}_first{size}", lambda path=path, size=size: build(path, size)


def _vrptw(data, count):
    def build(path, n, K):
        rows = [ln.split() for ln in open(path) if len(ln.split()) == 7][-101:]
        t = np.array(rows[: n + 1], float)
        xy = t[:, 1:3]
        d = np.floor(np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) * 10 + 1e-9) / 10
        return _routing(xy, t[:, 3], 200, K, d, t[:, 4:6], t[:, 6])

    jobs = [("s_R101", 15, 6), ("s_C101", 15, 3), ("s_RC101", 15, 3), ("s_R102", 15, 5)]
    for name, n, K in jobs[:count]:
        path = os.path.join(data, "vrp", name + ".txt")
        yield f"{name[2:]}_{n}", lambda path=path, n=n, K=K: build(path, n, K)


FAMILIES = dict(
    gap=_gap, binpack=_binpack, cutstock=_cutstock, lotsize=_lotsize, cvrp=_cvrp, vrptw=_vrptw
)


def _scip(model, limit):
    from pyscipopt import Model as Scip

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.mps")
        model.to_mps(path)
        s = Scip()
        s.hideOutput()
        s.readProblem(path)
        s.setParam("limits/time", limit)
        s.setParam("limits/gap", 1e-4)
        t = time.perf_counter()
        s.optimize()
        wall = time.perf_counter() - t
        obj = s.getObjVal() if s.getNSols() else None
        ok = s.getStatus() in ("optimal", "gaplimit", "infeasible")
        return dict(status=s.getStatus(), certified=ok, objective=obj, bound=s.getDualbound()), wall


def _run(build, arm, limit, options, q):
    model, oracles = build()
    if arm == "scip":
        out, wall = _scip(model, limit)
    else:
        t = time.perf_counter()
        kw = {}
        if arm.startswith("dw"):
            opts = dict(options, oracles=oracles)
            if arm == "dw_rank1":
                opts["rank1_cuts"] = True
            elif arm.startswith("dw_"):
                opts["stabilization"] = arm[3:]
            kw = dict(decomposition="dantzig_wolfe", dantzig_wolfe_options=opts)
        r = model.solve(time_limit=limit, gap_tolerance=1e-4, **kw)
        wall = time.perf_counter() - t
        out = dict(
            status=r.status,
            certified=bool(r.gap_certified),
            objective=r.objective,
            bound=r.bound,
            nodes=r.node_count,
        )
        dw = (r.solver_stats or {}).get("dantzig_wolfe")
        if dw:
            keep = ("rounds", "root_rounds", "root_bound", "rank1_cuts", "misprices", "columns")
            out["dw"] = {k: dw[k] for k in keep}
    q.put(dict(out, wall=wall))


def solve_one(build, arm, limit, options):
    """One solve in its own process, killed well after its limit."""
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_run, args=(build, arm, limit, options, q))
    p.start()
    t0 = time.time()
    out = None
    while out is None and time.time() - t0 < 3 * limit + 60:
        try:
            out = q.get(timeout=1.0)
        except Exception:  # noqa: BLE001 - queue.Empty: poll, and notice a dead child
            if not p.is_alive() and q.empty():
                break
    if p.is_alive():
        p.terminate()
    p.join()
    return out or dict(status="crash_or_hang", certified=False, objective=None, bound=None)


def summarize(rows):
    """Print the table; return the number of contradictions."""
    bad = 0
    by = collections.defaultdict(list)
    for r in rows:
        by[r["family"], r["name"]].append(r)
    for key, group in by.items():
        cert = [r["objective"] for r in group if r["certified"] and r["objective"] is not None]
        if not cert:
            continue
        ref, sign = cert[0], -1.0 if key[0] == "gap" else 1.0
        tol = 2e-4 * max(1.0, abs(ref))
        for r in group:
            wrong = r["certified"] and (r["objective"] is None or abs(r["objective"] - ref) > tol)
            crossed = r["bound"] is not None and sign * (r["bound"] - ref) > tol
            if wrong or crossed:
                bad += 1
                print("CONTRADICTION", key, r["arm"], r, "reference", ref)
    print(f"{'family':9} {'arm':12} {'certified':>10} {'median s':>9} {'total s':>8} {'spread':>7}")
    pairs = sorted({(r["family"], r["arm"]) for r in rows})
    for fam, arm in pairs + [("all", a) for a in sorted({p[1] for p in pairs})]:
        g = [r for r in rows if r["arm"] == arm and fam in (r["family"], "all")]
        ok = [r["wall"] for r in g if r["certified"]]
        reps = collections.defaultdict(list)
        for r in g:
            if "wall" in r:
                reps[r["family"], r["name"]].append(r["wall"])
        sd = [statistics.stdev(v) for v in reps.values() if len(v) > 1]
        med = f"{statistics.median(ok):9.2f}" if ok else f"{'-':>9}"
        total = sum(r.get("wall", 0.0) for r in g)
        spread = f"{statistics.mean(sd):7.2f}" if sd else f"{'-':>7}"
        print(f"{fam:9} {arm:12} {len(ok):>4}/{len(g):<5} {med} {total:8.1f} {spread}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--data", required=True)
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--arms", default="default,dw,scip")
    ap.add_argument("--time-limit", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--options", type=json.loads, default={})
    a = ap.parse_args()
    import discopt

    print("discopt", discopt.__file__, "load", os.getloadavg(), flush=True)
    arms, rows = a.arms.split(","), []
    with open(a.out, "w") as fh:
        for fam in a.families.split(","):
            for t, (name, build) in enumerate(FAMILIES[fam](a.data, a.count)):
                for rep in range(a.reps):
                    k = (t + rep) % len(arms)
                    for arm in arms[k:] + arms[:k]:
                        r = solve_one(build, arm, a.time_limit, a.options)
                        rows.append(dict(family=fam, name=name, arm=arm, rep=rep, **r))
                        fh.write(json.dumps(rows[-1]) + "\n")
                        fh.flush()
                        print(
                            fam,
                            name,
                            arm,
                            r["status"],
                            r["objective"],
                            r["bound"],
                            round(r.get("wall", -1), 2),
                            r.get("dw", ""),
                            flush=True,
                        )
    bad = summarize(rows)
    print("load", os.getloadavg(), "executed solves:", len(rows), "contradictions:", bad)
    sys.exit(0 if rows and not bad else 1)


if __name__ == "__main__":
    main()
