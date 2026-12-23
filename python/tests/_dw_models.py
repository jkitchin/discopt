"""Models of the #2793 Dantzig-Wolfe tests: classical families, random MIPs, one MINLP."""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np

INF = 1e20


def bin_packing(seed=0, n=8, K=None, C=100, equality=True):
    r = np.random.default_rng(seed)
    w = r.integers(20, 70, n).astype(float)
    K = K or n
    m = dm.Model(f"bp{seed}")
    x, y = m.binary("x", shape=(n, K)), m.binary("y", shape=(K,))
    for i in range(n):
        e = dm.sum(x[i, :])
        m.subject_to(e == 1 if equality else e >= 1, name=f"assign_{i}")
    for k in range(K):
        m.subject_to(sum(w[i] * x[i, k] for i in range(n)) <= C * y[k], name=f"cap_{k}")
    m.minimize(dm.sum(y))
    return m


def gap(seed=0, agents=3, jobs=9, maximize=False):
    r = np.random.default_rng(seed)
    a = r.integers(5, 26, (agents, jobs)).astype(float)
    c = r.integers(10, 51, (agents, jobs)).astype(float)
    b = np.floor(0.85 * a.sum(1) / agents)
    m = dm.Model(f"gap{seed}")
    x = m.binary("x", shape=(agents, jobs))
    for j in range(jobs):
        m.subject_to(dm.sum(x[:, j]) == 1, name=f"assign_{j}")
    for i in range(agents):
        m.subject_to(sum(a[i, j] * x[i, j] for j in range(jobs)) <= b[i], name=f"cap_{i}")
    e = sum(c[i, j] * x[i, j] for i in range(agents) for j in range(jobs))
    (m.maximize if maximize else m.minimize)(e)
    return m


def cutting_stock(seed=0, n=3, W=100):
    r = np.random.default_rng(seed)
    w, d = np.sort(r.integers(18, 60, n)).astype(float), r.integers(1, 5, n).astype(float)
    K = int(np.ceil(d @ w / W * 1.6)) + 1
    m = dm.Model(f"cs{seed}")
    x, y = m.integer("x", shape=(n, K), lb=0, ub=5), m.binary("y", shape=(K,))
    for i in range(n):
        m.subject_to(dm.sum(x[i, :]) >= d[i], name=f"demand_{i}")
    for k in range(K):
        m.subject_to(sum(w[i] * x[i, k] for i in range(n)) <= W * y[k], name=f"cap_{k}")
    m.minimize(dm.sum(y))
    return m


def lot_sizing(seed=0, P=3, T=4):
    r = np.random.default_rng(seed)
    d, st = r.integers(5, 30, (P, T)).astype(float), r.integers(20, 80, P).astype(float)
    h, top = r.uniform(0.5, 2, P), float(d.sum())
    m = dm.Model(f"ls{seed}")
    q = m.continuous("q", shape=(P, T), lb=0, ub=top)
    s = m.continuous("s", shape=(P, T), lb=0, ub=top)
    y = m.binary("y", shape=(P, T))
    cap = 1.5 * d.sum(0).max()
    for t in range(T):
        m.subject_to(sum(q[p, t] + 5 * y[p, t] for p in range(P)) <= cap, name=f"cap_{t}")
    for p in range(P):
        for t in range(T):
            m.subject_to((s[p, t - 1] if t else 0) + q[p, t] - s[p, t] == d[p, t], name=f"b{p}_{t}")
            m.subject_to(q[p, t] <= d[p].sum() * y[p, t], name=f"setup{p}_{t}")
    m.minimize(sum(st[p] * y[p, t] + h[p] * s[p, t] for p in range(P) for t in range(T)))
    return m


def random_mip(seed=0, B=3, n=4, mc=3):
    """Random blocks, coupling rows of every sense, columns outside the blocks, sometimes
    identical blocks and unbounded columns."""
    r = np.random.default_rng(seed)
    m = dm.Model(f"rm{seed}")
    ident = r.random() < 0.4
    xs, ys, link, data, e = [], [], [], None, 0
    for b in range(B):
        lo = 0 if ident else int(r.integers(-1, 1))
        xs.append(m.integer(f"x{b}", shape=(n,), lb=lo, ub=3))
        hi = 5 if (ident or r.random() < 0.8) else INF
        ys.append(m.continuous(f"y{b}", shape=(2,), lb=0, ub=hi))
        if data is None or not ident:
            data = (
                r.integers(-3, 8, (2, n)).astype(float),
                r.integers(4, 14, 2).astype(float),
                r.integers(0, 3, 2).astype(float),
                r.integers(-9, 10, n).astype(float),
                r.integers(0, 6, 2) + 0.5,
                r.integers(-3, 6, (mc, n)).astype(float),
                r.integers(0, 3, (mc, 2)).astype(float),
            )
        A, rhs, g, c, cy, Ac, Gc = data
        for i in range(2):
            lhs = sum(A[i, j] * xs[b][j] for j in range(n)) - g[i] * ys[b][i]
            m.subject_to(lhs <= rhs[i], name=f"blk_{b}_{i}")
        e = e + sum(c[j] * xs[b][j] for j in range(n)) + cy[0] * ys[b][0] + cy[1] * ys[b][1]
        link.append((Ac, Gc))
    s = m.integer("s", shape=(2,), lb=0, ub=4) if r.random() < 0.5 else None
    for i in range(mc):
        lhs = sum(link[b][0][i, j] * xs[b][j] for b in range(B) for j in range(n))
        lhs = lhs + sum(link[b][1][i, j] * ys[b][j] for b in range(B) for j in range(2))
        if s is not None:
            lhs = lhs - float(r.integers(1, 3)) * s[i % 2]
        q, rh = r.random(), float(r.integers(4, 14))
        con = lhs <= rh if q < 0.6 else (lhs >= rh - 6 if q < 0.8 else lhs == rh)
        m.subject_to(con, name=f"link_{i}")
        m.mark_coupling(f"link_{i}")
    if s is not None:
        e = e + 2.5 * s[0] + 3 * s[1]
    m.minimize(e)
    return m


def nonconvex_blocks(seed=0, B=2):
    """Blocks with a bilinear row, an on/off binary and a quadratic cost."""
    r = np.random.default_rng(seed)
    m = dm.Model(f"nl{seed}")
    xs, e = [], 0
    for b in range(B):
        x, z = m.continuous(f"x{b}", shape=(2,), lb=0, ub=4), m.binary(f"z{b}")
        xs.append(x)
        m.subject_to(x[0] * x[1] <= float(r.uniform(1, 5)), name=f"bil_{b}")
        m.subject_to(x[0] + x[1] <= 6 * z, name=f"on_{b}")
        p = [float(v) for v in r.uniform(0.5, 2, 2)]
        e = e + float(r.uniform(1, 4)) * z - p[0] * x[0] - p[1] * x[1] + 0.2 * x[0] ** 2
    m.subject_to(sum(x[0] + x[1] for x in xs) <= float(r.uniform(4, 6)), name="res")
    m.mark_coupling("res")
    m.minimize(e)
    return m


def routing(seed=0, n=8, K=3, windows=False):
    """Three-index CVRP (load variables) or VRPTW (time variables), and its RouteOracle."""
    from discopt.decomposition.dantzig_wolfe.routing import RouteOracle, flat_columns

    r = np.random.default_rng(seed)
    xy = r.integers(0, 100, (n, 2)).astype(float)
    dem = r.integers(3, 12, n).astype(float)
    dem[0] = 0
    Q = float(np.ceil(dem.sum() / (K - 1) + 3))
    d = np.round(np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)))
    m = dm.Model(f"vrp{seed}")
    ub = np.broadcast_to(1.0 - np.eye(n), (K, n, n)).copy()
    x = m.binary("x", shape=(K, n, n))
    if windows:
        a = r.integers(0, 150, n).astype(float)
        win = np.c_[a, a + r.integers(40, 120, n)]
        win[0] = [0, 500]
        ub[:, (win[:, :1] + d > win[None, :, 1])] = 0.0
        v = m.continuous(
            "t", shape=(K, n), lb=np.tile(win[:, 0], (K, 1)), ub=np.tile(win[:, 1], (K, 1))
        )
    else:
        v = m.continuous("u", shape=(K, n), lb=np.tile(dem, (K, 1)), ub=Q)
    x.ub = ub
    for i in range(1, n):
        m.subject_to(dm.sum(x[:, i, :]) == 1, name=f"visit_{i}")
    for k in range(K):
        m.subject_to(dm.sum(x[k, 0, 1:]) <= 1, name=f"start_{k}")
        for i in range(n):
            m.subject_to(
                sum(x[k, i, j] - x[k, j, i] for j in range(n) if j != i) == 0, name=f"f{k}_{i}"
            )
            for j in range(1, n):
                if i == j or ub[k, i, j] == 0:
                    continue
                if windows:
                    big = max(0.0, win[i, 1] + d[i, j] - win[j, 0])
                    m.subject_to(v[k, j] >= v[k, i] + d[i, j] - big * (1 - x[k, i, j]))
                elif i:
                    m.subject_to(v[k, j] >= v[k, i] + dem[j] - Q * (1 - x[k, i, j]))
        if windows:
            load = sum(dem[i] * x[k, i, j] for i in range(1, n) for j in range(n) if i != j)
            m.subject_to(load <= Q, name=f"cap_{k}")
    m.minimize(sum(d[i, j] * dm.sum(x[:, i, j]) for i in range(n) for j in range(n) if i != j))
    if windows:
        kw = dict(travel=d, windows=win, time_columns=flat_columns(v))
    else:
        kw = dict(load_columns=flat_columns(v))
    return m, RouteOracle(flat_columns(x), demand=dem, capacity=Q, **kw)
