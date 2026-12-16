"""Frustrated-cycle inequalities on the native kernel's bilinear products (#2590).

``DISCOPT_KERNEL_CYCLE_CUTS``, default OFF (CLAUDE.md section 5: bound-changing).

The kernel bounds each product ``y_ij = x_i x_j`` by its own McCormick envelope. A
set of products can satisfy every envelope while encoding contradictory relations
between the variables: at ``x = 1/2`` the envelope admits ``y_ij`` anywhere in
``[0, 1/2]``, so a triangle can read "``x_1 = x_2``, ``x_2 = x_3``, ``x_1 != x_3``".
The cycle inequalities of Barahona and Mahjoub rule that out.

The inequality
--------------
Write ``t_ij = x_i + x_j - 2 y_ij`` (for binaries, 1 when the endpoints differ). For a
simple cycle ``C`` and an odd subset ``F`` of its edges::

    sum_{e in F} (1 - t_e) + sum_{e in C \\ F} t_e >= 1.

A binary assignment disagrees on an even number of a cycle's edges, so it cannot
match the odd pattern ``F`` on every edge. For continuous ``x`` in ``[0, 1]`` with
``y_ij = x_i x_j`` exactly, draw independent Bernoulli variables with means ``x_i``:
the left side is linear in the ``y`` and ``x``, and its expectation equals its value
at ``(x, y)`` because ``E[z_i z_j] = x_i x_j`` for ``i != j``. Every outcome satisfies
the inequality, so the expectation does (Burer and Letchford, SIAM J. Optim. 20, 2009).
The rows therefore hold at every point of the original feasible set inside the root
box with each product column at its true value. The kernel only shrinks that box, so
they are valid in every node box: box-independent fixed rows.

What is admitted
----------------
- An edge is a kernel ``BlfTerm`` that is exactly ``x_i * x_j``: one column per form,
  coefficient 1, constant 0, not a square, ``i != j``. That term is the kernel's own
  product: it regenerates the term's envelope on every node box and branches on it,
  so its column is a product column, not a lifted model row.
- Both operands' root bounds lie in ``[0, 1]``.
- Cycles: triangles, and four-cycles with no chord (a chorded four-cycle's
  inequality is the sum of its two triangles' inequalities).

Separation runs on the real-box root LP (in-house simplex), keeps the most violated
rows per round, and returns only the rows binding at the final LP point, so the
node LPs do not carry dead rows (the section 152 lesson: 43 dense root rows cost
sporttournament14 24% of its node rate). Any LP failure returns no rows.

Measurement: ``docs/dev/performance-plan.md`` section 164.
"""

from __future__ import annotations

import itertools
import time
from typing import Optional

import numpy as np
import scipy.sparse as sp

#: Separation rounds; the loop also stops after ``STALL_ROUNDS`` rounds that move the
#: bound by less than the gate. Deterministic (no wall clock unless ``deadline``).
MAX_ROUNDS = 20
STALL_ROUNDS = 2
#: Most violated rows added per round.
ROWS_PER_ROUND = 100
#: Rows returned (binding at the final LP point), most violated first.
MAX_ROWS = 500
#: Cycles enumerated before the candidate set is capped (triangles first).
MAX_CYCLES = 20_000
#: A candidate is violated when ``a @ x - r`` exceeds this.
VIOLATION_TOL = 1e-6
#: A returned row is binding when its slack is at most this.
BINDING_TOL = 1e-7
#: The LP layer's "no bound" sentinel (``INF`` is 1e20).
_SENTINEL = 1e19


def kernel_cycle_cuts_enabled() -> bool:
    """``DISCOPT_KERNEL_CYCLE_CUTS`` -- separate root frustrated-cycle rows for the
    native kernel.

    Default OFF: bound-changing (CLAUDE.md section 5), behind its panel. See
    ``docs/dev/flag-retirement-audit.md`` and ``performance-plan.md`` section 164.
    """
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_KERNEL_CYCLE_CUTS", default=False)


#: Separation rounds per node for the cut pool (``SpatialTreeConfig::cut_pool_rounds``).
POOL_ROUNDS = 5


def kernel_cycle_pool_enabled() -> bool:
    """``DISCOPT_KERNEL_CYCLE_POOL`` -- hand the cycle rows to the kernel as an aging
    cut pool (``SpatialTreeConfig::cut_pool_rows``) instead of rows of every node LP.

    Read only with ``DISCOPT_KERNEL_CYCLE_CUTS`` on. ``=0`` restores the fixed-row
    form, the measured comparison in ``performance-plan.md`` section 164.
    """
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_KERNEL_CYCLE_POOL", default=True)


def unit_product_edges(
    blf_w,
    blf_a_ptr,
    blf_a_cols,
    blf_a_coeffs,
    blf_a_const,
    blf_b_ptr,
    blf_b_cols,
    blf_b_coeffs,
    blf_b_const,
    blf_square,
    lo,
    hi,
) -> dict[tuple[int, int], int]:
    """``{(i, j): w}`` (``i < j``) for each kernel ``BlfTerm`` that is ``x_i * x_j`` with
    both operands boxed in ``[0, 1]``. The first term for a pair wins."""
    edges: dict[tuple[int, int], int] = {}
    for t, w in enumerate(blf_w):
        if blf_square[t]:
            continue
        a0, a1 = blf_a_ptr[t], blf_a_ptr[t + 1]
        b0, b1 = blf_b_ptr[t], blf_b_ptr[t + 1]
        if a1 - a0 != 1 or b1 - b0 != 1:
            continue
        if blf_a_coeffs[a0] != 1.0 or blf_b_coeffs[b0] != 1.0:
            continue
        if blf_a_const[t] != 0.0 or blf_b_const[t] != 0.0:
            continue
        i, j = int(blf_a_cols[a0]), int(blf_b_cols[b0])
        if i == j or int(w) in (i, j):
            continue
        if not all(lo[k] >= 0.0 and hi[k] <= 1.0 for k in (i, j)):
            continue
        edges.setdefault((min(i, j), max(i, j)), int(w))
    return edges


def enumerate_cycles(
    edges: dict[tuple[int, int], int], max_cycles: int = MAX_CYCLES
) -> tuple[list[tuple[int, ...]], bool]:
    """Triangles, then chordless four-cycles, over ``edges``. Deterministic order.

    Returns ``(cycles, capped)``. Each cycle lists its vertices in cycle order.
    """
    adj: dict[int, set[int]] = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    nodes = sorted(adj)
    out: list[tuple[int, ...]] = []
    for a in nodes:
        for b in sorted(x for x in adj[a] if x > a):
            for d in sorted(x for x in adj[a] & adj[b] if x > b):
                out.append((a, b, d))
                if len(out) >= max_cycles:
                    return out, True
    for a in nodes:  # ``a`` is the cycle's smallest vertex; ``b < e`` its neighbours
        for b, e in itertools.combinations(sorted(x for x in adj[a] if x > a), 2):
            for d in sorted((adj[b] & adj[e]) - {a}):
                if d <= a:
                    continue
                if (min(a, d), max(a, d)) in edges or (b, e) in edges:
                    continue  # a chord: implied by the two triangles
                out.append((a, b, d, e))
                if len(out) >= max_cycles:
                    return out, True
    return out, False


def cycle_inequalities(
    edges: dict[tuple[int, int], int], cycle: tuple[int, ...]
) -> list[tuple[dict[int, float], float]]:
    """Every odd-``F`` inequality on ``cycle``, as ``(a, r)`` meaning ``a @ x <= r``.

    Raises ``ValueError`` on an open path, a repeated vertex or a missing edge: a row
    built from those is not a cycle inequality and need not be valid.
    """
    k = len(cycle)
    if k < 3 or len(set(cycle)) != k:
        raise ValueError(f"not a simple cycle: {cycle}")
    es = [(min(cycle[i], cycle[(i + 1) % k]), max(cycle[i], cycle[(i + 1) % k])) for i in range(k)]
    for e in es:
        if e not in edges:
            raise ValueError(f"cycle {cycle} has no product column for edge {e}")
    rows = []
    for size in range(1, k + 1, 2):
        for F in itertools.combinations(range(k), size):
            if len(F) % 2 != 1:  # pragma: no cover - range step guarantees odd
                raise AssertionError("even F")
            coef: dict[int, float] = {}
            const = 0.0
            for idx, (a, b) in enumerate(es):
                s = -1.0 if idx in F else 1.0  # (1 - t_e) on F, t_e off it
                if idx in F:
                    const += 1.0
                coef[a] = coef.get(a, 0.0) + s
                coef[b] = coef.get(b, 0.0) + s
                y = edges[(a, b)]
                coef[y] = coef.get(y, 0.0) - 2.0 * s
            # const + coef @ x >= 1   <=>   -coef @ x <= const - 1
            rows.append(({j: -v for j, v in sorted(coef.items()) if v != 0.0}, const - 1.0))
    return rows


def _root_lp(c, A, b, lo, hi, deadline):
    """``min c x  s.t.  A x <= b, lo <= x <= hi`` on the in-house simplex, or None."""
    from discopt.solvers.lp_milp_highs import INF, StdForm
    from discopt.solvers.lp_std_engine import RustEngine

    m, n = A.shape
    a_std = sp.hstack([A, sp.identity(m, format="csr")], format="csc")
    xl = np.concatenate([np.where(lo <= -_SENTINEL, -INF, lo), np.zeros(m)])
    xu = np.concatenate([np.where(hi >= _SENTINEL, INF, hi), np.full(m, INF)])
    sf = StdForm.from_arrays(np.concatenate([c, np.zeros(m)]), a_std, b, xl, xu)
    tl = None if deadline is None else max(1e-3, deadline - time.perf_counter())
    raw = RustEngine().solve(sf, time_limit=tl, presolve=None, tight_tolerances=False)
    if raw.status != "optimal" or raw.x is None:
        return None
    x = np.asarray(raw.x, dtype=np.float64)[:n]
    return x, float(c @ x)


def separate_cycle_cuts(
    A,
    b,
    c,
    lo,
    hi,
    edges: dict[tuple[int, int], int],
    *,
    deadline: Optional[float] = None,
) -> tuple[list[tuple[dict[int, float], float]], dict]:
    """Cycle rows ``a @ x <= r`` binding at the root LP optimum after separation.

    ``A x <= b`` over ``lo <= x <= hi`` is the real-box root relaxation and ``c`` its
    minimize-convention objective. Returns ``(rows, info)``; ``rows`` is empty when the
    loop did not move the bound or any LP failed.
    """
    info: dict = {"cycles": 0, "capped": False, "rounds": 0, "stop": "scope"}
    info.update(bound0=None, bound=None, candidates=0)
    if not edges:
        return [], info
    cycles, capped = enumerate_cycles(edges)
    info.update(cycles=len(cycles), capped=capped)
    cand = [row for cyc in cycles for row in cycle_inequalities(edges, cyc)]
    info["candidates"] = len(cand)
    if not cand:
        return [], info
    A = sp.csr_matrix(A, dtype=np.float64)
    n = A.shape[1]
    b = np.asarray(b, dtype=np.float64).ravel()
    c = np.asarray(c, dtype=np.float64).ravel()
    lo = np.asarray(lo, dtype=np.float64).ravel()
    hi = np.asarray(hi, dtype=np.float64).ravel()
    ri, ci, vv = [], [], []
    for k, (coef, _) in enumerate(cand):
        for j, v in coef.items():
            ri.append(k)
            ci.append(j)
            vv.append(v)
    C = sp.csr_matrix((vv, (ri, ci)), shape=(len(cand), n))
    rhs = np.array([r for _, r in cand], dtype=np.float64)

    got = _root_lp(c, A, b, lo, hi, deadline)
    if got is None:
        info["stop"] = "no_lp"
        return [], info
    x, f = got
    info["bound0"] = info["bound"] = f
    chosen: list[int] = []
    in_lp = np.zeros(len(cand), dtype=bool)
    stalled = 0
    info["stop"] = "rounds"
    for _ in range(MAX_ROUNDS):
        if deadline is not None and time.perf_counter() >= deadline:
            info["stop"] = "deadline"
            break
        viol = C @ x - rhs
        viol[in_lp] = -np.inf
        idx = np.flatnonzero(viol > VIOLATION_TOL)
        if idx.size == 0:
            info["stop"] = "none_violated"
            break
        # Most violated first; ties by candidate index (deterministic).
        idx = idx[np.lexsort((idx, -viol[idx]))][:ROWS_PER_ROUND]
        chosen.extend(int(k) for k in idx)
        in_lp[idx] = True
        info["rounds"] += 1
        sel = np.array(chosen)
        got = _root_lp(c, sp.vstack([A, C[sel]]).tocsr(), np.concatenate([b, rhs[sel]]), lo, hi,
                       deadline)  # fmt: skip
        if got is None:
            info["stop"] = "no_lp"
            return [], info
        x, f_new = got
        gate = 1e-6 * max(1.0, abs(f_new))
        stalled = stalled + 1 if f_new - f <= gate else 0
        f = f_new
        info["bound"] = f
        if stalled >= STALL_ROUNDS:
            info["stop"] = "stall"
            break
    if not chosen or info["bound"] - info["bound0"] <= 1e-6 * max(1.0, abs(info["bound0"])):
        return [], info
    sel = np.array(chosen)
    slack = rhs[sel] - C[sel] @ x
    keep = sel[slack <= BINDING_TOL][:MAX_ROWS]
    return [cand[int(k)] for k in keep], info
