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
sporttournament14 24% of its node rate). A failed root LP returns no rows; a later
failure keeps the rows of the last solved LP.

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


#: ``solve_lp_warm_csc_py``'s basic-column status (``lp::basis::BASIC``).
_BASIC = 1


def _root_lp(c, A, b, lo, hi, deadline, eq=None, start=None):
    """``min c x  s.t.  A x <= b, lo <= x <= hi`` on the in-house simplex.

    ``eq = (A_eq, b_eq)`` adds equality rows (placed first, no slack). Every ``<=`` row
    gets a slack column after the ``n`` structurals, in row order. ``start`` is a basis
    of this layout, ``(col_status, basic_vars)``. Returns ``(x, objective, basis)`` on
    an optimal solve, else None.
    """
    from discopt.solvers.lp_milp_highs import INF, StdForm
    from discopt.solvers.lp_std_engine import RustEngine

    m, n = A.shape
    a_ub = sp.hstack([A, sp.identity(m, format="csr")], format="csr")
    if eq is None:
        a_std, rhs = a_ub, b
    else:
        a_eq, b_eq = eq
        a_eq = sp.hstack([sp.csr_matrix(a_eq), sp.csr_matrix((a_eq.shape[0], m))], format="csr")
        a_std, rhs = sp.vstack([a_eq, a_ub], format="csr"), np.concatenate([b_eq, b])
    xl = np.concatenate([np.where(lo <= -_SENTINEL, -INF, lo), np.zeros(m)])
    xu = np.concatenate([np.where(hi >= _SENTINEL, INF, hi), np.full(m, INF)])
    cc = np.concatenate([c, np.zeros(m)])
    tl = None if deadline is None else max(1e-3, deadline - time.perf_counter())
    engine = RustEngine()
    if start is None:
        sf = StdForm.from_arrays(cc, a_std.tocsc(), rhs, xl, xu)
        raw = engine.solve(sf, time_limit=tl, presolve=None, tight_tolerances=False)
    else:
        # Warm: the engine falls back to a cold solve on an unusable basis.
        raw = engine._solve(cc, a_std.tocsc(), rhs, xl, xu, tl, start=start)
    if raw.status != "optimal" or raw.x is None:
        return None
    x = np.asarray(raw.x, dtype=np.float64)[:n]
    basis = None
    if raw.col_status is not None and raw.basic_vars is not None:
        basis = (np.asarray(raw.col_status, np.int8), np.asarray(raw.basic_vars, np.int64))
    return x, float(c @ x), basis


def _extend_basis(basis, n_cols_before: int, k: int):
    """*basis* extended by ``k`` new ``<=`` rows whose slacks (appended as the last
    columns) are basic: the dual simplex's restart after adding violated rows."""
    if basis is None:
        return None
    cs, bv = basis
    assert cs.shape[0] == n_cols_before, (cs.shape, n_cols_before)
    new = np.arange(n_cols_before, n_cols_before + k, dtype=np.int64)
    return np.concatenate([cs, np.full(k, _BASIC, np.int8)]), np.concatenate([bv, new])


def separate_cycle_cuts(
    A,
    b,
    c,
    lo,
    hi,
    edges: dict[tuple[int, int], int],
    *,
    deadline: Optional[float] = None,
    eq=None,
) -> tuple[list[tuple[dict[int, float], float]], dict]:
    """Cycle rows ``a @ x <= r`` binding at the root LP optimum after separation.

    ``A x <= b`` over ``lo <= x <= hi`` is the real-box root relaxation and ``c`` its
    minimize-convention objective; ``eq = (A_eq, b_eq)`` adds equality rows. Each
    round re-solves warm from the last basis. Returns ``(rows, info)``; ``rows`` is
    empty when the loop did not move the bound, or the first LP failed. A later LP that fails (a
    deadline mid-solve) ends the loop at the last solved LP.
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

    got = _root_lp(c, A, b, lo, hi, deadline, eq)
    if got is None:
        info["stop"] = "no_lp"
        return [], info
    x, f, basis = got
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
        start = _extend_basis(basis, n + A.shape[0] + len(chosen) - idx.size, idx.size)
        got = _root_lp(c, sp.vstack([A, C[sel]]).tocsr(), np.concatenate([b, rhs[sel]]), lo, hi,
                       deadline, eq, start)  # fmt: skip
        if got is None:
            # Out of time (or a failed solve) mid-loop: drop this round's rows and keep
            # the last solved LP. Its rows are valid whatever the LP status, and
            # ``x`` is still that LP's optimum, so "binding at x" stays meaningful.
            del chosen[-idx.size :]
            in_lp[idx] = False
            info["rounds"] -= 1
            info["stop"] = "no_lp"
            break
        x, f_new, basis = got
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


# --- The exact binary MILP route ------------------------------------------------------

#: Share of the solve's remaining time the MILP-route separation may spend.
MILP_TIME_SHARE = 0.15


def milp_cycle_rows_enabled() -> bool:
    """``DISCOPT_MILP_CYCLE_ROWS`` -- add frustrated-cycle rows to the exact binary
    multilinear MILP reform (``binary.multilinear``) before it is solved.

    Default OFF, kept as a documented opt-in (CLAUDE.md section 5): cert-clean on
    the 132-instance MILP-route population, 2.6-3.2x faster on graphpart, but
    1.3-2.1x slower on dense edgecross/chimera graphs, where the static rows slow the
    MILP solve. What would make it the default: a measured predictor of that
    slowdown. A cut pool was tried and falsified (HiGHS takes no user cuts; the Rust
    driver with node separation lost to the HiGHS default everywhere). See
    ``docs/dev/flag-retirement-audit.md`` and ``performance-plan.md`` section 165.
    """
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_MILP_CYCLE_ROWS", default=False)


def _flat_refs(model) -> list:
    """The model's flat columns as expressions, in ``extract_lp_data`` order."""
    out: list = []
    for v in model._variables:
        if v.shape == ():
            out.append(v)
        elif len(v.shape) == 1:
            out.extend(v[k] for k in range(v.size))
        else:
            out.extend(v[np.unravel_index(k, v.shape)] for k in range(v.size))
    return out


def reform_pair_edges(reform) -> dict[tuple[int, int], int]:
    """``{(i, j): z}`` over the flat columns of a ``binary.multilinear`` reform: every
    aux column ``z`` that linearizes a product of exactly two binary-valued columns.

    Each such ``z`` takes the value ``x_i x_j`` at the extension of every original
    point (the reform's projection is exact), which is all the cycle rows need; a
    one-sided Fortet column can leave ``z`` off the product at other points of the
    reform, and those points may be cut, never the exact extension.
    """
    spec = getattr(reform, "_bml_aux_spec", None)
    n_orig = getattr(reform, "_bml_n_orig_flat", None)
    binary = getattr(reform, "_bml_binary_flat", None)
    if spec is None or n_orig is None or binary is None:
        return {}
    edges: dict[tuple[int, int], int] = {}
    for k, entry in enumerate(spec):
        if entry[0] != "z" or len(entry[1]) != 2:
            continue
        i, j = sorted(int(t) for t in entry[1])
        if i == j or i not in binary or j not in binary:
            continue
        edges.setdefault((i, j), n_orig + k)
    return edges


def add_milp_cycle_rows(reform, *, deadline: Optional[float] = None) -> dict:
    """Separate cycle rows on the LP relaxation of the exact binary MILP *reform* and
    append the binding ones to it as linear rows. Returns the separation info, with
    ``rows`` (the number added).

    Valid for the reform's optimal value: every original point extends to the reform
    with each pair column at its exact product, a point every cycle row admits.
    """
    from discopt._relax.problem_classifier import extract_lp_data
    from discopt.modeling.core import Constraint

    info: dict = {"rows": 0, "edges": 0, "stop": "no_edges"}
    edges = reform_pair_edges(reform)
    info["edges"] = len(edges)
    if not edges:
        return info
    refs = _flat_refs(reform)
    lpd = extract_lp_data(reform)
    a_eq = lpd.A_eq
    A = sp.csr_matrix(a_eq, dtype=np.float64) if sp.issparse(a_eq) else sp.csr_matrix(
        np.asarray(a_eq, dtype=np.float64))  # fmt: skip
    b = np.asarray(lpd.b_eq, dtype=np.float64).ravel()
    c = np.asarray(lpd.c, dtype=np.float64).ravel()
    lo = np.asarray(lpd.x_l, dtype=np.float64).ravel()
    hi = np.asarray(lpd.x_u, dtype=np.float64).ravel()
    n = len(refs)
    if A.shape[1] < n or c.shape[0] != A.shape[1]:
        raise RuntimeError(f"cycle rows: LP layout {A.shape} does not extend the {n} model columns")
    # The pair columns must read as aux [0, 1] columns at their flat positions.
    for (i, j), z in edges.items():
        if not (str(refs[z].name).startswith("_bml_z") and lo[z] >= 0.0 and hi[z] <= 1.0):
            raise RuntimeError(f"cycle rows: column {z} is not the pair aux of ({i}, {j})")
    rows, sep = separate_cycle_cuts(
        sp.csr_matrix((0, A.shape[1])), np.zeros(0), c, lo, hi, edges,
        deadline=deadline, eq=(A, b),
    )  # fmt: skip
    info.update(sep)
    # Report the LP bounds in the reform's minimize convention, constant included.
    const = float(getattr(lpd, "obj_const", 0.0) or 0.0)
    for key in ("bound0", "bound"):
        if info.get(key) is not None:
            info[key] = float(info[key]) + const
    for k, (coef, rhs) in enumerate(rows):
        body = None
        for j, v in sorted(coef.items()):
            if j >= n:
                raise RuntimeError(f"cycle rows: row refers to slack column {j}")
            term = v * refs[j]
            body = term if body is None else body + term
        reform._constraints.append(Constraint(body - float(rhs), "<=", 0.0, f"_cycle_row{k}"))
    info["rows"] = len(rows)
    return info
