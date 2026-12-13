"""Root MILP cuts for the native spatial kernel (``DISCOPT_KERNEL_ROOT_MILP_CUTS``).

The native kernel (``crates/discopt-core/src/bnb/spatial_tree.rs``) separates no MILP
cuts: its only cutting planes are the convex-quadratic and norm outer approximations.
On integer models whose root gap to SCIP is what SCIP's aggregation/c-MIR and Gomory
separators close (tln5/tln6, the crudeoil pooling models, sporttournament14, the
carton models), the kernel then pays for that gap in nodes. Parity phase 4
(``docs/dev/performance-plan.md`` section 152) measured it.

This module runs a few rounds of discopt's own graduated root separators -- c-MIR,
lifted cover and GMI from ``solvers/_root_cuts.py`` (the NLP-BB root-cut stage, #781)
-- on the kernel's **real-box** root relaxation, and returns the violated cuts. The
producer appends them to the spec's box-independent fixed rows.

Why the cuts are valid at every node
------------------------------------
The real-box relaxation ``A x <= b, lo <= x <= hi`` holds at every point of the
original feasible set inside the root box ``[lo, hi]``, with each lifted column at
its true value. The integer columns are integral there. Every cut is derived from
that row system, those bounds and integrality only, so it holds at every such point
too. The kernel only ever shrinks the root box, so the cut is valid in every node box
it visits. It is not a node-local cut.

Scope
-----
- The model needs at least one integer column; a continuous model has nothing to
  round.
- The separators are dense, so the row system must fit ``_MAX_DENSE_ENTRIES``
  (rows x (columns + rows)). A larger one declines, and the spec is unchanged.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import scipy.sparse as sp

#: Separation rounds. Deterministic: the loop also stops on a stall (below), never on
#: a wall clock unless the caller's ``deadline`` passes (parity phase 2, section 150:
#: no wall-clock rules in the solve path).
MAX_ROUNDS = 30
#: Stop after this many consecutive rounds that move the bound by less than the gate.
STALL_ROUNDS = 2
#: Dense ``rows x (cols + rows)`` limit for the in-house LP and the separators.
_MAX_DENSE_ENTRIES = 15_000_000
#: The column bound the LP layer uses for "no bound" (``INF`` sentinel, 1e20).
_SENTINEL = 1e19


def kernel_root_milp_cuts_enabled() -> bool:
    """``DISCOPT_KERNEL_ROOT_MILP_CUTS`` -- separate root MILP cuts for the native kernel.

    Default OFF: bound-changing (CLAUDE.md section 5), behind its panel. See
    ``docs/dev/flag-retirement-audit.md`` and ``performance-plan.md`` section 152.
    """
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_KERNEL_ROOT_MILP_CUTS", default=False)


class _Root:
    """The minimal root-LP description ``_root_cuts._solve_lp_rust`` reads."""

    def __init__(self, c, lb, ub, is_int):
        self.n = int(c.shape[0])
        self.c, self.sense_max = c, False
        self.lb, self.ub, self.is_int = lb, ub, is_int
        self.A_eq, self.b_eq = np.zeros((0, self.n)), np.zeros(0)


def separate_kernel_root_cuts(
    A,
    b,
    c,
    lo,
    hi,
    is_int,
    *,
    deadline: Optional[float] = None,
    max_rounds: int = MAX_ROUNDS,
) -> tuple[list[tuple[np.ndarray, float]], dict]:
    """Cuts ``a @ x <= r`` valid for ``{A x <= b, lo <= x <= hi, x_j integer for is_int}``.

    ``c`` is the (minimize-convention) objective. Returns ``(cuts, info)``: the cuts
    binding at the final root LP optimum (the others are dropped so the kernel's node
    LPs do not carry dead rows), and ``info`` with the LP bound before and after, the
    rounds run and why the loop stopped. ``cuts`` is empty when the loop did not move
    the bound.
    """
    from discopt._relax.cmir_cuts import separate_cmir
    from discopt._relax.cover_cuts import separate_cover_cuts
    from discopt.solvers import _root_cuts as rc

    info: dict = {"rounds": 0, "stop": "scope", "bound0": None, "bound": None}
    is_int = np.asarray(is_int, dtype=bool)
    if not is_int.any():
        return [], info
    A = sp.csr_matrix(A, dtype=np.float64)
    m, n = A.shape
    if m == 0 or m * (n + m) > _MAX_DENSE_ENTRIES:
        return [], info
    c = np.asarray(c, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    lo = np.asarray(lo, dtype=np.float64).ravel()
    hi = np.asarray(hi, dtype=np.float64).ravel()
    # The sentinel is "no bound": the separators must see it as infinite, or c-MIR
    # complements against a bound the column does not have (#2262).
    lb = np.where(lo <= -_SENTINEL, -np.inf, lo)
    ub = np.where(hi >= _SENTINEL, np.inf, hi)
    is_bin = is_int & (lb == 0.0) & (ub == 1.0)
    A_le = A.toarray()
    root = _Root(c, lb, ub, is_int)

    def _deadline_passed() -> bool:
        return deadline is not None and time.perf_counter() >= deadline

    def _lp(a_ub, b_ub):
        tl = None
        if deadline is not None:
            tl = max(1e-3, deadline - time.perf_counter())
        return rc._solve_lp_rust(root, a_ub, b_ub, tl)

    got = _lp(A_le, b)
    if got is None:
        info["stop"] = "no_lp"
        return [], info
    x, duals, h = got
    bound0 = float(c @ x)
    info["bound0"] = info["bound"] = bound0
    gate = 1e-6 * max(1.0, abs(bound0))
    cuts_a: list[np.ndarray] = []
    cuts_b: list[float] = []
    pool = rc._CutPool()
    bound, stalled = bound0, 0
    info["stop"] = "rounds"
    for _ in range(max_rounds):
        if _deadline_passed():
            info["stop"] = "deadline"
            break
        info["rounds"] += 1
        a_all = np.vstack([A_le] + ([np.array(cuts_a)] if cuts_a else []))
        b_all = np.concatenate([b] + ([np.array(cuts_b)] if cuts_b else []))
        cands = list(
            separate_cmir(
                a_all, b_all, x, lb, ub, is_int, max_cuts=rc.MAX_CUTS_PER_FAMILY, duals=duals
            )
        )
        for cover, rhs in separate_cover_cuts(a_all, b_all, x, is_bin, max_cuts=32, lb=lb, ub=ub):
            a = np.zeros(n)
            a[list(cover)] = 1.0
            cands.append((a, float(rhs)))
        cands += rc.separate_gmi(
            root,  # type: ignore[arg-type]  # duck-typed _RootLP
            h,
            x,
            a_all,
            b_all,
        )
        for a, r in cands:
            a = np.asarray(a, dtype=np.float64)
            if np.all(np.isfinite(a)) and np.isfinite(r) and a @ x - float(r) > rc.CUT_VIOL_TOL:
                pool.offer(a, float(r))
        chosen = rc._select_cuts(pool.violated(x), x)
        if not chosen:
            info["stop"] = "no_cuts"
            break
        for a, r in chosen:
            cuts_a.append(a)
            cuts_b.append(r)
        got = _lp(np.vstack([A_le, np.array(cuts_a)]), np.concatenate([b, np.array(cuts_b)]))
        if got is None:
            # The previous optimum is the last point this loop proved anything at;
            # the binding filter below judges the cuts against it, and the cuts
            # chosen this round (violated there) are dropped by it.
            info["stop"] = "no_lp"
            break
        x, duals, h = got
        new = float(c @ x)
        stalled = stalled + 1 if new - bound <= gate else 0
        bound = max(bound, new)
        if stalled >= STALL_ROUNDS:
            info["stop"] = "stall"
            break
    info["bound"] = bound
    if bound - bound0 <= gate:
        return [], info
    # Keep only the cuts binding at the last LP optimum ``x``.
    kept = []
    for a, r in zip(cuts_a, cuts_b):
        if abs(float(a @ x) - r) <= 1e-7 * (1.0 + abs(r)):
            kept.append((a, float(r)))
    return kept, info
