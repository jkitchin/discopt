"""LP-guided dive with backtracking, for :func:`discopt.heuristics.lp_dive` (#2491).

The route SCIP takes to a first point on the gastrans582 class (root OBBT, an LP tree,
a sub-solve heuristic), as one primal heuristic:

1. **FBBT** on the declared box (Rust worklist propagation).
2. **OBBT** on the McCormick LP over the columns that appear in nonlinear terms: one
   filtered, warm-started HiGHS round, split statically over ``threads`` models
   (highspy releases the GIL during ``run``).
3. **Dive.** Depth first from the OBBT box. At every node the box is propagated and
   the McCormick LP is rebuilt on it and solved on HiGHS, warm-started from the
   parent's basis. A refutation backtracks. Otherwise three children are pushed: the
   far side and the near side of the most fractional free integer, and on top a child
   that fixes every free integer the LP has integral.
4. **Completion.** When the LP point is integral on every free integer, those values
   are fixed on the FBBT box (not the OBBT box), the box is propagated, and the
   continuous NLP is solved there.

The OBBT and node boxes only steer the search. The completion NLP is posed on the
FBBT box with the integers fixed, and the caller's gate verifies every returned
point on the declared model. No bound is published.

Measured on gastrans582_cool12 (``performance-plan.md`` sections 139.8-139.11):
- a verified point after 41-51 node LPs, plus a 625-LP OBBT round;
- the OBBT round is required: from a 5 s or 10 s partial OBBT box, or the FBBT box,
  the dive finds nothing;
- per-node rebuilt LPs are required: a root relaxation with bound changes thrashes.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

_INF = 1e20
#: Relative margin by which an OBBT bound is relaxed before it is applied. The OBBT box
#: only steers the dive, so the margin keeps LP round-off from cutting a feasible
#: point out of the steering box. It is not a soundness device.
_OBBT_MARGIN = 1e-6
_INT_TOL = 1e-6


def _milp_arrays(milp, n: int, highspy):
    """``(A csr, b_ub, c, col_lo, col_hi)`` of a relaxation, HiGHS infinities."""
    import scipy.sparse as sp

    A = sp.csr_matrix(milp._A_ub)
    lo = np.array([b[0] if b[0] is not None else -np.inf for b in milp._bounds], float)
    hi = np.array([b[1] if b[1] is not None else np.inf for b in milp._bounds], float)
    lo[lo <= -_INF] = -highspy.kHighsInf
    hi[hi >= _INF] = highspy.kHighsInf
    return A, np.asarray(milp._b_ub, float), np.asarray(milp._c, float), lo, hi


def _highs_lp(A, b_ub, c, lo, hi, highspy):
    lp = highspy.HighsLp()
    lp.num_col_ = A.shape[1]
    lp.num_row_ = A.shape[0]
    lp.col_cost_ = c
    lp.col_lower_ = lo
    lp.col_upper_ = hi
    lp.row_lower_ = np.full(A.shape[0], -highspy.kHighsInf)
    lp.row_upper_ = b_ub
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    return lp


def _new_highs(highspy):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    return h


class _NodeLP:
    """The McCormick LP of a box on one HiGHS model: one relaxer, rebuilt per box."""

    def __init__(self, model, highspy) -> None:
        from discopt._relax.mccormick_lp import MccormickLPRelaxer

        self.highspy = highspy
        self.rel = MccormickLPRelaxer(model, build_incremental=False)
        self.h = _new_highs(highspy)

    def build(self, lb: np.ndarray, ub: np.ndarray):
        from discopt._relax.uniform_relax import build_uniform_relaxation

        return build_uniform_relaxation(self.rel._model, (lb, ub)).model

    def solve(self, lb, ub, basis, deadline: float):
        """``(status, x[:n], basis)``; status ``"infeasible"``, ``"optimal"`` or
        ``"unknown"`` (anything else HiGHS ends with, the time limit included)."""
        hs = self.highspy
        A, b, c, lo, hi = _milp_arrays(self.build(lb, ub), lb.size, hs)
        h = self.h
        h.clearModel()
        h.passModel(_highs_lp(A, b, c, lo, hi, hs))
        if (
            basis is not None
            and len(basis.col_status) == A.shape[1]
            and len(basis.row_status) == A.shape[0]
        ):
            h.setBasis(basis)
        left = deadline - time.perf_counter()
        if left <= 0.0:
            return "unknown", None, None
        h.setOptionValue("time_limit", float(left))
        h.run()
        st = h.getModelStatus()
        if st == hs.HighsModelStatus.kInfeasible:
            return "infeasible", None, None
        if st != hs.HighsModelStatus.kOptimal:
            return "unknown", None, None
        return "optimal", np.asarray(h.getSolution().col_value)[: lb.size], h.getBasis()


def nonlinear_columns(model, rel) -> np.ndarray:
    """Flat columns that appear in a nonlinear term of the relaxer's inventory."""
    from discopt._relax.obbt import _flat_indices

    cols: set[int] = set()
    terms = rel._terms
    for a, b in terms.bilinear:
        cols.update((int(a), int(b)))
    for a, _p in terms.monomial:
        cols.add(int(a))
    for trio in terms.trilinear:
        cols.update(int(j) for j in trio)
    for group in terms.multilinear:
        cols.update(int(j) for j in group)
    for expr in terms.general_nl:
        cols.update(int(j) for j in _flat_indices(expr, model))
    return np.array(sorted(cols), dtype=np.int64)


def obbt_round(
    node_lp: _NodeLP,
    lb: np.ndarray,
    ub: np.ndarray,
    cols: np.ndarray,
    deadline: float,
    threads: int,
    stats: dict,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """One filtered OBBT round over ``cols``; ``None`` if the LP is infeasible.

    Columns are split statically (``cols[k::threads]``), each thread on its own HiGHS
    model, and each thread filters only by its own LP points, so the result does not
    depend on thread timing, only on how far each thread got by ``deadline``.
    """
    hs = node_lp.highspy
    A, b, c, lo, hi = _milp_arrays(node_lp.build(lb, ub), lb.size, hs)
    N = A.shape[1]
    nl, nu = lb.copy(), ub.copy()
    infeasible = [False]
    counts = [0] * threads

    def work(k: int) -> None:
        h = _new_highs(hs)
        h.passModel(_highs_lp(A, b, np.zeros(N), lo, hi, hs))
        mine = cols[k::threads]
        todo = {+1.0: list(mine), -1.0: list(mine)}
        done_lo: set[int] = set()
        done_hi: set[int] = set()
        cost = np.zeros(N)
        idx = np.arange(N, dtype=np.int32)
        for sense in (+1.0, -1.0):
            for j in todo[sense]:
                if infeasible[0]:
                    return
                if (sense > 0 and j in done_lo) or (sense < 0 and j in done_hi):
                    continue
                left = deadline - time.perf_counter()
                if left <= 0.0:
                    return
                cost[:] = 0.0
                cost[j] = sense
                h.changeColsCost(N, idx, cost)
                h.setOptionValue("time_limit", float(left))
                h.run()
                counts[k] += 1
                st = h.getModelStatus()
                if st == hs.HighsModelStatus.kInfeasible:
                    infeasible[0] = True
                    return
                if st != hs.HighsModelStatus.kOptimal:
                    continue
                v = sense * h.getInfo().objective_function_value
                pad = _OBBT_MARGIN * (1.0 + abs(v))
                if sense > 0:
                    nl[j] = max(nl[j], v - pad)
                else:
                    nu[j] = min(nu[j], v + pad)
                # Filtering: a column at its bound in this LP point cannot move
                # that bound further.
                x = np.asarray(h.getSolution().col_value)[: lb.size]
                for jj in mine:
                    if x[jj] <= nl[jj] + 1e-9:
                        done_lo.add(int(jj))
                    if x[jj] >= nu[jj] - 1e-9:
                        done_hi.add(int(jj))

    workers = [threading.Thread(target=work, args=(k,)) for k in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    stats["obbt_lps"] = int(sum(counts))
    if infeasible[0]:
        return None
    return np.minimum(nl, nu), np.maximum(nl, nu)


def _branch_integral(stack, lo, hi, basis, ints, free, v) -> None:
    """Keep the rest of an integral node's box after its assignment ``v`` failed.

    Dropping the node would discard every other assignment in its box: on
    gastrans582_warm15_95 that emptied the tree ("search exhausted") although the
    reference point lies in the OBBT box and its assignment passes the LP guard
    (section 139.12). Split the first free integer ``j`` at ``v_j`` into ``< v_j``,
    ``> v_j`` and ``= v_j``; the three children cover the box, and the one that moves
    ``j`` off ``v_j`` is explored first, so the next leaf is a different assignment.
    """
    k = np.flatnonzero(free)
    if not k.size:
        return
    j, vj = int(ints[k[0]]), float(v[k[0]])
    eq_l, eq_u = lo.copy(), hi.copy()
    eq_l[j] = eq_u[j] = vj
    stack.append((eq_l, eq_u, basis))
    if lo[j] <= vj - 1.0:
        dn = hi.copy()
        dn[j] = vj - 1.0
        stack.append((lo, dn, basis))
    if hi[j] >= vj + 1.0:
        up = lo.copy()
        up[j] = vj + 1.0
        stack.append((up, hi, basis))


def search(
    model,
    deadline: float,
    complete: Callable[[np.ndarray, np.ndarray, np.ndarray], Optional[np.ndarray]],
    *,
    threads: int = 4,
    obbt_share: float = 0.35,
    obbt_rounds: int = 2,
    max_nodes: int = 10_000,
    stats: Optional[dict] = None,
) -> Optional[np.ndarray]:
    """Run FBBT, OBBT and the dive; return the first point ``complete`` accepts.

    ``complete(lb, ub, x_lp)`` is handed the FBBT box with the integers fixed and
    propagated, and the node's LP point; it returns a verified point or ``None``.
    """
    from discopt._optional_highs import require_highspy
    from discopt._repr_cache import readonly_model_repr
    from discopt.heuristics import _box, _int_mask

    highspy = require_highspy("the lp_dive heuristic")
    stats = {} if stats is None else stats
    t0 = time.perf_counter()
    rep = readonly_model_repr(model)
    lb0, ub0 = _box(model)
    lb0 = np.asarray(lb0, dtype=np.float64)
    ub0 = np.asarray(ub0, dtype=np.float64)
    r = rep.propagate_box(lb0, ub0)
    if r is None:
        stats["reason"] = "FBBT proves the box empty"
        return None
    flb, fub = np.asarray(r[0], float), np.asarray(r[1], float)
    im = _int_mask(model)
    ints = np.flatnonzero(im)
    if ints.size == 0:
        stats["reason"] = "no integer columns"
        return None

    node_lp = _NodeLP(model, highspy)
    n_rel = sum(int(v.size) for v in node_lp.rel._model._variables)
    if n_rel != flb.size:
        stats["reason"] = f"relaxer has {n_rel} columns, model {flb.size}"
        return None
    stats["setup_s"] = round(time.perf_counter() - t0, 3)

    # OBBT over the nonlinear continuous columns, under its share of what is left.
    cols = nonlinear_columns(model, node_lp.rel)
    cols = cols[(cols < flb.size)]
    cols = cols[~im[cols] & (fub[cols] - flb[cols] > 1e-6)]
    stats["obbt_cols"] = int(cols.size)
    lb, ub = flb, fub
    left = deadline - time.perf_counter()
    t1 = time.perf_counter()
    obbt_deadline = t1 + obbt_share * max(left, 0.0)
    stats["obbt_lps"] = 0
    for rd in range(obbt_rounds):
        if not cols.size or time.perf_counter() >= obbt_deadline:
            break
        rstats: dict = {}
        ob = obbt_round(node_lp, lb, ub, cols, obbt_deadline, threads, rstats)
        stats["obbt_lps"] += rstats.get("obbt_lps", 0)
        if ob is None:
            stats["reason"] = "the root LP is infeasible"
            return None
        rr = rep.propagate_box(ob[0], ob[1])
        if rr is None:
            stats["obbt_box_refuted_by_fbbt"] = True
            break
        lb, ub = np.asarray(rr[0], float), np.asarray(rr[1], float)
        stats["obbt_rounds"] = rd + 1
    stats["obbt_s"] = round(time.perf_counter() - t1, 3)
    cont = ~im
    stats["box_logvol"] = round(float(np.sum(np.log(np.clip(ub - lb, 1e-9, 1e6)[cont]))), 1)

    nodes = refuted = completions = dropped = 0
    stack: list = [(lb, ub, None)]
    while stack and nodes < max_nodes and time.perf_counter() < deadline:
        lo, hi, basis = stack.pop()
        rr = rep.propagate_box(lo, hi)
        if rr is None:
            refuted += 1
            continue
        lo, hi = np.asarray(rr[0], float), np.asarray(rr[1], float)
        st, x, basis2 = node_lp.solve(lo, hi, basis, deadline)
        nodes += 1
        if st != "optimal":
            if st == "infeasible":
                refuted += 1
            else:
                # Not proved empty: the subtree is dropped, so the search is no
                # longer exhaustive.
                dropped += 1
            continue
        xi = x[ints]
        frac = np.abs(xi - np.round(xi))
        free = (hi[ints] - lo[ints]) > 0.5
        if not np.any(free & (frac > _INT_TOL)):
            v = np.clip(np.round(xi), lo[ints], hi[ints])
            fl, fu = flb.copy(), fub.copy()
            fl[ints] = v
            fu[ints] = v
            rc = rep.propagate_box(fl, fu)
            if rc is None:
                refuted += 1
                _branch_integral(stack, lo, hi, basis2, ints, free, v)
                continue
            # Refute the assignment on the steering box before paying for an NLP: the
            # node box with the integers fixed, propagated, and its LP rebuilt. On
            # gastrans this refuted all 6 assignments SCIP proves infeasible, at
            # 0.25-1.6 s each, and passed the feasible one; the NLP spent up to
            # 3 x nlp_cap failing on each (section 139.12).
            sl, su = lo.copy(), hi.copy()
            sl[ints] = v
            su[ints] = v
            rs = rep.propagate_box(sl, su)
            if rs is None:
                refuted += 1
                _branch_integral(stack, lo, hi, basis2, ints, free, v)
                continue
            st2, _, _ = node_lp.solve(
                np.asarray(rs[0], float), np.asarray(rs[1], float), None, deadline
            )
            if st2 == "infeasible":
                refuted += 1
                stats["assignments_refuted"] = stats.get("assignments_refuted", 0) + 1
                _branch_integral(stack, lo, hi, basis2, ints, free, v)
                continue
            completions += 1
            pt = complete(np.asarray(rc[0], float), np.asarray(rc[1], float), x)
            if pt is not None:
                stats.update(nodes=nodes, refuted=refuted, completions=completions)
                return pt
            _branch_integral(stack, lo, hi, basis2, ints, free, v)
            continue
        j = int(ints[int(np.argmax(np.where(free, frac, -1.0)))])
        xj = float(x[j])
        down_u = hi.copy()
        down_u[j] = np.floor(xj)
        up_l = lo.copy()
        up_l[j] = np.ceil(xj)
        down = (lo, down_u, basis2)
        up = (up_l, hi, basis2)
        near, far = (down, up) if xj - np.floor(xj) < 0.5 else (up, down)
        stack.append(far)
        stack.append(near)
        batch = free & (frac <= _INT_TOL)
        if np.any(batch):
            bl, bu = lo.copy(), hi.copy()
            vals = np.round(xi[batch])
            bl[ints[batch]] = vals
            bu[ints[batch]] = vals
            stack.append((bl, bu, basis2))
    stats.update(nodes=nodes, refuted=refuted, completions=completions, dropped=dropped)
    if "reason" not in stats:
        if time.perf_counter() >= deadline:
            stats["reason"] = "time limit"
        elif nodes >= max_nodes:
            stats["reason"] = "node limit"
        elif dropped:
            stats["reason"] = f"tree done, {dropped} unsolved node LPs dropped"
        else:
            stats["reason"] = "search exhausted"
    return None
