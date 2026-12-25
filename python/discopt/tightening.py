"""Public bound-tightening utilities (feasibility-based / row-activity).

discopt's solver already runs a sophisticated bound-tightening stack during
presolve and at the root node — feasibility-based bound tightening (FBBT,
iterated to a fixpoint), implied row-activity propagation, duality-based
tightening (DBBT), and optimization-based bound tightening (OBBT) over the
McCormick relaxation. This module exposes the *sound, LP-free* core of that
stack — FBBT — as a small public API for analysis and for building custom
workflows (e.g. conflict detection).

FBBT propagates the **row activity** of each constraint under the current
variable bounds: for a constraint ``g(x) ⋈ rhs`` it computes the interval the
body can take, then isolates each variable to derive an implied bound, iterating
across constraints until a fixpoint. It only ever derives *valid* bounds, so the
tightened box always contains the entire feasible region — it never removes a
feasible point, and in particular never excludes the optimum. If propagation
produces an empty interval, the (sub)problem is proven infeasible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from discopt.modeling.core import Model, objective_sense_sign

__all__ = ["BoundTightening", "fbbt_box", "probe_box"]


@dataclass
class BoundTightening:
    """Result of an FBBT bound-tightening pass.

    Attributes
    ----------
    lb, ub : np.ndarray
        Tightened flat (per-scalar) variable bounds. Always a subset of the
        input box (each bound intersected, never loosened).
    infeasible : bool
        True if propagation derived an empty interval for some variable, which
        proves the problem infeasible.
    n_tightened : int
        Number of scalar variables whose lower or upper bound was strictly
        improved.
    """

    lb: np.ndarray
    ub: np.ndarray
    infeasible: bool
    n_tightened: int


def _block_sizes(shapes: list[list[int]]) -> list[int]:
    sizes = []
    for shp in shapes:
        n = 1
        for d in shp:
            n *= d
        sizes.append(n)
    return sizes


def fbbt_box(
    model: Model,
    *,
    max_iter: int = 20,
    tol: float = 1e-9,
    repr_: Any = None,
    incumbent: float | None = None,
) -> BoundTightening:
    """Tighten ``model``'s variable bounds with feasibility-based bound tightening.

    Runs FBBT (iterated to a fixpoint, up to ``max_iter`` sweeps) over the model's
    constraints and returns the tightened flat bounds. The per-block bounds from
    the Rust FBBT engine are expanded to per-scalar bounds and intersected with
    the model's current bounds, so the result is always a sound subset of the
    input box. A model with array variables is also propagated per element
    (#1752), so ``x[0] <= 2`` tightens ``x[0]`` alone.

    Parameters
    ----------
    model : Model
        The model whose bounds to tighten.
    max_iter : int
        Maximum FBBT sweeps (cross-constraint propagation reaches a fixpoint when
        a sweep changes nothing).
    tol : float
        Numerical tolerance for empty-interval (infeasibility) detection.
    repr_ : ModelRepr, optional
        A ``model_to_repr`` result for ``model`` the caller already built; built
        here when omitted.
    incumbent : float, optional
        A feasible objective value in the model's own sense. The box then holds every
        feasible point at least that good, not every feasible point (#2893). Relaxed
        by ``1e-9 * (1 + |incumbent|)``, as in :func:`probe_box`.

    Returns
    -------
    BoundTightening
    """
    from discopt._rust import model_to_repr

    # The builder carries a fast-API model's variables and rows; without it the
    # repr misses them (every other ``model_to_repr`` call site passes it).
    if repr_ is None:
        repr_ = model_to_repr(model, getattr(model, "_builder", None))
    n_blocks = repr_.n_var_blocks
    shapes = repr_.var_shapes()
    sizes = _block_sizes(shapes)

    # Original per-scalar bounds (block-by-block), and the FBBT per-block result.
    orig_lb: list[float] = []
    orig_ub: list[float] = []
    for i in range(n_blocks):
        orig_lb.extend(float(v) for v in repr_.var_lb(i))
        orig_ub.extend(float(v) for v in repr_.var_ub(i))
    orig_lb_arr = np.asarray(orig_lb, dtype=np.float64)
    orig_ub_arr = np.asarray(orig_ub, dtype=np.float64)

    cutoff: float | None = None
    if incumbent is None:
        block_lb, block_ub = repr_.fbbt(max_iter=max_iter, tol=tol)
    else:
        margin = objective_sense_sign(model) * 1e-9 * (1.0 + abs(float(incumbent)))
        cutoff = float(incumbent) + margin
        block_lb, block_ub = repr_.fbbt_with_cutoff(max_iter, tol, cutoff)
    block_lb = np.asarray(block_lb, dtype=np.float64)
    block_ub = np.asarray(block_ub, dtype=np.float64)

    # Expand each block's [lo, hi] to its scalar slots; intersect with originals.
    # The Rust FBBT engine seeds each block from the element-wise UNION of its
    # bounds (`seed_block_interval`, C-31), so the returned block interval is a
    # valid *outer* bound for EVERY element of the block — stamping it onto every
    # scalar slot and intersecting with the originals can only tighten, never
    # loosen, and never excludes a feasible point. (Pre-C-31 the engine seeded
    # from element 0 only, so on a heterogeneous array block this stamp cut the
    # feasible region of the other elements and could reach the certified LP
    # dual bound via `_fbbt_argument_box`.)
    new_lb = orig_lb_arr.copy()
    new_ub = orig_ub_arr.copy()
    offset = 0
    for i in range(n_blocks):
        size = sizes[i]
        lo = block_lb[i] if i < len(block_lb) else -math.inf
        hi = block_ub[i] if i < len(block_ub) else math.inf
        sl = slice(offset, offset + size)
        new_lb[sl] = np.maximum(new_lb[sl], lo)
        new_ub[sl] = np.minimum(new_ub[sl], hi)
        offset += size

    # #1752: the block engine keeps ONE interval per block, so a row on one element
    # of an array (``x[0] <= 2``) cannot tighten the block and the array model came
    # back untouched. Propagate per SCALAR through the in-tree kernel (#1513, the
    # one ``probe_box`` uses; probing off, so this is FBBT only) and intersect: both
    # boxes contain every feasible point, so the intersection does too. An all-scalar
    # model is already per-scalar above (the kernel is the block engine there).
    if any(s != 1 for s in sizes) and not bool(np.any(new_lb > new_ub + tol)):
        delta = repr_.in_tree_presolve(
            orig_lb_arr,
            orig_ub_arr,
            node_depth=0,
            depth_stride=1,
            max_iter=max_iter,
            tol=tol,
            probing=False,
            incumbent=cutoff,
        )
        if delta["infeasible"]:
            return BoundTightening(lb=new_lb, ub=new_ub, infeasible=True, n_tightened=0)
        new_lb = np.maximum(new_lb, np.asarray(delta["lb"], dtype=np.float64))
        new_ub = np.minimum(new_ub, np.asarray(delta["ub"], dtype=np.float64))

    infeasible = bool(np.any(new_lb > new_ub + tol))
    tightened = int(np.count_nonzero((new_lb > orig_lb_arr + tol) | (new_ub < orig_ub_arr - tol)))

    return BoundTightening(lb=new_lb, ub=new_ub, infeasible=infeasible, n_tightened=tightened)


def probe_box(
    model: Model,
    *,
    max_iter: int = 8,
    tol: float = 1e-9,
    max_vars: int = 64,
    incumbent: float | None = None,
) -> BoundTightening:
    """Tighten ``model``'s bounds with FBBT **plus per-node probing** (P3).

    This is the sound, LP-free branch-and-reduce reduction: after an FBBT sweep,
    each discrete variable is tentatively fixed at a bound and FBBT is re-run; a
    *proven-infeasible* fixing contracts the domain (binaries are forced to the
    surviving value, integer endpoints are peeled). It is strictly at least as
    tight as :func:`fbbt_box` and, like it, only ever derives valid bounds — the
    returned box always contains the entire feasible region, so it never removes
    a feasible point and in particular never excludes the optimum. An empty
    interval proves the (sub)problem infeasible.

    Parameters
    ----------
    model : Model
        The model whose bounds to tighten.
    max_iter : int
        FBBT inner-loop iteration cap (used both for the outer sweep and for the
        per-fixing FBBT solves inside probing).
    tol : float
        Numerical tolerance for tightening / empty-interval detection.
    max_vars : int
        Budget: at most this many discrete variables are probed.
    incumbent : float, optional
        A valid incumbent objective, in the **model's own objective sense** (the
        value of ``f`` at a feasible point, positive-as-written for a MAXIMIZE
        model -- NOT the internal ``-f``). The Rust kernel builds the cutoff row
        against the repr's objective under the repr's declared sense, so it reads
        this value in the model's space; passing an internally-negated value to a
        maximize model prunes the wrong half and can cut off the optimum (#1373).
        When given, probing becomes optimality-aware via a cutoff constraint
        (``objective ⋈ incumbent``); a fixing whose sub-box cannot reach the
        incumbent is discarded. Sound because the incumbent bounds the optimum. The
        cutoff is relaxed by ``1e-9 * (1 + |incumbent|)``, so a point that attains
        ``incumbent`` is not lost to round-off when ``incumbent`` is the optimum.

    Returns
    -------
    BoundTightening

    Notes
    -----
    Reductions are applied PER SCALAR through the Rust in-tree kernel (#1513):
    each element of an array variable is propagated and probed individually.
    (Before #1513 this passed one hull interval per block, which lost every
    per-element bound and -- with probing -- fixed a whole binary array block at
    once, so ``z[0] + z[1] == 1`` over a binary ``z`` of shape ``(2,)`` was
    reported infeasible.) The returned bounds are intersected with the model's
    current bounds, so the result is a sound subset of the input box.
    """
    from discopt._rust import model_to_repr

    repr_ = model_to_repr(model, getattr(model, "_builder", None))
    n_blocks = repr_.n_var_blocks

    orig_lb: list[float] = []
    orig_ub: list[float] = []
    for i in range(n_blocks):
        orig_lb.extend(float(v) for v in repr_.var_lb(i))
        orig_ub.extend(float(v) for v in repr_.var_ub(i))
    orig_lb_arr = np.asarray(orig_lb, dtype=np.float64)
    orig_ub_arr = np.asarray(orig_ub, dtype=np.float64)

    # The kernel's cutoff row has no tolerance, and interval round-off in evaluating
    # the objective is of the order of an ulp: with ``incumbent`` equal to the optimal
    # value, the optimum itself could fall outside the box, or the model be reported
    # infeasible.
    cutoff: float | None = None
    if incumbent is not None and np.isfinite(incumbent):
        margin = 1e-9 * (1.0 + abs(float(incumbent)))
        cutoff = float(incumbent) + objective_sense_sign(model) * margin

    delta = repr_.in_tree_presolve(
        orig_lb_arr,
        orig_ub_arr,
        node_depth=0,
        depth_stride=1,
        max_iter=max_iter,
        tol=tol,
        incumbent=cutoff,
        probing=True,
        probe_max_vars=max_vars,
    )

    if delta["infeasible"]:
        return BoundTightening(lb=orig_lb_arr, ub=orig_ub_arr, infeasible=True, n_tightened=0)

    new_lb = np.maximum(orig_lb_arr, np.asarray(delta["lb"], dtype=np.float64))
    new_ub = np.minimum(orig_ub_arr, np.asarray(delta["ub"], dtype=np.float64))

    infeasible = bool(np.any(new_lb > new_ub + tol))
    tightened = int(np.count_nonzero((new_lb > orig_lb_arr + tol) | (new_ub < orig_ub_arr - tol)))

    return BoundTightening(lb=new_lb, ub=new_ub, infeasible=infeasible, n_tightened=tightened)
