"""The single incumbent-feasibility verifier (#908).

Every solver path that promotes a point to an incumbent — the native kernel's
cutoff seed, the convex kernel's incumbent guard — must agree on what "feasible"
means, and must be right. Before this module there were two independent
implementations and both were wrong in the *wrongly-accept* direction.

What went wrong, and why the fix is shaped this way
---------------------------------------------------

Both verifiers advanced **one row index per** :class:`~discopt.modeling.core.Constraint`
**object** while :class:`~discopt._relax.nlp_evaluator.NLPEvaluator` emits **one row
per flat element**. A constraint body may be array-valued — ``x <= 1`` on a
3-vector is one ``Constraint`` and three rows — so on any model with a vector
constraint the two streams desynchronise and every check from that point on reads
the wrong row. Measured on a purpose-built corpus: a point violating row 2 of a
size-3 vector constraint **by 5.0** was reported feasible by both verifiers, and
4 of 5 constructed-infeasible points were wrongly accepted.

The fix is not to patch the arithmetic. Rows are enumerated from
:meth:`NLPEvaluator.constraint_row_map`, the evaluator's own map, so the
misalignment class is **structurally impossible**: the same
``_source_constraints`` / ``_constraint_flat_sizes`` that build the compiled
concatenation also drive the verification, and they cannot drift.

That row map also closes a second hole for free. The evaluator's row set is
``model._constraints`` **plus** ``model._builder_linear_constraints()`` (#840);
a verifier reading only ``_constraints`` never examined the builder-resident
linear rows at all — so a model built through ``add_linear_constraints`` or the
``constraint(fast=True)`` path had those rows silently unchecked.

Tolerance
---------

The old form was ``abs_tol + rel_tol * |residual|``, which is self-referential:
it scales with the *residual* rather than with the *row*. On an equality row it
collapses to a flat ``1e-6`` no matter whether the row's natural magnitude is 1
or 10,782, so the ``rel_tol`` term is arithmetically dead and the check is
scale-blind. Measured consequence in the other direction: ``nvs22``'s incumbent
was rejected at a *relative* residual of 8.1e-9 (absolute 1.71e-5 against a row
value of 2121.64).

This module keys the tolerance on the **row's** scale::

    violation_i <= abs_tol * max(1, |rhs_i|, max_j |J_ij| * |x_j|)

Two properties of that form are load-bearing and easy to get wrong:

* The relative coefficient is ``abs_tol`` (1e-6), **not** the repo's ``rel_tol``
  (1e-4). Using ``rel_tol`` would loosen every unit-scale row 100x.
* The Jacobian term is a *row-scale estimate*, not a slack. Dropping it makes the
  test **stricter**, never looser — which is why the fallback below is sound.

That form still asks only "is the residual small". #1254 is what the missing
half costs: on a row whose every partial derivative is ~2e-7, a residual of 2e-7
is inside every absolute tolerance in the solver while the nearest point that
actually satisfies the row is a third of a variable's box away — and the point
was accepted, and certified optimal, at the wrong optimum.
:func:`feasible_distance_cap` adds the missing half — the first-order distance
from the point to the row's surface must also stay inside 1e-4 — applied as a
``min`` against the form above. Inert unless the row is nearly flat in every
variable. See that function for the measurement, and for why the row's term
magnitude cannot serve here.

``test_vector_constraint_corpus.py`` carries a control for each naive widening of
this form, showing that each one accepts a bad point this form rejects.

Why the row scale is ``|J_ij| * |x_j|`` and not ``|J_ij| * max(1, |x_j|)`` (#1151)
----------------------------------------------------------------------------------

``|J_ij| * |x_j|`` is the first-order magnitude of the row's *j*-th term. Flooring
``|x_j|`` at 1 does not make it a larger term — it makes it *not a term magnitude
at all*, over-estimating the row's scale by ``1/|x_j|`` on every column whose
value is below 1. The tolerance then grows without bound as a variable shrinks,
which is the exact amplification the reformulation layer works to prevent:
``_clear_divisions`` (``_relax/factorable_reform.py``) multiplies a cleared
quotient row by ``1/dmin`` precisely so that a fixed absolute residual test on
``w*D - N == 0`` bounds the error in ``w``; the floored scale divided that
scaling straight back out, leaving the check exactly as loose as if the row had
never been scaled.

Measured consequence (#1151), ``minimize x/y + y/x`` over ``[1e-3, 1e3]^2`` whose
global minimum is exactly 2 by AM-GM. The reformulation emits
``1000*(w0*y - x) == 0``; at the accepted point ``x = y ~ 1.4e-3`` that row is
violated by **9.28e-4** and was accepted, because ``max_j |J_ij| * max(1,|x_j|)``
read the row's scale as 1000 (the coefficient on ``x``) rather than 1.4 (the
magnitude ``1000*x`` actually attains), licensing a tolerance of 1e-3. The
residual maps to an error of ``residual / (1000*y)`` in ``w0``, so the solver
reported ``objective = 1.9987`` — **below the global minimum**, at
``status=optimal``, a false certificate. With the term-magnitude scale the row's
tolerance is 1.4e-6 and the point is rejected.

The guarantee the term-magnitude form buys, for a defining row
``s*(w*D - N) == 0`` (``s`` any positive scaling; ``1/dmin`` as emitted here).
The row's derivative in ``w`` is ``s*D``, so the term-magnitude scale obeys
``S >= s*|D|*|w|``, and for a monomial denominator every other column's term has
that same magnitude, so ``S ~ s*|D|*|w|``. With ``|Δw| = |w*D - N| / |D|`` and a
residual held to ``abs_tol * max(1, S)``:

* when ``s*|D|*|w| >= 1``: ``|Δw| <= abs_tol * s*|D|*|w| / (s*|D|) = abs_tol*|w|``;
* otherwise: ``|Δw| <= abs_tol / (s*|D|) <= abs_tol``, since the ``1/dmin``
  scaling makes ``s*|D| >= 1`` everywhere in the box.

So ``|Δw| <= abs_tol * max(1, |w|)`` — a bound on the *aux value*, keyed on the
aux's own magnitude and on nothing about the denominator, which is exactly what
the reported objective (linear in ``w``) needs. Under the floored form ``S`` is
instead ``~ s*|D|*max(1,|w|)`` divided by nothing at all — it reads ``s`` itself
when ``s*|D| > s*|D|*|w|`` — and the same algebra leaves ``|Δw|`` proportional to
``1/|D|``, unbounded as the denominator shrinks. That 1/D law is what the issue
measured: ``|Δ objective| x denominator`` flat at ~1.9e-6 across box floors.

The scale is a promise, and is held to it
-----------------------------------------

``|J_ij| * |x_j|`` allows a row the miss that a move of every column by ``1e-6`` of itself
makes up for. A slope says so of a small move only: that of ``sqrt(t)`` at ``t = 1e-15`` is
1.6e7, and no move of that size changes the root by more than ``1e-3``. Measured: a row with
``6 sin(sqrt((2.95 y)^2 - 6))`` missed its right-hand side of -2.58 by 2.6 at a point where the
slope was 1e9, was accepted, and gave an objective of 1.40 for a model whose best is 1.06. A
miss that only the slopes allow is therefore tried (:func:`moves_repair`): the row must hold
once its columns have moved. In a linear row it always does. The Rust solver's check
(``crates/discopt-core/src/bnb/point_check.rs``) has the same rule.

The change of #1151 is narrow by construction: ``|x_j| <= max(1, |x_j|)`` columnwise, so
the new scale never exceeds the old one and the two differ only when the column
attaining the floored maximum carries ``|x_j| < 1``. It moves only in the strict
direction — the accepted set shrinks — so no point this verifier now accepts was
rejected before.
"""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import scipy.sparse as sparse

logger = logging.getLogger(__name__)

#: Absolute feasibility tolerance, and the *relative* coefficient in the
#: scale-keyed form above. Deliberately not ``rel_tol`` — see the module note.
ABS_TOL = 1e-6
#: Integrality tolerance for INTEGER/BINARY variables.
INT_TOL = 1e-5
#: Legacy relative coefficient, used ONLY for the variable-bound test, where it
#: is keyed on the bound (a genuine scale) rather than on the residual.
BOUND_REL_TOL = 1e-4
#: The first-order DISTANCE, in variable space, a point may sit from satisfying a
#: row — the repo's declared ``rel=1e-4``. See :func:`feasible_distance_cap`.
FEASIBLE_DISTANCE_TOL = 1e-4
#: Absolute floor under that cap, so a row that is exactly flat at the point is
#: not held to exact arithmetic. Four orders above double-precision evaluation
#: noise on a unit-scale row.
SMALL_ROW_ABS_FLOOR = 1e-12
#: Per-term coefficient of the cancellation-noise floor under the cap — the
#: ``rtol`` ``_relax/primal_heuristics`` has always used for the same purpose.
CANCELLATION_RTOL = 1e-9


def jacobian_row_gradient_norms(J) -> np.ndarray:
    """``max_j |J_ij|`` per row — the row gradient's sup-norm at the point.

    Distinct from :func:`jacobian_row_scales` (``max_j |J_ij| * |x_j|``, the row's
    term MAGNITUDE) and used for a different question: not "how big is this row"
    but "how far must the point move to satisfy it". Non-finite rows return
    ``inf``, which :func:`feasible_distance_cap` turns into "no cap" — an
    unestimatable gradient must not manufacture a strict test.

    A scipy sparse ``J`` is accepted and never densified (#1619); unstored entries
    are exactly 0, which can neither raise a row's max nor make it non-finite, so
    the answer is the dense one.
    """
    if sparse.issparse(J):
        return _sparse_row_gradient_norms(J)
    J = np.asarray(J, dtype=np.float64)
    if J.ndim != 2:
        raise ValueError(f"expected a 2-D Jacobian, got shape {J.shape}")
    if J.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        mag = np.abs(J)
    finite = np.isfinite(mag)
    out = np.asarray(np.where(finite, mag, 0.0).max(axis=1), dtype=np.float64)
    out[~finite.all(axis=1)] = np.inf
    return out


_EPS = float(np.finfo(np.float64).eps)


def improving_gradient_norms(J, x, lb, ub, direction, integer_mask=None) -> np.ndarray:
    """Per-row gradient norm restricted to moves that can REDUCE the violation (#1284).

    :func:`jacobian_row_gradient_norms` takes ``max_j |J_ij|`` over every column,
    so one column that cannot help — a variable sitting on the bound that blocks
    its improving direction, or an integer variable — sets the cap on its own.
    Measured (#1284): adding ``+ s`` with ``s in [0, 1]`` at ``s = 0`` to the #1254
    row gave ``||grad||_inf = 1``, the cap became 1e-4, and the point 0.87 away in
    ``y`` was certified again at ``z = -20`` (true optimum -6.699).

    Column ``j`` of row ``i`` counts for what a move of at most
    ``FEASIBLE_DISTANCE_TOL`` in ``x_j``, inside ``[lb_j, ub_j]``, can remove from
    the violation: ``|J_ij| * min(1, room_ij / FEASIBLE_DISTANCE_TOL)``, where
    ``room_ij`` is the distance from ``x_j`` to the bound in the direction that
    reduces the violation. An integer column can move only to an integer, and the
    one integer within that distance is ``round(x_j)``: its room is
    ``|round(x_j) - x_j|`` when that lies in the improving direction, else 0.
    The columns move together (a box of half-width ``FEASIBLE_DISTANCE_TOL``), so
    their contributions add, and ``FEASIBLE_DISTANCE_TOL * result`` is the
    first-order reduction the best such move achieves: the statement
    :func:`feasible_distance_cap` makes, now true of the point's box.

    Summed, not maxed (measured on clay0303hfsg): a big-M row
    ``x - 52.5 y <= 0`` at ``x = 1.0e-8`` (bound 0) and ``y = -1.8e-10`` (binary)
    is violated by 1.9e-8, exactly what rounding ``y`` and moving ``x`` onto its
    bound together remove. A per-column max (or zero weight for ``y``) put the cap
    at 1e-8, rejected that point and every node solution like it, and the solve
    certified 28862 against the recorded optimum 26669.

    ``direction[i]`` is ``+1`` when row ``i``'s body must DECREASE, ``-1`` when it
    must increase, ``0`` when the row is not violated (plain sup-norm; the cap is
    irrelevant there). Clipped to :func:`jacobian_row_gradient_norms`, so it can
    only tighten a gate. Non-finite rows return ``inf`` as there.

    A scipy sparse ``J`` is evaluated on its stored entries only (#1619): an
    unstored ``J_ij`` is exactly 0, so its ``|J_ij| * frac`` term is 0 and it adds
    nothing to the row's sum. The dense form built an ``(m, n)`` array per
    intermediate (sign, room, frac, contrib), which made the post-solve screen
    quadratic in the mesh on DAE models (#1619 B-12a).
    """
    sparse_J = sparse.issparse(J)
    if not sparse_J:
        J = np.asarray(J, dtype=np.float64)
    if J.ndim != 2:
        raise ValueError(f"expected a 2-D Jacobian, got shape {J.shape}")
    plain = jacobian_row_gradient_norms(J)
    if J.shape[0] == 0:
        return plain
    x = np.asarray(x, dtype=np.float64).ravel()
    lb = np.asarray(lb, dtype=np.float64).ravel()
    ub = np.asarray(ub, dtype=np.float64).ravel()
    n = J.shape[1]
    if not (x.size == lb.size == ub.size == n):
        raise ValueError(
            f"box of sizes x={x.size}, lb={lb.size}, ub={ub.size} does not match "
            f"{n} Jacobian columns"
        )
    d = np.sign(np.asarray(direction, dtype=np.float64).ravel())
    if d.size != J.shape[0]:
        raise ValueError(f"direction has {d.size} entries for {J.shape[0]} rows")
    if sparse_J:
        return _sparse_improving_gradient_norms(J, x, lb, ub, d, integer_mask, plain)
    with np.errstate(invalid="ignore"):
        step = -d[:, None] * np.sign(J)  # sign of the improving move in x_j
        # Each room carries its own round-off allowance. A violation caused only
        # by ``x_j`` sitting ``room`` inside its bound is repaired by that one move
        # exactly, so ``viol == |J_ij| * room`` up to the round-off of two
        # different products; without the allowance the gate decides that tie by
        # one ulp (portfol_roundlot: ``x11 - 78000 x2 >= 0`` at ``x2 = 7.2e-11``,
        # ``x11 = 0`` integer, rejected 5.63185816304395e-06 against a cap of
        # 5.631858163043949e-06).
        slack = 16.0 * _EPS
        # The allowance is CAPPED at ``slack * FEASIBLE_DISTANCE_TOL`` (#1397).
        # ``slack * (|bound| + |x|)`` is the honest round-off of ``room`` itself,
        # but ``room`` is then divided by an absolute FEASIBLE_DISTANCE_TOL and
        # multiplied by ``|J_ij|``, so a relative allowance is amplified by up to
        # ``|J_ij| / FEASIBLE_DISTANCE_TOL`` before it reaches the cap. Two
        # different round-offs were being conflated: ``room``'s own (which says
        # room is *uncertain* by that much, not that it is *at least* that much)
        # and the one this allowance exists to absorb, which is the tie in
        # ``viol <= cap``.
        #
        # Sizing it, so the constant is derived and not chosen: adding ``a`` to
        # each room gives ``dfrac_j = a / TOL`` and hence ``dcap = TOL *
        # sum_j |J_ij| * a / TOL = a * sum_j |J_ij|``. Requiring that to stay at
        # round-off level, ``dcap <= K*u*cap = K*u*TOL*grad``, and ``grad <=
        # sum_j |J_ij|`` because every ``frac <= 1``, so ``a <= K*u*TOL``
        # suffices. Both terms are in x-units, so the ``min`` is dimensionally
        # coherent; it is a ``min`` and not a ``max`` because the smaller of
        # "room's own round-off" and "what the amplification can absorb" is the
        # one that keeps the cap honest.
        #
        # Measured: without the cap, a column pinned EXACTLY on the bound that
        # blocks its improving direction -- true room exactly 0 -- is credited
        # with phantom room proportional to |bound|. On a row ``[-1000, +1]``
        # with col 0 pinned at ``ub = B``, the returned norm went 1.0 (the true
        # value) -> 1000.0 (the plain sup-norm) as B swept 1e0 -> 1e11,
        # inflating the acceptance cap from 1e-4 to 1e-1 and making #1284's
        # tightening a silent no-op. The cap leaves the allowance BYTE-IDENTICAL
        # on every case #1284 pins (portfol_roundlot, clay0303hfsg: there
        # ``|bound| + |x| < 1e-7``, so the ``min`` selects the original term) and
        # still breaks portfol_roundlot's tie with 24x margin.
        allow = slack * FEASIBLE_DISTANCE_TOL
        up = np.maximum(ub - x, 0.0) + np.minimum(slack * (np.abs(ub) + np.abs(x)), allow)
        down = np.maximum(x - lb, 0.0) + np.minimum(slack * (np.abs(lb) + np.abs(x)), allow)
        up = up[None, :]
        down = down[None, :]
        room = np.where(step > 0, up, np.where(step < 0, down, 0.0))
        if integer_mask is not None:
            mask = np.asarray(integer_mask, dtype=bool).ravel()
            if mask.size != n:
                raise ValueError(f"integer_mask has {mask.size} entries for {n} columns")
            r = np.clip(np.round(x), np.ceil(lb), np.floor(ub))
            gap = r - x
            # Same cap, same derivation (#1397). The integer arm is if anything
            # more exposed: the ``gap == 0`` branch below credits a column that is
            # ALREADY on its integer with ``to_int``, which without the cap is
            # pure round-off scaled by ``|r| + |x|``.
            to_int = np.abs(gap) + np.minimum(slack * (np.abs(r) + np.abs(x)), allow)
            int_room = np.where(step * np.sign(gap)[None, :] > 0, to_int[None, :], 0.0)
            int_room = np.where((gap == 0.0)[None, :] & (step != 0), to_int[None, :], int_room)
            room = np.where(mask[None, :], int_room, room)
        frac = np.minimum(1.0, room / FEASIBLE_DISTANCE_TOL)
        contrib = np.abs(J) * frac
    finite = np.isfinite(contrib)
    out = np.minimum(np.where(finite, contrib, 0.0).sum(axis=1), plain)
    out = np.where(d == 0.0, plain, out)
    out[~np.isfinite(plain)] = np.inf
    return np.asarray(out, dtype=np.float64)


def _sparse_row_gradient_norms(J) -> np.ndarray:
    """:func:`jacobian_row_gradient_norms` for a scipy sparse ``J`` (#1619)."""
    J = sparse.csr_matrix(J, dtype=np.float64)
    m = J.shape[0]
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    rows = np.repeat(np.arange(m), np.diff(J.indptr))
    with np.errstate(invalid="ignore"):
        mag = np.abs(J.data)
    finite = np.isfinite(mag)
    out = np.zeros(m, dtype=np.float64)
    np.maximum.at(out, rows, np.where(finite, mag, 0.0))
    out[np.unique(rows[~finite])] = np.inf
    return out


def _sparse_improving_gradient_norms(J, x, lb, ub, d, integer_mask, plain) -> np.ndarray:
    """:func:`improving_gradient_norms` over the stored entries of a sparse ``J``.

    Entry-for-entry the dense formula, with ``(i, j)`` running over the stored
    entries instead of the full ``(m, n)`` grid; see that function for every
    constant. ``plain`` is the row sup-norm already computed by the caller.
    """
    J = sparse.csr_matrix(J, dtype=np.float64)
    m, n = J.shape
    rows = np.repeat(np.arange(m), np.diff(J.indptr))
    cols = J.indices
    v = J.data
    with np.errstate(invalid="ignore"):
        step = -d[rows] * np.sign(v)
        slack = 16.0 * _EPS
        allow = slack * FEASIBLE_DISTANCE_TOL
        up = np.maximum(ub - x, 0.0) + np.minimum(slack * (np.abs(ub) + np.abs(x)), allow)
        down = np.maximum(x - lb, 0.0) + np.minimum(slack * (np.abs(lb) + np.abs(x)), allow)
        room = np.where(step > 0, up[cols], np.where(step < 0, down[cols], 0.0))
        if integer_mask is not None:
            mask = np.asarray(integer_mask, dtype=bool).ravel()
            if mask.size != n:
                raise ValueError(f"integer_mask has {mask.size} entries for {n} columns")
            r = np.clip(np.round(x), np.ceil(lb), np.floor(ub))
            gap = r - x
            to_int = np.abs(gap) + np.minimum(slack * (np.abs(r) + np.abs(x)), allow)
            int_room = np.where(step * np.sign(gap)[cols] > 0, to_int[cols], 0.0)
            int_room = np.where((gap == 0.0)[cols] & (step != 0), to_int[cols], int_room)
            room = np.where(mask[cols], int_room, room)
        frac = np.minimum(1.0, room / FEASIBLE_DISTANCE_TOL)
        contrib = np.abs(v) * frac
    finite = np.isfinite(contrib)
    sums = np.bincount(rows, weights=np.where(finite, contrib, 0.0), minlength=m)
    out = np.minimum(sums, plain)
    out = np.where(d == 0.0, plain, out)
    out[~np.isfinite(plain)] = np.inf
    return np.asarray(out, dtype=np.float64)


def model_integer_mask(model) -> np.ndarray:
    """Flat mask of the model's INTEGER/BINARY columns."""
    from discopt._relax.model_utils import flat_column_flags
    from discopt.modeling.core import VarType

    integral = (VarType.BINARY, VarType.INTEGER)
    return flat_column_flags(model._variables, lambda v: v.var_type in integral)


def evaluator_box(evaluator):
    """``(lb, ub, integer_mask)`` for an evaluator, or ``None`` if it exposes no box.

    Unwraps the cut-augmenting (``_ev``) and bound-override (``_evaluator``) wrappers
    to reach the owning model for integrality. A ``None`` result makes the callers
    fall back to the plain sup-norm, which is exactly the pre-#1284 behaviour.
    """
    try:
        lb, ub = evaluator.variable_bounds
    except AttributeError:
        return None
    inner = evaluator
    model = None
    for _ in range(4):
        model = getattr(inner, "_model", None)
        if model is not None:
            break
        inner = getattr(inner, "_ev", None) or getattr(inner, "_evaluator", None)
        if inner is None:
            break
    mask = None if model is None else model_integer_mask(model)
    lb = np.asarray(lb, dtype=np.float64).ravel()
    if mask is not None and mask.size != lb.size:
        mask = None
    return lb, np.asarray(ub, dtype=np.float64).ravel(), mask


def feasible_distance_cap(grad_norms, term_scale=None, plain_norms=None) -> np.ndarray:
    """Cap on a row's absolute violation: ``FEASIBLE_DISTANCE_TOL * ||grad g_i||_inf``.

    Every feasibility gate in the solver compares a row's violation against a
    tolerance that is ultimately *absolute* — ``ABS_TOL * max(1, ...)`` here,
    ``tol + rtol*scale`` in ``_relax/primal_heuristics``, a bare ``tol`` in
    ``solver._check_constraint_feasibility``. A residual is not, on its own, a
    statement about the point: what makes an absolute residual tolerable is that
    a point carrying it sits within tolerance of a point that satisfies the row.
    The first-order distance to the row's surface is ``violation /
    ||grad g||_inf``, so requiring that distance to stay inside the repo's
    declared ``rel=1e-4`` is the same statement expressed where the user's bounds
    and tolerances live — in variable space.

    Measured (#1254). ``10**y1 + 10**y2 <= 10**z`` with ``y in [-9,-6]``,
    ``z in [-20,0]``: at ``y1=y2=-7, z=-20`` the row is violated by 2.0e-07 and
    every partial derivative is ~2.3e-07 or smaller, so restoring feasibility
    needs ``Δy ~ 0.87`` — a THIRD of that variable's whole box. Every gate
    accepted the point (2e-7 < 1e-6 < 1e-4), it became the incumbent, it met the
    root relaxation bound, and ``solve`` returned ``status="optimal"``,
    ``gap_certified=True`` at ``z = -20`` where the true optimum is ``-6.69897``.
    A false certificate, silent, from an absolute residual alone.

    Why the distance and not the row's term magnitude, which is the other obvious
    way to read "relative to the row". On the Scholtes-regularized MPEC row
    ``x*y <= t`` at ``x = 1, y = 1.67e-08, t = 1e-08``, the residual 6.7e-09 is
    40 % of the row's magnitude — relatively WORSE than #1254's point — yet
    ``dg/dx = 1``, so the point is 6.7e-09 in ``y`` away from feasible and is
    exactly the kind of converged local point the absolute tolerance exists to
    accept (``test_mpec_source_residuals.py`` asserts it must verify). Term
    magnitude cannot separate the two; distance separates them by nine orders.

    Applied as a ``min`` against whatever tolerance the calling gate already
    computes, so it can only ever REJECT a point a gate would have accepted. It
    is inert unless ``||grad g||_inf < 1e-2``, i.e. on a row that is nearly flat
    in EVERY variable — where no small move fixes the residual and calling the
    point near-feasible is not a statement about anything.

    The noise floor is ADDED to the distance allowance, not ``max``-ed with it
    (#1392). A noise floor and an allowance answer different questions — "how
    small a residual can this arithmetic even resolve" and "how far may the point
    sit from the surface" — and the residual carries both, so combining them with
    ``max`` lets the larger one erase the smaller. Measured on ``synthes3`` via
    ``nlp_bb``: the big-M row ``x0 - 10*y9 <= 0`` at ``x0 = 1.0750640431770233e-12``
    (lower bound 0), ``y9 = 0`` evaluates to ``1.0751399770470016e-12`` — the row
    body and its own linear term disagree by 7.6e-17, ordinary double-precision
    noise on a unit-scale evaluation. ``x0`` has exactly ``1.0750640431770233e-12``
    of room to its bound, so the distance allowance is that same number, 7.6e-17
    BELOW the violation: the cap rejected the point over a shortfall four orders
    of magnitude under its own declared floor, and the whole solve returned
    ``status="error"`` with a correct incumbent (68.00974056776073 against
    minlplib's proven ``=opt=`` 68.00974052) withheld. Adding the floor keeps every
    recorded rejection — #1254's point is 2.0e-7 against an allowance of 2.3e-11,
    #770's violations are 0.4-17.6 — since a 1e-12 addition cannot reach a
    violation nine orders above it.

    The absolute floor is itself held to the distance rule (#2312):
    ``min(SMALL_ROW_ABS_FLOOR, FEASIBLE_DISTANCE_TOL * plain_norms)``. A residual
    of 1e-12 on a row whose LARGEST partial derivative is ``G`` puts the point
    ``1e-12 / G`` from the row, more than the declared 1e-4 once ``G < 1e-8``.
    Measured: #1254's model with ``y`` shifted six decades down (every partial
    ~5e-13) was certified ``optimal`` at ``z = -20`` against the optimum
    -12.699, the 2e-13 residual sitting under the bare 1e-12 floor; and on
    ``x / y <= 0`` with ``y = 1e12`` the floor alone accepted ``x = 1``.
    ``plain_norms`` is the row's plain sup-norm ``max_j |J_ij|`` over EVERY
    column, not the improving-direction norm ``grad_norms``: a column pinned at
    the bound that blocks it (#1392's synthes3 row) shrinks ``grad_norms`` but
    leaves the arithmetic's noise unchanged, so it must keep its floor. Omitted,
    it defaults to ``grad_norms`` (callers that pass the plain norm there). Where
    the plain norm is exactly 0 or not finite there is no distance to hold the
    floor to, and the absolute floor stays.
    """
    g = np.abs(np.asarray(grad_norms, dtype=np.float64))
    p = g if plain_norms is None else np.abs(np.asarray(plain_norms, dtype=np.float64))
    p = np.broadcast_to(p, g.shape)
    # Cancellation noise is not a distance: a row built from terms of magnitude
    # 1e5 carries ~1e-9*1e5 of pure floating-point residual no matter where the
    # point is, and a cap that cut into that would reject points for the
    # arithmetic's rounding rather than for their position.
    # ``test_polish_feasibility_gate_1199`` holds the boundary this protects.
    with np.errstate(invalid="ignore", over="ignore"):
        held = (p > 0.0) & np.isfinite(p)
        floor = np.where(
            held,
            np.minimum(SMALL_ROW_ABS_FLOOR, FEASIBLE_DISTANCE_TOL * np.where(held, p, 0.0)),
            SMALL_ROW_ABS_FLOOR,
        )
    if term_scale is not None:
        floor = np.maximum(floor, CANCELLATION_RTOL * np.abs(np.asarray(term_scale, np.float64)))
    cap = floor + FEASIBLE_DISTANCE_TOL * g
    return np.where(np.isfinite(g), cap, np.inf)


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of a feasibility verification.

    ``objective`` is the point's TRUE objective in model units (MAXIMIZE
    un-negated), or ``None`` when it was not requested or could not be computed.
    ``reason`` names the first failing check — for logs, never for control flow.
    """

    ok: bool
    objective: Optional[float] = None
    reason: str = ""

    def __bool__(self) -> bool:
        return self.ok


def _sense_str(con) -> Optional[str]:
    """``Constraint.sense`` is a ``str`` on some paths and an enum on others."""
    s = con.sense
    if not isinstance(s, str):
        s = getattr(s, "value", None)
    return s if s in ("<=", ">=", "==") else None


def _row_violation(val: float, sense: str) -> float:
    """Signed violation of ``body <sense> 0``, ``<= 0`` meaning satisfied."""
    if sense == "<=":
        return val
    if sense == ">=":
        return -val
    return abs(val)


@dataclass(frozen=True)
class ColumnLayout:
    """A model's flat columns, read from ``model._variables`` in ONE pass.

    ``sizes[k]`` is variable ``k``'s element count and ``ends`` their running sum;
    ``lb``/``ub`` are the stored bounds raveled as they are (no broadcasting, so a
    bound stored at another shape than its variable leaves them shorter or longer
    than ``ends[-1]``, exactly as :func:`~discopt._relax.model_utils.
    flat_variable_bounds` returns them); ``is_int`` is the flat INTEGER/BINARY mask
    (:func:`model_integer_mask`).

    Not a cache: it is built per :func:`verify_point` call and dropped, so it can
    never go stale against a bound tightened in place. It exists because
    ``verify_point`` used to walk ``model._variables`` about eight times (twice in
    each :func:`check_variable_bounds`, in :func:`snap_integers`, and for the box of
    the scale-aware row test) -- 0.7-1.1 s a call on watercontamination0202's
    106,711 scalar variables, enough to carry a heuristic past its time cap (#2723).
    """

    variables: tuple
    sizes: np.ndarray
    ends: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    is_int: np.ndarray

    @property
    def total(self) -> int:
        return int(self.ends[-1]) if self.ends.size else 0

    @property
    def bounds_match(self) -> bool:
        """Every bound stored at its variable's size (the vectorized test applies)."""
        return bool(self.lb.shape[0] == self.total and self.ub.shape[0] == self.total)


def column_layout(model) -> ColumnLayout:
    """The :class:`ColumnLayout` of ``model``, from one pass over its variables."""
    from discopt._relax.model_utils import _all_scalar, flat_bounds_of
    from discopt.modeling.core import VarType

    variables = tuple(model._variables)
    n = len(variables)
    integral = (VarType.INTEGER, VarType.BINARY)
    int_var = np.fromiter((v.var_type in integral for v in variables), dtype=bool, count=n)
    # ``np.intp``, not ``np.int64``: ``np.repeat`` casts its counts to ``intp``
    # under the "safe" rule, and on wasm32 (Pyodide, the browser page) ``intp`` is
    # int32, so int64 counts raised there and every certificate check failed.
    if n and _all_scalar(variables):
        sizes = np.ones(n, dtype=np.intp)
    else:
        sizes = np.fromiter((int(getattr(v, "size", 1)) for v in variables), np.intp, n)
    lb, ub = flat_bounds_of(variables)
    if n == 0:
        return ColumnLayout(variables, sizes, sizes.copy(), lb, ub, np.zeros(0, dtype=bool))
    return ColumnLayout(variables, sizes, np.cumsum(sizes), lb, ub, np.repeat(int_var, sizes))


def check_variable_bounds(
    model, x_flat: np.ndarray, *, layout: Optional[ColumnLayout] = None
) -> VerifyResult:
    """Variable bounds + integrality against the ORIGINAL declared model.

    Bounds use ``abs_tol + rel_tol * |bound|``. Unlike the old *constraint*
    tolerance this is keyed on the bound — a real scale — not on the residual, so
    it is not self-referential: a local NLP returns a bound-active variable a few
    ULPs off its bound, and on a large-magnitude bound (``tanksize`` x41 lb=536) a
    4e-6 absolute slack is 8e-9 relative, inside the regime the whole solver
    operates in.

    INTEGER/BINARY columns do NOT get that relative slack (#2253). The ULP
    argument is about a continuous value sitting on a bound; an integer column is
    claimed at its rounded value (see :func:`snap_integers`), and on a bound of
    magnitude 1e4 or more ``1e-4 * |bound|`` is a whole integer or more, so the
    relative test accepted ``x = 99990`` for ``lb = 100000``. An integer column
    must be within :data:`INT_TOL` of an integer, and that integer must lie in
    ``[ceil(lb - INT_TOL), floor(ub + INT_TOL)]`` — the integer hull of the
    declared box, with the same rounding tolerance used for integrality so a
    bound stored as ``2.0000000001`` still admits ``2``.

    The test is vectorized over the flat point (#2491): the per-variable loop it
    replaced spent 0.9 s per call on watercontamination0202's 106,718 scalar
    variables, and :func:`verify_point` calls it twice, so a heuristic's final
    verification ran 2.6 s past its deadline. The verdict is the loop's: the first
    variable (in declaration order) holding a failing element is judged again by
    :func:`_check_one_variable`, whose reason is returned. ``layout`` is the
    model's :func:`column_layout`, when the caller already has it (#2723).
    """
    if layout is None:
        layout = column_layout(model)
    variables = layout.variables
    if not variables:
        return VerifyResult(True)
    x_flat = np.asarray(x_flat, dtype=np.float64)
    sizes = layout.sizes
    ends = layout.ends
    total = layout.total

    def per_variable() -> VerifyResult:
        off = 0
        for v, size in zip(variables, sizes.tolist()):
            vals = x_flat[off : off + size]
            if vals.shape[0] != size:
                return VerifyResult(False, None, f"length mismatch at variable {v.name!r}")
            res = _check_one_variable(v, vals)
            if not res.ok:
                return res
            off += size
        return VerifyResult(True)

    if total > x_flat.shape[0]:
        # A short point: judged variable by variable, so an earlier variable's
        # violation is reported ahead of the mismatch, as it always was.
        return per_variable()
    if not layout.bounds_match:
        # A bound stored at another shape than its variable (a scalar over a block)
        # broadcasts in the per-variable test; judge it there.
        return per_variable()
    lb, ub, is_int = layout.lb, layout.ub, layout.is_int
    vals = x_flat[:total]
    with np.errstate(invalid="ignore"):
        rounded = np.round(vals)
        bad_int = is_int & (
            (np.abs(vals - rounded) > INT_TOL)
            | (rounded < np.ceil(lb - INT_TOL))
            | (rounded > np.floor(ub + INT_TOL))
        )
        bad_cont = ~is_int & (
            (vals < lb - (ABS_TOL + BOUND_REL_TOL * np.abs(lb)))
            | (vals > ub + (ABS_TOL + BOUND_REL_TOL * np.abs(ub)))
        )
    bad = np.flatnonzero(bad_int | bad_cont)
    if bad.size == 0:
        return VerifyResult(True)
    k = int(np.searchsorted(ends, bad[0], side="right"))
    off = int(ends[k] - sizes[k])
    res = _check_one_variable(variables[k], x_flat[off : off + int(sizes[k])])
    if res.ok:
        raise AssertionError(
            f"check_variable_bounds: variable {variables[k].name!r} failed the vector "
            "test and passed the per-variable one"
        )
    return res


def _check_one_variable(v, vals: np.ndarray) -> VerifyResult:
    """One variable's bounds and integrality: the per-variable test of
    :func:`check_variable_bounds`, with its reason strings."""
    from discopt.modeling.core import VarType

    lb_flat = np.asarray(v.lb, dtype=np.float64).flatten()
    ub_flat = np.asarray(v.ub, dtype=np.float64).flatten()
    if v.var_type in (VarType.INTEGER, VarType.BINARY):
        rounded = np.round(vals)
        if np.any(np.abs(vals - rounded) > INT_TOL):
            return VerifyResult(False, None, f"variable {v.name!r} not integral")
        int_lb = np.ceil(lb_flat - INT_TOL)
        int_ub = np.floor(ub_flat + INT_TOL)
        if np.any(rounded < int_lb) or np.any(rounded > int_ub):
            return VerifyResult(False, None, f"variable {v.name!r} out of bounds")
    else:
        lb_tol = ABS_TOL + BOUND_REL_TOL * np.abs(lb_flat)
        ub_tol = ABS_TOL + BOUND_REL_TOL * np.abs(ub_flat)
        if np.any(vals < lb_flat - lb_tol) or np.any(vals > ub_flat + ub_tol):
            return VerifyResult(False, None, f"variable {v.name!r} out of bounds")
    return VerifyResult(True)


def snap_integer_columns(x: np.ndarray, int_idx) -> np.ndarray:
    """``x`` with the columns in ``int_idx`` rounded to their nearest integer.

    The index-keyed primitive behind :func:`snap_integers`, for the matrix paths
    (``StdForm.int_idx``, the MILP engine's offset list) that have no ``Model``.
    See :func:`snap_integers` for why every feasibility test on a point with
    integer columns has to run on the snapped vector.
    """
    x = np.asarray(x, dtype=np.float64)
    idx = np.asarray(int_idx, dtype=np.int64).ravel()
    if idx.size == 0:
        return x
    out = x.copy()
    out[idx] = np.round(out[idx])
    return out


def snap_integers(
    model, x_flat: np.ndarray, *, layout: Optional[ColumnLayout] = None
) -> np.ndarray:
    """``x_flat`` with every INTEGER/BINARY column rounded to its nearest integer.

    A point is only ever *claimed* at its integral realisation: a solver that
    reports ``z = 1e-6`` for a binary is claiming ``z = 0``, and the value it
    reports for the objective is the value of the claim, not of the fractional
    point it happened to compute. Verifying the fractional point instead lets a
    column inside :data:`INT_TOL` carry ``M * INT_TOL`` of constraint slack — on a
    big-M row (``x <= 1e7 z``) that is 10 units of violation bought with 1e-6 of
    fractionality, enough to certify an *optimal* value below the true optimum.

    Snapping is a no-op on a genuinely integral point (``round`` of an exact
    integer is that integer, bit for bit), so this only ever rejects points whose
    feasibility rests on fractionality the solver has already declared absent.

    Callers must run :func:`check_variable_bounds` FIRST, which proves every such
    column is within :data:`INT_TOL` of an integer; the snap then moves each by at
    most that much.

    A short point snaps only the variables it holds whole, as it always did.
    ``layout`` is the model's :func:`column_layout`, when the caller already has it.
    """
    out = np.array(x_flat, dtype=np.float64, copy=True)
    if layout is not None:
        # The variables lying wholly inside the point, then their integer columns.
        n_whole = int(np.searchsorted(layout.ends, out.shape[0], side="right"))
        upto = int(layout.ends[n_whole - 1]) if n_whole else 0
        idx = np.flatnonzero(layout.is_int[:upto])
        out[idx] = np.round(out[idx])
        return out
    from discopt.modeling.core import VarType

    off = 0
    for v in model._variables:
        size = int(getattr(v, "size", 1))
        if off + size > out.shape[0]:
            break
        if v.var_type in (VarType.INTEGER, VarType.BINARY):
            out[off : off + size] = np.round(out[off : off + size])
        off += size
    return out


def jacobian_row_scales(J: np.ndarray, x_flat: np.ndarray) -> np.ndarray:
    """``max_j |J_ij| * |x_j|`` per row — the row's first-order term magnitude.

    **The one definition of this quantity.** It is not private, because three
    call sites need it and #1151 was in part a consequence of there having been
    three *copies*: this module's incumbent gate, ``validation/examiner.py``'s
    scaled primal-feasibility check, and ``_dual_recovery``'s active-set test all
    carried the same expression written out by hand. Fixing one left the other
    two vouching for exactly the point the fixed one rejects — measured, on the
    #1151 witness: ``verify_point`` rejected the row at 9.276e-04 while the
    examiner reported ``[PASS] primal_con_feas (scaled)`` and ``_dual_recovery``
    admitted the row into its active set. Import this rather than re-deriving it.

    Not floored: callers apply their own floor (``max(1, |rhs_i|, …)``), and
    flooring ``|x_j|`` *inside* the max is precisely the #1151 defect — see the
    module docstring. Returns zeros where every term of a row vanishes; the
    caller's floor is what keeps such a row on the plain absolute tolerance.

    **Non-finite rows return 0.0**, i.e. the caller's floor, i.e. the plain
    absolute tolerance — the STRICTEST answer, and the same direction
    :func:`_row_scales_and_gradients` already takes when the Jacobian is
    unavailable. This is
    not hypothetical: an unbounded derivative at a variable pinned to zero
    (``d/dx log(x)`` at ``x = 0``) makes ``inf * 0`` a NaN, and a NaN scale
    propagates into ``violation / row_scale`` as a NaN that compares False
    against every tolerance. Reported by the second review pass on #1157: the
    guard lived in ``_row_scales_and_gradients`` and did not survive being
    factored out here,
    so the two consumers that call this directly emitted a numpy RuntimeWarning
    and a spurious ``[FAIL] primal_con_feas (scaled)`` with ``scale=nan``. Note
    the pre-#1151 floored form gave that row ``inf`` and so an INFINITE
    tolerance, passing it unconditionally; 0.0 keeps the safe direction while
    dropping the warning and the bogus detail line.
    """
    scales, _all_finite = _jacobian_row_scales_checked(J, x_flat)
    return scales


def _jacobian_row_scales_checked(J: np.ndarray, x_flat: np.ndarray) -> tuple[np.ndarray, bool]:
    """:func:`jacobian_row_scales` plus "was every row finite?".

    Split out so :func:`_row_scales_and_gradients` can keep its **whole-batch**
    fallback: one
    non-finite row there sends *every* suspect row to the Jacobian-free bound.
    Zeroing per row instead would leave the co-occurring rows on their own
    (larger) scales, which is looser than what that function did before this
    helper existed — a relaxation, in the accepting direction, smuggled in by a
    refactor. The public helper's per-row 0.0 is right for callers that have no
    batch to fall back for.
    """
    xw = np.abs(np.asarray(x_flat, dtype=np.float64))
    if sparse.issparse(J):
        # NOT np.asarray(J): on a scipy sparse matrix that returns a 0-d OBJECT
        # array rather than raising, so the shape checks below would report
        # "expected a 2-D Jacobian, got shape ()" for a perfectly good Jacobian.
        return _sparse_row_scales_checked(J, xw)
    J = np.asarray(J, dtype=np.float64)
    if J.ndim != 2:
        raise ValueError(f"expected a 2-D Jacobian, got shape {J.shape}")
    if J.shape[1] != xw.shape[0]:
        raise ValueError(f"Jacobian has {J.shape[1]} columns, point has {xw.shape[0]}")
    if J.shape[0] == 0:
        return np.zeros(0, dtype=np.float64), True
    # ``inf * 0`` is NaN and numpy warns; the result is discarded either way, so
    # the warning is noise on a path that has already decided what to do.
    with np.errstate(invalid="ignore"):
        terms = np.abs(J) * xw[None, :]
    finite = np.isfinite(terms)
    all_finite = bool(finite.all())
    if not all_finite:
        # Any non-finite term makes the whole row's magnitude unestimatable.
        terms = np.where(finite, terms, 0.0)
        bad_rows = ~finite.all(axis=1)
        scales = np.asarray(terms.max(axis=1), dtype=np.float64)
        scales[bad_rows] = 0.0
        return scales, False
    return np.asarray(terms.max(axis=1), dtype=np.float64), True


def _sparse_row_scales_checked(J, xw: np.ndarray) -> tuple[np.ndarray, bool]:
    """:func:`_jacobian_row_scales_checked` for a sparse ``J``, same answers.

    Kept in the same module and reached from the same entry point rather than
    written out at the call site: #1151 was in part a consequence of this
    quantity existing as three hand-written copies, and a sparse fourth copy
    would be the same mistake in a new representation.

    ``max_j |J_ij| * |x_j|`` is a maximum of NON-NEGATIVE terms, which is what
    makes the sparse form exact rather than an approximation: a structurally
    absent entry contributes ``0``, and zero cannot raise a maximum over
    non-negative values. A row with no stored entries therefore scores 0.0 —
    the same answer the dense path gives for a row of zeros, and the caller's
    floor then holds it to the plain absolute tolerance.
    """
    if J.shape[1] != xw.shape[0]:
        raise ValueError(f"Jacobian has {J.shape[1]} columns, point has {xw.shape[0]}")
    m = int(J.shape[0])
    if m == 0:
        return np.zeros(0, dtype=np.float64), True

    if not np.isfinite(xw).all():
        # The one place where sparsity would LOOSEN the answer, so it is handled
        # before the product rather than discovered after it. A dense row has an
        # entry in every column, so a non-finite ``x_j`` poisons every row: the
        # term is ``inf`` where ``J_ij != 0`` and ``|0| * inf = NaN`` where it is
        # zero, and either way ``~finite.all(axis=1)`` marks the row. Sparsity
        # drops exactly the ``|0| * inf`` half, so a structurally absent entry
        # would quietly leave the row finite and hand the caller a LARGER scale —
        # a more permissive activity test, which is the #1151 failure direction.
        # Reproduce the dense verdict instead: every row unestimatable.
        return np.zeros(m, dtype=np.float64), False

    # ``inf * 0`` is NaN and numpy warns; the result is discarded either way.
    with np.errstate(invalid="ignore"):
        terms = abs(J).multiply(xw[None, :])
    terms = sparse.csr_matrix(terms, dtype=np.float64)

    finite = np.isfinite(terms.data)
    all_finite = bool(finite.all())
    if all_finite:
        scales = terms.max(axis=1).toarray().ravel()
        return np.asarray(scales, dtype=np.float64), True

    # Any non-finite term makes the whole row's magnitude unestimatable. Map each
    # stored entry back to its row through the CSR row pointers -- the sparse
    # equivalent of ``~finite.all(axis=1)``.
    row_of_entry = np.repeat(np.arange(m), np.diff(terms.indptr))
    bad_rows = np.zeros(m, dtype=bool)
    bad_rows[row_of_entry[~finite]] = True
    terms.data = np.where(finite, terms.data, 0.0)
    scales = np.asarray(terms.max(axis=1).toarray().ravel(), dtype=np.float64)
    scales[bad_rows] = 0.0
    return scales, False


#: The last of the moves that :func:`moves_repair` tries is this power of a quarter of the
#: first, the least part of ``1e-6`` of a number that changes it.
MOVE_PARTS = 16
#: How often :func:`moves_repair` halves the way to where a function ends.
END_HALVINGS = 45


def moves_repair(
    evaluator,
    x_flat: np.ndarray,
    J_rows,
    rows: np.ndarray,
    rhs,
    way,
    viol,
    within,
    reach: float = ABS_TOL,
) -> np.ndarray:
    """Which of the violated ``rows`` a small move of the point repairs.

    The move is the one that :func:`jacobian_row_scales` allows for: every column by
    ``reach`` of itself, the way its slope says, or by a part of that where the function
    turns or its domain ends before, up to that end: ``sqrt(t) <= 0`` holds nowhere else.
    ``J_rows`` is the Jacobian of ``rows``, ``way`` is 1 where
    the body must fall and -1 where it must rise, and a row is repaired once its violation
    ``viol`` is at most ``within`` or a hundredth of itself: a move in a linear row is exact
    but for rounding.

    Rows that move the columns they share the same way are tried at once.
    """
    x = np.asarray(x_flat, dtype=np.float64)
    J = sparse.csr_matrix(J_rows, dtype=np.float64)
    way = np.asarray(way, dtype=np.float64)
    enough = np.maximum(np.asarray(within, np.float64), 0.01 * np.asarray(viol, np.float64))
    # A column whose slope is 0 stays, for the sake of the row that has it.
    turn = -np.sign(J.data) * np.repeat(way, np.diff(J.indptr))
    done = np.zeros(len(rows), dtype=bool)
    left = list(range(len(rows)))
    while left:
        moves = np.full(x.size, np.nan)
        here, later = [], []
        for i in left:
            entries = slice(J.indptr[i], J.indptr[i + 1])
            columns, wants = J.indices[entries], turn[entries]
            has = moves[columns]
            if np.all(np.isnan(has) | (has == wants)):
                moves[columns] = wants
                here.append(i)
            else:
                later.append(i)
        step = reach * np.abs(x) * np.where(np.isnan(moves), 0.0, moves)
        group = np.array(here)

        def repaired(at: np.ndarray, part: float) -> tuple[np.ndarray, np.ndarray]:
            """Which rows ``at`` hold after ``part`` of the move, and which have a value."""
            with np.errstate(all="ignore"):
                g = np.asarray(evaluator.evaluate_constraints(x + part * step), dtype=np.float64)
                value = way[at] * (g[rows[at]] - rhs[at])
            defined = np.isfinite(value)
            return defined & (value <= enough[at]), defined

        end = np.full(len(rows), np.nan)  # the least part without a value
        for k in range(MOVE_PARTS + 1):
            now, defined = repaired(group, 0.25**k)
            end[group[~defined]] = 0.25**k
            done[group] |= now
            group = group[~done[group]]
            if group.size == 0:
                break
        for i in group[np.isfinite(end[group])]:
            low, high = end[i] / 4, end[i]
            for _ in range(END_HALVINGS):
                part = (low + high) / 2
                now, defined = repaired(np.array([i]), part)
                if now[0]:
                    done[i] = True
                    break
                low, high = (part, high) if defined[0] else (low, part)
        left = later
    return done


def screen_jacobian(evaluator, x_flat: np.ndarray):
    """The constraint Jacobian at ``x_flat``: scipy CSR when the evaluator has one.

    #1619 B-12a: the dense ``evaluate_jacobian`` is an ``(m, n)`` scatter of a
    natively sparse tape, so on a collocation model the post-solve screen was
    quadratic in the mesh (cProfile at nfe=2400: 4.8 s in this screen against 3.3 s
    for the solve itself). Every consumer below is sparse-aware, and the CSR form is
    the same matrix (see ``TapeNLPEvaluator.evaluate_sparse_jacobian``: its
    structure is the tape's exact COO, so it is *exactly* the dense matrix).

    Only an evaluator declaring ``sparse_jacobian_is_exact`` is asked: the tape,
    the ``AffineEvaluator`` (#1743: its Jacobian is the exact constant matrix, held
    CSR), and a wrapper forwarding either's declaration (#2709: the solver's
    cut-augmented node evaluator used to fall to the dense ``(m, n)`` scatter here
    because the gate named classes). The legacy JAX evaluator's sparse form can
    take its pattern from a nonzero mask traced at one interior point, which is
    not guaranteed to cover an entry that vanishes there; it does not declare
    exactness, so the screen keeps it on its dense Jacobian.
    """
    import scipy.sparse as sp

    if getattr(evaluator, "sparse_jacobian_is_exact", False) is True:
        jac = evaluator.evaluate_sparse_jacobian(x_flat)
        if sp.issparse(jac):
            return jac
    return np.asarray(evaluator.evaluate_jacobian(x_flat), dtype=np.float64)


def _jacobian_if_any(evaluator, x_flat: np.ndarray):
    """:func:`screen_jacobian`, or ``None``: the caller then has the Jacobian-free bound,
    which is stricter."""
    try:
        return screen_jacobian(evaluator, x_flat)
    except Exception as exc:  # noqa: BLE001 - reported, not swallowed
        logger.debug("feasibility: Jacobian unavailable, using the stricter bound: %s", exc)
        return None


def _row_scales_and_gradients(
    evaluator, x_flat: np.ndarray, rows: np.ndarray, box=None, jacobian=None
):
    """``(max_j |J_ij| * |x_j|, gradient norm, max_j |J_ij|)`` for the given rows, or
    ``(None, None, None)``. ``jacobian`` is the one at ``x_flat``, where it is known.

    The middle entry is the improving-move norm when ``box`` is given (#1284),
    else the plain sup-norm; the last is always the plain sup-norm, which holds
    :func:`feasible_distance_cap`'s floor to the distance rule (#2312).

    Both halves of the tolerance from ONE Jacobian evaluation: the term magnitude
    says how big the row is, the gradient sup-norm says how far the point is from
    satisfying it, and the two must be read off the same matrix.

    The first product is the first-order magnitude of the row's *j*-th term; see
    the module docstring (#1151) for why flooring ``|x_j|`` at 1 turns this from a
    row-scale estimate into a ``1/|x_j|`` amplification of the tolerance, and how
    that produced a reported objective below the global minimum. It is floored at
    1 by the caller (``max(anchor, scale)`` with ``anchor >= 1``), so a row all of
    whose terms vanish at the point is held to the plain absolute tolerance rather
    than to zero — and then capped from above by :func:`feasible_distance_cap`,
    which is what keeps that floor from vouching for a point no small move can
    make feasible (#1254).

    ``None`` means the Jacobian was unavailable, and the caller must then fall
    back to the Jacobian-free bound — which is STRICTER, so the fallback can only
    reject a point the full form would have accepted. It can never accept one the
    full form would reject.
    """
    J = _jacobian_if_any(evaluator, x_flat) if jacobian is None else jacobian
    if J is None:
        return None, None, None
    if J.ndim != 2 or J.shape[0] <= int(rows.max()):
        logger.debug("feasibility: Jacobian shape %s cannot cover rows; stricter bound", J.shape)
        return None, None, None
    # The suspect rows, sliced once (#2706: a sparse fancy-index per use was three).
    J_rows = J[rows, :]
    sub, all_finite = _jacobian_row_scales_checked(J_rows, x_flat)
    if not all_finite:
        logger.debug("feasibility: non-finite Jacobian entry; stricter bound")
        return None, None, None
    plain = jacobian_row_gradient_norms(J_rows)
    if box is None:
        return sub, plain, plain
    lb, ub, int_mask, direction = box
    return sub, improving_gradient_norms(J_rows, x_flat, lb, ub, direction, int_mask), plain


#: Roundings of its largest term by which floating point may be off on a row: a row of a
#: thousand terms is off by about as many units in the last place.
ROW_ROUNDINGS = 2.0**10


def _every_column_has_room(x: np.ndarray, layout: ColumnLayout) -> bool:
    """Whether every column can make up for the rounding of its own term: a move by
    :data:`FEASIBLE_DISTANCE_TOL` either way is in its box, and is more than that rounding.
    Then there is no row for :func:`_rows_that_rounding_decides`, and no Jacobian to take."""
    if layout.is_int.any() or layout.lb.size != x.size:
        return False
    room = np.minimum(x - layout.lb, layout.ub - x)
    most = FEASIBLE_DISTANCE_TOL / (ROW_ROUNDINGS * _EPS / 2)
    return bool(np.all((room >= FEASIBLE_DISTANCE_TOL) & (np.abs(x) <= most)))


def _rows_that_rounding_decides(
    J, x_flat: np.ndarray, val: np.ndarray, sense_code: np.ndarray, layout: ColumnLayout
) -> tuple[np.ndarray, np.ndarray]:
    """By how much rounding may be off on each row at ``x_flat``, and the rows whose verdict
    is within that: their violation, from the residual ``val``, and
    :func:`feasible_distance_cap` are no further apart.

    ``2^53 x + z - 2^53 y <= 0`` is 0 at ``x = y = z = 1``, and exactly 1. ``3 x >= 1e6`` is 0
    at ``x = fl(1e6 / 3)``, and exactly ``-6e-11``: with that ``x`` at its upper bound no point
    of the model meets the row (#2927)."""
    decided = np.zeros(val.size, dtype=bool)
    if J.ndim != 2 or J.shape[0] < val.size or 0 in J.shape:
        return np.zeros(val.size), decided
    scales, _ = _jacobian_row_scales_checked(J[: val.size, :], x_flat)
    with np.errstate(invalid="ignore"):
        off = ROW_ROUNDINGS * _EPS / 2 * scales
        over = np.where(sense_code == 1, val, np.where(sense_code == 2, -val, np.abs(val))) + off
        rows = np.flatnonzero((over > 0.0) & (off > SMALL_ROW_ABS_FLOOR))
    if rows.size:
        # An equality may have to fall or to rise, by a sign that the rounding can hide.
        falls, rises = _distance_caps(J[rows, :], x_flat, layout)
        may_fall = (sense_code[rows] == 1) | ((sense_code[rows] == 3) & (val[rows] >= -off[rows]))
        may_rise = (sense_code[rows] == 2) | ((sense_code[rows] == 3) & (val[rows] <= off[rows]))
        cap = np.minimum(np.where(may_fall, falls, np.inf), np.where(may_rise, rises, np.inf))
        decided[rows] = over[rows] > cap
    return off, decided


def _distance_caps(J_rows, x_flat: np.ndarray, layout: ColumnLayout) -> tuple:
    """:func:`feasible_distance_cap` of rows whose body must fall, and must rise."""
    plain = jacobian_row_gradient_norms(J_rows)
    if layout.lb.size != np.asarray(x_flat).size:
        both = feasible_distance_cap(plain, None, plain)
        return both, both
    lb, ub, ints = layout.lb.copy(), layout.ub.copy(), layout.is_int.copy()

    def cap(way: float) -> np.ndarray:
        to = np.full(plain.size, way)
        norms = improving_gradient_norms(J_rows, x_flat, lb, ub, to, ints)
        return feasible_distance_cap(norms, None, plain)

    return cap(1.0), cap(-1.0)


def check_constraints(
    model, x_flat: np.ndarray, evaluator=None, *, layout: Optional[ColumnLayout] = None
) -> VerifyResult:
    """Every constraint row, enumerated from the evaluator's own row map.

    ``layout`` is the model's :func:`column_layout`, when the caller already has it.
    """
    if evaluator is None:
        # #75: via the dispatcher, so the selected backend is honoured and the
        # jax import stays inside its fallback. A direct `cached_evaluator`
        # import here put JAX on every solve that validates a point.
        from discopt._tape_nlp_evaluator import make_evaluator

        evaluator = make_evaluator(model)
    verdict = _row_verdicts(model, x_flat, evaluator, layout=layout)
    if verdict.error is not None:
        return VerifyResult(False, None, verdict.error)
    if not np.any(verdict.failed):
        return VerifyResult(True)
    return verdict.refusal(np.nonzero(verdict.failed)[0])


@dataclass(frozen=True)
class _RowVerdicts:
    """Per-row outcome of :func:`check_constraints`'s test.

    ``failed[i]`` is the verdict on flat row ``i``; ``viol`` its violation and
    ``allowed`` the allowance it was judged against (``ABS_TOL * anchor`` for a row
    that never became a suspect). ``error`` is set, and the arrays are empty, when
    the rows could not be judged at all -- a caller must then refuse to vouch.
    ``scaled`` records whether the scale-aware allowance was computed. ``rounding`` is by how
    much floating point may be off on each row, or ``None`` where that was not asked.
    ``beyond_repair`` marks the rows that failed :func:`moves_repair` alone.
    """

    failed: np.ndarray
    viol: np.ndarray
    allowed: np.ndarray
    scaled: bool = False
    error: Optional[str] = None
    rounding: Optional[np.ndarray] = None
    beyond_repair: Optional[np.ndarray] = None

    def refusal(self, bad: np.ndarray) -> VerifyResult:
        """Names the worst of the rows ``bad``."""
        w = int(bad[int(np.argmax(self.viol[bad] - self.allowed[bad]))])
        if self.beyond_repair is not None and self.beyond_repair[w]:
            why = ", and no small move repairs it"
        else:
            why = f" (allowed {self.allowed[w]:.3e})" if self.scaled else ""
        return VerifyResult(False, None, f"row {w} violated by {self.viol[w]:.3e}{why}")


def _row_verdicts(
    model,
    x_flat: np.ndarray,
    evaluator,
    *,
    undefined_is_violated: bool = False,
    layout: Optional[ColumnLayout] = None,
) -> _RowVerdicts:
    """Per-row verdicts. A non-finite residual refuses the whole judgement, unless
    ``undefined_is_violated`` (#1779): then that row alone is failed, with infinite
    violation -- a row undefined at the point does not hold there. Only
    :class:`DeclaredLogic` asks for it, whose rows may sit in an inactive disjunct
    where being undefined is no evidence against the point.
    """
    empty = np.zeros(0, dtype=np.float64)

    def refuse(reason: str) -> _RowVerdicts:
        return _RowVerdicts(np.zeros(0, dtype=bool), empty, empty, error=reason)

    if evaluator.n_constraints <= 0:
        return _RowVerdicts(np.zeros(0, dtype=bool), empty, empty)

    g = np.asarray(evaluator.evaluate_constraints(x_flat), dtype=np.float64)
    row_map = evaluator.constraint_row_map()
    n_rows = row_map[-1][1] if row_map else 0
    if g.shape[0] < n_rows:
        # The evaluator produced fewer rows than its own map claims. Refuse to
        # vouch rather than check a prefix.
        return refuse(f"evaluator produced {g.shape[0]} rows, map wants {n_rows}")

    # Pass 1 — residuals under the Jacobian-FREE (stricter) bound. Rows that
    # clear this also clear the scale-aware bound, which is never smaller, so the
    # Jacobian is computed only when some row is actually near or over the line.
    #
    # Vectorized over rows (#2723): the per-row Python loop it replaced cost ~0.7 s
    # on watercontamination0202's 107,209 rows. Only the per-CONSTRAINT work (its
    # sense and rhs) stays in Python. The verdict is the loop's, element for
    # element: a row no constraint covers keeps violation 0 and anchor 1, and the
    # refusals come in row order -- an unknown sense refuses unless a non-finite
    # residual sits in an earlier row, which refuses first.
    sense_code = np.zeros(n_rows, dtype=np.int8)  # 0 uncovered, 1 <=, 2 >=, 3 ==
    rhs_row = np.zeros(n_rows, dtype=np.float64)
    codes = {"<=": 1, ">=": 2, "==": 3}
    bad_sense_at = None
    for start, stop, con in row_map:
        sense = _sense_str(con)
        if sense is None:
            bad_sense_at = (start, con)
            break
        # Honour Constraint.rhs. Bodies built through the operator API are
        # normalised to rhs == 0, but the field is settable and the evaluator
        # compiles the BODY ONLY, so `body <sense> rhs` must be re-centred here.
        sense_code[start:stop] = codes[sense]
        rhs_row[start:stop] = float(getattr(con, "rhs", 0.0) or 0.0)
    covered = sense_code > 0
    val = g[:n_rows] - rhs_row
    nonfinite = covered & ~np.isfinite(val)
    if bad_sense_at is not None:
        start, con = bad_sense_at
        early = np.flatnonzero(nonfinite[:start])
        if early.size and not undefined_is_violated:
            return refuse(f"non-finite residual in row {int(early[0])}")
        return refuse(f"unknown constraint sense {con.sense!r}")
    if not undefined_is_violated and np.any(nonfinite):
        return refuse(f"non-finite residual in row {int(np.flatnonzero(nonfinite)[0])}")
    undefined = nonfinite
    judged = covered & ~undefined
    with np.errstate(invalid="ignore"):
        signed = np.where(sense_code == 1, val, np.where(sense_code == 2, -val, np.abs(val)))
    viol = np.where(judged, signed, 0.0)
    direction = np.where(judged & (viol > 0.0), np.where(sense_code == 2, -1.0, np.sign(val)), 0.0)
    anchor = np.where(judged, np.maximum(1.0, np.abs(rhs_row)), 1.0)
    allowed = ABS_TOL * anchor
    failed = np.zeros(n_rows, dtype=bool)

    # Pass 1 selects the rows that could fail EITHER bound. The absolute bound is
    # ``ABS_TOL * anchor``; the small-row cap (#1254) has no positive lower bound
    # (its floor shrinks with the row's gradient, #2312), so any violated row is a
    # candidate too — without this term a row the cap rejects would short-circuit
    # to "feasible" here and the cap would be a no-op on the very rows it exists
    # for. The Jacobian is still computed only when some row is actually near or
    # over a line, and an exactly-satisfied row (violation 0) never is.
    # An undefined row is failed outright and kept out of the scale-aware pass,
    # which would evaluate its (non-finite) Jacobian.
    failed[undefined] = True
    viol[undefined] = np.inf
    if layout is None:
        layout = column_layout(model)
    # And the rows whose verdict a rounding could change.
    blind = np.zeros(n_rows, dtype=bool)
    jacobian = rounding = None
    if n_rows and not _every_column_has_room(x_flat, layout):
        try:
            jacobian = screen_jacobian(evaluator, x_flat)
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            from discopt._relax._fallback import warn_fallback_once

            warn_fallback_once(
                "the Jacobian at a point to be verified",
                exc,
                "rows that hold only because of a rounding are not looked for",
            )
        else:
            rounding, blind = _rows_that_rounding_decides(jacobian, x_flat, val, sense_code, layout)
            blind &= judged
    suspect = np.nonzero(~undefined & ((viol > 0.0) | blind))[0]
    if suspect.size == 0:
        return _RowVerdicts(failed, viol, allowed, rounding=rounding)

    # Pass 2 — only the suspect rows get the full scale-keyed bound.
    # Copies: ``flat_variable_bounds`` returned fresh arrays here, and the
    # gradient-norm code must not be able to write into the caller's layout.
    lb, ub = layout.lb.copy(), layout.ub.copy()
    box = None
    if lb.size == np.asarray(x_flat).size:
        box = (lb, ub, layout.is_int.copy(), direction[suspect])
    if jacobian is None:
        jacobian = _jacobian_if_any(evaluator, x_flat)  # once, for the leaning rows as well
    scales, grad_norms, plain_norms = _row_scales_and_gradients(
        evaluator, x_flat, suspect, box, jacobian
    )
    if scales is None or jacobian is None:
        # No Jacobian: no scale estimate, so no cap either (it would be a cap
        # built on nothing). The rows that fail the plain absolute bound are the
        # rejection, exactly as before the cap existed.
        failed[suspect] = viol[suspect] > allowed[suspect]
        return _RowVerdicts(failed, viol, allowed, rounding=rounding)
    allowed[suspect] = np.minimum(
        ABS_TOL * np.maximum(anchor[suspect], scales),
        feasible_distance_cap(grad_norms, scales, plain_norms),
    )
    failed[suspect] = viol[suspect] > allowed[suspect]
    # A recentred row (``x = z + c``) shows its terms at the size of ``z``, but its
    # data was rounded at the size of ``c``: ``y - 0.0001 k == 49999.9999`` holds in
    # doubles at ``y = 50000, k = 1`` and misses by 2.5e-12 once ``y`` is shifted by
    # 50000, over the 1e-12 floor. A near miss on such a row is therefore re-judged
    # too, on the declared row it came from, as the declared model itself judges it.
    shifted = failed[suspect]
    if shifted.any():
        shifted = shifted & _recentred_near_misses(evaluator, suspect, viol[suspect], plain_norms)
    # #2773: a row that passes ONLY because of the cancellation-noise term
    # (:data:`CANCELLATION_RTOL` times its term scale) is re-judged on its exact
    # residual, or a rigorous enclosure of it where the body holds a function call.
    # The term exists for floating-point noise, and an exact value carries none:
    # ``64 j + 63 x b >= 65536 + 2^-15`` at
    # ``j = 1024, b = 0`` misses by exactly ``2^-15``, under the term's
    # ``1e-9 * 65536``, and the point was certified optimal one below the true
    # minimum. A row :mod:`~discopt.validation.exact` cannot evaluate keeps the float verdict.
    noise_free = np.minimum(
        ABS_TOL * np.maximum(anchor[suspect], scales),
        feasible_distance_cap(grad_norms, None, plain_norms),
    )
    leaning = np.nonzero(
        shifted | (~failed[suspect] & (blind[suspect] | (viol[suspect] > noise_free)))
    )[0]
    if leaning.size:
        rows = suspect[leaning]
        # Which way the row must move is known from its exact residual only.
        most = ABS_TOL * np.maximum(anchor[rows], scales[leaning])
        J_rows = jacobian[rows, :]
        falls, rises = _distance_caps(J_rows, x_flat, layout)
        caps = np.minimum(most, falls), np.minimum(most, rises)
        noise = CANCELLATION_RTOL * np.abs(scales[leaning])
        entries = np.count_nonzero(J_rows) if isinstance(J_rows, np.ndarray) else J_rows.nnz
        if entries * ENTRY_COST > x_flat.size + n_rows:
            signed = np.where(sense_code == 2, -val, val)[rows]
            held, over, most = _rows_that_hold(
                model, x_flat, row_map, rows, sense_code[rows], signed, caps, noise, layout
            )
            at = rows[held]
            viol[at], allowed[at], failed[at] = over[held], most[held], False
            rows, caps, noise = rows[~held], (caps[0][~held], caps[1][~held]), noise[~held]
        _rejudge_exactly(
            model, x_flat, evaluator, rows, caps, g[rows], noise, failed, viol, allowed
        )
    # What the slopes alone allow must be so: a small move repairs the row, and one that
    # stays in the bounds can.
    plain = ABS_TOL * anchor
    beyond = None
    trusted = suspect[~failed[suspect] & (viol[suspect] > plain[suspect])]
    if trusted.size:
        repaired = moves_repair(
            evaluator,
            x_flat,
            jacobian[trusted, :],
            trusted,
            rhs_row[trusted],
            np.sign(val[trusted]),
            viol[trusted],
            plain[trusted],
        )
        bad = trusted[~repaired]
        failed[bad], allowed[bad] = True, plain[bad]
        beyond = np.zeros(n_rows, dtype=bool)
        beyond[bad] = True
    steep = np.nonzero(judged & ~failed & (viol > plain))[0]
    if steep.size:
        _refuse_out_of_reach(model, x_flat, evaluator, steep, g, anchor, layout, failed, allowed)
    return _RowVerdicts(failed, viol, allowed, True, None, rounding, beyond)


def _recentred_reach(evaluator, rows: np.ndarray) -> np.ndarray:
    """``max |c|`` of the shift behind each of ``rows`` (sorted), 0 where the row is
    not a rewrite of a declared one (:class:`~discopt.validation.exact.RowSource`)."""
    from discopt.validation.exact import _resolve

    out = np.zeros(rows.size, dtype=np.float64)
    known: dict[int, float] = {}  # the rows of one model share one shift array
    for start, stop, con in evaluator.constraint_row_map():
        at, end = np.searchsorted(rows, (start, stop))
        if at == end:
            continue
        shift = _resolve(None, con)[2]
        if shift is None:
            continue
        if id(shift) not in known:
            known[id(shift)] = float(np.max(np.abs(shift), initial=0.0))
        out[at:end] = known[id(shift)]
    return out


def _recentred_near_misses(evaluator, rows: np.ndarray, viol, plain_norms) -> np.ndarray:
    """Which of ``rows`` (sorted) are recentred and miss by so little that rounding at
    the size of their shift could be the cause: worth the exact judgement."""
    reach = _recentred_reach(evaluator, rows)
    with np.errstate(invalid="ignore", over="ignore"):
        scale = np.maximum(1.0, np.asarray(plain_norms, dtype=np.float64) * reach)
        near = (reach > 0.0) & (np.asarray(viol) <= CANCELLATION_RTOL * scale)
    return np.asarray(near, dtype=bool)


def recentred_rows_hold(evaluator, x_flat, rows, viol, plain_norms) -> bool:
    """Do ``rows``, which a float gate refused at ``x_flat``, hold on the declared model?

    For the gates that compare a row's violation with :func:`feasible_distance_cap`
    themselves. ``False`` unless every row is a recentred near miss
    (:func:`_recentred_near_misses`) that this module's own verdict accepts, so a gate
    may take ``True`` as :func:`verify_point`'s answer for these rows. ``viol`` and
    ``plain_norms`` are per entry of ``rows`` (sorted).
    """
    rows = np.asarray(rows, dtype=np.intp)
    model = getattr(evaluator, "_model", None)
    if model is None or not hasattr(evaluator, "constraint_row_map"):
        return False
    if not np.all(_recentred_near_misses(evaluator, rows, viol, plain_norms)):
        return False
    verdict = _row_verdicts(model, np.asarray(x_flat, dtype=np.float64), evaluator)
    return verdict.error is None and not np.any(verdict.failed[rows])


#: What :func:`_rejudge_exactly` takes for an entry of a row, some 50 microseconds, over what
#: :func:`_rows_that_hold` takes for a row or column of the model.
ENTRY_COST = 20


def _rows_that_hold(
    model, x_flat, row_map, rows, sense, signed, caps, noise, layout
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which of ``rows`` :func:`_rejudge_exactly` would pass, and the violation and the
    allowance of each, from one pass over all of them in twice the precision of a double
    (``crates/discopt-core/src/exact_rows.rs``).

    It says nothing of a row that it does not pass: one that fails, that has a function in
    it, that is a rewrite of a declared one, or that ``model`` does not have where the
    evaluator does. The allowance here is never the larger. ``sense`` and ``signed`` are the
    rows' senses, by code, and residuals as evaluated, above 0 where the row misses."""
    from discopt._repr_cache import box_query_model_repr, readonly_model_repr, repr_in_model_space
    from discopt.modeling.core import Constraint
    from discopt.validation.exact import ROUNDING_SAFETY, UNIT_ROUNDOFF, data_columns

    held, zero = np.zeros(rows.size, dtype=bool), np.zeros(rows.size)
    nothing = held, zero, zero
    try:
        rep = box_query_model_repr(model)
        if rep is None:
            rep = readonly_model_repr(model)
    except Exception as exc:  # noqa: BLE001 - as `_arena_tape`: each node it lacks has its own
        logger.debug("rows are judged one at a time: %s: %s", type(exc).__name__, exc)
        return nothing
    # The evaluator has the model's own constraints first, then the builder's.
    own = [c for c in model._constraints if isinstance(c, Constraint)]
    built = int(rep.n_builder_constraints)
    if int(rep.n_constraints) != len(own) + built or int(rep.n_vars) != x_flat.size:
        return nothing
    if layout.lb.size != x_flat.size or not repr_in_model_space(model, rep):
        return nothing
    starts = np.fromiter((entry[0] for entry in row_map), dtype=np.int64, count=len(row_map))
    at = np.searchsorted(starts, rows, side="right") - 1
    index = np.full(len(row_map), -1, dtype=np.int64)
    of = np.zeros(len(row_map), dtype=np.int64)
    for i in np.unique(at).tolist():
        start, stop, con = row_map[i]
        if i < len(own):
            same, there = con is own[i], built + i
        else:
            there = i - len(own)
            same = there < built and "_builder_row" in con.__dict__
        rewritten = "_row_source" in con.__dict__ or "_declared_row" in con.__dict__
        if same and not rewritten:
            if (rep.constraint_sense(there) == "==") == (_sense_str(con) == "=="):
                index[i], of[i] = there, stop - start
    residual, error, decimals = rep.exact_rows(
        np.array(x_flat, dtype=np.float64),
        data_columns(x_flat, layout.lb, layout.ub),
        index[at],
        rows.astype(np.int64) - starts[at],
        of[at],
    )
    with np.errstate(invalid="ignore"):
        over = np.where(sense == 3, np.abs(residual), np.maximum(residual, 0.0))
        falls = np.where(sense == 3, residual > 0.0, sense == 1)
        either = (sense == 3) & (np.abs(residual) <= error)  # which way is not known
        cap = np.where(either, np.minimum(*caps), np.where(falls, *caps))
        most = np.minimum(cap, SMALL_ROW_ABS_FLOOR)
        most += ROUNDING_SAFETY * float(UNIT_ROUNDOFF) * decimals
        agrees = np.abs(residual - signed) <= noise + SMALL_ROW_ABS_FLOOR
        held = agrees & (over + error <= most)
    return held, over, most


def _has_curved_term(body) -> bool:
    """Whether ``body`` holds a function, a divisor or a power that is no polynomial."""
    from discopt.modeling.core import BinaryOp, FunctionCall
    from discopt.validation.domains import _children, _const

    stack = [body]
    while stack:
        e = stack.pop()
        if isinstance(e, FunctionCall):
            return True
        if isinstance(e, BinaryOp) and e.op in ("/", "**"):
            other = _const(e.right)
            if other is None:
                return True
            if e.op == "**" and not np.all((other >= 0) & (other == np.floor(other))):
                return True
        stack.extend(_children(e))
    return False


def _refuse_out_of_reach(
    model, x_flat, evaluator, rows, g, anchor, layout: ColumnLayout, failed, allowed
) -> None:
    """Fail those of ``rows`` that hold at no point near ``x_flat`` (#2942).

    They miss by more than ``ABS_TOL * anchor`` and passed for their scale ``|J_ij x_j|``:
    a move of ``ABS_TOL |x_j|`` closes the miss, by the tangent. The tangent says nothing at
    the end of a domain. ``sqrt(u) x + 0.3 y >= 2.26`` at ``u = 1e-16`` has a slope of 1e8
    and was held to 100, so a point that misses it by 2.6 was certified optimal, and so was
    one where ``log(u)`` is -37 and the row asks for -1. So the row is enclosed over that
    move of all the columns, where it has a value
    (:func:`~discopt.validation.exact.range_where_defined`), and fails if the whole
    enclosure misses. A row that cannot be enclosed keeps its verdict, and so does a
    polynomial, whose tangent is right to the size of the move.

    The move stays on the point's side of a pole. At ``u = -1.5e-7`` the rows ``x0/u <= 0.7``
    and ``x1/u >= 0.1`` ask for the two sides, and each holds within a move of ``1e-6``, but
    never both: that point was certified optimal at half of the true minimum.
    """
    from bisect import bisect_right
    from fractions import Fraction

    from discopt.validation.exact import _resolve, range_where_defined, row_count

    x = np.asarray(x_flat, dtype=np.float64)
    if layout.lb.size != x.size:
        return
    move = np.where(layout.is_int, 0.0, ABS_TOL * np.maximum(1.0, np.abs(x)))
    # In the bounds, or no further out than the point is.
    lo = np.minimum(x, np.maximum(x - move, layout.lb))
    hi = np.maximum(x, np.minimum(x + move, layout.ub))
    row_map = [entry for entry in evaluator.constraint_row_map() if entry[1] > entry[0]]
    starts = [entry[0] for entry in row_map]
    curved: dict[int, bool] = {}
    for r in rows.tolist():
        at = bisect_right(starts, r) - 1
        if at < 0 or r >= row_map[at][1]:
            continue
        start, stop, con = row_map[at]
        body = getattr(con, "body", None)
        rhs = float(getattr(con, "rhs", 0.0) or 0.0)
        if body is None or not math.isfinite(rhs):
            continue
        if at not in curved:
            curved[at] = row_count(body) == stop - start and _has_curved_term(body)
        if not curved[at]:
            continue
        src = _resolve(model, con)
        near = range_where_defined(src[0], src[1], lo, hi, r - start, src[2], at=x)
        tol = Fraction(ABS_TOL * float(anchor[r]))
        # A body that presolve has rewritten is not the evaluator's (see _rejudge_exactly).
        if near is None or not near[0] - tol <= Fraction(float(g[r])) <= near[1] + tol:
            continue
        sense = _sense_str(con)
        below = sense in ("<=", "==") and near[0] - Fraction(rhs) > tol
        above = sense in (">=", "==") and Fraction(rhs) - near[1] > tol
        if below or above:
            failed[r], allowed[r] = True, float(tol)


def _rejudge_exactly(
    model, x_flat, evaluator, rows, caps, g_rows, noise, failed, viol, allowed
) -> None:
    """Judge each of ``rows`` on its exact residual against ``caps`` (#2773), one array for
    a row that must fall and one for a row that must rise, plus the row's own rounding
    bound (:func:`~discopt.validation.exact.rounding_bound`): a residual of the order of
    the data's representation error is not evidence. That is the error of its decimal
    numbers, and whole ones have none.

    Writes ``failed``, ``viol`` and ``allowed`` in place for every row
    :func:`~discopt.validation.exact.exact_interval` evaluates; leaves the rest as they
    are. A row holding a function call is known as an interval, and is judged on the
    end that favours the point: it fails only when every value in the interval does.
    A row is re-judged only when that value agrees with the evaluator's own float value
    ``g_rows`` to within the row's noise allowance ``noise``: ``Model.solve`` hands
    in an evaluator snapshotted before presolve, which may rewrite a body in place
    (#1561), so a body that no longer matches the evaluated row is not judged.
    """
    from bisect import bisect_right
    from fractions import Fraction

    from discopt.validation.exact import _resolve, _rounding, exact_interval, row_count

    row_map = [entry for entry in evaluator.constraint_row_map() if entry[1] > entry[0]]
    starts = [entry[0] for entry in row_map]
    x_pt = np.asarray(x_flat, dtype=np.float64)
    zero = Fraction(0)
    for r, fall, rise, g_k, tol_k in zip(rows.tolist(), *caps, g_rows, noise):
        at = bisect_right(starts, r) - 1
        if at < 0 or r >= row_map[at][1]:
            continue
        start, stop, con = row_map[at]
        body = getattr(con, "body", None)
        if body is None or row_count(body) != stop - start:
            continue
        src = _resolve(model, con)  # the declared row, when ``con`` is a rewrite of one
        enclosure = exact_interval(src[0], src[1], x_pt, x_pt, r - start, src[2])
        if enclosure is None:
            continue
        low, high = enclosure
        rhs = float(getattr(con, "rhs", 0.0) or 0.0)
        if not math.isfinite(rhs):
            continue
        sense = _sense_str(con)
        falls = sense == "<=" or (sense == "==" and low > Fraction(rhs))
        found = _rounding(src[0], src[1], rhs, x_pt, x_pt, r - start, src[2], falls)
        if found is None:
            continue
        rounding, explained, still = found
        tol = Fraction(float(tol_k) + SMALL_ROW_ABS_FLOOR)
        if src[2] is not None:
            tol += rounding  # the twin's folded constants were rounded at that scale
        if not low - tol <= Fraction(float(g_k)) <= high + tol:
            continue
        low -= Fraction(rhs)
        high -= Fraction(rhs)
        if sense == "<=":
            v = max(low, zero)
        elif sense == ">=":
            v = max(-high, zero)
        else:
            v = max(low, -high, zero)
        # ``2^53 x + z - 2^53 y >= 1`` at (1, 1, 0) is violated by 1, no rounding.
        # The cap has 16 ulps of room for each column, and an integer at its value has none.
        cap = float(fall if falls else rise)
        most = Fraction(min(cap, SMALL_ROW_ABS_FLOOR) if still else cap) + explained
        viol[r] = float(v)
        allowed[r] = float(most)
        failed[r] = v > most


def max_constraint_violation(model, x_flat, evaluator=None) -> float:
    """Largest constraint-row violation of ``x_flat``, each row over ``max(1, |rhs|)``.

    A *ranking* measure, not a feasibility test: :func:`verify_point` decides
    whether a point may be an incumbent, and this says how much of the tolerance
    that decision allowed the point to use. Two points that both pass
    ``verify_point`` can differ by orders of magnitude here, and the more violated
    one can buy an objective past every truly feasible point (#1496). Satisfied
    rows count as ``0``; a non-finite residual, or an evaluator that cannot produce
    every row its own map declares, is ``inf`` -- the worst rank, never a pass.
    Variable bounds and integrality are not included; callers that rank points
    place them in the box first.
    """
    if evaluator is None:
        from discopt._tape_nlp_evaluator import make_evaluator

        evaluator = make_evaluator(model)
    if evaluator.n_constraints <= 0:
        return 0.0
    x_flat = np.asarray(x_flat, dtype=np.float64)
    g = np.asarray(evaluator.evaluate_constraints(x_flat), dtype=np.float64)
    row_map = evaluator.constraint_row_map()
    n_rows = row_map[-1][1] if row_map else 0
    if g.shape[0] < n_rows:
        return math.inf
    worst = 0.0
    for start, stop, con in row_map:
        sense = _sense_str(con)
        if sense is None:
            return math.inf
        rhs = float(getattr(con, "rhs", 0.0) or 0.0)
        anchor = max(1.0, abs(rhs))
        for i in range(start, stop):
            val = float(g[i]) - rhs
            if not math.isfinite(val):
                return math.inf
            worst = max(worst, _row_violation(val, sense) / anchor)
    return worst


class DeclaredVariable:
    """A frozen record of one declared variable: name, size, bounds and type.

    What :func:`declared_variables` captures before a solve, so a later
    :func:`verify_point` judges bounds and integrality on the variables the
    caller declared -- not on whatever the solve has since appended (structure
    cuts add auxiliary columns to ``model._variables``, #1561) or tightened in
    place.
    """

    __slots__ = ("name", "size", "shape", "lb", "ub", "var_type")

    def __init__(self, v):
        self.name = v.name
        self.size = int(getattr(v, "size", 1))
        self.shape = tuple(getattr(v, "shape", ()))
        self.lb = np.array(v.lb, dtype=np.float64, copy=True)
        self.ub = np.array(v.ub, dtype=np.float64, copy=True)
        self.var_type = v.var_type


def declared_variables(model) -> tuple:
    """Snapshot ``model._variables`` as :class:`DeclaredVariable` records."""
    return tuple(DeclaredVariable(v) for v in model._variables)


class _DeclaredModelView:
    """``model`` with ``_variables`` replaced by a declared snapshot.

    Every helper in this module reads columns, bounds and integrality from
    ``model._variables``; this view points them at the declared set while every
    other attribute resolves on the real model. It is never handed to an
    evaluator factory: :func:`verify_point` requires an explicit evaluator
    whenever ``variables`` is given.
    """

    def __init__(self, model, variables):
        self._model = model
        self._variables = list(variables)

    def __getattr__(self, name):
        return getattr(self._model, name)


# ── declared non-algebraic constraints (#1659) ──────────────────────────────


def _column_indices(expr, model) -> np.ndarray:
    """Flat columns of a variable or an indexed variable, in its own order.

    Indicators, SOS members and boolean variables are always one of these two
    forms; anything else is refused rather than guessed at.
    """
    from discopt.modeling.core import IndexExpression, Variable

    base, index = (expr.base, expr.index) if isinstance(expr, IndexExpression) else (expr, None)
    if not isinstance(base, Variable):
        raise TypeError(f"expected a variable or an indexed variable, got {type(expr).__name__}")
    offset = 0
    for v in model._variables:
        if v is base:
            break
        offset += int(v.size)
    else:
        raise ValueError(f"variable {base.name!r} is not a column of the model")
    cols = offset + np.arange(int(base.size)).reshape(tuple(base.shape) or ())
    if index is not None:
        cols = cols[index]
    return np.atleast_1d(np.asarray(cols, dtype=np.int64)).ravel()


class _StackedRows:
    """An evaluator whose rows are ``base``'s followed by chosen rows of ``extra``.

    ``extra_entries`` are indices into ``extra.constraint_row_map()``. Both
    evaluators are over the same columns. Everything that is not about rows (the
    objective, its gradient) is ``base``'s.
    """

    def __init__(self, base, extra, extra_entries):
        self._base = base
        self._extra = extra
        emap = extra.constraint_row_map()
        bmap = list(base.constraint_row_map()) if base.n_constraints > 0 else []
        off = bmap[-1][1] if bmap else 0
        self._base_rows = off
        rows: list[int] = []
        out = list(bmap)
        for k in extra_entries:
            start, stop, con = emap[k]
            out.append((off, off + (stop - start), con))
            off += stop - start
            rows.extend(range(start, stop))
        self._rows = np.asarray(rows, dtype=np.int64)
        self._map = out
        self.n_constraints = off

    def constraint_row_map(self):
        return list(self._map)

    def evaluate_constraints(self, x):
        parts = []
        if self._base_rows:
            parts.append(np.asarray(self._base.evaluate_constraints(x), dtype=np.float64))
        if self._rows.size:
            g = np.asarray(self._extra.evaluate_constraints(x), dtype=np.float64)
            parts.append(g[self._rows])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)

    def evaluate_sparse_jacobian(self, x):
        blocks = []
        if self._base_rows:
            blocks.append(sparse.csr_matrix(_dense_jacobian(self._base, x)))
        if self._rows.size:
            blocks.append(sparse.csr_matrix(_dense_jacobian(self._extra, x))[self._rows])
        return sparse.vstack(blocks, format="csr")

    def evaluate_jacobian(self, x):
        return self.evaluate_sparse_jacobian(x).toarray()

    def evaluate_objective(self, x):
        return self._base.evaluate_objective(x)

    def evaluate_gradient(self, x):
        return self._base.evaluate_gradient(x)


#: Most choices of disjuncts that :meth:`DeclaredLogic.undecided` tries.
_MOST_WAYS = 64


class DeclaredLogic:
    """The declared disjunctive, indicator, SOS and logical constraints (#1659).

    The NLP evaluator compiles algebraic rows only, so on a model declared with
    ``either_or`` / ``if_then`` / ``sos1`` / ``logical`` the rows the caller wrote
    inside those constraints were never judged: ``verify_point`` saw zero rows and
    passed any point in the box. Measured on the #1659 witness, a hull incumbent
    violating its selected disjunct's row ``y >= exp(x) - 1`` by 5.9e-5 -- an
    objective 5.4e-5 below the true optimum -- was certified, and the #1537 E
    repair skipped the model as "non-algebraic".

    Construct once, BEFORE the solve, like the declared evaluator: the algebraic
    rows inside the logic are compiled now, so a later in-place rewrite of their
    expressions cannot change what is judged. Every row is judged by
    :func:`check_constraints`' own per-row test; the logic decides which rows
    must hold at the point's integral realisation:

    * a disjunction holds when at least one disjunct has every item holding
      (``SELECT_ONE`` projects to the union of its disjuncts; nested
      disjunctions recurse) -- the ``"any"`` reading, used when the disjunction
      has no indicator columns, i.e. an ``either_or`` whose ``indicators`` were
      never read. Once they are read (#1775 G1.1) the point carries its own
      selection and the ``"sel"`` reading applies instead: every *selected*
      disjunct must hold. The two are deliberately different -- an unread
      disjunction has no declared selection to check -- so do not unify them.
      (``add_disjunction`` blocks are judged row by row on the indicator rule
      below, which is the ``"sel"`` reading per row);
    * an indicator row must hold when the indicator equals its active value;
    * SOS1 allows one nonzero member, SOS2 two that are adjacent;
    * a logical constraint is evaluated on the booleans' integral values.
    """

    def __init__(self, model):
        from discopt.modeling.core import (
            Constraint,
            Model,
            _DisjunctiveConstraint,
            _IndicatorConstraint,
            _LogicalConstraint,
            _SOSConstraint,
        )

        self._leaves: list = []
        self._nodes: list = []
        self._bool_cols: dict[int, int] = {}

        def leaf(c):
            self._leaves.append(c)
            return ("leaf", len(self._leaves) - 1)

        def arm(d):
            items = []
            for row in d.rows:
                if type(row) is not Constraint:
                    raise TypeError(f"disjunct item of type {type(row).__name__} is not checkable")
                items.append(leaf(row))
            items.extend(disjunction(child) for child in d.children)
            return ("all", items)

        def disjunction(node):
            # #1775 G1.1: read through the GDP tree. When the disjunction's
            # indicators were read they are model columns, and the point's own
            # selection is what must hold ("sel"); otherwise any one disjunct
            # holding suffices ("any"), the projection onto the model variables.
            if node.disjuncts and all(d.indicator is not None for d in node.disjuncts):
                sel = []
                for d in node.disjuncts:
                    cols = _column_indices(d.indicator.variable, model)
                    if cols.size != 1:
                        raise ValueError(f"indicator of {node.name!r} is not a scalar")
                    sel.append((int(cols[0]), float(d.active_value), arm(d)))
                return ("sel", sel, node.name)
            return ("any", [arm(d) for d in node.disjuncts], node.name)

        from discopt.gdp.tree import gdp_tree

        has_disj = any(isinstance(c, _DisjunctiveConstraint) for c in model._constraints)
        tree = gdp_tree(model) if has_disj else None
        for c in model._constraints:
            if type(c) is Constraint:
                continue
            if isinstance(c, _DisjunctiveConstraint):
                assert tree is not None
                node = disjunction(tree.node_for(c))
                if c.parent_indicator is not None:
                    # #1775 G1.2: nested in a Disjunct block -- it must hold only
                    # where that block is selected, exactly like the block's rows.
                    cols = _column_indices(c.parent_indicator, model)
                    if cols.size != 1:
                        raise ValueError(f"parent indicator of {c.name!r} is not a scalar")
                    node = ("ind", int(cols[0]), 1.0, node, c.name)
                self._nodes.append(node)
            elif isinstance(c, _IndicatorConstraint):
                cols = _column_indices(c.indicator, model)
                if cols.size != 1:
                    raise ValueError(f"indicator of {c.name!r} is not a scalar")
                self._nodes.append(
                    ("ind", int(cols[0]), float(c.active_value), leaf(c.constraint), c.name)
                )
            elif isinstance(c, _SOSConstraint):
                cols = np.concatenate([_column_indices(v, model) for v in c.variables])
                self._nodes.append(("sos", int(c.sos_type), cols, c.name))
            elif isinstance(c, _LogicalConstraint):
                self._index_booleans(c.expression, model)
                self._nodes.append(("logic", c.expression, c.name))
            else:
                raise TypeError(f"constraint of type {type(c).__name__} is not checkable")

        self._evaluator = None
        if self._leaves:
            from discopt._tape_nlp_evaluator import make_evaluator
            from discopt.modeling.core import Constant

            sub = Model(f"{model.name}__declared_logic")
            sub._variables = list(model._variables)
            sub._constraints = list(self._leaves)
            sub.minimize(Constant(0.0))
            self._evaluator = make_evaluator(sub)
            entries = self._evaluator.constraint_row_map()
            if len(entries) != len(self._leaves) or any(
                e[2] is not c for e, c in zip(entries, self._leaves)
            ):
                raise RuntimeError("declared-logic row map does not follow its constraints")
            from discopt.validation.domains import DomainCheck

            self._domain = DomainCheck(sub, [c.body for c in self._leaves], by_root=True)

        # The rows together near a pole, for the same reason built now.
        self.joint = None
        if self._leaves:
            from discopt.validation.poles import joint_rows

            self.joint = joint_rows(model, self._leaves)

    def __bool__(self) -> bool:
        return bool(self._nodes)

    def _index_booleans(self, expr, model) -> None:
        # #1808: iterative. A loop-built ``Y[0] | Y[1] | ...`` is a left-deep chain
        # as long as the model has booleans; recursing here raised RecursionError
        # after the solve had already lowered and solved it.
        from discopt.modeling.core import (
            BooleanVar,
            LogicalAnd,
            LogicalAtLeast,
            LogicalAtMost,
            LogicalEquivalent,
            LogicalExactly,
            LogicalImplies,
            LogicalNot,
            LogicalOr,
        )

        stack = [expr]
        while stack:
            node = stack.pop()
            if isinstance(node, BooleanVar):
                cols = _column_indices(node.variable, model)
                if cols.size != 1:
                    raise ValueError("a boolean in a logical constraint is not a scalar")
                self._bool_cols[id(node)] = int(cols[0])
            elif isinstance(node, (LogicalAnd, LogicalOr, LogicalEquivalent)):
                stack += [node.right, node.left]
            elif isinstance(node, LogicalNot):
                stack.append(node.operand)
            elif isinstance(node, LogicalImplies):
                stack += [node.consequent, node.antecedent]
            elif isinstance(node, (LogicalAtLeast, LogicalAtMost, LogicalExactly)):
                stack += reversed(node.operands)
            else:
                raise TypeError(f"logical node {type(node).__name__} is not checkable")

    def _truth(self, expr, x) -> bool:
        # #1808: iterative post-order, for the same reason as ``_index_booleans``.
        # The truth value is the same as the short-circuit recursion's: every node
        # is a pure function of its children.
        from discopt.modeling.core import (
            BooleanVar,
            LogicalAnd,
            LogicalAtLeast,
            LogicalAtMost,
            LogicalEquivalent,
            LogicalExactly,
            LogicalImplies,
            LogicalNot,
            LogicalOr,
        )

        def children(node) -> tuple:
            if isinstance(node, (LogicalAnd, LogicalOr, LogicalEquivalent)):
                return (node.left, node.right)
            if isinstance(node, LogicalImplies):
                return (node.antecedent, node.consequent)
            if isinstance(node, LogicalNot):
                return (node.operand,)
            if isinstance(node, (LogicalAtLeast, LogicalAtMost, LogicalExactly)):
                return tuple(node.operands)
            if isinstance(node, BooleanVar):
                return ()
            raise TypeError(f"logical node {type(node).__name__} is not checkable")

        value: dict[int, bool] = {}
        stack: list = [(expr, False)]
        while stack:
            node, expanded = stack.pop()
            if id(node) in value:
                continue
            kids = children(node)
            if not expanded and kids:
                stack.append((node, True))
                stack.extend((c, False) for c in kids if id(c) not in value)
                continue
            if isinstance(node, BooleanVar):
                v = bool(round(float(x[self._bool_cols[id(node)]])) == 1)
            elif isinstance(node, LogicalAnd):
                v = value[id(node.left)] and value[id(node.right)]
            elif isinstance(node, LogicalOr):
                v = value[id(node.left)] or value[id(node.right)]
            elif isinstance(node, LogicalEquivalent):
                v = value[id(node.left)] == value[id(node.right)]
            elif isinstance(node, LogicalNot):
                v = not value[id(node.operand)]
            elif isinstance(node, LogicalImplies):
                v = (not value[id(node.antecedent)]) or value[id(node.consequent)]
            else:
                n_true = sum(value[id(op)] for op in node.operands)
                if isinstance(node, LogicalAtLeast):
                    v = n_true >= node.k
                elif isinstance(node, LogicalAtMost):
                    v = n_true <= node.k
                else:
                    v = n_true == node.k
            value[id(node)] = v
        return value[id(expr)]

    def _leaf_scores(self, model, x) -> np.ndarray:
        """Per leaf: worst ``violation / allowance`` over its rows (``<= 1`` holds)."""
        if self._evaluator is None:
            return np.zeros(0, dtype=np.float64)
        # #1779: a row undefined at the point (sqrt of a negative, log of 0) fails
        # its own leaf only. It may sit in a disjunct the point does not select;
        # refusing the whole judgement made verify_point reject valid points, and
        # Model.solve raise, whenever an inactive disjunct was undefined there.
        v = _row_verdicts(model, x, self._evaluator, undefined_is_violated=True)
        if v.error is not None:
            raise ValueError(f"declared-logic rows: {v.error}")
        # ``allowed`` is positive on every row (``ABS_TOL * anchor`` at least), and a
        # row fails exactly when this ratio exceeds 1.
        ratio = v.viol / v.allowed
        out = np.zeros(len(self._leaves), dtype=np.float64)
        for k, (start, stop, _con) in enumerate(self._evaluator.constraint_row_map()):
            if stop > start:
                out[k] = float(np.max(ratio[start:stop]))
        # The same for a leaf whose NaN an outer max/min/sign hides.
        for guard in self._domain.violated(x, ABS_TOL):
            out[guard.root] = np.inf
        return out

    def _score(self, node, scores, x) -> float:
        kind = node[0]
        if kind == "leaf":
            return float(scores[node[1]])
        if kind == "all":
            return max((self._score(n, scores, x) for n in node[1]), default=0.0)
        if kind == "any":
            return min(self._score(n, scores, x) for n in node[1])
        if kind == "ind":
            _k, col, active, sub, _name = node
            return self._score(sub, scores, x) if float(x[col]) == active else 0.0
        if kind == "sel":
            # Every selected disjunct must hold; how many are selected is the
            # model's own exactly(1) row, judged with the algebraic rows.
            return max(
                (self._score(a, scores, x) for col, act, a in node[1] if float(x[col]) == act),
                default=0.0,
            )
        raise AssertionError(kind)

    def _realise(self, node, scores, x, out: list[int]) -> None:
        kind = node[0]
        if kind == "leaf":
            out.append(node[1])
        elif kind == "all":
            for n in node[1]:
                self._realise(n, scores, x, out)
        elif kind == "any":
            best = min(node[1], key=lambda n: self._score(n, scores, x))
            self._realise(best, scores, x, out)
        elif kind == "ind":
            _k, col, active, sub, _name = node
            if float(x[col]) == active:
                self._realise(sub, scores, x, out)
        elif kind == "sel":
            for col, act, a in node[1]:
                if float(x[col]) == act:
                    self._realise(a, scores, x, out)

    def check(self, model, x_snapped) -> VerifyResult:
        """Verdict on the point's integral realisation (see the class docstring)."""
        x = np.asarray(x_snapped, dtype=np.float64)
        scores = self._leaf_scores(model, x)
        for pos, node in enumerate(self._nodes):
            kind = node[0]
            label = node[-1] if node[-1] is not None else f"#{pos}"
            if kind in ("any", "ind", "sel"):
                worst = self._score(node, scores, x)
                if worst > 1.0:
                    what = "indicator constraint" if kind == "ind" else "disjunction"
                    return VerifyResult(
                        False,
                        None,
                        f"{what} {label!r} not satisfied "
                        f"(closest row violation {worst:.3g}x its allowance)",
                    )
            elif kind == "sos":
                _k, sos_type, cols, _name = node
                nz = np.nonzero(np.abs(x[cols]) > ABS_TOL)[0]
                ok = nz.size <= 1 or (sos_type == 2 and nz.size == 2 and nz[1] - nz[0] == 1)
                if not ok:
                    return VerifyResult(
                        False, None, f"SOS{sos_type} {label!r} has nonzero members {nz.tolist()}"
                    )
            elif kind == "logic":
                if not self._truth(node[1], x):
                    return VerifyResult(False, None, f"logical constraint {label!r} is false")
        return VerifyResult(True)

    def _ways(self, node, scores, x) -> list[tuple[int, ...]]:
        """The sets of leaves by which ``node`` holds at ``x``, at most :data:`_MOST_WAYS`."""
        kind = node[0]
        if kind == "leaf":
            return [(node[1],)] if scores[node[1]] <= 1.0 else []
        if kind == "any":
            each = itertools.chain.from_iterable(self._ways(n, scores, x) for n in node[1])
        elif kind == "ind":
            return self._ways(node[3], scores, x) if float(x[node[1]]) == node[2] else [()]
        elif kind in ("all", "sel"):
            parts = node[1] if kind == "all" else [a for c, v, a in node[1] if float(x[c]) == v]
            each = self._together(parts, scores, x)
        else:
            return [()]  # SOS and formulas have no rows
        return list(itertools.islice(each, _MOST_WAYS))

    def _together(self, nodes, scores, x):
        every = itertools.product(*(self._ways(n, scores, x) for n in nodes))
        return (tuple(itertools.chain.from_iterable(way)) for way in every)

    def undecided(self, model, x_flat, lb, ub) -> tuple[bool, Optional[str]]:
        """Whether the logic's rows can be judged with the others near a pole
        (:mod:`~discopt.validation.poles`), and why they say nothing together at ``x_flat``.

        A disjunction may hold by more than one disjunct, and one with which the rows are
        decided is enough. Where that is so for none of the first :data:`_MOST_WAYS` choices the
        point is refused.
        """
        from discopt.validation.poles import JointRows

        joint = self.joint
        if not isinstance(joint, JointRows):
            return False, None
        x = np.array(x_flat, dtype=np.float64)
        switches = [n[1] for n in self._nodes if n[0] == "ind"]
        switches += [col for n in self._nodes if n[0] == "sel" for col, _v, _a in n[1]]
        x[switches] = np.rint(x[switches])
        row_map = self._evaluator.constraint_row_map()
        first = joint.n_rows - row_map[-1][1]
        scores = self._leaf_scores(model, x)
        why: Optional[str] = None
        for way in itertools.islice(self._together(self._nodes, scores, x), _MOST_WAYS):
            on = np.arange(joint.n_rows) < first
            for k in way:
                on[first + row_map[k][0] : first + row_map[k][1]] = True
            why = joint.undecided(x, lb, ub, on)
            if why is None:
                return True, None
        # Without a choice that holds, the rows outside the logic are judged by themselves.
        return why is not None, why

    def realised_evaluator(self, model, x_snapped, base_evaluator):
        """``base_evaluator``'s rows plus the logic rows that must hold at the point.

        Each disjunction contributes the disjunct closest to holding (by the same
        per-row allowance :meth:`check` uses), each active indicator its row. SOS
        and logical constraints contribute no rows; a move that breaks one is
        caught by re-checking the moved point.
        """
        x = np.asarray(x_snapped, dtype=np.float64)
        scores = self._leaf_scores(model, x)
        chosen: list[int] = []
        for node in self._nodes:
            if node[0] in ("any", "ind", "sel"):
                self._realise(node, scores, x, chosen)
        if not chosen:
            return base_evaluator
        return _StackedRows(base_evaluator, self._evaluator, sorted(set(chosen)))


def has_declared_logic(model) -> bool:
    """True when ``model`` declares any non-algebraic constraint."""
    from discopt.modeling.core import Constraint

    return any(type(c) is not Constraint for c in model._constraints)


def verify_point(
    model,
    x_flat,
    *,
    with_objective: bool = False,
    evaluator=None,
    variables=None,
    logic: Optional[DeclaredLogic] = None,
) -> VerifyResult:
    """Verify ``x_flat`` is feasible for ``model``; optionally return its objective.

    The contract is strict, because callers use this to decide whether a value may
    seed an incumbent cutoff and an unverified seed poisons every downstream
    certificate: this returns ``ok=True`` ONLY when the evaluator successfully
    evaluated every constraint row and every residual, bound and integrality
    condition is within tolerance. Any evaluator failure, shape mismatch or
    non-finite value yields ``ok=False`` — never an optimistic pass. So does a point
    outside the domain of a function in a row or the objective, even where an outer
    ``maximum`` or ``sign`` hides the NaN (:mod:`~discopt.validation.domains`), and a point
    near a pole where what one row is missed by decides the value of another
    (:mod:`~discopt.validation.poles`).

    ``evaluator`` (#1561) supplies the rows instead of compiling them from
    ``model`` now. ``Model.solve`` passes the evaluator it snapshotted BEFORE the
    solve, because presolve may rewrite the constraint DAG in place and root cuts
    may append rows; the rows judged are then the ones the caller declared. Bounds
    and integrality are read from ``model`` unless ``variables`` is given.

    ``variables`` (#1561) is the declared variable set -- a
    :func:`declared_variables` snapshot -- that ``x_flat`` is laid out over and
    that bounds and integrality are judged on. A solve can append auxiliary
    columns to ``model._variables``; judging the declared point against the
    extended list is a length mismatch, not a verdict. It requires ``evaluator``
    (built on the same declared model), since the rows must match the columns.

    ``logic`` (#1659) is a :class:`DeclaredLogic` for the model's disjunctive,
    indicator, SOS and logical constraints, which the evaluator does not compile.
    Without one it is built from ``model`` when the model declares any; with
    ``variables`` it must be passed, built before the solve like the evaluator.
    """
    from discopt.modeling.core import ObjectiveSense

    if variables is not None:
        if evaluator is None:
            raise ValueError("verify_point(variables=...) requires an explicit evaluator")
        model = _DeclaredModelView(model, variables)

    from discopt.modeling.core import _refuse_not_real

    try:
        _refuse_not_real(x_flat, "point")
    except (TypeError, ValueError) as exc:
        return VerifyResult(False, None, str(exc))
    x_flat = np.asarray(x_flat, dtype=np.float64)
    if x_flat.ndim != 1 or not np.all(np.isfinite(x_flat)):
        return VerifyResult(False, None, "point is not a finite 1-D vector")
    if variables is not None:
        n_declared = sum(int(v.size) for v in model._variables)
        if x_flat.shape[0] != n_declared:
            return VerifyResult(
                False, None, f"point has {x_flat.shape[0]} columns, declared {n_declared}"
            )

    # One pass over the variables serves every check below (#2723).
    layout = column_layout(model)
    res = check_variable_bounds(model, x_flat, layout=layout)
    if not res.ok:
        return res

    # #1380: verify the point the solver is CLAIMING -- its integral realisation
    # -- not the fractional point it computed. ``check_variable_bounds`` above has
    # just proved every integer column is within INT_TOL of an integer, so the
    # snap moves nothing further than that; what it removes is the ability of a
    # column at 1e-6 to buy M*1e-6 of slack on a big-M row.
    x_flat = snap_integers(model, x_flat, layout=layout)
    res = check_variable_bounds(model, x_flat, layout=layout)
    if not res.ok:
        # The integral realisation is out of bounds -- the claim is not feasible.
        return VerifyResult(False, None, f"{res.reason} (at the integral point)")

    try:
        # #75: via the dispatcher, so the selected backend is honoured and the
        # jax import stays inside its fallback. A direct `cached_evaluator`
        # import here put JAX on every solve that validates a point.
        if evaluator is None:
            from discopt._tape_nlp_evaluator import make_evaluator

            evaluator = make_evaluator(model)
        res = check_constraints(model, x_flat, evaluator=evaluator, layout=layout)
        if not res.ok:
            return res
        # A column may be outside its bound by a tolerance, and a row may need that. Not one
        # that only a rounding tells from one that holds at the bound: ``3 x >= 1e6`` holds
        # for ``x`` a hair above ``fl(1e6 / 3)``, its bound, and nowhere in the model (#2927).
        # Nor one that owes its value to the tolerance: ``log(y)`` at ``y = 2e-12`` with
        # ``y <= 0`` has none in the model, so a point with it is not of the model.
        inside = np.clip(x_flat, layout.lb, layout.ub) if layout.bounds_match else x_flat
        if not np.array_equal(inside, x_flat):
            there = _row_verdicts(model, inside, evaluator, layout=layout)
            if there.error is not None:
                return VerifyResult(False, None, f"{there.error} (at the point in its bounds)")
            if model._objective is not None:
                if not math.isfinite(float(evaluator.evaluate_objective(inside))):
                    return VerifyResult(
                        False, None, "non-finite objective (at the point in its bounds)"
                    )
            if there.rounding is not None:
                bad = np.nonzero(there.failed & (there.viol <= there.rounding))[0]
                if bad.size:
                    res = there.refusal(bad)
                    return VerifyResult(False, None, f"{res.reason} (at the point in its bounds)")
        from discopt.validation.domains import domain_check

        outside = domain_check(model, evaluator).violated(x_flat, ABS_TOL)
        if outside:
            return VerifyResult(
                False, None, f"the argument of {outside[0].what} is outside its domain"
            )
        if logic is None and has_declared_logic(model):
            if variables is not None:
                raise ValueError(
                    "the model declares non-algebraic constraints; verify_point("
                    "variables=...) needs the DeclaredLogic built with the evaluator"
                )
            logic = DeclaredLogic(model)
        if logic:
            res = logic.check(model, x_flat)
            if not res.ok:
                return res
        # Each row holds by itself. Near a pole that is not enough: ``t == x + y + z`` missed
        # by 1e-15 at ``t = 1e-15`` lets ``z / t`` be 2, where no point has ``z > t``.
        if layout.lb.size == x_flat.size:
            from discopt.validation.poles import undecided_near_a_pole

            why = undecided_near_a_pole(model, evaluator, x_flat, layout.lb, layout.ub, logic)
            if why is not None:
                return VerifyResult(False, None, why)
        if not with_objective:
            return VerifyResult(True)
        obj_min = float(evaluator.evaluate_objective(x_flat))
    except Exception as exc:  # noqa: BLE001 - the evaluator could not vouch
        logger.debug("feasibility verification declined (evaluator error): %s", exc)
        return VerifyResult(False, None, f"evaluator error: {exc}")

    if not math.isfinite(obj_min):
        return VerifyResult(False, None, "non-finite objective")
    # ``evaluate_objective`` minimises the negation for a MAXIMIZE model; undo
    # that so the returned value is the objective in model units.
    model_obj = -obj_min if model._objective.sense == ObjectiveSense.MAXIMIZE else obj_min
    return VerifyResult(True, float(model_obj))


# ── incumbent repair (#1537 E) ────────────────────────────────────────────────

#: Most Newton steps :func:`repair_point` takes. Measured on the three #1537 E
#: cells: one step takes each residual from 1e-9..7e-6 to float noise.
REPAIR_MAX_ITER = 8
#: Per-term round-off coefficient of the noise floor a repaired row is driven to:
#: 16 ulps of the row's summed term magnitude, the allowance
#: :func:`improving_gradient_norms` already uses for the same arithmetic.
REPAIR_NOISE_ULPS = 16.0
#: Largest ``|active rows| x |free columns|`` system on which LSQR may run to its iteration
#: limit, which grows with the system. Above it the repair declines (and says so) what
#: neither :data:`_LSQR_FIRST` iterations nor :func:`_min_norm_direct` solves, rather than
#: stall a solve's exit.
REPAIR_MAX_CELLS = 4_000_000
#: Systems up to this many cells use the dense SVD (``gelsd``, exactly as before);
#: larger ones :func:`_min_norm_lstsq_sparse`. 250k cells is a
#: ~500x500 dense solve, ~0.06 s.
REPAIR_DENSE_SVD_CELLS = 250_000
#: Most nonzeros :func:`_min_norm_direct` factors: 1.6 us a nonzero at the median of the
#: 91 systems measured there and 16 us at most, so 0.2 s, and 2.4 s at worst.
REPAIR_DIRECT_NONZEROS = 150_000


@dataclass(frozen=True)
class RepairResult:
    """What :func:`repair_point` did. ``x`` is ``None`` when it declined, and
    ``reason`` then says why (for logs and ``solver_stats``, never control flow)."""

    x: Optional[np.ndarray]
    excess_before: float
    excess_after: float
    iterations: int
    reason: str = ""
    #: Other points on the rows to float noise (excess ``<= 0``) the repair reached,
    #: besides ``x`` (#2959). Only ``second_order`` fills it: its starts can land on
    #: different points, and a caller judging a bound must see them all, since the one
    #: with the least excess need not be the one that crosses the bound.
    alternatives: tuple = ()


def _row_senses_and_rhs(evaluator):
    """``(sense, rhs, None)`` per flat row, from the evaluator's own row map.

    A row whose sense is not one of ``<=``/``>=``/``==`` returns ``(None, None,
    reason)`` rather than raising: ``verify_point`` reports such a point not-ok, and
    the repair -- a post-solve publication step -- declines rather than crash the
    solve that produced the point.
    """
    senses: list[str] = []
    rhs: list[float] = []
    for start, stop, con in evaluator.constraint_row_map():
        s = _sense_str(con)
        if s is None:
            return None, None, f"unknown constraint sense {getattr(con, 'sense', None)!r}"
        r = float(getattr(con, "rhs", 0.0) or 0.0)
        senses.extend([s] * (stop - start))
        rhs.extend([r] * (stop - start))
    return np.array(senses, dtype=object), np.array(rhs, dtype=np.float64), None


def _signed_rows(evaluator, x, senses, rhs):
    """``(residual, violation)``: ``body - rhs`` and the per-row violation (> 0 = violated)."""
    g = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64)
    if g.shape[0] != rhs.shape[0]:
        raise ValueError(f"evaluator produced {g.shape[0]} rows, map wants {rhs.shape[0]}")
    r = g - rhs
    viol = np.where(senses == "<=", r, np.where(senses == ">=", -r, np.abs(r)))
    return r, viol


def _dense_jacobian(evaluator, x):
    sparse_fn = getattr(evaluator, "evaluate_sparse_jacobian", None)
    if sparse_fn is not None:
        return sparse.csr_matrix(sparse_fn(x), dtype=np.float64)
    return sparse.csr_matrix(np.asarray(evaluator.evaluate_jacobian(x), dtype=np.float64))


def _noise_floor(J, x, r, rhs, step=None):
    """Per-row float-evaluation noise: ``16 ulp * (sum_j |J_ij x_j| + |body| + |rhs|)``.

    The residual a row can be driven to in float64 at this point, whatever units it
    is written in: it is covariant with a row rescaling (every term scales) and, under
    a translation, grows only with the magnitude the arithmetic really carries.

    ``step`` (full-length, zero on frozen columns) is the correction that produced
    this point. A backward-stable least-squares solve returns every component of it
    to ``~ulp * ||step||_inf``, so a row the step touches carries that much
    round-off too: ``16 ulp * ||step||_inf * sum_{j moved} |J_ij|`` is added. Without
    it a homogeneous row at zero (``w - v == 0`` with ``w = v = 0``, an inactive hull
    disjunct) has a floor that vanishes with the row: a solve-noise ``w = 4e-21``
    sits above ``32 ulp * 4e-21`` at every magnitude down to underflow, and the
    repair rejected every iterate of a point it had in fact repaired (#2001). The
    term is row-local, and invariant under a row rescale and a translation alike.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        term = np.asarray(abs(J) @ np.abs(x), dtype=np.float64).ravel()
        if step is not None:
            moved = (step != 0.0).astype(np.float64)
            term = (
                term
                + float(np.max(np.abs(step), initial=0.0))
                * np.asarray(abs(J) @ moved, dtype=np.float64).ravel()
            )
        noise = REPAIR_NOISE_ULPS * _EPS * (term + np.abs(r + rhs) + np.abs(rhs))
    # #2728: a singular derivative (``sqrt`` at 0 gives ``+inf``, times ``x = 0``
    # gives NaN) makes the allowance non-finite. ``viol - NaN`` is NaN, which
    # compares False everywhere, and a NaN in one row made ``max`` NaN and hid a
    # violation in another. The rule is #2314's: a non-finite allowance earns no
    # allowance, so that row is judged on its raw residual.
    noise = np.array(noise, dtype=np.float64, copy=True)
    noise[~np.isfinite(noise)] = 0.0
    return noise


def row_misses(evaluator, x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What each row is missed by at ``x``, its rounding there, and its right side.

    The miss is infinite where the row has no finite value or an unknown sense. The rounding is
    :func:`_noise_floor`, which :func:`absolute_feasibility_excess` takes off the miss: at terms
    of 1e17 it is above 100, and a caller who asks whether the row holds has to look at both.
    """
    senses, rhs, problem = _row_senses_and_rhs(evaluator)
    if problem is not None:
        n = int(evaluator.n_constraints)
        return np.full(n, np.inf), np.zeros(n), np.zeros(n)
    r, viol = _signed_rows(evaluator, x, senses, rhs)
    miss = np.where(np.isfinite(r), viol, np.inf)
    return miss, _noise_floor(_dense_jacobian(evaluator, x), x, r, rhs), rhs


def absolute_feasibility_excess(model, x_flat, *, evaluator, variables=None):
    """``(excess, where, n_compared)``: how far ``x_flat`` sits outside its rows and box (#2584).

    The test a caller's ``constr_viol_tol`` asks for: every algebraic row and every
    declared bound met to an ABSOLUTE tolerance ``t`` exactly when ``excess <= t``.
    Unlike :func:`verify_point`, whose row allowance is ``ABS_TOL * max(1, |rhs|,
    term scale)``, nothing here grows with a row's terms except float evaluation
    noise (:func:`_noise_floor`, 16 ulp of the row's magnitude): a request tighter
    than the 1e-6 default is a request about the residual itself, as POUNCE/Ipopt
    read ``constr_viol_tol`` (the unscaled maximum violation).

    Rows are the evaluator's own (``constraint_row_map``), so ``variables``/
    ``evaluator`` follow :func:`verify_point`'s declared-snapshot contract. The point
    is judged as given; integrality is :func:`verify_point`'s business. Non-algebraic
    rows (disjunctions, indicators, SOS, logic) are not judged here.

    ``n_compared`` counts the executed comparisons (CLAUDE.md §6). An evaluator
    failure or a non-finite residual is an infinite excess, never a pass.
    """
    if variables is not None:
        model = _DeclaredModelView(model, variables)
    x = np.asarray(x_flat, dtype=np.float64)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        return math.inf, "the point is not a finite 1-D vector", 0
    lb = np.concatenate([np.ravel(np.asarray(v.lb, dtype=np.float64)) for v in model._variables])
    ub = np.concatenate([np.ravel(np.asarray(v.ub, dtype=np.float64)) for v in model._variables])
    if lb.size != x.size:
        return math.inf, "the point does not match the columns", 0
    excess, where, n_compared = 0.0, "nothing violated", 0
    with np.errstate(invalid="ignore"):
        box = np.maximum(np.maximum(lb - x, x - ub), 0.0)
    box = np.where(np.isnan(box), 0.0, box)  # an infinite bound minus a finite x
    n_compared += 2 * x.size
    if box.size and float(box.max()) > excess:
        excess, where = float(box.max()), f"bound on column {int(box.argmax())}"
    if getattr(evaluator, "n_constraints", 0) > 0:
        senses, rhs, problem = _row_senses_and_rhs(evaluator)
        if problem is not None:
            return math.inf, problem, n_compared
        r, viol = _signed_rows(evaluator, x, senses, rhs)
        if not np.all(np.isfinite(r)):
            bad = int(np.argmax(~np.isfinite(r)))
            return math.inf, f"constraint row {bad} is not finite", n_compared
        net = viol - _noise_floor(_dense_jacobian(evaluator, x), x, r, rhs)
        # #2728: a non-finite net violation is a violation, never a NaN that
        # compares False and leaves the excess at zero.
        net = np.where(np.isfinite(net), net, np.inf)
        n_compared += int(net.size)
        if net.size and float(net.max()) > excess:
            excess, where = float(net.max()), f"constraint row {int(net.argmax())}"
    return excess, where, n_compared


def repair_point(
    model, x_flat, *, evaluator, variables=None, deadline=None, second_order=False
) -> RepairResult:
    """Project ``x_flat`` onto its own rows, in the units the model is written in (#1537 E).

    Why. :func:`verify_point` allows a row ``ABS_TOL * max(1, |rhs|, max_j |J_ij x_j|)``,
    and that allowance is not invariant under a change of variables that leaves the
    model identical: the floor ``1`` does not scale with the row, and ``|x_j|``
    grows with the distance of the origin. A solver's own iterates carry residuals
    at its working accuracy (LP feasibility, NLP convergence), and the allowance lets
    them through as the published incumbent. Measured on the in-repo corpus
    (``test_1537_invariance.py``): ``ex14_1_9`` with rows x1e-3 certified ``x1 =
    -9.98e-6`` against a true minimum of ~0 (row violated 9.98e-9 in the solver's
    units = 9.98e-6 in the original's, allowed 1e-6 in each); ``ex1225`` shifted by
    ~1e6 certified 30.9999959 against 31 on an equality residual of 2.1e-6 the
    shifted row's term scale allowed ~1; ``syn05hfsg`` likewise, 6.7e-6. Each is a
    point the solver's tolerance exploits, and the objective it reports is bought
    with that exploitation.

    The fix is not a different tolerance -- no fixed absolute allowance can be
    invariant under row scaling -- but a cleaner point. Newton steps on the rows
    that are violated beyond float noise (plus every equality row, so a repair
    cannot break one) move the continuous columns by the minimum-norm correction,
    with integer columns snapped and frozen and every column clipped into its box:
    the declared box, unless clipping the point into it leaves the rows more
    violated than the point as the solver returned it. The excess is then the
    clip's, not the solver's. It is repaired inside the declared box where that costs
    the objective nothing (:func:`_repair_in_declared_box`, #2921). Otherwise the
    repair runs in the box widened to the solver's own point, so it never ends further
    outside the declared box than that point; the caller re-verifies the result's bounds.
    The minimum-norm step is itself invariant under both transforms: a row rescale
    scales both sides of ``J dx = -r``, a translation changes neither. The result
    is feasible to float noise in ANY units, so the caller's verdict no longer
    depends on which coordinates the model was written in.

    Accepted only if no row ends more violated than it began (beyond noise) and the
    largest violation-beyond-noise strictly falls. The caller must still run
    :func:`verify_point` on the result and re-evaluate the objective there: this
    function moves the point, it does not vouch for it.

    ``variables`` is a :func:`declared_variables` snapshot, as in
    :func:`verify_point`; the evaluator must be built on the same declared model.

    ``deadline`` is a :func:`time.perf_counter` reading (#2492, #2522): no Newton
    iteration starts at or after it, the bound-snap candidate is not tried, and
    the sparse least-squares solve inside an iteration stops at it too. The best
    iterate found by then is returned; with none, the repair declines with reason
    ``"deadline"`` and the caller publishes the point unrepaired, as it does for
    every other decline. The repair runs after the solve, so without the deadline
    it ran past ``time_limit``: on MINLPLib ``waterno2_12`` its 8 sparse
    least-squares iterations took 8.6 s, ending a 30 s solve at 39.2 s, and on
    gastrans582_warm31_95 one LSQR solve ran to its iteration cap, 5-10 s, after
    the limit. A deadline overrun is now at most ``_LSQR_CLOCK_EVERY`` products, or one
    factorization of at most :data:`REPAIR_DIRECT_NONZEROS` nonzeros.

    ``second_order`` (#2959): when the Newton loop leaves the point short of float
    noise, try :func:`_curvature_repair` too, which steps along the negative curvature
    the violated rows have where their first derivatives vanish, then runs the same
    Newton loop. Only the contradiction judge asks for it (``_judge_contradiction``).
    """
    if _past(deadline):
        return RepairResult(None, math.inf, math.inf, 0, "deadline")
    if variables is not None:
        model = _DeclaredModelView(model, variables)
    x0 = np.asarray(x_flat, dtype=np.float64)
    if x0.ndim != 1 or not np.all(np.isfinite(x0)):
        return RepairResult(None, math.inf, math.inf, 0, "point is not a finite 1-D vector")
    lb = np.concatenate([np.ravel(np.asarray(v.lb, dtype=np.float64)) for v in model._variables])
    ub = np.concatenate([np.ravel(np.asarray(v.ub, dtype=np.float64)) for v in model._variables])
    if lb.size != x0.size:
        return RepairResult(None, math.inf, math.inf, 0, "point does not match the columns")
    if evaluator.n_constraints <= 0:
        return RepairResult(None, 0.0, 0.0, 0, "no rows")

    senses, rhs, sense_problem = _row_senses_and_rhs(evaluator)
    if sense_problem is not None:
        # Excess unknown, not zero: the caller records the decline.
        return RepairResult(None, math.inf, math.inf, 0, sense_problem)
    frozen = model_integer_mask(model) | (lb == ub)
    # E's repair, first half: the point the solver CLAIMS -- integers snapped
    # (#1380) and every column inside its declared box.
    x = np.clip(snap_integers(model, x0), lb, ub)
    r, viol = _signed_rows(evaluator, x, senses, rhs)
    if not np.all(np.isfinite(r)):
        return RepairResult(None, math.inf, math.inf, 0, "non-finite residual")
    J = _dense_jacobian(evaluator, x)
    noise0 = _noise_floor(J, x, r, rhs)
    viol0 = viol.copy()
    excess0 = float(np.max(np.maximum(viol0 - noise0, 0.0), initial=0.0))
    x_snapped = snap_integers(model, x0)
    if excess0 > 0.0 and not np.array_equal(x, x_snapped):
        # The clip into the declared box moved a column and left a row violated.
        # When the point as the solver returned it (every caller re-verifies the
        # result's bounds, so no excursion past them is published from here)
        # violates its rows by
        # less, the excess is the clip's, not the solver's, and repairing it trades
        # objective for a move no residual asked for. Measured on MINLPLib
        # ``maxmineig2``: 47 columns ~1e-12 under a 1e-8 lower bound, rows at
        # 3.5e-10, the point at the optimum 0.3955067; clipped, row 38 sat 1.857e-5
        # out, and the repair moved 61 columns by up to 0.036 to publish 0.39617,
        # withdrawing the solve's certificate. The repair then works in the box the
        # point already occupies: it never ends further outside the declared box
        # than the solver's own point, and the report's box projection (#2483) moves
        # it inside afterwards only if the moved point still verifies.
        r_s, viol_s = _signed_rows(evaluator, x_snapped, senses, rhs)
        if np.all(np.isfinite(r_s)):
            J_s = _dense_jacobian(evaluator, x_snapped)
            noise_s = _noise_floor(J_s, x_snapped, r_s, rhs)
            excess_s = float(np.max(np.maximum(viol_s - noise_s, 0.0), initial=0.0))
            if excess_s < excess0:
                in_box = _repair_in_declared_box(
                    (evaluator, senses, rhs, lb, ub, viol0, noise0),
                    (x, r, viol, J),
                    frozen,
                    excess0,
                    excess_s,
                    deadline,
                )
                if in_box is not None:
                    return in_box
                lb = np.minimum(lb, x_snapped)
                ub = np.maximum(ub, x_snapped)
                x, r, viol, J, noise0 = x_snapped, r_s, viol_s, J_s, noise_s
                viol0, excess0 = viol.copy(), excess_s
    if excess0 <= 0.0:
        return RepairResult(None, 0.0, 0.0, 0, "already feasible to float noise")

    rows_ctx = (evaluator, senses, rhs, lb, ub, viol0, noise0)
    best_x, best_excess, it, reason = _newton_repair(
        rows_ctx, x, r, viol, J, frozen, excess0, deadline
    )
    exact: tuple = ()
    if second_order and (best_x is None or best_excess > 0.0) and not _past(deadline):
        curved_x, curved_excess, it_c, exact = _curvature_repair(
            rows_ctx, x, frozen, excess0, deadline
        )
        it += it_c
        if curved_x is not None and (best_x is None or curved_excess < best_excess):
            best_x, best_excess = curved_x, curved_excess
    if best_x is None:
        return RepairResult(None, excess0, excess0, it, reason)

    # Second candidate (#2001): the active bounds of the point the solver was
    # converging to. A continuous column within the repair's own move of a bound
    # (``dist <= ||best_x - x||_inf``) is, at the resolution the repair works at,
    # on that bound -- an LP/barrier point stops ~tol inside it. The min-norm step
    # leaves it free and spends the correction along it instead; on cstr nt=5
    # (`x40` 3.0e-5 under its bound, repair move 5.0e-5) that published 2.79188879
    # where the bound-snapped repair reaches the sub-NLP's 2.79188379. Snapped
    # and frozen, the same Newton loop runs again; the lower objective wins at no
    # worse excess (beyond rounding, :data:`REPAIR_SAME_EXCESS`). A candidate is only
    # ever a point: verify_point still vouches.
    move = float(np.max(np.abs(best_x - x), initial=0.0))
    dist_lo, dist_hi = x - lb, ub - x
    snap_lo = ~frozen & (dist_lo > 0.0) & (dist_lo <= move) & (dist_lo <= dist_hi)
    snap_hi = ~frozen & (dist_hi > 0.0) & (dist_hi <= move) & ~snap_lo
    if np.any(snap_lo | snap_hi) and not _past(deadline):
        xs = np.where(snap_lo, lb, np.where(snap_hi, ub, x))
        rs, vs = _signed_rows(evaluator, xs, senses, rhs)
        if np.all(np.isfinite(rs)):
            Js = _dense_jacobian(evaluator, xs)
            snap_x, snap_excess, it_s, _ = _newton_repair(
                rows_ctx, xs, rs, vs, Js, frozen | snap_lo | snap_hi, excess0, deadline
            )
            if snap_x is not None and snap_excess <= best_excess * (1.0 + REPAIR_SAME_EXCESS):
                f_a = float(evaluator.evaluate_objective(best_x))
                f_b = float(evaluator.evaluate_objective(snap_x))
                if math.isfinite(f_b) and (not math.isfinite(f_a) or f_b < f_a):
                    return RepairResult(snap_x, excess0, snap_excess, it + it_s, "", exact)
    return RepairResult(best_x, excess0, best_excess, it, "", exact)


#: The share by which two excesses may differ and count as equal in :func:`repair_point`.
#: Where the equality rows contradict each other in the last digits of their data, both
#: candidates end at the same floor, equal but for rounding. On ``maxmineig2`` (two rows,
#: floor 5.163158e-9) ``<=`` then dropped the one at the optimum, 0.39550694, for the one the
#: minimum-norm step had carried to 0.39738, and the solve lost its certificate (#2925).
REPAIR_SAME_EXCESS = 1e-6

#: How much :func:`_repair_in_declared_box` may worsen the objective of the clipped
#: point, relative to ``max(1, |objective|)``.
REPAIR_BOX_OBJECTIVE = 1e-6
#: The share of the clip's row excess :func:`_repair_in_declared_box` may leave.
REPAIR_BOX_EXCESS = 1e-3


def _repair_in_declared_box(
    rows_ctx, start, frozen, excess0, excess_out, deadline
) -> Optional[RepairResult]:
    """The clipped point ``start`` repaired inside the declared box, or ``None`` (#2921).

    For a point that keeps its rows only by sitting outside the box. An interior-point
    solve relaxes each bound by 1e-8, and the report then moves the point inside
    (``Model._project_result_onto_declared_box``). On rows with large coefficients that
    move is not small: ``popdynm25/50/100`` came back 1e-8 outside a bound with rows at
    4e-12, and were published inside it with 1392 to 5592 rows up to 9.2e-5 off, which
    ``verify_point`` accepts because the rows' terms reach 6000. Repaired from there the
    rows are clean and the objective moves by 1.5e-10 relative.

    Taken only if it undoes what the clip did to the rows (down to ``excess_out``, or by
    :data:`REPAIR_BOX_EXCESS`), at an objective no worse than the clipped point's: on
    ``maxmineig2`` this repair moves 61 columns by up to 0.036 and costs the solve its
    certificate.
    """
    evaluator = rows_ctx[0]
    x, r, viol, J = start
    best_x, best_excess, it, _ = _newton_repair(rows_ctx, x, r, viol, J, frozen, excess0, deadline)
    if best_x is None or best_excess > max(excess_out, REPAIR_BOX_EXCESS * excess0):
        return None
    clipped = float(evaluator.evaluate_objective(x))
    moved = float(evaluator.evaluate_objective(best_x))
    if not (moved <= clipped + REPAIR_BOX_OBJECTIVE * max(1.0, abs(clipped))):
        return None
    return RepairResult(best_x, excess0, best_excess, it)


def _min_norm_lstsq(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimum-norm least-squares solution of ``A x = b``.

    numpy's driver (``gelsd``, an iterative SVD) can fail to converge on a finite,
    well-scaled but rank-deficient system: on MINLPLib ``pooling_bental5tp`` a 68x72
    repair Jacobian of rank 55 with entries up to 234 raised ``LinAlgError: SVD did
    not converge in Linear Least Squares`` out of a default ``Model.solve()``, while
    SciPy's ``gelsd``, ``gelsy`` and ``gelss`` all solve it to a residual ~1e-23.
    On that error the same minimum-norm problem is solved by LAPACK's ``gelsy``
    (complete orthogonal factorization: no SVD iteration that can diverge). Every
    system numpy solves is unchanged; a second failure is raised.
    """
    try:
        x = np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        import scipy.linalg

        x = scipy.linalg.lstsq(A, b, lapack_driver="gelsy")[0]
    return np.asarray(x, dtype=np.float64)


def _past(deadline) -> bool:
    """Whether the ``time.perf_counter()`` reading ``deadline`` has passed."""
    import time

    return deadline is not None and time.perf_counter() >= deadline


class _RepairDeadline(Exception):
    """Raised inside LSQR's products when the repair's deadline passes (#2522).

    Private to :func:`_newton_repair`, which catches exactly this class and
    declines; LSQR has no time limit of its own and cannot be stopped otherwise.
    """


#: LSQR products between clock reads in :func:`_min_norm_lstsq_sparse`.
_LSQR_CLOCK_EVERY = 32

#: LSQR iterations before a factorization is tried (at most 0.07 s on the 91 systems of
#: :func:`_min_norm_direct`). They are enough for a few long rows, whose factors can fill
#: up: 40 rows of 750 nonzeros take 14 iterations, 2 ms, against 3.9 s and 260 MB.
_LSQR_FIRST = 200

#: The diagonal shift of :func:`_min_norm_direct`'s second block, on rows of unit norm:
#: it keeps the matrix nonsingular when rows are dependent, and moves the step by about
#: this much, relatively.
_DIRECT_SHIFT = 1e-14

#: The size of ``B B'`` over that of ``B' B`` under which :func:`_min_norm_direct` eliminates
#: the columns first. At a tie that order can be hopeless: MINLPLib ``parabol_p`` (0.999) took
#: 117 s and 152 million factor entries against 0.12 s and 2 million, after a solve with a
#: limit of 30 s. Both orders on the 391 systems of MINLPLib (at a random point, cut at 12 s):
#: with 0.5 every one is through, in 10.4 s at most and 110 s in all, and any cut from 0.3 to 0.8
#: does the same; with 1, as it was, two are not, and without this order six.
_DIRECT_BY_COLUMNS = 0.5

#: How well the direct step must solve its system, relative to the right-hand side.
_DIRECT_RESIDUAL = 1e-6


def _min_norm_direct(A, b: np.ndarray) -> Optional[np.ndarray]:
    """The minimum-norm solution of a consistent sparse ``A x = b`` by one sparse LU, or
    ``None`` when it did not solve the system, or when ``A`` has more than
    :data:`REPAIR_DIRECT_NONZEROS` nonzeros (#2921): one factorization cannot be stopped
    partway, and that cap is what bounds it.

    Solves ``[[I, B'], [B, -e I]] [x, y] = [0, c]`` with ``B x = c`` the system at unit row
    norms, which leaves its solutions unchanged. The answer is used only when its residual
    says it is one. An inconsistent system has none, and its least-squares step
    depends on the row norms, so that one is left to LSQR.

    Measured on the repair's own systems at a random point (the 91 of 513 MINLPLib
    continuous models past :data:`REPAIR_DENSE_SVD_CELLS`): 6.8 s in all against more than
    53.8 s for LSQR (6 of its solves were cut at 3 s), at most 1.05 s.
    """
    from scipy.sparse.linalg import splu

    if A.nnz > REPAIR_DIRECT_NONZEROS:
        return None
    m, n = A.shape
    norms = np.sqrt(np.asarray(A.multiply(A).sum(axis=1), dtype=np.float64).ravel())
    scale = 1.0 / np.where(norms > 0.0, norms, 1.0)
    B = sparse.diags(scale) @ A
    K = sparse.bmat(
        [[sparse.identity(n), B.T], [B, -_DIRECT_SHIFT * sparse.identity(m)]], format="csc"
    )
    # Eliminating the columns first leaves the pattern of ``B B'``, which columns with many
    # nonzeros fill. SuperLU's default order leaves about that of ``B' B``, which long rows
    # fill, and is the safe one: the other keeps small pivots.
    per_row = np.diff(A.indptr).astype(np.float64)
    per_col = np.diff(A.tocsc().indptr).astype(np.float64)
    order: dict[str, Any] = {}
    if per_col @ per_col < _DIRECT_BY_COLUMNS * (per_row @ per_row):
        order = dict(
            permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.1, options=dict(SymmetricMode=True)
        )
    try:
        z = splu(K, **order).solve(np.concatenate([np.zeros(n), scale * b]))[:n]
    except (RuntimeError, MemoryError):
        # "Factor is exactly singular", or no room for the factors: SuperLU asks for many
        # times the matrix up front, and LSQR needs next to nothing.
        return None
    if not np.all(np.isfinite(z)):
        return None
    left = float(np.max(np.abs(A @ z - b), initial=0.0))
    if left > _DIRECT_RESIDUAL * float(np.max(np.abs(b), initial=0.0)):
        return None
    return np.asarray(z, dtype=np.float64)


def _min_norm_lstsq_sparse(
    A, b: np.ndarray, deadline=None, *, finish: bool = True
) -> Optional[np.ndarray]:
    """Minimum-norm least-squares solution of the sparse system ``A x = b``.

    :data:`_LSQR_FIRST` iterations of LSQR, then :func:`_min_norm_direct` if they do not
    converge, then LSQR to its iteration limit, or ``None`` there without ``finish``.

    LSQR started from zero converges to the minimum-norm least-squares solution,
    the same point :func:`_min_norm_lstsq` returns, rank-deficient systems
    included, while working on ``A``'s nonzeros instead of a dense SVD. Above
    :data:`REPAIR_DENSE_SVD_CELLS` the dense ``gelsd`` dominated the published
    incumbent's repair: ~1-3 s on tbfp-network's equality rows single-threaded,
    and ~19 s when two solves shared four cores with OpenBLAS's threads
    (neos-4393408-tinui, mc7; 2026-11-14). The repaired point is re-verified by
    the caller either way, so the solver choice cannot make a point feasible
    that is not.

    With a ``deadline``, ``A``'s products read the clock on the first call and
    every :data:`_LSQR_CLOCK_EVERY` calls after, and raise :class:`_RepairDeadline` once it has
    passed. The products themselves are unchanged, so a repair that finishes in
    time returns the same iterate bit for bit.
    """
    from scipy.sparse.linalg import LinearOperator, lsqr

    if _past(deadline):
        raise _RepairDeadline
    m, n = A.shape
    op = A
    if deadline is not None:
        calls = [0]

        def _tick():
            calls[0] += 1
            if calls[0] % _LSQR_CLOCK_EVERY == 1 and _past(deadline):
                raise _RepairDeadline

        def _mv(v):
            _tick()
            return A @ v

        def _rmv(v):
            _tick()
            return A.T @ v

        op = LinearOperator((m, n), matvec=_mv, rmatvec=_rmv, dtype=np.float64)
    most = max(1000, 4 * min(m, n))
    out = lsqr(op, b, atol=1e-15, btol=1e-15, conlim=1e15, iter_lim=min(_LSQR_FIRST, most))
    if out[1] == 7:  # the iteration limit
        step = _min_norm_direct(A, b)
        if step is not None or not finish:
            return step
        out = lsqr(op, b, atol=1e-15, btol=1e-15, conlim=1e15, iter_lim=most)
    return np.asarray(out[0], dtype=np.float64)


def _newton_repair(rows_ctx, x, r, viol, J, frozen, excess0, deadline=None):
    """The Newton loop of :func:`repair_point` from ``x`` with ``frozen`` columns.

    Returns ``(best_x, best_excess, iterations, reason)``; ``best_x`` is ``None``
    (with ``reason``) when no iterate kept every row within its start and strictly
    lowered the largest violation-beyond-noise below ``excess0``. No iteration
    starts once ``deadline`` (a :func:`time.perf_counter` reading) has passed, and
    an LSQR solve stopped by it ends the loop; the best iterate so far is kept.
    """
    evaluator, senses, rhs, lb, ub, viol0, noise0 = rows_ctx
    noise = _noise_floor(J, x, r, rhs)
    active = (senses == "==") | (viol > noise)
    best_x, best_excess, it = None, excess0, 0
    declined = "no step reduced the violation"
    for it in range(1, REPAIR_MAX_ITER + 1):
        if _past(deadline):
            declined, it = "deadline", it - 1
            break
        rows = np.nonzero(active)[0]
        cols = np.nonzero(~frozen)[0]
        if rows.size == 0 or cols.size == 0:
            break
        sub = J[rows][:, cols]
        if rows.size * cols.size <= REPAIR_DENSE_SVD_CELLS:
            A = sub.toarray()
            if not np.all(np.isfinite(A)):
                break
            step = _min_norm_lstsq(A, -r[rows])
        else:
            A = sparse.csr_matrix(sub, dtype=np.float64)
            if not np.all(np.isfinite(A.data)):
                break
            large = rows.size * cols.size > REPAIR_MAX_CELLS
            too_large = f"system {rows.size}x{cols.size} too large"
            if large and A.nnz > REPAIR_DIRECT_NONZEROS:
                declined, it = too_large, it - 1
                break
            try:
                found = _min_norm_lstsq_sparse(A, -r[rows], deadline, finish=not large)
            except _RepairDeadline:
                declined, it = "deadline", it - 1
                break
            if found is None:
                declined, it = too_large, it - 1
                break
            step = found
        xn = x.copy()
        xn[cols] += step
        hit = (xn < lb) | (xn > ub)
        xn = np.clip(xn, lb, ub)
        rn, vn = _signed_rows(evaluator, xn, senses, rhs)
        if not np.all(np.isfinite(rn)):
            break
        Jn = _dense_jacobian(evaluator, xn)
        full_step = np.zeros_like(x)
        full_step[cols] = step
        noise_n = _noise_floor(Jn, xn, rn, rhs, full_step)
        x, r, viol, J = xn, rn, vn, Jn
        frozen = frozen | hit
        active = active | (viol > noise_n)
        excess = float(np.max(np.maximum(viol - noise_n, 0.0), initial=0.0))
        # No row may end more violated than it began, beyond either noise floor --
        # except up to the iterate's own largest excess, which must still fall
        # strictly below ``excess0``. With the integers frozen the equality rows can
        # be inconsistent (no exact completion exists), and the least-squares step
        # then has to leave the residual somewhere: on portfol_roundlot it took the
        # lot rows from up to 1.165e-6 to ~1e-12 while the budget row went from
        # 1.16504e-7 to 1.16550e-7, and the strict row-by-row rule threw the whole
        # repair away, publishing the 1.165e-6 point. Letting a row grow only up to
        # the new largest excess keeps what the rule is for -- no row ends above the
        # frontier the repair claims to have lowered -- and the caller still
        # re-verifies the point and re-evaluates its objective.
        cap = np.maximum(viol0, np.maximum(noise0, noise_n))
        no_row_worse = bool(np.all(viol <= np.maximum(cap, excess + noise_n)))
        if no_row_worse and excess < best_excess:
            best_x, best_excess = x.copy(), excess
        if excess <= 0.0:
            break
    if best_x is None:
        return None, excess0, it, declined
    return best_x, best_excess, it, ""


#: Most columns :func:`_curvature_repair` forms the dense Lagrangian Hessian over.
REPAIR_CURVATURE_MAX_COLS = 2000
#: The multiples of the second-order step length :func:`_curvature_repair` tries. ``1``
#: zeroes the weighted violation on the quadratic model; ``2`` is for when higher-order
#: terms or several rows leave that step short, and overshooting costs little, since an
#: inequality's slack absorbs it and the Newton loop after it restores the equalities.
_CURVATURE_STEPS = (1.0, 2.0)


def _curvature_repair(rows_ctx, x, frozen, excess0, deadline=None):
    """A repair from ``x`` that starts with a second-order step (#2959).

    Returns ``(best_x, best_excess, iterations, exact)`` on :func:`_newton_repair`'s
    terms (``best_x`` is ``None`` when no candidate qualified). ``exact`` holds every
    qualifying candidate that reached float noise (excess ``<= 0``), ``best_x`` among
    them when it did: the starts can reach different points, and which has the least
    excess says nothing about which side of a bound it lies on.

    Why. The Newton loop moves only along the rows' first derivatives. Where a
    violated row is stationary in the direction that would satisfy it, the
    minimum-norm step cannot move that way. Measured on ``x == 1e-4, x*x <= d*d``
    from ``(1e-4, 0)``: the row's derivative in ``d`` is 0 at ``d = 0``, the step
    moved only ``x``, which the equality pins, and eight iterations took the excess
    from 1.0e-8 to 9.99999960e-9. The contradiction judge then could not settle a
    correct bound and withdrew it.

    The step. ``N`` spans the null space of the active rows' Jacobian over the free
    columns, so moving along it changes no active row to first order. Each violated
    row ``i`` is weighted ``s_i / viol_i`` (``s_i`` the sign that reduces it), which
    is invariant under a row rescale, and ``u`` is the eigenvector of the most
    negative eigenvalue ``mu`` of ``N^T (sum_i w_i H_i) N``. Along ``u`` the weighted
    violation falls by ``t^2 |mu| / 2``, which is ``1`` (every violated row fixed, on
    average) at ``t = sqrt(2 / |mu|)``. Steps ``k t u`` for each ``k`` in
    :data:`_CURVATURE_STEPS` and both signs (the eigenvector's sign is arbitrary) are
    clipped into the box, and the Newton
    loop runs from each. The candidate is accepted on the loop's own test: no row
    worse than at ``x``, beyond noise, and the excess strictly below ``excess0``. It
    is a point only; the caller still verifies it.

    It declines (``None``) when the evaluator has no Lagrangian Hessian (an affine
    or a logic-stacked evaluator), when there are more than
    :data:`REPAIR_CURVATURE_MAX_COLS` columns, when the null space is empty, or when
    it has no negative curvature. Deterministic: no clock is read beyond
    ``deadline``, which the judge does not pass.
    """
    evaluator, senses, rhs, lb, ub, viol0, noise0 = rows_ctx
    hessian = getattr(evaluator, "evaluate_lagrangian_hessian", None)
    n = x.size
    if hessian is None or n > REPAIR_CURVATURE_MAX_COLS:
        return None, excess0, 0, ()
    r, viol = _signed_rows(evaluator, x, senses, rhs)
    J = _dense_jacobian(evaluator, x)
    noise = _noise_floor(J, x, r, rhs)
    bad = viol > noise
    cols = np.nonzero(~frozen & (ub > lb))[0]
    if not np.any(bad) or cols.size == 0:
        return None, excess0, 0, ()
    active = (senses == "==") | bad
    A = J[np.nonzero(active)[0]][:, cols].toarray()
    if not np.all(np.isfinite(A)):
        return None, excess0, 0, ()
    _u, sv, vt = np.linalg.svd(A, full_matrices=True)
    tol = max(A.shape) * _EPS * float(np.max(sv, initial=0.0))
    rank = int(np.sum(sv > tol))
    N = vt[rank:].T
    if N.shape[1] == 0:
        return None, excess0, 0, ()
    sign = np.where(senses == "<=", 1.0, np.where(senses == ">=", -1.0, np.sign(r)))
    lam = np.zeros(r.size, dtype=np.float64)
    lam[bad] = sign[bad] / viol[bad]
    H = np.asarray(hessian(x, 0.0, lam), dtype=np.float64)
    if H.shape != (n, n) or not np.all(np.isfinite(H)):
        return None, excess0, 0, ()
    M = N.T @ H[np.ix_(cols, cols)] @ N
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    mu = float(w[0])
    if not mu < 0.0:
        return None, excess0, 0, ()
    u = N @ V[:, 0]
    t = math.sqrt(2.0 / -mu)
    best_x, best_excess, its = None, excess0, 0
    exact: list = []
    for k in _CURVATURE_STEPS:
        for direction in (1.0, -1.0):
            if _past(deadline):
                return best_x, best_excess, its, tuple(exact)
            xs = x.copy()
            xs[cols] += direction * k * t * u
            xs = np.clip(xs, lb, ub)
            rs, vs = _signed_rows(evaluator, xs, senses, rhs)
            if not np.all(np.isfinite(rs)):
                continue
            Js = _dense_jacobian(evaluator, xs)
            noise_s = _noise_floor(Js, xs, rs, rhs)
            excess_s = float(np.max(np.maximum(vs - noise_s, 0.0), initial=0.0))
            cap = np.maximum(viol0, np.maximum(noise0, noise_s))
            if excess_s < excess0 and bool(np.all(vs <= np.maximum(cap, excess_s + noise_s))):
                if excess_s < best_excess:
                    best_x, best_excess = xs, excess_s
                if excess_s <= 0.0:
                    exact.append(xs)
                    continue
            nx, ne, it, _ = _newton_repair(rows_ctx, xs, rs, vs, Js, frozen, excess0, deadline)
            its += it
            if nx is not None:
                if ne < best_excess:
                    best_x, best_excess = nx, ne
                if ne <= 0.0:
                    exact.append(nx)
    return best_x, best_excess, its, tuple(exact)


def incumbent_repair_enabled() -> bool:
    """``DISCOPT_INCUMBENT_REPAIR`` (#1537 E): repair the published incumbent.

    See :func:`repair_point`. ``=0`` publishes the solver's point unrepaired.

    Default ON from introduction. The §5 panel (2026-10-02, the 66 in-repo
    MINLPLib instances, 20 s, arms interleaved) was cert-clean: incorrect 0 in
    both arms, certified 49 -> 49, no certificate lost or gained, 16 incumbents
    repaired with an objective shift of at most 2.4e-7. ``=0`` is kept as an
    opt-out for A/B-ing the published point against the solver's raw one, not
    as a parked graduation.
    """
    import os

    return os.environ.get("DISCOPT_INCUMBENT_REPAIR", "1") != "0"
