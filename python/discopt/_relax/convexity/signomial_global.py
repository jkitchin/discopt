"""Certified global solver for a MIXED-SIGN signomial box program (issue #114).

Scope (deliberately narrow, sound-by-construction)
--------------------------------------------------
This module globally solves a *single* class:

    minimise  S(x) = sum_k c_k * prod_j x_j^{a_kj}        (some c_k < 0)
    subject to        x_j in [lb_j, ub_j],   0 < lb_j <= ub_j < inf,

i.e. a **mixed-sign signomial minimised over a strictly-positive, bounded box,
with no constraints beyond the variable bounds**. Such a program is non-convex
and has no exact ``y = log x`` convex reformulation (``log`` of a mixed-sign sum
is not convex), so the shipped GP path correctly *abstains* on it
(:func:`discopt.gp.classify_gp` returns ``None`` on any negative coefficient).
This module is the opt-in global scheme that certifies that class.

Method — spatial branch-and-bound on the CERTIFIED log-domain DC envelope
-------------------------------------------------------------------------
Lift ``u_j = log x_j``. On any sub-box ``[u_lb, u_ub]`` the certified
difference-of-convex envelope of
:func:`discopt._relax.symbolic.signed_signomial.signed_signomial_dc_envelope`
gives a **convex** underestimator ``cv(u) <= S(x)`` (``cv = Pplus - SEC[Pminus]``,
``Pplus`` the convex positive posynomial part, ``SEC[Pminus]`` the affine secant
overestimator of the negative part). A rigorous lower bound on ``min_box S`` is
then obtained without trusting the numerical optimiser: at any point ``u0`` the
supporting hyperplane of the convex ``cv``,

    h(u) = cv(u0) + grad cv(u0) . (u - u0)  <=  cv(u)  <=  S(exp(u)),

underestimates ``cv`` on the whole box, so its box minimum (closed form — an
affine function is minimised at a box corner)

    LB = cv(u0) + sum_j min( g_j (u_lb_j - u0_j), g_j (u_ub_j - u0_j) )

is a valid dual bound on ``min_box S`` **for any** ``u0`` (the hyperplane bound
holds regardless of optimiser accuracy; a poor ``u0`` only loosens it, never
invalidates it). Evaluating the *true* ``S`` at ``exp(u0)`` — a point inside the
box — gives a valid feasible upper bound (incumbent). Branching bisects the
widest ``u``-dimension; because ``SEC[Pminus] -> Pminus`` as the box shrinks, the
DC gap closes and the scheme converges.

Soundness contract
------------------
* Every node bound is ``<= min_box S`` (a valid dual bound); every incumbent is
  ``S`` at a genuinely feasible box point (a valid primal bound). The reported
  ``bound`` is the minimum open-node dual bound, so ``bound <= optimum <=
  objective`` always holds.
* ``gap_certified=True`` is returned **only** when the tree closes to within the
  gap tolerance with a finite incumbent — never on a node/time limit. On a limit
  the valid (but not yet tight) bound is returned with ``gap_certified=False``: a
  sound under-claim, never a false certificate.
* :func:`classify_signomial_global` also accepts a signomial objective with
  **signomial inequality constraints** over the same positive box (issue #114
  follow-up): each body is normalised to ``s_i(u) <= 0`` and relaxed per node by
  its convex DC underestimator ``cv_i(u) <= s_i(u)`` (a valid outer
  approximation — the relaxed feasible region *contains* the true one), so the
  node bound stays a valid dual bound and a closed tree certifies the
  *constrained* optimum. Incumbents come from a true-problem local solve and are
  accepted only if genuinely feasible.
* :func:`classify_signomial_global` abstains (returns ``None``) on anything
  outside that class — integer variables, non-positive/unbounded box, a
  signomial *equality* or any non-signomial constraint body, a purely
  posynomial/GP program (the exact GP path owns it), maximisation, or a
  non-signomial objective — so the default solve path and the GP abstention are
  untouched.
* Constrained-node tightening (issue #741): every device stacked on the
  constrained relaxation is itself certified, so the node bound stays a valid
  dual bound on the *retained* set (all truly feasible points at least as good
  as the incumbent — a set that always contains the constrained optimum):
  certified log-domain OBBT with the incumbent objective cut
  (:func:`_obbt_tighten`, each coordinate bound proven by the Lagrangian
  corner mechanism, never by trusting the convex subsolver, and backed off by
  a numerical margin before use); a rigorous interval floor on the objective
  and on the fitted Lagrangian (:func:`_interval_min`,
  :func:`_interval_min_weighted`); monotone parent-bound inheritance (a child
  box is a subset of its parent's box, so the parent bound remains valid); and
  certified pruning (interval-positive constraint body, or an OBBT-emptied
  box, whose leaf keeps the objective-cut value as its certified bound). A
  tree whose every leaf is certified relaxed-infeasible with no feasible point
  found returns ``status="infeasible"`` with ``gap_certified=True`` — a
  rigorous infeasibility certificate. Branching and warm starts are pure
  efficiency heuristics (gap-guided coordinate choice, split at the node's
  relaxation point) and never affect validity.

Reached by an explicit ``solve(solver="sgo")`` and general (keyed only on model
structure, never on instance names). It is deliberately **not** auto-routed from
a plain ``solve()``: a default-OFF ``DISCOPT_SGO`` env flag used to do that,
promising a graduation panel that was never run, and #1388 retired it under
CLAUDE.md §5. The engine was kept rather than deleted precisely because giving it
an addressable selector costs nothing -- the same shape ``solver="gp-minlp"``
already had. Auto-routing it would be a bound-changing default change and would
need the §5 panel first.

References
----------
* Lundell, A. & Westerlund, T. Signomial global optimization (SGO).
* Maranas, C. D. & Floudas, C. A. (1997). Global optimization in generalized
  geometric programming. *Comput. Chem. Eng.* 21(4), 351-369.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from discopt._relax._fallback import warn_fallback_once
from discopt._relax.convexity.signomial import (
    SignomialForm,
    is_signomial,
)
from discopt.modeling.core import Model, SolveResult, VarType

# Absolute floor on a sub-box width (in log units) below which we stop splitting
# a dimension — protects against infinite subdivision on a degenerate axis.
_MIN_LOG_WIDTH = 1e-7


@dataclass
class SignomialGlobalStructure:
    """A recognised signomial program (box, or box + signomial constraints).

    ``terms`` / ``offsets`` are the objective's log-domain ``(sigma, log_c,
    exps)`` form and the ordered flat scalar offsets defining the ``u = log x``
    coordinate order. ``u_lb`` / ``u_ub`` are the log-box. ``offset_to_var`` maps
    each participating offset back to its model variable for recovering ``x`` in
    the result.

    ``constraint_terms`` is the list of signomial *inequality* constraint bodies,
    each already normalised to ``body(u) <= 0`` and expressed over the SAME
    unified ``offsets`` ordering as the objective (a ``>=`` row is sign-flipped on
    ingest). An empty list is the box-only class (unchanged legacy behaviour).
    ``offsets`` is the union of every offset appearing in the objective or any
    constraint, so ``u`` spans all participating variables.

    ``integer_coords`` lists the ``u``-column indices whose model variable is
    INTEGER (issue #741 Task 2). An empty list is the pure-continuous class
    (unchanged legacy behaviour); a non-empty list switches on integer spatial
    branching + integer bound rounding + integer-feasible incumbent recovery in
    :func:`solve_signomial_global`, wrapping the same continuous node relaxation.
    """

    terms: list
    offsets: list[int]
    u_lb: np.ndarray
    u_ub: np.ndarray
    offset_to_var: dict[int, tuple[str, int, int]]  # offset -> (name, size, local_idx)
    constraint_terms: list = field(default_factory=list)
    integer_coords: list[int] = field(default_factory=list)


def _offset_layout(model: Model) -> dict[int, tuple[str, int, int, float, float]]:
    """Map each flat scalar offset to ``(name, size, local_idx, lb, ub)``."""
    layout: dict[int, tuple[str, int, int, float, float]] = {}
    offset = 0
    for v in model._variables:
        lb = np.asarray(v.lb, dtype=np.float64).reshape(-1)
        ub = np.asarray(v.ub, dtype=np.float64).reshape(-1)
        for k in range(v.size):
            layout[offset + k] = (v.name, v.size, k, float(lb[k]), float(ub[k]))
        offset += v.size
    return layout


def _terms_over_offsets(
    form: SignomialForm, index: dict[int, int], n: int, *, flip: bool = False
) -> list[tuple[float, float, np.ndarray]]:
    """Pack a :class:`SignomialForm` into ``(sigma, log_c, exps)`` over a FIXED
    unified offset ordering (``index`` maps flat offset -> column). ``flip=True``
    negates every term's sign (used to turn a ``body >= 0`` row into ``-body <=
    0``). Unlike :func:`signomial_dc_terms` the exponent columns are keyed on the
    shared model-wide ordering so the objective and every constraint share one
    ``u`` coordinate system.
    """
    sgn = -1.0 if flip else 1.0
    terms: list[tuple[float, float, np.ndarray]] = []
    for mono in form.monomials:
        sigma = sgn * (1.0 if mono.coeff > 0.0 else -1.0)
        log_c = math.log(abs(mono.coeff))
        exps = np.zeros(n, dtype=np.float64)
        for off, e in mono.exponents.items():
            if abs(e) > 1e-12:
                exps[index[off]] = e
        terms.append((sigma, log_c, exps))
    return terms


def classify_signomial_global(model: Model) -> Optional[SignomialGlobalStructure]:
    """Recognise a signomial program (box, or box + signomial inequalities).

    Abstains (``None``) unless *all* hold: a single MINIMISE objective; every
    variable continuous **or integer** with a strictly-positive, finite
    ``[lb, ub]`` (so the ``u = log x`` box is bounded — a ``0``-valued binary or
    an integer that can be ``0`` breaks the log lift and abstains); the objective
    is a signomial (:func:`is_signomial`); **every constraint is a signomial
    inequality** (``<=`` / ``>=`` — an equality signomial or any non-signomial
    body -> abstain); and the program is genuinely mixed-sign *somewhere* — the
    objective is mixed-sign, or some normalised constraint body carries a
    negative term. A program with no negative term anywhere is a posynomial/GP
    that the exact GP path owns, so we abstain and leave it untouched.

    With no constraints this is the original box-only class (bound is the exact
    optimum). With signomial constraints each body is normalised to ``body <= 0``
    (a ``>=`` row is sign-flipped) and relaxed per node by its certified convex DC
    underestimator ``cv(u) <= body(u)`` — a valid *outer* approximation whose
    feasible region contains the true one — so the node bound is a valid dual
    bound and a closed tree certifies the constrained optimum. **Integer**
    variables (issue #741 Task 2) are recorded in ``integer_coords`` and driven
    by integer spatial branching in the solver; the per-node relaxation simply
    relaxes them to the continuous log-box (a valid lower bound, since the
    integer-feasible region is a subset), so soundness is unchanged and a closed
    tree certifies the integer optimum.
    """
    from discopt.modeling.core import ObjectiveSense

    if model._objective is None:
        return None
    if model._objective.sense != ObjectiveSense.MINIMIZE:
        return None
    # Track which flat offsets belong to integer variables (Task 2).
    integer_offsets: set[int] = set()
    offset = 0
    for v in model._variables:
        if v.var_type not in (VarType.CONTINUOUS, VarType.INTEGER):
            return None  # binary / other -> out of class (0-lb breaks the log lift)
        lb = np.asarray(v.lb, dtype=np.float64).reshape(-1)
        ub = np.asarray(v.ub, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(lb)) or not np.all(np.isfinite(ub)):
            return None
        if np.any(lb <= 0.0):
            return None
        if np.any(ub < lb):
            return None
        if v.var_type == VarType.INTEGER:
            integer_offsets.update(range(offset, offset + v.size))
        offset += v.size

    obj_form = is_signomial(model._objective.expression, model)
    if obj_form is None:
        return None

    # Parse every constraint as a signomial inequality normalised to body <= 0.
    con_forms: list[SignomialForm] = []
    # The program genuinely needs the signed-signomial DC treatment iff some body
    # (objective, or a normalised constraint) carries a *negative non-constant*
    # monomial — a real ``Pplus - Pminus`` difference. A negative *constant* is
    # just a shifted right-hand side and keeps the body a convex posynomial, so
    # a posynomial objective with only posynomial ``<=`` rows is a convex GP the
    # exact GP path owns; we abstain and leave it untouched.
    needs_dc = obj_form.is_mixed_sign
    for c in (*model._constraints, *model._builder_linear_constraints()):
        # Only plain relational Constraints are in-class; anything else
        # (indicator, SOS, logical, ...) is out-of-class -> abstain.
        sense = getattr(c, "sense", None)
        body = getattr(c, "body", None)
        rhs = getattr(c, "rhs", None)
        if sense not in ("<=", ">=") or body is None:
            return None
        # Normalised model constraints keep rhs == 0.0; guard defensively.
        if rhs is not None and abs(float(rhs)) > 1e-15:
            return None
        cf = is_signomial(body, model)
        if cf is None:
            return None
        norm = cf if sense == "<=" else _flip_form(cf)  # normalise to body <= 0
        con_forms.append(norm)
        if _has_negative_nonconstant(norm):
            needs_dc = True

    if not needs_dc:
        return None  # pure posynomial/GP -> exact GP path owns it; abstain.

    # Unified offset ordering across the objective and every constraint.
    offset_set: set[int] = set(obj_form.variable_offsets())
    for cf in con_forms:
        offset_set |= cf.variable_offsets()
    offsets = sorted(offset_set)
    index = {off: j for j, off in enumerate(offsets)}
    n = len(offsets)

    obj_terms = _terms_over_offsets(obj_form, index, n)
    constraint_terms = [_terms_over_offsets(cf, index, n) for cf in con_forms]

    layout = _offset_layout(model)
    u_lb = np.array([math.log(layout[o][3]) for o in offsets], dtype=np.float64)
    u_ub = np.array([math.log(layout[o][4]) for o in offsets], dtype=np.float64)
    offset_to_var = {o: (layout[o][0], layout[o][1], layout[o][2]) for o in offsets}
    integer_coords = [j for j, o in enumerate(offsets) if o in integer_offsets]
    return SignomialGlobalStructure(
        terms=obj_terms,
        offsets=offsets,
        u_lb=u_lb,
        u_ub=u_ub,
        offset_to_var=offset_to_var,
        constraint_terms=constraint_terms,
        integer_coords=integer_coords,
    )


def _flip_form(form: SignomialForm) -> SignomialForm:
    """Return ``-form`` (every coefficient negated) as a new :class:`SignomialForm`.

    Used to normalise a ``body >= 0`` constraint into ``-body <= 0`` while keeping
    the canonical monomial structure.
    """
    from discopt._relax.convexity.posynomial import Monomial

    return SignomialForm([Monomial(-m.coeff, dict(m.exponents)) for m in form.monomials])


def _has_negative_nonconstant(form: SignomialForm) -> bool:
    """True iff ``form`` has a monomial with negative coefficient and a nonzero
    exponent (a genuine negative posynomial term, not a shifted constant)."""
    return any(
        m.coeff < 0.0 and any(abs(e) > 1e-12 for e in m.exponents.values()) for m in form.monomials
    )


# ──────────────────────────────────────────────────────────────────────
# Numeric core (plain numpy; the certified envelope is re-expressed here in
# numpy for speed — it is the SAME formula as
# ``signed_signomial.signed_signomial_dc_envelope(overestimator="secant")``,
# validated equal in the regression test).
# ──────────────────────────────────────────────────────────────────────


def _pack(terms):
    sig = np.array([t[0] for t in terms], dtype=np.float64)
    log_c = np.array([t[1] for t in terms], dtype=np.float64)
    exps = np.array([np.asarray(t[2], dtype=np.float64) for t in terms], dtype=np.float64)
    return sig, log_c, exps


def _exact_convex_pack(pack):
    """Exact convex reformulation of a single-negative-monomial constraint row.

    A signomial inequality ``body(u) = Pplus(u) - c*exp(a.u) <= 0`` with exactly
    ONE negative monomial ``c*exp(a.u)`` (``c > 0``; ``a`` possibly all-zero for a
    negative *constant*) is EXACTLY convex-representable: dividing by the strictly
    positive ``c*exp(a.u)`` gives the equivalent posynomial constraint

        sum_k exp(log_c_k - log c + (b_k - a).u)  -  1  <= 0,

    whose feasible set equals ``{body <= 0}`` (the divisor is > 0 everywhere). The
    reformulated body is a posynomial minus the constant ``1`` — a *convex*
    function — so its per-node DC underestimator is itself (the single negative
    monomial is a constant, whose secant is exact), i.e. the node relaxation of
    this row becomes exact instead of the loose secant of ``exp(a.u)``. This is
    the Lundell–Westerlund single-sign power transform / catalog §-"single-sign
    row" exact treatment named in issue #741 Task 1 lever 2, and the prerequisite
    that lets the ``cvxnonsep_nsig*`` family (Task 2) certify.

    Returns the transformed ``(sig, log_c, exps)`` pack, or the input unchanged
    when the row has zero or ≥2 negative monomials (a genuine ``Pplus - Pminus``
    difference that still needs the DC secant envelope).
    """
    sig, log_c, exps = pack
    neg = sig < 0.0
    if int(np.sum(neg)) != 1:
        return pack  # 0 or ≥2 negative terms -> keep the DC secant treatment
    a = exps[neg][0]
    log_c_neg = log_c[neg][0]  # = log c
    pos = ~neg
    n_pos = int(np.sum(pos))
    # Transformed positive posynomial terms exp(log_c_k - log c + (b_k - a).u).
    new_sig = np.concatenate([np.ones(n_pos), [-1.0]])
    new_lc = np.concatenate([log_c[pos] - log_c_neg, [0.0]])  # last: the constant -1
    new_ex = np.concatenate([exps[pos] - a[None, :], np.zeros((1, exps.shape[1]))], axis=0)
    return new_sig, new_lc, new_ex


def _relaxation_packs(con_packs, *, exact):
    """Convex relaxation packs for the node bound: exact rows where possible.

    When ``exact`` (the #741 tightened path) each single-negative-monomial row is
    replaced by its exact convex reformulation (:func:`_exact_convex_pack`); all
    other rows are unchanged. When ``exact`` is False the original packs are
    returned verbatim, preserving the pre-#741 all-DC-secant reference exactly.
    The *true* (untransformed) packs are always kept separately for genuine
    feasibility verification of incumbents.
    """
    if not exact:
        return list(con_packs)
    return [_exact_convex_pack(p) for p in con_packs]


def _true_value(sig, log_c, exps, u):
    """Exact signomial value ``S(x)`` at ``x = exp(u)``."""
    return float(np.sum(sig * np.exp(log_c + exps @ u)))


def _cv_and_grad(sig, log_c, exps, u, u_lb, u_ub):
    """Convex underestimator ``cv(u)`` and its gradient on the box.

    ``cv = Pplus(u) - SEC[Pminus](u)`` with ``SEC`` the per-monomial affine
    secant (chord of ``exp`` over each monomial's affine-argument range on the
    box) — identical to
    :func:`discopt._relax.symbolic.signed_signomial._secant_overestimators`.
    Returns ``(cv_value, grad)`` with ``grad`` w.r.t. ``u``.
    """
    pos = sig > 0.0
    neg = ~pos
    # Pplus(u) and its gradient.
    m = np.exp(log_c + exps @ u)  # per-monomial exp value
    pplus = float(np.sum(m[pos]))
    grad_pplus = exps[pos].T @ m[pos] if np.any(pos) else np.zeros_like(u)
    # SEC[Pminus](u): sum of affine chords over negative monomials.
    sec = 0.0
    grad_sec = np.zeros_like(u)
    if np.any(neg):
        a_neg = exps[neg]
        lc_neg = log_c[neg]
        pos_part = np.where(a_neg >= 0.0, a_neg, 0.0)
        neg_part = np.where(a_neg < 0.0, a_neg, 0.0)
        lin_lo = pos_part @ u_lb + neg_part @ u_ub
        lin_hi = pos_part @ u_ub + neg_part @ u_lb
        xi_lo = lc_neg + lin_lo
        xi_hi = lc_neg + lin_hi
        xi = lc_neg + a_neg @ u
        e_lo = np.exp(xi_lo)
        e_hi = np.exp(xi_hi)
        width = xi_hi - xi_lo
        safe = np.where(width > 1e-15, width, 1.0)
        slope = np.where(width > 1e-15, (e_hi - e_lo) / safe, 0.0)
        chord = e_lo + slope * (xi - xi_lo)
        sec = float(np.sum(chord))
        grad_sec = a_neg.T @ slope
    cv = pplus - sec
    grad = grad_pplus - grad_sec
    return cv, grad


def _freeze_pack(pack, u_lb, u_ub):
    """Freeze a pack's DC underestimator on a FIXED box for fast evaluation.

    On a fixed ``[u_lb, u_ub]`` the secant part of ``cv = Pplus - SEC[Pminus]``
    is a fixed affine function of ``u``: each negative monomial's chord is
    ``e_lo + slope * (log_c + a . u - xi_lo)``, so the whole ``SEC`` collapses
    to ``sec_c + sec_w . u`` with box-only coefficients. Returns
    ``(lc_pos, a_pos, sec_c, sec_w)`` such that

        cv(u) = sum(exp(lc_pos + a_pos @ u)) - sec_c - sec_w . u

    — the SAME certified formula as :func:`_cv_and_grad`, just precomputed once
    per node instead of on every function evaluation inside the convex solves.
    """
    sig, log_c, exps = pack
    pos = sig > 0.0
    neg = ~pos
    lc_pos = log_c[pos]
    a_pos = exps[pos]
    sec_c = 0.0
    sec_w = np.zeros(u_lb.shape[0])
    if np.any(neg):
        a = exps[neg]
        lc = log_c[neg]
        pos_part = np.where(a >= 0.0, a, 0.0)
        neg_part = np.where(a < 0.0, a, 0.0)
        xi_lo = lc + pos_part @ u_lb + neg_part @ u_ub
        xi_hi = lc + pos_part @ u_ub + neg_part @ u_lb
        e_lo = np.exp(xi_lo)
        width = xi_hi - xi_lo
        safe = np.where(width > 1e-15, width, 1.0)
        slope = np.where(width > 1e-15, (np.exp(xi_hi) - e_lo) / safe, 0.0)
        sec_c = float(np.sum(e_lo + slope * (lc - xi_lo)))
        sec_w = a.T @ slope
    return lc_pos, a_pos, sec_c, sec_w


def _frozen_cached(frozen):
    """Value+gradient evaluator over a frozen pack with a 1-point memo.

    SLSQP evaluates objective/constraint values and jacobians through separate
    callbacks at the same point; the memo computes both once. Returns
    ``fg(u) -> (value, grad)``.
    """
    lc_pos, a_pos, sec_c, sec_w = frozen
    memo = {"key": None, "val": None, "grad": None}

    def fg(u):
        key = u.tobytes()
        if memo["key"] != key:
            m = np.exp(lc_pos + a_pos @ u)
            memo["key"] = key
            memo["val"] = float(np.sum(m)) - sec_c - float(sec_w @ u)
            memo["grad"] = a_pos.T @ m - sec_w
        return memo["val"], memo["grad"]

    return fg


class _Late(Exception):
    """The time limit ended a local solve; every bound is as valid at its start point."""


def _in_time(value, late):
    """``value``, a function of ``u``, that raises :class:`_Late` once ``late()``."""
    if late is None:
        return value

    def timed(u):
        if late():
            raise _Late
        return value(u)

    return timed


def _node_lower_bound(sig, log_c, exps, u_lb, u_ub):
    """Rigorous dual bound on ``min_box S`` plus an incumbent candidate.

    Minimise the convex ``cv`` over the box (L-BFGS-B); then take the supporting
    hyperplane of ``cv`` at the returned point and minimise *that* affine model
    over the box in closed form. The hyperplane underestimates the convex ``cv``
    for any point, so the result is a valid lower bound irrespective of the
    optimiser's accuracy. Returns ``(lb, u_star, true_value_at_u_star)``.
    """
    from scipy.optimize import minimize

    u0 = 0.5 * (u_lb + u_ub)

    def f(u):
        return _cv_and_grad(sig, log_c, exps, u, u_lb, u_ub)[0]

    def g(u):
        return _cv_and_grad(sig, log_c, exps, u, u_lb, u_ub)[1]

    res = minimize(
        f,
        u0,
        jac=g,
        method="L-BFGS-B",
        bounds=list(zip(u_lb, u_ub)),
        options=dict(maxiter=200, ftol=1e-13, gtol=1e-11),
    )
    u_star = np.clip(res.x, u_lb, u_ub)
    cv_val, grad = _cv_and_grad(sig, log_c, exps, u_star, u_lb, u_ub)
    # min over box of the affine support h(u) = cv_val + grad.(u - u_star)
    corner = np.minimum(grad * (u_lb - u_star), grad * (u_ub - u_star))
    lb = cv_val + float(np.sum(corner))
    true_val = _true_value(sig, log_c, exps, u_star)
    return lb, u_star, true_val


# ──────────────────────────────────────────────────────────────────────
# Constrained node bound (signomial inequality constraints)
# ──────────────────────────────────────────────────────────────────────


def _constrained_node_bound(
    obj_pack, con_packs, u_lb, u_ub, *, tighten=False, u_hint=None, u_start=None, late=None
):
    """Rigorous dual bound on ``min S(x)  s.t.  s_i(x) <= 0`` over the ``u``-box.

    Each constraint body ``s_i`` and the objective ``S`` are replaced by their
    certified convex DC underestimators ``cv_i(u) <= s_i(u)`` and
    ``f(u) = cv_obj(u) <= S(u)`` (identical secant envelope as the box-only
    core). The relaxed node

        min_u  f(u)   s.t.  cv_i(u) <= 0,  u in box

    is convex (``f`` convex, each ``cv_i`` convex); its feasible region *contains*
    the true feasible region, so its optimum is ``<=`` the true node optimum.

    A **rigorous** bound is obtained without trusting the convex solver via
    Lagrangian duality: for ANY multipliers ``lam_i >= 0``,

        L(u) = f(u) + sum_i lam_i cv_i(u)                         (convex in u)

    satisfies, at the true node optimiser ``u*`` (feasible, ``cv_i(u*) <=
    s_i(u*) <= 0``),  ``L(u*) <= f(u*) <= S(u*)``.  The supporting hyperplane of
    the convex ``L`` at the solver's point, minimised in closed form over the box
    (an affine function is minimised at a corner), therefore under-estimates
    ``L`` on the whole box and is a valid dual bound **for any ``lam >= 0``** — a
    poor ``lam`` only loosens it, never invalidates it. We take the ``lam >= 0``
    that best fits the KKT stationarity ``grad f + sum lam_i grad cv_i ~ 0`` via
    non-negative least squares (a proxy for the true multipliers; still sound
    whatever it returns).

    With ``tighten=True`` (the #741 node path) the certificate is strengthened,
    still without ever trusting a solver: (a) if the midpoint SLSQP solve fails,
    it is retried from ``u_hint`` (e.g. the incumbent's point — feasible for the
    relaxation whenever it lies in the box, since ``cv_i <= s_i <= 0`` there);
    (b) for each candidate point the bound is the MAX of the supporting-
    hyperplane corner bound and the rigorous interval min of the same Lagrangian
    ``L = cv_obj + lam . cv`` (:func:`_interval_min_weighted`) — both valid for
    any ``lam >= 0``, so their max is valid. ``tighten=False`` keeps the
    pre-#741 single-hyperplane bound (the differential-test reference; same
    certified formula, evaluated through the per-node frozen packs).

    Returns ``(lb, u_star)``.
    """
    from scipy.optimize import minimize, nnls

    f_obj = _frozen_cached(_freeze_pack(obj_pack, u_lb, u_ub))
    f_cons = [_frozen_cached(_freeze_pack(p, u_lb, u_ub)) for p in con_packs]
    scipy_cons = [
        {"type": "ineq", "fun": (lambda u, fg=fg: -fg(u)[0]), "jac": (lambda u, fg=fg: -fg(u)[1])}
        for fg in f_cons
    ]

    def solve_from(start):
        try:
            res = minimize(
                _in_time(lambda u: f_obj(u)[0], late),
                start,
                jac=lambda u: f_obj(u)[1],
                method="SLSQP",
                bounds=list(zip(u_lb, u_ub)),
                constraints=scipy_cons,
                options=dict(maxiter=80, ftol=1e-10),
            )
            return np.clip(res.x, u_lb, u_ub), bool(res.success)
        except _Late:
            return np.clip(start, u_lb, u_ub), False
        except Exception as exc:  # noqa: BLE001 - external SciPy solver; see below
            # #1520: kept as a sound fallback. SLSQP is external (Fortran) code with
            # no documented failure mode; it only picks the point ``certify`` builds
            # the supporting hyperplane at, and a hyperplane at ANY point of the box
            # is a valid (only looser) bound, so falling back to ``start`` is sound.
            warn_fallback_once(
                "signomial node bound: SLSQP local solve",
                exc,
                "the bound is certified at the start point instead (valid, possibly looser)",
            )
            return np.clip(start, u_lb, u_ub), False

    def certify(u_star):
        """Valid dual bound from the hyperplane corner (any ``lam >= 0``)."""
        f_val, g_obj = f_obj(u_star)
        if f_cons:
            evals = [fg(u_star) for fg in f_cons]
            Gc = np.array([g for _v, g in evals])  # (m, n) constraint jacs
            cvals = np.array([v for v, _g in evals])  # cv_i(u*)
            # lam >= 0 fitting grad f + Gc^T lam ~ 0  (KKT stationarity proxy).
            try:
                lam, _ = nnls(Gc.T, -g_obj)
            except Exception as exc:  # noqa: BLE001 - external SciPy solver; see below
                # #1520: kept as a sound fallback. NNLS is external code; the
                # corner bound is valid for ANY ``lam >= 0``, so ``lam = 0`` is
                # sound (only looser).
                warn_fallback_once(
                    "signomial node bound: NNLS multiplier fit",
                    exc,
                    "multipliers set to 0 (bound stays valid, possibly looser)",
                )
                lam = np.zeros(Gc.shape[0])
            L_val = f_val + float(lam @ cvals)
            L_grad = g_obj + Gc.T @ lam
        else:
            lam = np.zeros(0)
            L_val = f_val
            L_grad = g_obj
        corner = np.minimum(L_grad * (u_lb - u_star), L_grad * (u_ub - u_star))
        lb = L_val + float(np.sum(corner))
        if tighten:
            weighted = [(obj_pack, 1.0)] + [(p, float(w)) for p, w in zip(con_packs, lam)]
            lb = max(lb, _interval_min_weighted(weighted, u_lb, u_ub))
        return lb

    u0 = 0.5 * (u_lb + u_ub)
    if tighten and u_start is not None:
        # Warm start from the parent node's relaxation point (clipped into this
        # box): the child's active set is usually the parent's, so SLSQP
        # converges in far fewer iterations than from the midpoint. Start
        # choice never affects validity — only the certificate's tightness.
        u0 = np.clip(u_start, u_lb, u_ub)
    u_star, ok = solve_from(u0)
    lb = certify(u_star)
    if tighten and not ok and u_hint is not None and not (late is not None and late()):
        # A failed convex solve leaves an arbitrary point whose KKT fit (and so
        # the hyperplane) can be very loose; retry from the hint and keep the
        # better CERTIFIED bound (both are valid, so max is valid).
        u2, _ok2 = solve_from(np.clip(u_hint, u_lb, u_ub))
        lb2 = certify(u2)
        if lb2 > lb:
            lb, u_star = lb2, u2
    return lb, u_star


def _interval_min(sig, log_c, exps, u_lb, u_ub):
    """Rigorous interval lower bound on a signomial over the ``u``-box.

    Each monomial ``sigma * exp(log_c + a . u)`` is monotone in every ``u_j``
    (sign of ``a_j``), so its box extrema are attained at per-coordinate corners
    in closed form: positive terms contribute their box minimum, negative terms
    minus their box maximum. Pure interval arithmetic — no optimiser is trusted,
    so the result is a certified floor usable to (a) catch a failed convex solve
    in the Lagrangian corner bound and (b) prune a node whose constraint body is
    provably positive everywhere on the box.
    """
    pos_e = np.where(exps >= 0.0, exps, 0.0)
    neg_e = np.where(exps < 0.0, exps, 0.0)
    lin_lo = pos_e @ u_lb + neg_e @ u_ub  # min of a.u over the box
    lin_hi = pos_e @ u_ub + neg_e @ u_lb  # max of a.u over the box
    per_term = np.where(sig > 0.0, np.exp(log_c + lin_lo), -np.exp(log_c + lin_hi))
    return float(np.sum(per_term))


def _interval_min_weighted(weighted_packs, u_lb, u_ub):
    """Rigorous interval min over the box of ``L(u) = sum_i w_i * cv_i(u)``.

    ``weighted_packs`` is a list of ``(pack, w)`` with every ``w >= 0`` and
    ``cv_i`` the certified DC underestimator of pack ``i`` (positive exponential
    terms minus affine secant chords, exactly as :func:`_cv_and_grad`). Each
    positive term is minimised independently at its per-coordinate corner
    (closed form, monotone in each ``u_j``); the secant chords are affine, so
    they are accumulated into a single affine function and minimised exactly at
    its corner. The sum of independent minima under-estimates ``min_box L`` —
    pure interval arithmetic, no optimiser trusted. Complements the supporting-
    hyperplane corner bound: when the convex solve stalls at a poor point the
    hyperplane can be arbitrarily loose, while this floor cannot.
    """
    total = 0.0
    aff_c = 0.0
    aff_g = np.zeros_like(u_lb)
    for (sig, log_c, exps), w in weighted_packs:
        if w <= 0.0:
            continue
        pos = sig > 0.0
        neg = ~pos
        if np.any(pos):
            a = exps[pos]
            pos_e = np.where(a >= 0.0, a, 0.0)
            neg_e = np.where(a < 0.0, a, 0.0)
            lin_lo = pos_e @ u_lb + neg_e @ u_ub
            total += w * float(np.sum(np.exp(log_c[pos] + lin_lo)))
        if np.any(neg):
            a = exps[neg]
            lc = log_c[neg]
            pos_e = np.where(a >= 0.0, a, 0.0)
            neg_e = np.where(a < 0.0, a, 0.0)
            xi_lo = lc + pos_e @ u_lb + neg_e @ u_ub
            xi_hi = lc + pos_e @ u_ub + neg_e @ u_lb
            e_lo = np.exp(xi_lo)
            width = xi_hi - xi_lo
            safe = np.where(width > 1e-15, width, 1.0)
            slope = np.where(width > 1e-15, (np.exp(xi_hi) - e_lo) / safe, 0.0)
            # chord(u) = [e_lo + slope*(lc - xi_lo)] + slope * (a . u); the cv
            # carries -chord, weighted by w.
            aff_c -= w * float(np.sum(e_lo + slope * (lc - xi_lo)))
            aff_g -= w * (a.T @ slope)
    corner = np.minimum(aff_g * u_lb, aff_g * u_ub)
    return total + aff_c + float(np.sum(corner))


def _corner_lagrangian_bound(obj_val, obj_grad, con_vals, con_grads, u_lb, u_ub, u_star):
    """Shared rigorous-corner machinery: bound ``min_box L`` for a fitted ``lam >= 0``.

    Given a convex objective piece (value/gradient at ``u_star``) and convex
    constraint pieces ``c_j(u) <= 0`` (values/jacobians at ``u_star``), fit
    ``lam >= 0`` to KKT stationarity by non-negative least squares and return the
    box-corner minimum of the supporting hyperplane of ``L = obj + lam . c`` at
    ``u_star``. Valid for ANY ``lam >= 0`` (a poor fit only loosens the bound),
    exactly as in :func:`_constrained_node_bound`.
    """
    from scipy.optimize import nnls

    if len(con_grads):
        Gc = np.asarray(con_grads)
        try:
            lam, _ = nnls(Gc.T, -obj_grad)
        except Exception as exc:  # noqa: BLE001 - external SciPy solver; see below
            # #1520: kept as a sound fallback. NNLS is external code; the corner
            # bound is valid for ANY ``lam >= 0``, so ``lam = 0`` is sound.
            warn_fallback_once(
                "signomial corner bound: NNLS multiplier fit",
                exc,
                "multipliers set to 0 (bound stays valid, possibly looser)",
            )
            lam = np.zeros(Gc.shape[0])  # lam = 0 stays valid, only looser
        L_val = obj_val + float(lam @ np.asarray(con_vals))
        L_grad = obj_grad + Gc.T @ lam
    else:
        L_val = obj_val
        L_grad = obj_grad
    corner = np.minimum(L_grad * (u_lb - u_star), L_grad * (u_ub - u_star))
    return L_val + float(np.sum(corner))


def _cert_min_linear(w, con_specs, u_lb, u_ub, late=None):
    """Certified lower bound on ``min w . u`` over the convex relaxed set.

    ``con_specs`` is a list of ``(pack, rhs)`` rows meaning ``cv_pack(u) <= rhs``
    (``rhs = 0`` for a relaxed signomial constraint; ``rhs = UB`` for the
    incumbent objective cut ``cv_obj(u) <= UB``). Solves the convex program with
    SLSQP for a good linearisation point, then certifies via the Lagrangian
    supporting-hyperplane corner bound — sound irrespective of SLSQP's accuracy
    or failure. Used by :func:`_obbt_tighten` with ``w = +/- e_i``.
    """
    from scipy.optimize import minimize

    f_cons = [(_frozen_cached(_freeze_pack(p, u_lb, u_ub)), r) for p, r in con_specs]
    scipy_cons = [
        {
            "type": "ineq",
            "fun": (lambda u, fg=fg, r=r: r - fg(u)[0]),
            "jac": (lambda u, fg=fg: -fg(u)[1]),
        }
        for fg, r in f_cons
    ]
    u0 = 0.5 * (u_lb + u_ub)
    try:
        res = minimize(
            _in_time(lambda u: float(w @ u), late),
            u0,
            jac=lambda u: w,
            method="SLSQP",
            bounds=list(zip(u_lb, u_ub)),
            constraints=scipy_cons,
            options=dict(maxiter=15, ftol=1e-8),
        )
        u_star = np.clip(res.x, u_lb, u_ub)
    except _Late:
        u_star = u0
    except Exception as exc:  # noqa: BLE001 - external SciPy solver; see below
        # #1520: kept as a sound fallback. SLSQP is external code and only picks the
        # linearization point; a hyperplane at any point of the box stays valid.
        warn_fallback_once(
            "signomial linear certificate: SLSQP local solve",
            exc,
            "the bound is certified at the box midpoint instead (valid, possibly looser)",
        )
        u_star = u0  # hyperplane at any point stays valid, only looser
    con_vals = []
    con_grads = []
    for fg, rhs in f_cons:
        v, g = fg(u_star)
        con_vals.append(v - rhs)
        con_grads.append(g)
    return _corner_lagrangian_bound(
        float(w @ u_star), np.asarray(w, dtype=np.float64), con_vals, con_grads, u_lb, u_ub, u_star
    )


# Relative slack retained on every certified OBBT tightening (guards numerics —
# the certified value is backed off by this margin before it is applied).
_OBBT_MARGIN = 1e-9
# Stop iterating OBBT rounds once the best per-dimension width reduction of a
# round falls below this fraction.
_OBBT_MIN_SHRINK = 0.05


def _obbt_tighten(obj_pack, con_packs, u_lb, u_ub, incumbent, *, rounds, late=None):
    """Certified optimality/feasibility-based bound tightening of the ``u``-box.

    For each coordinate solves ``min +/- u_i`` over the node's convex DC
    relaxation intersected with the incumbent objective cut ``cv_obj(u) <=
    incumbent`` (valid: ``cv_obj <= S``, so every feasible point at least as
    good as the incumbent satisfies it), certifying each new bound with the
    Lagrangian corner mechanism of :func:`_cert_min_linear` — never trusting the
    convex solver. Because the DC secants tighten as the box shrinks, rounds are
    iterated (up to ``rounds``) while the box keeps contracting.

    Every certified bound is backed off by ``_OBBT_MARGIN`` before use, so the
    retained set — all truly feasible points with ``S <= incumbent`` — is a
    superset of what a tolerance-free tightening would keep. Returns the
    tightened ``(u_lb, u_ub)``, or ``None`` when some coordinate's certified
    range is empty: a rigorous proof that the node holds no feasible point with
    objective ``<= incumbent`` (no feasible point at all when the incumbent is
    infinite), so the node may be pruned. Once ``late()``, the box as tightened so far.
    """
    lb = u_lb.copy()
    ub = u_ub.copy()
    n = lb.shape[0]
    for _ in range(max(rounds, 0)):
        best_shrink = 0.0
        for i in range(n):
            if late is not None and late():
                return lb, ub
            width0 = ub[i] - lb[i]
            if width0 < 1e-6:
                continue
            con_specs = [(p, 0.0) for p in con_packs]
            if math.isfinite(incumbent):
                cut = incumbent + _OBBT_MARGIN * max(1.0, abs(incumbent))
                con_specs.append((obj_pack, cut))
            for sign in (1.0, -1.0):
                w = np.zeros(n)
                w[i] = sign
                cert = _cert_min_linear(w, con_specs, lb, ub, late)
                if sign > 0:
                    cand = cert - _OBBT_MARGIN * max(1.0, abs(cert))
                    if cand > lb[i]:
                        lb[i] = cand
                    if lb[i] > ub[i]:
                        break  # crossed: decided below, and no box to solve over
                else:
                    cand = -cert + _OBBT_MARGIN * max(1.0, abs(cert))
                    if cand < ub[i]:
                        ub[i] = cand
            if lb[i] > ub[i]:
                if lb[i] - ub[i] > 1e-9:
                    return None  # certified empty: prune the node
                # Sub-tolerance crossing: keep the full crossed sliver (the
                # certified retained set lies inside it) rather than collapsing
                # to a point — a strict superset, so nothing can be cut.
                lb[i], ub[i] = ub[i], lb[i]
            if width0 > 0.0:
                best_shrink = max(best_shrink, (width0 - (ub[i] - lb[i])) / width0)
        if best_shrink < _OBBT_MIN_SHRINK:
            break
    return lb, ub


def _branch_scores(packs, u, u_lb, u_ub):
    """Per-dimension attribution of the DC secant gap at ``u`` (branching guide).

    For every negative monomial in every pack, the node relaxation's only error
    is the secant-vs-exp gap ``chord(xi) - exp(xi)`` on that monomial's affine
    argument ``xi = log_c + a . u``. Each gap is attributed to the coordinates
    by their share ``|a_j| * width_j`` of the argument's box range — branching
    the top-scoring coordinate shrinks the gaps that actually loosen the bound
    (widest-dimension branching wastes splits on dimensions the relaxation is
    already exact in). A pure efficiency heuristic: any branching choice keeps
    every node bound valid.
    """
    n = u.shape[0]
    scores = np.zeros(n)
    width = u_ub - u_lb
    for sig, log_c, exps in packs:
        neg = sig < 0.0
        if not np.any(neg):
            continue
        a = exps[neg]
        lc = log_c[neg]
        pos_part = np.where(a >= 0.0, a, 0.0)
        neg_part = np.where(a < 0.0, a, 0.0)
        xi_lo = lc + pos_part @ u_lb + neg_part @ u_ub
        xi_hi = lc + pos_part @ u_ub + neg_part @ u_lb
        xi = lc + a @ u
        w = xi_hi - xi_lo
        safe = np.where(w > 1e-15, w, 1.0)
        slope = np.where(w > 1e-15, (np.exp(xi_hi) - np.exp(xi_lo)) / safe, 0.0)
        chord = np.exp(xi_lo) + slope * (xi - xi_lo)
        gap = np.maximum(chord - np.exp(xi), 0.0)
        contrib = np.abs(a) * width[None, :]
        denom = contrib.sum(axis=1)
        denom = np.where(denom > 0.0, denom, 1.0)
        scores += (gap / denom) @ contrib
    return scores


def _feasibility_start(con_packs, u_lb, u_ub, u0):
    """Phase-1 restoration: drive the true constraint violation to ~0.

    Minimises ``sum_i max(s_i(u), 0)^2`` (smooth where it matters) over the box
    with L-BFGS-B and returns the resulting point — a good *starting* point for
    the exact local solve in :func:`_true_feasible_value`. Purely heuristic:
    feasibility of any incumbent is still independently verified there, so this
    can only help incumbent recovery, never soundness.
    """
    from scipy.optimize import minimize

    def fg(u):
        tot = 0.0
        grad = np.zeros_like(u)
        for s, lc, ex in con_packs:
            m = s * np.exp(lc + ex @ u)
            v = float(np.sum(m))
            if v > 0.0:
                tot += v * v
                grad += 2.0 * v * (ex.T @ m)
        return tot, grad

    try:
        res = minimize(
            fg,
            u0,
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(u_lb, u_ub)),
            options=dict(maxiter=200),
        )
        return np.clip(res.x, u_lb, u_ub)
    except Exception:
        return u0


def _declared_point(model, struct, u) -> dict[str, np.ndarray]:
    """``x = exp(u)`` per declared variable, in its declared shape.

    An integer variable is reported as the exact integer (``u`` pins it to
    ``log(integer)``). A variable in neither the objective nor a row takes its
    lower bound.
    """
    x_flat = np.array([box[3] for box in _offset_layout(model).values()], dtype=np.float64)
    integer = {struct.offsets[j] for j in struct.integer_coords}
    for k, off in enumerate(struct.offsets):
        xv = math.exp(float(u[k]))
        x_flat[off] = float(round(xv)) if off in integer else xv
    point = {}
    offset = 0
    for v in model._variables:
        point[v.name] = x_flat[offset : offset + v.size].reshape(v.shape)
        offset += v.size
    return point


def _true_feasible_value(obj_pack, con_packs, u_lb, u_ub, u_init, accept=None, late=None):
    """Find a genuinely feasible incumbent by a local solve of the TRUE problem.

    Runs a local NLP solve (SLSQP) of the *exact* (non-relaxed) signomial program
    in the log domain from ``u_init`` and returns ``(S(x), u)`` **only if the
    returned point satisfies every true constraint** ``s_i(x) <= tol`` — any
    genuinely feasible point is a valid upper bound regardless of whether the
    local solve is globally optimal. Returns ``(inf, None)`` when no feasible
    point is recovered, so a non-convex/infeasible node never fabricates an
    incumbent.

    ``accept(u)`` is the caller's own feasibility check, applied on top of the
    ``1e-6`` test on the rows: that test is absolute, so a row whose terms are all
    small (``1/(x*y) <= 1e-4``) passes it at a point well outside the feasible set.
    A point refused there is polished once with every row divided by its largest
    term, where the local solver's absolute stopping test means the same on each.
    Once ``late()`` there is no point to find.
    """
    from scipy.optimize import minimize

    sig_o, lc_o, ex_o = obj_pack

    def make_true_fg(sig, lc, ex, flip):
        """Memoised (value, grad) of the exact signomial (or its negation)."""
        memo = {"key": None, "val": None, "grad": None}
        sgn = -1.0 if flip else 1.0

        def fg(u):
            key = u.tobytes()
            if memo["key"] != key:
                m = sig * np.exp(lc + ex @ u)
                memo["key"] = key
                memo["val"] = sgn * float(np.sum(m))
                memo["grad"] = sgn * (ex.T @ m)
            return memo["val"], memo["grad"]

        return fg

    obj_fg = make_true_fg(sig_o, lc_o, ex_o, flip=False)

    def f(u):
        return obj_fg(u)[0]

    def gf(u):
        return obj_fg(u)[1]

    # true constraint feasibility: -s_i(u) >= 0
    con_fgs = [make_true_fg(*p, flip=True) for p in con_packs]
    scipy_cons = [
        {"type": "ineq", "fun": (lambda u, fg=fg: fg(u)[0]), "jac": (lambda u, fg=fg: fg(u)[1])}
        for fg in con_fgs
    ]

    def scaled_cons(u):
        out = []
        for (_, lc, ex), fg in zip(con_packs, con_fgs):
            w = float(np.exp(-np.max(lc + ex @ u)))
            out.append(
                {
                    "type": "ineq",
                    "fun": lambda u, fg=fg, w=w: w * fg(u)[0],
                    "jac": lambda u, fg=fg, w=w: w * fg(u)[1],
                }
            )
        return out

    def attempt(start, cons=scipy_cons, polish=True):
        try:
            res = minimize(
                _in_time(f, late),
                start,
                jac=gf,
                method="SLSQP",
                bounds=list(zip(u_lb, u_ub)),
                constraints=cons,
                options=dict(maxiter=120, ftol=1e-11),
            )
        except Exception:
            return math.inf, None
        u = np.clip(res.x, u_lb, u_ub)
        # Verify TRUE feasibility (never trust the local solver's own report).
        for pack in con_packs:
            if _true_value(*pack, u) > 1e-6:
                return math.inf, None
        if accept is not None and not accept(u):
            return attempt(u, scaled_cons(u), polish=False) if polish else (math.inf, None)
        return f(u), u

    val, u = attempt(u_init)
    if u is None and not (late is not None and late()):
        # Retry from a phase-1 restoration point: on small-feasible-region
        # instances the direct local solve routinely stalls infeasible. The
        # returned incumbent is still independently feasibility-verified above.
        val, u = attempt(_feasibility_start(con_packs, u_lb, u_ub, u_init))
    return val, u


# ──────────────────────────────────────────────────────────────────────
# Integer signomial MINLPs (issue #741 Task 2): integer branching wrapping
# the continuous node relaxation. The relaxation itself relaxes integers to
# the continuous log-box, so every node bound is a valid lower bound on the
# integer optimum (the integer-feasible region is a subset of the box); these
# helpers add the integer bound rounding, branch selection, and integer-
# feasible incumbent recovery that make a closed tree certify that optimum.
# ──────────────────────────────────────────────────────────────────────

# Tolerance for treating exp(u_j) as an integer, and outward slack when
# rounding an integer coordinate's box to its enclosed integers (rounding
# OUTWARD — keeping more — is the soundness-safe direction: never drop a
# feasible integer to a float artefact).
_INT_TOL = 1e-6


def _int_range(alb_j, aub_j):
    """Enclosed integer range ``[lo, hi]`` of the log-box ``[alb_j, aub_j]``.

    Returns integer ``lo = ceil(exp(alb_j))``, ``hi = floor(exp(aub_j))`` with a
    small outward slack so a value that is an integer up to ``_INT_TOL`` is kept.
    ``lo > hi`` signals the coordinate encloses no integer (an infeasible node).
    """
    lo = math.ceil(math.exp(alb_j) - _INT_TOL)
    hi = math.floor(math.exp(aub_j) + _INT_TOL)
    return lo, hi


def _integer_round_box(alb, aub, integer_coords):
    """Tighten each integer coordinate's log-box to its enclosed integers.

    A valid tightening: any integer-feasible point has ``x_j`` integer in
    ``[ceil(exp(alb_j)), floor(exp(aub_j))]``, so shrinking the box to
    ``[log lo, log hi]`` cuts no integer-feasible point. Returns the tightened
    ``(alb, aub)``, or ``None`` when some integer coordinate encloses no integer
    (a certified integer-infeasible node -> prune).
    """
    nlb = alb.copy()
    nub = aub.copy()
    for j in integer_coords:
        lo, hi = _int_range(alb[j], aub[j])
        if lo > hi:
            return None
        nlb[j] = math.log(lo)
        nub[j] = math.log(hi)
    return nlb, nub


def _integer_branch_coord(u_star, alb, aub, integer_coords):
    """Pick the most-fractional integer coordinate to branch on, or ``None``.

    A coordinate is a branch candidate only if its enclosed integer range still
    holds ≥2 integers (so branching splits it) and ``exp(u*_j)`` is fractional
    beyond ``_INT_TOL``. Returns ``(j, floor_j)`` — branch into ``x_j <= floor``
    and ``x_j >= floor+1`` — or ``None`` when every integer coordinate already
    sits at an integer (the relaxation point is integer-feasible in its integers).
    """
    best_j = -1
    best_frac = _INT_TOL
    best_floor = 0
    for j in integer_coords:
        lo, hi = _int_range(alb[j], aub[j])
        if lo >= hi:
            continue  # pinned to a single integer; nothing to branch
        xj = math.exp(float(u_star[j]))
        xj = min(max(xj, lo), hi)
        fl = math.floor(xj)
        frac = xj - fl
        frac = min(frac, 1.0 - frac)  # distance to the nearest integer
        if frac > best_frac:
            best_frac = frac
            best_j = j
            best_floor = fl
    if best_j < 0:
        return None
    return best_j, best_floor


def _integer_split_coord(alb, aub, integer_coords):
    """Pick a non-singleton integer coordinate to domain-split, or ``None``.

    The cleanup branch for when the relaxation point is integral in every
    integer coordinate yet some integer domain still spans ≥2 values (so the
    node is not a true leaf): split the widest such domain at its integer
    midpoint into ``x_j <= mid`` and ``x_j >= mid+1``. Returns ``(j, mid)`` with
    ``mid`` in ``[lo, hi-1]`` (both children non-empty), or ``None`` when every
    integer coordinate is pinned to a single integer.
    """
    best_j = -1
    best_span = 0
    best_mid = 0
    for j in integer_coords:
        lo, hi = _int_range(alb[j], aub[j])
        if lo >= hi:
            continue
        span = hi - lo
        if span > best_span:
            best_span = span
            best_j = j
            best_mid = (lo + hi) // 2  # in [lo, hi-1] since lo < hi
    if best_j < 0:
        return None
    return best_j, best_mid


def _integer_incumbent(
    obj_pack, con_packs, alb, aub, integer_coords, u_hint, accept=None, late=None
):
    """Recover a genuinely integer-feasible incumbent by fixing + local solve.

    Each integer coordinate is fixed to an enclosed integer (the one nearest the
    relaxation point ``u_hint``), then the TRUE continuous problem is solved over
    the remaining continuous coordinates via :func:`_true_feasible_value`, which
    independently verifies every true constraint. The returned point therefore
    has each integer variable at an exact integer AND satisfies every original
    constraint — a valid integer-feasible upper bound. Returns ``(inf, None)``
    when no integer sits in some coordinate's range or the fixed continuous solve
    finds no feasible point.
    """
    falb = alb.copy()
    faub = aub.copy()
    for j in integer_coords:
        lo, hi = _int_range(alb[j], aub[j])
        if lo > hi:
            return math.inf, None
        xj = math.exp(float(u_hint[j])) if u_hint is not None else 0.5 * (lo + hi)
        val = int(round(xj))
        val = min(max(val, lo), hi)
        falb[j] = faub[j] = math.log(val)
    start = np.clip(u_hint, falb, faub) if u_hint is not None else 0.5 * (falb + faub)
    return _true_feasible_value(obj_pack, con_packs, falb, faub, start, accept, late)


# OBBT effort: the root box is tightened to a fixpoint (secants tighten as the
# box shrinks, so rounds compound); descendant nodes get one refresh round.
_OBBT_ROOT_ROUNDS = 8
_OBBT_NODE_ROUNDS = 1
# Adaptive per-node OBBT (measured on the #741 probes — always-on triples the
# node cost for nothing on tight-box instances like ex3_1_2, while wide-box
# instances like ex7_2_3 need it): a node re-runs OBBT when its parent's round
# usefully shrank, when the incumbent improved (stronger objective cut), or
# when the box's max width fell below this fraction of the width at the last
# OBBT run (the secants have materially changed, so a retry can pay again).
_OBBT_RERUN_WIDTH_FRACTION = 0.5


def solve_signomial_global(
    model: Model,
    *,
    time_limit: Optional[float] = None,
    gap_tolerance: float = 1e-6,
    max_nodes: int = 100000,
    obbt: bool = True,
) -> Optional[SolveResult]:
    """Certified global solve of a signomial program (box or box+cons), or ``None``.

    Returns ``None`` (sound abstention) if ``model`` is not in the class
    recognised by :func:`classify_signomial_global`, leaving the default solve
    path untouched. Otherwise runs spatial branch-and-bound in the ``u = log x``
    domain: box-only nodes use the certified DC-envelope bound; nodes with
    signomial inequality constraints relax each body by its convex DC
    underestimator ``cv_i(u) <= 0`` (a valid *outer* approximation) and take a
    rigorous Lagrangian node bound, recovering incumbents by a true-problem local
    solve (only genuinely feasible points are accepted). Returns a
    :class:`SolveResult`; ``gap_certified=True`` only when the tree closes within
    ``gap_tolerance`` with a finite incumbent — never on a resource limit.

    ``obbt=True`` (default; issue #741) additionally tightens every constrained
    node by certified log-domain OBBT with the incumbent objective cut
    (:func:`_obbt_tighten`), floors each node bound by the rigorous interval
    bound of the objective, and inherits the parent's bound (a child box is a
    subset of its parent's, so the parent bound remains valid — bounds become
    monotone down the tree). All three devices are certified tightenings of the
    same valid relaxation: no feasible point at least as good as the incumbent
    is ever cut. ``obbt=False`` preserves the pre-#741 constrained node
    relaxation exactly (the differential-test reference). Box-only programs are
    untouched by the flag either way.
    """
    t0 = time.perf_counter()
    struct = classify_signomial_global(model)
    if struct is None:
        return None

    def late() -> bool:
        return time_limit is not None and time.perf_counter() - t0 > time_limit

    sig, log_c, exps = _pack(struct.terms)
    obj_pack = (sig, log_c, exps)
    u_lb0, u_ub0 = struct.u_lb, struct.u_ub

    # Box-only continuous (no constraints, no integers) keeps the original
    # certified path exactly. Signomial constraints switch on the DC-outer-
    # approximation node bound; integer variables (Task 2) additionally switch on
    # integer branching + rounding + integer-feasible incumbent recovery. Both
    # wrap the same continuous node relaxation, so the constrained/integer path
    # is taken whenever either is present.
    constrained = bool(struct.constraint_terms)
    integer_coords = list(struct.integer_coords)
    has_int = bool(integer_coords)
    constrained_path = constrained or has_int
    con_packs = [_pack(t) for t in struct.constraint_terms] if constrained else []
    # Node-bound relaxation packs: single-negative-monomial rows treated EXACTLY
    # (the convex power transform) under the #741 tightened path; the untransformed
    # ``con_packs`` are kept for genuine feasibility verification of incumbents.
    relax_packs = _relaxation_packs(con_packs, exact=obbt)

    incumbent = math.inf
    inc_u: Optional[np.ndarray] = None

    def register(u_star, true_val):
        nonlocal incumbent, inc_u
        if math.isfinite(true_val) and true_val < incumbent:
            incumbent = true_val
            inc_u = u_star

    verifier: list = []  # the declared rows' evaluator, built on first use

    def declared_ok(u):
        """The check the solve's result is held to, on the model as declared."""
        from discopt._tape_nlp_evaluator import make_evaluator
        from discopt.validation.feasibility import verify_point

        if not verifier:
            verifier.append(make_evaluator(model))
        x = np.concatenate([a.ravel() for a in _declared_point(model, struct, u).values()])
        return verify_point(model, x, evaluator=verifier[0]).ok

    def try_incumbent(alb, aub, u_hint):
        """Recover a genuinely feasible incumbent over ``[alb, aub]``.

        Integer programs fix each integer variable to an enclosed integer and
        solve the continuous remainder (:func:`_integer_incumbent`), so the point
        is integer-feasible; continuous programs solve the true problem directly
        (:func:`_true_feasible_value`). Both independently verify every true
        constraint, so a returned incumbent is always genuinely feasible.
        """
        if has_int:
            return _integer_incumbent(
                obj_pack, con_packs, alb, aub, integer_coords, u_hint, declared_ok, late
            )
        return _true_feasible_value(obj_pack, con_packs, alb, aub, u_hint, declared_ok, late)

    def eval_node(alb, aub):
        """Box-only *continuous* rigorous node bound (:func:`_node_lower_bound`),
        unchanged; the incumbent is ``S`` at the node point, always feasible.
        Only used when there are no constraints AND no integer variables."""
        lb, u_star, true_val = _node_lower_bound(sig, log_c, exps, alb, aub)
        register(u_star, true_val)
        return lb

    def eval_constrained(alb, aub, parent_lb, do_obbt=True, u_start=None):
        """Constrained/integer node: certified bound + (optional) tightening.

        Returns ``(lb, alb, aub, u_star, shrank)`` with the box possibly
        OBBT-tightened and (for integer programs) rounded to its enclosed
        integers (``u_star`` the relaxation's solve point, kept for gap-guided
        branching; ``shrank`` whether OBBT usefully contracted the box), or
        ``(lb, None, None, None, False)`` when the node is certified prunable —
        relaxed-infeasible (``lb = inf``), integer-empty (``lb = inf``: no
        integer in some coordinate's range), or emptied by the incumbent
        objective cut (``lb`` = the cut value ``>= incumbent``). The node
        relaxation relaxes integers to the continuous log-box, so ``lb`` is a
        valid lower bound on the integer optimum. With ``obbt=False`` the
        continuous relaxation is the pre-#741 DC path (integer machinery still
        applies — it is entirely new to Task 2).
        """
        shrank = False
        if obbt:
            # Cheap certified infeasibility check on the TRUE constraint bodies
            # (pure interval arithmetic: provably positive on the whole box).
            for pack in con_packs:
                if _interval_min(*pack, alb, aub) > 1e-9:
                    return math.inf, None, None, None, False
            if do_obbt:
                rounds = _OBBT_ROOT_ROUNDS if parent_lb is None else _OBBT_NODE_ROUNDS
                tightened = _obbt_tighten(
                    obj_pack, relax_packs, alb, aub, incumbent, rounds=rounds, late=late
                )
                if tightened is None:
                    if math.isfinite(incumbent):
                        cut = incumbent + _OBBT_MARGIN * max(1.0, abs(incumbent))
                        return cut, None, None, None, False
                    return math.inf, None, None, None, False
                old_width = aub - alb
                alb, aub = tightened
                shrank = bool(np.any((aub - alb) < 0.99 * old_width))
        if has_int:
            # Round the (possibly OBBT-tightened) box to its enclosed integers —
            # a valid tightening that cuts no integer-feasible point; an empty
            # range certifies the node integer-infeasible.
            rounded = _integer_round_box(alb, aub, integer_coords)
            if rounded is None:
                return math.inf, None, None, None, False
            alb, aub = rounded
        hint = inc_u if (obbt and inc_u is not None) else None
        lb, u_star = _constrained_node_bound(
            obj_pack, relax_packs, alb, aub, tighten=obbt, u_hint=hint, u_start=u_start, late=late
        )
        if obbt:
            # Certified floor + monotone inheritance (child box ⊆ parent box, so
            # the parent bound stays valid): both guard against a failed convex
            # solve producing an arbitrarily loose Lagrangian corner bound.
            lb = max(lb, _interval_min(sig, log_c, exps, alb, aub))
            if parent_lb is not None:
                lb = max(lb, parent_lb)
        val, u_feas = try_incumbent(alb, aub, u_star)
        if u_feas is not None:
            register(u_feas, val)
        return lb, alb, aub, u_star, shrank

    counter = itertools.count()
    nodes = 0
    min_fathomed_init = math.inf

    if constrained_path:
        # Root multistart to seed a feasible incumbent (a good bound is what lets
        # the gap close; a valid dual bound holds regardless of finding one).
        rng = np.random.default_rng(0)
        for _ in range(8):
            if late():
                break
            start = u_lb0 + rng.random(u_lb0.shape[0]) * (u_ub0 - u_lb0)
            val, u_feas = try_incumbent(u_lb0, u_ub0, start)
            if u_feas is not None:
                register(u_feas, val)
        root_lb, rlb, rub, rstar, rshrank = eval_constrained(u_lb0, u_ub0, None)
        if rlb is None:
            # Root certified prunable: empty tree, the root's certified bound
            # (the objective cut, or +inf if truly infeasible) is the frontier.
            heap = []
            min_fathomed_init = root_lb
        else:
            state = (rshrank, float(np.max(rub - rlb)), incumbent)
            heap = [(root_lb, next(counter), rlb, rub, rstar, state)]
    else:
        root_lb = eval_node(u_lb0, u_ub0)
        state = (False, math.inf, incumbent)
        heap = [(root_lb, next(counter), u_lb0.copy(), u_ub0.copy(), None, state)]
    status = "optimal"
    # Rigorous global dual bound = minimum lower bound over the current B&B
    # *frontier* (leaves). A leaf is either still OPEN (in ``heap``) or has been
    # fathomed by bound (its ``lb`` proven >= incumbent - gap tolerance). We track
    # the smallest fathomed-leaf bound in ``min_fathomed``; combined with the open
    # heap minimum it is the valid global bound. (Reporting the last *popped*
    # node's bound instead understates it — sound but never certifying.)
    min_fathomed = min_fathomed_init
    limit_open_lb = math.inf  # bound of a node popped under a limit, not yet branched

    def gap_ok(lb: float) -> bool:
        # With no incumbent yet (constrained node found no feasible point) the gap
        # is undefined — never fathom, or an infinite incumbent would collapse the
        # whole tree. Box-only always has a finite root incumbent, so this guard is
        # a no-op there (behaviour unchanged).
        if not math.isfinite(incumbent):
            return False
        return incumbent - lb <= gap_tolerance * max(1.0, abs(incumbent)) + gap_tolerance

    while heap:
        lb, _, alb, aub, ustar, pstate = heapq.heappop(heap)
        pshrank, pobbt_w, pinc = pstate
        if gap_ok(lb):
            # Heap is a min-heap: this is the smallest open bound and it already
            # closes the gap, so every remaining node does too. All become
            # fathomed leaves; the frontier min is this bound.
            min_fathomed = min(min_fathomed, lb)
            heap.clear()
            break
        if late():
            status = "time_limit"
            limit_open_lb = lb  # this node stays an (unbranched) open leaf
            break
        if nodes >= max_nodes:
            status = "node_limit"
            limit_open_lb = lb
            break
        nodes += 1
        width = aub - alb

        # Branch: integer variables first (split the most-fractional integer
        # coordinate at its floor/ceil, excluding the fractional gap from both
        # children — valid, no integer lives there), else spatial branching on a
        # continuous coordinate. ``splits`` is a list of (take_upper, cut) pairs.
        int_branch = (
            _integer_branch_coord(ustar, alb, aub, integer_coords)
            if (has_int and ustar is not None)
            else None
        )
        if int_branch is not None:
            # Priority 1: a fractional integer at the relaxation point.
            j, fl = int_branch
            # low child: x_j <= fl -> u_j <= log(fl); high child: x_j >= fl+1.
            splits = [(False, math.log(fl)), (True, math.log(fl + 1))]
        else:
            # Priority 2: spatial branching on a continuous coordinate. Integer
            # coordinates are never split spatially (they only integer-branch),
            # so exclude them from the continuous candidates.
            branchable = width >= _MIN_LOG_WIDTH
            if has_int:
                branchable = branchable.copy()
                branchable[integer_coords] = False
            if branchable.any():
                j = int(np.argmax(np.where(branchable, width, -1.0)))
                if constrained_path and obbt and ustar is not None:
                    # Gap-guided: split the branchable coordinate carrying the
                    # largest DC secant-gap attribution at the relaxation point.
                    scores = _branch_scores([obj_pack] + relax_packs, ustar, alb, aub)
                    if float(np.max(np.where(branchable, scores, -1.0))) > 1e-12:
                        j = int(np.argmax(np.where(branchable, scores, -1.0)))
                mid = 0.5 * (alb[j] + aub[j])
                if constrained_path and obbt and ustar is not None:
                    mid = float(np.clip(ustar[j], alb[j] + 0.2 * width[j], aub[j] - 0.2 * width[j]))
                splits = [(False, mid), (True, mid)]
            else:
                # Priority 3: no continuous coordinate left, but the relaxation
                # point is integral in every integer coordinate while some
                # integer domain still spans ≥2 values — domain-split it (else
                # the wide-box relaxation bound would fathom as a false leaf).
                split = _integer_split_coord(alb, aub, integer_coords) if has_int else None
                if split is None:
                    # True point-leaf: every integer pinned, no continuous coord.
                    min_fathomed = min(min_fathomed, lb)
                    continue
                j, mid_int = split
                splits = [(False, math.log(mid_int)), (True, math.log(mid_int + 1))]

        for take_upper, cut in splits:
            clb = alb.copy()
            cub = aub.copy()
            if take_upper:
                clb[j] = cut
            else:
                cub[j] = cut
            if constrained_path:
                # Adaptive OBBT: re-run when the parent's round usefully shrank,
                # when the incumbent improved since the parent was evaluated (a
                # stronger objective cut), or when the box has contracted enough
                # since OBBT last ran that the secants materially changed.
                # Skipping never affects soundness, only cost.
                inc_improved = incumbent < pinc - 1e-9 * max(1.0, abs(incumbent))
                narrowed = float(np.max(cub - clb)) <= _OBBT_RERUN_WIDTH_FRACTION * pobbt_w
                do_obbt = pshrank or inc_improved or narrowed
                nlb, clb, cub, cstar, cshrank = eval_constrained(
                    clb, cub, lb, do_obbt=do_obbt, u_start=ustar
                )
                if clb is None:
                    # Certified pruned child: a fathomed leaf whose bound is the
                    # objective cut (finite) or +inf (relaxed-infeasible; drops
                    # out of the frontier minimum).
                    min_fathomed = min(min_fathomed, nlb)
                    continue
                cobbt_w = float(np.max(cub - clb)) if do_obbt else pobbt_w
                cstate = (cshrank, cobbt_w, incumbent)
            else:
                nlb = eval_node(clb, cub)
                cstar = None
                cstate = (False, math.inf, incumbent)
            if gap_ok(nlb):
                min_fathomed = min(min_fathomed, nlb)  # fathomed leaf
            else:
                heapq.heappush(heap, (nlb, next(counter), clb, cub, cstar, cstate))

    # Global dual bound = minimum over the frontier: open heap leaves, the
    # smallest fathomed leaf, and any limit-interrupted open node.
    open_min = min((h[0] for h in heap), default=math.inf)
    global_lb = min(open_min, min_fathomed, limit_open_lb)
    if not math.isfinite(global_lb):
        global_lb = root_lb

    wall = time.perf_counter() - t0
    finite = math.isfinite(incumbent)
    if finite:
        # Structural certificate invariant ``bound <= incumbent``. Unreachable
        # when every certified device is exact; pure numerical armour against a
        # frontier emptied at the objective-cut value (cut = incumbent + margin).
        global_lb = min(global_lb, incumbent)
    infeasible_certified = bool(
        constrained_path
        and not finite
        and status == "optimal"
        and not heap
        and not math.isfinite(min_fathomed)
        and not math.isfinite(limit_open_lb)
    )
    if infeasible_certified:
        # Every leaf was certified relaxed-infeasible (interval / OBBT proof,
        # never a trusted solver) and no feasible point exists: a rigorous
        # infeasibility certificate (no resource limit was hit).
        return SolveResult(
            status="infeasible",
            objective=None,
            bound=None,
            gap=None,
            x=None,
            node_count=nodes,
            wall_time=wall,
            convex_fast_path=False,
            gap_certified=True,
            _model=model,
        )
    gap = None
    if finite:
        gap = (incumbent - global_lb) / max(1.0, abs(incumbent))
    # Certified-optimal iff no resource limit was hit and the closed-tree gap is
    # within the SAME tolerance used to fathom nodes (using a stricter check than
    # the prune rule would leave a fully-explored tree reporting "feasible"). A
    # limit interruption never certifies.
    certified = bool(finite and status == "optimal" and gap_ok(global_lb))
    if not certified and finite and status == "optimal":
        # Loop ended without a limit but the gap is not within tolerance
        # (numerical corner case): report feasible, not certified — never
        # over-claim optimality.
        status = "feasible"

    x_values = None if inc_u is None else _declared_point(model, struct, inc_u)

    return SolveResult(
        status=status,
        objective=incumbent if finite else None,
        bound=global_lb if finite else None,
        gap=gap if certified else (gap if finite else None),
        x=x_values,
        node_count=nodes,
        wall_time=wall,
        convex_fast_path=False,
        gap_certified=certified,
        _model=model,
    )


__all__ = [
    "SignomialGlobalStructure",
    "classify_signomial_global",
    "solve_signomial_global",
]
