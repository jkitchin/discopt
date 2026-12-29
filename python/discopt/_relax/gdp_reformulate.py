"""GDP (Generalized Disjunctive Programming) reformulation pass.

Converts indicator constraints, disjunctive constraints, and SOS constraints
into standard MINLP constraints via big-M reformulation.

Disjunctions additionally support ``"hull"``, ``"mbigm"``, ``"auto"`` and the
exact *continuous* ``"simplex"`` lowering of #1182 (Theorem 1 of
arXiv:2601.03906v1, implemented in :mod:`discopt._relax.simplex_lowering`).
``"simplex"`` emits no selector binary at all; see that module for why it is
opt-in and which disjunct rows only it can lower.

The reformulation is applied as a preprocessing step before the model is
passed to the NLP evaluator and solver. If no GDP constraints exist, the
original model is returned unchanged (zero overhead).
"""

from __future__ import annotations

import contextvars
import dataclasses
import functools
import math
import warnings
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple, Optional, Union, cast

import numpy as np

from discopt._flat_index import resolve_element
from discopt._relax._numeric import FLOAT_EPS, ROUNDOFF_OPS, is_effectively_finite
from discopt._relax.function_domains import CLOSED_DOMAINS
from discopt._relax.model_utils import is_scalar_constant, variable_range
from discopt.modeling.core import (
    _BLOCK_ROWS,
    _SELECT_ONE_ROWS,
    GDP_AUX_PREFIX,
    BinaryOp,
    BooleanVar,
    Constant,
    Constraint,
    CustomCall,
    DisjunctionSemantics,
    Expression,
    FunctionCall,
    IndexExpression,
    LogicalAnd,
    LogicalAtLeast,
    LogicalAtMost,
    LogicalEquivalent,
    LogicalExactly,
    LogicalExpression,
    LogicalImplies,
    LogicalNot,
    LogicalOr,
    MatMulExpression,
    Model,
    SelectorActivation,
    SelectorCardinality,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
    _DisjunctiveConstraint,
    _IndicatorConstraint,
    _LogicalConstraint,
    _require_semantics_supported,
    _semantics_supported_by,
    _SOSConstraint,
    _wrap,
    carry_builder_objective,
    carry_validation_guards,
)
from discopt.mpec import carry_complementarities

from .scalarize import has_array_operation, scalar_elements, static_shape, written_out

_DEFAULT_BIG_M = 1e4

# A bound at or above this magnitude is treated as the "unbounded" sentinel, not a
# real finite bound: discopt's unbounded sentinel is 9.999e19 and the NLP path warns
# above ~1e15, so any |bound| >= this is meaningless as a big-M. Using such a value
# as M makes the disjunction link ``operand <= M * b`` satisfiable with the selector
# ``b`` far below the integrality tolerance, silently defeating the disjunction (a
# false optimal). Both big-M paths refuse rather than emit a vacuous M. This is
# orthogonal to the GDP-1/#413 "M too small cuts feasible points" guard.
_BIGM_SENTINEL = 1e15


# What the rows emitted below actually mean. Every reformulation in this module
# emits *one-way* activation (``y_k = 1 => disjunct k holds``) under
# ``sum_k y_k == 1`` — the same pair ``Model.add_disjunction`` emits, so both
# share one declaration and one predicate rather than each spelling out its own
# gate. A semantics is served iff its (activation, cardinality) is what these
# rows encode, so a future member carrying the same pair is supported for free
# and a member carrying a different pair is refused without touching this code.
_SUPPORTED_SEMANTICS: frozenset[tuple[SelectorActivation, SelectorCardinality]] = _SELECT_ONE_ROWS


#: #1775 G1.4: big-M (and its nested form) also encodes OR -- the same one-way
#: activation under ``sum_k y_k >= 1`` (``>= parent`` when nested). Hull, mbigm
#: and the simplex-free paths keep ``_SUPPORTED_SEMANTICS``: Pyomo's hull and
#: mbigm refuse OR too, and a hull's aggregation assumes exactly one selector.
#: One declaration with ``core._BLOCK_ROWS``: block emission and big-M serve the
#: same pairs, so the two gates cannot drift apart.
_BIG_M_SEMANTICS: frozenset[tuple[SelectorActivation, SelectorCardinality]] = _BLOCK_ROWS


def _is_or(dc: _DisjunctiveConstraint) -> bool:
    """True when ``dc`` declares at-least-one (OR) cardinality."""
    return dc.semantics.cardinality is SelectorCardinality.AT_LEAST_ONE


def _semantics_is_supported(semantics: DisjunctionSemantics) -> bool:
    """True when the rows this module emits encode *semantics* exactly."""
    return _semantics_supported_by(semantics, _SUPPORTED_SEMANTICS)


def _require_supported_semantics(
    dc: _DisjunctiveConstraint,
    supported: frozenset[tuple[SelectorActivation, SelectorCardinality]] = _SUPPORTED_SEMANTICS,
) -> None:
    """Refuse any disjunction whose declared semantics these rows do not encode.

    Emitting one-way/exactly-one rows for a disjunction declared ``OR`` or
    ``EXACTLY_ONE_TRUE`` would silently hand back a different feasible set than
    the model declares — a truth-semantics model would be solved as select-one
    and certified. Refuse loudly instead (issue #1124). ``supported`` is what the
    calling lowering emits (big-M passes :data:`_BIG_M_SEMANTICS`).
    """
    semantics = getattr(dc, "semantics", DisjunctionSemantics.SELECT_ONE)
    _require_semantics_supported(semantics, supported, f"disjunction {dc.name or '<anon>'!r}")


#: Every ``method`` :func:`reformulate_gdp` implements. Anything else is refused:
#: the dispatch below routes an unrecognised name to big-M, so before this check a
#: typo (or a not-yet-implemented native name such as ``"gloa"``) solved as big-M
#: and reported ``optimal`` with no warning.
GDP_REFORMULATION_METHODS: frozenset[str] = frozenset(
    {"big-m", "hull", "mbigm", "auto", "simplex", "binary_multiplication"}
)


def _require_reformulation_method(method: object, what: str) -> None:
    if method not in GDP_REFORMULATION_METHODS:
        allowed = ", ".join(sorted(repr(m) for m in GDP_REFORMULATION_METHODS))
        raise ValueError(f"Unknown {what} {method!r}. Choose one of: {allowed}.")


def reformulate_gdp(
    model: Model,
    method: str = "big-m",
    *,
    respect_disjunction_methods: bool = True,
    fbbt_deadline: Optional[float] = None,
) -> Model:
    """Replace GDP constraints with standard MINLP constraints.

    Parameters
    ----------
    model : Model
        Input model potentially containing indicator, disjunctive, or SOS
        constraints.
    method : str, default "big-m"
        Reformulation method for disjunctive constraints:
        ``"big-m"`` (default), ``"hull"`` (convex hull),
        ``"mbigm"`` (multiple big-M with LP-based tightening),
        ``"auto"`` to dispatch per-disjunction via the F1 advisor in
        :mod:`discopt._relax.gdp_advisor` (each disjunction independently
        gets the structurally-best of the three), or ``"simplex"`` for the exact
        continuous CNF lowering of #1182
        (:mod:`discopt._relax.simplex_lowering`), which introduces continuous
        weights in ``[0, 1]`` instead of selector binaries. ``"simplex"`` is
        measurably slower than big-M/hull on the corpora benchmarked in #1182
        and exists for the disjunct rows neither of them can lower at all
        (unbounded interval enclosure *and* non-finite at the origin); it is
        never selected by ``"auto"``.
        ``"binary_multiplication"`` (#1775 G2.5; Pyomo's
        ``gdp.binary_multiplication``) writes each disjunct row ``body (sense) 0``
        as ``body * y (sense) 0`` on its selector: exact, with no big-M and so no
        bound on the body needed, but nonconvex (the spatial B&B handles the
        products). It also lowers indicator rows, the ``add_disjunction`` blocks
        and nested disjunctions; ``"auto"`` never selects it.
        Indicator and SOS constraints otherwise use big-M regardless.
    fbbt_deadline : float, optional
        Absolute ``time.perf_counter()`` deadline for the root FBBT that caps an
        SOS member with no declared bound (#1921, #1929). A solve passes its own;
        ``None`` (a standalone call) leaves it uncapped.
    respect_disjunction_methods : bool, default True
        Whether a disjunction-local ``method`` override should take precedence
        over the solver-wide ``method``. Set to ``False`` for solver frontends
        that need a specific GDP lowering, such as AMP's MILP relaxations.

    Returns
    -------
    Model
        A new model with GDP constraints replaced by equivalent standard
        constraints. If no GDP constraints exist, returns the original
        model unchanged.
    """
    kw = dict(respect_disjunction_methods=respect_disjunction_methods, fbbt_deadline=fbbt_deadline)
    # #2665: decide "nothing to lower" before any warning buffering. Entering
    # ``warnings.catch_warnings`` bumps CPython's filter version, which clears every
    # ``__warningregistry__`` and ``warnings.onceregistry`` at the next warning, so a
    # solve warning would repeat at every solve even under a "once" filter. Every
    # solve calls this (the convex kernel's spec build), almost always on a model
    # with no GDP rows.
    _require_reformulation_method(method, "GDP reformulation method")
    if not _has_gdp_constraints(model):
        return model
    if not _hull_lift_nonconvex_enabled() or not _may_homogenize_convex(
        model, method, respect_disjunction_methods
    ):
        # Only the optional lift (DISCOPT_HULL_LIFT_NONCONVEX) can raise a
        # _HullLiftNestedConflict, the one outcome that discards a pass, and it takes
        # nonlinear rows under the hull only; otherwise there is nothing to hold back,
        # so the lowering warns directly.
        return _reformulate_gdp_passes(model, method, **kw)
    lifted: set[str] = set()
    token = _LIFTED_RATIO.set(lifted)
    try:
        attempt = _buffered_pass(lambda: _reformulate_gdp_passes(model, method, **kw))
    finally:
        _LIFTED_RATIO.reset(token)
    if not isinstance(attempt, _HullLiftNestedConflict):
        return attempt
    # #2614 review: a nested child's lifted row (DISCOPT_HULL_LIFT_NONCONVEX, an
    # optional form) reads a selector a sibling of its parent also reads, so the
    # parent cannot keep it. Lower again with the lift declined in nested children:
    # their rows get the eps-perspective, which the parent re-hulls as before.
    nested_token = _LIFT_IN_NESTED.set(False)
    try:
        return _reformulate_gdp_passes(model, method, **kw)
    finally:
        _LIFT_IN_NESTED.reset(nested_token)


#: #2614: the process-wide lowering counters a discarded pass must not count.
def _hull_stats_dicts() -> tuple[dict[str, int], ...]:
    return (_HULL_CONVEX_STATS, _HULL_LIFT_STATS, _HULL_EXACT_STATS)


def _buffered_pass(run: Callable[[], Model]) -> Union[Model, "_HullLiftNestedConflict"]:
    """Run one lowering with its warnings held back and its counters snapshotted.

    The lowering's warnings are re-emitted and its counts kept when it returns a
    model; on a :class:`_HullLiftNestedConflict` both are discarded (the caller lowers
    again) and the conflict is returned. Any other exception propagates after its
    warnings are re-emitted, so a refusal still reads as before.
    """
    snap = [dict(d) for d in _hull_stats_dicts()]
    with warnings.catch_warnings(record=True) as held:
        warnings.simplefilter("always")
        try:
            out: Union[Model, _HullLiftNestedConflict] = run()
        except _HullLiftNestedConflict as exc:
            out = exc
        except BaseException:
            caught = list(held)
            held.clear()
            _reemit(caught)
            raise
    caught = list(held)
    if isinstance(out, _HullLiftNestedConflict):
        for d, before in zip(_hull_stats_dicts(), snap):
            d.clear()
            d.update(before)
        return out
    _reemit(caught)
    return out


#: #2665: per-file registries for re-emitted warnings. ``warn_explicit`` without a
#: ``registry`` de-duplicates nothing, so a "default" filter would repeat a held GDP
#: warning on every lowering; this gives each originating file one registry, as
#: ``warnings.warn`` does with the caller's ``__warningregistry__``.
_REEMIT_REGISTRIES: dict[str, dict] = {}


def _reemit(caught: list) -> None:
    for w in caught:
        registry = _REEMIT_REGISTRIES.setdefault(w.filename, {})
        warnings.warn_explicit(
            w.message, w.category, w.filename, w.lineno, registry=registry, source=w.source
        )


def _has_gdp_constraints(model: Model) -> bool:
    """Does ``model`` carry an indicator, disjunctive, SOS or logical constraint?"""
    return any(
        isinstance(
            c,
            (_IndicatorConstraint, _DisjunctiveConstraint, _SOSConstraint, _LogicalConstraint),
        )
        for c in model._constraints
    )


def _may_homogenize_convex(model: Model, method: str, respect_methods: bool) -> bool:
    """Can a lowering of ``model`` hull a nonlinear row at all? Only then can a convex
    polynomial row get the eps-perspective, which makes :func:`_reformulate_gdp_passes`
    lower a second time, or a nonconvex one the lift, whose nested conflict makes
    :func:`reformulate_gdp` do so.

    Conservative: ``True`` unless no disjunction can be lowered by the hull (neither
    ``method`` nor any per-disjunction override is ``"hull"`` or ``"auto"``) or no GDP
    row is nonlinear (a linear row never gets a perspective). Saying ``True`` only
    costs the warning buffering (#2665); saying ``False`` wrongly would skip the
    homogenized pass, so anything not recognised counts as possible.
    """
    methods = {method}
    nonlinear = False

    def visit(items: Any) -> None:
        nonlocal nonlinear
        for c in items:
            if isinstance(c, _DisjunctiveConstraint):
                if respect_methods and c.method is not None:
                    methods.add(c.method)
                for d in c.disjuncts:
                    visit(d)
            elif isinstance(c, _IndicatorConstraint):
                visit([c.constraint])
            elif isinstance(c, Constraint):
                if not nonlinear and not _is_linear(c.body):
                    nonlinear = True
            elif isinstance(c, (_SOSConstraint, _LogicalConstraint)):
                continue
            else:
                nonlinear = True  # unrecognised: assume it may need the second pass

    # Only rows inside a disjunction or an indicator get a perspective.
    visit(
        [
            c
            for c in model._constraints
            if isinstance(c, (_DisjunctiveConstraint, _IndicatorConstraint))
        ]
    )
    return nonlinear and bool(methods & {"hull", "auto"})


def _reformulate_gdp_passes(model: Model, method: str, **kw: Any) -> Model:
    """One or two lowering passes (#2614): the second, with convex polynomial rows
    homogenized, replaces the first when that one is not certified convex. The first
    pass's warnings and counters are kept only if it is the one returned."""
    seen: list[int] = [0]

    def first() -> Model:
        token = _CONVEX_EPS_ROWS.set(seen)
        try:
            return _reformulate_gdp_body(model, method, **kw)
        finally:
            _CONVEX_EPS_ROWS.reset(token)

    if not _hull_homogenize_convex_enabled() or not _may_homogenize_convex(
        model, method, kw.get("respect_disjunction_methods", True)
    ):
        # #2665: no second pass is possible, so nothing to hold back; entering
        # ``warnings.catch_warnings`` here would reset the warning registries.
        return first()
    snap = [dict(d) for d in _hull_stats_dicts()]
    with warnings.catch_warnings(record=True) as held:
        warnings.simplefilter("always")
        out = first()
    caught = list(held)
    # #2614: a convex polynomial row kept the eps-perspective (its convex hull, for
    # the convex route); if the lowering cannot take that route anyway, lower again
    # with such rows homogenized (``DISCOPT_HULL_HOMOGENIZE_CONVEX``).
    if not seen[0]:
        _reemit(caught)
        return out
    if _lowered_convex(out):
        _reemit(caught)
        _HULL_CONVEX_STATS["kept_convex"] += 1
        return out
    # The first pass is discarded: its warnings and counts with it. (Both passes
    # share ``fbbt_deadline``, the caller's absolute wall budget for the lowering.)
    for d, before in zip(_hull_stats_dicts(), snap):
        d.clear()
        d.update(before)
    _HULL_CONVEX_STATS["homogenize"] += 1
    token2 = _HOMOGENIZE_CONVEX.set(True)
    try:
        return _reformulate_gdp_body(model, method, **kw)
    finally:
        _HOMOGENIZE_CONVEX.reset(token2)


def _reformulate_gdp_body(
    model: Model,
    method: str = "big-m",
    *,
    respect_disjunction_methods: bool = True,
    fbbt_deadline: Optional[float] = None,
) -> Model:
    """The body of :func:`reformulate_gdp` (#2614 split it out so the wrapper can
    decide, once per call, whether convex polynomial hull rows are homogenized)."""
    _require_reformulation_method(method, "GDP reformulation method")
    if not _has_gdp_constraints(model):
        return model

    new_model = Model(model.name)
    # Copy variables (share the same Variable objects so expressions still work)
    new_model._variables = list(model._variables)
    new_model._parameters = list(model._parameters)
    new_model._rebuild_name_index()  # keep the name cache in sync (M7)
    new_model._objective = model._objective
    # #1798: fast-API rows live only in the source's builder; the loop below walks
    # ``_constraints`` and would drop them. (The fast-API objective is re-issued at
    # the end, once every auxiliary column exists.)
    new_model._constraints.extend(model._builder_linear_constraints())

    # Track auxiliary binaries added by the reformulation
    _aux_counter = [0]

    # Names already live in the model being built. Generated auxiliaries are
    # allocated against this set so a selector can never reuse a name that
    # already exists — the counter alone does not guarantee that, since the
    # pass may run over a model that already carries auxiliaries (a second
    # lowering, an imported model). ``Model._check_name`` keeps *user* names
    # out of the reserved prefix; this keeps generated names unique among
    # themselves.
    _taken: set[str] = {v.name for v in new_model._variables}

    def _add_aux_binary(prefix: str, shape=()) -> Variable:
        name = f"{GDP_AUX_PREFIX}{prefix}_{_aux_counter[0]}"
        _aux_counter[0] += 1
        while name in _taken or name in new_model._names:
            name = f"{GDP_AUX_PREFIX}{prefix}_{_aux_counter[0]}"
            _aux_counter[0] += 1
        _taken.add(name)
        var = Variable(
            name,
            VarType.BINARY,
            shape if isinstance(shape, tuple) else (shape,),
            0.0,
            1.0,
            new_model,
        )
        new_model._register_generated_variable(var)  # #1799
        return var

    def _add_aux_continuous(prefix: str, lb: float, ub: float) -> Variable:
        name = f"{GDP_AUX_PREFIX}{prefix}_{_aux_counter[0]}"
        _aux_counter[0] += 1
        while name in _taken or name in new_model._names:
            name = f"{GDP_AUX_PREFIX}{prefix}_{_aux_counter[0]}"
            _aux_counter[0] += 1
        _taken.add(name)
        var = Variable(name, VarType.CONTINUOUS, (), lb, ub, new_model)
        new_model._register_generated_variable(var)  # #1799
        return var

    # A row big-M cannot bound because its body is undefined where its disjunct
    # is off gets its restricted operands split out (_ArgumentDisaggregator).
    _disagg = _ArgumentDisaggregator(model, _add_aux_continuous)

    # #1921: an SOS member with an infinite declared bound has no declared big-M.
    # Bounds FBBT implies from the model's unconditional rows hold at every
    # feasible point, so they are a valid cap; computed once, on first need.
    _implied_cache: list = []

    def _sos_implied_bounds(v) -> tuple[float, float]:
        if not _implied_cache:
            _implied_cache.append(_unconditional_fbbt_bounds(model, deadline=fbbt_deadline))
        return _member_bounds(v, model, _implied_cache[0])

    _weight_counter = [0]

    def _add_simplex_weight(size: int) -> Variable:
        """Allocate one Theorem-1 weight vector: continuous, in ``[0, 1]``.

        Continuous **on purpose**: these are existential witnesses, not
        selectors, so a fractional value at a feasible point is not a failed
        Boolean integrality (#1182 requirement 1).
        """
        from discopt._relax.simplex_lowering import SIMPLEX_WEIGHT_PREFIX

        name = f"{SIMPLEX_WEIGHT_PREFIX}{_weight_counter[0]}"
        _weight_counter[0] += 1
        while name in _taken or name in new_model._names:
            name = f"{SIMPLEX_WEIGHT_PREFIX}{_weight_counter[0]}"
            _weight_counter[0] += 1
        _taken.add(name)
        var = Variable(name, VarType.CONTINUOUS, (size,), 0.0, 1.0, new_model)
        new_model._register_generated_variable(var)  # #1799
        return var

    # #1615 C-10a: under ``gdp_method="hull"`` the Disjunct blocks of
    # ``Model.add_disjunction`` (indicator rows tagged with their disjunction) are
    # lowered by hull, with the user's indicators as the selectors -- the model
    # already carries their ``exactly(1)`` row. ``_hull_groups`` maps a group key
    # to its rebuilt ``_DisjunctiveConstraint`` and selectors; empty when no group
    # qualifies. Blocks and disjunctions nested in a hulled group are hulled inside
    # it (#1775 G2.1) and named in ``_hull_plan``'s absorbed sets.
    _hull_plan = (
        _collect_indicator_hull_groups(model)
        if method == "hull"
        else _HullPlan({}, {}, set(), set())
    )
    _hull_groups = _hull_plan.groups

    def _hulled_inside(c) -> bool:
        if isinstance(c, _IndicatorConstraint):
            return c.disjunction is not None and c.disjunction[0] in _hull_plan.absorbed_keys
        return id(c) in _hull_plan.absorbed_ids

    # Every other indicator row -- a plain ``Model.if_then``, any block under
    # ``"simplex"`` -- is lowered by big-M (or multiple big-M). Say so rather than
    # let a caller believe ``gdp_method`` reached it.
    if method in ("hull", "simplex"):
        _n_ind = sum(
            1
            for c in model._constraints
            if not _hulled_inside(c)
            and (
                (
                    isinstance(c, _IndicatorConstraint)
                    and (c.disjunction is None or c.disjunction[0] not in _hull_groups)
                )
                or (isinstance(c, _DisjunctiveConstraint) and c.parent_indicator is not None)
            )
        )
        if _n_ind:
            _which = (
                "Model.if_then rows, add_disjunction blocks the hull cannot take "
                "(an empty disjunct, a shared indicator, an OR block, which may "
                "select several disjuncts, or a block nested in one of those), and "
                "OR disjunctions nested in a Disjunct"
                if method == "hull"
                else "Model.if_then, and the Disjunct blocks of Model.add_disjunction"
            )
            warnings.warn(
                f"gdp_method={method!r} does not apply to the {_n_ind} indicator "
                f"constraint(s) in this model ({_which}): they are reformulated by "
                f"big-M. Model.either_or disjunctions take the {method!r} "
                "reformulation"
                + (", as do complete add_disjunction blocks." if method == "hull" else "."),
                UserWarning,
                stacklevel=2,
            )

    # In auto mode, ask the F1 advisor for a per-disjunction
    # recommendation up front; if any disjunction (or indicator) is
    # routed to mbigm we still need the LP relaxation precomputed.
    auto_advice: dict[int, str] = {}
    if method == "auto":
        from discopt._relax.gdp_advisor import recommend_methods

        for adv in recommend_methods(model):
            auto_advice[adv.disjunction_index] = adv.recommendation

    # Precompute LP relaxation for MBM (or auto mode that may pick mbigm).
    lp_data = None
    if method == "mbigm" or "mbigm" in auto_advice.values():
        lp_data = _precompute_lp_relaxation(model)

    # #1775 G2.4 (flag DISCOPT_GDP_BOUND_PRETRANSFORM, default ON): under big-M and
    # mbigm, the univariate rows of each complete top-level block group without
    # nesting become the bound rows of gdp.bound_pretransformation, on the block's
    # own indicators; the replaced indicator rows are skipped below. (either_or
    # disjunctions are handled inside _reformulate_disjunction.)
    _pt_on = method in ("big-m", "mbigm") and _bound_pretransform_enabled()
    # (group key, disjunct k, id(constraint)): a row is skipped only as a member
    # of the block it was pretransformed in. The same Constraint object may also
    # sit in an if_then or another block (#1794 B1), and that row must stay.
    _pt_dropped: set[tuple[str, int, int]] = set()
    if _pt_on:
        from discopt.gdp.bound_pretransform import pretransform_disjunction

        for key, (dc, sels) in _collect_indicator_hull_groups(model).groups.items():
            if getattr(dc, "big_m", None) is not None or any(
                isinstance(it, _DisjunctiveConstraint) for d in dc.disjuncts for it in d
            ):
                continue  # nesting is out of scope; user big-Ms (G2.6) are the user's
            drop = pretransform_disjunction(dc.disjuncts, sels, new_model, new_model._constraints)
            _pt_dropped.update((key, k, i) for k, ids in enumerate(drop) for i in ids)

    # #1775 G2.6: user big-M values (``either_or(..., big_m=...)``), validated
    # against the *declared* model. Used by the big-M lowering only.
    _user_ctx: list = []

    def _user_ms(
        dc: _DisjunctiveConstraint, nested: bool
    ) -> Optional[dict[tuple[int, int, int], float]]:
        from discopt.gdp.user_big_m import _Context, _has_big_m, record_use, resolve_user_big_ms

        if not _has_big_m(dc):
            return None
        record_use(dc)  # before validating: a refusal still means the M was read
        if not _user_ctx:
            _user_ctx.append(_Context(model))
        verdicts = resolve_user_big_ms(dc, model, nested=nested, ctx=_user_ctx[0])
        weak = [v.reason for v in verdicts.values() if not v.certified]
        if weak:
            warnings.warn(
                f"{len(weak)} user big_m value(s) could not be certified and are used as "
                f"given; Model.solve withholds the certificate of the result (#1775 "
                f"G2.6). First: {weak[0]}",
                UserWarning,
                stacklevel=3,
            )
        return {key: v.M for key, v in verdicts.items()}

    def _warn_user_m_ignored(dc: _DisjunctiveConstraint, chosen: str) -> None:
        from discopt.gdp.user_big_m import _has_big_m

        if _has_big_m(dc):
            warnings.warn(
                f"big_m on disjunction {dc.name or '<anon>'!r} is ignored: it is "
                f"lowered by {chosen!r}, and only gdp_method='big-m' reads a user M.",
                UserWarning,
                stacklevel=3,
            )

    _hull_emitted: set[str] = set()
    # #2143: for each top-level ``either_or`` (keyed by its index in
    # ``model._constraints``), the names of the selector binaries its lowering used,
    # one per disjunct in disjunct order; ``None`` when they cannot be told apart
    # from other generated binaries. Metadata only: published as
    # ``_gdp_disjunct_selectors`` on the lowered model, read by the root LOA
    # proposer to place a configuration found on the source GDP.
    _selector_names: dict[int, Optional[list[str]]] = {}
    for ci, c in enumerate(model._constraints):
        if _hulled_inside(c):
            continue  # lowered inside its parent's hull (#1775 G2.1)
        if (
            isinstance(c, _IndicatorConstraint)
            and c.disjunction is not None
            and c.disjunction[0] in _hull_groups
        ):
            key = c.disjunction[0]
            if key not in _hull_emitted:
                _hull_emitted.add(key)
                dc, sels = _hull_groups[key]
                new_vars, new_cons = _reformulate_disjunction_hull(
                    dc,
                    new_model,
                    _add_aux_binary,
                    selectors=sels,
                    child_selectors=_hull_plan.child_selectors,
                    arg_split=_disagg,
                )
                new_model._constraints.extend(new_cons)
        elif isinstance(c, _IndicatorConstraint):
            if (
                c.disjunction is not None
                and (c.disjunction[0], c.disjunction[1], id(c.constraint)) in _pt_dropped
            ):
                continue  # replaced by a bound row (#1775 G2.4)
            new_cons = _reformulate_indicator(
                c,
                new_model,
                lp_data=lp_data,
                multiply=method == "binary_multiplication",
                disagg=_disagg,
            )
            new_model._constraints.extend(new_cons)
        elif isinstance(c, _DisjunctiveConstraint) and c.parent_indicator is not None:
            # #1775 G1.2: nested in a Disjunct block. The nested big-M lowering ties
            # its selectors to the block's indicator (they sum to it), whatever the
            # method, unless the hull took it in with its parent (#1775 G2.1, skipped
            # above): the simplex lowering has no selectors, and a hull of the child
            # alone would assume its parent selected. Counted in the warning above
            # for those two methods.
            _bm = method == "binary_multiplication"
            new_vars, new_cons = _reformulate_disjunction_nested(
                c,
                new_model,
                _add_aux_binary,
                parent_selector=c.parent_indicator,
                multiply=_bm,
                user_ms=None if _bm else _user_ms(c, nested=True),
                disagg=_disagg,
            )
            if _bm:
                _warn_user_m_ignored(c, method)
            new_model._constraints.extend(new_cons)
        elif isinstance(c, _DisjunctiveConstraint) and _needs_pair_row(
            c, new_model, lp_data if auto_advice.get(ci, method) == "mbigm" else None
        ):
            new_model._constraints.append(_pair_row(c))
        elif isinstance(c, _DisjunctiveConstraint):
            # A per-disjunction ``method`` override (set e.g. by Model.if_else)
            # takes precedence over the solver-wide method / auto advice.
            override = getattr(c, "method", None) if respect_disjunction_methods else None
            if override is not None:
                _require_reformulation_method(
                    override, f"method on disjunction {c.name or '<anon>'!r}"
                )
                chosen = override
            else:
                chosen = auto_advice.get(ci, method) if method == "auto" else method
            # #1775 G1.1: indicators the user read are the selectors. ``None`` (never
            # read) is each lowering's default, so it generates its own exactly as
            # before.
            own_sels = list(c._indicator_vars) if c._indicator_vars is not None else None
            if chosen != "big-m":
                _warn_user_m_ignored(c, chosen)
            _made: list[Variable] = []

            def _add_selector(prefix: str, shape=(), _made=_made) -> Variable:
                var = _add_aux_binary(prefix, shape)
                _made.append(var)
                return var

            if chosen == "simplex":
                if own_sels is not None:
                    raise ValueError(
                        f"gdp_method='simplex' cannot lower disjunction "
                        f"{c.name or '<anon>'!r}: its indicators were read (to be "
                        "referenced in logic, fixed or priced), and the simplex "
                        "lowering has no selector binaries to bind them to. Use "
                        + ("'big-m'." if _is_or(c) else "'big-m', 'mbigm' or 'hull'.")
                    )
                new_vars, new_cons = _reformulate_disjunction_simplex(
                    c, new_model, _add_simplex_weight, ci
                )
            elif chosen == "hull":
                new_vars, new_cons = _reformulate_disjunction_hull(
                    c, new_model, _add_selector, selectors=own_sels, arg_split=_disagg
                )
            else:
                # big-m and mbigm both go through _reformulate_disjunction;
                # the difference is only whether lp_data is supplied.
                if chosen == "mbigm":
                    # #1775 G1.4: OR is a big-M feature only; mbigm refuses it,
                    # as Pyomo's gdp.mbigm does.
                    _require_supported_semantics(c)
                disj_lp = lp_data if chosen == "mbigm" else None
                new_vars, new_cons = _reformulate_disjunction(
                    c,
                    new_model,
                    _add_selector,
                    lp_data=disj_lp,
                    selectors=own_sels,
                    pretransform=_pt_on and chosen in ("big-m", "mbigm"),
                    multiply=chosen == "binary_multiplication",
                    user_ms=_user_ms(c, nested=False) if chosen == "big-m" else None,
                    disagg=_disagg,
                )
            if chosen != "simplex":
                _used = own_sels if own_sels is not None else _made
                _selector_names[ci] = (
                    [v.name for v in _used]
                    if len(_used) == len(c.disjuncts) and all(int(v.size) == 1 for v in _used)
                    else None
                )
            new_model._constraints.extend(new_cons)
        elif isinstance(c, _SOSConstraint):
            new_cons = _reformulate_sos(
                c, new_model, _add_aux_binary, implied_bounds=_sos_implied_bounds
            )
            new_model._constraints.extend(new_cons)
        elif isinstance(c, _LogicalConstraint):
            new_cons = _logical_to_linear(c, new_model, _add_aux_binary)
            new_model._constraints.extend(new_cons)
        else:
            # Regular Constraint -- keep as-is
            new_model._constraints.append(c)

    # A hulled block none of whose disjuncts has a row of its own (each holds only
    # nesting) tags no row, so the loop above never reached it: lower it here, or
    # the nested disjunctions it took in would be dropped (#1790 shapes, G2.1).
    for key, (dc, sels) in _hull_groups.items():
        if key not in _hull_emitted:
            _hull_emitted.add(key)
            new_vars, new_cons = _reformulate_disjunction_hull(
                dc,
                new_model,
                _add_aux_binary,
                selectors=sels,
                child_selectors=_hull_plan.child_selectors,
                arg_split=_disagg,
            )
            new_model._constraints.extend(new_cons)

    # Complementarity provenance (#1147). The rows above materialize a declared
    # ``0 <= f _|_ g >= 0`` into a selector binary and big-M/hull rows; the
    # *relation* — its source operands, its bounds, its scale — lives only on
    # ``_complementarities`` and was dropped here, leaving the pair name baked
    # into generated identifiers as the sole surviving trace. Forward it.
    carry_complementarities(model, new_model, pass_name="gdp lowering")
    carry_validation_guards(model, new_model)  # #1498
    if lp_data is not None or _user_ctx or _disagg.used:
        # These read the model's other rows too (an LP over them tightens or checks
        # the big-M), so a Parameter anywhere in the rows can make them stale.
        _pin_parameters(new_model, _row_bodies(model._constraints))
    carry_builder_objective(model, new_model)  # #1798; after the last new column
    new_model._gdp_disjunct_selectors = _selector_names  # type: ignore[attr-defined]

    return new_model


class _HullPlan(NamedTuple):
    """What :func:`_collect_indicator_hull_groups` hands the GDP pass.

    ``groups`` maps the key of each top-level ``add_disjunction`` block the hull
    lowers to its rebuilt disjunction and selectors. ``child_selectors`` maps
    ``id`` of a block nested inside one of them to its indicators, whose select row
    (``sum == parent``) the model already carries. ``absorbed_keys`` /
    ``absorbed_ids`` name the nested blocks and the nested ``Model.disjunction``
    objects lowered *inside* a group, so the pass skips them where they stand.
    """

    groups: dict[str, tuple[_DisjunctiveConstraint, list[Variable]]]
    child_selectors: dict[int, list[Variable]]
    absorbed_keys: set[str]
    absorbed_ids: set[int]


def _collect_indicator_hull_groups(model: Model) -> _HullPlan:
    """Rebuild the ``Model.add_disjunction`` blocks the hull can lower (#1615 C-10a).

    ``add_disjunction`` lowers each Disjunct to ``if_then`` rows tagged
    ``(key, k, n)``. A group qualifies when it is SELECT_ONE, every disjunct
    ``0..n-1`` has content, each disjunct's rows share one indicator with
    ``active_value == 1``, and the ``n`` indicators are distinct. An empty
    disjunct leaves its indicator unrecorded, and the hull needs every selector,
    so such a group stays on big-M (and is counted in the caller's warning). An OR
    block may select several disjuncts, and the hull's aggregation assumes exactly
    one, so it stays on big-M too (#1775 G1.4).

    Nesting (#1775 G2.1). A block nested in a Disjunct sums its indicators to the
    parent's, not to 1, so it cannot be hulled on its own: with the parent off, its
    hull would force every disaggregated copy -- and so every shared variable -- to
    0. It is hulled *inside* its parent instead, as an item of the parent disjunct,
    when the parent group is itself hulled; so is a ``Model.disjunction`` passed to
    ``Disjunct.subject_to``. A disjunct whose only content is nesting has its
    indicator from the nesting record. Whatever is not taken in stays on big-M,
    tied to its parent's indicator exactly as before.
    """
    rows: dict[str, dict[int, list[_IndicatorConstraint]]] = {}
    sizes: dict[str, int] = {}
    parents: dict[str, Optional[Variable]] = {}
    excluded: set[str] = set()
    for c in model._constraints:
        if isinstance(c, _IndicatorConstraint) and c.disjunction is not None:
            key, k, n = c.disjunction
            rows.setdefault(key, {}).setdefault(k, []).append(c)
            if key in parents and parents[key] is not c.parent:
                excluded.add(key)  # inconsistent nesting tag: leave it on big-M
            parents.setdefault(key, c.parent)
            if c.semantics is not DisjunctionSemantics.SELECT_ONE:
                excluded.add(key)
            if sizes.setdefault(key, n) != n:
                sizes[key] = -1  # inconsistent tag: leave the group on big-M
    members = getattr(model, "_gdp_block_members", {})
    for key, mem in members.items():
        if key in rows and parents.get(key) is not mem.parent:
            excluded.add(key)
        parents.setdefault(key, mem.parent)
        if mem.semantics is not DisjunctionSemantics.SELECT_ONE:
            excluded.add(key)
        if sizes.setdefault(key, len(mem.indicators)) != len(mem.indicators):
            sizes[key] = -1

    # The nested content of each disjunct, keyed by the id of its indicator.
    child_keys: dict[int, list[str]] = {}
    for key, par in parents.items():
        if par is not None:
            child_keys.setdefault(id(par), []).append(key)
    child_dcs: dict[int, list[_DisjunctiveConstraint]] = {}
    for c in model._constraints:
        if isinstance(c, _DisjunctiveConstraint) and c.parent_indicator is not None:
            child_dcs.setdefault(id(c.parent_indicator), []).append(c)

    def _selectors(key: str) -> Optional[list[Variable]]:
        n = sizes.get(key, -1)
        if key in excluded or n < 1:
            return None
        by_k = rows.get(key, {})
        mem = members.get(key)
        sels: list[Variable] = []
        for k in range(n):
            ks = by_k.get(k, [])
            inds = {id(r.indicator) for r in ks}
            if len(inds) > 1 or any(r.active_value != 1 for r in ks):
                return None
            if ks:
                ind = ks[0].indicator
                if mem is not None and mem.indicators[k] is not ind:
                    return None
            elif mem is not None:
                ind = mem.indicators[k]
                if id(ind) not in child_keys and id(ind) not in child_dcs:
                    return None  # an empty disjunct: no content to hull
            else:
                return None
            if not isinstance(ind, Variable):
                return None
            sels.append(ind)
        if len({id(v) for v in sels}) != n:
            return None
        return sels

    child_selectors: dict[int, list[Variable]] = {}
    absorbed_keys: set[str] = set()
    absorbed_ids: set[int] = set()

    def _build(key: str, sels: list[Variable]) -> _DisjunctiveConstraint:
        by_k = rows.get(key, {})
        disjuncts: list[list] = []
        for k, ind in enumerate(sels):
            items: list = [r.constraint for r in by_k.get(k, [])]
            for ck in child_keys.get(id(ind), []):
                csels = _selectors(ck)
                if csels is None:
                    continue  # stays on big-M, tied to ``ind``
                child = _build(ck, csels)
                child_selectors[id(child)] = csels
                absorbed_keys.add(ck)
                items.append(child)
            for cdc in child_dcs.get(id(ind), []):
                if cdc.semantics is not DisjunctionSemantics.SELECT_ONE:
                    continue  # OR: big-M only
                absorbed_ids.add(id(cdc))
                items.append(cdc)
            disjuncts.append(items)
        return _DisjunctiveConstraint(disjuncts=disjuncts, name=key.replace(":", "_"))

    groups: dict[str, tuple[_DisjunctiveConstraint, list[Variable]]] = {}
    for key in parents:
        if parents[key] is not None:
            continue
        sels = _selectors(key)
        if sels is None:
            continue
        groups[key] = (_build(key, sels), sels)
    return _HullPlan(groups, child_selectors, absorbed_keys, absorbed_ids)


#: Real-valued functions undefined on a whole *region* of the line, as
#: ``name -> (test(lo, hi) -> True when [lo, hi] reaches into that region, domain)``.
#: Only a region counts: a boundary point or a pole (``log`` at exactly 0, a
#: divisor reaching 0, ``tan``) is left alone -- see :func:`_domain_gap`.
_RESTRICTED_DOMAINS: dict[str, tuple[Callable[[float, float], bool], str]] = {
    "sqrt": (lambda lo, hi: lo < 0.0, "x >= 0"),
    "log": (lambda lo, hi: lo < 0.0, "x > 0"),
    "log2": (lambda lo, hi: lo < 0.0, "x > 0"),
    "log10": (lambda lo, hi: lo < 0.0, "x > 0"),
    "log1p": (lambda lo, hi: lo < -1.0, "x > -1"),
    "entropy": (lambda lo, hi: lo < 0.0, "x >= 0"),
    "centropy": (lambda lo, hi: lo < 0.0, "x >= 0"),
    "asin": (lambda lo, hi: lo < -1.0 or hi > 1.0, "-1 <= x <= 1"),
    "acos": (lambda lo, hi: lo < -1.0 or hi > 1.0, "-1 <= x <= 1"),
    "acosh": (lambda lo, hi: lo < 1.0, "x >= 1"),
    "atanh": (lambda lo, hi: lo < -1.0 or hi > 1.0, "-1 < x < 1"),
}


def _domain_gap(expr: Expression, model: Model, *, read_parameters: bool = True) -> Optional[str]:
    """Where ``expr`` is undefined on a region of the variable box, or ``None`` (#1779).

    Every node is judged against its own domain over the interval enclosure of
    its operands: a function from :data:`_RESTRICTED_DOMAINS`, or a power whose
    base can go negative under a non-integer or variable exponent.

    Judging each node, not the row's enclosure, is the point: an outer operation
    can return a finite enclosure over an undefined inner one -- ``sqrt`` clips
    its argument to ``[0, inf)``, ``log``'s upper end stays finite, and
    ``exp(-abs(x**0.5))`` folds the ``(-inf, inf)`` of an undefined power back to
    ``(0, 1]`` -- and a finite enclosure is exactly what lets a big-M be built.

    **Regions only, not points.** A lowering that keeps the body where its
    disjunct is inactive imposes the body's domain on every other disjunct; that
    cuts their feasible points when the undefined set is a region (``sqrt`` of a
    negative: the measured false optimum of #1779). An undefined *point* -- ``log``
    or a negative power at exactly 0, a divisor reaching 0 -- is approached from
    inside the domain to within the solver's tolerance, which is exactly the
    capability the simplex lowering exists for (#1182: ``1/x <= 1`` with ``x``
    straddling 0, the ``stranded_gas`` capacity rows with ``log`` of a sum that
    may be 0). Measured on ``origin/main`` before this check: simplex is correct
    on those point gaps -- including an "off" disjunct sitting exactly on the
    point -- and wrong on the region gap. Big-M refuses a point gap whose enclosure
    is unbounded. One under a bounded function (``atan(1 / x)``) has a finite M, and
    :func:`_held_while_off` gives its row a value while the disjunct is off.

    Node types with no known domain (``CustomCall``, unlisted functions) are not
    judged here; their enclosure is ``(-inf, inf)`` unless proven otherwise.

    A Parameter is judged at its current value; ``read_parameters=False`` judges it
    at any value, which tells :func:`_pin_domain_parameters` whether it mattered.
    """
    from discopt.modeling.core import Parameter

    # #1855: the big-M enclosure's rules
    memo = _BoundMemo(array_reductions=True, read_parameters=read_parameters)
    _seed_self_products(expr, model, memo)
    seen: set[int] = set()
    stack: list = [expr]
    while stack:
        node = stack.pop()
        if id(node) in seen or not isinstance(node, Expression):
            continue
        seen.add(id(node))
        if isinstance(node, FunctionCall):
            stack.extend(node.args)
            rule = _RESTRICTED_DOMAINS.get(node.func_name)
            if rule is not None and node.args:
                lo, hi = _bound_expression(node.args[0], model, memo)
                if rule[0](lo, hi):
                    return (
                        f"{node.func_name}() is defined only for {rule[1]}, but its "
                        f"argument ranges over [{lo:.6g}, {hi:.6g}]"
                    )
        elif isinstance(node, BinaryOp):
            stack.extend((node.left, node.right))
            if node.op == "**":
                lo, hi = _bound_expression(node.left, model, memo)
                if lo < 0.0:
                    # A Parameter exponent is judged at its current value: the
                    # lowering runs again on every solve, after any change to it
                    # (a model lowered once is pinned to it).
                    if isinstance(node.right, Constant) or (
                        read_parameters and isinstance(node.right, Parameter)
                    ):
                        exps = np.ravel(np.asarray(node.right.value, dtype=np.float64))
                    else:
                        return (
                            "a power with a variable exponent needs a nonnegative "
                            f"base, but its base ranges over [{lo:.6g}, {hi:.6g}]"
                        )
                    frac = [p for p in exps if not (np.isfinite(p) and p == int(p))]
                    if frac:
                        return (
                            f"x**{frac[0]:g} is real only for x >= 0, but its base "
                            f"ranges over [{lo:.6g}, {hi:.6g}]"
                        )
        else:
            stack.extend(_expr_children(node))
    return None


def _expr_children(node) -> list:
    """The operands of an expression node, for the generic walks below."""
    out: list = []
    for attr in ("operand", "base", "left", "right"):
        child = getattr(node, attr, None)
        if child is not None:
            out.append(child)
    for attr in ("args", "terms"):
        out.extend(getattr(node, attr, None) or ())
    return out


def _seed_self_products(expr: Expression, model: Model, memo: _BoundMemo) -> None:
    """Enclose every ``a * a`` in ``expr`` as a square, in ``memo``, bottom-up.

    Plain interval multiplication treats the two factors as independent, so
    ``x * x`` on ``x in [-1, 10]`` encloses as ``[-10, 100]``; that made
    :func:`_domain_gap` refuse ``sqrt(x*x + 1)`` and the product-written distance
    rows of layout models, which are defined on the whole box (review of #1787).
    A product of two structurally equal operands -- the same object, or the same
    DAG with identical Variables/Parameters and equal Constant *values* -- is a
    square, so ``[0, max^2]`` when the operand's enclosure straddles 0. Seeded
    only into this check's memo: the big-M enclosure itself is unchanged, so no M
    moves.

    Never compare by ``str()``: ``Constant.__str__`` prints only the shape, so
    ``(a @ v) * (b @ v)`` with different vectors ``a``, ``b`` printed as a square,
    was enclosed as nonnegative, and a ``sqrt`` of it that goes negative on the
    box was accepted -- a certified false optimum (#1843).
    """
    from discopt._relax.least_squares import _expr_equal

    order: list = []
    seen: set[int] = set()
    stack: list = [(expr, False)]
    while stack:
        node, done = stack.pop()
        if done:
            order.append(node)
            continue
        if id(node) in seen or not isinstance(node, Expression):
            continue
        seen.add(id(node))
        stack.append((node, True))
        stack.extend((c, False) for c in _expr_children(node))
    for node in order:  # children before parents
        if isinstance(node, BinaryOp) and node.op == "*" and _expr_equal(node.left, node.right):
            lo, hi = _bound_expression(node.left, model, memo)
            sq = sorted((lo * lo, hi * hi))
            memo.put_bound(node, (0.0 if lo <= 0.0 <= hi else sq[0], sq[1]))


def _poles(
    node: Expression, model: Model, bounds: Callable[[Expression], tuple[float, float]]
) -> Iterable[tuple[str, int, Expression, float]]:
    """``(field, position, operand, value)`` for each value at which ``node`` has none
    although it has one beside it: a divisor at 0, ``log`` at 0. Only those that the
    operand's range (``bounds``) holds. A Parameter exponent is read at its value, which is
    then pinned: with ``p = -1`` the base of ``x ** p`` has a pole, with ``p = 2`` none."""
    from discopt.validation.domains import _INFINITE_END

    found: list[tuple[str, int, Expression, float]] = []
    if isinstance(node, BinaryOp):
        if node.op == "/":
            found = [("right", 0, node.right, 0.0)]
        elif node.op == "**" and bounds(node.left)[0] <= 0.0 <= bounds(node.left)[1]:
            power = _parameter_value(node.right)
            if power is not None:
                _pin_parameters(model, [node.right])
            if (bounds(node.right)[0] if power is None else np.min(power)) < 0.0:
                found = [("left", 0, node.left, 0.0)]
    elif isinstance(node, FunctionCall):
        if node.func_name in _INFINITE_END:
            ends = zip(CLOSED_DOMAINS[node.func_name][0], _INFINITE_END[node.func_name])
            found = [("args", 0, node.args[0], end) for end, infinite in ends if infinite]
        elif node.func_name == "centropy":  # x * log(x / y)
            found = [("args", 1, node.args[1], 0.0)]
    for field, i, a, value in found:
        lo, hi = bounds(a)
        if lo <= value <= hi:
            yield field, i, a, value


class _NoValueAnywhere(Exception):
    """A body has no value at any point of the variable box: its row never holds."""


def _never_on(on: Expression, name: Optional[str]) -> list[Constraint]:
    """The lowering of a row that never holds: its disjunct is not selected."""
    return [Constraint(body=on, sense="<=", rhs=0.0, name=name)]


def _held_while_off(
    body: Expression, on: Expression, model: Model
) -> Optional[tuple[Expression, Expression]]:
    """A body equal to ``body`` where ``on`` is 1 and with a value everywhere where it is
    0, and the body that it is there; ``None`` when ``body`` itself will do.

    A lowering that keeps a row's body in the model while its disjunct is off asks it for
    a value there. ``atan(1 / x)`` is bounded, so it has a finite big-M, and at ``x = 0``
    it has no value whatever the M: ``atan(1 / x) >= 0.5 or x <= 0`` lost the point
    ``x = 0``. So an operand ``a`` that can reach a pole (:func:`_poles`) is written
    ``on * a + (1 - on) * r``, with ``r`` a value of its range beside the pole. The rest
    of the body then stays in its range, so off it reaches no other pole and no edge of a
    domain. Raises :class:`_NoValueAnywhere` for an operand that is always at the pole.
    """
    memo = _BoundMemo(array_reductions=True)
    _seed_self_products(body, model, memo)

    def bounds(a: Expression) -> tuple[float, float]:
        return _bound_expression(a, model, memo)

    held: dict[tuple[int, str, int], float] = {}
    seen: set[int] = set()
    stack: list = [body]
    while stack:
        node = stack.pop()
        if id(node) in seen or not isinstance(node, Expression):
            continue
        seen.add(id(node))
        stack.extend(_expr_children(node))
        for field, i, a, pole in _poles(node, model, bounds):
            lo, hi = bounds(a)
            if lo == hi:
                raise _NoValueAnywhere
            r = min(hi, pole + 1.0) if hi > pole else max(lo, pole - 1.0)
            held.setdefault((id(node), field, i), r)
    if not held:
        return None
    off = _wrap(1.0) - on

    def rewritten(at_rest: bool) -> Expression:
        done: dict[int, Expression] = {}

        def operand(node: Expression, field: str, i: int, a: Expression) -> Expression:
            r = held.get((id(node), field, i))
            if r is None:
                return walk(a)
            return _wrap(r) if at_rest else on * walk(a) + off * _wrap(r)

        def walk(node: Expression) -> Expression:
            if id(node) not in done:
                done[id(node)] = rebuilt(node)
            return done[id(node)]

        def rebuilt(node: Expression) -> Expression:
            if isinstance(node, BinaryOp):
                left = operand(node, "left", 0, node.left)
                return BinaryOp(node.op, left, operand(node, "right", 0, node.right))
            if isinstance(node, FunctionCall):
                args = [operand(node, "args", i, a) for i, a in enumerate(node.args)]
                return FunctionCall(node.func_name, *args)
            if isinstance(node, CustomCall):
                return CustomCall(node.fn, *[walk(a) for a in node.args], name=node.name)
            if isinstance(node, UnaryOp):
                return UnaryOp(node.op, walk(node.operand))
            if isinstance(node, IndexExpression) and not isinstance(node.base, Variable):
                return IndexExpression(walk(node.base), node.index)
            if isinstance(node, SumExpression):
                return SumExpression(walk(node.operand), axis=node.axis)
            if isinstance(node, SumOverExpression):
                return SumOverExpression([walk(t) for t in node.terms])
            if isinstance(node, MatMulExpression):
                return MatMulExpression(walk(node.left), walk(node.right))
            return node

        return walk(body)

    return rewritten(at_rest=False), rewritten(at_rest=True)


def _pin_domain_parameters(body: Expression, model: Model) -> None:
    """Pin ``body``'s Parameters when :func:`_domain_gap` accepted it only because of
    their current values (``log(x + p)``): the lowering keeps the body where its
    disjunct is inactive, so a later value could cut the other disjuncts' points."""
    if _domain_gap(body, model, read_parameters=False) is not None:
        _pin_parameters(model, [body])


def _domain_gap_error(constraint: Constraint, gap: str, how: str) -> ValueError:
    """The loud refusal for a disjunct/indicator row undefined on part of the box."""
    cname = getattr(constraint, "name", None) or "<unnamed>"
    return ValueError(
        f"cannot lower constraint {cname!r} by {how}: it is undefined on part of the "
        f"variable box ({gap}). {how.capitalize()} keeps the row's body in the model "
        "even where its disjunct (or indicator) is inactive, so the solver would "
        "impose the body's domain on every disjunct and cut feasible points of the "
        "others -- a false certificate (#1779). Bound the variable(s) so the body is "
        "defined on the whole box (e.g. lb=0 for sqrt), or use gdp_method='hull' for "
        "an either_or / add_disjunction disjunction, which keeps the body on the "
        "disjunct's own copy of the variables."
    )


def _compute_big_m(
    constraint: Constraint,
    model: Model,
    default: float = _DEFAULT_BIG_M,
) -> float:
    """Compute a big-M bound for a constraint from variable bounds.

    For a constraint ``body sense 0``, we need an upper bound on ``body``
    (for ``<=``), a lower bound (for ``>=``), or both (for ``==``).

    Uses interval arithmetic over the expression tree to get the tightest
    valid M. **Correctness rule (GDP-1, #413):** M *must* be a valid
    over-estimate of the body over the true variable domain — a big-M that is
    too small turns the inactive disjunct's relaxed constraint into a real
    constraint and can cut feasible points of the *active* disjunct, producing
    a false-infeasible / wrong-optimum certificate. Therefore:

    - When the relevant body bound is **finite and below the ``_BIGM_SENTINEL``
      magnitude**, that bound *is* a valid M and is used as-is. A large M weakens
      the LP relaxation (a *performance* cost), but correctness comes first — we
      never shrink such a valid finite M to a smaller ``default``.
    - When the relevant body bound is **non-finite (``±inf``) or at/above the
      ``_BIGM_SENTINEL`` "unbounded" magnitude** (e.g. a variable left at the
      default ±9.999e19 sentinel), no *usable* finite M exists, so we **refuse
      loudly** rather than emit a vacuous M. A sentinel-sized M is not merely weak:
      it makes the disjunction link ``operand <= M * selector`` hold with the
      selector binary far below the integrality tolerance, so the disjunction is
      never enforced and the solver can certify a point that violates it (a false
      optimal — see GDP-2). The caller must supply a finite bound on the offending
      variable, or use ``method='hull'`` (no big-M). This is *orthogonal* to the
      GDP-1/#413 "M too small cuts feasible points" guard, which still holds.

    Parameters
    ----------
    constraint : Constraint
        The constraint whose body expression needs a big-M.
    model : Model
        Model containing variable bound information.
    default : float
        Fallback M used only when the body is provably bounded by ``default``
        (i.e. the interval bound is finite and no tighter value is available).
        It is never used to *replace* a larger finite bound, and never used to
        paper over an infinite bound.

    Returns
    -------
    float
        A valid (over-estimating) big-M value.

    Raises
    ------
    ValueError
        If the constraint body is unbounded in the direction the big-M must
        cover (no valid finite M exists).
    """
    gap = _domain_gap(constraint.body, model)
    if gap is not None:
        raise _domain_gap_error(constraint, gap, "big-M")
    _pin_parameters(model, [constraint.body])
    lo, hi = _gdp_body_bounds(constraint.body, model)

    def _require_finite_upper() -> float:
        # Valid M for a ``body <= 0`` disjunct: any value >= max body. The
        # interval upper bound ``hi`` is exactly that. Finite AND below the
        # unbounded sentinel ⇒ valid; non-finite or sentinel-sized ⇒ no *usable*
        # finite M exists (a sentinel-sized M makes the disjunction vacuous).
        if np.isfinite(hi) and abs(hi) < _BIGM_SENTINEL:
            return abs(hi)
        raise _unbounded_big_m_error(constraint, "above")

    def _require_finite_lower() -> float:
        # Valid M for a ``body >= 0`` disjunct: any value >= -min(body) = |lo|.
        if np.isfinite(lo) and abs(lo) < _BIGM_SENTINEL:
            return abs(lo)
        raise _unbounded_big_m_error(constraint, "below")

    if constraint.sense == "<=":
        M = _require_finite_upper()
    elif constraint.sense == ">=":
        M = _require_finite_lower()
    elif constraint.sense == "==":
        # Need to cover both directions.
        M = max(_require_finite_upper(), _require_finite_lower())
    else:
        M = default

    # Ensure M is positive and add small safety margin. ``default`` is a floor
    # (a body whose valid bound is tiny still needs a nonzero M), never a cap.
    M = max(abs(M), 1e-8) * 1.01
    return M


def _unbounded_big_m_error(constraint: Constraint, direction: str) -> ValueError:
    """Build the loud-refusal error for an unbounded big-M (GDP-1, #413)."""
    cname = getattr(constraint, "name", None) or "<unnamed>"
    return ValueError(
        f"GDP big-M reformulation cannot bound the body of constraint "
        f"{cname!r} from {direction}: its interval enclosure is unbounded, so "
        f"no valid finite big-M exists. A too-small big-M would cut feasible "
        f"points of the active disjunct and yield a false certificate. Add a "
        f"finite bound to the variable(s) in this disjunct/indicator (e.g. "
        f"m.continuous(..., lb=..., ub=...)). The 'hull' reformulation "
        f"(method='hull') needs no big-M, but it too needs a finite bound on every "
        f"variable of the disjunction, within each disjunct (#1617)."
        + getattr(constraint, "_big_m_hint", "")
    )


def _big_m_unavailable(constraint: Constraint, model: Model) -> bool:
    """Would :func:`_compute_big_m` refuse ``constraint`` (a domain gap, or an
    unbounded side the row needs)? The same tests, without raising."""
    if _domain_gap(constraint.body, model) is not None:
        return True
    lo, hi = _gdp_body_bounds(constraint.body, model)

    def ok(v: float) -> bool:
        return bool(np.isfinite(v)) and abs(v) < _BIGM_SENTINEL

    if constraint.sense in ("<=", "==") and not ok(hi):
        return True
    return constraint.sense in (">=", "==") and not ok(lo)


def _needs_pair_row(dc: _DisjunctiveConstraint, model: Model, lp_data: Optional[tuple]) -> bool:
    """Is ``dc`` a complementarity's ``(f == 0) or (g == 0)`` with a side that has no
    finite big-M? Then :func:`_pair_row` is its lowering, whatever the method.

    Where both sides have a big-M the selector binary stays: that is the encoding the
    results so far are from. A side with a restricted domain is left to the lowering, which
    refuses it with the reason.
    """
    if not dc._complementarity or dc._indicator_vars is not None or dc.big_m is not None:
        return False
    rows = [item for disjunct in dc.disjuncts for item in disjunct]
    if any(_domain_gap(row.body, model) is not None for row in rows):
        return False

    def switched(row: Constraint) -> bool:
        if not _big_m_unavailable(row, model):
            return True
        if lp_data is None:
            return False
        try:  # ``mbigm`` may find the bound in the other rows
            return bool(np.isfinite(_compute_big_m_lp(row, model, lp_data)))
        except ValueError:
            return False

    return not all(switched(row) for row in rows)


def _pair_row(dc: _DisjunctiveConstraint) -> Constraint:
    """``min(f, g) == 0`` for a complementarity's ``(f == 0) or (g == 0)``.

    The rows ``f >= 0`` and ``g >= 0`` are in the model, so the two say the same. The row
    needs no bound, and the Rust solver splits a node on its sides.
    """
    from discopt.modeling.core import minimum

    def side(row: Constraint) -> Expression:
        body = row.body  # ``operand - 0``, as ``operand == 0`` builds it
        if isinstance(body, BinaryOp) and body.op == "-" and isinstance(body.right, Constant):
            if not np.any(body.right.value):
                return body.left
        return body

    ((f,), (g,)) = dc.disjuncts
    return Constraint(
        body=minimum(side(f), side(g)),
        sense="==",
        rhs=0.0,
        name=f"_gdp_{dc.name}_min" if dc.name else None,
    )


#: The closed domain of each :data:`_RESTRICTED_DOMAINS` function's argument: a
#: row using the function is undefined at an argument outside it.
_CLOSED_DOMAINS: dict[str, tuple[float, float]] = {n: d[0] for n, d in CLOSED_DOMAINS.items()}


def _restricted_arguments(expr: Expression) -> list[tuple[Expression, tuple[float, float]]]:
    """The non-constant operands of ``expr`` whose value a node's domain restricts,
    each with the closed interval outside which that node is undefined.

    The argument of a :data:`_RESTRICTED_DOMAINS` function, the base of a power
    (``[0, inf)`` unless the exponent is a constant integer) and the divisor of a
    division (unrestricted: its pole is a point) -- the operands that make a body
    undefined or unbounded at a point or region of the box. Walked through exactly
    the node types :func:`_replace_subexpressions` rebuilds, so every operand
    returned can be replaced. An operand under two nodes keeps the intersection."""
    from discopt.modeling.core import Parameter

    found: list[tuple[Expression, tuple[float, float]]] = []
    seen: set[int] = set()
    stack: list = [expr]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, FunctionCall):
            if node.func_name in _RESTRICTED_DOMAINS and node.args:
                found.append((node.args[0], _CLOSED_DOMAINS[node.func_name]))
            stack.extend(node.args)
        elif isinstance(node, BinaryOp):
            if node.op == "**":
                dom = (0.0, np.inf)
                if isinstance(node.right, (Constant, Parameter)):
                    p = np.ravel(np.asarray(node.right.value, dtype=np.float64))
                    if np.all(np.isfinite(p) & (p == np.round(p))):
                        dom = (-np.inf, np.inf)
                found.append((node.left, dom))
            elif node.op == "/":
                found.append((node.right, (-np.inf, np.inf)))
            stack.extend((node.left, node.right))
        elif isinstance(node, UnaryOp):
            stack.append(node.operand)
        elif isinstance(node, IndexExpression):
            stack.append(node.base)
        else:
            terms = _sumover_terms(node)
            if terms is not None:
                stack.extend(terms)
    out: list[tuple[Expression, tuple[float, float]]] = []
    for a, (dlo, dhi) in found:
        if isinstance(a, (Constant, Parameter)):
            continue
        for i, (b, (blo, bhi)) in enumerate(out):
            if b is a:
                out[i] = (b, (max(blo, dlo), min(bhi, dhi)))
                break
        else:
            out.append((a, (dlo, dhi)))
    return out


def _replace_subexpressions(expr: Expression, repl: dict[int, Expression]) -> Expression:
    """A copy of ``expr`` with each node whose ``id`` is in ``repl`` replaced."""
    hit = repl.get(id(expr))
    if hit is not None:
        return hit
    if isinstance(expr, BinaryOp):
        left = _replace_subexpressions(expr.left, repl)
        right = _replace_subexpressions(expr.right, repl)
        if left is expr.left and right is expr.right:
            return expr
        return BinaryOp(expr.op, left, right)
    if isinstance(expr, UnaryOp):
        operand = _replace_subexpressions(expr.operand, repl)
        return expr if operand is expr.operand else UnaryOp(expr.op, operand)
    if isinstance(expr, FunctionCall):
        args = tuple(_replace_subexpressions(a, repl) for a in expr.args)
        if all(n is o for n, o in zip(args, expr.args)):
            return expr
        return FunctionCall(expr.func_name, *args)
    if isinstance(expr, IndexExpression):
        base = _replace_subexpressions(expr.base, repl)
        return expr if base is expr.base else IndexExpression(base, expr.index)
    terms = _sumover_terms(expr)
    if terms is not None:
        new_terms = [_replace_subexpressions(t, repl) for t in terms]
        if all(n is o for n, o in zip(new_terms, terms)):
            return expr
        return SumOverExpression(new_terms)
    return expr


class _ArgumentDisaggregator:
    """Give big-M a finite M for a row undefined only where its disjunct is off.

    Big-M keeps a row's body in the model where its disjunct is inactive, so a
    body undefined or unbounded on part of the box has no valid M there, and
    :func:`_compute_big_m` refuses it (#413, #1779). Often the disjunct's own
    rows keep the offending operand inside its domain whenever the row binds:
    ``stranded_gas``'s learning curve ``lf == 0.9 ** (log(S) / log 2)`` sits in
    a disjunct that also says ``S >= 1``, while the other disjunct allows ``S =
    0``, where ``log`` has a pole.

    :meth:`split` replaces each such linear operand ``L(x)`` by a fresh column
    ``w`` boxed to ``W``, the range of ``L`` over the *active* region, and adds
    the row ``L(x) - w == 0`` to the same disjunct. ``W`` is a rigorous LP bound
    (:func:`_safe_lp_max`) over the box, the model's linear rows and the
    disjunct's own linear rows -- a superset of every point where the disjunct
    holds -- intersected with ``L``'s interval on the box. So:

    * active: ``w = L(x)``, and ``L(x)`` lies in ``W`` at every feasible point,
      so the pair is exactly the original row;
    * inactive: both rows are relaxed, ``w`` is free in ``W``, and the new body
      is bounded on ``box x W`` -- a valid finite M, computed by the usual rules.

    Projected onto the original variables the lowering is unchanged; only the
    rows that could not be lowered at all are touched. The disjunct's own rows
    may bound ``W`` because ``w`` is tied to ``L(x)`` only when they hold -- a
    big-M *for* the row could not use them, since it must hold when they do not.
    """

    def __init__(self, source: Model, add_continuous: Callable[[str, float, float], Variable]):
        self.source = source
        self.add_continuous = add_continuous
        self.used = False  # a split was taken; its bounds come from an LP over rows
        self._ctx: Any = None
        self._by_indicator: Optional[dict[tuple[int, int], list[Constraint]]] = None

    def indicator_rows(self, ic: _IndicatorConstraint) -> list[Constraint]:
        """Every row that holds exactly when ``ic``'s row does."""
        if self._by_indicator is None:
            self._by_indicator = {}
            for c in self.source._constraints:
                if isinstance(c, _IndicatorConstraint):
                    key = (id(c.indicator), int(c.active_value))
                    self._by_indicator.setdefault(key, []).append(c.constraint)
        return self._by_indicator.get((id(ic.indicator), int(ic.active_value)), [ic.constraint])

    def _range(
        self, arg: Expression, active: list[Constraint], global_rows: bool
    ) -> Optional[tuple[float, float]]:
        """``W``: a rigorous enclosure of ``arg`` over the active region, or ``None``.

        ``global_rows=False`` bounds it over the box and the disjunct's own linear
        rows alone -- a superset of the region the model's rows add, so equally
        valid, and an LP with a handful of rows instead of the whole model's."""
        from discopt.gdp.user_big_m import _Context
        from discopt.solvers import SolveStatus

        lo, hi = _gdp_body_bounds(arg, self.source)
        if not (np.isfinite(lo) and np.isfinite(hi)) or max(abs(lo), abs(hi)) >= _BIGM_SENTINEL:
            return None  # the coupling row L(x) - w == 0 would need M on L itself
        if self._ctx is None:
            self._ctx = _Context(self.source)
        (A_ub, b_ub, A_eq, b_eq, n_vars), box = self._ctx.lp()
        probe = Constraint(body=arg, sense="<=", rhs=0.0)
        if self._ctx.solve_lp is None or not _is_scalar_linear_row(probe):
            return None
        coeffs = _extract_body_coeffs(arg, self.source, n_vars)
        if coeffs is None or not np.any(coeffs[0]):
            return None
        c_vec, offset = coeffs
        u, ur, e, er = _disjunct_linear_rows(active, self.source, n_vars)
        if not global_rows:
            if not (u or e):
                return None  # the box alone: no narrower than its interval
            A_ub = b_ub = A_eq = b_eq = None
        Au, bu = _stack_rows(A_ub, b_ub, u, ur)
        Ae, be = _stack_rows(A_eq, b_eq, e, er)
        for sign in (1.0, -1.0):  # min L, then max L
            f = sign * c_vec
            res = self._ctx.solve_lp(c=f, A_ub=Au, b_ub=bu, A_eq=Ae, b_eq=be, bounds=box)
            if res.status != SolveStatus.OPTIMAL or res.objective is None:
                continue  # keep the box side: a float "infeasible" proves nothing
            safe = _safe_lp_max(f, res, Au, bu, Ae, be, box)
            if safe is None:
                continue
            # safe >= max(-f.x): for sign=+1 that is -min L + offset, else max L - offset.
            pad = 4.0 * FLOAT_EPS * (abs(safe) + abs(offset))
            if sign > 0:
                lo = max(lo, -safe + offset - pad)
            else:
                hi = min(hi, safe + offset + pad)
        return (lo, hi) if lo <= hi else None

    def split(
        self,
        con: Constraint,
        active: list[Constraint],
        accept: Callable[[list[Constraint], Model], bool],
    ) -> Optional[list[Constraint]]:
        """``[row', L_1(x) - w_1 == 0, ...]`` when ``accept`` takes those rows;
        else ``None`` (the caller lowers ``con`` as before, and refuses it).

        ``accept(rows, scratch)`` is the caller's own lowering test, asked of the
        split rows built on probe columns of the ``scratch`` model (boxed to ``W``):
        big-M asks for a finite M on every row, the hull for a finite lifted
        perspective on the disjunct's box x ``W``. Only an accepted split adds
        columns to the lowered model.

        ``W`` is first bounded over the disjunct's own rows (a tiny LP); the
        model-wide LP -- tighter, but over every row of the model (~7 s per
        operand on GDPlib ``stranded_gas``, 7591 x 57810) -- runs only when that
        leaves the row unboundable."""
        for global_rows in (False, True):
            args = self._split_args(con, active, global_rows)
            if not args:
                continue
            # Judge the split on columns of a scratch model first, so a split that
            # does not help leaves no orphan column in the lowered model.
            # The aux prefix keeps a probe column from sharing a name (the key every
            # bounds map and variable collector uses) with a model variable.
            scratch = Model("_gdp_arg_probe")
            probe = [
                Variable(
                    f"{GDP_AUX_PREFIX}argprobe_{i}", VarType.CONTINUOUS, (), r[0], r[1], scratch
                )
                for i, (_, r) in enumerate(args)
            ]
            if not accept(self._rows(con, args, probe), scratch):
                continue
            cols = [self.add_continuous("arg", r[0], r[1]) for _, r in args]
            self.used = True
            return self._rows(con, args, cols)
        return None

    def _split_args(
        self, con: Constraint, active: list[Constraint], global_rows: bool
    ) -> list[tuple[Expression, tuple[float, float]]]:
        """The restricted operands of ``con`` the active region narrows, with ``W``."""
        args: list[tuple[Expression, tuple[float, float]]] = []
        for arg, (dlo, dhi) in _restricted_arguments(con.body):
            rng = self._range(arg, active, global_rows)
            if rng is None:
                continue
            # The row is undefined at an operand outside its closed domain, so no
            # point where it holds has one there: W may drop that part.
            rng = (max(rng[0], dlo), min(rng[1], dhi))
            if rng[0] > rng[1]:
                continue
            blo, bhi = _gdp_body_bounds(arg, self.source)
            if rng[0] <= blo and rng[1] >= bhi:
                continue  # the active region does not narrow it: no help
            args.append((arg, rng))
        return args

    @staticmethod
    def _rows(con: Constraint, args: list, cols: list[Variable]) -> list[Constraint]:
        repl: dict[int, Expression] = {id(a): w for (a, _), w in zip(args, cols)}
        body = _replace_subexpressions(con.body, repl)
        name = con.name
        rows = [Constraint(body=body, sense=con.sense, rhs=0.0, name=name)]
        for i, ((a, _), w) in enumerate(zip(args, cols)):
            rows.append(
                Constraint(body=a - w, sense="==", rhs=0.0, name=f"{name}_arg{i}" if name else None)
            )
        return rows


def _big_m_pieces(
    con: Constraint,
    active: Callable[[], list[Constraint]],
    disagg: Optional[_ArgumentDisaggregator],
    model: Model,
) -> list[Constraint]:
    """The rows to lower by big-M in place of ``con``: ``[con]``, or the split of
    :class:`_ArgumentDisaggregator` when ``con`` has no finite M of its own."""
    if disagg is None or not _big_m_unavailable(con, model):
        return [con]
    rows = disagg.split(con, active(), _big_m_accepts)
    return [con] if rows is None else rows


def _big_m_accepts(rows: list[Constraint], scratch: Model) -> bool:
    """Big-M's acceptance test for an argument split: a finite M for every row."""
    return not any(_big_m_unavailable(r, scratch) for r in rows)


def _compute_big_m_lp(
    constraint: Constraint,
    model: Model,
    lp_data: tuple,
    default: float = _DEFAULT_BIG_M,
) -> float:
    """Compute big-M via LP solve for tighter bounds (Multiple Big-M).

    Solves LP relaxation to maximize/minimize the constraint body expression.
    Falls back to interval arithmetic when the body is nonlinear or LP fails.

    Parameters
    ----------
    constraint : Constraint
        The constraint whose body needs a big-M.
    model : Model
        Model containing variable information.
    lp_data : tuple
        Precomputed LP data: (A_ub, b_ub, A_eq, b_eq, bounds, n_vars).
    default : float
        Fallback M value.
    """
    # Big-M from an LP optimum must use an EXACT (simplex/vertex) oracle, never
    # the POUNCE IPM: the LP optimum becomes the disjunct's big-M, so an inexact
    # optimum (the IPM's analytic-center objective can be grossly wrong on an
    # ill-conditioned LP while still reporting OPTIMAL — issue #145) can return a
    # big-M that is *too small* and cut off feasible points of the inactive
    # disjunct. When no exact oracle is available, fall back to interval
    # arithmetic, which always over-estimates M and is therefore sound.
    try:
        from discopt.solvers import SolveStatus
        from discopt.solvers.lp_backend import get_exact_lp_solver

        solve_lp = get_exact_lp_solver()
    except ImportError:
        solve_lp = None
    if solve_lp is None:
        return _compute_big_m(constraint, model, default)

    A_ub, b_ub, A_eq, b_eq, n_vars = lp_data

    # Extract linear coefficients from constraint body
    # Reuse the same coefficient extraction logic from obbt
    coeffs = _extract_body_coeffs(constraint.body, model, n_vars)
    if coeffs is None:
        # Nonlinear body: fall back to interval arithmetic
        return _compute_big_m(constraint, model, default)

    c_vec, offset = coeffs

    # Build variable bounds, one entry per *flat scalar element* (aligned with
    # the column offsets produced by `_extract_body_coeffs`, which are
    # cumulative `v.size` + flat index). X-2 (#413): an array variable block is
    # NOT a scalar — the previous seed read element 0's bounds
    # (`v.lb.flat[0]`/`v.ub.flat[0]`) and stamped them onto every element. On
    # heterogeneous per-element bounds that shrinks the LP box for elements
    # whose true bounds are wider than element 0's, so the LP-optimum big-M can
    # come back *too small* and cut off feasible points of the inactive
    # disjunct — the exact unsoundness the "exact oracle only" comment above
    # guards against. Read each element's own bound.
    #
    # GDP-2 (#413): ``lp_data`` (its ``c_vec``/``A_ub``/``A_eq`` and ``n_vars``)
    # is precomputed from the ORIGINAL model, before the reformulation appends
    # selector/aux binaries. But ``model`` here is the *mutated* ``new_model``
    # that already carries those aux vars, so iterating all of
    # ``model._variables`` yields MORE scalar columns than ``n_vars``. Passing a
    # ``bounds`` list longer than ``c``/``A`` desynchronizes the LP dimensions
    # and crashes the exact LP backend (``copy_from_slice`` length mismatch),
    # breaking every mbigm disjunction that adds a selector. The aux vars are
    # always appended *after* the originals, so the first ``n_vars`` scalar
    # columns are exactly the original variables that ``c_vec`` indexes — take
    # only those.
    bounds_list, box_bytes = _lp_box_memo(lp_data, model, n_vars)

    _INF_THRESH = _BIGM_SENTINEL  # shared "unbounded" magnitude; see _compute_big_m

    def _solve_bound(maximize: bool) -> float | None:
        """Solve LP to get bound. Returns None if LP fails."""
        obj = -c_vec if maximize else c_vec
        optima: dict | None = getattr(lp_data, "optima", None)
        # #1917: DISCOPT_MBIGM_LP_COMPONENTS (default ON; =0 opts out) solves over the
        # components the body touches; see _component_sub_lp. It is part of the
        # memo key so the two arms never share an answer.
        by_component = isinstance(lp_data, _LPData) and _mbigm_lp_components_enabled()
        key = None
        if optima is not None:
            key = (
                np.ascontiguousarray(obj, dtype=np.float64).tobytes(),
                box_bytes,
                by_component,
            )
        if optima is not None and key is not None and key in optima:
            status, objective = optima[key]
        else:
            # #1520: no except. The exact LP oracle (``lp_simplex.solve_lp``) declines
            # by status, handled here; a raise is a defect -- e.g. the
            # ``copy_from_slice`` length mismatch described above, which this handler
            # used to turn into "use the default big-M" instead of a bug report.
            if by_component:
                lp = _component_sub_lp(cast(_LPData, lp_data), obj, bounds_list)
            else:
                lp = (obj, A_ub, b_ub, A_eq, b_eq, bounds_list)
            result = solve_lp(
                c=lp[0],
                A_ub=lp[1],
                b_ub=lp[2],
                A_eq=lp[3],
                b_eq=lp[4],
                bounds=lp[5],
            )
            status, objective = result.status, result.objective
            if optima is not None and key is not None:
                optima[key] = (status, objective)
        if status == SolveStatus.OPTIMAL and objective is not None:
            val = -objective if maximize else objective
            return float(val) + offset
        return None

    if constraint.sense == "<=":
        hi = _solve_bound(maximize=True)
        if hi is not None and abs(hi) < _INF_THRESH:
            return max(abs(hi), 1e-8) * 1.01
    elif constraint.sense == ">=":
        lo = _solve_bound(maximize=False)
        if lo is not None and abs(lo) < _INF_THRESH:
            return max(abs(-lo), 1e-8) * 1.01
    elif constraint.sense == "==":
        hi = _solve_bound(maximize=True)
        lo = _solve_bound(maximize=False)
        if hi is not None and lo is not None:
            M = max(abs(hi), abs(lo))
            if M < _INF_THRESH:
                return max(M, 1e-8) * 1.01

    # Fall back to interval arithmetic
    return _compute_big_m(constraint, model, default)


def _lp_box(model: Model, n_vars: int) -> list[tuple[float, float]]:
    """The LP's variable bounds: one ``(lb, ub)`` per flat scalar column, for the
    first ``n_vars`` columns (the original variables ``lp_data`` indexes; see
    :func:`_compute_big_m_lp` on X-2 and GDP-2, #413).

    #1917: a side at the default box (``DEFAULT_VARIABLE_BOUND``, the bound of a
    variable declared with none, ``constants.py``) is *read* as no bound and is
    handed over as ``±inf``. Passed through as ``±9.999e19`` it sits just below the
    simplex's ``1e20`` infinity, so the simplex takes it for a finite bound, starts
    the column there and exits ``numerical``: 402 of 450 M-value LPs on GDPlib
    ``batch_processing`` (HiGHS solves all of them), each one then falling back to
    interval arithmetic, which refuses a free variable outright. Opening a side
    only enlarges the LP's region, so its optimum still bounds the body and the
    big-M stays valid. The simplex's own failure on a finite bound past ~3e16 is
    #2125; a user-declared bound that large still reaches it."""
    from discopt.constants import DEFAULT_VARIABLE_BOUND

    bounds_list: list[tuple[float, float]] = []
    for v in model._variables:
        if len(bounds_list) >= n_vars:
            break
        lb_flat = np.asarray(v.lb, dtype=np.float64).ravel()
        ub_flat = np.asarray(v.ub, dtype=np.float64).ravel()
        for i in range(v.size):
            if len(bounds_list) >= n_vars:
                break
            lb_i = float(lb_flat[i]) if lb_flat.size == v.size else float(lb_flat.flat[0])
            ub_i = float(ub_flat[i]) if ub_flat.size == v.size else float(ub_flat.flat[0])
            if lb_i <= -DEFAULT_VARIABLE_BOUND:
                lb_i = -np.inf
            if ub_i >= DEFAULT_VARIABLE_BOUND:
                ub_i = np.inf
            bounds_list.append((lb_i, ub_i))
    return bounds_list


def _lp_box_memo(lp_data: tuple, model: Model, n_vars: int) -> tuple[list, bytes]:
    """:func:`_lp_box` and its memo-key bytes, rebuilt only when the box can differ.

    #1917: rebuilding the box per row was 78 % of biofuel's mbigm lowering (7404
    calls over 36804 columns, 535 of 698 profiled seconds). The box is a function
    of the first variables of ``model._variables`` and of their ``_lb``/``_ub``
    arrays. Those arrays are read-only, so a bound changes only by rebinding the
    attribute (``Variable.lb``'s setter). The cached box is therefore returned
    only when the same variable objects still hold the same bound objects, which
    makes it the list :func:`_lp_box` would build, value for value. Anything else
    rebuilds it.
    """
    snap = getattr(lp_data, "box_memo", None)
    if snap is not None:
        held, box, key = snap
        mv = model._variables
        if len(mv) >= len(held) and all(
            a is v and v._lb is lb and v._ub is ub for a, (v, lb, ub) in zip(mv, held)
        ):
            return box, key
    box = _lp_box(model, n_vars)
    key = np.asarray(box, dtype=np.float64).tobytes()
    held = []
    cols = 0
    for v in model._variables:
        if cols >= n_vars:
            break
        held.append((v, v._lb, v._ub))
        cols += v.size
    if isinstance(lp_data, _LPData):
        lp_data.box_memo = (held, box, key)
    return box, key


def _bound_pretransform_enabled() -> bool:
    """Is #1775 G2.4's automatic bound pretransformation on? (``DISCOPT_GDP_BOUND_PRETRANSFORM``,
    default ON; ``=0`` opts out)."""
    from discopt.solver_tuning import current as _tuning

    return bool(_tuning().gdp_bound_pretransform)


def _safe_lp_max(f, res, A_ub, b_ub, A_eq, b_eq, box) -> Optional[float]:
    """Rigorous upper bound on ``max -f.x`` (= ``-min f.x``) over the LP that
    ``res`` solved, or ``None`` when none can be formed (#1824 review).

    ``-g`` for the Neumaier-Shcherbina lower bound ``g <= min f.x``
    (:func:`discopt._relax.obbt._ns_safe_lp_lower_bound`, which subtracts its own
    float-evaluation margin): valid for any multipliers, so the simplex's
    tolerances cannot make it undershoot. Also never below the vertex value, which
    is a feasible point's objective up to primal tolerance."""
    import scipy.sparse as sp

    from discopt._relax.obbt import _ns_safe_lp_lower_bound

    parts_A = [sp.csr_matrix(a) for a in (A_ub, A_eq) if a is not None]
    parts_b = [np.asarray(v, dtype=np.float64).ravel() for v in (b_ub, b_eq) if v is not None]
    A = sp.vstack(parts_A).tocsr() if parts_A else None
    b = np.concatenate(parts_b) if parts_b else None
    n_eq = 0 if A_eq is None else int(sp.csr_matrix(A_eq).shape[0])
    lo = np.array([lb for lb, _ in box], dtype=np.float64)
    hi = np.array([ub for _, ub in box], dtype=np.float64)
    g = _ns_safe_lp_lower_bound(f, getattr(res, "dual_values", None), A, b, lo, hi, n_eq=n_eq)
    if g is None or not np.isfinite(g):
        return None
    return max(-float(g), -float(res.objective))


def _is_scalar_linear_row(con: Constraint) -> bool:
    """Is ``con`` one scalar row as :func:`_extract_body_coeffs` reads it?

    That walker sums an array-valued ``Constant``/``Parameter`` into one offset, so
    ``x >= np.array([5, 1])`` (body ``Constant((2,)) - x``) reads as ``6 - 2x <=
    0``-like nonsense (#1825). An array-valued variable already declines there
    (``resolve_scalar_slot``); this rejects the array-valued leaves it does not."""
    from discopt.modeling.core import BinaryOp, Constant, Parameter, SumOverExpression, UnaryOp

    if np.size(con.rhs) != 1:
        return False
    stack: list = [con.body]
    while stack:
        e = stack.pop()
        if isinstance(e, (Constant, Parameter)):
            if np.size(e.value) != 1:
                return False
        elif isinstance(e, BinaryOp):
            stack.extend((e.left, e.right))
        elif isinstance(e, UnaryOp):
            stack.append(e.operand)
        elif isinstance(e, SumOverExpression):
            stack.extend(e.terms)
    return True


def _stack_rows(A, b, rows: list, rhs: list):
    """``A``/``b`` (global, possibly ``None``) with extra dense rows appended."""
    import scipy.sparse as sp

    if not rows:
        return A, b
    extra = sp.csr_matrix(np.asarray(rows, dtype=np.float64))
    A2 = extra if A is None else sp.vstack([sp.csr_matrix(A), extra]).tocsr()
    b2 = np.asarray(rhs, dtype=np.float64)
    if b is not None:
        b2 = np.concatenate([np.asarray(b, dtype=np.float64).ravel(), b2])
    return A2, b2


def _disjunct_linear_rows(disjunct: list, model: Model, n_vars: int):
    """A disjunct's linear rows as ``(A_ub, b_ub, A_eq, b_eq)`` lists, ``<=`` form."""
    ub_rows: list = []
    ub_rhs: list = []
    eq_rows: list = []
    eq_rhs: list = []
    for con in disjunct:
        if isinstance(con, _DisjunctiveConstraint) or not _is_scalar_linear_row(con):
            continue  # omitting a row only enlarges j's LP region, so every M stays valid
        coeffs = _extract_body_coeffs(con.body, model, n_vars)
        if coeffs is None:
            continue
        a, off = coeffs
        rhs = float(np.asarray(con.rhs).ravel()[0]) - off
        if con.sense == "<=":
            ub_rows.append(a)
            ub_rhs.append(rhs)
        elif con.sense == ">=":
            ub_rows.append(-a)
            ub_rhs.append(-rhs)
        elif con.sense == "==":
            eq_rows.append(a)
            eq_rhs.append(rhs)
    return ub_rows, ub_rhs, eq_rows, eq_rhs


def _extract_body_coeffs(
    expr: Expression,
    model: Model,
    n_vars: int,
) -> tuple[np.ndarray, float] | None:
    """Extract linear coefficient vector from an expression.

    Returns (c_vec, offset) where body(x) = c_vec @ x + offset,
    or None if the expression is nonlinear or is not a single scalar row
    (an array-valued variable, index or constant leaf; #1825).

    :func:`_extract_body_terms` is the same extraction without the dense
    ``n_vars``-long vector, for a caller that keeps the row sparse or only needs
    the linearity verdict.
    """
    result = _extract_body_terms(expr, model, n_vars)
    if result is None:
        return None
    coeffs_dict, offset = result
    c_vec = np.zeros(n_vars)
    for idx, val in coeffs_dict.items():
        c_vec[idx] = val
    return c_vec, offset


def _extract_body_terms(
    expr: Expression,
    model: Model,
    n_vars: int,
) -> tuple[dict[int, float], float] | None:
    """:func:`_extract_body_coeffs` as ``({column: coefficient}, offset)``.

    The single linearity gate, without the dense vector (#2153): a caller that
    walks every row of a wide model -- the GDP master builder, LOA's OA-cut mask
    -- allocated one ``n_vars``-long array per row, 15,205 x 57,828 floats on
    GDPlib ``stranded_gas``, and depending on the allocator's state that took
    0.7 s or 24.5 s. Columns are the ones ``_extract_body_coeffs`` writes (those
    below ``n_vars``); a coefficient may be zero.
    """
    from discopt._flat_index import resolve_scalar_slot
    from discopt._relax.scalarize import scalar_leaf_value
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        IndexExpression,
        Parameter,
        SumExpression,
        SumOverExpression,
        UnaryOp,
    )

    def _extract(e) -> tuple[dict, float] | None:
        if isinstance(e, (Constant, Parameter)):
            # #1825: an array-valued leaf makes the body several rows, not one.
            # Summing it (the old ``float(np.sum(value))``) turned
            # ``x >= [5, 1]`` into ``x >= 6`` and mbigm certified a wrong optimum.
            value = scalar_leaf_value(e)
            return None if value is None else ({}, value)
        if isinstance(e, (Variable, IndexExpression)):
            # #941's single source of truth, which this layer was open-coding.
            # The hand-rolled version did ``int(e.index)``, which raises
            # TypeError on the tuple index of a 2-D variable -- crashing the
            # whole reformulation instead of declining one row -- and took a
            # negative index literally, returning an in-range slot belonging to
            # a *different* variable. ``None`` means "not one scalar slot" and
            # every caller below already falls back conservatively on it.
            slot = resolve_scalar_slot(e, model)
            return None if slot is None else ({slot: 1.0}, 0.0)
        if isinstance(e, UnaryOp) and e.op == "neg":
            inner = _extract(e.operand)
            if inner is None:
                return None
            neg_coeffs, neg_off = inner
            return {k: -v for k, v in neg_coeffs.items()}, -neg_off
        if isinstance(e, BinaryOp):
            if e.op == "+":
                le, ri = _extract(e.left), _extract(e.right)
                if le is None or ri is None:
                    return None
                lc, lo = le
                rc, ro = ri
                merged = dict(lc)
                for k, v in rc.items():
                    merged[k] = merged.get(k, 0.0) + v
                return merged, lo + ro
            if e.op == "-":
                le, ri = _extract(e.left), _extract(e.right)
                if le is None or ri is None:
                    return None
                lc, lo = le
                rc, ro = ri
                merged = dict(lc)
                for k, v in rc.items():
                    merged[k] = merged.get(k, 0.0) - v
                return merged, lo - ro
            if e.op == "*":
                le, ri = _extract(e.left), _extract(e.right)
                if le is not None and ri is not None:
                    lc, lo = le
                    rc, ro = ri
                    # Constant * linear or linear * constant
                    if not lc and not rc:
                        return {}, lo * ro
                    if not lc:
                        return {k: lo * v for k, v in rc.items()}, lo * ro
                    if not rc:
                        return {k: ro * v for k, v in lc.items()}, lo * ro
                return None
            if e.op == "/":
                # #1917: linear / nonzero constant is linear. Declining it dropped
                # every ``cost == (a*flow + b)*k/8000`` row of GDPlib syngas from
                # the LOA/GLOA/RIC master (57 rows), so the master's objective
                # had nothing tying it to the flows: RIC's master bound sat at 0
                # against an optimum of 4669 and LOA's at 19.9. Only a constant,
                # finite, nonzero divisor is folded; anything else stays declined.
                le, ri = _extract(e.left), _extract(e.right)
                if le is None or ri is None:
                    return None
                lc, lo = le
                rc, ro = ri
                if rc or not np.isfinite(ro) or ro == 0.0:
                    return None
                return {k: v / ro for k, v in lc.items()}, lo / ro
        if isinstance(e, SumOverExpression):
            # #1039: fold the indexed summation term by term. This is what
            # lets the OA/LOA row extraction see the ``exactly-one`` row that
            # ``make_disjunct``/``add_disjunction`` emits; returning None here
            # dropped that row from the master MILP, which was then free to
            # propose "no disjunct active" — a fixed-integer NLP that is
            # infeasible, so LOA reported ``status="unknown"`` on a trivially
            # feasible model. Succeeding here is safe for every caller because
            # the returned ``(c_vec, offset)`` IS the linearity witness.
            acc: dict = {}
            off_total = 0.0
            for t in e.terms:
                sub = _extract(t)
                if sub is None:
                    return None
                sub_coeffs, sub_off = sub
                for k, v in sub_coeffs.items():
                    acc[k] = acc.get(k, 0.0) + v
                off_total += sub_off
            return acc, off_total
        if isinstance(e, SumExpression):
            # Reduction over an array-valued operand: not a single row.
            return None
        return None

    result = _extract(expr)
    if result is None:
        return None

    coeffs_dict, offset = result
    return {idx: val for idx, val in coeffs_dict.items() if idx < n_vars}, offset


class _LPData(tuple):
    """``(A_ub, b_ub, A_eq, b_eq, n_vars)`` plus a per-lowering memo of LP optima.

    A tuple, so every caller that unpacks five fields is unchanged. ``optima`` maps
    ``(maximize, c bytes, box bytes)`` to the oracle's result: the exact simplex is
    deterministic, so a repeated objective over the same polytope and box returns the
    same optimum (#1917: biofuel's 12048 mbigm LPs have 5929 distinct objectives).
    """

    optima: dict
    #: Built on first use by :func:`_component_sub_lp`.
    components: "Optional[_LPComponents]"
    #: ``(held, box, key)`` from :func:`_lp_box_memo`.
    box_memo: "Optional[tuple]"


def _mbigm_lp_components_enabled() -> bool:
    """Is #1917's per-component mbigm LP on? (``DISCOPT_MBIGM_LP_COMPONENTS``,
    default ON; see ``SolverTuning.mbigm_lp_components``)."""
    from discopt.solver_tuning import current as _tuning

    return bool(_tuning().mbigm_lp_components)


class _LPComponents:
    """Connected components of the LP relaxation's column-row graph (#1917).

    Two columns share a component when some linear row holds both, and a row
    belongs to the component of its columns. A row with no nonzero entry is in a
    component of its own that holds no column, so no sub-LP ever includes it.
    """

    __slots__ = ("col", "ub", "eq")

    def __init__(self, A_ub, A_eq, n_vars: int):
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components

        blocks = [sp.csr_matrix(A) for A in (A_ub, A_eq) if A is not None]
        m_ub = 0 if A_ub is None else int(A_ub.shape[0])
        rows = sp.vstack(blocks, format="coo") if blocks else sp.coo_matrix((0, n_vars))
        r = int(rows.shape[0])
        keep = rows.data != 0.0  # a stored zero links nothing
        graph = sp.coo_matrix(
            (np.ones(int(keep.sum())), (rows.col[keep], n_vars + rows.row[keep])),
            shape=(n_vars + r, n_vars + r),
        )
        _, label = connected_components(graph, directed=False)
        self.col = label[:n_vars]
        self.ub = label[n_vars : n_vars + m_ub]
        self.eq = label[n_vars + m_ub :]


def _component_sub_lp(lp_data: "_LPData", obj: np.ndarray, bounds_list: list) -> tuple:
    """The mbigm LP restricted to the components that ``obj`` touches (#1917).

    Returns ``(c, A_ub, b_ub, A_eq, b_eq, bounds)`` over the columns of those
    components and the rows among them, in the original order.

    Sound: the sub-LP drops rows and columns that ``obj`` does not weigh. Any
    point of the full LP restricts to a point of the sub-LP with the same
    objective, so the sub-LP optimum bounds the full one, and the M built from it
    is no smaller. When the dropped components are feasible the two optima are
    equal; when one is infeasible the full LP is infeasible, the model has no
    feasible point, and any M is valid.
    """
    comp = lp_data.components
    if comp is None:
        comp = lp_data.components = _LPComponents(lp_data[0], lp_data[2], lp_data[4])
    A_ub, b_ub, A_eq, b_eq, _n = lp_data
    support = np.flatnonzero(obj)
    if support.size == 0:
        # A constant body: nothing to restrict to, so solve the full LP as before.
        return (obj, A_ub, b_ub, A_eq, b_eq, bounds_list)
    touched = np.unique(comp.col[support])
    cols = np.flatnonzero(np.isin(comp.col, touched))
    if cols.size == comp.col.size:
        # Every column is touched (stranded_gas: one component holds 99.6 %), so
        # restricting would only copy the LP; solve exactly the full one.
        return (obj, A_ub, b_ub, A_eq, b_eq, bounds_list)
    sub_ub = sub_eq = None
    sb_ub = sb_eq = None
    if A_ub is not None:
        r = np.flatnonzero(np.isin(comp.ub, touched))
        sub_ub = A_ub[r][:, cols]
        sb_ub = np.asarray(b_ub, dtype=np.float64).ravel()[r]
    if A_eq is not None:
        r = np.flatnonzero(np.isin(comp.eq, touched))
        sub_eq = A_eq[r][:, cols]
        sb_eq = np.asarray(b_eq, dtype=np.float64).ravel()[r]
    return (
        np.asarray(obj, dtype=np.float64)[cols],
        sub_ub,
        sb_ub,
        sub_eq,
        sb_eq,
        [bounds_list[i] for i in cols],
    )


def _precompute_lp_relaxation(model: Model) -> tuple:
    """Precompute LP relaxation data from the model for MBM.

    Returns an :class:`_LPData` ``(A_ub, b_ub, A_eq, b_eq, n_vars)``; either
    matrix is ``None`` when the model has no such linear rows. The matrices are
    sparse CSR (#1917): the dense form was gigabytes on GDPlib's larger models.

    No ``except`` (#1917, CLAUDE.md §7): this used to swallow any exception and
    return ``None``, which silently replaced every LP-optimum M by its interval M.
    """
    from discopt._relax.obbt import _extract_linear_constraints

    data = _LPData(_extract_linear_constraints(model, sparse=True))
    data.optima = {}
    data.components = None
    data.box_memo = None
    return data


def _sumover_enabled() -> bool:
    """Is #1154 ``SumOverExpression`` support on? (``DISCOPT_GDP_SUMOVER``, default ON).

    Read only when a :class:`SumOverExpression` node is actually reached, so the
    flag costs nothing on any expression that does not contain one, and the ``=0``
    opt-out is byte-identical to the pre-#1154 walkers. Graduated default-ON by the
    §5 panel in ``docs/dev/issue-1154-gdp-sumover-panel-2026-09-04.md``.
    """
    from discopt.solver_tuning import current as _tuning

    return bool(_tuning().gdp_sumover)


def _sumover_terms(expr: Expression) -> list[Expression] | None:
    """``expr.terms`` when *expr* is an enabled ``SumOverExpression``, else ``None``.

    ``Σ[t1, …, tn]`` is treated by every walker in this module **exactly** as the
    left-folded chain ``t1 + … + tn`` — the desugaring the modeling layer could
    equally have produced. That equivalence is the whole contract; it is
    machine-checked per walker in ``python/tests/test_1154_gdp_sumover_hull.py``.
    """
    if not isinstance(expr, SumOverExpression):
        return None
    if not _sumover_enabled():
        return None
    return list(expr.terms)


class _BoundMemo:
    """#1565: per-call memo for :func:`_bound_expression` and :func:`_bound_error`.

    Both walks are pure functions of a node and the (unchanging, for the duration
    of one call) variable bounds, so a node's interval and endpoint errors are
    computed once and reused at every other parent that shares it. Without this,
    a DAG with shared subexpressions -- an OMLT reduced-space network, where each
    layer's activations feed every unit of the next layer -- is walked as its
    expanded *tree*, and ``_bound_error`` re-walks each node's subtree with
    ``_bound_expression`` several times on top. Measured on OMLT 2-input
    sigmoid nets: 15.0 s for one ``bound_expression_error`` on a 2,889-node DAG
    (148,206 tree nodes), and ``solve(time_limit=30)`` running 65 s on 25x3.

    Keyed by ``id(node)`` **with the node held alongside the value**, so no key
    can be recycled by a garbage-collected node while the memo is alive (the
    #1283/#1555 ``id()``-aliasing hazard). A memo must not outlive a change to any
    variable bound it read; every caller scopes one to a single pass over a fixed
    box.
    """

    __slots__ = ("bounds", "errors", "array_reductions", "read_parameters")

    def __init__(self, *, array_reductions: bool = False, read_parameters: bool = False) -> None:
        # Enclose a ``Parameter`` by its current value instead of ``(-inf, inf)``.
        # Opt-in: whatever rests on it is stale once the value changes, so the
        # caller must run again on every solve or call :func:`_pin_parameters`.
        self.read_parameters = read_parameters
        self.bounds: dict[int, tuple[Expression, tuple[float, float]]] = {}
        self.errors: dict[int, tuple[Expression, tuple[float, float]]] = {}
        # #1855: enclose ``dm.sum`` (``SumExpression``) and ``@``
        # (``MatMulExpression``) instead of answering ``(-inf, inf)``. Opt-in.
        # Also the functions and powers :func:`_bound_expression` has no rule of its
        # own for (:func:`_gdp_function_bounds`, :func:`_gdp_power_bounds`). Set
        # only by the GDP lowerings (:func:`_gdp_body_bounds`, :func:`_domain_gap`),
        # so the other callers of :func:`_bound_expression` (factorable
        # reformulation, OBBT) stay bound-neutral.
        self.array_reductions = array_reductions

    def put_bound(self, expr: Expression, res: tuple[float, float]) -> tuple[float, float]:
        self.bounds[id(expr)] = (expr, res)
        return res

    def put_error(self, expr: Expression, res: tuple[float, float]) -> tuple[float, float]:
        self.errors[id(expr)] = (expr, res)
        return res


def _bound_expression(
    expr: Expression,
    model: Model,
    memo: _BoundMemo | None = None,
) -> tuple[float, float]:
    """Compute interval bounds [lo, hi] for an expression via interval arithmetic.

    Traverses the expression DAG and propagates bounds from variable
    bounds through operations. Each distinct node is evaluated once per *memo*
    (a fresh one per call when omitted), so the cost is linear in DAG size
    (#1565). Pass a shared :class:`_BoundMemo` only across calls over the same
    variable box.

    Returns
    -------
    tuple of (float, float)
        (lower_bound, upper_bound) of the expression.
    """
    # The memo check and the ``memo.put_bound`` at every return live in this one
    # function, not a wrapper, so the recursion stays one Python frame per
    # expression level (a deep left-folded sum must not hit the recursion limit
    # at half the depth it used to).
    if memo is None:
        memo = _BoundMemo()
    hit = memo.bounds.get(id(expr))
    if hit is not None:
        return hit[1]
    if isinstance(expr, Variable):
        return memo.put_bound(expr, variable_range(expr))

    if isinstance(expr, Constant):
        val = float(np.min(expr.value))
        val_max = float(np.max(expr.value))
        return memo.put_bound(expr, (val, val_max))

    if memo.read_parameters:
        value = _parameter_value(expr)
        if value is not None and value.size and np.all(np.isfinite(value)):
            return memo.put_bound(expr, (float(np.min(value)), float(np.max(value))))

    if isinstance(expr, IndexExpression):
        base_lo, base_hi = _bound_expression(expr.base, model, memo)
        # For indexed expressions on variables, get tighter bounds
        if isinstance(expr.base, Variable):
            v = expr.base
            idx = expr.index
            lb_slice = v.lb[idx] if v.shape != () else v.lb
            ub_slice = v.ub[idx] if v.shape != () else v.ub
            lo = float(np.min(lb_slice))
            hi = float(np.max(ub_slice))
            return memo.put_bound(expr, (lo, hi))
        return memo.put_bound(expr, (base_lo, base_hi))

    terms = _sumover_terms(expr)
    if terms is not None:
        # Left-fold, exactly as the equivalent ``t1 + ... + tn`` BinaryOp chain
        # is folded by the ``BinaryOp`` "+" branch below. Infinities are handled
        # explicitly
        # rather than left to ``+``: an unbounded-below term and an unbounded-above
        # term in the same sum would make plain float addition produce NaN,
        # which reads as "no bound" nowhere and silently poisons the big-M.
        lo_total = 0.0
        hi_total = 0.0
        for term in terms:
            t_lo, t_hi = _bound_expression(term, model, memo)
            lo_total = -np.inf if (lo_total == -np.inf or t_lo == -np.inf) else lo_total + t_lo
            hi_total = np.inf if (hi_total == np.inf or t_hi == np.inf) else hi_total + t_hi
        return memo.put_bound(expr, (float(lo_total), float(hi_total)))

    if isinstance(expr, BinaryOp):
        left_lo, left_hi = _bound_expression(expr.left, model, memo)
        right_lo, right_hi = _bound_expression(expr.right, model, memo)

        if expr.op == "+":
            return memo.put_bound(expr, (left_lo + right_lo, left_hi + right_hi))
        elif expr.op == "-":
            return memo.put_bound(expr, (left_lo - right_hi, left_hi - right_lo))
        elif expr.op == "*":
            products = [
                left_lo * right_lo,
                left_lo * right_hi,
                left_hi * right_lo,
                left_hi * right_hi,
            ]
            return memo.put_bound(expr, (min(products), max(products)))
        elif expr.op == "/":
            if right_lo > 0 or right_hi < 0:
                # Divisor doesn't cross zero
                quotients = [
                    left_lo / right_lo,
                    left_lo / right_hi,
                    left_hi / right_lo,
                    left_hi / right_hi,
                ]
                return memo.put_bound(expr, (min(quotients), max(quotients)))
            return memo.put_bound(expr, (-np.inf, np.inf))
        elif expr.op == "**":
            powers = None
            if isinstance(expr.right, Constant):
                powers = np.asarray(expr.right.value, dtype=np.float64)
            elif memo.read_parameters and np.isfinite(right_lo) and np.isfinite(right_hi):
                # An exponent that is a Parameter reads as its value, as a Constant.
                powers = _parameter_value(expr.right)
            rest = memo.array_reductions
            if powers is None or not powers.size:
                both = (-np.inf, np.inf)
                if rest:
                    both = _gdp_power_bounds((left_lo, left_hi), (right_lo, right_hi), False)
                return memo.put_bound(expr, both)
            # An array holds one power per entry, and the interval must hold them all.
            ranges = [
                _fixed_power_bounds((left_lo, left_hi), float(p), rest) for p in np.unique(powers)
            ]
            return memo.put_bound(expr, (min(r[0] for r in ranges), max(r[1] for r in ranges)))

    if isinstance(expr, UnaryOp):
        arg_lo, arg_hi = _bound_expression(expr.operand, model, memo)
        if expr.op == "neg":
            return memo.put_bound(expr, (-arg_hi, -arg_lo))
        elif expr.op == "abs":
            vals = [abs(arg_lo), abs(arg_hi)]
            if arg_lo <= 0 <= arg_hi:
                return memo.put_bound(expr, (0.0, max(vals)))
            return memo.put_bound(expr, (min(vals), max(vals)))
        return memo.put_bound(expr, (-np.inf, np.inf))

    if isinstance(expr, FunctionCall):
        arg_lo, arg_hi = _bound_expression(expr.args[0], model, memo)
        if expr.func_name == "exp":
            lo = np.exp(arg_lo) if np.isfinite(arg_lo) else 0.0
            hi = np.exp(arg_hi) if np.isfinite(arg_hi) else np.inf
            return memo.put_bound(expr, (lo, hi))
        elif expr.func_name == "expm1":
            lo = np.expm1(arg_lo) if np.isfinite(arg_lo) else -1.0
            hi = np.expm1(arg_hi) if np.isfinite(arg_hi) else np.inf
            return memo.put_bound(expr, (lo, hi))
        elif expr.func_name == "log":
            lo = np.log(max(arg_lo, 1e-300)) if arg_lo > 0 else -np.inf
            hi = np.log(max(arg_hi, 1e-300)) if arg_hi > 0 else -np.inf
            return memo.put_bound(expr, (lo, hi))
        elif expr.func_name == "abs":
            vals = [abs(arg_lo), abs(arg_hi)]
            if arg_lo <= 0 <= arg_hi:
                return memo.put_bound(expr, (0.0, max(vals)))
            return memo.put_bound(expr, (min(vals), max(vals)))
        elif expr.func_name == "sqrt":
            lo = np.sqrt(max(arg_lo, 0.0))
            hi = np.sqrt(max(arg_hi, 0.0)) if np.isfinite(arg_hi) else np.inf
            return memo.put_bound(expr, (lo, hi))
        elif expr.func_name in ("sin", "cos"):
            # Conservative for trig
            return memo.put_bound(expr, (-1.0, 1.0))
        elif expr.func_name == "neg":
            return memo.put_bound(expr, (-arg_hi, -arg_lo))

        if memo.array_reductions:
            if len(expr.args) == 1 and (
                expr.func_name == "prod" or expr.func_name.startswith("norm")
            ):
                # A reduction: the range of its value depends on how many entries it has.
                from discopt._relax.convexity.interval_eval import evaluate_interval

                return memo.put_bound(expr, _outward(evaluate_interval(expr, model)))
            boxes = [_bound_expression(a, model, memo) for a in expr.args]
            return memo.put_bound(expr, _gdp_function_bounds(expr, boxes))

    if memo.array_reductions and isinstance(expr, (SumExpression, MatMulExpression)):
        return memo.put_bound(expr, _bound_array_reduction(expr, model, memo))

    # Fallback: unknown expression type
    return memo.put_bound(expr, (-np.inf, np.inf))


def _gdp_body_bounds(body: Expression, model: Model) -> tuple[float, float]:
    """The enclosure a GDP big-M rests on: :func:`_bound_expression` with the
    ``dm.sum`` / matmul rules on (#1855). Used by :func:`_compute_big_m` and by the
    user-M validation that must agree with it."""
    memo = _BoundMemo(array_reductions=True, read_parameters=True)
    return _bound_expression(body, model, memo)


def _parameter_value(expr: Expression) -> Optional[np.ndarray]:
    """The current value of a ``Parameter`` or of an element/slice of one, else ``None``."""
    from discopt.modeling.core import Parameter

    if isinstance(expr, Parameter):
        return np.asarray(expr.value, dtype=np.float64)
    if isinstance(expr, IndexExpression) and isinstance(expr.base, Parameter):
        return np.asarray(np.asarray(expr.base.value, dtype=np.float64)[expr.index])
    return None


def _pin_parameters(model: Model, bodies: Iterable[Expression]) -> None:
    """Record on ``model`` the value of every Parameter in ``bodies``.

    Called wherever a lowering writes a number into ``model`` that is valid only at
    the Parameters' current values (a big-M, a pretransformed bound row).
    ``Model.solve`` lowers again on every solve, but a model lowered once
    (``transformations``) keeps the number after ``p.value = ...``, and a big-M that
    has become too small cuts feasible points: it certified ``infeasible`` on a
    feasible model. ``Model.validate`` refuses a solve once a recorded value differs.
    """
    from discopt.modeling._piecewise import record_parameter_value
    from discopt.modeling.core import Parameter, _iter_model_leaves

    for leaf in _iter_model_leaves(*bodies):
        if isinstance(leaf, Parameter):
            record_parameter_value(model, leaf)


def _row_bodies(rows: Iterable[Any]) -> list[Expression]:
    """The body of every algebraic row in ``rows``, disjunct and indicator rows included."""
    out: list[Expression] = []
    stack: list[Any] = list(rows)
    while stack:
        c = stack.pop()
        if isinstance(c, Constraint):
            out.append(c.body)
        elif isinstance(c, _IndicatorConstraint):
            stack.append(c.constraint)
        elif isinstance(c, _DisjunctiveConstraint):
            stack.extend(item for d in c.disjuncts for item in d)
    return out


def _outward(box) -> tuple[float, float]:
    """An :class:`Interval` as a pair, with an undefined end read as unbounded."""
    lo, hi = float(np.min(box.lo)), float(np.max(box.hi))
    return (-np.inf if np.isnan(lo) else lo, np.inf if np.isnan(hi) else hi)


def _gdp_function_bounds(
    expr: FunctionCall, boxes: list[tuple[float, float]]
) -> tuple[float, float]:
    """The range of a function with no rule in :func:`_bound_expression`, from the
    outward-rounded interval library the convexity certificates use.

    ``boxes`` holds one interval per argument, enclosing every entry of an array
    argument. That is enough for a function applied entry by entry. An argument box that
    is empty or not a number stays unbounded.
    """
    from discopt._relax.convexity.interval import Interval
    from discopt._relax.convexity.interval_eval import function_interval

    if any(not lo <= hi for lo, hi in boxes):
        return (-np.inf, np.inf)
    box = function_interval(expr.func_name, [Interval.from_bounds(lo, hi) for lo, hi in boxes])
    return (-np.inf, np.inf) if box is None else _outward(box)


def _fixed_power_bounds(base: tuple[float, float], p: float, rest: bool) -> tuple[float, float]:
    """``b ** p`` for one known ``p`` and ``b`` in ``base``; ``rest``: also by the rules
    of :func:`_gdp_power_bounds`."""
    lo, hi = base
    if np.isfinite(p) and p == int(p) and p > 0:
        p_int = int(p)
        # #1520: float64 power, so an overflow is a signed inf (a valid, looser
        # endpoint) rather than Python's OverflowError.
        with np.errstate(over="ignore"):
            vals = [float(np.float64(lo) ** p_int), float(np.float64(hi) ** p_int)]
        if p_int % 2 == 0 and lo < 0 < hi:
            # Even power over a base that straddles 0: x^p is not monotone here --
            # its interior minimum is at x=0 (value 0), which the endpoint
            # evaluations miss. The rigorous range is [0, max(lb^p, ub^p)]
            # (C-34/FR-1). This generalizes the p==2 case that previously handled
            # only the quadratic straddle; p>=4 formerly fell to the endpoint-only
            # path below and under-approximated the range -> invalid box -> false
            # certified optimum.
            return 0.0, max(vals)
        # Odd power (monotone on any interval) or one-signed even power (monotone on
        # that interval): the range is spanned by the endpoints.
        return min(vals), max(vals)
    frac = _fractional_power_bounds(lo, hi, p)
    if frac is not None:
        return frac
    return _gdp_power_bounds(base, (p, p), True) if rest else (-np.inf, np.inf)


def _gdp_power_bounds(
    base: tuple[float, float], exponent: tuple[float, float], fixed: bool
) -> tuple[float, float]:
    """``b ** p`` where :func:`_bound_expression` has no rule: a negative integer
    exponent on a base that keeps clear of 0, or any exponent on a positive base
    (``b ** p = exp(p log b)``). Unbounded otherwise. ``fixed``: the exponent is one
    known number, not a range."""
    from discopt._relax.convexity import interval as iv

    unbounded = (-np.inf, np.inf)
    if not (base[0] <= base[1] and exponent[0] <= exponent[1]):
        return unbounded
    b = iv.Interval.from_bounds(*base)
    if fixed and exponent[0] == exponent[1]:
        p = exponent[0]
        if np.isfinite(p) and p == int(p) and p <= 0:
            if p == 0:
                return (1.0, 1.0)
            if base[0] <= 0.0 <= base[1]:
                return unbounded
            return _outward(iv.Interval.point(1.0) / b ** int(-p))
    if base[0] > 0.0:
        return _outward(iv.exp(iv.Interval.from_bounds(*exponent) * iv.log(b)))
    return unbounded


def _interval_mul(a_lo: float, a_hi: float, b_lo: float, b_hi: float) -> tuple[float, float]:
    """``[a] * [b]`` with ``0 * inf = 0`` (a zero endpoint times an unbounded one
    contributes 0, never NaN, which would compare False and poison a min/max)."""
    with np.errstate(invalid="ignore"):
        prods = np.array([a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi])
    prods = np.where(np.isnan(prods), 0.0, prods)
    return float(prods.min()), float(prods.max())


def _bound_array_reduction(expr: Expression, model: Model, memo: _BoundMemo) -> tuple[float, float]:
    """#1855: a scalar enclosure of every entry of ``dm.sum(u)`` / ``A @ B``.

    Every enclosure in :func:`_bound_expression` is one interval holding *every*
    entry of an array-valued node, so an entry of a reduction that adds ``k``
    entries of ``u`` lies in ``k * [lo(u), hi(u)]``. A matmul entry adds ``k``
    products of an ``A`` entry and a ``B`` entry, so it lies in ``k * ([A] * [B])``;
    when one factor is a ``Constant`` its signs are known per entry and the
    enclosure is the exact interval dot product with the other factor's interval,
    taken over every row/column. ``(-inf, inf)`` when a shape cannot be determined
    statically (sound: the caller refuses).
    """
    from discopt.ro.formulations._common import _shape_of

    if isinstance(expr, SumExpression):
        lo, hi = _bound_expression(expr.operand, model, memo)
        s_in, s_out = _shape_of(expr.operand), _shape_of(expr)
        if s_in is None or s_out is None:
            return (-np.inf, np.inf)
        n_out = int(np.prod(s_out, dtype=np.int64))
        k = int(np.prod(s_in, dtype=np.int64)) // n_out if n_out else 0
        if k == 0:
            return (0.0, 0.0)
        return (k * lo, k * hi)

    assert isinstance(expr, MatMulExpression)  # the caller dispatches only these two
    sl, sr = _shape_of(expr.left), _shape_of(expr.right)
    if sl is None or sr is None or not (1 <= len(sl) <= 2 and 1 <= len(sr) <= 2):
        return (-np.inf, np.inf)
    if sl[-1] != sr[0]:
        return (-np.inf, np.inf)
    k = int(sl[-1])
    if k == 0:
        return (0.0, 0.0)
    l_lo, l_hi = _bound_expression(expr.left, model, memo)
    r_lo, r_hi = _bound_expression(expr.right, model, memo)
    for const, (o_lo, o_hi), left in (
        (expr.left, (r_lo, r_hi), True),
        (expr.right, (l_lo, l_hi), False),
    ):
        if not isinstance(const, Constant):
            continue
        C = np.asarray(const.value, dtype=np.float64)
        # Dot products along the contracted axis: rows of a left constant
        # (``C @ u``: axis -1), columns of a right one (``u @ C``: axis 0).
        C2 = (
            (C.reshape(1, -1) if C.ndim == 1 else C)
            if left
            else (C.reshape(-1, 1) if C.ndim == 1 else C)
        )
        axis = 1 if left else 0
        with np.errstate(invalid="ignore"):
            a = np.where(C2 == 0.0, 0.0, C2 * o_lo)
            b = np.where(C2 == 0.0, 0.0, C2 * o_hi)
        row_lo = np.minimum(a, b).sum(axis=axis)
        row_hi = np.maximum(a, b).sum(axis=axis)
        return (float(np.min(row_lo)), float(np.max(row_hi)))
    p_lo, p_hi = _interval_mul(l_lo, l_hi, r_lo, r_hi)
    return (k * p_lo, k * p_hi)


def _fractional_power_bounds(lo: float, hi: float, p: float) -> tuple[float, float] | None:
    """#1767: enclosure of ``x**p`` for a constant non-integer exponent *p* over a
    base enclosure ``[lo, hi]``, or ``None`` to decline.

    A real power with a non-integer exponent is defined only for ``x >= 0``, so a
    base enclosure that reaches below 0 is declined (the caller answers
    ``(-inf, inf)`` and the big-M refuses loudly). On ``[lo, hi]`` with ``lo >= 0``
    the function is monotone -- increasing for ``p > 0``, decreasing for ``p < 0``
    -- so the range is spanned by the endpoint powers. ``0**p`` for ``p < 0`` and
    ``inf**p`` for ``p > 0`` evaluate to ``inf``, so those endpoints stay unbounded.
    Integer exponents are not handled here (the ``**`` branch owns them).
    """
    if not np.isfinite(p) or p == int(p):
        return None
    if not (lo >= 0.0 and lo <= hi) or np.isnan(hi):
        return None
    with np.errstate(over="ignore", divide="ignore"):
        a = float(np.float64(lo) ** p)
        b = float(np.float64(hi) ** p)
    return (min(a, b), max(a, b))


def _fractional_power_slope(v: float, err: float, p: float) -> float:
    """Largest ``|d/dx x**p| = |p| x**(p-1)`` over ``[v - err, v + err]``.

    The slope is monotone in ``x`` on ``x > 0``, so its maximum is at one end of the
    ball. If the ball reaches ``x <= 0`` (where the slope is unbounded for
    ``p < 1`` and the power undefined below 0) or ``v`` is infinite, the slope is
    ``inf``; :func:`_mul0` still turns a zero *err* into zero propagated error.
    """
    if err == 0.0:
        return 0.0
    left = v - err
    if not (np.isfinite(v) and left > 0.0):
        return float(np.inf)
    with np.errstate(over="ignore"):
        s = abs(p) * max(np.float64(left) ** (p - 1.0), np.float64(v + err) ** (p - 1.0))
    return float(s)


def bound_expression_error(
    expr: Expression, model: Model, memo: _BoundMemo | None = None
) -> tuple[float, float]:
    """#1397: upper bounds on the floating-point error in each of
    :func:`_bound_expression`'s two endpoints for *expr*, as ``(err_lo, err_hi)``.

    :func:`_bound_expression` is plain ``float`` interval arithmetic with **no
    outward rounding**, so its ``lo`` is not a rigorous under-estimate of the true
    infimum and its ``hi`` is not a rigorous over-estimate of the supremum. That is
    harmless where the interval is only used to *size* something (a big-M, a
    heuristic width) but not where a caller reads a *sign* off it: comparing ``lo``
    against an absolute margin such as ``factorable_reform._ZERO_MARGIN`` (1e-9)
    silently assumes the endpoint is exact, and one ulp of a 1e17 sum is 16.0 --
    ten orders of magnitude past the margin. The true infimum is no less than
    ``lo - err_lo`` and the true supremum no more than ``hi + err_hi``.

    This walks the same DAG with the same operator dispatch and propagates a
    first-order bound: each node contributes a few ulps of its own endpoint, plus
    its operands' errors scaled by the node's local sensitivity -- ``|b|`` and
    ``|a|`` for a product ``a*b``, ``1/|b|`` and ``|a|/b^2`` for ``a/b``,
    ``p|v|^(p-1)`` for an integer power (the largest slope over the base's error
    ball for a non-integer power on a nonnegative base, #1767), ``|f'|`` for a
    monotone unary function.
    Because ``_bound_expression`` picks each endpoint from a specific operand
    corner, the error is tracked **per endpoint** rather than as one scalar: a
    denominator ``0.01 + x`` with ``x.ub = +inf`` has an exact lower endpoint and an
    infinite upper one, and collapsing the two would refuse a perfectly sound
    sign inference. (Measured: doing so lost 92 of 303 denominator clears on the
    in-repo corpus, three ``heatexch_gen*`` instances going to zero.)

    A node whose sensitivity this cannot bound -- an unknown call, a non-integer
    power on a base that can be negative, a non-sign-definite quotient -- yields
    ``inf`` for the affected endpoint, which makes a caller's sign test on that
    endpoint fail: the inference is refused rather than guessed at (CLAUDE.md §3).

    The bound is deliberately loose. Every caller uses it to *widen* a refusal
    threshold, so an over-estimate costs only the strength of an optional rewrite
    while an under-estimate costs soundness.

    Linear in DAG size: each node's error and interval are computed once per
    *memo* (#1565). A caller making several calls over one variable box may pass
    one shared :class:`_BoundMemo` to reuse work across them.
    """
    return _bound_error(expr, model, memo)


#: ``ROUNDOFF_OPS`` ulps per node: ``_bound_expression`` evaluates up to four
#: products/quotients and a min/max at one node, so a single ulp under-counts.
#: Same constant as :func:`~discopt._relax._numeric.roundoff_slack`.
_ERR_UNIT = ROUNDOFF_OPS * FLOAT_EPS


def _mul0(a: float, b: float) -> float:
    """``a * b`` with ``0 * inf == 0``: a zero sensitivity transmits no error, and
    plain float multiplication would make it NaN (which compares False everywhere
    and would silently *pass* a sign test)."""
    if a == 0.0 or b == 0.0:
        return 0.0
    return a * b


def _corner_err(val: float, err: float) -> float:
    """Local round-off of an endpoint plus the propagated error reaching it."""
    return err + _ERR_UNIT * abs(val)


def _pick_err(target: float, corners) -> float:
    """Error of whichever corner value ``_bound_expression`` selected for *target*.

    ``max`` over ties, and over *all* corners when float comparison matches none of
    them (an ``inf`` endpoint), so an unmatched endpoint is never given a smaller
    error than the corners it was chosen from.
    """
    matched = [e for v, e in corners if v == target]
    return float(max(matched) if matched else max((e for _, e in corners), default=np.inf))


def _bound_error(
    expr: Expression, model: Model, memo: _BoundMemo | None = None
) -> tuple[float, float]:
    # Operand errors and every interval come from *memo*, so no subtree is
    # re-walked (#1565); one frame per level, as in :func:`_bound_expression`.
    if memo is None:
        memo = _BoundMemo()
    hit = memo.errors.get(id(expr))
    if hit is not None:
        return hit[1]
    if isinstance(expr, (Variable, Constant, IndexExpression)):
        # Declared bounds and literals are exact floats: no arithmetic happened.
        return memo.put_error(expr, (0.0, 0.0))

    terms = _sumover_terms(expr)
    if terms is not None:
        # Left-fold of ``t1 + ... + tn``: lo endpoints add, hi endpoints add.
        e_lo = e_hi = 0.0
        for term in terms:
            t_elo, t_ehi = _bound_error(term, model, memo)
            e_lo += t_elo
            e_hi += t_ehi
        lo, hi = _bound_expression(expr, model, memo)
        return memo.put_error(expr, (_corner_err(lo, e_lo), _corner_err(hi, e_hi)))

    if isinstance(expr, BinaryOp):
        el_lo, el_hi = _bound_error(expr.left, model, memo)
        er_lo, er_hi = _bound_error(expr.right, model, memo)
        l_lo, l_hi = _bound_expression(expr.left, model, memo)
        r_lo, r_hi = _bound_expression(expr.right, model, memo)
        lo, hi = _bound_expression(expr, model, memo)

        if expr.op == "+":
            return memo.put_error(
                expr, (_corner_err(lo, el_lo + er_lo), _corner_err(hi, el_hi + er_hi))
            )
        if expr.op == "-":
            # lo = l_lo - r_hi, hi = l_hi - r_lo.
            return memo.put_error(
                expr, (_corner_err(lo, el_lo + er_hi), _corner_err(hi, el_hi + er_lo))
            )
        if expr.op in ("*", "/"):
            # ``_bound_expression`` takes min/max over the four corner combinations,
            # so each endpoint inherits the error of whichever corner attained it.
            corners: list[tuple[float, float]] = []
            for a, ea in ((l_lo, el_lo), (l_hi, el_hi)):
                for b, eb in ((r_lo, er_lo), (r_hi, er_hi)):
                    if expr.op == "*":
                        corners.append((a * b, _mul0(abs(b), ea) + _mul0(abs(a), eb)))
                    else:
                        if not (r_lo > 0 or r_hi < 0):
                            return memo.put_error(
                                expr, (np.inf, np.inf)
                            )  # matches the (-inf, inf) branch
                        ab = abs(b)
                        corners.append((a / b, ea / ab + _mul0(abs(a), eb) / (ab * ab)))
            return memo.put_error(
                expr,
                (
                    (
                        _corner_err(lo, _pick_err(lo, corners)),
                        _corner_err(hi, _pick_err(hi, corners)),
                    )
                ),
            )
        if expr.op == "**" and is_scalar_constant(expr.right):
            p = float(expr.right.value)
            if p == int(p) and p > 0:
                p_int = int(p)
                # As in ``_bound_expression``: overflow to inf, not OverflowError.
                with np.errstate(over="ignore"):
                    slope_lo = float(p_int * abs(np.float64(l_lo)) ** (p_int - 1))
                    slope_hi = float(p_int * abs(np.float64(l_hi)) ** (p_int - 1))
                    pow_lo = float(np.float64(l_lo) ** p_int)
                    pow_hi = float(np.float64(l_hi) ** p_int)
                if p_int % 2 == 0 and l_lo < 0 < l_hi:
                    # ``(0.0, max(lb**p, ub**p))``: the lower endpoint is the exact
                    # literal 0.0, so only the upper one carries error.
                    e_up = max(_mul0(slope_lo, el_lo), _mul0(slope_hi, el_hi))
                    return memo.put_error(expr, (0.0, _corner_err(hi, e_up)))
                vals = (
                    (pow_lo, _mul0(slope_lo, el_lo)),
                    (pow_hi, _mul0(slope_hi, el_hi)),
                )
                return memo.put_error(
                    expr,
                    (
                        (
                            _corner_err(lo, _pick_err(lo, vals)),
                            _corner_err(hi, _pick_err(hi, vals)),
                        )
                    ),
                )
            if _fractional_power_bounds(l_lo, l_hi, p) is not None:
                # #1767: ``x**p`` is monotone on the nonnegative base enclosure, so
                # each result endpoint is the power of one base endpoint. Its error
                # is that base endpoint's error times the *largest* slope over the
                # base's error ball (mean value theorem), not the slope at the
                # endpoint: for 0 < p < 1 the slope grows toward 0, so the
                # first-order slope at the endpoint would under-count.
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    vals = (
                        (
                            float(np.float64(l_lo) ** p),
                            _mul0(_fractional_power_slope(l_lo, el_lo, p), el_lo),
                        ),
                        (
                            float(np.float64(l_hi) ** p),
                            _mul0(_fractional_power_slope(l_hi, el_hi, p), el_hi),
                        ),
                    )
                return memo.put_error(
                    expr,
                    (
                        _corner_err(lo, _pick_err(lo, vals)),
                        _corner_err(hi, _pick_err(hi, vals)),
                    ),
                )
        return memo.put_error(expr, (np.inf, np.inf))

    if isinstance(expr, UnaryOp):
        e_lo, e_hi = _bound_error(expr.operand, model, memo)
        if expr.op == "neg":
            return memo.put_error(expr, (e_hi, e_lo))  # lo = -arg_hi, hi = -arg_lo
        if expr.op == "abs":
            return memo.put_error(expr, (_abs_error(expr.operand, model, e_lo, e_hi, memo)))
        return memo.put_error(expr, (np.inf, np.inf))

    if isinstance(expr, FunctionCall):
        e_lo, e_hi = _bound_error(expr.args[0], model, memo)
        a_lo, a_hi = _bound_expression(expr.args[0], model, memo)
        lo, hi = _bound_expression(expr, model, memo)
        name = expr.func_name
        if name == "neg":
            return memo.put_error(expr, (e_hi, e_lo))
        if name == "abs":
            return memo.put_error(expr, (_abs_error(expr.args[0], model, e_lo, e_hi, memo)))
        if name in ("sin", "cos"):
            # ``_bound_expression`` returns the exact literal interval (-1, 1)
            # regardless of the argument, so no argument error reaches it.
            return memo.put_error(expr, (0.0, 0.0))
        if name in _MONOTONE_SLOPE:
            # All of these are monotone increasing, so endpoints map to endpoints and
            # the local sensitivity is |f'| at that endpoint.
            d_lo, d_hi = _MONOTONE_SLOPE[name](a_lo, a_hi)
            return memo.put_error(
                expr, (_corner_err(lo, _mul0(d_lo, e_lo)), _corner_err(hi, _mul0(d_hi, e_hi)))
            )
        return memo.put_error(expr, (np.inf, np.inf))

    return memo.put_error(expr, (np.inf, np.inf))


def _abs_error(
    operand: Expression, model: Model, e_lo: float, e_hi: float, memo: _BoundMemo
) -> tuple[float, float]:
    """``|u|``: on a straddling interval the lower endpoint is the exact literal
    0.0; otherwise both endpoints are ``|`` of an operand endpoint, so the error
    can arrive from either side."""
    a_lo, a_hi = _bound_expression(operand, model, memo)
    worst = max(e_lo, e_hi)
    if a_lo <= 0 <= a_hi:
        return 0.0, worst
    return worst, worst


def _slope_exp(a_lo: float, a_hi: float) -> tuple[float, float]:
    # f' = exp, evaluated at each endpoint; matches the branch's own clamping.
    lo = float(np.exp(a_lo)) if np.isfinite(a_lo) else 0.0
    hi = float(np.exp(a_hi)) if np.isfinite(a_hi) else np.inf
    return lo, hi


def _slope_log(a_lo: float, a_hi: float) -> tuple[float, float]:
    # f' = 1/x on x > 0; the branch returns -inf where the endpoint is <= 0, and
    # an infinite endpoint carries no usable sensitivity.
    lo = 1.0 / a_lo if a_lo > 0 else np.inf
    hi = 1.0 / a_hi if a_hi > 0 else np.inf
    return lo, hi


def _slope_sqrt(a_lo: float, a_hi: float) -> tuple[float, float]:
    # f' = 1/(2*sqrt(x)); the branch clamps a negative endpoint to 0, where the
    # slope is unbounded.
    lo = 1.0 / (2.0 * np.sqrt(a_lo)) if a_lo > 0 else np.inf
    hi = 1.0 / (2.0 * np.sqrt(a_hi)) if a_hi > 0 else np.inf
    return float(lo), float(hi)


_MONOTONE_SLOPE = {"exp": _slope_exp, "expm1": _slope_exp, "log": _slope_log, "sqrt": _slope_sqrt}


# ── Indicator constraint reformulation ──


def _binary_multiplication_rows(
    con: Constraint, on: Expression, model: Model, name: Optional[str]
) -> list[Constraint]:
    """``body (sense) 0`` enforced where ``on`` is 1 and vacuous where it is 0:
    ``body * on (sense) 0`` (#1775 G2.5, Pyomo ``gdp.binary_multiplication``).

    Exact for a binary ``on``, with no bound on ``body`` needed. Like big-M it
    keeps ``body`` in the model at every point, so a body undefined on part of
    the box is refused the same way (#1779).
    """
    gap = _domain_gap(con.body, model)
    if gap is not None:
        raise _domain_gap_error(con, gap, "binary multiplication")
    _pin_domain_parameters(con.body, model)
    try:
        held = _held_while_off(con.body, on, model)
    except _NoValueAnywhere:
        return _never_on(on, name)
    body = con.body if held is None else held[0]
    return [Constraint(body=body * on, sense=con.sense, rhs=0.0, name=name)]


def _reformulate_indicator(
    ic: _IndicatorConstraint,
    model: Model,
    lp_data: tuple | None = None,
    multiply: bool = False,
    disagg: Optional[_ArgumentDisaggregator] = None,
) -> list[Constraint]:
    """Reformulate an indicator constraint to big-M constraints.

    ``if indicator == active_value then constraint`` becomes:
    - For ``body <= 0``: ``body <= M * (1 - indicator)``
      i.e. ``body - M*(1-indicator) <= 0``
    - For ``body >= 0``: ``body >= -M * (1 - indicator)``
      i.e. ``body + M*(1-indicator) >= 0``
    - For ``body == 0``: both ``<=`` and ``>=`` reformulations

    When ``active_value == 0``, the logic flips: we use ``M * indicator``
    instead of ``M * (1 - indicator)``.

    ``multiply`` (#1775 G2.5) emits ``body * y (sense) 0`` instead -- or
    ``body * (1 - y)`` when ``active_value == 0`` -- with no big-M.

    ``disagg`` splits a row with no finite M of its own (:class:`_ArgumentDisaggregator`);
    the active region is every row sharing this row's indicator and active value.
    """
    con = ic.constraint
    y = ic.indicator
    if multiply:
        on = y if ic.active_value == 1 else _wrap(1.0) - y
        return _binary_multiplication_rows(con, on, model, con.name)
    result: list[Constraint] = []
    for piece in _big_m_pieces(
        con, lambda: disagg.indicator_rows(ic) if disagg else [], disagg, model
    ):
        if lp_data is not None:
            M = _compute_big_m_lp(piece, model, lp_data)
        else:
            M = _compute_big_m(piece, model)

        if ic.active_value == 1:
            # When y=1 constraint is active; when y=0, relaxed by M
            on, off = y, _wrap(1.0) - y
        else:
            # When y=0 constraint is active; when y=1, relaxed by M
            on, off = _wrap(1.0) - y, y
        result.extend(_big_m_rows(piece, on, off, M, model, piece.name))
    return result


def _big_m_rows(
    con: Constraint, on: Expression, off: Expression, M: float, model: Model, name: Optional[str]
) -> list[Constraint]:
    """``con`` where ``on`` is 1, relaxed by ``M * off`` (``off`` is ``1 - on``): ``body <=
    M * off`` for ``<=``, ``body >= -M * off`` for ``>=``, both for ``==`` (named
    ``name_le`` / ``name_ge``). ``M`` covers the row's own body. One that
    :func:`_held_while_off` changes needs an M for what it is while off as well: a
    user's M says nothing about that."""
    body = con.body
    try:
        held = _held_while_off(body, on, model)
    except _NoValueAnywhere:
        return _never_on(on, name)
    if held is not None:
        body, at_rest = held
        M = max(M, _compute_big_m(Constraint(at_rest, con.sense, con.rhs, con.name), model))
    deactivation = _wrap(M) * off
    if con.sense == "<=":
        # body <= M*(1-y) => body - M*(1-y) <= 0
        return [Constraint(body=body - deactivation, sense="<=", rhs=0.0, name=name)]
    if con.sense == ">=":
        # body >= -M*(1-y) => body + M*(1-y) >= 0
        return [Constraint(body=body + deactivation, sense=">=", rhs=0.0, name=name)]
    if con.sense == "==":
        # body == 0 when active => -M*(1-y) <= body <= M*(1-y)
        return [
            Constraint(
                body=body - deactivation,
                sense="<=",
                rhs=0.0,
                name=f"{name}_le" if name else None,
            ),
            Constraint(
                body=body + deactivation,
                sense=">=",
                rhs=0.0,
                name=f"{name}_ge" if name else None,
            ),
        ]
    return []


# ── Disjunctive constraint reformulation ──


def _reformulate_disjunction(
    dc: _DisjunctiveConstraint,
    model: Model,
    add_aux_binary,
    lp_data: tuple | None = None,
    selectors: Optional[list[Variable]] = None,
    pretransform: bool = False,
    multiply: bool = False,
    user_ms: Optional[dict[tuple[int, int, int], float]] = None,
    disagg: Optional[_ArgumentDisaggregator] = None,
) -> tuple[list[Variable], list[Constraint]]:
    """Reformulate a disjunction via big-M (or, with ``multiply``, by binary
    multiplication: step 2 becomes ``g_j(x) * y_k <= 0``, #1775 G2.5).

    ``user_ms`` maps a row's position ``(id(disjunction), disjunct, row)`` to a
    user M (#1775 G2.6, already validated by
    :func:`discopt.gdp.user_big_m.resolve_user_big_ms`), used in place of the
    computed M for that row and for the rows of nested disjunctions.

    ``disagg`` splits a row with no finite M of its own
    (:class:`_ArgumentDisaggregator`), over its disjunct's rows.

    For ``either_or([[g1<=0, g2<=0], [h1<=0, h2<=0]])``:
    1. Introduce binary selectors y_0, y_1 with y_0 + y_1 == 1
    2. For each disjunct k and constraint j in disjunct k:
       g_j(x) <= M_j * (1 - y_k)

    ``selectors`` (#1775 G1.1) are the disjunction's own indicator columns, read
    by the user through ``_DisjunctiveConstraint.indicators``. They are used in
    place of generated selectors, and step 1 is skipped: the model already
    carries their ``exactly(1)`` row.

    Under OR semantics (#1775 G1.4) step 1 is ``sum_k y_k >= 1``.

    Returns new variables and constraints.
    """
    _require_supported_semantics(dc, _BIG_M_SEMANTICS)
    n_disjuncts = len(dc.disjuncts)
    new_vars = []
    new_cons = []

    if selectors is not None:
        if len(selectors) != n_disjuncts:
            raise ValueError(
                f"big-M of disjunction {dc.name or 'anon'!r}: {len(selectors)} selectors "
                f"for {n_disjuncts} disjuncts."
            )
        selectors = list(selectors)
    else:
        # Create selector binaries
        selectors = []
        for k in range(n_disjuncts):
            y_k = add_aux_binary(f"disj_{dc.name or 'anon'}_{k}")
            selectors.append(y_k)
            new_vars.append(y_k)

        # Sum of selectors == 1 (exactly one disjunct active)
        if n_disjuncts == 2:
            sum_expr = selectors[0] + selectors[1]
        else:
            sum_expr = selectors[0]
            for k in range(1, n_disjuncts):
                sum_expr = sum_expr + selectors[k]

        new_cons.append(
            Constraint(
                body=sum_expr - _wrap(1.0),
                sense=">=" if _is_or(dc) else "==",
                rhs=0.0,
                name=f"_gdp_select_{dc.name}" if dc.name else None,
            )
        )

    # #1775 G2.4: univariate rows of a SELECT_ONE disjunction without nesting become
    # gdp.bound_pretransformation's bound rows on these selectors (``pretransform``,
    # set only under DISCOPT_GDP_BOUND_PRETRANSFORM); the rows they replace are
    # skipped below.
    # A disjunction carrying user big-M values (#1775 G2.6) is left to them: the user
    # chose those Ms, and G2.6's certificate guard is built around their use.
    dropped: list[set[int]] = [set() for _ in dc.disjuncts]
    if (
        pretransform
        and not _is_or(dc)
        and dc.big_m is None
        and not any(isinstance(it, _DisjunctiveConstraint) for d in dc.disjuncts for it in d)
    ):
        from discopt.gdp.bound_pretransform import pretransform_disjunction

        dropped = pretransform_disjunction(dc.disjuncts, selectors, model, new_cons)

    # Big-M reformulation for each constraint in each disjunct
    for k, disjunct in enumerate(dc.disjuncts):
        y_k = selectors[k]
        for j, item in enumerate(disjunct):
            if id(item) in dropped[k]:
                continue
            # Handle nested disjunctions
            if isinstance(item, _DisjunctiveConstraint):
                inner_vars, inner_cons = _reformulate_disjunction_nested(
                    item,
                    model,
                    add_aux_binary,
                    parent_selector=y_k,
                    multiply=multiply,
                    user_ms=user_ms,
                    disagg=disagg,
                )
                new_vars.extend(inner_vars)
                new_cons.extend(inner_cons)
                continue

            con = item
            if multiply:
                new_cons.extend(
                    _binary_multiplication_rows(
                        con, y_k, model, f"_gdp_{dc.name}_d{k}_c{j}" if dc.name else None
                    )
                )
                continue
            # A user M (#1775 G2.6) is the row's own: it is never split.
            pieces = (
                [con]
                if user_ms is not None and (id(dc), k, j) in user_ms
                else _big_m_pieces(con, functools.partial(list, disjunct), disagg, model)
            )
            base = f"_gdp_{dc.name}_d{k}_c{j}" if dc.name else None
            for i, piece in enumerate(pieces):
                if piece is con and user_ms is not None and (id(dc), k, j) in user_ms:
                    M = user_ms[(id(dc), k, j)]
                elif lp_data is not None:
                    M = _compute_big_m_lp(piece, model, lp_data)
                else:
                    M = _compute_big_m(piece, model)
                name = base if i == 0 or base is None else f"{base}_arg{i - 1}"
                new_cons.extend(_big_m_rows(piece, y_k, _wrap(1.0) - y_k, M, model, name))

    return new_vars, new_cons


def _reformulate_disjunction_simplex(
    dc: _DisjunctiveConstraint,
    model: Model,
    add_weight,
    index: int,
) -> tuple[list[Variable], list[Constraint]]:
    """Reformulate a disjunction with the exact continuous lowering of #1182.

    Thin adapter over :func:`discopt._relax.simplex_lowering.
    lower_disjunction_simplex`: the mathematics, the refusals and the size
    accounting live there. The record is appended to ``model._simplex_lowerings``
    so the four size quantities of #1182 requirement 4 stay inspectable after
    the pass, and so a caller can see which disjunctions became witnesses rather
    than selectors.

    ``new_vars`` is returned empty on purpose: the weight variables are already
    registered on ``model`` by ``add_weight`` (as ``_add_aux_binary`` does for
    selectors), and the caller uses the returned list only for logging.
    """
    from discopt._relax.simplex_lowering import (
        SimplexLoweringRefused,
        lower_disjunction_simplex,
    )

    # #1779: Theorem 1's row ``sum_j lam_j p_j(x) <= 0`` keeps every predicate in
    # the model at every point, so a predicate undefined on part of the box
    # imposes its domain on the other disjuncts exactly as a big-M row does.
    for disjunct in dc.disjuncts:
        for item in disjunct:
            if isinstance(item, Constraint):
                gap = _domain_gap(item.body, model)
                if gap is not None:
                    err = _domain_gap_error(item, gap, "the simplex lowering")
                    raise SimplexLoweringRefused(str(err))
                _pin_domain_parameters(item.body, model)

    record, rows = lower_disjunction_simplex(dc, add_weight, index=index)
    model._simplex_lowerings.append(record)
    return [], rows


def _reformulate_disjunction_nested(
    dc: _DisjunctiveConstraint,
    model: Model,
    add_aux_binary,
    parent_selector,
    multiply: bool = False,
    user_ms: Optional[dict[tuple[int, int, int], float]] = None,
    disagg: Optional[_ArgumentDisaggregator] = None,
) -> tuple[list[Variable], list[Constraint]]:
    """Reformulate a nested disjunction linked to a parent selector.

    ``multiply`` (#1775 G2.5) emits the binary-multiplication rows of
    :func:`_binary_multiplication_rows` on the inner selectors instead of big-M:
    an inner selector is at most its parent, so it is 1 only when the parent is.

    When parent_selector = 0, all inner selectors must be 0.
    When parent_selector = 1, exactly one inner selector must be 1 -- or, under
    OR semantics (#1775 G1.4), at least one: ``sum_k y_k >= parent`` together
    with ``y_k <= parent`` for each ``k``.
    """
    _require_supported_semantics(dc, _BIG_M_SEMANTICS)
    n_disjuncts = len(dc.disjuncts)
    new_vars = []
    new_cons = []

    # Create inner selector binaries
    selectors = []
    for k in range(n_disjuncts):
        y_k = add_aux_binary(f"nested_{dc.name or 'anon'}_{k}")
        selectors.append(y_k)
        new_vars.append(y_k)

    # sum(inner selectors) == parent_selector
    sum_expr = selectors[0]
    for k in range(1, n_disjuncts):
        sum_expr = sum_expr + selectors[k]

    new_cons.append(
        Constraint(
            body=sum_expr - parent_selector,
            sense=">=" if _is_or(dc) else "==",
            rhs=0.0,
            name=f"_gdp_nested_select_{dc.name}" if dc.name else None,
        )
    )
    if _is_or(dc):
        new_cons.extend(
            Constraint(body=y_k - parent_selector, sense="<=", rhs=0.0) for y_k in selectors
        )

    # Big-M for each inner constraint
    for k, disjunct in enumerate(dc.disjuncts):
        y_k = selectors[k]
        for j, item in enumerate(disjunct):
            if isinstance(item, _DisjunctiveConstraint):
                # Recursive nesting
                inner_vars, inner_cons = _reformulate_disjunction_nested(
                    item,
                    model,
                    add_aux_binary,
                    parent_selector=y_k,
                    multiply=multiply,
                    user_ms=user_ms,
                    disagg=disagg,
                )
                new_vars.extend(inner_vars)
                new_cons.extend(inner_cons)
                continue

            con = item
            if multiply:
                new_cons.extend(
                    _binary_multiplication_rows(
                        con, y_k, model, f"_gdp_nested_{dc.name}_d{k}_c{j}" if dc.name else None
                    )
                )
                continue
            # A user M (#1775 G2.6) is the row's own: it is never split.
            pieces = (
                [con]
                if user_ms is not None and (id(dc), k, j) in user_ms
                else _big_m_pieces(con, functools.partial(list, disjunct), disagg, model)
            )
            base = f"_gdp_nested_{dc.name}_d{k}_c{j}" if dc.name else None
            for i, piece in enumerate(pieces):
                if piece is con and user_ms is not None and (id(dc), k, j) in user_ms:
                    M = user_ms[(id(dc), k, j)]  # #1775 G2.6
                else:
                    M = _compute_big_m(piece, model)
                name = base if i == 0 or base is None else f"{base}_arg{i - 1}"
                new_cons.extend(_big_m_rows(piece, y_k, _wrap(1.0) - y_k, M, model, name))

    return new_vars, new_cons


# ── Hull reformulation ──


def _reformulate_disjunction_hull(
    dc: _DisjunctiveConstraint,
    model: Model,
    add_aux_binary,
    eps: float = 1e-8,
    selectors: Optional[list[Variable]] = None,
    prefix: Optional[str] = None,
    child_selectors: Optional[dict[int, list[Variable]]] = None,
    cone_rows: Optional[set[int]] = None,
    arg_split: Optional[_ArgumentDisaggregator] = None,
    ratio_cols: Optional[set[str]] = None,
) -> tuple[list[Variable], list[Constraint]]:
    """Reformulate a disjunction via convex hull relaxation.

    For each original variable x_j appearing in the disjunction, creates
    disaggregated copies v_{j,k} for each disjunct k, with:

    - Selector binaries y_k with sum(y_k) == 1
    - Aggregation: x_j == sum_k(v_{j,k})
    - Bound linking: dlb_k * y_k <= v_{j,k} <= dub_k * y_k
    - Linear constraints: substitute x -> v_k, multiply RHS by y_k
    - Nonlinear constraints: perspective form with clamped y_k

    Parameters
    ----------
    dc : _DisjunctiveConstraint
        The disjunction to reformulate.
    model : Model
        Model with variable bound information.
    add_aux_binary : callable
        Factory for creating auxiliary binary variables.
    eps : float
        Small positive constant for clamping y_k in perspective functions.
    selectors : list of Variable, optional
        Existing binaries to use as ``y_k`` (one per disjunct) instead of new
        auxiliaries. The caller owns their select-one row, so none is emitted
        (#1615 C-10a: the indicators of a ``Model.add_disjunction`` block, whose
        ``exactly(1)`` row the model already carries).
    prefix : str, optional
        Name stem of the generated variables and rows (default: ``dc.name``). A
        nested disjunction gets one derived from its parent's, so two unnamed
        children cannot collide.
    child_selectors : dict, optional
        ``id`` of a nested disjunction -> the selectors it is hulled on, for a
        nested ``add_disjunction`` block (its indicators, whose ``sum == parent``
        row the model carries). Any other nested disjunction gets fresh selectors.
    cone_rows : set, optional
        Collects the ``id`` of every cone row this call emits or passes up
        (``DISCOPT_HULL_CONIC_QUADRATIC``, :func:`_conic_hull_body`), so a parent
        hulling this disjunction as a child keeps them as they are rather than
        nesting a perspective inside them (see the comment at that branch).
    arg_split : _ArgumentDisaggregator, optional
        Splits the restricted operands out of a row the hull would otherwise
        refuse (#1917; see :func:`_hull_split_rows`). ``None`` keeps the refusal.
    ratio_cols : set, optional
        Collects the name of every ratio column ``t`` of the eps-free lifted
        perspective this call (or a child) emits (:func:`_origin_free_hull_row`).
        Their rows go into ``cone_rows`` as well: at ``y_c = 0`` and ``v = 0``, which
        is where a parent that is off puts them, ``t = v + r (1 - y_c)`` holds at
        ``t = r`` and ``y_c g(t) - y_c rhs`` is 0, so a parent keeps them as they are,
        and ``t`` -- not zero when its disjunct is off -- is not held to a local's
        ``0 in [lb, ub]``.

    Nesting (#1775 G2.1) is lowered from the leaves up, as Pyomo's ``gdp.hull``
    does: a disjunction nested in disjunct ``k`` is hulled first, on its own fresh
    selectors, and everything that emits -- its select-one row, its aggregation
    rows ``x = sum v``, its bound links and its hulled rows -- becomes rows of
    disjunct ``k``. The variables the child (and, recursively, its own children)
    introduced -- selectors, disaggregated copies, a nested block's indicators --
    are **local** to disjunct ``k``: they are not disaggregated again but, being
    zero whenever ``y_k`` is, are already disjunct ``k``'s own copies, and enter the
    parent's perspective as ``w / yhat_k``. Every variable the child shares with the
    outside is disaggregated by the parent as usual. Re-hulling then turns the
    child's ``sum y_c = 1`` into ``sum y_c = y_k`` and its ``x = sum v`` into
    ``x_k = sum v``: the exact nested hull at every integer point.

    A local needs no bound link of its own at the parent: each is tied to a selector
    at the level that created it (a copy by ``dlb*y_c <= v <= dub*y_c``), and each
    selector to ``y_k`` by its select row (the re-hulled ``sum y_c = y_k``, or a
    block's ``sum == parent`` row), so ``w <= max(dub, 0)*y_k`` and its lower twin
    are already implied. A local that also appears in a sibling disjunct (a nested
    block's indicator used in a sibling's rows) cannot be disjunct ``k``'s copy
    there, so it is treated as shared and disaggregated like any other variable --
    exact too: at ``y_k = 1`` the sibling copies are pinned to 0, and at ``y_k = 0``
    the variable itself is 0 (its select row), so the sibling sees its true value.

    Returns
    -------
    tuple of (list[Variable], list[Constraint])
        New variables and constraints.
    """
    _require_supported_semantics(dc)
    dc = _hull_entry_rows(dc)
    n_disjuncts = len(dc.disjuncts)
    new_vars: list[Variable] = []
    new_cons: list[Constraint] = []
    if prefix is None:
        prefix = dc.name or "anon"

    if selectors is not None:
        if len(selectors) != n_disjuncts:
            raise ValueError(
                f"hull of disjunction {prefix!r}: {len(selectors)} selectors for "
                f"{n_disjuncts} disjuncts."
            )
        selectors = list(selectors)
    else:
        # --- Selector binaries y_k with sum == 1 ---
        selectors = []
        for k in range(n_disjuncts):
            y_k = add_aux_binary(f"hull_{prefix}_{k}")
            selectors.append(y_k)
            new_vars.append(y_k)

        sum_sel = selectors[0]
        for k in range(1, n_disjuncts):
            sum_sel = sum_sel + selectors[k]

        new_cons.append(
            Constraint(
                body=sum_sel - _wrap(1.0),
                sense="==",
                rhs=0.0,
                name=f"_hull_select_{prefix}",
            )
        )

    # Refuse before doing any work if any body hides a variable from the
    # collector everything below is keyed on (checked per body -- see the
    # function's docstring for why the disjunction-wide union is not enough).
    _assert_hull_saw_every_variable(dc)

    # --- Nested disjunctions, leaves first (#1775 G2.1) ---
    # rows[k]: disjunct k's rows, its children's emitted rows included;
    # local[k]: the variables its children created, keyed by name.
    rows: list[list[Constraint]] = []
    local: list[dict[str, Variable]] = []
    child_cones: set[int] = set()
    child_ratio: set[str] = set()
    conic = _hull_conic_quadratic_enabled()
    exact_persp = _hull_exact_perspective_enabled()
    lift_nonconvex = _hull_lift_nonconvex_enabled()
    for k, disjunct in enumerate(dc.disjuncts):
        rows_k: list[Constraint] = []
        local_k: dict[str, Variable] = {}
        for j, item in enumerate(disjunct):
            if isinstance(item, _DisjunctiveConstraint):
                own = (child_selectors or {}).get(id(item))
                child_vars, child_cons = _reformulate_disjunction_hull(
                    item,
                    model,
                    add_aux_binary,
                    eps=eps,
                    selectors=own,
                    prefix=f"{prefix}_d{k}_{item.name or j}",
                    child_selectors=child_selectors,
                    cone_rows=child_cones,
                    arg_split=arg_split,
                    ratio_cols=child_ratio,
                )
                # A block's indicators -- the child's and, below it, its own
                # children's -- are zero whenever y_k is (their ``sum == parent``
                # rows), so they are disjunct k's own, like fresh selectors.
                local_k.update(
                    (v.name, v)
                    for v in [*_nested_block_selectors(item, child_selectors), *child_vars]
                )
                rows_k.extend(child_cons)
                new_vars.extend(child_vars)
            else:
                rows_k.append(item)
        if arg_split is not None:
            rows_k = _hull_split_rows(dc.disjuncts[k], rows_k, model, arg_split)
        rows.append(rows_k)
        local.append(local_k)

    # --- Collect all variables across all disjuncts ---
    # A child's variables are local to their disjunct, never disaggregated again --
    # unless another disjunct uses one too (a nested block's indicator in a
    # sibling's rows): no one copy is both, so it is shared, and disaggregated.
    used = [
        {n: v for con in rows_k for n, v in _collect_variables(con.body).items()} for rows_k in rows
    ]
    for k, local_k in enumerate(local):
        for n in [n for n in local_k if any(n in used[j] for j in range(n_disjuncts) if j != k)]:
            del local_k[n]
    local_names = {name for local_k in local for name in local_k}
    all_vars: dict[str, Variable] = {}
    for used_k in used:
        all_vars.update((n, v) for n, v in used_k.items() if n not in local_names)

    # --- Per-disjunct bounds and disaggregated variables ---
    # disjunct_bounds[k][var_name] = (dlb, dub). Only the disjunct's own rows bound
    # its copies: a child's rows hold under a child selector, not under y_k.
    disjunct_bounds: list[dict[str, tuple[float, float]]] = []
    for k, disjunct in enumerate(dc.disjuncts):
        db = _extract_disjunct_bounds(
            [c for c in disjunct if not isinstance(c, _DisjunctiveConstraint)], model
        )
        # Fill in global bounds for variables not constrained in this disjunct
        for vname, var in all_vars.items():
            if vname not in db:
                db[vname] = variable_range(var)
        disjunct_bounds.append(db)

    # #1617: every bound-linking row ``dlb*y_k <= v_{j,k} <= dub*y_k`` needs a FINITE
    # bound. At the unbounded sentinel (9.999e19) the row is ``v <= 1e20*y``: exact
    # only in exact arithmetic -- the integrality tolerance lets ``y = 1e-5`` buy
    # ``v <= 1e15`` -- and every LP/MILP engine refuses or mangles the coefficient
    # (HiGHS: ``|a_ij| >= 1e15`` -> kError, surfaced as a causeless ``error``).
    # Dropping the row instead is not exact either: an unselected disjunct's copy
    # then ranges over that disjunct's recession cone. Refuse, naming the variable,
    # exactly as big-M refuses a sentinel-sized M.
    for k, db in enumerate(disjunct_bounds):
        for vname, (dlb, dub) in db.items():
            if not (np.isfinite(dlb) and np.isfinite(dub)) or max(abs(dlb), abs(dub)) >= (
                _BIGM_SENTINEL
            ):
                side = "upper" if not np.isfinite(dub) or abs(dub) >= _BIGM_SENTINEL else "lower"
                raise ValueError(
                    f"GDP hull reformulation of disjunction {prefix!r}: variable {vname!r} "
                    f"has no finite {side} bound within disjunct {k} (bounds "
                    f"[{dlb:g}, {dub:g}]). The hull links each disaggregated copy to its "
                    "selector by that bound (v <= ub*y), so an unbounded variable "
                    "admits no exact hull. Give the variable a finite bound (e.g. "
                    "m.continuous(..., ub=...)) or bound it inside every disjunct."
                )

    # disagg[k][var_name] = disaggregated Variable v_{j,k}
    disagg: list[dict[str, Variable]] = []
    for k in range(n_disjuncts):
        disagg_k: dict[str, Variable] = {}
        for vname, var in all_vars.items():
            dlb, dub = disjunct_bounds[k][vname]
            # Disaggregated bounds: [min(dlb, 0), max(dub, 0)]
            v_lb = min(dlb, 0.0)
            v_ub = max(dub, 0.0)
            v_jk = Variable(
                model._fresh_name(f"_hull_{prefix}_v_{vname}_{k}"),  # #1799
                VarType.CONTINUOUS,
                var.shape,
                v_lb,
                v_ub,
                model,
            )
            disagg_k[vname] = v_jk
            new_vars.append(v_jk)
            model._register_generated_variable(v_jk)
        disagg.append(disagg_k)

    # --- Aggregation: x_j == sum_k(v_{j,k}) ---
    for vname, var in all_vars.items():
        agg_expr: Expression = disagg[0][vname]
        for k in range(1, n_disjuncts):
            agg_expr = agg_expr + disagg[k][vname]
        new_cons.append(
            Constraint(
                body=var - agg_expr,
                sense="==",
                rhs=0.0,
                name=f"_hull_agg_{prefix}_{vname}",
            )
        )

    # --- Bound linking: dlb * y_k <= v_{j,k} <= dub * y_k ---
    for k in range(n_disjuncts):
        y_k = selectors[k]
        for vname in all_vars:
            dlb, dub = disjunct_bounds[k][vname]
            v_jk = disagg[k][vname]
            # v_{j,k} <= dub * y_k  =>  v_{j,k} - dub * y_k <= 0
            new_cons.append(
                Constraint(
                    body=v_jk - _wrap(dub) * y_k,
                    sense="<=",
                    rhs=0.0,
                    name=f"_hull_ub_{prefix}_{vname}_{k}",
                )
            )
            # v_{j,k} >= dlb * y_k  =>  v_{j,k} - dlb * y_k >= 0
            new_cons.append(
                Constraint(
                    body=v_jk - _wrap(dlb) * y_k,
                    sense=">=",
                    rhs=0.0,
                    name=f"_hull_lb_{prefix}_{vname}_{k}",
                )
            )
    # A local w is zero whenever y_k is, so its bounds hold 0 (a copy's
    # [min(lb,0), max(ub,0)]; a selector's [0, 1]). Its bound links are implied
    # (see the docstring), so none is emitted here.
    for k in range(n_disjuncts):
        for wname, w in local[k].items():
            if wname in child_ratio:
                continue  # a ratio column: its rows are kept as is (see ``ratio_cols``)
            wlb, wub = variable_range(w)
            if not (wlb <= 0.0 <= wub):
                raise AssertionError(
                    f"hull of {prefix!r}: nested variable {wname!r} has bounds "
                    f"[{wlb:g}, {wub:g}], which exclude 0"
                )

    # --- Constraint reformulation per disjunct ---
    # origin_ratio[k][name] = t of the eps-free lifted perspective (#1917), used only
    # by rows whose g(0) is not finite.
    origin_ratio: list[dict[str, _Ratio]] = [{} for _ in range(n_disjuncts)]
    for k, rows_k in enumerate(rows):
        y_k = selectors[k]
        # The perspective divides every variable owned by disjunct k by yhat_k:
        # its copies of the shared variables, and its children's locals.
        zero_vars = {**all_vars, **local[k]}

        for j, con in enumerate(rows_k):
            cname = f"_hull_{prefix}_d{k}_c{j}"
            first_new = len(new_cons)
            origin_free = False
            con_vars = set(_collect_variables(con.body))

            if id(con) in child_cones and con_vars <= set(local[k]):
                # A child's cone row over disjunct k's locals is kept as is. The
                # exact nested hull of its leaf is the homogeneous cone S <= R y_c^2
                # (the parent's perspective of a 1-homogeneous row is itself), the
                # smoothed row contains it for every y_c in [0, 1] (y_c <= y_k <= 1),
                # and at y_k = 0 every local is 0, where the row reads
                # delta - delta = 0: a relaxation, exact at every integer point.
                new_cons.append(con)
                if cone_rows is not None:
                    cone_rows.add(id(con))
                continue
            if con_vars & child_ratio:
                # A child's lifted-perspective row whose locals are not all disjunct
                # k's own (one is shared with a sibling): re-hulling it would scale
                # its ratio column as a quantity, so refuse rather than guess.
                lifted_by_choice = _LIFTED_RATIO.get()
                if lifted_by_choice is not None and con_vars & child_ratio <= lifted_by_choice:
                    # #2614 review: the row was lifted by DISCOPT_HULL_LIFT_NONCONVEX,
                    # an optional form; reformulate_gdp lowers again without it.
                    raise _HullLiftNestedConflict(
                        f"GDP hull reformulation of disjunction {prefix!r}: a nested "
                        "lifted row (DISCOPT_HULL_LIFT_NONCONVEX) reads "
                        f"{sorted(con_vars - set(local[k]))}, not local to disjunct {k}"
                    )
                raise HullPerspectiveOriginError(
                    f"GDP hull reformulation of disjunction {prefix!r}: a nested "
                    f"disjunction's eps-free lifted perspective row uses "
                    f"{sorted(con_vars - set(local[k]))}, which are not local to "
                    f"disjunct {k}, so it cannot be kept as is (#1917). Reformulate "
                    "this disjunction with method='big-m'."
                )

            if conic and not _is_linear(con.body):
                cone = _conic_hull_body(
                    con,
                    zero_vars,
                    {**{n: disagg[k][n] for n in all_vars}, **local[k]},
                    y_k,
                    model,
                )
                if cone is not None:
                    row = Constraint(body=cone, sense="<=", rhs=0.0, name=cname)
                    new_cons.append(row)
                    if cone_rows is not None:
                        cone_rows.add(id(row))
                    continue

            if _is_linear(con.body):
                # Linear f(x) = a^T x + b: hull gives a^T v_k + b * y_k
                # Substitute vars -> disagg vars and scale constants by y_k
                hull_body = _hull_linear_substitute(
                    con.body, {vname: disagg[k][vname] for vname in all_vars}, y_k
                )
                rhs_expr = _wrap(con.rhs) * y_k
            elif (
                exact_persp
                and (
                    homog := _homogenized_hull_row(
                        con,
                        y_k,
                        {**{n: disagg[k][n] for n in all_vars}, **local[k]},
                        model,
                        allow_convex=_HOMOGENIZE_CONVEX.get(),
                    )
                )
                is not None
            ):
                # #2142 (DISCOPT_HULL_EXACT_PERSPECTIVE): a polynomial row the
                # detector does not prove convex gets the homogenized perspective --
                # no 1/yhat, no eps, exact at y in {0, 1} (_homogenized_hull_row).
                hull_body, rhs_expr = homog
            else:
                # Nonlinear: the Furman-Sawaya-Grossmann eps-perspective
                # (Furman2020 in docs/references.bib), for g(x) = body - rhs <= 0:
                #
                #     yhat * g(v_k / yhat) - eps * g(0) * (1 - y_k) <= 0,
                #     yhat = (1 - eps) * y_k + eps.
                #
                # Both pieces are load-bearing, and the previous form
                # (``yhat = y_k + eps`` with no g(0) term) had NEITHER, so it was
                # exact at NEITHER integer face:
                #
                #   y_k = 0: the disaggregated vars are pinned to 0 by the bound
                #     linking rows, so the body evaluates to eps * g(0), not 0.
                #     Whenever g(0) != 0 that is a HARD violation of a row the
                #     model states as an equality -- the "off" disjunct can never
                #     actually be off. The -eps*g(0)*(1-y_k) term cancels it
                #     exactly.
                #   y_k = 1: yhat was 1 + eps, so the row read
                #     g(v/(1+eps)) * (1+eps) -- an O(eps) DISTORTION of the
                #     selected disjunct's own constraint. Scaling eps into the
                #     y_k coefficient makes yhat exactly 1 there.
                #
                # #1043: this is not a tolerance nicety. The residuals make the
                # reformulated model infeasible in exact arithmetic, and the
                # rigorous machinery downstream (FBBT / the McCormick LP, which
                # must be exact to be sound) then proves it empty and reports
                # ``infeasible`` for a feasible model -- the worst-class error.
                # Measured on ``max x s.t. if_else(x>=0, exp(x)-1, log(-x+3)) <= 1,
                # x in [-10,10]``: at the true optimum x = log 2 the old rows are
                # violated by 1.0986e-08 = eps*log(3) (the off disjunct) and
                # 3.86e-09 (the on disjunct). Shrinking eps does not help --
                # the model is still exactly infeasible at eps = 1e-14 -- which is
                # why only cancelling the terms, not making them small, fixes it.
                lifted = (
                    _lifted_nonconvex_hull_row(
                        con,
                        y_k,
                        [*((n, disagg[k][n]) for n in all_vars), *local[k].items()],
                        disjunct_bounds[k],
                        origin_ratio[k],
                        model,
                        f"{prefix}_{k}",
                        new_vars,
                        new_cons,
                    )
                    if lift_nonconvex and (ratio_cols is None or _LIFT_IN_NESTED.get())
                    else None
                )
                if lifted is not None:
                    # #2614 (DISCOPT_HULL_LIFT_NONCONVEX): a non-polynomial row the
                    # detector does not prove convex gets the eps-free lifted
                    # perspective -- no 1/yhat, no eps (_lifted_nonconvex_hull_row).
                    hull_body, rhs_expr = lifted
                    g0_live = None
                    origin_free = True
                else:
                    origin_free = False
                if not origin_free:
                    try:
                        g0 = _body_at_zero(con.body, zero_vars) - float(np.max(con.rhs))
                        g0_live = _parametric_body_at_zero(con.body, zero_vars)
                    except HullPerspectiveOriginError as origin_exc:
                        # #1917: g(0) is not finite, so the eps-perspective cannot cancel
                        # its residual. The eps-free lifted perspective needs no g(0);
                        # it is used when g is bounded on the disjunct's own box, and the
                        # refusal stands otherwise (_origin_free_hull_row).
                        hull_body, rhs_expr = _origin_free_hull_row(
                            con,
                            y_k,
                            [*((n, disagg[k][n]) for n in all_vars), *local[k].items()],
                            disjunct_bounds[k],
                            origin_ratio[k],
                            model,
                            f"{prefix}_{k}",
                            new_vars,
                            new_cons,
                            origin_exc,
                        )
                        g0_live = None
                        origin_free = True
                if not origin_free:
                    y_clamp = _wrap(1.0 - eps) * y_k + _wrap(eps)
                    persp_map = {vname: disagg[k][vname] / y_clamp for vname in all_vars}
                    persp_map.update({wname: w / y_clamp for wname, w in local[k].items()})
                    subst_body = _substitute_vars(con.body, persp_map)
                    hull_body = subst_body * y_clamp
                    if g0_live is not None:
                        # A Parameter in the body: g(0) must track its live value, or a
                        # model lowered once (``transformations.create_using``) keeps
                        # ``eps * g0_old`` after ``p.value`` changes and leaves an
                        # off-disjunct residual -- the #1043 false-infeasible class
                        # (PR #1862 review).
                        g0_expr = g0_live - _wrap(float(np.max(con.rhs)))
                        hull_body = hull_body - _wrap(eps) * g0_expr * (_wrap(1.0) - y_k)
                    elif g0 != 0.0:
                        hull_body = hull_body - _wrap(eps * g0) * (_wrap(1.0) - y_k)
                    rhs_expr = _wrap(con.rhs) * y_clamp

            if con.sense == "<=":
                new_cons.append(
                    Constraint(
                        body=hull_body - rhs_expr,
                        sense="<=",
                        rhs=0.0,
                        name=cname,
                    )
                )
            elif con.sense == ">=":
                new_cons.append(
                    Constraint(
                        body=hull_body - rhs_expr,
                        sense=">=",
                        rhs=0.0,
                        name=cname,
                    )
                )
            elif con.sense == "==":
                new_cons.append(
                    Constraint(
                        body=hull_body - rhs_expr,
                        sense="<=",
                        rhs=0.0,
                        name=f"{cname}_le",
                    )
                )
                new_cons.append(
                    Constraint(
                        body=hull_body - rhs_expr,
                        sense=">=",
                        rhs=0.0,
                        name=f"{cname}_ge",
                    )
                )
            if origin_free and cone_rows is not None:
                # The row and its ratio links, for a parent to keep (``ratio_cols``).
                cone_rows.update(id(c) for c in new_cons[first_new:])

    if ratio_cols is not None:
        ratio_cols.update(child_ratio)
        ratio_cols.update(r.t.name for ratio_k in origin_ratio for r in ratio_k.values())
    return new_vars, new_cons


def _hull_origin_unbounded(con: Constraint, bounds_k: dict[str, tuple[float, float]]) -> bool:
    """Would the hull refuse ``con`` for want of a finite ``g(0)`` (#1917)?

    True exactly when the hull's two forms both fail: ``g(0)`` is not finite (so
    the eps-perspective cannot cancel its residual, :func:`_body_at_zero`) and the
    eps-free lifted perspective (:func:`_origin_free_hull_row`) refuses too. The
    second test is not re-implemented here: each body variable gets the box
    :func:`_lifted_bounds` gives the hull's own ratio column, and the enclosure is
    judged by the same :func:`_lifted_enclosure_failure`. So a row this answers
    ``False`` for is lowered exactly as before, and one it answers ``True`` for is
    refused by the hull as it stands.

    ``bounds_k`` must be the box the hull lowers the row on: the disjunct's
    :func:`_extract_disjunct_bounds` over its own rows. A variable missing from it
    takes its declared bounds, as in the hull (where :func:`_reformulate_disjunction_hull`
    fills ``disjunct_bounds`` the same way). For an array variable both collapse its
    element bounds to one ``(min lb, max ub)`` interval: the hull's ratio column is
    built on that interval, so a per-element probe would answer for a box the hull
    does not use (PR #2076 review).

    An internal inconsistency (:class:`HullOriginCollectionError`) answers ``False``:
    the row is lowered as before, which re-raises it.
    """
    if _is_linear(con.body):
        return False
    body_vars = _collect_variables(con.body)
    try:
        _body_at_zero(con.body, body_vars)
        _parametric_body_at_zero(con.body, body_vars)
        return False
    except HullOriginCollectionError:
        return False  # an internal inconsistency: the lowering refuses it as before
    except HullPerspectiveOriginError:
        pass
    scratch = Model("_hull_split_probe")
    ratio = {
        n: Variable(n, VarType.CONTINUOUS, v.shape, *_lifted_bounds(n, v, bounds_k), scratch)
        for n, v in body_vars.items()
    }
    subst: dict[str, Expression] = dict(ratio)
    return _lifted_enclosure_failure(_substitute_vars(con.body, subst), ratio.values()) is not None


def _lifted_bounds(
    name: str, v: Variable, bounds_k: dict[str, tuple[float, float]]
) -> tuple[float, float]:
    """The box of ``v``'s ratio column in the eps-free lifted perspective: the
    disjunct's own bounds, else ``v``'s declared ``(min lb, max ub)``."""
    return bounds_k.get(name, variable_range(v))


def _lifted_enclosure_failure(g_t: Expression, cols) -> Optional[str]:
    """Why ``g_t`` (a body over the ratio columns ``cols``) has no finite interval
    enclosure on their box, or ``None`` when it has one.

    :func:`evaluate_interval` declines by value: a node it cannot enclose comes back
    as ``±inf`` or ``NaN``, which the finiteness test below catches. The one input it
    raises on is an empty box (the :class:`Interval` constructor refuses ``lo > hi``
    with a ``ValueError``), so that is checked here first, and no exception is
    caught: anything ``evaluate_interval`` raises on a non-empty box is a defect
    and propagates (PR #2076 review).
    """
    from discopt._relax.convexity.interval_eval import evaluate_interval

    for t in cols:
        if np.any(np.asarray(t.lb, dtype=np.float64) > np.asarray(t.ub, dtype=np.float64)):
            return f"no enclosure (the disjunct's box for {t.name!r} is empty)"
    enc = evaluate_interval(g_t, None)
    lo, hi = np.asarray(enc.lo), np.asarray(enc.hi)
    if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
        return None
    return f"enclosure [{np.min(lo):g}, {np.max(hi):g}]"


def _hull_split_rows(
    disjunct: list,
    rows_k: list[Constraint],
    model: Model,
    disagg: _ArgumentDisaggregator,
) -> list[Constraint]:
    """``rows_k`` with each row the hull would refuse replaced by its argument split.

    A row such as ``lf == 0.9 ** (log(S) / log 2)`` (GDPlib ``stranded_gas``,
    ``S`` a sum of 360 columns) has no hull when ``S``'s box reaches 0: ``g(0)`` is
    ``log(0)``, and on the disjunct's box ``log(S)`` is unbounded below. Yet the
    disjunct's own row ``S >= 1`` keeps ``S`` inside ``log``'s domain wherever the
    disjunct holds; only a multivariate row says so, so neither the disjunct's
    variable bounds nor variable-level FBBT can see it.

    :meth:`_ArgumentDisaggregator.split` (#1999) replaces ``S`` by a fresh column
    ``w`` boxed to ``W``, a rigorous LP enclosure of ``S`` over the disjunct's own
    linear rows (then the model's), and adds ``S - w == 0`` to the disjunct. The
    lifted disjunct is in bijection with the original (``w`` is determined by
    ``x`` wherever the disjunct holds, and ``W`` contains every such value), so its
    hull projects onto the original variables exactly as the hull of the original
    disjunct would. ``w`` is an ordinary shared column of the hull, disaggregated
    like any other: it appears in no other disjunct, so its copies there are free
    in ``W`` and constrain nothing. The split row's ``g(0)`` is still not finite,
    but its body is bounded on ``W``, so the lifted perspective takes it. The split
    is accepted only when the hull would lower every split row
    (:func:`_hull_origin_unbounded` on the disjunct's box and ``W``); otherwise no
    column is added and the row is refused as before.

    Only the disjunct's own rows are split (a nested child's rows were split, if
    at all, by the child's own hull), and the refusal stands for any row the split
    cannot bound. A row the hull lowers today is never touched.
    """
    own = [c for c in disjunct if isinstance(c, Constraint)]
    own_ids = {id(c) for c in own}
    bounds_k = _extract_disjunct_bounds(own, model)

    def hull_lowers(rows: list[Constraint], _scratch: Model) -> bool:
        # The hull's own question about the split rows: is every one lowered, the
        # split row by the lifted perspective on box x W (PR #2076 review)? A probe
        # column is in no disjunct row, so it takes its declared box W, as the
        # real ``w`` will.
        return not any(_hull_origin_unbounded(r, bounds_k) for r in rows)

    out: list[Constraint] = []
    for con in rows_k:
        if id(con) in own_ids and _hull_origin_unbounded(con, bounds_k):
            split = disagg.split(con, own, hull_lowers)
            if split is not None:
                out.extend(split)
                continue
        out.append(con)
    return out


class _Ratio(NamedTuple):
    """A ratio column ``t`` of the eps-free lifted perspective, and its value ``home``
    while the disjunct is off."""

    t: Variable
    home: np.ndarray


def _defined_home(
    g_t: Expression, columns: dict[str, Variable], at_home: dict[str, np.ndarray]
) -> Optional[dict[str, np.ndarray]]:
    """A point of the box of ``columns`` at which ``g_t`` has a value: the one nearest 0
    if it does, else its upper end, its lower end, its middle or the first of a fixed
    sequence of points; ``None`` if none does. The columns in ``at_home`` stay there.

    The enclosure of ``g_t`` can be finite where it has no value: ``atan(x / x)`` at 0.
    An atom without an enclosure rule says nothing, and the rest of ``g_t`` decides.
    """
    from discopt._relax.convexity.interval import Interval
    from discopt._relax.convexity.interval_eval import evaluate_interval_traced

    ends = {n: (np.asarray(t.lb, float), np.asarray(t.ub, float)) for n, t in columns.items()}
    for trial in range(64):
        home: dict[str, np.ndarray] = {}
        for i, (n, (lo, hi)) in enumerate(ends.items()):
            if n in at_home:
                home[n] = at_home[n]
            elif trial < 4:
                home[n] = (np.clip(0.0, lo, hi), hi, lo, 0.5 * (lo + hi))[trial]
            else:
                # Multiples of irrationals: no two elements at the same place in their box.
                at = trial * 0.7548776662466927 + i * 0.4142135623730951
                part = (at + np.arange(lo.size).reshape(lo.shape) * 0.5698402909980532) % 1.0
                home[n] = np.clip(lo + (hi - lo) * part, lo, hi)
        box = {columns[n]: Interval.point(v) for n, v in home.items()}
        enc, no_rule, undefined = evaluate_interval_traced(g_t, None, box)
        finite = np.all(np.isfinite(enc.lo)) and np.all(np.isfinite(enc.hi))
        if (no_rule or finite) and not undefined:
            return home
    return None


def _origin_free_hull_row(
    con: Constraint,
    y_k: Expression,
    owned: list[tuple[str, Variable]],
    bounds_k: dict[str, tuple[float, float]],
    cache: dict[str, _Ratio],
    model: Model,
    stem: str,
    new_vars: list[Variable],
    new_cons: list[Constraint],
    origin_exc: HullPerspectiveOriginError,
) -> tuple[Expression, Expression]:
    """The hull of a row whose ``g(0)`` is not finite: the eps-free lifted perspective.

    For each variable ``x`` of the row, disjunct ``k`` owns a copy ``v``; this emits
    ``t`` in the disjunct's OWN box ``[dlb, dub]`` (which need not contain 0) with
    ``t = v + r (1 - y_k)``, ``r`` the point of that box nearest 0, or another one where
    ``g`` has no value there (:func:`_defined_home`), and returns the row
    ``y_k * g(t)`` against ``y_k * rhs`` in the row's own sense. Exact at both values
    of ``y_k``, and no ``g(0)`` anywhere:

    * ``y_k = 1``: ``t = v``, the original row.
    * ``y_k = 0``: the bound links pin ``v = 0``, so ``t = r``, and the row reads
      ``0 <sense> 0`` -- nothing to cancel, which is the residual the eps-perspective
      needs ``g(0)`` for (#1043).
    * fractional ``y_k``: the links ``dlb y_k <= v <= dub y_k`` make ``t`` a convex
      combination of a point of the box and ``r``, so ``t``'s bounds cut nothing. No
      integer point lies here, so the row only shapes the relaxation.

    The link was ``v - y_k * t = 0`` (``t = v / y_k``, the perspective at fractional
    ``y_k``) until 2026-12-23. That left ``t`` free over its whole box when the disjunct
    is off, and the kernel branched on it without end: the #2633 review model (two
    lifted disjuncts over one region) ran 130,000 nodes to a 25 s limit with its bound
    5e-3 short, against 11 nodes with the affine link, which also drops one bilinear
    term per variable.

    ``g`` is evaluated only on the disjunct's own box, where the model itself
    evaluates it. That is required, not assumed: when the interval enclosure of
    ``g(t)`` over the box is not finite (``1/x`` or ``log x`` on a box reaching 0),
    the row's relaxation would be unbounded too, so the original refusal is
    re-raised instead. Unlike the eps-perspective this form is bilinear, so a
    convex disjunct row does not stay convex; it is used only where the
    eps-perspective cannot be formed at all, and a model it does not touch lowers
    byte-identically.
    """
    if isinstance(origin_exc, HullOriginCollectionError):  # not a g(0) failure
        raise origin_exc
    in_body = _collect_variables(con.body)
    copies = {vname: v for vname, v in owned if vname in in_body}

    def columns_from(known: dict[str, _Ratio]) -> dict[str, Variable]:
        out: dict[str, Variable] = {}
        for vname, v in copies.items():
            if vname in known:
                out[vname] = known[vname].t
                continue
            lo, hi = _lifted_bounds(vname, v, bounds_k)
            name = model._fresh_name(f"_hull_{stem}_t0_{vname}")
            out[vname] = Variable(name, VarType.CONTINUOUS, v.shape, lo, hi, model)
        return out

    persp_map = columns_from(cache)
    g_t = _substitute_vars(con.body, dict(persp_map))
    why = _lifted_enclosure_failure(g_t, persp_map.values())
    if why is not None:
        raise HullPerspectiveOriginError(
            f"{origin_exc}; and the row is not bounded on its disjunct's own box "
            f"({why}), so the eps-free lifted perspective would have an unbounded "
            "relaxation as well (#1917)"
        ) from origin_exc
    # The columns of an earlier row stay where they are. If this row has no value there, it
    # gets columns of its own.
    shared = {vname: cache[vname].home for vname in copies if vname in cache}
    home = _defined_home(g_t, persp_map, shared)
    if home is None and shared:
        shared = {}
        persp_map = columns_from({})
        g_t = _substitute_vars(con.body, dict(persp_map))
        home = _defined_home(g_t, persp_map, shared)
    if home is None:
        raise HullPerspectiveOriginError(
            f"{origin_exc}; and no point of its disjunct's own box was found at which the "
            "row has a value, which the eps-free lifted perspective needs for the state "
            "in which the disjunct is off"
        ) from origin_exc
    fresh = [(n, copies[n], t) for n, t in persp_map.items() if n not in shared]
    for vname, v, t in fresh:
        # Every ``t`` of this row was constructed before any was registered (so a
        # refusal above leaves the model untouched), which gave them all the same
        # column; give each its own now (#1917, GDPlib ``hda``).
        t._index = len(model._variables)
        new_vars.append(t)
        model._register_generated_variable(t)
        r = home[vname]
        link: Expression = t - v
        if np.any(r != 0.0):
            link = link - _wrap(r if v.shape else float(r)) * (_wrap(1.0) - y_k)
        new_cons.append(
            Constraint(
                body=link,
                sense="==",
                rhs=0.0,
                name=f"_hull_ratio0_{stem}_{vname}",
            )
        )
        # A second column of a variable, for a row undefined at the home of the first, is
        # kept under a key that no variable has.
        cache[vname if vname not in cache else f"{vname}\0{len(cache)}"] = _Ratio(t, r)
    return g_t * y_k, _wrap(con.rhs) * y_k


#: #2614: lifted-perspective rows (``DISCOPT_HULL_LIFT_NONCONVEX``): rows lifted, and
#: rows whose enclosure on the disjunct box was not finite (eps-perspective kept).
_HULL_LIFT_STATS: dict[str, int] = {"lifted": 0, "declined_unbounded": 0}


def _lifted_nonconvex_hull_row(
    con: Constraint,
    y_k: Expression,
    owned: list[tuple[str, Variable]],
    bounds_k: dict[str, tuple[float, float]],
    cache: dict[str, _Ratio],
    model: Model,
    stem: str,
    new_vars: list[Variable],
    new_cons: list[Constraint],
) -> Optional[tuple[Expression, Expression]]:
    """#2614: the eps-free lifted perspective for a nonlinear row the convexity detector
    does not prove convex, or ``None`` (the caller keeps the eps-perspective).

    Called only for rows :func:`_homogenized_hull_row` did not take (not a polynomial),
    so this is the non-polynomial counterpart of ``DISCOPT_HULL_EXACT_PERSPECTIVE``: the
    row becomes ``y_k * g(t) <sense> y_k * rhs`` with ``t = v + r (1 - y_k)`` in the
    disjunct's own box (:func:`_origin_free_hull_row`, exact at ``y_k`` in ``{0, 1}``).

    **Why.** The eps-perspective's ``1 / ((1 - eps) y_k + eps)`` is ``1e8`` when the
    disjunct is off, and its square ``1e16``; on the spatial kernel those fixed columns
    keep the node LPs' Farkas rays from certifying (the #1858 battery seed 114 under
    ``DISCOPT_HULL_HOMOGENIZE_CONVEX``: infeasible node LPs left undecided, the bound
    stuck at -0.76 against the optimum 1.194). A row the detector proves convex keeps
    the eps-perspective, which stays convex: the retired
    ``DISCOPT_HULL_LIFTED_PERSPECTIVE`` lifted those too and lost GDPlib
    ``eight_process``'s certificates on its convex ``exp`` rows.

    ``None`` too when ``g`` has no finite enclosure on the disjunct's box, where the
    lifted relaxation would be unbounded (counted in ``_HULL_LIFT_STATS``).
    """
    from discopt._relax.convexity import classify_constraint

    if classify_constraint(con, model):
        return None
    marker = HullPerspectiveOriginError(
        "#2614 DISCOPT_HULL_LIFT_NONCONVEX: a nonconvex non-polynomial row"
    )
    before = set(cache)
    try:
        out = _origin_free_hull_row(
            con, y_k, owned, bounds_k, cache, model, stem, new_vars, new_cons, marker
        )
    except HullPerspectiveOriginError as exc:
        if exc.__cause__ is not marker:
            raise
        _HULL_LIFT_STATS["declined_unbounded"] += 1
        return None
    _HULL_LIFT_STATS["lifted"] += 1
    made = _LIFTED_RATIO.get()
    if made is not None:
        made.update(cache[n].t.name for n in set(cache) - before)
    return out


def _hull_lift_nonconvex_enabled() -> bool:
    """Do nonconvex non-polynomial hull rows get the eps-free lifted perspective?
    (``DISCOPT_HULL_LIFT_NONCONVEX``, #2614; see ``SolverTuning``.)"""
    from discopt.solver_tuning import current as _tuning

    return bool(_tuning().hull_lift_nonconvex)


def _hull_conic_quadratic_enabled() -> bool:
    """Is the cone hull of separable convex quadratic rows on?
    (``DISCOPT_HULL_CONIC_QUADRATIC``, default ON since the #1917 panel; ``=0`` opts out)."""
    from discopt.solver_tuning import current as _tuning

    return bool(_tuning().hull_conic_quadratic)


def _hull_exact_perspective_enabled() -> bool:
    """Is the homogenized (division-free) perspective of nonconvex polynomial hull rows
    on? (``DISCOPT_HULL_EXACT_PERSPECTIVE``, #2142; see ``SolverTuning``.)"""
    from discopt.solver_tuning import current as _tuning

    return bool(_tuning().hull_exact_perspective)


def _hull_homogenize_convex_enabled() -> bool:
    """Do convex polynomial hull rows get the homogenized perspective when the declared
    GDP is not convex? (``DISCOPT_HULL_HOMOGENIZE_CONVEX``, #2614, default ON since
    its 2026-12-19 panel; see ``SolverTuning``.)"""
    from discopt.solver_tuning import current as _tuning

    return bool(_tuning().hull_homogenize_convex)


#: #2614: may a nested child lift a row (``DISCOPT_HULL_LIFT_NONCONVEX``)? Set
#: ``False`` by :func:`reformulate_gdp`'s retry after a :class:`_HullLiftNestedConflict`.
_LIFT_IN_NESTED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_LIFT_IN_NESTED", default=True
)

#: #2614: names of the ratio columns the optional lift made in this lowering (the
#: mandatory origin-free rows of #1917 are not in it). ``None`` outside.
_LIFTED_RATIO: contextvars.ContextVar[Optional[set[str]]] = contextvars.ContextVar(
    "_LIFTED_RATIO", default=None
)


#: #2614: whether this lowering gives convex polynomial disjunct rows the homogenized
#: perspective too (set by :func:`reformulate_gdp`'s second pass). ``False`` outside.
_HOMOGENIZE_CONVEX: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_HOMOGENIZE_CONVEX", default=False
)

#: #2614: per lowering pass, how many convex polynomial rows were declined by
#: :func:`_homogenized_hull_row` (and so got the eps-perspective). ``None`` outside.
_CONVEX_EPS_ROWS: contextvars.ContextVar[Optional[list[int]]] = contextvars.ContextVar(
    "_CONVEX_EPS_ROWS", default=None
)

#: #2614: lowerings by verdict (CLAUDE.md section 6: a run can prove the branch
#: fired). ``homogenize``: the lowering was not certified convex, so it was redone
#: with convex polynomial rows homogenized (``convex_rows`` of them); ``kept_convex``:
#: it was, so they kept the eps-perspective. Cumulative over the process.
_HULL_CONVEX_STATS: dict[str, int] = {"homogenize": 0, "kept_convex": 0, "convex_rows": 0}


def _lowered_convex(model: Model) -> bool:
    """Is every nonlinear row and the objective of the lowered ``model`` certified
    convex? (#2614) Only then can it take the convex route, where the eps-perspective
    of a convex row (its exact convex hull, solved by NLPs) is the better lowering;
    otherwise it goes to the spatial kernel, which relaxes ``v / yhat`` over
    ``[lb / eps, ub / eps]``."""
    from discopt._relax.convexity import classify_constraint, classify_expr
    from discopt._relax.convexity.lattice import Curvature
    from discopt.modeling.core import ObjectiveSense

    cache: dict = {}
    for c in model._constraints:
        if not isinstance(c, Constraint):
            return False
        if not _is_linear(c.body) and not classify_constraint(c, model, cache):
            return False
    obj = model._objective
    if obj is None or _is_linear(obj.expression):
        return True
    curv = classify_expr(obj.expression, model, cache)
    want = Curvature.CONVEX if obj.sense == ObjectiveSense.MINIMIZE else Curvature.CONCAVE
    return curv in (want, Curvature.AFFINE)


#: #2142: what the homogenized perspective did, per lowering row (CLAUDE.md §6: a run
#: can prove the branch fired). ``homogenized`` rows emitted; ``convex`` rows left to
#: the eps-perspective because the detector proves them convex; ``not_polynomial``
#: rows it cannot homogenize. Cumulative over the process; reset by the caller.
_HULL_EXACT_STATS: dict[str, int] = {"homogenized": 0, "convex": 0, "not_polynomial": 0}

#: Monomial-expansion caps: a row whose expansion exceeds either is left to the
#: eps-perspective (a declined row, counted as ``not_polynomial``), so a product of
#: long sums cannot blow the lowering up.
_POLY_MAX_TERMS = 512
_POLY_MAX_POWER = 8


class _NotPolynomial(ValueError):
    pass


def _polynomial_monomials(body: Expression) -> Optional[dict[tuple[str, ...], float]]:
    """``body`` as ``{sorted tuple of atoms: coefficient}``, or ``None``.

    An atom is a scalar variable's name, or :func:`_element_atom` of one element
    ``x[i]`` of an array variable. Handles those, scalar constants, ``+``, ``-``, ``*``,
    unary ``neg``, ``Σ``-sums and a nonnegative integer constant power ``** k``
    (``k <= 8``). Anything else -- a division, a function call, a whole array variable,
    a slice, a ``Parameter`` (its coefficient must stay live, #1862) -- returns
    ``None``. Zero
    coefficients (exact cancellation) are dropped, so ``x*y - y*x`` is ``{}``.
    """
    try:
        return _monomials(body)
    except _NotPolynomial:
        return None


#: Separates the variable name from the flat element in an array element's atom. No
#: name a user would write holds a NUL, so ``x[0]`` cannot be read as another variable
#: (``"x[0]"`` could: it is a legal variable name).
_ATOM_SEP = "\0"


def _element_atom(name: str, flat: int) -> str:
    """The atom (:func:`_polynomial_monomials`) of element ``flat`` of array ``name``."""
    return f"{name}{_ATOM_SEP}{flat}"


def _element(var: Expression, shape: tuple[int, ...], flat: int) -> Expression:
    """Element ``flat`` (C order) of the array ``var``."""
    idx = tuple(int(i) for i in np.unravel_index(flat, shape))
    return cast(Expression, var[idx[0] if len(idx) == 1 else idx])


def _atom_copy(atom: str, copies: dict[str, Any]) -> Optional[Expression]:
    """Disjunct ``k``'s copy of ``atom``, or ``None`` when it owns none."""
    name, sep, flat = atom.partition(_ATOM_SEP)
    copy = copies.get(name)
    if copy is None or not sep:
        return copy
    return _element(copy, copy.shape, int(flat))


def _mono_mul(a: dict, b: dict) -> dict[tuple[str, ...], float]:
    out: dict[tuple[str, ...], float] = {}
    for ka, ca in a.items():
        for kb, cb in b.items():
            key = tuple(sorted(ka + kb))
            out[key] = out.get(key, 0.0) + ca * cb
    if len(out) > _POLY_MAX_TERMS:
        raise _NotPolynomial("too many monomials")
    return {key: c for key, c in out.items() if c != 0.0}


def _monomials(expr: Expression) -> dict[tuple[str, ...], float]:
    if isinstance(expr, Variable):
        if expr.shape != ():
            raise _NotPolynomial(f"array variable {expr.name}")
        return {(expr.name,): 1.0}
    if isinstance(expr, IndexExpression):
        element = resolve_element(expr)
        if element is None:
            raise _NotPolynomial("an index that is not one element of a variable")
        return {(_element_atom(element[0].name, element[1]),): 1.0}
    if isinstance(expr, Constant):
        v = np.asarray(expr.value, dtype=float)
        if v.size != 1:
            raise _NotPolynomial("array constant")
        c = float(v.ravel()[0])
        if not np.isfinite(c):
            raise _NotPolynomial("non-finite constant")
        return {(): c} if c != 0.0 else {}
    if isinstance(expr, UnaryOp) and expr.op in ("neg", "-"):
        return {key: -c for key, c in _monomials(expr.operand).items()}
    if isinstance(expr, BinaryOp):
        if expr.op in ("+", "-"):
            out = dict(_monomials(expr.left))
            sign = 1.0 if expr.op == "+" else -1.0
            for key, c in _monomials(expr.right).items():
                out[key] = out.get(key, 0.0) + sign * c
            return {key: c for key, c in out.items() if c != 0.0}
        if expr.op == "*":
            return _mono_mul(_monomials(expr.left), _monomials(expr.right))
        if expr.op == "**" and isinstance(expr.right, Constant):
            p = np.asarray(expr.right.value, dtype=float)
            if p.size != 1:
                raise _NotPolynomial("array exponent")
            pf = float(p.ravel()[0])
            if not (pf.is_integer() and 0 <= pf <= _POLY_MAX_POWER):
                raise _NotPolynomial(f"exponent {pf!r}")
            base = _monomials(expr.left)
            out = {(): 1.0}
            for _ in range(int(pf)):
                out = _mono_mul(out, base)
            return out
        raise _NotPolynomial(f"operator {expr.op!r}")
    terms = _sumover_terms(expr)
    if terms is not None:
        out = {}
        for t in terms:
            for key, c in _monomials(t).items():
                out[key] = out.get(key, 0.0) + c
        return {key: c for key, c in out.items() if c != 0.0}
    raise _NotPolynomial(type(expr).__name__)


def _homogenized_hull_row(
    con: Constraint,
    y_k: Expression,
    copies: dict[str, Variable],
    model: Model,
    *,
    allow_convex: bool = False,
) -> Optional[tuple[Expression, Expression]]:
    """#2142: the homogenized perspective of a nonconvex polynomial disjunct row.

    For ``g(x) = sum_m c_m prod_{i in m} x_i <sense> rhs`` of degree ``d`` this returns
    ``(sum_m c_m prod_{i in m} v_i * y^(d - |m|), rhs * y^d)``: the perspective
    ``y g(v / y)`` multiplied through by ``y^(d-1)``. No division and no aux column;
    every product is between disjunct ``k``'s copies (box within the disjunct's and
    0) and ``y in [0, 1]``, so the relaxation stack sees bounded magnitudes (the
    eps-perspective's ``v / yhat`` reaches ``ub / eps`` and its products 1e27 on
    GDPlib cstr, performance-plan §114).

    Exact at integer points: ``y = 1`` gives the row itself on the copies (which equal
    ``x``); ``y = 0`` pins every copy to 0 (bound links), and the row reads ``0
    <sense> 0`` -- exactly 0 in floating point, there is no additive constant (the
    #1043 class). For ``y > 0`` it is ``y^d (g(t) - rhs) <sense> 0`` with ``t = v/y``,
    the perspective's solution set, so every convex combination of disjunct points
    is feasible (``docs/dev/data/2142-exact-hull/proposal.md`` §3).

    Returns ``None`` (the caller keeps the eps-perspective / cone) when the row is not
    a polynomial (:func:`_polynomial_monomials`), when its rhs is not a scalar, or
    when the convexity detector proves it convex: the eps-perspective is that row's
    exact convex hull, and only nonconvex rows change.
    """
    rhs_arr = np.asarray(con.rhs, dtype=float)
    mono = _polynomial_monomials(con.body) if rhs_arr.size == 1 else None
    atoms: dict[str, Expression] = {}
    for atom in {a for key in mono or () for a in key}:
        copy = _atom_copy(atom, copies)
        if copy is None:
            mono = None
            break
        atoms[atom] = copy
    if mono is None:
        _HULL_EXACT_STATS["not_polynomial"] += 1
        return None
    from discopt._relax.convexity import classify_constraint

    convex_row = bool(classify_constraint(con, model))
    if convex_row and not allow_convex:
        _HULL_EXACT_STATS["convex"] += 1
        declined = _CONVEX_EPS_ROWS.get()
        if declined is not None:
            declined[0] += 1
        return None
    # d >= 1: a row that cancels to a constant still needs ``c y <sense> rhs y`` so it
    # reads 0 <sense> 0 when the disjunct is off.
    d = max(1, max((len(key) for key in mono), default=0))
    body: Expression = _wrap(0.0)
    for key, c in mono.items():
        factors: list[Expression] = [atoms[n] for n in key]
        factors.append(_y_power(y_k, d - len(key)))
        term = factors[0]
        for f in factors[1:]:
            term = term * f
        body = body + _wrap(c) * term
    if convex_row:
        _HULL_CONVEX_STATS["convex_rows"] += 1
    else:
        _HULL_EXACT_STATS["homogenized"] += 1
    return body, _wrap(float(rhs_arr.ravel()[0])) * _y_power(y_k, d)


def _y_power(y: Expression, p: int) -> Expression:
    """``1 * y * ... * y`` (``p`` factors of ``y``), as a product chain the kernel
    factors into bilinear terms (an ``** p`` would be a monomial power term)."""
    out: Expression = _wrap(1.0)
    for _ in range(p):
        out = out * y
    return out


def _sumover_as_chain(expr: Expression) -> Expression:
    """``expr`` with every ``Σ[t1, …, tn]`` rewritten as the chain ``t1 + … + tn``.

    The equivalence :func:`_sumover_terms` states (and #1154's tests check per
    walker). Needed because ``distribute_products`` expands ``(a + b)**2`` but not
    ``(Σ[a, b])**2``, so :func:`extract_quadratic_support` abstained on every circle
    the Pyomo converter emits (``Σ[x, -2.5, -15]**2 + Σ[y, 3, -10]**2 - 36``): all 24
    disjunct rows of ``pyomo.constrained_layout_clay0203``. Only the node types a
    quadratic can be made of are rebuilt; any other node is returned as is, and the
    extractor abstains on it as before.
    """
    terms = _sumover_terms(expr)
    if terms is not None:
        out = _sumover_as_chain(terms[0])
        for t in terms[1:]:
            out = BinaryOp("+", out, _sumover_as_chain(t))
        return out
    if isinstance(expr, BinaryOp):
        return BinaryOp(expr.op, _sumover_as_chain(expr.left), _sumover_as_chain(expr.right))
    if isinstance(expr, UnaryOp):
        return UnaryOp(expr.op, _sumover_as_chain(expr.operand))
    return expr


def _conic_hull_body(
    con: Constraint,
    owned: dict[str, Variable],
    copies: dict[str, Expression],
    y_k: Variable,
    model: Model,
) -> Optional[Expression]:
    """The cone hull of ``con`` as a body ``<= 0``, or ``None`` to keep the perspective.

    For ``g = body - rhs`` (``rhs - body`` for ``>=``) recognized exactly as
    ``sum_i q_i x_i^2 + c_i x_i + d`` with every ``q_i > 0`` and no cross term,
    completing the square gives ``g = sum_i q_i (x_i - a_i)^2 - R``,
    ``a_i = -c_i / (2 q_i)``, ``R = sum_i q_i a_i^2 - d``. With ``R >= 0`` and
    ``S = sum_i (sqrt(q_i) (v_i - a_i y))^2`` the row emitted is

        sqrt(S + delta^2) <= sqrt(R + delta^2) * y + delta * (1 - y).

    At ``y = 1`` it is exactly ``S <= R`` (the disjunct's own row) and at ``y = 0``
    exactly ``S <= 0`` (``v = 0``, where the bound links already put it). Between,
    it contains the perspective ``S <= R y^2``: the right side squared exceeds
    ``R y^2 + delta^2`` by ``2 delta y (1 - y)(sqrt(R + delta^2) - delta) >= 0``.
    So it is a relaxation of the hull, exact at every integer point, and convex (a
    norm of an affine map below an affine function), which the convexity detector
    certifies. ``delta = 1e-6 * max(1, sqrt(R))`` keeps the ``sqrt`` argument away
    from 0: the exact cone ``sqrt(S) <= sqrt(R) y`` has
    an infinite derivative at its apex ``v = 0, y = 0``, where every switched-off
    disjunct sits, and
    there the NLP heuristics returned invalid-number failures (status -13 on all
    128 dive solves of one nested-circle objective) and an OA solve of the flat
    three-circle model took 6.4 s against 0.10 s smoothed. No eps division.

    Abstains -- the caller keeps the eps-perspective -- on an equality, a body with
    a Parameter (its coefficients must stay live, #1862), anything not purely
    quadratic, a cross term, a variable with no square term (a rotated cone would
    be needed), an unowned variable, and ``R < 0`` (an empty disjunct
    or rounding at a point: the perspective path keeps today's behaviour).

    ``R`` is widened by ``8 * FLOAT_EPS * (sum_i q_i a_i^2 + |d|)`` -- outward --
    to cover the rounding of the centres, the radius and the ``sqrt(q_i)``
    scalings, so a point the exact row admits is never cut off. The off
    disjunct's row is *exactly* 0 in floating point as well (a residual on a row
    that must hold at 0 is the #1043 false-infeasible class): every square term is
    ``(c * (0 - a * 0))**2 = 0`` and ``sqrt(fl(delta**2)) == delta`` for binary64
    without over/underflow (checked on 4,000 values of ``delta``: no exception).
    """
    from discopt._relax.quadratic_form import extract_quadratic_support, polynomial_degree_bound
    from discopt.modeling.core import Parameter, _iter_model_leaves, sqrt

    if con.sense == "<=":
        sign = 1.0
    elif con.sense == ">=":
        sign = -1.0
    else:
        return None
    if np.ndim(con.rhs) != 0:
        return None
    if any(isinstance(leaf, Parameter) for leaf in _iter_model_leaves(con.body)):
        return None
    body = _sumover_as_chain(con.body)
    bound = polynomial_degree_bound(body)
    if bound is None or bound > 2:
        return None  # cheap abstention before the expansion (see its docstring)
    reduced = extract_quadratic_support(body, model)
    if reduced is None:
        return None
    support, Q, c, d = reduced
    if not support:
        return None
    Q, c, d = sign * Q, sign * c, sign * (d - float(con.rhs))
    if np.any(Q - np.diag(np.diag(Q))) or not np.all(np.diag(Q) > 0.0):
        return None

    # Flat column -> disjunct k's copy of it: a scalar variable's copy, or one element
    # of an array's.
    offsets = [
        (model._flat_var_offset(v), tuple(v.shape), name)
        for name, v in owned.items()
        if v._index < len(model._variables) and model._variables[v._index] is v
    ]
    cols: list[Expression] = []
    for i in support:
        for base, shape, name in offsets:
            if base <= i < base + math.prod(shape):
                cols.append(
                    copies[name] if shape == () else _element(copies[name], shape, i - base)
                )
                break
        else:
            return None

    q = np.diag(Q)
    a = -c / (2.0 * q)
    span = float(np.sum(q * a * a))
    radius_sq = span - d
    if not radius_sq >= 0.0:
        return None
    radius_sq += 8.0 * FLOAT_EPS * (span + abs(d))

    delta = 1e-6 * max(1.0, float(np.sqrt(radius_sq)))
    squares: Expression = _wrap(delta * delta)
    for col, qi, ai in zip(cols, q, a):
        term = _wrap(float(np.sqrt(qi))) * (col - _wrap(float(ai)) * y_k)
        squares = squares + term**2
    top = float(np.sqrt(radius_sq + delta * delta))
    cone: Expression = sqrt(squares) - _wrap(top) * y_k - _wrap(delta) * (_wrap(1.0) - y_k)
    return cone


def _hull_entry_rows(dc: _DisjunctiveConstraint) -> _DisjunctiveConstraint:
    """*dc* in the form the hull takes apart: no sum, matrix product or element of a
    composite array in a body, and one row per entry of a nonlinear array body.

    An array body that is linear and has none of them stays one row. A nested
    disjunction is left to its own hull call.
    """

    def rows(con: Constraint) -> list[Constraint]:
        elements = [con.body]
        if static_shape(con.body) != () and (
            has_array_operation(con.body) or not _is_linear(con.body)
        ):
            elements = scalar_elements(con.body) or elements
        bodies = [written_out(e) for e in elements]
        if len(bodies) == 1 and bodies[0] is con.body:
            return [con]
        return [Constraint(b, con.sense, con.rhs, con.name) for b in bodies]

    disjuncts = [
        [r for c in d for r in ([c] if isinstance(c, _DisjunctiveConstraint) else rows(c))]
        for d in dc.disjuncts
    ]
    return dataclasses.replace(dc, disjuncts=disjuncts)


class HullVariableCoverageError(ValueError):
    """A disjunct body holds a variable the hull walkers cannot see.

    Raised by :func:`_assert_hull_saw_every_variable`. See its docstring for why
    this is a refusal and not a best-effort reformulation.
    """


def _nested_block_selectors(
    dc: _DisjunctiveConstraint, child_selectors: Optional[dict[int, list[Variable]]]
) -> list[Variable]:
    """The indicators of ``dc`` and of every block nested below it (#1775 G2.1).

    Only a nested ``add_disjunction`` block has them (``child_selectors``); a
    disjunction hulled on fresh selectors returns those among its new variables.
    """
    out = list((child_selectors or {}).get(id(dc), []))
    for disjunct in dc.disjuncts:
        for item in disjunct:
            if isinstance(item, _DisjunctiveConstraint):
                out.extend(_nested_block_selectors(item, child_selectors))
    return out


def _assert_hull_saw_every_variable(dc: _DisjunctiveConstraint) -> None:
    """Cross-check ``_collect_variables`` against an *independent* DAG walker.

    Everything downstream of the collector in :func:`_reformulate_disjunction_hull`
    -- the disaggregated variables, the aggregation rows ``x = Σ_k v_k``, the bound
    linking rows ``dlb·y_k ≤ v_k ≤ dub·y_k``, the substitution map handed to
    :func:`_hull_linear_substitute` / :func:`_substitute_vars` -- is keyed on it.
    A variable the collector misses is therefore not merely under-disaggregated:
    it survives into the reformulated row **un-substituted**, so the disjunct
    body is imposed *globally* rather than under its selector.

    That is not hypothetical. PR #1150 widened :func:`_is_linear` to admit
    ``SumOverExpression`` while the collector still had no case for the node.
    ``all_vars`` came back empty, no disaggregated variable was created, and hull
    emitted ``Σ[3 terms] - (0 * y0) <= 0`` — the arm's own constraint, always on,
    with its selector coefficient collapsed to zero. On a model whose true
    minimum is −30.0 both ``auto`` and ``hull`` then returned
    ``status=optimal, objective=−3.0, bound=−3.0``: a dual bound **above** the
    optimum, i.e. a false certificate (CLAUDE.md §1).

    **The check is PER CONSTRAINT BODY, and that is load-bearing.** The first
    version of this guard compared the walkers' *disjunction-wide unions*, which
    made a per-body miss invisible whenever the missed variable was collected
    from any other constraint in the same disjunction — the common case, since
    the arms of a disjunction usually constrain the same variables. Found in
    review of PR #1159 with a 6-line repro that the union form passed silently::

        X = m.continuous("X", shape=(3,), lb=0.0, ub=10.0)
        A = np.array([[1.0, 1.0, 1.0]])
        m.either_or([[(A @ X)[0] - 3.0 <= 0.0], [X[0] >= 8.0]])
        m.minimize(-(X[0] + X[1] + X[2]))     # true minimum -30.0

    ``(A @ X)[0]`` is an ``IndexExpression`` over a ``MatMulExpression``.
    :func:`_is_linear` answers ``True`` for any ``IndexExpression`` without
    inspecting its base, so the body takes the *linear* route, while
    :func:`_collect_variables` returns ``{}`` for it. ``X`` reached ``all_vars``
    from the other arm, the union check passed, and hull certified ``-3.0``.
    Measured on ``main`` too: this false certificate predates #1154. Per body,
    the guard fires on it.

    The check is deliberately built on a walker this module does not own:
    :func:`discopt.modeling.core._iter_model_leaves`, which enumerates the
    model-owning leaves (``Variable`` / ``Parameter``) and already handles
    ``SumExpression``, ``SumOverExpression``, ``MatMulExpression`` and
    ``CustomCall``. A cross-check against the *same* walker would be a no-op
    (CLAUDE.md §6): if the collector cannot see a node, neither could the probe.

    Refuses loudly rather than falling back, per CLAUDE.md §3: there is no sound
    cheaper answer here — the alternative is exactly the silent wrong row above.
    It costs no model that reformulates today. On the nonlinear route
    :func:`_body_at_zero` already raises :class:`HullPerspectiveOriginError` for
    every node type that can trip this; on the linear route the only way in is an
    ``IndexExpression`` over one of them, which is the defect class itself.
    """
    from discopt.modeling.core import Parameter, _iter_model_leaves

    for k, disjunct in enumerate(dc.disjuncts):
        for j, con in enumerate(disjunct):
            if isinstance(con, _DisjunctiveConstraint):
                continue  # checked by its own hull call (#1775 G2.1)
            collected = _collect_variables(con.body)
            missed = sorted(
                {
                    leaf.name
                    for leaf in _iter_model_leaves(con.body)
                    if not isinstance(leaf, Parameter)
                    and leaf.name not in collected
                    and leaf.size  # a zero-size variable has nothing to disaggregate
                }
            )
            if missed:
                cname = getattr(con, "name", None) or f"disjunct {k}, constraint {j}"
                raise HullVariableCoverageError(
                    f"GDP hull reformulation cannot see every variable in the body of "
                    f"{cname}: {missed} are reachable from that body's expression DAG "
                    "but were not collected from it, so they would be emitted "
                    "un-disaggregated and the disjunct's constraints would be imposed "
                    "globally (a false certificate -- see issue #1154). Reformulate "
                    "this disjunction with method='big-m', or express the body with "
                    "+/-/* so the hull walkers can take it apart."
                )


class HullPerspectiveOriginError(ValueError):
    """``g(0)`` is not finite, so the hull perspective cannot be formed.

    Raised by :func:`_body_at_zero`. See its docstring for why this is a refusal
    rather than a fallback value.
    """


class _HullLiftNestedConflict(HullPerspectiveOriginError):
    """#2614 review: a nested child's row lifted by ``DISCOPT_HULL_LIFT_NONCONVEX``
    reads a variable that is not local to its parent's disjunct (a sibling reads the
    child's selector), so the parent cannot keep it. Internal: :func:`reformulate_gdp`
    catches it and lowers again with the lift declined in nested children."""


class HullOriginCollectionError(HullPerspectiveOriginError):
    """A body variable was not collected as a disjunct variable.

    Raised by :func:`_body_at_zero` for an internal inconsistency rather than a
    ``g(0)`` that is not finite, so neither the eps-free lifted perspective nor
    the #1917 argument split may take the row: both re-raise it. A subclass of
    :class:`HullPerspectiveOriginError`, so existing handlers still refuse it.
    """


def _parametric_body_at_zero(expr: Expression, all_vars: dict[str, Variable]):
    """``g(0)`` as an expression in the model's Parameters, or ``None`` if it has none.

    :func:`_body_at_zero` reads a Parameter at its value when the lowering runs.
    That is enough inside ``Model.solve`` (it lowers again on every solve), but a
    model lowered once and re-solved after ``p.value = ...`` must cancel the new
    ``g(0)``, so the residual term is built from this expression instead. It is
    accepted only when every operation in it stays finite for any parameter
    value (``+ - *``, a non-negative integer power, ``abs``/``neg``, ``exp``,
    ``sin``, ``cos``, ``tanh``): ``log(p)`` or ``1/p`` could become undefined
    after a later value change, where the lowering can no longer refuse, so such
    a body is refused now -- as every Parameter-bearing perspective was before.
    """
    from discopt.modeling.core import Parameter, _iter_model_leaves

    if not any(isinstance(leaf, Parameter) for leaf in _iter_model_leaves(expr)):
        return None
    zeros: dict[str, Expression] = {
        name: Constant(np.zeros(tuple(v.shape))) if tuple(v.shape) else Constant(np.array(0.0))
        for name, v in all_vars.items()
    }
    g0 = _substitute_vars(expr, zeros)
    safe_funcs = {"exp", "expm1", "sin", "cos", "tanh", "abs"}
    stack = [g0]
    while stack:
        e = stack.pop()
        if isinstance(e, (Constant, Parameter)):
            continue
        if isinstance(e, IndexExpression) and isinstance(e.base, (Constant, Parameter)):
            continue
        if isinstance(e, BinaryOp) and e.op in ("+", "-", "*"):
            stack.extend((e.left, e.right))
            continue
        if isinstance(e, BinaryOp) and e.op == "**" and isinstance(e.right, Constant):
            p = np.asarray(e.right.value, dtype=np.float64)
            if p.size == 1 and float(p) >= 0 and float(p) == int(p):
                stack.append(e.left)
                continue
        if isinstance(e, UnaryOp) and e.op in ("neg", "-", "abs"):
            stack.append(e.operand)
            continue
        if isinstance(e, FunctionCall) and e.func_name in safe_funcs and len(e.args) == 1:
            stack.append(e.args[0])
            continue
        terms = _sumover_terms(e)
        if terms is not None:
            stack.extend(terms)
            continue
        raise HullPerspectiveOriginError(
            f"the body's value at the origin depends on a Parameter through "
            f"{type(e).__name__} {e!r}, which may become undefined for another "
            "parameter value; the hull perspective could then not cancel its residual "
            "on a de-selected disjunct. Use gdp_method='big-m', or move the Parameter "
            "out of that operation"
        )
    return g0


def _body_at_zero(expr: Expression, all_vars: dict[str, Variable]) -> float:
    """Evaluate a disjunct constraint body with every disjunct variable at 0.

    The Furman-Sawaya-Grossmann perspective needs ``g(0)`` to cancel the residual
    the eps clamp leaves on a de-selected disjunct (#1043). ``g(0)`` is a property
    of the *function*, not of the box: at ``y_k = 0`` the bound-linking rows pin
    every disaggregated variable to exactly 0, so ``g(0)`` is the value the row
    actually takes there, whether or not 0 lies inside the disjunct's own bounds.

    Refuses loudly (CLAUDE.md §3) when the body is not finite at the origin --
    ``log(0)``, ``1/0``, ``sqrt`` of a negative -- because there is no sound
    numeric substitute. A fabricated finite ``g(0)`` would leave an uncancelled
    eps-scale residual on the off disjunct, which is exactly the false-infeasible
    class this function exists to close. The old formulation did not refuse: it
    emitted ``f(0) * eps`` = NaN/-inf straight into the row.
    """
    _UN: dict[str, Callable[[float], float]] = {
        "neg": lambda a: -a,
        "-": lambda a: -a,
        "abs": abs,
        "exp": np.exp,
        "expm1": np.expm1,
        "log": np.log,
        "sqrt": np.sqrt,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "tanh": np.tanh,
    }
    _BIN: dict[str, Callable[[float, float], float]] = {
        "+": lambda a, b: a + b,
        "-": lambda a, b: a - b,
        "*": lambda a, b: a * b,
        "/": lambda a, b: a / b,
        "**": lambda a, b: a**b,
        "^": lambda a, b: a**b,
    }
    _NARY: dict[str, Callable[..., float]] = {"max": max, "min": min}
    from discopt.modeling.core import Parameter

    def _walk(e: Expression) -> float:
        if isinstance(e, Variable):
            if e.name not in all_vars:
                raise HullOriginCollectionError(
                    f"variable {e.name!r} appears in a disjunct body but was not "
                    "collected as a disjunct variable"
                )
            return 0.0
        if isinstance(e, (Constant, Parameter)):
            # A Parameter is read at its current value: the lowering runs again
            # on every solve (#1846). Only a single value is a scalar; an array
            # in scalar position used to answer ``np.max`` of it -- a guess.
            v = np.asarray(e.value, dtype=np.float64)
            if v.size != 1:
                raise HullPerspectiveOriginError(
                    f"array-valued {type(e).__name__} of shape {v.shape} in a scalar body"
                )
            return float(v.reshape(()))
        if isinstance(e, IndexExpression):
            if isinstance(e.base, (Constant, Parameter)):
                # The indexed ENTRY, not the whole array: ``c[0]`` with
                # ``c = [1, 5]`` read as max(c) = 5, so g(0) was wrong and the
                # eps residual on the de-selected disjunct was not cancelled.
                v = np.asarray(np.asarray(e.base.value, dtype=np.float64)[e.index])
                if v.size != 1:
                    raise HullPerspectiveOriginError(
                        f"index {e.index!r} selects {v.size} entries in a scalar body"
                    )
                return float(v.reshape(()))
            if isinstance(e.base, (Variable, BinaryOp, UnaryOp)):
                # Elementwise nodes: with every variable 0 and only scalar constants
                # (an array one is refused above) all entries are equal. A nested
                # disjunct's row over ``x[0]`` arrives as ``(v / (y + eps))[0]``.
                return _walk(e.base)
            raise HullPerspectiveOriginError(
                f"unsupported indexed expression over {type(e.base).__name__}"
            )
        if isinstance(e, UnaryOp):
            if e.op not in _UN:
                raise HullPerspectiveOriginError(f"unsupported unary op {e.op!r}")
            return float(_UN[e.op](_walk(e.operand)))
        if isinstance(e, BinaryOp):
            if e.op not in _BIN:
                raise HullPerspectiveOriginError(f"unsupported binary op {e.op!r}")
            val = _BIN[e.op](_walk(e.left), _walk(e.right))
            if isinstance(val, complex):
                # Python answers ``(-1.7) ** 0.5`` with a complex number: not real there.
                raise HullPerspectiveOriginError(
                    "the disjunct body takes a non-integer power of a negative number at "
                    "the origin; the hull perspective needs a finite g(0) to cancel the "
                    "eps residual on a de-selected disjunct. Reformulate this disjunction "
                    "with method='big-m'."
                )
            return float(val)
        sum_terms = _sumover_terms(e)
        if sum_terms is not None:
            # g(0) of a sum is the sum of the terms' g(0); left-folded to match
            # the equivalent ``t1 + ... + tn`` chain bit for bit.
            total = 0.0
            for term in sum_terms:
                total = total + _walk(term)
            return float(total)
        if isinstance(e, FunctionCall):
            args = [_walk(a) for a in e.args]
            if e.func_name in _NARY:
                return float(_NARY[e.func_name](*args))
            if e.func_name not in _UN or len(args) != 1:
                raise HullPerspectiveOriginError(f"unsupported function {e.func_name!r}")
            return float(_UN[e.func_name](args[0]))
        raise HullPerspectiveOriginError(f"unsupported expression node {type(e).__name__}")

    with np.errstate(all="raise"):
        try:
            val = _walk(expr)
        except (FloatingPointError, ValueError, ZeroDivisionError, OverflowError) as exc:
            if isinstance(exc, HullPerspectiveOriginError):
                raise
            raise HullPerspectiveOriginError(
                f"the disjunct body is not finite at the origin ({exc}); the hull "
                "perspective needs g(0) to cancel the eps residual on a de-selected "
                "disjunct. Reformulate this disjunction with method='big-m'."
            ) from exc
    if not np.isfinite(val):
        raise HullPerspectiveOriginError(
            f"the disjunct body evaluates to {val} at the origin; the hull "
            "perspective needs a finite g(0) to cancel the eps residual on a "
            "de-selected disjunct. Reformulate this disjunction with method='big-m'."
        )
    return val


def _hull_linear_substitute(
    expr: Expression,
    var_map: dict[str, Expression],
    y_k: Expression,
) -> Expression:
    """Substitute variables and scale constants by y_k for hull linear reform.

    For a linear expression ``a*x + b``, returns ``a*v_k + b*y_k`` where
    ``v_k`` is the disaggregated variable from *var_map*.
    """
    from discopt.modeling.core import Parameter

    if isinstance(expr, Variable):
        return var_map.get(expr.name, expr)
    # A Parameter is a constant for the solve, so it is part of ``b`` and is
    # scaled by y_k like a Constant -- indexed (``p[0]``) or not. Returning it
    # unscaled imposed ``b`` on the de-selected disjunct, whose disaggregated
    # variables are pinned to 0: ``if_else(y >= 1, p[0], 0)`` forced the "then"
    # branch and certified a wrong optimum (#1846).
    if isinstance(expr, (Constant, Parameter)) or (
        isinstance(expr, IndexExpression) and isinstance(expr.base, (Constant, Parameter))
    ):
        result: Expression = expr * y_k
        return result
    if isinstance(expr, IndexExpression):
        if isinstance(expr.base, Variable) and expr.base.name in var_map:
            new_base = var_map[expr.base.name]
            return IndexExpression(new_base, expr.index)
        if isinstance(expr.base, Variable):
            return expr
        # ``(x + y)[0]``
        return IndexExpression(_hull_linear_substitute(expr.base, var_map, y_k), expr.index)
    if isinstance(expr, BinaryOp):
        if expr.op in ("+", "-"):
            new_left = _hull_linear_substitute(expr.left, var_map, y_k)
            new_right = _hull_linear_substitute(expr.right, var_map, y_k)
            return BinaryOp(expr.op, new_left, new_right)
        if expr.op == "*":
            # For linear expressions, one side must be a constant
            if isinstance(expr.left, Constant):
                # const * linear_expr → const * hull_substitute(linear_expr)
                new_right = _hull_linear_substitute(expr.right, var_map, y_k)
                return BinaryOp("*", expr.left, new_right)
            if isinstance(expr.right, Constant):
                new_left = _hull_linear_substitute(expr.left, var_map, y_k)
                return BinaryOp("*", new_left, expr.right)
        if expr.op == "/":
            if isinstance(expr.right, Constant):
                new_left = _hull_linear_substitute(expr.left, var_map, y_k)
                return BinaryOp("/", new_left, expr.right)
    if isinstance(expr, UnaryOp):
        if expr.op in ("neg", "-"):
            new_operand = _hull_linear_substitute(expr.operand, var_map, y_k)
            return UnaryOp(expr.op, new_operand)
    terms = _sumover_terms(expr)
    if terms is not None:
        # Term by term: each term contributes ``a_i v_k + b_i y_k``, so the sum
        # contributes ``a v_k + b y_k`` -- the same expression the equivalent
        # ``t1 + ... + tn`` chain produces through the "+" branch above.
        return SumOverExpression([_hull_linear_substitute(t, var_map, y_k) for t in terms])
    # Fallback
    return _substitute_vars(expr, var_map)


# ── Hull reformulation helpers ──


def _collect_variables(expr: Expression) -> dict[str, Variable]:
    """Walk expression DAG and return Variable nodes keyed by name.

    Variables are deduplicated by name (Variable is not hashable due to
    ``__eq__`` returning a Constraint).
    """
    found: dict[str, Variable] = {}
    # #1565: a shared subexpression is walked once. Re-walking it can only
    # re-assign names already in ``found`` (same name, same Variable), which
    # changes neither the contents nor the insertion order, so skipping it is
    # exact. Holding the node keeps its ``id`` from being recycled mid-walk.
    seen: dict[int, Expression] = {}

    def _walk(e: Expression) -> None:
        if id(e) in seen:
            return
        seen[id(e)] = e
        if isinstance(e, Variable):
            found[e.name] = e
        elif isinstance(e, IndexExpression):
            if isinstance(e.base, Variable):
                found[e.base.name] = e.base
            else:
                _walk(e.base)
        elif isinstance(e, BinaryOp):
            _walk(e.left)
            _walk(e.right)
        elif isinstance(e, UnaryOp):
            _walk(e.operand)
        elif isinstance(e, FunctionCall):
            for arg in e.args:
                _walk(arg)
        else:
            terms = _sumover_terms(e)
            if terms is not None:
                for term in terms:
                    _walk(term)

    _walk(expr)
    return found


def _is_linear(expr: Expression) -> bool:
    """Check if expression is linear in its variables (conservative).

    Returns True only for expressions involving +, -, and * where at least
    one operand of every multiplication is a constant. Returns False for
    any nonlinear operation (**, FunctionCall, bilinear terms).
    False negatives are safe (they cause fallback to perspective functions).
    """
    # #1814: an explicit worklist, not one Python frame per level. A loop-built
    # ``x[0] + ... + x[2499]`` overflowed here when ``Model.complementarity`` asked
    # whether its operand needs a lift, at build time, outside any solve-time
    # recursion gate. The predicate is "every node reached passes its local test",
    # so the visiting order cannot change the answer.
    from discopt.modeling.core import Parameter

    stack = [expr]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, (Variable, Constant)):
            continue
        if isinstance(node, IndexExpression):
            # An element of ``exp(x)`` is as nonlinear as ``exp(x)``.
            if not isinstance(node.base, (Variable, Constant, Parameter)):
                stack.append(node.base)
            continue
        if isinstance(node, UnaryOp):
            if node.op not in ("neg", "-"):
                return False
            stack.append(node.operand)
            continue
        if isinstance(node, BinaryOp):
            if node.op in ("+", "-"):
                stack.extend((node.left, node.right))
            elif node.op == "*":
                # Linear only if at least one side is a constant
                if not (isinstance(node.left, Constant) or isinstance(node.right, Constant)):
                    return False
                stack.extend((node.left, node.right))
            elif node.op == "/":
                # x / constant is linear
                if not isinstance(node.right, Constant):
                    return False
                stack.append(node.left)
            else:
                # ** is always nonlinear
                return False
            continue
        if isinstance(node, FunctionCall):
            return False
        # #1154: the indexed summation Σ[t0, t1, ...] IS linear when every term is,
        # and is admitted as such (``DISCOPT_GDP_SUMOVER``, default ON) — but only
        # because the whole walker family moved with it. The ORDER is the lesson.
        #
        # ``_is_linear`` is a shared gate with ~10 consumers, and several read a True
        # as "and I can therefore take this apart". #1039's first attempt widened
        # this predicate ALONE, while the hull substitution family
        # (``_hull_linear_substitute`` → ``_substitute_vars`` → ``_collect_variables``)
        # and ``_bound_expression`` still had no case for the node. ``all_vars`` came
        # back empty, so hull emitted ``Σ[3 terms] - (0 * y0) <= 0`` — the disjunct
        # body imposed GLOBALLY, its selector coefficient collapsed to zero and the
        # disaggregated variables never created. That cut off the other mode and
        # certified ``optimal`` at -3.0 against a true -30.0: a dual bound ABOVE the
        # minimum, where the conservative False had produced a loud refusal. #1150
        # reverted it; #1154 shipped it with the family complete, plus
        # ``_assert_hull_saw_every_variable``, which now refuses loudly rather than
        # emitting that row for ANY node the collector cannot see.
        #
        # Two things stay true regardless. A caller that only needs "can this body
        # become one LP row" should ask ``_extract_body_coeffs`` directly — it returns
        # the row as the witness, so it cannot promise more than it delivers. And
        # widening this predicate is bound-changing (it moves the FBBT structural mask
        # at ``solver.py:3068`` and the aux-lift gate at ``factorable_reform.py:684``),
        # which is why it ships behind a flag; the §5 panel that graduated it
        # default-ON is ``docs/dev/issue-1154-gdp-sumover-panel-2026-09-04.md``.
        terms = _sumover_terms(node)
        if terms is None:
            return False
        # A sum is linear iff every term is; an empty sum is the constant 0.
        stack.extend(terms)
    return True


def _substitute_vars(
    expr: Expression,
    var_map: dict[str, Expression],
) -> Expression:
    """Return a copy of *expr* with variables renamed per *var_map*.

    *var_map* maps variable **names** to replacement expressions.
    Nodes not in the map are returned unchanged.
    """
    if isinstance(expr, Variable):
        return var_map.get(expr.name, expr)
    if isinstance(expr, IndexExpression):
        if isinstance(expr.base, Variable) and expr.base.name in var_map:
            new_base = var_map[expr.base.name]
            return IndexExpression(new_base, expr.index)
        new_base = _substitute_vars(expr.base, var_map)
        if new_base is expr.base:
            return expr
        return IndexExpression(new_base, expr.index)
    if isinstance(expr, BinaryOp):
        new_left = _substitute_vars(expr.left, var_map)
        new_right = _substitute_vars(expr.right, var_map)
        if new_left is expr.left and new_right is expr.right:
            return expr
        return BinaryOp(expr.op, new_left, new_right)
    if isinstance(expr, UnaryOp):
        new_operand = _substitute_vars(expr.operand, var_map)
        if new_operand is expr.operand:
            return expr
        return UnaryOp(expr.op, new_operand)
    if isinstance(expr, FunctionCall):
        new_args = tuple(_substitute_vars(a, var_map) for a in expr.args)
        if all(n is o for n, o in zip(new_args, expr.args)):
            return expr
        return FunctionCall(expr.func_name, *new_args)
    terms = _sumover_terms(expr)
    if terms is not None:
        new_terms = [_substitute_vars(t, var_map) for t in terms]
        if all(n is o for n, o in zip(new_terms, terms)):
            return expr
        return SumOverExpression(new_terms)
    # Constant or unknown — pass through
    return expr


def _whole_variable(expr) -> "Variable | None":
    """The `Variable` this expression denotes *in its entirety*, else ``None``.

    The bounds this module extracts are keyed by variable **name**, so they apply
    to every component of an array variable. A constraint on a *slice* of that
    array therefore must not produce one: in the hull reformulation the extracted
    bound caps every disaggregated component, so a bound taken from ``x[0]`` and
    applied to all of ``x`` cuts feasible points.

    That was a live false-optimum bug, not a hypothetical. With ``x`` of shape
    ``(3,)`` in ``[0, 10]``::

        m.either_or([[x[0] <= 1.0], [x[0] >= 9.0]])
        m.subject_to(x[0] <= 1.0)      # pin the first disjunct
        m.maximize(x[1] + x[2])        # true optimum 20.0

    the hull reformulation capped ``x[1]`` and ``x[2]`` at 1 as well and returned
    ``status=optimal, objective=2.0`` -- a wrong certificate. (``big-m`` and
    ``mbigm`` were unaffected; they do not use these bounds this way.)

    So: accept a bare `Variable`, and accept an `IndexExpression` only when it
    selects the whole variable (its shape equals the base's). Anything narrower
    yields ``None`` and the caller falls back to the variable's global bounds --
    a weaker relaxation, and a valid one.
    """
    if isinstance(expr, Variable):
        return expr
    if isinstance(expr, IndexExpression) and isinstance(expr.base, Variable):
        if tuple(getattr(expr, "shape", ())) == tuple(getattr(expr.base, "shape", ())):
            return expr.base
    return None


def _extract_disjunct_bounds(
    disjunct: list[Constraint],
    model: Model,
) -> dict[str, tuple[float, float]]:
    """Extract per-variable bounds implied by simple constraints in a disjunct.

    Scans for single-variable bound patterns (``x <= c``, ``x >= c``,
    ``x == c``) and returns the tightest implied bounds, starting from the
    variable's global bounds.

    Parameters
    ----------
    disjunct : list[Constraint]
        Constraints in one arm of a disjunction.
    model : Model
        Model with global variable bound information.

    Returns
    -------
    dict[str, tuple[float, float]]
        Mapping from variable name to (lb, ub).
    """
    from discopt._relax.scalarize import scalar_leaf_value

    bounds: dict[str, list[float]] = {}

    def _init_var(v: Variable) -> None:
        if v.name not in bounds:
            bounds[v.name] = list(variable_range(v))

    def _scalar_const(e: Expression) -> float | None:
        # #1825: only a scalar constant is one bound. An array-valued one makes the
        # row several bounds (``float()`` on it raised a TypeError); such a row is
        # skipped, which leaves the variable's global bounds -- looser, so sound.
        return scalar_leaf_value(e) if isinstance(e, Constant) else None

    for con in disjunct:
        # Identify single-variable body, possibly with constant offset
        body = con.body
        var: Variable | None = None
        offset = 0.0  # effective constraint: var (sense) rhs - offset

        if (whole := _whole_variable(body)) is not None:
            var = whole
        elif isinstance(body, BinaryOp) and body.op == "-":
            # Pattern: var - const <= 0  =>  var <= const
            if (lvar := _whole_variable(body.left)) is not None and (
                (rc := _scalar_const(body.right)) is not None
            ):
                var = lvar
                offset = -rc
            # Pattern: const - var <= 0  =>  var >= const
            elif (lc := _scalar_const(body.left)) is not None and (
                (rvar := _whole_variable(body.right)) is not None
            ):
                var = rvar
                # const - var (sense) 0  =>  -var (sense) -const  =>  var (flip) const
                # We handle this by negating and flipping sense below
                offset = lc
                # For "const - var <= 0" => var >= const
                # For "const - var >= 0" => var <= const
                _init_var(var)
                effective_rhs = offset  # the constant value
                if con.sense == "<=":
                    # const - var <= 0 => var >= const
                    bounds[var.name][0] = max(bounds[var.name][0], effective_rhs)
                elif con.sense == ">=":
                    # const - var >= 0 => var <= const
                    bounds[var.name][1] = min(bounds[var.name][1], effective_rhs)
                elif con.sense == "==":
                    bounds[var.name][0] = max(bounds[var.name][0], effective_rhs)
                    bounds[var.name][1] = min(bounds[var.name][1], effective_rhs)
                continue
        elif isinstance(body, BinaryOp) and body.op == "+":
            # Pattern: var + const <= 0  =>  var <= -const
            if (lvar := _whole_variable(body.left)) is not None and (
                (rc := _scalar_const(body.right)) is not None
            ):
                var = lvar
                offset = rc

        if var is None:
            continue

        # effective: var (sense) rhs - offset
        rhs = con.rhs - offset
        _init_var(var)

        if con.sense == "<=":
            bounds[var.name][1] = min(bounds[var.name][1], rhs)
        elif con.sense == ">=":
            bounds[var.name][0] = max(bounds[var.name][0], rhs)
        elif con.sense == "==":
            bounds[var.name][0] = max(bounds[var.name][0], rhs)
            bounds[var.name][1] = min(bounds[var.name][1], rhs)

    return {name: (lb_ub[0], lb_ub[1]) for name, lb_ub in bounds.items()}


# ── SOS constraint reformulation ──


def _unconditional_fbbt_bounds(
    model: Model, deadline: Optional[float] = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Flat root-FBBT bounds implied by ``model``'s *unconditional* rows (#1921).

    Only plain :class:`Constraint` rows (and fast-API linear rows) are kept: a
    disjunct, indicator, SOS or logical row holds only conditionally, so
    propagating it as if it always held could imply a bound that cuts a feasible
    point. Dropping rows only relaxes the feasible set, so every returned bound
    holds at every feasible point of ``model``. Returns ``None`` when FBBT proves
    the relaxation empty (the box is then meaningless as a cap).
    """
    from discopt.solver import _extract_variable_info
    from discopt.solvers._root_presolve import fbbt_budget_ms, tighten_root_bounds_with_fbbt

    rows = Model(model.name)
    rows._variables = list(model._variables)
    rows._parameters = list(model._parameters)
    rows._rebuild_name_index()
    rows._objective = model._objective
    rows._constraints = [c for c in model._constraints if type(c) is Constraint]
    rows._constraints.extend(model._builder_linear_constraints())
    _, lb, ub, int_offsets, int_sizes = _extract_variable_info(rows)
    # Capped at the caller's deadline (#1929): FBBT is anytime, so a cap only
    # leaves the box looser -- a member without a finite cap then refuses.
    lb2, ub2, infeasible, _ = tighten_root_bounds_with_fbbt(
        rows,
        lb,
        ub,
        int_offsets,
        int_sizes,
        time_limit_ms=fbbt_budget_ms(deadline),
    )
    if infeasible:
        return None
    return lb2, ub2


def _member_bounds(
    v, model: Model, flat: tuple[np.ndarray, np.ndarray] | None
) -> tuple[float, float]:
    """Interval of SOS member ``v`` in the flat box ``flat`` (``(-inf, inf)`` when
    the member's columns cannot be resolved)."""
    if flat is None:
        return -np.inf, np.inf
    lb, ub = flat
    offsets = {}
    offset = 0
    for var in model._variables:
        offsets[id(var)] = offset
        offset += var.size
    if isinstance(v, Variable) and id(v) in offsets:
        cols = np.arange(offsets[id(v)], offsets[id(v)] + v.size)
    elif isinstance(v, IndexExpression) and isinstance(v.base, Variable) and id(v.base) in offsets:
        cols = np.atleast_1d(np.arange(v.base.size).reshape(v.base.shape)[v.index])
        cols = cols.ravel() + offsets[id(v.base)]
    else:
        return -np.inf, np.inf
    lo, hi = float(np.min(lb[cols])), float(np.max(ub[cols]))
    # Outward pad: FBBT works in floating point; a cap a hair too large is still
    # valid, one a hair too small could cut a feasible point.
    pad_lo = 1e-7 * max(1.0, abs(lo)) if np.isfinite(lo) else 0.0
    pad_hi = 1e-7 * max(1.0, abs(hi)) if np.isfinite(hi) else 0.0
    return lo - pad_lo, hi + pad_hi


def _reformulate_sos(
    sc: _SOSConstraint,
    model: Model,
    add_aux_binary,
    implied_bounds: Callable | None = None,
) -> list[Constraint]:
    """Reformulate SOS Type 1 or Type 2 constraint via binary indicators.

    A member whose declared bound is infinite takes its big-M from
    ``implied_bounds(member)`` -- bounds valid at every feasible point of the
    model (root FBBT over its unconditional rows, #1921); the reformulation
    refuses only when that is infinite too.

    SOS1: At most one variable x_i can be nonzero.
      - Introduce binary z_i for each variable
      - x_i <= ub_i * z_i (linking upper bound)
      - x_i >= lb_i * z_i (linking lower bound, handles negative vars)
      - sum(z_i) <= 1

    SOS2: At most two *adjacent* variables can be nonzero.
      - Introduce binary z_i for each variable
      - x_i <= ub_i * z_i
      - x_i >= lb_i * z_i
      - sum(z_i) <= 2
      - z_i + z_j <= 1 for all non-adjacent pairs |i-j| > 1
    """
    new_cons = []
    n = len(sc.variables)

    # Create indicator binaries
    indicators = []
    for i in range(n):
        z_i = add_aux_binary(f"sos{sc.sos_type}_{sc.name or 'anon'}_{i}")
        indicators.append(z_i)

    # Linking constraints: x_i <= ub_i * z_i and x_i >= lb_i * z_i
    for i in range(n):
        v = sc.variables[i]
        # Extract bounds — v may be a Variable or IndexExpression
        lo_v, hi_v = _bound_expression(v, model)
        # #1921: the default box is the +-9.999e19 *sentinel* for "no bound", not
        # inf, so test with is_effectively_finite: an isfinite test took the
        # sentinel as a 1e20 big-M, which HiGHS rejects and which is no cap.
        if implied_bounds is not None and not (
            is_effectively_finite(lo_v) and is_effectively_finite(hi_v)
        ):
            imp_lo, imp_hi = implied_bounds(v)
            lo_v, hi_v = max(lo_v, imp_lo), min(hi_v, imp_hi)
        ub_val = hi_v if is_effectively_finite(hi_v) else np.inf
        lb_val = lo_v if is_effectively_finite(lo_v) else -np.inf

        # GDP-1 (#413): the linking constraint ``x_i <= ub_i * z_i`` uses
        # ``ub_i`` as the value x_i may take when z_i=1. A too-small ``ub_i``
        # (e.g. clamping an infinite bound to ``_DEFAULT_BIG_M``) would cap the
        # variable below its true range and cut feasible SOS points — a false
        # certificate. A large *finite* bound is a valid cap; a truly infinite
        # bound has no valid finite cap, so refuse loudly instead of clamping.
        vname = getattr(v, "name", None) or f"variable {i}"
        if not np.isfinite(ub_val):
            raise ValueError(
                f"SOS{sc.sos_type} reformulation cannot bound {vname!r} from "
                f"above (upper bound is infinite), so the linking big-M would "
                f"be invalid and could cut feasible points. Add a finite upper "
                f"bound to this variable."
            )
        if not np.isfinite(lb_val):
            raise ValueError(
                f"SOS{sc.sos_type} reformulation cannot bound {vname!r} from "
                f"below (lower bound is infinite), so the linking big-M would "
                f"be invalid and could cut feasible points. Add a finite lower "
                f"bound to this variable."
            )

        # x_i - ub_i * z_i <= 0
        new_cons.append(
            Constraint(
                body=v - _wrap(ub_val) * indicators[i],
                sense="<=",
                rhs=0.0,
                name=f"_sos{sc.sos_type}_{sc.name}_ub_{i}" if sc.name else None,
            )
        )

        # x_i - lb_i * z_i >= 0  =>  x_i >= lb_i * z_i
        if lb_val < 0:
            new_cons.append(
                Constraint(
                    body=v - _wrap(lb_val) * indicators[i],
                    sense=">=",
                    rhs=0.0,
                    name=f"_sos{sc.sos_type}_{sc.name}_lb_{i}" if sc.name else None,
                )
            )

    if sc.sos_type == 1:
        # sum(z_i) <= 1
        if n == 1:
            sum_z = indicators[0]
        else:
            sum_z = indicators[0]
            for i in range(1, n):
                sum_z = sum_z + indicators[i]
        # #2396: ``origin`` marks the row as an SOS1 selector row. A selector
        # here only *permits* its member to be nonzero, which is what lets the
        # one-hot configuration search treat the row as a selection group and
        # rank "none" last; a general ``sum(z) <= 1`` row has no such guarantee.
        new_cons.append(
            Constraint(
                body=sum_z - _wrap(1.0),
                sense="<=",
                rhs=0.0,
                name=f"_sos1_{sc.name}_sum" if sc.name else None,
                origin="sos1_selector",
            )
        )

    elif sc.sos_type == 2:
        # sum(z_i) <= 2
        if n >= 2:
            sum_z = indicators[0]
            for i in range(1, n):
                sum_z = sum_z + indicators[i]
            new_cons.append(
                Constraint(
                    body=sum_z - _wrap(2.0),
                    sense="<=",
                    rhs=0.0,
                    name=f"_sos2_{sc.name}_sum" if sc.name else None,
                )
            )

            # Non-adjacency: z_i + z_j <= 1 for |i - j| > 1
            for i in range(n):
                for j in range(i + 2, n):
                    new_cons.append(
                        Constraint(
                            body=indicators[i] + indicators[j] - _wrap(1.0),
                            sense="<=",
                            rhs=0.0,
                            name=(f"_sos2_{sc.name}_nonadj_{i}_{j}" if sc.name else None),
                        )
                    )

    return new_cons


# ---------------------------------------------------------------------------
# Logical constraint linearization
# ---------------------------------------------------------------------------


def _get_binary_var(expr: LogicalExpression):
    """Extract the underlying Variable from a BooleanVar or indexed BooleanVar."""
    if isinstance(expr, BooleanVar):
        return expr.variable
    raise TypeError(f"Expected BooleanVar as leaf, got {type(expr).__name__}")


def _to_nnf(expr: LogicalExpression) -> LogicalExpression:
    """Convert a logical expression to Negation Normal Form (NNF).

    Pushes negation inward using De Morgan's laws. Eliminates Implies and
    Equivalent by rewriting them.
    """
    if isinstance(expr, BooleanVar):
        return expr
    elif isinstance(expr, LogicalNot):
        inner = expr.operand
        if isinstance(inner, BooleanVar):
            return expr  # literal: ~Y is already NNF
        elif isinstance(inner, LogicalNot):
            return _to_nnf(inner.operand)  # double negation
        elif isinstance(inner, LogicalAnd):
            # De Morgan: ~(A & B) = ~A | ~B
            return _to_nnf(LogicalOr(LogicalNot(inner.left), LogicalNot(inner.right)))
        elif isinstance(inner, LogicalOr):
            # De Morgan: ~(A | B) = ~A & ~B
            return _to_nnf(LogicalAnd(LogicalNot(inner.left), LogicalNot(inner.right)))
        elif isinstance(inner, LogicalImplies):
            # ~(A -> B) = A & ~B
            return _to_nnf(LogicalAnd(inner.antecedent, LogicalNot(inner.consequent)))
        elif isinstance(inner, LogicalEquivalent):
            # ~(A <-> B) = (A & ~B) | (~A & B)
            return _to_nnf(
                LogicalOr(
                    LogicalAnd(inner.left, LogicalNot(inner.right)),
                    LogicalAnd(LogicalNot(inner.left), inner.right),
                )
            )
        elif isinstance(inner, LogicalAtLeast):
            # ~(sum >= k)  ≡  sum <= k-1  ≡  atmost(k-1, ops)
            return LogicalAtMost(inner.k - 1, inner.operands)
        elif isinstance(inner, LogicalAtMost):
            # ~(sum <= k)  ≡  sum >= k+1  ≡  atleast(k+1, ops)
            return LogicalAtLeast(inner.k + 1, inner.operands)
        elif isinstance(inner, LogicalExactly):
            # ~(sum == k)  ≡  sum <= k-1  |  sum >= k+1
            return _to_nnf(
                LogicalOr(
                    LogicalAtMost(inner.k - 1, inner.operands),
                    LogicalAtLeast(inner.k + 1, inner.operands),
                )
            )
        else:
            return expr
    elif isinstance(expr, LogicalAnd):
        return LogicalAnd(_to_nnf(expr.left), _to_nnf(expr.right))
    elif isinstance(expr, LogicalOr):
        return LogicalOr(_to_nnf(expr.left), _to_nnf(expr.right))
    elif isinstance(expr, LogicalImplies):
        # A -> B  ≡  ~A | B
        return _to_nnf(LogicalOr(LogicalNot(expr.antecedent), expr.consequent))
    elif isinstance(expr, LogicalEquivalent):
        # A <-> B  ≡  (A -> B) & (B -> A)
        return _to_nnf(
            LogicalAnd(
                LogicalImplies(expr.left, expr.right),
                LogicalImplies(expr.right, expr.left),
            )
        )
    else:
        return expr


def _collect_literals(clause: LogicalExpression) -> list[tuple] | None:
    """Collect literals from a disjunction (Or-tree) of literals.

    Returns a list of (Variable, positive: bool) tuples, or None if the
    expression is not a flat clause.
    """
    if isinstance(clause, BooleanVar):
        return [(_get_binary_var(clause), True)]
    elif isinstance(clause, LogicalNot) and isinstance(clause.operand, BooleanVar):
        return [(_get_binary_var(clause.operand), False)]
    elif isinstance(clause, LogicalOr):
        left = _collect_literals(clause.left)
        right = _collect_literals(clause.right)
        if left is not None and right is not None:
            return left + right
    return None


def _nnf_to_cnf_clauses(expr: LogicalExpression, model: Model, add_aux_binary) -> list[list[tuple]]:
    """Convert NNF expression to CNF clauses.

    Each clause is a list of (Variable, positive: bool) literals.
    Uses Tseitin transformation for And nodes inside Or nodes.
    """
    # Literal
    if isinstance(expr, BooleanVar):
        return [[(_get_binary_var(expr), True)]]
    elif isinstance(expr, LogicalNot) and isinstance(expr.operand, BooleanVar):
        return [[(_get_binary_var(expr.operand), False)]]

    # Conjunction: collect clauses from both sides
    elif isinstance(expr, LogicalAnd):
        left_clauses = _nnf_to_cnf_clauses(expr.left, model, add_aux_binary)
        right_clauses = _nnf_to_cnf_clauses(expr.right, model, add_aux_binary)
        return left_clauses + right_clauses

    # Disjunction: try to collect flat literals first
    elif isinstance(expr, LogicalOr):
        literals = _collect_literals(expr)
        if literals is not None:
            return [literals]
        # Not flat — use Tseitin: introduce auxiliary for each non-literal child
        left_lit = _tseitin_var(expr.left, model, add_aux_binary)
        right_lit = _tseitin_var(expr.right, model, add_aux_binary)
        return [left_lit + right_lit]

    # Cardinality atom nested inside a boolean combination: introduce a
    # Tseitin auxiliary constrained to imply the atom, then emit the
    # single-literal clause forcing that auxiliary true. Silently returning
    # [] here would widen the feasible set (issue #750).
    elif isinstance(expr, (LogicalAtLeast, LogicalAtMost, LogicalExactly)):
        return [_tseitin_var(expr, model, add_aux_binary)]

    # No expression should reach here in NNF. Refuse loudly rather than
    # silently dropping the constraint and widening the feasible set.
    raise NotImplementedError(
        f"Cannot linearize logical sub-expression of type "
        f"{type(expr).__name__!r} during GDP reformulation; refusing to "
        f"silently drop it (would widen the feasible set). See issue #750."
    )


def _tseitin_var(expr: LogicalExpression, model: Model, add_aux_binary) -> list[tuple]:
    """Create a Tseitin auxiliary for a sub-expression, return its literal.

    Returns a list of literals (usually just one) that represent this
    sub-expression, and adds the defining clauses as constraints on the model.
    """
    # If already a literal, just return it
    if isinstance(expr, BooleanVar):
        return [(_get_binary_var(expr), True)]
    if isinstance(expr, LogicalNot) and isinstance(expr.operand, BooleanVar):
        return [(_get_binary_var(expr.operand), False)]

    # Create auxiliary binary: aux -> expr
    aux = add_aux_binary("_tseitin")

    # Cardinality atom: emit the big-M implication aux -> (cardinality)
    # directly; it has no CNF-clause representation.
    if isinstance(expr, (LogicalAtLeast, LogicalAtMost, LogicalExactly)):
        for cons in _cardinality_implication_constraints(aux, expr, model, add_aux_binary):
            model._constraints.append(cons)
        return [(aux, True)]

    # Get the sub-clauses for expr
    sub_clauses = _nnf_to_cnf_clauses(expr, model, add_aux_binary)

    # For each clause C_i in the CNF of expr:
    #   aux -> C_i  (i.e., ~aux | C_i)  means if aux=1, all clauses hold
    for clause in sub_clauses:
        linear_cons = _clause_to_constraint([(aux, False)] + clause)
        model._constraints.append(linear_cons)

    # For the reverse (C_1 & C_2 & ... -> aux), we add:
    #   For each clause C_i: if all C_i satisfied, aux=1
    #   This is complex for general CNF; for soundness we just add aux=1
    #   implication. The full Tseitin encoding is only needed for equivalence.
    #   Since we only need aux -> expr (one direction) for the clause we're
    #   building, the above is sufficient for correctness.

    return [(aux, True)]


def _cardinality_implication_constraints(
    aux,
    expr: "LogicalAtLeast | LogicalAtMost | LogicalExactly",
    model: Model,
    add_aux_binary,
) -> list[Constraint]:
    """Build linear constraints encoding ``aux -> <cardinality atom>``.

    Used when a ``LogicalAtLeast`` / ``LogicalAtMost`` / ``LogicalExactly``
    atom appears nested inside a boolean combination and is lowered via a
    Tseitin auxiliary ``aux``. Only the forward implication is needed: the
    auxiliary occurs positively in exactly one clause, so it is existentially
    chosen, and ``aux -> atom`` is sufficient for soundness (see issue #750).

    Big-M form (``n`` = number of operands, ``s`` = sum of operand binaries):
      atleast(k):  s >= k*aux           (aux=0 => trivially true)
      atmost(k):   s <= n - (n-k)*aux   (aux=0 => s <= n, trivially true)
      exactly(k):  both of the above.
    """
    operands = expr.operands
    n = len(operands)
    var_sum = _operand_sum(operands, model, add_aux_binary)

    constraints: list[Constraint] = []
    if isinstance(expr, (LogicalAtLeast, LogicalExactly)):
        # s - k*aux >= 0
        constraints.append(
            Constraint(
                body=var_sum - _wrap(float(expr.k)) * aux,
                sense=">=",
                rhs=0.0,
            )
        )
    if isinstance(expr, (LogicalAtMost, LogicalExactly)):
        # s + (n-k)*aux - n <= 0
        constraints.append(
            Constraint(
                body=var_sum + _wrap(float(n - expr.k)) * aux - _wrap(float(n)),
                sense="<=",
                rhs=0.0,
            )
        )
    return constraints


def _clause_to_constraint(clause: list[tuple], name: str | None = None) -> Constraint:
    """Convert a CNF clause to a linear constraint.

    Clause: [(var1, True), (var2, False), ...] meaning (var1 | ~var2 | ...)
    Linearization: sum(positive vars) + sum(1 - negative vars) >= 1
    """
    pos_sum = _wrap(0.0)
    n_neg = 0
    for var, positive in clause:
        if positive:
            pos_sum = pos_sum + var
        else:
            pos_sum = pos_sum + (_wrap(1.0) - var)
            n_neg += 1

    return Constraint(
        body=pos_sum - _wrap(1.0),
        sense=">=",
        rhs=0.0,
        name=name,
    )


def _operand_sum(operands, model: Model, add_aux_binary) -> Expression:
    """How many of a cardinality atom's ``operands`` are true, as a linear expression."""
    total: Expression = _wrap(0.0)
    for op in operands:
        if isinstance(op, LogicalNot) and isinstance(op.operand, BooleanVar):
            total = total + (_wrap(1.0) - _get_binary_var(op.operand))
        else:
            total = total + _equivalent_binary(op, model, add_aux_binary)
    return total


def _equivalent_binary(expr: LogicalExpression, model: Model, add_aux_binary):
    """A binary equal to the truth value of ``expr``: its own for a ``BooleanVar``,
    else an auxiliary with rows for *both* directions of ``aux <-> expr``.

    Counting needs the equivalence. :func:`_tseitin_var`'s one-way ``aux -> expr``
    lets ``aux`` be 0 where ``expr`` holds, and an ``atmost`` over such auxiliaries
    would accept any number of true operands.
    """
    if isinstance(expr, BooleanVar):
        return _get_binary_var(expr)
    aux = add_aux_binary("_operand")
    lit = BooleanVar(aux)
    for half in (LogicalOr(LogicalNot(lit), expr), LogicalOr(lit, LogicalNot(expr))):
        for clause in _nnf_to_cnf_clauses(_to_nnf(half), model, add_aux_binary):
            model._constraints.append(_clause_to_constraint(clause))
    return aux


def _logical_to_linear(
    lc: "_LogicalConstraint",
    model: Model,
    add_aux_binary,
) -> list[Constraint]:
    """Convert a logical constraint to linear constraints via CNF.

    Handles special cases (AtLeast, AtMost, Exactly) directly as
    linear sums. General propositional formulas go through NNF → CNF.
    """
    expr = lc.expression
    prefix = lc.name or "_logic"

    # Special cases: cardinality constraints
    if isinstance(expr, LogicalAtLeast):
        var_sum = _operand_sum(expr.operands, model, add_aux_binary)
        return [
            Constraint(
                body=var_sum - _wrap(float(expr.k)),
                sense=">=",
                rhs=0.0,
                name=f"{prefix}_atleast",
            )
        ]

    if isinstance(expr, LogicalAtMost):
        var_sum = _operand_sum(expr.operands, model, add_aux_binary)
        return [
            Constraint(
                body=var_sum - _wrap(float(expr.k)),
                sense="<=",
                rhs=0.0,
                name=f"{prefix}_atmost",
            )
        ]

    if isinstance(expr, LogicalExactly):
        var_sum = _operand_sum(expr.operands, model, add_aux_binary)
        return [
            Constraint(
                body=var_sum - _wrap(float(expr.k)),
                sense="==",
                rhs=0.0,
                name=f"{prefix}_exactly",
            )
        ]

    # General case: NNF → CNF → linear
    nnf = _to_nnf(expr)
    clauses = _nnf_to_cnf_clauses(nnf, model, add_aux_binary)

    result = []
    for i, clause in enumerate(clauses):
        name_i = f"{prefix}_{i}" if lc.name else None
        result.append(_clause_to_constraint(clause, name=name_i))
    return result
