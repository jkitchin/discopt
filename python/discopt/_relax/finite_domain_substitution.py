"""Finite-domain substitution: a nonlinear function of discrete-valued columns as a
polynomial in their binaries (#2487).

A column ``v`` *defined* by an equality row over binaries of one at-most-one group,

    a_v * v + sum_k a_k * b_k + c = rhs,      sum_{k in G} b_k <= 1,

takes finitely many values on the model's feasible set: ``c0 = (rhs - c) / a_v`` when
no ``b_k`` is set and ``c0 + d_k`` (``d_k = -a_k / a_v``) when ``b_k`` is. Its
*indicators* ``1 - sum_k b_k`` and ``b_k`` are 1 for exactly the value it takes. A
binary-valued column is its own case (values 0 and 1, indicators ``1 - b`` and
``b``), and a fixed column has one value. So any function ``f`` of such columns
equals, at every feasible point,

    sum over value combinations  f(values) * prod of their indicators,

a polynomial in binaries, which :mod:`binary_multilinear_reform` linearizes exactly.

MINLPLib's trim-loss family is the motivating class. ``tls*`` write the bilinear
``m_j * n_kj`` as ``sqrt(i_j * x_kj)`` with ``i_j = (m_j + 1)**2`` and
``x_kj = (n_kj + 1)**2``, each defined by a unary at-most-one encoding
(``i8 - 3*b64 - 8*b65 - 15*b66 - ... == 1``). The convex route proposes integer points
whose fixed NLP is a yes/no evaluation of that point; ``tls7`` had no incumbent at
30 s. Tabulated, ``tls7`` is a 4,184-row MILP with a verified incumbent at 30 s, and
``tls2``/``tls4`` solve to optimality (``performance-plan.md`` section 140).

Exactness. Every row of the model is kept, the defining and at-most-one rows
included, so the substituted model has the same feasible set and the same objective
at each of its points; nothing here is a relaxation. A value outside its column's
bounds is dropped from the table: its indicator is 0 at every feasible point. A
term whose table holds a non-finite value is left as written.

Scope. A term is tabulated only when it is not already a polynomial over binaries
(the multilinear pass reads those directly), every column under it is defined,
binary-valued or fixed, at least one is defined, and its combinations number at
most ``_MAX_COMBOS``. Terms are the addends of each objective and constraint body.
The pass returns the model unchanged when it tabulates nothing; on its own it does
not make a model a MILP, and :func:`discopt.solver._exact_binary_multilinear_milp`
adopts the result only when the multilinear pass then yields a pure MILP.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from discopt._relax.binary_multilinear_reform import (
    _EMPTY,
    _balanced_sum,
    _collect_addends,
    _expand_to_multilinear,
    _ExpandCtx,
    _leaf_ref,
    _model_carries_unsupported_state,
    _poly_accumulate,
    _poly_mul,
    _Unsupported,
)
from discopt._relax.presolve_deadline import WalkDeadline
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Expression,
    FunctionCall,
    Model,
    Objective,
    Parameter,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    carry_builder_objective,
    carry_validation_guards,
)
from discopt.mpec import carry_complementarities

#: Largest number of value combinations tabulated for one term. ``tls12``'s largest
#: term has 16 x 7 = 112.
_MAX_COMBOS = 1024

#: The model sizes the multilinear pass accepts; a larger model is not inspected.
_MAX_ROWS = 100_000


@dataclass(frozen=True)
class _Defined:
    """A column that takes ``c0`` with no binary of ``steps`` set and ``c0 + d`` with
    ``steps[b] = d``'s binary set."""

    c0: float
    steps: tuple[tuple[tuple[int, int], float], ...]


def has_finite_domain_work(model: Model, abort_deadline: Optional[float] = None) -> bool:
    """Cheap syntactic witness: some body holds a function call (``sqrt``, ``exp``,
    ...) or a division, the shapes the multilinear pass cannot read. ``False``
    means the substitution is skipped, never that a model is mis-rewritten. Past
    ``abort_deadline`` the walk raises ``WalkDeadlineReached`` (#2833)."""
    if model._objective is None:
        return False
    bodies = [model._objective.expression]
    bodies.extend(c.body for c in model._constraints if isinstance(c, Constraint))
    walk = WalkDeadline(abort_deadline)
    for body in bodies:
        seen: set[int] = set()
        stack = [body]
        while stack:
            walk.tick()
            cur = stack.pop()
            if id(cur) in seen:
                continue
            seen.add(id(cur))
            if isinstance(cur, FunctionCall):
                return True
            if isinstance(cur, BinaryOp):
                if cur.op == "/" and not isinstance(cur.right, (Constant, Parameter)):
                    return True
                stack.extend((cur.left, cur.right))
            elif isinstance(cur, UnaryOp):
                stack.append(cur.operand)
            elif isinstance(cur, SumExpression):
                stack.append(cur.operand)
            elif isinstance(cur, SumOverExpression):
                stack.extend(cur.terms)
    return False


def substitute_finite_domain(model: Model) -> Model:
    """The model with every eligible nonlinear term tabulated over its columns'
    finite domains, or *model* itself when nothing is eligible (see module
    docstring). A budget the expansion runs into also returns *model*."""
    try:
        return _substitute(model)
    except _Unsupported:
        return model


def _substitute(model: Model) -> Model:
    obj = model._objective
    if obj is None or _model_carries_unsupported_state(model):
        return model
    if len(model._constraints) > _MAX_ROWS:
        return model
    ctx = _ExpandCtx()
    defined = _discover(model, ctx)
    if not defined:
        return model

    offsets: dict[int, int] = {}
    n = 0
    for v in model._variables:
        offsets[v._index] = n
        n += v.size
    base = np.zeros(n)
    for v in model._variables:
        lo = np.asarray(v.lb, dtype=np.float64).ravel()
        hi = np.asarray(v.ub, dtype=np.float64).ravel()
        mid = np.where(np.isfinite(lo), lo, np.where(np.isfinite(hi), hi, 0.0))
        base[offsets[v._index] : offsets[v._index] + v.size] = mid

    def flat(key: tuple[int, int]) -> int:
        return offsets[key[0]] + key[1]

    def bounds(key: tuple[int, int]) -> tuple[float, float]:
        var = next(v for v in model._variables if v._index == key[0])
        return (
            float(np.asarray(var.lb, dtype=np.float64).flat[key[1]]),
            float(np.asarray(var.ub, dtype=np.float64).flat[key[1]]),
        )

    domains: dict[tuple[int, int], Optional[list[tuple[float, dict]]]] = {}

    def domain(key: tuple[int, int]) -> Optional[list[tuple[float, dict]]]:
        if key in domains:
            return domains[key]
        out: Optional[list[tuple[float, dict]]]
        if key in defined:
            d = defined[key]
            lo, hi = bounds(key)
            tol = 1e-9 * (1.0 + max(abs(lo), abs(hi)) if math.isfinite(lo + hi) else 1.0)
            none: dict = {_EMPTY: 1.0}
            for b, _ in d.steps:
                none[frozenset((b,))] = -1.0
            cand = [(d.c0, none)] + [(d.c0 + s, {frozenset((b,)): 1.0}) for b, s in d.steps]
            out = [(val, ind) for val, ind in cand if lo - tol <= val <= hi + tol]
        elif ctx.is_bin.get(key):
            out = [(0.0, {_EMPTY: 1.0, frozenset((key,)): -1.0}), (1.0, {frozenset((key,)): 1.0})]
        else:
            out = None
        domains[key] = out
        return out

    n_terms = 0

    def rebuild(body: Expression) -> Optional[Expression]:
        nonlocal n_terms
        const, addends = _collect_addends(body)
        parts: list[Expression] = []
        changed = False
        for coef, node in addends:
            poly = _tabulate(node, model, ctx, defined, domain, base, flat)
            if poly is None:
                parts.append(node if coef == 1.0 else BinaryOp("*", Constant(coef), node))
                continue
            changed = True
            n_terms += 1
            for mono, c in poly.items():
                term: Expression = Constant(float(coef * c))
                for key in sorted(mono):
                    term = BinaryOp("*", term, ctx.refs[key])
                parts.append(term)
        if not changed:
            return None
        if const != 0.0:
            parts.append(Constant(float(const)))
        return _balanced_sum(parts)

    new_obj = rebuild(obj.expression)
    # The bulk rows live only in the source's builder; linear, they need no rewrite.
    new_cons: list[Constraint] = model._builder_linear_constraints()
    for c in model._constraints:
        body = rebuild(c.body)
        new_cons.append(c if body is None else Constraint(body, c.sense, c.rhs, c.name))
    if n_terms == 0:
        return model

    new_model = Model(model.name)
    new_model._variables = list(model._variables)
    new_model._parameters = list(model._parameters)
    new_model._rebuild_name_index()
    new_model._constraints = new_cons
    new_model._objective = (
        obj if new_obj is None else Objective(expression=new_obj, sense=obj.sense)
    )
    carry_builder_objective(model, new_model)  # fast-API objective; no new columns here
    setattr(new_model, "_finite_domain_terms", n_terms)  # noqa: B010
    carry_complementarities(model, new_model, pass_name="finite-domain substitution")
    carry_validation_guards(model, new_model)
    return new_model


def _linear(body: Expression, ctx: _ExpandCtx) -> Optional[tuple[float, dict]]:
    """``(constant, {key: coefficient})`` of an affine body, else ``None``."""
    const, addends = _collect_addends(body)
    coefs: dict[tuple[int, int], float] = {}
    for coef, node in addends:
        ref = _leaf_ref(node)
        if ref is None:
            if isinstance(node, (Constant, Parameter)):
                try:
                    poly = _expand_to_multilinear(node, ctx)
                except _Unsupported:
                    return None
                const += coef * poly.get(_EMPTY, 0.0)
                continue
            return None
        fixed = ctx.fixed_value(ref[0], ref[1])
        if fixed is not None:
            const += coef * fixed
            continue
        key = ctx.register(*ref)
        coefs[key] = coefs.get(key, 0.0) + coef
    return const, {k: c for k, c in coefs.items() if c != 0.0}


def _discover(model: Model, ctx: _ExpandCtx) -> dict[tuple[int, int], _Defined]:
    """The defined columns: an equality row with one non-binary column whose other
    columns are binaries all in one at-most-one group."""
    rows: list[tuple[Constraint, float, dict]] = []
    for c in model._constraints:
        lin = _linear(c.body, ctx)
        if lin is not None and lin[1]:
            rows.append((c, lin[0], lin[1]))

    groups: list[frozenset] = []
    for c, const, coefs in rows:
        if not all(ctx.is_bin[k] for k in coefs):
            continue
        values = set(coefs.values())
        if len(values) != 1:
            continue
        a = values.pop()
        limit = (float(c.rhs) - const) / a  # sum b (sense flipped when a < 0)
        sense = c.sense if a > 0 else {"<=": ">=", ">=": "<=", "==": "=="}[c.sense]
        if (sense == "<=" and 1.0 <= limit < 2.0) or (sense == "==" and limit == 1.0):
            groups.append(frozenset(coefs))
    if not groups:
        return {}

    defined: dict[tuple[int, int], _Defined] = {}
    for c, const, coefs in rows:
        if c.sense != "==":
            continue
        free = [k for k in coefs if not ctx.is_bin[k]]
        if len(free) != 1 or free[0] in defined:
            continue
        v = free[0]
        a_v = coefs[v]
        steps = tuple(sorted((k, -a / a_v) for k, a in coefs.items() if k != v))
        if not steps:
            continue
        keys = frozenset(k for k, _ in steps)
        if not any(keys <= g for g in groups):
            continue
        defined[v] = _Defined(c0=(float(c.rhs) - const) / a_v, steps=steps)
    return defined


def _leaf_keys(node: Expression, ctx: _ExpandCtx) -> Optional[set]:
    """The scalar columns under *node*, or ``None`` at a node this pass cannot see
    through (a ``dm.custom`` call, an array-valued reference, ...)."""
    keys: set = set()
    seen: set[int] = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        ref = _leaf_ref(cur)
        if ref is not None:
            if ctx.fixed_value(ref[0], ref[1]) is None:
                keys.add(ctx.register(*ref))
            continue
        if isinstance(cur, (Constant, Parameter)):
            continue
        if isinstance(cur, BinaryOp):
            stack.extend((cur.left, cur.right))
        elif isinstance(cur, UnaryOp):
            stack.append(cur.operand)
        elif isinstance(cur, FunctionCall):
            stack.extend(cur.args)
        elif isinstance(cur, SumExpression):
            stack.append(cur.operand)
        elif isinstance(cur, SumOverExpression):
            stack.extend(cur.terms)
        else:
            return None
    return keys


def _tabulate(node, model, ctx, defined, domain, base, flat) -> Optional[dict]:
    """*node*'s polynomial over its columns' indicators, or ``None`` when the term
    is out of scope (see module docstring)."""
    if _leaf_ref(node) is not None or isinstance(node, (Constant, Parameter)):
        return None
    try:
        expanded = _expand_to_multilinear(node, ctx)
    except _Unsupported:
        pass
    else:
        if all(len(m) < 2 or all(ctx.is_bin[k] for k in m) for m in expanded):
            return None  # a polynomial over binaries: the multilinear pass reads it
    keys = _leaf_keys(node, ctx)
    if not keys or not any(k in defined for k in keys):
        return None
    ordered = sorted(keys)
    doms = [domain(k) for k in ordered]
    if any(d is None or not d for d in doms):
        return None
    if math.prod(len(d) for d in doms) > _MAX_COMBOS:
        return None
    from discopt._point_eval import compile_point_fn

    fn = compile_point_fn(node, model)
    x = base.copy()
    positions = [flat(k) for k in ordered]
    out: dict = {}
    for combo in itertools.product(*doms):
        for pos, (val, _) in zip(positions, combo, strict=True):
            x[pos] = val
        with np.errstate(all="ignore"):
            f = float(np.asarray(fn(x), dtype=np.float64).reshape(()))
        if not math.isfinite(f):
            return None
        if f == 0.0:
            continue
        term: dict = {_EMPTY: f}
        for _, ind in combo:
            term = _poly_mul(term, ind, ctx)
        _poly_accumulate(out, term, ctx, 1.0)
    return out
