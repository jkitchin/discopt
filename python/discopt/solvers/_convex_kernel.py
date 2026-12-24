"""Convex LP-OA branch-and-cut kernel — production producer + routing gate (#798).

The native Rust kernel (`discopt._rust.solve_convex_tree_py`) certifies convex
MINLPs of the `rsyn*`/`syn*` family far faster than the NLP-BB path (measured:
all 4 panel instances certified in ~24 s vs NLP-BB timing out uncertified at
120 s each). This module is the analyze-once producer + the **soundness gate**
that decides whether a model may be routed to it.

## Soundness gate (do NOT relax)

The kernel outer-approximates every nonlinear constraint by first-order tangents,
which is a VALID relaxation only for CONVEX `≤` rows. A model is routed here ONLY
when ALL of these hold; otherwise `build_convex_spec` returns ``None`` and the
caller keeps the (always-correct) NLP-BB path:

* the objective is LINEAR (its gradient is constant);
* every nonlinear constraint decomposes into composite-of-affine form
  ``g(x) = a·x + b + Σ_t coeff_t·func_t(p_t·x + q_t)``;
* each such term is CONVEX in the constraint's ``≤`` normal form — a convex
  ``func`` (exp) with ``coeff ≥ 0``, or a concave ``func`` (log/sqrt/log1p) with
  ``coeff ≤ 0`` (a ``≥`` row is negated to ``≤`` first, flipping every sign);
* nonlinear EQUALITY constraints are never routed (a nonlinear equality is not a
  convex feasible set).

Routing an unproven-convex model would give an unsound (too-tight) dual bound and
a possible false ``optimal`` — so the gate is conservative by construction: any
unrecognized function, non-affine argument, bilinear term, or wrong-curvature
term makes the whole model fall back.

## Perspective terms (#865)

Hull-reformulated (``*hfsg``) models — ``syn*hfsg``, ``rsyn*hfsg``, and the rest of
the smoothed-hull family — write their disjunctive nonlinearities as the
**perspective** ``s·f(a/s)``, e.g. ``syn05hfsg``'s

    (x2/ε − log(x0/ε + 1)) · ε ≤ 0 ,    ε = 0.001 + 0.999·y ,  y binary

which distributes to ``x2 − ε·log(x0/ε + 1) ≤ 0``. Syntactically this is a product
of two non-constant subexpressions, so the plain gate rejected it as a "bilinear
product"; mathematically it is nothing of the sort — the perspective of a convex
``f`` is JOINTLY CONVEX in ``(a, s)`` on ``s > 0``, and ``a``/``s`` are affine in
``x``, so ``s·f(a/s)`` is convex in ``x``. Admitting it is recognising convexity the
syntactic gate missed, not loosening anything.

A perspective term is accepted only when ALL of these hold (else the model falls
back exactly as before):

* the same curvature rule as a plain term — ``sign(coeff)·curvature(func) ≥ 0``;
* ``s > 0`` PROVEN by interval arithmetic over the variable box (this is the
  convexity precondition — the perspective is convex only on the open half-space
  ``s > 0``; the smoothing floor ``0.001`` is exactly what makes it hold here);
* ``a/s`` lies inside ``func``'s domain over the box, so value and tangent are
  finite everywhere the kernel can evaluate them.

Bounds enter the gate here, so an unbounded/undetermined box is a refusal, not a
guess.

## Quadratic inner function (#879)

The inner ``func`` may also be a ``** 2`` (see ``_pow_as_sqr``), whose perspective
``s·(a/s)² = a²/s`` is quadratic-over-linear — the ``clay*hfsg`` hull shape. Only
the exponent 2 is admitted; every other power (odd, fractional, negative, or
variable) is nonconvex, domain-restricted, or signomial, and keeps falling back,
as does a non-affine base such as ``(log x)²``.

This term class was withdrawn once (the evidence is recorded in #879): routing
``clay0303hfsg`` reported
``optimal`` at three mutually inconsistent objectives (28351.42 / 36397.83 /
55092.52), each worse than a point the default path attains, which read as a dual
bound sitting above the true optimum. It was not. Those three numbers were
**incumbents**, published as certified by the tree bug #871 fixed — a subtree
silently discarded on a `numerical` node LP, after which the reported ``bound``
fell back to the incumbent's own objective. Re-measured with that fix in place,
the ``a²/s`` relaxation is sound at every separation setting (root safe bound
``0.0`` vs the optimum ``26669.11``, i.e. valid and merely weak), and
``clay0303hfsg`` now certifies ``26669.1096`` against its MINLPLib reference.

The lesson that *does* stand: exactness and convexity of the marshaled rows are
not sufficient evidence to admit a term class. A routed instance's certified
objective must be checked against a known optimum —
``test_convex_kernel_perspective_865.py`` does that here, with the reference
value in ``python/tests/data/known_optima.toml``.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from discopt.modeling.core import SolveResult

import numpy as np

from discopt import _timing
from discopt._flat_index import flat_index_in_shape
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    FunctionCall,
    IndexExpression,
    UnaryOp,
    Variable,
)

# func -> (numpy value, curvature) where curvature is +1 convex, -1 concave.
# A term coeff*func(affine) is convex iff sign(coeff) * curvature >= 0.
_FUNC = {
    "log": (np.log, -1),
    "log1p": (np.log1p, -1),
    "sqrt": (np.sqrt, -1),
    "exp": (np.exp, +1),
    "expm1": (np.expm1, +1),
    # `sqr` has no FunctionCall spelling — it is how a `** 2` node is admitted
    # (see `_pow_as_sqr`). Its perspective `s·(a/s)² = a²/s` is
    # quadratic-over-linear, the `clay*hfsg` hull shape.
    "sqr": (np.square, +1),
}
# Rust term_func codes (must match ConvexFunc in convex_kernel.rs).
_FUNC_CODE = {"log": 0, "exp": 1, "sqrt": 2, "log1p": 3, "sqr": 4, "expm1": 5}


logger = logging.getLogger(__name__)


class NotConvexKernel(Exception):
    """The model cannot be soundly routed to the convex kernel (→ NLP-BB)."""


def _flat_offsets(model) -> dict[int, int]:
    off, cur = {}, 0
    for v in model._variables:
        off[v._index] = cur
        cur += v.size
    return off


def _col_of(node, offsets: dict[int, int]) -> int:
    if isinstance(node, Variable):
        if node.size != 1:
            raise NotConvexKernel("array variable used as scalar")
        return offsets[node._index]
    if isinstance(node, IndexExpression) and isinstance(node.base, Variable):
        base = node.base
        # ``int(idx)`` sent ``x[-1]`` to the slot of the variable declared before
        # ``x`` (the #941/#1952 pattern) and a partial index to one wrong scalar.
        flat = flat_index_in_shape(node.index, tuple(base.shape or ()))
        if flat is None:
            raise NotConvexKernel("index does not name one scalar element")
        return offsets[base._index] + flat
    raise NotConvexKernel("non-variable leaf")


class _Decomp:
    """Affine part + composite terms.

    A term is ``{coeff, func, arg_aff, arg_const, sc_aff, sc_const}``. With
    ``sc_aff is None`` it denotes ``coeff·func(arg)``; otherwise it denotes the
    perspective ``coeff·s·func(arg/s)`` with ``s = sc_aff·x + sc_const``.
    """

    __slots__ = ("aff", "const", "terms")

    def __init__(self):
        self.aff: dict[int, float] = {}
        self.const: float = 0.0
        self.terms: list[dict] = []

    def scale(self, k: float) -> _Decomp:
        self.const *= k
        for c in list(self.aff):
            self.aff[c] *= k
        for t in self.terms:
            t["coeff"] *= k
        return self

    def add(self, other: _Decomp) -> _Decomp:
        self.const += other.const
        for c, v in other.aff.items():
            self.aff[c] = self.aff.get(c, 0.0) + v
        self.terms.extend(other.terms)
        return self


def _as_const(node) -> Optional[float]:
    if isinstance(node, Constant) and node.value.ndim == 0:
        return float(node.value)
    return None


def _decompose(node, offsets) -> _Decomp:
    """Decompose into affine + composite-univariate terms, or raise."""
    d = _Decomp()
    c = _as_const(node)
    if c is not None:
        d.const = c
        return d
    if isinstance(node, (Variable, IndexExpression)):
        d.aff[_col_of(node, offsets)] = 1.0
        return d
    if isinstance(node, UnaryOp):
        if node.op == "neg":
            return _decompose(node.operand, offsets).scale(-1.0)
        raise NotConvexKernel(f"unary {node.op}")
    if isinstance(node, BinaryOp):
        if node.op == "+":
            return _decompose(node.left, offsets).add(_decompose(node.right, offsets))
        if node.op == "-":
            return _decompose(node.left, offsets).add(_decompose(node.right, offsets).scale(-1.0))
        if node.op == "*":
            lc, rc = _as_const(node.left), _as_const(node.right)
            if lc is not None:
                return _decompose(node.right, offsets).scale(lc)
            if rc is not None:
                return _decompose(node.left, offsets).scale(rc)
            # Neither factor is constant. Before declaring it bilinear, try the
            # PERSPECTIVE shape `s · h(·/s)` (#865): if one factor is an affine `s`
            # and the other is built from `·/s` ratios, the product is a sum of
            # affine terms and perspectives — convex, not bilinear.
            return _try_perspective(node, offsets)
        if node.op == "/":
            rc = _as_const(node.right)
            if rc is not None and rc != 0.0:
                return _decompose(node.left, offsets).scale(1.0 / rc)
            raise NotConvexKernel("division by non-constant")
        if node.op == "**":
            return _pow_as_sqr(node, _decompose, offsets)
        raise NotConvexKernel(f"binary {node.op}")
    if isinstance(node, FunctionCall):
        if node.func_name not in _FUNC:
            raise NotConvexKernel(f"unsupported func {node.func_name}")
        if len(node.args) != 1:
            raise NotConvexKernel(f"multi-arg func {node.func_name}")
        arg = _decompose(node.args[0], offsets)
        if arg.terms:
            raise NotConvexKernel("non-affine function argument")
        d.terms.append(_term(1.0, node.func_name, arg.aff, arg.const))
        return d
    raise NotConvexKernel(f"node {type(node).__name__}")


def _pow_as_sqr(node, decompose_fn, offsets) -> _Decomp:
    """``base ** 2`` → a convex ``sqr`` term over an affine base; else refuse.

    Only the exponent 2 is admitted. Every other power (odd, fractional, negative,
    or variable) is either nonconvex, domain-restricted, or a signomial — none of
    which this gate may wave through, so they keep falling back. ``decompose_fn``
    is the caller's decomposer, so this works unchanged in ratio space: the base of
    ``(x/s)**2`` decomposes to the ratio ``x/s``, and the surrounding lift turns the
    term into the perspective ``s·(a/s)² = a²/s``.
    """
    e = _as_const(node.right)
    if e is None:
        raise NotConvexKernel("variable exponent")
    if e != 2.0:
        raise NotConvexKernel(f"power {e:g}")
    base = decompose_fn(node.left, offsets)
    if base.terms:
        raise NotConvexKernel("non-affine power base")
    d = _Decomp()
    d.terms.append(_term(1.0, "sqr", base.aff, base.const))
    return d


def _term(coeff, func, arg_aff, arg_const, sc_aff=None, sc_const=0.0) -> dict:
    return {
        "coeff": coeff,
        "func": func,
        "arg_aff": arg_aff,
        "arg_const": arg_const,
        "sc_aff": sc_aff,
        "sc_const": sc_const,
    }


# ── perspective recognition (#865) ────────────────────────────────────────────


def _affine_of(node, offsets) -> _Decomp:
    """Decompose `node`, requiring it to be purely affine (no composite terms)."""
    d = _decompose(node, offsets)
    if d.terms:
        raise NotConvexKernel("non-affine factor")
    return d


def _same_affine(a: _Decomp, b: _Decomp) -> bool:
    """True iff two affine forms are the same expression (coefficient-wise, EXACTLY).

    #2690: this used to allow a 1e-12 difference per coefficient, which accepted
    the denominator ``s + 2**-40*w`` as the scale ``s``. With ``w`` up to
    ``2**40`` that "negligible" term is the whole range ``[0, 1]``, and the
    perspective rewrite replaced ``s*(x/(s+u))**2`` by ``x**2/s`` -- up to 4x
    larger -- cutting off the optimum. No absolute tolerance on a coefficient is
    sound when the variable it multiplies is unbounded in scale; the denominator
    must BE the scale. Both decompose from the model's own expression, so a true
    match is bit-identical.
    """
    vals = [a.const, b.const, *a.aff.values(), *b.aff.values()]
    if not all(math.isfinite(v) for v in vals):
        return False
    if a.const != b.const:
        return False
    for col in set(a.aff) | set(b.aff):
        if a.aff.get(col, 0.0) != b.aff.get(col, 0.0):
            return False
    return True


def _try_perspective(node, offsets) -> _Decomp:
    """Decompose `L * R` as a perspective, or raise ``bilinear product``.

    One factor must be an affine `s`; the other must decompose in "ratio space"
    (every occurrence of a variable divided by that same `s`). Multiplying the
    ratio-space form back by `s` clears every division, leaving affine terms plus
    perspective terms — see the module docstring.
    """
    for scale_node, inner_node in ((node.left, node.right), (node.right, node.left)):
        try:
            s = _affine_of(scale_node, offsets)
        except NotConvexKernel:
            continue
        if not s.aff:  # a constant `s` is the plain scaling case, handled above
            continue
        try:
            return _lift_by_scale(_decompose_over(inner_node, s, offsets), s)
        except NotConvexKernel:
            continue
    raise NotConvexKernel("bilinear product")


def _decompose_over(node, s: _Decomp, offsets) -> _Decomp:
    """Decompose `node` in *ratio space* relative to the affine scale `s`.

    The returned ``_Decomp`` is read with its ``aff`` coefficients applying to the
    ratios ``x_col / s`` rather than to ``x_col`` (``const`` and the term arguments'
    affine parts follow the same convention). A bare variable — anything NOT under a
    ``/ s`` — is a genuine bilinear factor and raises.
    """
    d = _Decomp()
    c = _as_const(node)
    if c is not None:
        d.const = c
        return d
    if isinstance(node, UnaryOp):
        if node.op == "neg":
            return _decompose_over(node.operand, s, offsets).scale(-1.0)
        raise NotConvexKernel(f"unary {node.op}")
    if isinstance(node, BinaryOp):
        if node.op == "+":
            return _decompose_over(node.left, s, offsets).add(
                _decompose_over(node.right, s, offsets)
            )
        if node.op == "-":
            return _decompose_over(node.left, s, offsets).add(
                _decompose_over(node.right, s, offsets).scale(-1.0)
            )
        if node.op == "*":
            lc, rc = _as_const(node.left), _as_const(node.right)
            if lc is not None:
                return _decompose_over(node.right, s, offsets).scale(lc)
            if rc is not None:
                return _decompose_over(node.left, s, offsets).scale(rc)
            raise NotConvexKernel("bilinear product")
        if node.op == "/":
            rc = _as_const(node.right)
            if rc is not None and rc != 0.0:
                return _decompose_over(node.left, s, offsets).scale(1.0 / rc)
            den = _affine_of(node.right, offsets)
            if not _same_affine(den, s):
                raise NotConvexKernel("division by non-constant")
            num = _affine_of(node.left, offsets)
            # `(a·x + b)/s` would contribute `b/s`, which is not a ratio of the
            # admitted form; only a constant-free numerator is representable.
            if num.const != 0.0:  # #2690: exactly; any constant contributes b/s
                raise NotConvexKernel("perspective numerator has a constant")
            d.aff = dict(num.aff)
            return d
        if node.op == "**":
            return _pow_as_sqr(node, lambda nd, off: _decompose_over(nd, s, off), offsets)
        raise NotConvexKernel(f"binary {node.op}")
    if isinstance(node, FunctionCall):
        if node.func_name not in _FUNC:
            raise NotConvexKernel(f"unsupported func {node.func_name}")
        if len(node.args) != 1:
            raise NotConvexKernel(f"multi-arg func {node.func_name}")
        arg = _decompose_over(node.args[0], s, offsets)
        if arg.terms:
            raise NotConvexKernel("non-affine function argument")
        d.terms.append(_term(1.0, node.func_name, arg.aff, arg.const))
        return d
    # A `Variable`/`IndexExpression` reached here is NOT under a `/s`, so the
    # product really is bilinear.
    raise NotConvexKernel("bilinear product")


def _lift_by_scale(r: _Decomp, s: _Decomp) -> _Decomp:
    """Multiply a ratio-space decomposition `r` by its scale `s`.

    * ``Σ k·(x_c/s) · s`` → the plain affine ``Σ k·x_c``;
    * ``b · s`` → the affine ``b·s``;
    * ``k·f(Σ a_j (x_j/s) + q) · s`` → the perspective ``k·s·f(A/s)`` with the
      affine numerator ``A = Σ a_j x_j + q·s``, since ``Σ a_j x_j/s + q = A/s``.
    """
    d = _Decomp()
    d.aff = dict(r.aff)
    if r.const:
        for col, k in s.aff.items():
            d.aff[col] = d.aff.get(col, 0.0) + r.const * k
        d.const += r.const * s.const
    for t in r.terms:
        q = t["arg_const"]
        arg_aff = dict(t["arg_aff"])
        for col, k in s.aff.items():
            arg_aff[col] = arg_aff.get(col, 0.0) + q * k
        d.terms.append(_term(t["coeff"], t["func"], arg_aff, q * s.const, dict(s.aff), s.const))
    return d


# Below this the perspective `s·f(a/s)` is numerically meaningless (and `1/s`
# unusable), so a box that cannot prove `s` above it is a refusal, not a guess.
_MIN_SCALE = 1e-9


def _aff_interval(aff: dict[int, float], const: float, lb, ub) -> tuple[float, float]:
    """Interval of `aff·x + const` over the box `[lb, ub]` (may be ±inf)."""
    lo = hi = const
    for col, k in aff.items():
        if k == 0.0:
            continue
        if k > 0.0:
            lo += k * lb[col]
            hi += k * ub[col]
        else:
            lo += k * ub[col]
            hi += k * lb[col]
    return lo, hi


def _assert_convex_le(d: _Decomp, lb, ub) -> None:
    """Every term of a `≤`-normal-form g must be provably convex, else raise."""
    for t in d.terms:
        _val, curv = _FUNC[t["func"]]
        # convex iff sign(coeff)*curvature >= 0 (coeff==0 term is trivially fine).
        # This rule is the same for a plain term and for its perspective: the
        # perspective of a convex function is jointly convex on `s > 0`.
        # #2690: EXACT sign test. A -1e-15 allowance admitted -2**-50*(2**25*z)**2,
        # i.e. -z**2 -- the scale lives inside the argument, so the outer
        # coefficient's magnitude says nothing about the term's curvature.
        if not math.isfinite(t["coeff"]):
            raise NotConvexKernel(f"non-finite term coefficient {t['coeff']!r}")
        if t["coeff"] * curv < 0.0:
            raise NotConvexKernel(
                f"nonconvex term coeff={t['coeff']:+.3g} func={t['func']} (curv={curv:+d})"
            )
        if t["sc_aff"] is None:
            continue
        # `s > 0` is the perspective's convexity precondition — PROVE it on the box.
        s_lo, _s_hi = _aff_interval(t["sc_aff"], t["sc_const"], lb, ub)
        if not (s_lo >= _MIN_SCALE):
            raise NotConvexKernel(f"perspective scale not provably positive (lo={s_lo:.3g})")
        # With `s > 0`, `sign(a/s) == sign(a)`, so the domain of `f(a/s)` reduces to
        # a condition on the numerator's interval (log1p needs `a/s > −1` ⟺ `a+s > 0`).
        a_lo, _a_hi = _aff_interval(t["arg_aff"], t["arg_const"], lb, ub)
        func = t["func"]
        if func == "log" and not (a_lo > 0.0):
            raise NotConvexKernel(f"perspective log argument not provably positive ({a_lo:.3g})")
        if func == "sqrt" and not (a_lo >= 0.0):
            raise NotConvexKernel(f"perspective sqrt argument not provably >= 0 ({a_lo:.3g})")
        if func == "log1p":
            sum_aff = dict(t["arg_aff"])
            for col, k in t["sc_aff"].items():
                sum_aff[col] = sum_aff.get(col, 0.0) + k
            lo, _hi = _aff_interval(sum_aff, t["arg_const"] + t["sc_const"], lb, ub)
            if not (lo > 0.0):
                raise NotConvexKernel(f"perspective log1p argument out of domain ({lo:.3g})")


#: #1678: this route returns from ``Model.solve`` before ``solve_model``, so it
#: names itself; it used to publish ``algorithm_route=None``.
_ROUTE = "convex-kernel: discopt Rust convex LP-OA branch-and-cut kernel (big-M)"


def build_convex_spec(model, bounds=None) -> Optional[dict]:
    """Marshal `model` into the flat arrays for `solve_convex_tree_py`, or `None`.

    Returns ``None`` (→ keep the NLP-BB path) whenever the model is not provably a
    convex composite-of-affine MINLP per the soundness gate in the module docstring.
    """
    try:
        return _build(model, bounds)
    except NotConvexKernel:
        return None


def _degree_linear(m) -> bool:
    """Whether the Rust degree analysis proves *m*'s objective and every row linear.

    The early-refusal test of #1712. ``False`` only means "not proven", which sends
    the model on to the tape-based checks exactly as before -- so a model the repr
    cannot be built for is not an error here; it is the pre-#1712 path. The reason
    is logged rather than raised or reported as a fallback: nothing falls back.
    """
    from discopt._repr_cache import readonly_model_repr

    try:
        rep = readonly_model_repr(m)  # only queried below
    except Exception as exc:  # noqa: BLE001 - "not proven linear": the tape decides
        logger.debug("convex kernel: no Rust repr for the linearity pre-check (%s)", exc)
        return False
    if not rep.is_objective_linear():
        return False
    return all(rep.is_constraint_linear(i) for i in range(rep.n_constraints))


def _proven_linear(m):
    """``(objective_linear, row_linear[])`` from the Rust degree analysis, or ``None``.

    The proof the kernel's linear/nonlinear split rests on: a sampled Jacobian test
    cannot tell a linear row from one whose curvature is small relative to its slope.
    ``None`` (no repr, or rows that do not map 1:1 onto ``m._constraints``) proves
    nothing, so the caller treats every row as nonlinear and the objective as unproven.
    """
    from discopt._repr_cache import readonly_model_repr

    try:
        rep = readonly_model_repr(m)
    except Exception as exc:  # noqa: BLE001 - "not proven": the caller refuses
        logger.debug("convex kernel: no Rust repr for the linearity proof (%s)", exc)
        return None
    if int(rep.n_constraints) != len(m._constraints):
        return None
    rows = np.array([rep.is_constraint_linear(i) for i in range(rep.n_constraints)], bool)
    return bool(rep.is_objective_linear()), rows


def _build(model, bounds) -> dict:
    from discopt._relax.model_utils import flat_variable_bounds
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.modeling.core import VarType
    from discopt.transformations import get as _get_transformation

    # Big-M is not a hard-coded override of the caller's choice (#1678): the one
    # caller, ``Model.solve``, enters this kernel only when ``gdp_method`` is
    # ``"big-m"`` (its default), so this IS the requested lowering. Per-disjunction
    # ``method=`` overrides are still honoured (``respect_disjunction_methods``
    # defaults to True). ``gdp_method="hull"``/``"loa"``/... never reach here.
    m = _get_transformation("gdp").apply(model, method="big-m")
    lb, ub = flat_variable_bounds(m)
    n = len(lb)
    lb = lb.astype(float)
    ub = ub.astype(float)

    is_int = np.zeros(n, bool)
    k = 0
    for v in m._variables:
        for _ in range(v.size):
            if v.var_type in (VarType.BINARY, VarType.INTEGER):
                is_int[k] = True
            k += 1

    # #1712: both refusals below that need no evaluator are asked BEFORE building
    # one. The tape build walks every expression node in Python -- 17 s on a
    # 90k-term per-element LP -- only to reach a refusal these two facts decide:
    # * no integer variable -> the ``not is_int.any()`` refusal further down;
    # * linear objective and rows by degree -> constant gradient and Jacobian on
    #   the tape, so the ``lin_rows.all()`` "no nonlinear row" refusal (or an
    #   earlier one) always fires.
    # Every refusal returns ``None`` from :func:`build_convex_spec`, so asking them
    # in a different order changes no outcome.
    if not is_int.any():
        raise NotConvexKernel("no integer variable: a continuous convex NLP keeps the NLP path")
    if _degree_linear(m):
        raise NotConvexKernel("no nonlinear row: an LP/MILP belongs to the LP/MILP route")

    ev = make_evaluator(m)  # #1063: canonical funnel, not the JAX ctor
    senses = [c.sense if isinstance(c.sense, str) else c.sense.value for c in m._constraints]
    if m._objective is None or m._objective.sense.name not in ("MAXIMIZE", "MINIMIZE"):
        raise NotConvexKernel("no usable objective")
    sense_max = m._objective.sense.name == "MAXIMIZE"

    # Objective must be LINEAR (constant gradient) to be an LP objective.
    rng = np.random.default_rng(0)
    lo = np.where(np.isfinite(lb), lb, 0.0)
    hi = np.where(np.isfinite(ub), ub, lo + 5.0)
    xa = lo + rng.random(n) * (hi - lo)
    xb = lo + rng.random(n) * (hi - lo)
    ga = np.asarray(ev.evaluate_gradient(xa), float)
    gb = np.asarray(ev.evaluate_gradient(xb), float)
    if not np.allclose(ga, gb, atol=1e-9):
        raise NotConvexKernel("nonlinear objective")
    # Two gradients agreeing to ``isclose`` is a sample, not a proof: ``1e6*x - x**2``
    # passes it on [0, 1] (rtol 1e-5). Only the degree analysis proves linearity.
    proven = _proven_linear(m)
    if proven is None or not proven[0]:
        raise NotConvexKernel("objective not proven linear")
    negate = bool(getattr(ev, "_negate", sense_max))
    c = (-ga if negate else ga).astype(float)
    # ... and the objective's CONSTANT term. ``c`` is the gradient, so the
    # kernel optimises ``c @ x`` while the model's objective is ``c @ x + f(0)``.
    # Dropping it does not merely weaken a bound -- the kernel's incumbent IS
    # the reported ``objective``, so a model with a constant came back with a
    # CERTIFIED WRONG optimal value. Measured on ``min -3x + 4y + K`` s.t.
    # ``exp(x) <= 20y`` with ``K = -4321.5``: reported objective
    # -4.987196820759 at a point whose true objective is -4326.487196821, with
    # ``bound`` -4.987196820767 (above the true optimum) and
    # ``gap_certified=True``. Same defect as the one fixed in
    # ``solvers/_root_cuts.py``; found by auditing that fix's class.
    #
    # Equal constants at BOTH sampled points is the affine check the gradient
    # comparison alone cannot make: two gradients can coincide on a nonlinear
    # objective, and then ``c @ x + c0`` is not the objective at all.
    #
    # #2697: the constant itself is read at the ORIGIN, ``f(0)``, not recovered as
    # ``f(x) - grad.x`` at a sampled point. With ``s >= 0`` unbounded the sample
    # sits near ``1e19..1e20`` (``hi`` is the finite ``9.999e19`` default), where
    # ``f(x)`` and ``grad.x`` agree to every bit and the ``+0.25`` cancels away:
    # both samples gave 0, the agreement check passed, and the kernel certified
    # 1.0 (with bound 1.000000000002) on a maximum of 1.25. The objective is
    # proven linear above, so ``f(0)`` IS the constant, with no cancellation.
    # The sampled agreement below stays as the affinity cross-check, judged
    # against the roundoff of the sample's own magnitudes.
    x0 = np.zeros(n)
    c0 = float(ev.evaluate_objective(x0))
    if not np.isfinite(c0):
        raise NotConvexKernel("objective constant is not finite")
    eps = np.finfo(float).eps
    for xs, gs in ((xa, ga), (xb, gb)):
        fx = float(ev.evaluate_objective(xs))
        lin = float(gs @ xs)
        mag = abs(fx) + float(np.abs(gs) @ np.abs(xs)) + abs(c0)
        if (
            not np.isfinite(fx)
            or abs(fx - lin - c0) > 1e-9 * max(1.0, abs(c0)) + (4 * n + 8) * eps * mag
        ):
            raise NotConvexKernel("objective is not affine")
    obj_const = float(-c0 if negate else c0)

    # #1680: the two model-level refusals below used to run only AFTER the row
    # classification, which scattered the constraint Jacobian into two DENSE
    # ``(m, n)`` arrays (plus an ``isclose`` temporary of the same size) -- on a
    # bulk-row LP (``add_linear_constraints``) that is quadratic memory spent only
    # to refuse: 12k x 12k peaked at 5.1 GB. Both refusals depend on nothing the
    # classification computes, so asking them first returns ``None`` for exactly
    # the same models, without the scatter.
    if not is_int.any():
        # See the matching refusal at the end of this function (#1346): a model
        # with no integer variable keeps the NLP path whatever its rows are.
        raise NotConvexKernel("no integer variable: a continuous convex NLP keeps the NLP path")
    if int(ev.n_constraints) != len(senses):
        # ``senses[i]`` / ``_constraint_expr(m, i)`` index ``m._constraints`` by
        # Jacobian ROW. That is only valid when every constraint is one scalar row
        # and there are no builder rows (``add_linear_constraints``, fast families)
        # appended after them. Otherwise the loop below indexed past ``senses`` and
        # raised ``IndexError`` -- which ``Model.solve`` swallowed as "no kernel" --
        # so refusing here keeps that outcome while making it explicit.
        raise NotConvexKernel("constraint rows do not map 1:1 onto scalar constraints")

    # Classify rows linear (constant Jacobian) vs nonlinear. Sparse throughout
    # (#1680): the tape's Jacobian is natively COO, and both evaluations share the
    # structure, so the summed CSR patterns coincide and ``isclose`` on the stored
    # values is exactly the dense ``isclose`` (implicit zeros compare equal).
    ja = _sparse_jacobian(ev, xa, n)
    jb = _sparse_jacobian(ev, xb, n)
    if ja.shape != jb.shape or not (
        np.array_equal(ja.indptr, jb.indptr) and np.array_equal(ja.indices, jb.indices)
    ):
        # Patterns differ (cannot happen for a fixed tape; guard the assumption
        # rather than trust it): compare on the union pattern instead.
        jb = jb + 0.0 * ja
        ja = ja + 0.0 * jb
        ja.sort_indices()
        jb.sort_indices()
    close = np.isclose(ja.data, jb.data, atol=1e-9)
    row_of_entry = np.repeat(np.arange(ja.shape[0]), np.diff(ja.indptr))
    n_bad = np.bincount(row_of_entry[~close], minlength=ja.shape[0])
    # A row is linear only when the degree analysis PROVES it (#1955 sweep). The
    # sampled test alone classified ``1e6*x - x**2 + z <= 5`` (x in [0, 1]) as linear
    # -- the two Jacobians agree within numpy's default rtol 1e-5 -- so the row was
    # replaced by one tangent, skipped ``_assert_convex_le`` and the kernel certified
    # 5.2874 on a model whose optimum is 5 + ln 2. An unproven row takes the
    # nonlinear path, whose convexity check and OA cuts are valid for linear rows too.
    lin_rows = (n_bad == 0) & proven[1]
    if (n_bad == 0).all():
        # Same refusal as the ``not nl_specs`` one below (#1346): every row is
        # linear, so ``nl_specs`` would stay empty. Asked here so an LP/MILP never
        # reaches the per-row densification. The SAMPLED test decides this one, not
        # ``lin_rows``: refusing needs no proof (a declined model goes to a sound
        # route), and the degree analysis does not prove ``x + 0.0*(x+y)**2`` linear
        # although the exact classifier routes it to the LP/MILP route (A-21).
        raise NotConvexKernel("no nonlinear row: an LP/MILP belongs to the LP/MILP route")
    # #2698: a linear row's constant is read at the ORIGIN, ``g(0)``, not as
    # ``g(xa) - J @ xa``. With ``s >= 0`` unbounded (or ``ub = 1e18``) the sample
    # put ``s`` near 4e18, where adjacent doubles are 512 apart: ``t + s - 0.25``
    # and ``t + s`` rounded to the same value, the constant came back 0, and the
    # row ``t + s <= 0.25`` reached Rust as ``t + s <= 0`` -- the kernel certified
    # 1 on a maximum of 1.25. Only rows the degree analysis proves linear use
    # this constant (``lin_rows``), so ``g(0)`` is exact. The sample is kept as a
    # cross-check, judged against the roundoff of its own magnitudes; a row that
    # fails it, or whose constant is not finite, declines the kernel.
    const = np.asarray(ev.evaluate_constraints(np.zeros(n)), float).ravel()
    g_a = np.asarray(ev.evaluate_constraints(xa), float).ravel()
    lin_a = np.asarray(ja @ xa, float).ravel()
    mag_a = np.abs(g_a) + np.asarray(abs(ja) @ np.abs(xa), float).ravel() + np.abs(const)
    _eps = np.finfo(float).eps
    for r_i in np.flatnonzero(lin_rows):
        ri = int(r_i)
        nnz_i = int(ja.indptr[ri + 1] - ja.indptr[ri])
        if (
            not (np.isfinite(const[ri]) and np.isfinite(g_a[ri]))
            or abs(g_a[ri] - lin_a[ri] - const[ri])
            > 1e-9 * max(1.0, abs(const[ri])) + (4 * nnz_i + 8) * _eps * mag_a[ri]
        ):
            raise NotConvexKernel(f"linear row {ri} is not affine at the sample")
    offsets = _flat_offsets(m)

    le_rows, eq_rows = [], []  # each: (cols, coeffs, rhs)
    nl_specs = []  # convex rows: (lin_aff, lin_const, terms, rhs=0)
    for i in range(ja.shape[0]):
        s = senses[i]
        if lin_rows[i]:
            a = ja.getrow(i).toarray().ravel().astype(float)
            ci = float(const[i])
            if s == "<=":
                le_rows.append((a, -ci))
            elif s == ">=":
                le_rows.append((-a, ci))
            else:
                eq_rows.append((a, -ci))
            continue
        # Nonlinear row: decompose g_i (constraint g_i {sense} 0) and gate convexity.
        if s not in ("<=", ">="):
            raise NotConvexKernel("nonlinear equality constraint")
        expr = _constraint_expr(m, i)
        d = _decompose(expr, offsets)
        if s == ">=":  # normalize g ≥ 0 → (−g) ≤ 0
            d.scale(-1.0)
        _assert_convex_le(d, lb, ub)
        if not d.terms:
            # The row's nonlinearity cancelled under decomposition (a perspective
            # whose every term was a bare ratio, e.g. `ε·(x/ε) ≤ 0`). It is exactly
            # linear now — emit it as a linear row rather than a term-less "convex"
            # one, so the kernel sees it in its natural form.
            a = np.zeros(n)
            # `coef`, not `k`: `k` is the integer column counter above, and reusing
            # it for a float coefficient is a type error mypy (correctly) flags.
            for col, coef in d.aff.items():
                a[col] = coef
            le_rows.append((a, -d.const))
            continue
        nl_specs.append(d)

    if not nl_specs:
        # #1346: a model with NO nonlinear row is an LP or a MILP, and it belongs to
        # the routes built for it -- `lp_milp_highs.py` (HiGHS with discopt-verified
        # certificates, `docs/dev/lp-milp-highs-routing-plan.md`) and the Rust MILP
        # engine -- not to an outer-approximation tree that has nothing to
        # outer-approximate. It would "qualify" trivially: a linear objective and
        # zero nonlinear rows pass every clause of the convexity gate, so before this
        # refusal the gate claimed every pure LP and MILP in the library.
        #
        # This was invisible while the flag was opt-in and became a routing hijack
        # the moment it graduated: 17 smoke tests failed, almost all of them MILP or
        # HiGHS-route tests, because `Model.solve()` consulted the kernel first. The
        # §5 panel did NOT catch it -- the in-repo `.nl` corpus classified only 3
        # instances eligible and contains no pure LP/MILP member, so a corpus-wide
        # panel can pass while the change breaks a route the corpus never exercises.
        # The corpus bounds what a panel can see; it is not a proof of safety.
        raise NotConvexKernel("no nonlinear row: an LP/MILP belongs to the LP/MILP route")
    if not is_int.any():
        # #1346, the same defect from the other side: a model with no integer
        # variable is a continuous convex NLP, not a MINLP. A branch-and-cut tree
        # has nothing to branch on, and -- the part that bites -- the kernel's
        # ``SolveResult`` carries **no duals**, while the NLP path returns them.
        #
        # Routing one therefore silently drops `constraint_duals` and
        # `bound_duals_upper` from a result that used to carry them, which is
        # exactly the regression #1037 was opened to fix. Caught by the HiGHS-route
        # CI lane: 8 failures in `test_solver_duals.py`, all "duals were withheld",
        # on the ``minimize -x s.t. x^2 + y^2 <= r^2`` model -- linear objective, one
        # convex row, zero integers, claimed by every other clause of the gate.
        #
        # NOT fixable by handing back the tree's LP duals: those are multipliers of
        # the OUTER APPROXIMATION, not of the model's own nonlinear row. Reporting
        # them would be "duals of a different problem" -- the precise thing #1037's
        # withholding message exists to prevent -- so the sound fix is to leave the
        # model on the path that can produce real ones.
        raise NotConvexKernel("no integer variable: a continuous convex NLP keeps the NLP path")
    return _marshal(n, c, sense_max, is_int, lb, ub, le_rows, eq_rows, nl_specs, obj_const)


def _sparse_jacobian(ev, x, n):
    """The constraint Jacobian at ``x`` as CSR (no dense ``(m, n)`` scatter, #1680).

    Uses the evaluator's ``evaluate_sparse_jacobian`` when it has one (both the
    tape and the numpy evaluator do); a dense-only evaluator is converted once.
    """
    import scipy.sparse as sp

    fn = getattr(ev, "evaluate_sparse_jacobian", None)
    if fn is not None:
        J = fn(x)
        if isinstance(J, tuple):  # (rows, cols, vals) COO convention
            r, c, v = J
            J = sp.coo_matrix((v, (r, c)), shape=(int(ev.n_constraints), n))
        J = sp.csr_matrix(J, dtype=np.float64)
    else:
        J = sp.csr_matrix(np.atleast_2d(np.asarray(ev.evaluate_jacobian(x), dtype=np.float64)))
    J.sum_duplicates()
    J.sort_indices()
    return J


def _constraint_expr(model, row_idx):
    con = model._constraints[row_idx]
    for attr in ("expr", "body", "lhs"):
        e = getattr(con, attr, None)
        if e is not None:
            return e
    raise NotConvexKernel("cannot locate constraint expression")


def _csr_from_rows(rows, n):
    ptr, cols, vals, rhs = [0], [], [], []
    for a, r in rows:
        a = np.asarray(a, float)
        if not (np.all(np.isfinite(a)) and math.isfinite(float(r))):
            raise NotConvexKernel("non-finite linear-row coefficient or right-hand side")
        # #2690: keep EVERY nonzero. A 1e-13 cutoff dropped -2**-44*w from
        # 2**-16*x - 2**-44*w <= 0 with w up to 2**28, leaving x <= 0; the term's
        # magnitude at the optimum was 2**-16, not 1e-13.
        nz = np.flatnonzero(a)
        cols.extend(nz.tolist())
        vals.extend(a[nz].tolist())
        ptr.append(len(cols))
        rhs.append(float(r))
    return (
        np.asarray(ptr, np.int64),
        np.asarray(cols, np.int64),
        np.asarray(vals, float),
        np.asarray(rhs, float),
    )


def _affine_csr(items):
    cs = sorted(items)
    return np.asarray(cs, np.int64), np.asarray([items[c] for c in cs], float)


def _marshal(n, c, sense_max, is_int, lb, ub, le_rows, eq_rows, nl_specs, obj_const=0.0) -> dict:
    le_ptr, le_cols, le_coeffs, le_rhs = _csr_from_rows(le_rows, n)
    eq_ptr, eq_cols, eq_coeffs, eq_rhs = _csr_from_rows(eq_rows, n)

    nl_rhs, nl_lin_const = [], []
    nl_lin_ptr, nl_lin_cols, nl_lin_coeffs = [0], [], []
    nl_term_ptr = [0]
    term_coeff, term_func, term_arg_const = [], [], []
    term_arg_ptr, term_arg_cols, term_arg_coeffs = [0], [], []
    # Perspective scale per term; an empty CSR row with a zero constant marks a
    # plain composite term (#865).
    term_scale_const = []
    term_scale_ptr, term_scale_cols, term_scale_coeffs = [0], [], []
    for d in nl_specs:
        lc, lk = _affine_csr(d.aff)
        nl_lin_cols.extend(lc.tolist())
        nl_lin_coeffs.extend(lk.tolist())
        nl_lin_ptr.append(len(nl_lin_cols))
        nl_lin_const.append(d.const)
        nl_rhs.append(0.0)
        for t in d.terms:
            term_coeff.append(t["coeff"])
            term_func.append(_FUNC_CODE[t["func"]])
            term_arg_const.append(t["arg_const"])
            ac, ak = _affine_csr(t["arg_aff"])
            term_arg_cols.extend(ac.tolist())
            term_arg_coeffs.extend(ak.tolist())
            term_arg_ptr.append(len(term_arg_cols))
            sc_aff = t["sc_aff"] or {}
            sc, sk = _affine_csr(sc_aff)
            term_scale_cols.extend(sc.tolist())
            term_scale_coeffs.extend(sk.tolist())
            term_scale_ptr.append(len(term_scale_cols))
            term_scale_const.append(t["sc_const"] if t["sc_aff"] is not None else 0.0)
        nl_term_ptr.append(len(term_coeff))

    return dict(
        n=n,
        c=np.asarray(c, float),
        # NOT a kernel input: ``solve_convex_tree`` pops it and adds it back to
        # the kernel's incumbent/bound (see ``_build``).
        obj_const=float(obj_const),
        integrality=np.asarray(is_int, np.int64),
        lo=np.asarray(lb, float),
        hi=np.asarray(ub, float),
        sense_max=bool(sense_max),
        le_row_ptr=le_ptr,
        le_cols=le_cols,
        le_coeffs=le_coeffs,
        le_rhs=le_rhs,
        eq_row_ptr=eq_ptr,
        eq_cols=eq_cols,
        eq_coeffs=eq_coeffs,
        eq_rhs=eq_rhs,
        nl_rhs=np.asarray(nl_rhs, float),
        nl_lin_const=np.asarray(nl_lin_const, float),
        nl_lin_ptr=np.asarray(nl_lin_ptr, np.int64),
        nl_lin_cols=np.asarray(nl_lin_cols, np.int64),
        nl_lin_coeffs=np.asarray(nl_lin_coeffs, float),
        nl_term_ptr=np.asarray(nl_term_ptr, np.int64),
        term_coeff=np.asarray(term_coeff, float),
        term_func=np.asarray(term_func, np.int64),
        term_arg_const=np.asarray(term_arg_const, float),
        term_arg_ptr=np.asarray(term_arg_ptr, np.int64),
        term_arg_cols=np.asarray(term_arg_cols, np.int64),
        term_arg_coeffs=np.asarray(term_arg_coeffs, float),
        term_scale_const=np.asarray(term_scale_const, float),
        term_scale_ptr=np.asarray(term_scale_ptr, np.int64),
        term_scale_cols=np.asarray(term_scale_cols, np.int64),
        term_scale_coeffs=np.asarray(term_scale_coeffs, float),
    )


def convex_kernel_enabled() -> bool:
    """`DISCOPT_CONVEX_KERNEL` opt-out (default-ON since #1346).

    Graduated under the CLAUDE.md §5 Regime-2 gate by
    ``discopt_benchmarks/scripts/issue1346_convex_kernel_graduation_panel.py`` over
    the 66-instance in-repo corpus, arms interleaved within each instance and the
    arm order alternated by index, ``deterministic=True``. Gate 1 cert-clean PASS
    (0 unsound bounds, 0 certification regressions, 0 objective drift, 0 errors);
    gate 2 net-positive PASS on the routed class::

        clay0303hfsg   off  feasible/UNCERTIFIED 29911.20 (12.2% above opt)  90.2 s
                       on   optimal/CERTIFIED    26669.1096   149 nodes      21.2 s
        syn05hfsg      off  optimal  277 nodes  23.8 s -> on  optimal  2 nodes  0.01 s

    Node counts, not wall, carry that result: 277 -> 2 is structural, and both
    outcomes reproduced across four independent runs. Full numbers, and the
    concentration caveat (only 3 of 66 in-repo instances are eligible at all), in
    ``docs/dev/convex-kernel-plan.md``.

    **No counter-case guard ships with this, and that is a measured decision.** A
    two-stage probe guard was built for the ``watercontamination0202`` case that
    ``sota-parity-analysis-2026-07-27.md`` G-C records at 2001 s with no bound. Run
    against the actual instance it turns out to be refused by this gate's *existing*
    ``nonlinear objective`` clause, in 3.8 s, with or without the guard -- G-C's
    "convex/MIQP route" is the problem classifier's route, not this kernel. The
    guard was defending against a threat that cannot reach here, cost +2.6 s on
    ``clay0303hfsg``, and bought nothing measurable anywhere, so it was deleted
    rather than shipped (§4: no fix ships on a hypothesis; the
    ``DISCOPT_CUT_INHERIT`` lesson: sound is not the same as helpful).

    **Why this was default-OFF for so long, since the history misleads.** It was not
    a failed panel. ``#798`` proved both §5 bars on the convex family and the
    66-instance Regime-2 panel came back cert-clean; ``#800``'s close-out then
    deferred graduation to ``#807`` (native-warm-LP *SCIP wall parity*, ~2 s vs the
    kernel's 7-80 s). That is a **stretch goal strictly above** what §5 asks for --
    §5 scores ON against OFF, not against SCIP -- so the flag sat in the
    "indefinitely parked" state that the §5 retirement clause (#1345) exists to
    stop. #1346 re-ran the gate and acted on it. ``#807`` remains open as a
    performance issue; it is no longer a graduation gate.
    """
    return os.environ.get("DISCOPT_CONVEX_KERNEL", "1") not in ("0", "", "false", "False")


#: Hard ceiling on the #1440 reserve, in seconds. A module constant, not a knob:
#: the reserve is a role-2 wall carve off the caller's budget, so under #1153 it
#: must SATURATE -- beyond this every further second the caller grants goes to the
#: search rather than to more preprocessing. 2.0 s is where the measurement puts
#: it: the default path finds a feasible point on the one in-repo member of the
#: harmed class in under 2 s (in 0.5 s once the attempt has warmed the evaluator
#: cache), so a larger reserve buys nothing and costs the attempt.
_RESERVE_MAX_S = 2.0


def convex_kernel_reserve_seconds(time_limit: float) -> float:
    """Seconds withheld from the attempt for the default path (#1440). Default 0.0.

    ``DISCOPT_CONVEX_KERNEL_RESERVE_FRAC`` (of the caller's budget) capped by
    ``DISCOPT_CONVEX_KERNEL_RESERVE_CAP`` seconds. At the default frac of ``0`` the
    reserve is ``0.0`` and the attempt is byte-identical to before, so this is an
    A/B knob first and a candidate default second.

    **Why a reserve is the only surviving candidate**, measured for #1440 over the
    4 convex-kernel-eligible instances this repository contains (of 151 ``.nl``
    files; `www.minlplib.org` is denied by this environment's network policy, so
    the 39-instance snapshot panel is unavailable):

    * The issue's own suggestion, a **pre-attempt structural predictor**, cannot be
      fitted. The eligible set is bimodal -- ``syn05m``, ``cvxnonsep_psig40r`` and
      ``syn05hfsg`` certify in 0.043-0.062 s at every budget from 1 s to 16 s and
      never touch the allocation; ``clay0303hfsg`` consumes 100 % of every one of
      those budgets. A threshold separating three points from one is a
      single-instance solution (CLAUDE.md §2), not a class fix.
    * A **free trivial seed** does not exist here: 16 executed candidate checks
      (origin, box-centre, both bound corners) over the 4 instances yield **0**
      points that pass the #779 verifier.
    * A **bounded pump seed** (relaxation NLP -> feasibility pump -> verify) finds a
      verified point on 3 of the 4, but not on the one in the harmed class: 1.92 s
      spent on ``clay0303hfsg``, nothing returned.
    * **Seeding the tree is worth nothing here anyway**, and that is an upper bound,
      not an estimate. Handing the tree an ORACLE cutoff -- the reference optimum
      itself -- leaves it at **149 nodes and 16.0-16.1 s**, against 149 nodes and
      16.1-16.3 s unseeded. The attempt's cost is the 149 nodes' own relaxation
      work (~9 nodes/s), not exploration a cutoff would prune, so no seed of any
      provenance can rescue the #764 design for this class.

    **The A/B was run** (2026-09-23, ``scratchpad/k1440/reserve_ab.py``, 4 instances
    x 5 budgets x 2 arms, interleaved within each cell, ``frac=0.25 cap=2.0``):
    **20 cells, 44 executed soundness comparisons, 0 violations.**

    * *Cert-clean -- PASSES.* All 15 certifier cells stay ``cert=True`` with
      bit-identical objective and bound, attempts 0.044-0.069 s. A reserve is simply
      invisible to a 0.05 s attempt, so there is no certification to regress.
    * *Net-positive -- FAILS.* The whole effect is on ``clay0303hfsg``: at 2 s it
      gains an incumbent (29192.72 against none) and a bound (1700 against ~0); at
      8 s it gains an incumbent (36612.98 against none) and loses dual (2200 against
      2431); at 16 s it loses BOTH (47287.56/25496.44 against 36397.83/25923.04,
      because the attempt that keeps its full 16 s holds a better point at the
      deadline for #1440's recovery to adopt). 1 s and 4 s are ties. Two gains, one
      loss, seventeen neutral cells, all on one instance -- CLAUDE.md §2's "benefit
      confined to a named instance", so it does not graduate.

    **§5 classification: OUT OF SCOPE for the three-outcome rule** -- this is a
    numeric tuning knob whose ``0`` is a *value* rather than an off-switch, the
    ``DISCOPT_HEUR_OFFSET`` / ``DISCOPT_ROOT_CUT_ROUNDS`` shape named in §5's "Out
    of scope" clause, not a stalled graduation gate. Stated here because
    ``docs/dev/flag-retirement-audit.md`` triages from gate docstrings and already
    records getting four of nine wrong by doing so.

    **What would make it a default:** the panel over the snapshot's 19 certifiers,
    which is the population a reserve can actually hurt and which has **zero members
    here** -- all 3 in-repo certifiers finish in <0.07 s, so any reserve below ~90 %
    of the budget is invisible to them, and the cert-clean pass above is therefore
    weaker evidence than its 15-for-15 looks. #1422 measured a 50 %-of-budget cutoff
    destroying **3 of 16 certifications at a 4 s budget** on that corpus; until that
    is re-measured with the reserve's exact arithmetic, OFF is the honest default.

    Note also that #911's stated ground for rejecting the cap -- ``clay0303hfsg``
    "certifies in ~8 s" -- does not reproduce on the current tree: it declines at
    8 s, at 10 s and at 16 s, and its certifying run takes 149 nodes and ~16 s.
    Recorded per CLAUDE.md §4; it weakens the case against a cap without being a
    case for one.
    """
    try:
        frac = float(os.environ.get("DISCOPT_CONVEX_KERNEL_RESERVE_FRAC", "0"))
        cap = float(os.environ.get("DISCOPT_CONVEX_KERNEL_RESERVE_CAP", "2.0"))
    except ValueError:
        return 0.0
    if not (frac > 0.0) or not math.isfinite(time_limit) or time_limit <= 0.0:
        return 0.0
    # ``_RESERVE_MAX_S`` is in the ``min`` so the carve SATURATES, and it is a
    # module constant rather than the env ``cap`` so that it cannot be raised: with
    # only the knobs bounding it, ``DISCOPT_CONVEX_KERNEL_RESERVE_CAP=1e9`` left
    # ``0.5 * time_limit`` growing with the caller's budget, which is exactly
    # #1153's pathology -- a bigger budget buying more preprocessing instead of
    # more search (nvs19: 30 s -> -1098.2 over 38403 nodes, 60 s -> -1001.2 over
    # 7619). Caught by ``test_no_unsaturated_role2_carve``, which was right.
    # The half-budget term stays for the other end: a mis-set frac must not
    # silently turn the kernel off, which is what ``DISCOPT_CONVEX_KERNEL=0`` is
    # for. The env cap can now only LOWER the reserve, never raise it.
    return float(min(frac * time_limit, max(0.0, cap), 0.5 * time_limit, _RESERVE_MAX_S))


def keep_declined_incumbent_enabled() -> bool:
    """`DISCOPT_CONVEX_KERNEL_KEEP_INCUMBENT` opt-out (default-ON, #1440).

    The incumbent counterpart of :func:`keep_declined_bound_enabled`. A declined
    attempt discards not only the dual bound #1429 now recovers but, in the window
    between its first incumbent and convergence, a **feasible point** as well.

    **Why this is a stronger soundness argument than #1429's, not a weaker one.**
    That flag adopts a bound, which cannot be checked -- its docstring has to rest
    on ``build_convex_spec`` being a faithful relaxation, evidenced by an oracle
    panel. An incumbent is **directly verifiable**, and this publishes one only
    after it passes :func:`_incumbent_is_feasible` -- the very #779 guard the
    certify path already gates on, evaluating the PRISTINE model's rows, bounds and
    integrality at the point. A point that passes it is feasible, so for a
    minimization its objective is at or above the true optimum: adopting it cannot
    produce a false primal. Verification failure publishes nothing (fail closed).

    **Measured on the one harmed-class instance this repository contains**
    (``clay0303hfsg``; see ``test_1440_convex_kernel_allocation.py`` for why the
    "zero members in-repo" record was wrong). The incumbent arrives late, which is
    the back-loading #1422 measured, so the window is real but narrow:

    ======  ==============================  =====================
    budget  declined attempt holds one      value
    ======  ==============================  =====================
    10 s    0 / 5                           --
    12 s    4 / 5                           47287.56
    14 s    5 / 5                           47287.56
    ======  ==============================  =====================

    Verified feasible against the pristine model on every run that produced one
    (``verify_point(...).ok = True``), and above the reference optimum 26669.11 --
    valid, not a false primal. At 14 s the same attempt also proves a bound of
    23239.6--25496.4, so ON yields *both* columns where today it yields only the
    bound and the ``DISCOPT_CONVEX_KERNEL=0`` arm yields only a 100 %-gap incumbent.

    **What this does and does not settle.** Like #1429 it takes no time from the
    attempt, so it cannot cost a certification the way #911's fractional cap and
    #1422's abandon-on-no-incumbent both do. It does **not** fix the allocation --
    #1440's item stays open. It stops more of the spend being paid for nothing.

    **The §5 panel, run in the PR that introduces this flag** (2026-09-23,
    ``scratchpad/k1440/panel1440.py``), in two parts, because the standard 8 s panel
    budget is BELOW the window the table above measures and would otherwise score a
    mechanism that never fires:

    * *Exposure*, all 66 vendored instances x 2 arms at 8 s, interleaved within each
      instance: **302 executed comparisons, 0 violations** -- no bound above its
      reference optimum (``known_optima.toml``), no incumbent below one, every
      reported incumbent independently re-verified against a fresh parse, no
      certification regression. **0 gains and 0 losses**: at 8 s no in-repo attempt
      is holding a point yet, so the corpus measures that the flag is inert outside
      its class rather than that it is useless. Total wall 246.0 s ON against
      245.2 s OFF (**+0.3%**) -- the verification is one point evaluation.
    * *Benefit*, the 3 kernel-eligible instances x 2 arms at 14 s, the budget the
      table above shows the window opens at: **14 executed comparisons, 0
      violations, 1 gain, 0 losses** (``clay0303hfsg`` 47287.5613 where OFF reports
      ``objective=None``), wall +0.2%.

    Cert-clean on both parts and net-positive on every instance that can exercise
    it, which is the §5 pair. The corpus is small for the second bar -- only **4 of
    124** ``.nl`` instances here are kernel-eligible and one exercises this
    mechanism -- and the MINLPLib snapshot that would widen it is absent from the
    environment this was built in, whose network policy denies ``www.minlplib.org``
    (403 at the proxy CONNECT). The soundness argument does not depend on that
    breadth: the point is verified rather than inferred, and the adoption is
    post-hoc -- it lands on an already-finished result and is never used to prune,
    so it cannot cut an optimum out of any search. **What would widen the benefit
    column:** the snapshot panel over the 39 eligible instances at a budget above
    each one's first-incumbent time, scoring incumbents gained against
    ``minlplib.solu``.
    """
    return os.environ.get("DISCOPT_CONVEX_KERNEL_KEEP_INCUMBENT", "1") not in (
        "0",
        "",
        "false",
        "False",
    )


def keep_declined_bound_enabled() -> bool:
    """`DISCOPT_CONVEX_KERNEL_KEEP_BOUND` opt-out (default-ON, #1422).

    **§5 graduation panel, run 2026-09-22 before this shipped**
    (``scratchpad/ck_panel1422.py``): ON vs OFF, interleaved within each instance,
    over the 39 convex-kernel-eligible instances of the MINLPLib snapshot at an 8 s
    budget, **73 executed comparisons**.

    * *cert-clean* — **0 violations of every kind**: no bound above its reference
      optimum, no certification regression, no status change, no objective drift,
      no bound made looser.
    * *net-positive* — **16 of 39 gain a dual bound where the OFF arm has none**
      (0 lost, 0 loosened). Total wall 190.7 s both arms, **-0.0%**: the mechanism
      reads a number the tree already computed, so it cannot cost time.

    Graduated on introduction on that panel, per the ``DISCOPT_FARKAS_RAY_CLEANUP``
    / ``DISCOPT_TREE_SENTINEL_PRUNE_GUARD`` precedent. The ``=0`` opt-out and the
    legacy path are kept intact, as §5 requires.

    Gates whether ``Model.solve`` adopts the rigorous dual bound a **declined**
    convex-kernel attempt already proved (:func:`last_declined_bound`) when the
    default path finishes with a weaker bound or none at all.

    **What it fixes.** The attempt is granted ``min(time_limit,
    DISCOPT_CONVEX_KERNEL_BUDGET)`` -- the *whole* budget for any ``time_limit <=
    120``. On a model it then declines, the caller gets ~0 s of default path, its
    #654 deadline short-circuit, and ``bound=None`` -- while the kernel had in fact
    proved a bound and thrown it away. Measured over the 39 convex-kernel-eligible
    instances of the MINLPLib snapshot at an 8 s budget, **82% of all kernel wall
    (152 s of 185 s) is spent on models it declines**, and 15 of the 20 decliners
    carry a finite discarded bound.

    **Why this and not the two obvious alternatives**, both eliminated by
    measurement rather than taste:

    * *Cap the attempt to a fraction of the budget* -- built and rejected under
      #911: the kernel needs ~0.8 of a tight budget exactly where it wins.
    * *Abandon an attempt holding no incumbent* -- falsified for #1422. The kernel
      finds its first incumbent essentially **at convergence**: 10 of 19 certifiers
      at >=97% of their own wall, 16 of 19 past 50%. Simulated at a 50%-of-budget
      threshold it destroys certifications in the tight-budget regime (3 of 16 at
      ``tl=4 s``). "No incumbent yet" does not predict "will not certify".

    Adopting the bound takes **no time from the attempt**, so unlike both of those
    it cannot cost a certification. It does not fix the allocation -- that remains
    open on #1422 -- it stops the allocation being paid for nothing.

    **Soundness.** A declined attempt has no verified incumbent, so #779's
    cross-check is unavailable and this is a genuine trust step, taken on evidence:
    every declined bound on those 39 instances was checked against ``minlplib.solu``
    (``scratchpad/ck_soundness.py``) -- **12 oracle-backed comparisons, 0 bounds
    above their reference optimum**, 19/19 certifiers matching. Two guards ship with
    it regardless, in ``Model.solve``: the bound is adopted only when it is *better*
    than what the default path proved, and it is **rejected loudly** (logged at
    ERROR, result unchanged) if it crosses an incumbent the solve actually found,
    which is a live contradiction test on every solve that finds one. It is never
    used to prune, so it cannot cut off an optimum even if wrong.

    **The bounds are valid but of varying quality, and that is measured, not
    assumed.** They range from nearly worthless -- ``p_ball_20b_5p_2d_m`` proves
    ~0 against a true optimum of 2.437 -- to substantial: ``clay0303hfsg`` proves
    19188.0 against an optimum of 26669.1, and ``ball_mk2_30`` proves -28.8789
    where the solve reports ``bound=None`` today. The case for adopting them rests
    on their being **free**, not on their being tight, and an earlier claim on
    #1422 that the ``p_ball_*`` bounds were "essentially the exact bound" was
    retracted there: it assumed those optima were 0 without consulting the oracle.

    Note what this is NOT a substitute for. Disabling the kernel outright
    (``DISCOPT_CONVEX_KERNEL=0``) hands ``ball_mk2_30``'s whole 8 s budget to the
    default path, which then proves **-27.8836** -- tighter than the -28.8789
    recovered here. The comparison that matters is against the *same*
    configuration, where the attempt runs and declines and the answer is ``None``;
    the allocation problem that makes the default path's better bound unreachable
    is #1422's item 4 and remains open.
    """
    return os.environ.get("DISCOPT_CONVEX_KERNEL_KEEP_BOUND", "1") not in (
        "0",
        "",
        "false",
        "False",
    )


def dominated_cols_enabled() -> bool:
    """`DISCOPT_CVX_DOMINATED_COLS` opt-out (default-ON inside the kernel, #879).

    Gates the dominated-cost-column upper bound. Unlike FBBT this is an
    OPTIMALITY-based reduction — it keeps an optimal solution, not every feasible
    point (see ``ConvexKernelSpec::tighten_dominated_columns``) — so it keeps its
    own switch on top of the kernel's default-off gate. It is ON by default because
    an infinite structural upper bound is what makes a node LP break down and its
    Neumaier–Shcherbina safe bound decline: measured on `clay0303hfsg`, turning it
    off takes the instance from `optimal` back to `exhausted`, and it is
    bit-identical (no-op) on every other in-repo instance the kernel routes.
    """
    return os.environ.get("DISCOPT_CVX_DOMINATED_COLS", "1") not in ("0", "", "false", "False")


def inherit_enabled() -> bool:
    """``DISCOPT_CONVEX_KERNEL_INHERIT`` opt-out (default ON, #2894).

    A child node starts from its parent's binding rows and basis instead of rebuilding
    its tangents from nothing, a node below the root stops refining once its bound
    stalls, and among equal bounds the deeper node goes first
    (``ConvexTreeConfig::inherit``). ``0`` restores the rebuild at every node, kept to
    A/B the default (``docs/dev/performance-plan.md`` §232).
    """
    return os.environ.get("DISCOPT_CONVEX_KERNEL_INHERIT", "1") not in ("0", "", "false", "False")


def solve_convex_tree(spec: dict, *, time_limit_s: Optional[float] = None, **cfg) -> dict:
    """Run the native convex kernel on a marshaled `spec` (from build_convex_spec).

    The single chokepoint for the objective's constant term. ``spec["c"]`` is the
    objective GRADIENT, so the kernel optimises ``c @ x`` while the model's
    objective is ``c @ x + obj_const``; the constant is popped here (it is not a
    kernel input) and added back to the incumbent and the bound on the way out.
    Both must be corrected: the incumbent IS the reported ``objective``, and a
    bound left on the shifted scale is a false dual bound. Doing it here rather
    than at the call site means a new caller cannot forget it.

    ``initial_incumbent`` is given in the MODEL's objective values, so it is
    shifted the other way before it goes in.
    """
    import discopt._rust as _rust

    spec = dict(spec)
    obj_const = float(spec.pop("obj_const", 0.0))
    _init_inc = cfg.get("initial_incumbent", None)
    if _init_inc is not None:
        _init_inc = float(_init_inc) - obj_const

    params = dict(
        max_nodes=cfg.get("max_nodes", 100000),
        gap_tol=cfg.get("gap_tol", 1e-4),
        int_tol=cfg.get("int_tol", 1e-5),
        oa_tol=cfg.get("oa_tol", 1e-6),
        max_oa_rounds=cfg.get("max_oa_rounds", 60),
        max_sep_rounds=cfg.get("max_sep_rounds", 12),
        fbbt_rounds=cfg.get("fbbt_rounds", 20),
        dominated_cols=cfg.get("dominated_cols", dominated_cols_enabled()),
        inherit=cfg.get("inherit", inherit_enabled()),
        initial_incumbent=_init_inc,
        time_limit_s=time_limit_s,
    )
    with _timing.charge("rust"):
        result: dict = dict(_rust.solve_convex_tree_py(**spec, **params))
    if obj_const:
        for _key in ("incumbent", "bound"):
            _v = result.get(_key)
            if _v is not None:
                result[_key] = float(_v) + obj_const
    return result


# Wall spent on the LAST convex-kernel attempt on this thread, whether or not the
# attempt was adopted (#911). ``Model.solve`` deducts it from the budget it hands the
# default path, so a DECLINED attempt can no longer make a ``time_limit=T`` solve run
# for ~2T. Thread-local because ``Model.solve`` may run concurrently on several
# threads and a process-global counter would let one solve deduct another's attempt.
class _AttemptClock(threading.local):
    def __init__(self) -> None:
        self.seconds = 0.0
        # The native-tree share of ``seconds`` (#1422). ``Model.solve`` bills the
        # whole attempt to ``SolveResult.wall_time`` and needs this split to keep
        # the documented ``rust_time + python_time == wall_time`` partition true.
        self.rust_seconds = 0.0
        # Rigorous dual bound proved by a DECLINED attempt, in the MODEL's objective
        # values, or None (#1422). See :func:`last_declined_bound`.
        self.declined_bound: Optional[float] = None
        # VERIFIED feasible point held by a DECLINED attempt, as
        # ``(objective, x_dict)``, or None (#1440). Published only after the #779
        # guard passes on the pristine model. See :func:`last_declined_incumbent`.
        self.declined_incumbent: Optional[tuple] = None
        # Why the last attempt stood aside for the convex-MINLP route before its
        # tree ran (#1624), or None. See :func:`last_deferred_reason`.
        self.deferred_reason: Optional[str] = None


_ATTEMPT = _AttemptClock()


def last_deferred_reason() -> Optional[str]:
    """The route verdict the last attempt on this thread deferred to, or None (#1624).

    Set only when :func:`try_convex_solve` was handed a ``defer_to`` probe and the
    probe named a route; the kernel's tree then never ran.
    """
    return _ATTEMPT.deferred_reason


def last_attempt_seconds() -> float:
    """Wall of the last convex-kernel attempt on this thread, in seconds.

    **Exactly 0.0 when the flag is off**, which is load-bearing rather than cosmetic:
    ``Model.solve`` subtracts this from the budget it passes to ``solve_model``, so a
    nonzero reading on the default path would perturb every deadline-sensitive
    decision in the solver. :func:`try_convex_solve` therefore resets it to 0.0 on
    entry and starts the clock only *after* the flag check, so a flag-off solve
    subtracts a literal zero and stays bit-identical.

    A thread that has never run an attempt reads 0.0: ``threading.local`` re-runs a
    subclass's ``__init__`` the first time the object is touched on each thread.
    """
    return float(_ATTEMPT.seconds)


def last_declined_incumbent() -> Optional[tuple]:
    """VERIFIED feasible point held by the last DECLINED attempt, or ``None``.

    Returns ``(objective, x_dict)`` in the MODEL's own objective values and
    variable names, or ``None``. #1440, the incumbent counterpart of
    :func:`last_declined_bound`.

    **Published only for ``time_limit`` / ``node_limit``**, the same two outcomes
    the bound uses and for the same reason: ``exhausted`` means the kernel is
    already telling us something is off, and nothing is worth taking from a run we
    have just decided not to trust.

    **Published only after the point VERIFIES.** ``_incumbent_is_feasible`` --
    #779's guard, which the certify path gates on -- evaluates the pristine model's
    rows, bounds and integrality at the point. That is the whole soundness argument
    and it is a check rather than an inference: a point that passes is feasible, so
    for a minimization its objective is at or above the true optimum, and adopting
    it cannot produce a false primal. A failed or raising verification publishes
    nothing.

    Measured on ``clay0303hfsg`` (see :func:`keep_declined_incumbent_enabled`): the
    point arrives late, as #1422's back-loading predicts -- 0/5 declined attempts
    hold one at a 10 s budget, 4/5 at 12 s, 5/5 at 14 s -- and every one that
    appeared verified, at 47287.56 against a reference optimum of 26669.11.
    """
    return _ATTEMPT.declined_incumbent


def last_declined_bound() -> Optional[float]:
    """Dual bound proved by the last DECLINED attempt on this thread, or ``None``.

    #1422. The kernel's result is adopted only when it fully certifies optimality
    (:func:`try_convex_solve`), so on every other outcome the tree's rigorous dual
    bound was computed and then thrown away — while the attempt had already spent
    the caller's whole budget, leaving the default path ~0 s and no bound of its
    own. ``ball_mk2_30`` is the issue's own instance: the kernel proves ``-28.8789``
    and ``Model.solve`` reports ``bound=None``.

    **Published only for ``time_limit`` / ``node_limit``** — the two outcomes whose
    ``bound`` is the running minimum over *open* nodes, i.e. a genuine dual bound on
    a tree that simply ran out of budget. ``exhausted`` (numerical non-closure) and a
    certified-but-unverifiable incumbent are deliberately excluded: in both the
    kernel is already telling us something is off, and a bound is not worth taking
    from a run we have just decided not to trust.

    Soundness evidence (entry experiment, ``scratchpad/ck_soundness.py``): every
    declined bound on the 39 convex-kernel-eligible instances of the MINLPLib
    snapshot, checked against ``minlplib.solu``. **12 oracle-backed comparisons, 0
    bounds above their reference optimum**, plus 19/19 certifiers matching the
    oracle. Their quality varies and the range is measured, not assumed: from
    nearly worthless (``p_ball_20b_5p_2d_m`` proves ~0 against a true optimum of
    2.437) to substantial (``clay0303hfsg`` proves 19188.0 against 26669.1). See
    :func:`keep_declined_bound_enabled` for why that does not weaken the case, and
    for the measurement showing this is no substitute for fixing the allocation —
    with the kernel disabled entirely, ``ball_mk2_30``'s default path proves
    **-27.8836**, tighter than the -28.8789 recovered here.

    In the MODEL's objective values (``solve_convex_tree`` adds the objective
    constant back to ``bound`` at its single chokepoint), so no caller has to
    re-shift it. Reset to ``None`` on entry to every attempt, so a stale reading
    from a previous solve on this thread can never be adopted.
    """
    return _ATTEMPT.declined_bound


def last_attempt_rust_seconds() -> float:
    """Native-tree share of :func:`last_attempt_seconds`, in seconds (#1422).

    The attempt is spec build + convexity classification (Python/JAX), the native
    convex tree (Rust), and the #779 incumbent verification (Python/JAX). ``Model.solve``
    bills the whole attempt to ``SolveResult.wall_time``; without this split it would
    have to guess which side of the documented ``rust_time``/``python_time`` partition
    to charge, and the partition is documented as exact. Always ``<=``
    :func:`last_attempt_seconds`, and exactly 0.0 when no tree ran (flag off, or a
    model the spec builder declined).
    """
    return float(_ATTEMPT.rust_seconds)


def try_convex_solve(
    model,
    *,
    time_limit: float = 3600.0,
    gap_tolerance: float = 1e-4,
    abs_gap_tolerance: Optional[float] = None,
    defer_to: Optional[Callable[[Any], Optional[str]]] = None,
) -> Optional[SolveResult]:
    """Route `model` to the native convex kernel, or return ``None`` to fall back.

    Scoped to the smaller/quickly-certifiable convex MINLPs (#798): the kernel gets
    a BOUNDED attempt (``min(time_limit, DISCOPT_CONVEX_KERNEL_BUDGET)``, default
    120 s) and its result is used ONLY when it fully **certifies optimality** and
    the incumbent is verified feasible against the pristine model (#779). Everything
    else — flag off, non-convex, not-certified-within-budget, no incumbent, or an
    unverifiable incumbent — returns ``None`` so the caller keeps the (always-correct)
    default path. Proven-infeasible roots are surfaced. Never reports an unsound or
    uncertified result.

    **Budget accounting (#911).** The attempt is bounded, but until this was fixed it
    was *additive*: ``Model.solve`` afterwards called ``solve_model`` with the
    caller's FULL ``time_limit``, so an eligible-but-uncertifiable model paid the
    attempt on top of its whole default budget. Measured OFF-vs-ON, interleaved, 2
    replicates (``issue911_convex_kernel_budget_entry.py``), medians:

    ==================  ======  ==========  ==========  =========
    instance            budget  OFF wall    ON before   ON after
    ==================  ======  ==========  ==========  =========
    clay0304hfsg          10 s   10.55 s     22.01 s     12.94 s
    clay0305hfsg          10 s   11.89 s     23.88 s     12.89 s
    clay0305hfsg          30 s   31.35 s     63.33 s     33.19 s
    clay0304hfsg          30 s   31.13 s    269.17 s     37.06 s
    ==================  ======  ==========  ==========  =========

    :func:`last_attempt_seconds` publishes the attempt wall and ``Model.solve``
    subtracts it. The spec build is inside the clock deliberately: it is the
    convexity classification, and on the instances this hazard bites it is itself
    ~1 s of wall. The ``clay0304hfsg`` 30 s cell needed a second fix as well — the
    native tree polled its own deadline only *between* nodes (see
    ``ConvexKernelSpec::solve_node_cut_until``); deduction alone would have moved it
    from 269 s to ~237 s, still 7.9x the stated limit.

    Every instance the kernel *certifies* is bit-unchanged by this: same objective and
    same node count on all four certifying cells of the panel.

    **Why the attempt is NOT capped to a fraction of the budget** (the first design,
    falsified before it was built): the kernel needs the large majority of a tight
    budget on exactly the instances where it wins. Measured here, ``clay0303hfsg``
    certifies in ~8 s and turns a 10 s OFF-arm ``time_limit`` (no incumbent) into a
    certified optimum; any fractional cap below ~0.8 of the budget gives that back.
    The fraction was dropped rather than shipped as a dead knob.

    **Deferring to the convex-MINLP route (#1624).** ``defer_to`` is consulted once
    the model is known to be kernel-eligible (its spec built) and before the tree
    runs. When it returns a reason, the attempt declines without running the tree, so
    the budget goes to ``solve_model`` and the route it would take. Asked only after
    the spec, so the router's classification is paid only on kernel-eligible models,
    and inside the clock, so that cost is billed like the rest of the attempt.
    """
    _ATTEMPT.seconds = 0.0
    _ATTEMPT.rust_seconds = 0.0
    # #1422: cleared BEFORE the flag check, so a flag-off solve (and any later solve
    # on this thread) can never read a bound left behind by an earlier attempt.
    _ATTEMPT.declined_bound = None
    _ATTEMPT.declined_incumbent = None
    _ATTEMPT.deferred_reason = None
    if not convex_kernel_enabled():
        return None
    # Clock starts HERE, after the flag check, so a flag-off solve reads exactly 0.0
    # (see ``last_attempt_seconds``). The ``finally`` covers EVERY exit — including
    # the decline paths below and an exception mid-attempt, which still consumed
    # wall the caller has to pay for.
    _attempt_t0 = time.perf_counter()
    try:
        return _attempt_convex_solve(
            model,
            time_limit=time_limit,
            gap_tolerance=gap_tolerance,
            abs_gap_tolerance=abs_gap_tolerance,
            defer_to=defer_to,
        )
    finally:
        _ATTEMPT.seconds = time.perf_counter() - _attempt_t0


def _attempt_convex_solve(
    model,
    *,
    time_limit: float,
    gap_tolerance: float,
    abs_gap_tolerance: Optional[float] = None,
    defer_to: Optional[Callable[[Any], Optional[str]]] = None,
) -> Optional[SolveResult]:
    """The attempt itself; :func:`try_convex_solve` wraps it to clock every exit."""
    import os

    import numpy as np

    from discopt.modeling.core import SolveResult

    spec = build_convex_spec(model)
    if spec is None:
        return None

    if defer_to is not None:
        reason = defer_to(model)
        if reason is not None:
            _ATTEMPT.deferred_reason = reason
            logger.info("convex kernel: deferring to the convex-MINLP route (%s)", reason)
            return None

    budget = min(time_limit, float(os.environ.get("DISCOPT_CONVEX_KERNEL_BUDGET", "120")))
    t0 = time.perf_counter()
    try:
        r = solve_convex_tree(
            spec,
            time_limit_s=budget,
            gap_tol=gap_tolerance,
            initial_incumbent=None,
        )
    finally:
        # Publish the native tree's wall even when it raised: the caller still paid
        # for it and still has to bill it (#1422). Records only -- nothing is
        # swallowed, the exception propagates to ``try_convex_solve``'s own
        # ``finally`` exactly as before.
        _ATTEMPT.rust_seconds = time.perf_counter() - t0
    wall = time.perf_counter() - t0

    incumbent = r["incumbent"]
    inc_x = np.asarray(r["incumbent_x"], float)

    if r["status"] == "infeasible":
        return SolveResult(
            status="infeasible",
            bound=r["bound"],
            wall_time=wall,
            nlp_bb=False,
            algorithm_route=_ROUTE,
        )
    # Use the kernel result ONLY when it CERTIFIED optimality within budget; any
    # limit / feasible-only / no-incumbent outcome defers to the default path, which
    # then gets the caller's budget MINUS what this attempt just spent (#911).
    if r["status"] != "optimal" or incumbent is None or inc_x.size == 0:
        # #1422: the tree's rigorous dual bound used to die here with the attempt,
        # after it had already spent the caller's whole budget. Publish it for
        # ``Model.solve`` to adopt (behind DISCOPT_CONVEX_KERNEL_KEEP_BOUND) -- but
        # ONLY from the two outcomes whose ``bound`` is a genuine minimum over open
        # nodes. See :func:`last_declined_bound` for the soundness evidence and for
        # why ``exhausted`` is excluded.
        if r["status"] in ("time_limit", "node_limit"):
            from discopt.solvers._gap import BOUND_INF

            _b = r.get("bound")
            # ``BOUND_INF`` is the solvers' shared "no bound yet" sentinel (1e19).
            # The kernel reports the sentinel rather than ``inf``, so a plain
            # ``isfinite`` check would adopt "no bound" as if it were one.
            if _b is not None and np.isfinite(_b) and abs(float(_b)) < BOUND_INF:
                _ATTEMPT.declined_bound = float(_b)
        # #1440: the same attempt may also be holding a feasible point, which dies
        # here with it. Deliberately OUTSIDE the status gate above: that gate exists
        # because only those two statuses make ``bound`` a genuine minimum over OPEN
        # nodes, and an incumbent carries no such caveat -- it is a POINT, and the
        # verifier settles it directly whatever the tree's status was.
        _publish_declined_incumbent(model, incumbent, inc_x)
        return None
    status = "optimal"

    # Map the flat structural point back onto the ORIGINAL model's variables
    # (reformulation appends aux columns, so the original vars are a prefix), and
    # VERIFY feasibility against the pristine model — the #779 guard. Any violation
    # beyond tolerance ⇒ fall back rather than report an unsound incumbent.
    # #2727: judge and REPORT the point at its integral realisation. The verifier
    # rounds integer columns before it checks rows, so a tolerance-integral vertex
    # used to pass with a fractional objective it cannot claim (a binary at 2^-17
    # carrying 2^-9 of a 256*b term). The objective is the snapped point's own.
    claimed = _claimed_incumbent(model, inc_x)
    if claimed is None:
        return None
    incumbent, x_dict, inc_x = claimed

    # #2693: re-judge the certificate on the pair actually reported, with BOTH
    # caller tolerances and the shared arithmetic (``solver._gap_criterion``,
    # denominator floor 1e-10). The kernel's own test is relative with a unit
    # floor and runs before the objective constant is restored, and this check
    # used to skip a zero incumbent and divide by ``max(1, |obj|)``: a 0 on a
    # maximum of 0.00195 (absolute gap 0.0078, relative gap 1) was certified.
    from discopt.solver import _gap_criterion, _resolve_abs_gap_tolerance
    from discopt.solvers._gap import reported_gap

    abs_tol = _resolve_abs_gap_tolerance(abs_gap_tolerance)
    inc_f, bnd_f = float(incumbent), float(r["bound"])
    sense_max = bool(spec.get("sense_max", False))
    # Bound validity and direction: a MAXIMIZE bound sits at or above its
    # incumbent, a MINIMIZE bound at or below.
    ordered = np.isfinite(inc_f) and np.isfinite(bnd_f)
    if ordered:
        slack = abs_tol + 1e-9 * max(1.0, abs(inc_f))
        ordered = (bnd_f >= inc_f - slack) if sense_max else (bnd_f <= inc_f + slack)
    hi, lo = (inc_f, bnd_f) if inc_f >= bnd_f else (bnd_f, inc_f)
    criterion = _gap_criterion(hi, lo, gap_tolerance, abs_tol) if ordered else None
    if criterion is None:
        logger.debug(
            "convex kernel: reported pair (%.12g, %.12g) does not close the requested "
            "gap (rel %g, abs %g) or is mis-ordered; deferring to the default path",
            inc_f,
            bnd_f,
            gap_tolerance,
            abs_tol,
        )
        # #1440: the point was already verified feasible above; the gap, not the
        # point, failed. Recover it like any other declined incumbent.
        _publish_declined_incumbent(model, incumbent, inc_x)
        return None
    gap = reported_gap(inc_f, bnd_f, abs_tol=abs_tol)
    return SolveResult(
        status=status,
        objective=float(incumbent),
        bound=float(r["bound"]),
        gap=gap,
        x=x_dict,
        wall_time=wall,
        node_count=int(r["node_count"]),
        gap_certified=(status == "optimal"),
        nlp_bb=False,
        algorithm_route=_ROUTE,
    )


def _publish_declined_incumbent(model, incumbent, inc_x) -> None:
    """#1440: offer a DECLINED attempt's feasible point to :meth:`Model.solve`.

    Unlike the dual bound #1422 recovers, an incumbent can be CHECKED rather than
    inferred -- so it is, with #779's guard, against the PRISTINE model, before it is
    published at all. Fail closed: anything that does not verify, or that raises
    while being verified, publishes nothing and leaves the default path untouched.

    Idempotent per attempt by construction: ``try_convex_solve`` clears the slot
    before each attempt, and only one decline path runs per attempt.
    """
    import numpy as np

    if incumbent is None or not np.isfinite(incumbent):
        return
    inc_x = np.asarray(inc_x, float)
    if inc_x.size == 0:
        return
    try:
        claimed = _claimed_incumbent(model, inc_x)
        if claimed is not None:
            # #2727: the snapped point with its own objective, never the kernel's
            # value at the fractional vertex.
            _ATTEMPT.declined_incumbent = (claimed[0], claimed[1])
        else:
            logger.debug(
                "convex kernel: a declined attempt's incumbent %.12g did not verify "
                "against the pristine model; not publishing it",
                float(incumbent),
            )
    except Exception as exc:  # pragma: no cover - verifier robustness
        logger.debug(
            "convex kernel: verifying a declined attempt's incumbent raised %s: %s; "
            "not publishing it",
            type(exc).__name__,
            exc,
        )


def _unflatten(model, inc_x):
    """(dict name→array, flat original-var vector) from the kernel's structural x."""
    import numpy as np

    x_dict = {}
    flat = []
    off = 0
    for v in model._variables:
        vals = np.asarray(inc_x[off : off + v.size], float)
        off += v.size
        flat.extend(vals.tolist())
        x_dict[v.name] = vals.reshape(v.shape) if v.shape else vals.reshape(())
    return x_dict, np.asarray(flat, float)


def _claimed_incumbent(model, inc_x):
    """#2727: ``(objective, x_dict, structural_x)`` at the point ``inc_x`` CLAIMS.

    Integer columns of the original variables are rounded (``snap_integers``, the
    verifier's convention), the point is verified against the pristine model, and
    the objective is evaluated there. ``None`` when the snapped point does not
    verify or its objective cannot be evaluated. The structural vector keeps the
    kernel's auxiliary columns after the snapped original prefix.
    """
    import numpy as np

    from discopt.validation.feasibility import snap_integers, verify_point

    inc_x = np.asarray(inc_x, float)
    _, x_flat = _unflatten(model, inc_x)
    x_snap = snap_integers(model, x_flat)
    vr = verify_point(model, x_snap, with_objective=True)
    if not vr.ok or vr.objective is None or not np.isfinite(vr.objective):
        return None
    struct = inc_x.copy()
    struct[: x_snap.size] = x_snap
    x_dict, _ = _unflatten(model, struct)
    return float(vr.objective), x_dict, struct


def _incumbent_is_feasible(model, x_flat, tol: float = 1e-5) -> bool:
    """#779: evaluate the PRISTINE model's constraints at `x_flat`; True iff feasible.

    #908: this used to ``zip(g, model._constraints)`` — pairing per-ROW evaluator
    values against per-CONSTRAINT-OBJECT entries. On any vector constraint the two
    desynchronise (and ``zip`` silently truncates to the shorter), so it vouched for
    points violating a row outright; it also checked neither variable bounds nor
    integrality. It now delegates to the single verifier, which enumerates rows from
    the evaluator's own row map.

    ``tol`` is accepted for call-compatibility and ignored: the verifier keys its
    tolerance on each row's own scale rather than on a flat constant, which is what
    fixes the scale-blindness in both directions.
    """
    from discopt.validation.feasibility import verify_point

    return bool(verify_point(model, x_flat).ok)
