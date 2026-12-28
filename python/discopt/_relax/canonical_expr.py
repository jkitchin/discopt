"""Canonical factorable normal form for the claim dispatch (issue #632, R1.1).

This module hash-conses a model's objective + constraint expression DAGs into a
content-addressed canonical form. It underpins the uniform factorable relaxation
engine (``uniform_relax.build_uniform_relaxation``) that, as of the #632 cutover,
replaced the federated defer-list of claim predicates with one uniform "one owner
per atom" dispatch (the BARON/Couenne/SCIP AVM shape).

What "canonical" buys:

- **Content addressing.** Structurally identical subexpressions intern to the
  *same* :class:`CNode` object, so a claim keyed on a ``CNode`` survives the
  ``distribute_products`` tree rebuild by construction (killing the id()-orphaning
  and keep-alive-pinning fragility of the current federation) and shares one aux
  column across occurrences (CSE).
- **A total grammar.** Every node is a var / const / sum / prod / pow / call /
  callN / opaque, normalized deterministically, so the downstream atomizer can
  assign exactly one owner per node with no arbitration.

Design decision (refinement over the plan's §2.1 draft — recorded in the plan
§9): canonicalization is **fully box-independent**. Division ``a/b`` is
represented structurally as ``a · b^-1`` (a negative-exponent product factor);
the *soundness* gate that a reciprocal needs a sign-definite denominator is a
**dispatch** concern (checked per node box, where a zero-spanning denominator
routes the ratio atom to the composed fallback), NOT a canonicalization concern.
This keeps one canonical DAG valid across every B&B node while per-node dispatch
stays box-aware. Repeated-factor merging is therefore restricted to
positive-integer exponents so that ``x · x^-1`` is never collapsed to ``1`` (which
would change the value at ``x = 0``).

Semantic faithfulness is the load-bearing property and is tested directly
(``test_canonical_expr.py``): :func:`reconstruct` rebuilds an ``Expression`` from
a ``CNode`` and it must evaluate equal to the original at random points; anything
the grammar cannot represent soundly becomes an ``opaque`` node that reconstructs
to the *original* subexpression verbatim, so equivalence holds trivially there and
the relaxation layer falls back to its existing path for that node.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import operator
import os
import time
from typing import Any, Callable, Optional

import numpy as np

from discopt._relax.scalarize import (
    indexed_scalar,
    scalar_elements,
    scalar_matmul_contraction,
    static_shape,
    sum_is_full_reduction,
)
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Expression,
    FunctionCall,
    IndexExpression,
    MatMulExpression,
    Model,
    Parameter,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    maximum,
)

__all__ = [
    "CNode",
    "CanonicalDAG",
    "canonicalize",
    "reconstruct",
    "UnsupportedCanonicalization",
    "RelaxationBuildAborted",
    "Atom",
    "AtomPartition",
    "atomize",
    "var_support",
    "is_affine",
]


def entropy_forms_enabled() -> bool:
    """``DISCOPT_ENTROPY_FORMS``: ``1.2 * x * log(x)`` has the relaxation of ``x * log(x)``.

    Default ON (performance-plan section 284); ``0`` leaves it a product of ``1.2 * x`` and
    ``log(x)``. The Rust solver reads the same switch (``bnb/mccormick_patch.rs``), for this and
    for two rules of its own.
    """
    value = os.environ.get("DISCOPT_ENTROPY_FORMS", "1").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"DISCOPT_ENTROPY_FORMS={value!r} is not recognized (0|1)")
    return value != "0"


class RelaxationBuildAborted(Exception):
    """A relaxation build (or the canonicalization under it) ran out of time.

    Raised only for a caller that passed an abort deadline -- i.e. one with a
    sound way to go without this relaxation (decline a structure, report a node
    as bound-less). Nothing built so far is returned or cached: an aborted build
    is discarded whole, never used truncated, so a bound cannot come from it.
    Defined here, the lowest layer that polls; re-exported by ``uniform_relax``.
    """


#: Recursive steps between deadline polls under an abort deadline. One poll is a
#: ``time.perf_counter()`` call; one step of a product costs ~70-170 us (QPLIB_3709),
#: so a 256-call stride bounds the overshoot to tens of milliseconds.
ABORT_POLL_STRIDE = 256


class UnsupportedCanonicalization(Exception):
    """Raised internally when a node cannot be canonicalized soundly.

    Never escapes to a caller: :func:`canonicalize` catches it and produces an
    ``opaque`` :class:`CNode` wrapping the original subexpression, so the
    relaxation layer falls back to its existing path for exactly that node.
    """


# --------------------------------------------------------------------------- #
# CNode — an interned canonical node
# --------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True, eq=False)
class CNode:
    """One node of the canonical DAG. Interned by :attr:`key` within a build.

    Two ``CNode`` objects are the same iff they are the *same object* (identity);
    interning guarantees structural equality ⇒ identity. :attr:`key` is a fully
    primitive nested tuple (str/int/float), so it is hashable, orderable by
    ``repr``, and content-addressed (deterministic across construction orders).

    kind      one of: "var", "const", "sum", "prod", "pow", "call", "callN",
              "opaque".
    key       the canonical content key (hashable, deterministic).
    children  the CNode operands (empty for leaves/opaque).
    payload   kind-specific data: var→flat index; const→float; sum→(coeffs,const);
              prod→(exponents,); pow→exponent; call/callN→func name; opaque→the
              original Expression + a unique token.
    """

    kind: str
    key: tuple
    children: tuple["CNode", ...]
    payload: Any

    def __hash__(self) -> int:
        return hash(self.key)

    def __repr__(self) -> str:
        return f"CNode({self.kind}, {self.key!r})"

    @property
    def is_opaque(self) -> bool:
        return self.kind == "opaque"


#: Instance attribute that caches :func:`_sort_key` on a :class:`CNode` (#2469).
_SORT_KEY_ATTR = "_sort_key_repr"


def _sort_key(node: "CNode"):
    """Total, deterministic ordering of CNodes (by their primitive key repr).

    #2469: cached on the node. ``key`` is a nested tuple that embeds every
    descendant's key, so ``repr`` costs the size of the subtree, and a node is
    sorted once per sum or product it is merged into: on maxcsp-ehi-85-297-12
    ``canonicalize`` made 1.08M ``repr`` calls (1.65 s of 13 s under cProfile) for
    ~154k nodes. ``key`` is immutable, so the cached string is the one ``repr``
    would return; the order is unchanged.
    """
    cached = node.__dict__.get(_SORT_KEY_ATTR)
    if cached is None:
        cached = repr(node.key)
        object.__setattr__(node, _SORT_KEY_ATTR, cached)
    return cached


# Numpy-backed evaluators for constant-argument intrinsic calls. Deliberately the
# numpy analogues of discopt's own (jnp-based) evaluator, which agree to ~1e-15 on
# these functions — well inside the semantic-equivalence tolerance. Intrinsics
# whose evaluator is not a plain numpy ufunc (erf/sigmoid/softplus/sign) and the
# n-ary ops beyond min/max are intentionally absent: those are left unfolded (a
# call node), which the atomizer's zero-support guard still keeps out of the
# univariate bucket.
_UNARY_CONST_FN = {
    "exp": np.exp, "log": np.log, "log2": np.log2, "log10": np.log10, "sqrt": np.sqrt,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "atan": np.arctan, "asin": np.arcsin,
    "acos": np.arccos, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh, "log1p": np.log1p,
    "expm1": np.expm1, "abs": np.abs,
}  # fmt: skip
_NARY_CONST_FN = {"min": min, "max": max}


def _fold_const_call(name: str, values: tuple[float, ...]) -> Optional[float]:
    """Evaluate an intrinsic on constant argument(s), or ``None`` to not fold.

    A call whose arguments are all constant (e.g. ``sin(2.0)``) is a constant, not
    a nonlinear atom; folding it keeps it out of the atomizer's univariate bucket
    (the #636 Finding-2 trap of a zero-variable "univariate" atom). Returns
    ``None`` (leave the call unfolded) for unsupported intrinsics or when the
    result is not a finite real (out-of-domain arg, e.g. ``log(-1)`` → nan) — never
    a nan/complex constant in the canonical form.
    """
    try:
        with np.errstate(all="ignore"):  # out-of-domain (log(-1)) -> nan, handled below
            if len(values) == 1 and name in _UNARY_CONST_FN:
                out = float(_UNARY_CONST_FN[name](float(values[0])))
            elif name in _NARY_CONST_FN:
                out = float(_NARY_CONST_FN[name](*(float(v) for v in values)))
            else:
                return None
    except (ArithmeticError, ValueError, TypeError):
        return None
    return out if math.isfinite(out) else None


# --------------------------------------------------------------------------- #
# Canonicalizer
# --------------------------------------------------------------------------- #
class _Canonicalizer:
    """Builds interned CNodes for one model (one build's lifetime)."""

    def __init__(self, model: Model, abort_deadline: Optional[float] = None):
        self.model = model
        self.n_vars = sum(v.size for v in model._variables)
        self._abort_deadline = abort_deadline
        self._abort_polls = 0
        self._intern: dict[tuple, CNode] = {}
        # id(expr) -> (expr, CNode). Each entry PINS its source Expression, so an
        # id() in the memo can never be recycled by a different expression while
        # the entry exists. Pinning by the model alone is not enough: the sum
        # branch canonicalizes temporary element expressions from
        # ``scalar_elements``, which are freed on return, and a later temporary
        # reusing the address got the stale CNode of a different term — a false
        # certified bound (#1283).
        self._memo: dict[int, tuple[Expression, CNode]] = {}
        self._opaque_counter = itertools.count()
        # #1944: distribute a product of two affine forms (see
        # ``SolverTuning.distribute_affine_products``). Read once per build.
        from discopt.solver_tuning import current as _tuning

        _tun = _tuning()
        self._distribute_max = (
            int(_tun.distribute_affine_products_max) if _tun.distribute_affine_products else 0
        )
        # Bare bilinear products ``x_i * x_j`` the model has without distribution,
        # as ``frozenset({key_i, key_j})``; filled by :func:`canonicalize`.
        self._existing_pairs: frozenset = frozenset()
        # Set on :func:`canonicalize`'s first walk: the pair sets of the products
        # distribution could rewrite there, so a model with none is walked once.
        self._distribute_candidates: Optional[list[list[frozenset]]] = None

    # -- interning ---------------------------------------------------------- #
    def _mk(self, kind: str, key: tuple, children: tuple[CNode, ...], payload: Any) -> CNode:
        existing = self._intern.get(key)
        if existing is not None:
            return existing
        node = CNode(kind=kind, key=key, children=children, payload=payload)
        self._intern[key] = node
        return node

    def _var(self, flat: int) -> CNode:
        return self._mk("var", ("var", int(flat)), (), int(flat))

    def _const(self, value: float) -> CNode:
        v = float(value)
        return self._mk("const", ("const", v), (), v)

    def _opaque(self, expr: Expression) -> CNode:
        # Distinct opaque nodes must not collapse (they may be different subexprs);
        # a per-node token keeps their keys unique while still interning the exact
        # same object if visited twice.
        token = next(self._opaque_counter)
        return self._mk("opaque", ("opaque", token), (), expr)

    def _pow(self, base: CNode, p: float) -> CNode:
        if p == 1.0:
            return base
        if p == 0.0:
            return self._const(1.0)
        return self._mk("pow", ("pow", base.key, float(p)), (base,), float(p))

    def _abs_if_sign_lost(self, base: CNode, q: float, e: float) -> CNode:
        """Base to use when folding ``(base^q)^e`` into ``base^(q*e)``.

        ``base`` itself when the fold is an identity on the expression's real
        domain; ``|base|`` when ``q`` is an integer, ``e`` is fractional and
        ``q*e`` is not an even integer, the one case where ``base^q`` may be
        negative-based yet the fold drops its sign (see ``_prod``).
        """
        q, e = float(q), float(e)
        if e.is_integer() or not q.is_integer():
            return base
        qe = q * e
        if qe.is_integer() and qe % 2 == 0:
            return base
        return self._call("abs", base)

    def _call(self, name: str, arg: CNode) -> CNode:
        if arg.kind == "const":
            folded = _fold_const_call(name, (arg.payload,))
            if folded is not None:
                return self._const(folded)
        return self._mk("call", ("call", name, arg.key), (arg,), name)

    def _callN(self, name: str, args: tuple[CNode, ...]) -> CNode:
        if all(a.kind == "const" for a in args):
            folded = _fold_const_call(name, tuple(a.payload for a in args))
            if folded is not None:
                return self._const(folded)
        key = ("callN", name, tuple(a.key for a in args))
        return self._mk("callN", key, args, name)

    # -- sum / prod builders (normalizing) ---------------------------------- #
    def _sum(self, terms: list[tuple[float, CNode]], const: float) -> CNode:
        """Build a normalized additive node from (coef, child) terms + constant.

        Flattens nested sums, folds child constants into ``const``, merges equal
        children by summing coefficients, drops zero-coefficient terms, and orders
        terms deterministically. Collapses to a bare child/const when trivial.
        """
        # id(child) -> [coef, child]. #2469: keyed by identity, not ``child.key``:
        # ``_mk`` interns every node, so within one canonicalization a key has
        # exactly one node, and ``id`` groups the same terms without rehashing a
        # nested key tuple (its whole subtree) on every lookup. Only ``values()``
        # is ever read back.
        acc: dict[int, list] = {}
        const_acc = float(const)
        stack = list(terms)
        while stack:
            coef, child = stack.pop()
            coef = float(coef)
            if coef == 0.0:
                continue
            if child.kind == "const":
                const_acc += coef * child.payload
                continue
            if child.kind == "sum":
                child_coeffs, child_const = child.payload
                const_acc += coef * child_const
                for cc, ch in zip(child_coeffs, child.children):
                    stack.append((coef * cc, ch))
                continue
            slot = acc.get(id(child))
            if slot is None:
                acc[id(child)] = [coef, child]
            else:
                slot[0] += coef
        return self._sum_node(acc, const_acc)

    def _sum_node(self, acc: dict, const_acc: float) -> CNode:
        """The interned node of merged ``id(child) -> [coef, child]`` terms plus a
        constant: zero terms dropped, the rest ordered by ``_sort_key`` (a total
        order on distinct keys, so the insertion order of ``acc`` does not matter),
        collapsed to a bare child or constant when trivial."""
        ordered = sorted(
            ((c, ch) for c, ch in acc.values() if c != 0.0),
            key=lambda t: _sort_key(t[1]),
        )
        if not ordered:
            return self._const(const_acc)
        if len(ordered) == 1 and const_acc == 0.0 and ordered[0][0] == 1.0:
            only_child: CNode = ordered[0][1]
            return only_child
        coeffs = tuple(float(c) for c, _ in ordered)
        children = tuple(ch for _, ch in ordered)
        key = ("sum", tuple((c, ch.key) for c, ch in zip(coeffs, children)), const_acc)
        return self._mk("sum", key, children, (coeffs, const_acc))

    def _prod(self, factors: list[tuple[CNode, float]], coef: float = 1.0) -> CNode:
        """Build a normalized product from (base, exponent) factors × a scalar coef.

        Flattens nested products, folds constant bases into ``coef``, and merges
        equal bases by **summing exponents ONLY when both are positive** (so a
        genuine reciprocal ``x^-1`` never cancels ``x`` into ``x^0`` — that would
        change the value at ``x = 0``). A leading scalar ``coef`` is emitted as a
        surrounding sum (``coef · prod``) so products stay monic.
        """
        if len(factors) == 2 and coef == 1.0:
            fast = self._var_pair_prod(factors)
            if fast is not None:
                return fast
        # id(base) -> [exp_sum, base] (mergeable set); identity keys, see ``_sum``.
        merged: dict[int, list] = {}
        unmerged: list[tuple[CNode, float]] = []  # non-mergeable factors kept as-is
        coef_acc = float(coef)
        stack = list(factors)
        # Preserve coupled univariate atoms: when a factor is a transcendental
        # ``call`` (log/exp/…), a sibling scaled factor ``c·g`` must stay INTACT so
        # the atom recognizers see the shared affine form — e.g. ``(2x)·log(2x)`` is
        # ``t·log(t)`` with ``t = 2x``, but extracting the ``2`` into ``coef_acc``
        # would leave ``2·(x·log(2x))`` and break the ``_entropy_prod_var`` /
        # ``_xexp_prod_var`` match (issue #640 Bucket 4 regression). The
        # scalar-extraction CSE only targets pure variable products (``x0·x1``),
        # which carry no ``call`` factor, so gate it off when one is present.
        _has_call_factor = any(getattr(b, "kind", None) == "call" for b, _ in factors)
        while stack:
            base, exp = stack.pop()
            exp = float(exp)
            if exp == 0.0:
                continue
            if base.kind == "const":
                # const**exp is a constant multiplier. It is not total over the
                # reals: 0**(negative) raises (e.g. division by a zero-valued
                # parameter) and (negative)**(fractional) yields a complex. Both
                # mean this node has no sound real canonical form, so route it to
                # opaque rather than letting the exception escape canonicalize()
                # (the module's "never raises to the caller" contract).
                try:
                    factor = float(base.payload) ** exp
                except ArithmeticError as exc:
                    raise UnsupportedCanonicalization("undefined constant power") from exc
                if isinstance(factor, complex):
                    raise UnsupportedCanonicalization("non-real constant power")
                coef_acc *= factor
                continue
            # Flattening a power of a power or of a product. ``(b^q)^e = b^(q*e)`` and
            # ``(prod c_i^q_i)^e = prod c_i^(q_i*e)`` are identities only when every
            # base is nonnegative. For a FRACTIONAL ``e`` the inner value must be >= 0
            # for the outer power to be real, but a factor raised to an INTEGER inner
            # exponent can still be negative: ``(x^2)^0.5`` is ``|x|``, not ``x``, and
            # ``(x*y)^0.5`` is defined at ``x = y = -1`` while ``x^0.5 * y^0.5`` is not.
            # Folding them unchecked gave ``x*(x**2)**0.5 -> x**2`` (sign flipped on
            # ``x < 0``) and a certified wrong optimum. The exact identity there is
            # ``(prod c_i^q_i)^e = prod |c_i|^(q_i*e)`` (the inner product equals its
            # own absolute value), so such a factor folds as ``|c_i|``. ``abs`` is
            # unnecessary when ``q_i`` is fractional (then ``c_i >= 0`` on the
            # expression's domain already) or ``q_i*e`` is an even integer.
            if base.kind == "prod":
                inner_exps = base.payload[0]
                inner_coef = base.payload[1] if len(base.payload) > 1 else 1.0
                frac = not float(exp).is_integer()
                coef_acc *= (abs(float(inner_coef)) if frac else float(inner_coef)) ** exp
                for ie, ich in zip(inner_exps, base.children):
                    stack.append((self._abs_if_sign_lost(ich, ie, exp), ie * exp))
                continue
            if base.kind == "pow":
                q = base.payload
                stack.append((self._abs_if_sign_lost(base.children[0], q, exp), q * exp))
                continue
            if base.kind == "sum":
                # A monic scaled single term ``c·g`` (one child, zero const) inside a
                # product: ``(c·g)^exp = c^exp · g^exp``. Extract the scalar into
                # ``coef_acc`` and keep folding ``g`` so the product stays MONIC. This
                # canonicalizes ``(-2·x0)·x1`` and ``(-2·x1)·x0`` to the same
                # ``-2·prod(x0,x1)``, so commuted scaled products share one interned
                # node / lifted column (CSE) instead of two (issue #640 Bucket 4).
                # Guarded to a real ``c^exp`` (integer exp, or c>0 for a fractional
                # one) so no complex/undefined power slips through.
                scoeffs, sconst = base.payload
                if (
                    not _has_call_factor
                    and float(sconst) == 0.0
                    and len(base.children) == 1
                    and len(scoeffs) == 1
                    and float(scoeffs[0]) != 0.0
                    and (float(exp).is_integer() or float(scoeffs[0]) > 0.0)
                ):
                    try:
                        factor = float(scoeffs[0]) ** exp
                    except ArithmeticError as exc:
                        raise UnsupportedCanonicalization("undefined scaled-factor power") from exc
                    if isinstance(factor, complex):
                        raise UnsupportedCanonicalization("non-real scaled-factor power")
                    coef_acc *= factor
                    stack.append((base.children[0], exp))
                    continue
            # Mergeable only when positive (see docstring).
            if exp > 0:
                slot = merged.get(id(base))
                if slot is None:
                    merged[id(base)] = [exp, base]
                else:
                    slot[0] += exp
            else:
                unmerged.append((base, exp))

        factor_list: list[tuple[CNode, float]] = [
            (base, e) for e, base in merged.values() if e != 0.0
        ]
        factor_list.extend(unmerged)
        coef_acc *= self._as_entropy(factor_list)
        if coef_acc == 0.0:
            return self._const(0.0)
        if not factor_list:
            return self._const(coef_acc)
        factor_list.sort(key=lambda t: _sort_key(t[0]))
        # A single-factor product is never a ``prod`` node: b^1 is just ``b`` and
        # b^e is ``pow(b, e)`` — with the scalar coef applied by a surrounding sum.
        # (Collapsing this matters once constant-folding can turn a 2-factor
        # product like ``sin(2.0)·z`` into a single ``z`` factor; leaving it as
        # ``prod(z^1)`` would spuriously mark the affine result nonlinear — #636.)
        if len(factor_list) == 1:
            base_node, e = factor_list[0]
            single = base_node if e == 1.0 else self._pow(base_node, e)
            if coef_acc == 1.0:
                return single
            return self._sum([(coef_acc, single)], 0.0)
        exps = tuple(float(e) for _, e in factor_list)
        children = tuple(b for b, _ in factor_list)
        prod_key = ("prod", tuple((ch.key, e) for ch, e in zip(children, exps)))
        prod_node = self._mk("prod", prod_key, children, (exps,))
        if coef_acc == 1.0:
            return prod_node
        return self._sum([(coef_acc, prod_node)], 0.0)

    def _as_entropy(self, factors: list[tuple[CNode, float]]) -> float:
        """``a * log(u)`` with ``a = c * u`` as ``c`` times ``u * log(u)``: the other factor
        becomes ``u`` in ``factors``, and ``c`` is returned (1.0 where it is another product).

        ``1.2 * x * log(x)`` is read ``(1.2 * x) * log(x)``. As a product of two unrelated
        factors it has no lower bound where ``x`` can be 0. ``u`` may also be a product with
        such a factor, as in ``2 * x * log(x / s)``. The builder in Rust
        does the same (``Canon::as_entropy`` in ``bnb/spatial_build.rs``).
        """
        if len(factors) != 2 or not entropy_forms_enabled():
            return 1.0
        if any(e != 1.0 for _, e in factors):
            return 1.0
        for i in (0, 1):
            log = factors[1 - i][0]
            if log.kind == "call" and log.payload in ("log", "log2", "log10"):
                u = log.children[0]
                for w in (u, *(u.children if u.kind == "prod" else ())):
                    c = self._multiple(factors[i][0], w)
                    if c is not None:
                        factors[i] = (w, 1.0)
                        return c
        return 1.0

    @staticmethod
    def _multiple(a: CNode, u: CNode) -> Optional[float]:
        """``c`` with ``a = c * u``; ``None`` for ``a`` itself.

        One of the two has to be the very node that :meth:`_sum` makes of the other times a
        number, bit for bit, so nothing is taken for a multiple that is only close to one: what
        a coefficient is off by would stand before a ``log(u)`` without an end.
        """
        if a is u:
            return None

        def parts(node: CNode) -> tuple[tuple[float, ...], tuple[CNode, ...]]:
            if node.kind == "sum":
                return (*node.payload[0], node.payload[1]), node.children
            return (1.0, 0.0), (node,)

        (of_a, xs), (of_u, ys) = parts(a), parts(u)
        if not xs or len(xs) != len(ys) or any(x is not y for x, y in zip(xs, ys)):
            return None

        def factor(of: tuple[float, ...], by: tuple[float, ...]) -> Optional[float]:
            # ``v = c * w`` and the quotient are rounded once each: ``c`` is within two steps.
            q = of[0] / by[0]
            down, up = math.nextafter(q, -math.inf), math.nextafter(q, math.inf)
            for c in (q, down, up, math.nextafter(down, -math.inf), math.nextafter(up, math.inf)):
                if all(c * w == v for v, w in zip(of, by)):
                    return c
            return None

        c = factor(of_a, of_u)
        if c is None:
            c = factor(of_u, of_a)
            if not c:
                return None
            c = 1.0 / c
        return c if math.isfinite(c) and c != 0.0 else None

    def _var_pair_prod(self, factors: list[tuple[CNode, float]]) -> Optional[CNode]:
        """``x_i * x_j`` for two distinct variables at exponent 1, else ``None`` (#2469).

        The bilinear term is most of the products a model has (101,333 of
        maxcsp-ehi-85-297-12's), and for it the general :meth:`_prod` loop always
        ends the same way: nothing folds or merges, both factors survive at exponent
        ``1.0``, they are ordered by ``_sort_key`` (distinct keys, so the order is
        total) and interned as a monic ``prod``. This builds that node directly: the
        same key, children and payload, interned at the same point of the walk.
        """
        (a, ea), (b, eb) = factors
        if a.kind != "var" or b.kind != "var" or a is b or ea != 1.0 or eb != 1.0:
            return None
        if _sort_key(b) < _sort_key(a):
            a, b = b, a
        key = ("prod", ((a.key, 1.0), (b.key, 1.0)))
        return self._mk("prod", key, (a, b), ((1.0, 1.0),))

    @staticmethod
    def _affine_in_vars(node: CNode) -> Optional[tuple[list[tuple[float, CNode]], float]]:
        """``(terms, const)`` when ``node`` is ``const + sum_i c_i x_i`` over bare
        variables, else ``None``."""
        if node.kind == "var":
            return [(1.0, node)], 0.0
        if node.kind == "sum" and all(ch.kind == "var" for ch in node.children):
            coeffs, const = node.payload
            return [(float(c), ch) for c, ch in zip(coeffs, node.children)], float(const)
        return None

    def _distributable_parts(
        self, left: CNode, right: CNode
    ) -> Optional[
        tuple[list[tuple[float, CNode]], float, list[tuple[float, CNode]], float, list[frozenset]]
    ]:
        """``(a'x, c, b'y, d, pairs)`` when ``(c + a'x) * (d + b'y)`` may be distributed:
        both factors affine in bare variables, disjoint supports, at least one with more
        than one part, and the pair count within the cap. ``None`` otherwise."""
        fa = self._affine_in_vars(left)
        fb = self._affine_in_vars(right)
        if fa is None or fb is None:
            return None
        (ta, ca), (tb, cb) = fa, fb
        if len(ta) + (ca != 0.0) < 2 and len(tb) + (cb != 0.0) < 2:
            return None  # a bare bilinear x*y: nothing to distribute
        if {v.key for _, v in ta} & {v.key for _, v in tb}:
            return None
        if len(ta) * len(tb) > self._distribute_max:
            return None
        return ta, ca, tb, cb, [frozenset((xi.key, yj.key)) for _, xi in ta for _, yj in tb]

    def _distribute_affine_pair(self, left: CNode, right: CNode) -> Optional[CNode]:
        """``(c + a'x) * (d + b'y)`` as ``cd + c b'y + d a'x + sum a_i b_j x_i y_j``.

        ``None`` (keep the product) unless :meth:`_distributable_parts` admits it and
        at least one pair is already a product elsewhere in the model.
        Value-identical either way; why the distributed form is not looser at equal
        form intervals is in ``SolverTuning.distribute_affine_products`` (#1944).
        """
        parts = self._distributable_parts(left, right)
        if parts is None:
            return None
        ta, ca, tb, cb, pairs = parts
        # Distribute only when at least one pair is a product the model already
        # has. The gain is column sharing; without it the pairs are new columns.
        # Measured on tanksize (#1944): 38 new pairs, none shared; the root moved
        # 0.8382 -> 0.8419 and the kernel tree doubled (19,039 -> 37,709 nodes).
        if self._existing_pairs.isdisjoint(pairs):
            return None
        terms: list[tuple[float, CNode]] = []
        for ai, xi in ta:
            for bj, yj in tb:
                terms.append((ai * bj, self._prod([(xi, 1.0), (yj, 1.0)])))
        if cb != 0.0:
            terms.extend((cb * ai, xi) for ai, xi in ta)
        if ca != 0.0:
            terms.extend((ca * bj, yj) for bj, yj in tb)
        return self._sum(terms, ca * cb)

    # -- the recursive walk ------------------------------------------------- #
    def _poll_abort(self) -> None:
        """Count one expression toward the abort poll; raise past the deadline."""
        if self._abort_deadline is not None:
            self._abort_polls += 1
            if self._abort_polls % ABORT_POLL_STRIDE == 0:
                self._check_abort()

    def _check_abort(self) -> None:
        """Raise past the deadline."""
        if self._abort_deadline is not None and time.perf_counter() >= self._abort_deadline:
            raise RelaxationBuildAborted(
                f"canonicalization passed its abort deadline after {self._abort_polls} expressions"
            )

    def canon(self, expr: Expression) -> CNode:
        cached = self._memo.get(id(expr))
        if cached is not None:
            assert cached[0] is expr, "canonical memo id() collision (#1283)"
            return cached[1]
        self._poll_abort()
        try:
            node = self._canon_dispatch(expr)
        except UnsupportedCanonicalization:
            node = self._opaque(expr)
        self._memo[id(expr)] = (expr, node)
        return node

    def _canon_dispatch(self, expr: Expression) -> CNode:
        from discopt._relax.term_classifier import _get_flat_index
        from discopt.operators import atom_of

        # A registered domain operator (#1248 A): the model carries the LOWERING —
        # so evaluation, export and the Rust core see an ordinary expression — and
        # the lowering carries a tag naming the atom. Emitting the named ``call``
        # node here is what lets the relaxer envelope the composite whole instead
        # of term by term, which is the entire point of registering it.
        atom = atom_of(expr)
        if atom is not None:
            name, arg = atom
            return self._call(name, self.canon(arg))

        if isinstance(expr, Constant):
            if expr.value.ndim == 0:
                return self._const(float(expr.value))
            raise UnsupportedCanonicalization("array constant")

        if isinstance(expr, Parameter):
            val = np.asarray(expr.value)
            if val.ndim == 0:
                return self._const(float(val))
            raise UnsupportedCanonicalization("array parameter")

        if isinstance(expr, Variable):
            if expr.size == 1:
                flat = _get_flat_index(expr, self.model)
                if flat is not None:
                    return self._var(flat)
            raise UnsupportedCanonicalization("array variable")

        if isinstance(expr, IndexExpression):
            flat = _get_flat_index(expr, self.model)
            if flat is not None:
                return self._var(flat)
            if isinstance(expr.base, (Parameter, Constant)):
                entry = np.asarray(expr.base.value)[expr.index]
                if np.ndim(entry) == 0:
                    return self._const(float(entry))
            elif not isinstance(expr.base, Variable):
                element = indexed_scalar(expr)
                if element is not None:
                    return self.canon(element)
            raise UnsupportedCanonicalization("non-scalar index")

        if isinstance(expr, UnaryOp):
            if expr.op == "neg":
                return self._sum([(-1.0, self.canon(expr.operand))], 0.0)
            if expr.op == "abs":
                return self._call("abs", self.canon(expr.operand))
            raise UnsupportedCanonicalization(f"unary {expr.op}")

        if isinstance(expr, BinaryOp):
            return self._canon_binary(expr)

        if isinstance(expr, FunctionCall):
            return self._canon_call(expr)

        if isinstance(expr, SumOverExpression):
            return self._sum([(1.0, self.canon(t)) for t in expr.terms], 0.0)

        if isinstance(expr, SumExpression):
            # sum(array_variable) over its elements is affine; anything else is opaque.
            # Only a FULL reduction collapses to one affine form: `sum(A, axis=1)`
            # is one row per row of `A`, and folding its elements into a single
            # canonical sum is the axis-collapse of #1160.
            if not sum_is_full_reduction(expr):
                raise UnsupportedCanonicalization("axis-reduced sum (array-valued)")
            op = expr.operand
            if isinstance(op, Variable):
                from discopt._relax.term_classifier import _compute_var_offset

                offset = _compute_var_offset(op, self.model)
                terms = [(1.0, self._var(offset + k)) for k in range(op.size)]
                return self._sum(terms, 0.0)
            # A reduction over anything else — ``sum(10**y)``, ``sum(x*z)`` — is a
            # sum of its scalar ELEMENTS, which :mod:`_relax.scalarize` already
            # derives for the constraint path (it is value-preserving by
            # construction). Without this the whole reduction was one opaque node,
            # so ``log10(sum(10**y))`` had no envelope and the solve returned
            # ``bound=None`` (#1256) — while the same model written with scalar
            # variables relaxed fine. ``None`` means the elements cannot be derived
            # statically; that is the previous behaviour, unchanged.
            elems = scalar_elements(op)
            if elems is None:
                raise UnsupportedCanonicalization("sum reduction")
            return self._sum([(1.0, self.canon(e)) for e in elems], 0.0)

        if isinstance(expr, MatMulExpression):
            # A scalar-valued ``c @ x`` is the affine contraction ``sum_k c_k x_k``.
            # Left opaque, it had no envelope and an unbounded aux column, so a
            # trivial integer MILP written ``minimize(c @ x)`` got no dual bound
            # from AMP (#1502) while the same model with scalar terms certified.
            # ``None`` (array-valued, unknown shape, over the cap) keeps it opaque.
            contraction = scalar_matmul_contraction(expr, self._check_abort)
            if contraction is None:
                raise UnsupportedCanonicalization("matmul")
            return self.canon(contraction)

        raise UnsupportedCanonicalization(type(expr).__name__)

    def _canon_additive_chain(self, expr: BinaryOp) -> CNode:
        """``expr``'s ``+``/``-`` left spine, walked without recursing down it.

        A sum written term by term (``t1 + t2 + ... + tn``) is a left-folded chain of
        binary nodes, and the plain recursion spent about three frames per term: on
        ``autocorr_bern25-06``'s multilinear split the objective exhausted Python's
        default 1000-frame limit and the relaxation build raised ``RecursionError``
        (#2394). This walks down the spine with a loop and canonicalizes the operands
        in the order the recursion did (left operand before right, innermost first).

        #2462: it no longer builds, interns and memoizes the sum of every prefix of
        the chain. Each prefix sum cost its length, so an ``n``-term chain cost
        ``O(n^2)``: a 20,000-term objective spent over 45 s here (past a 30 s
        ``time_limit``, with no abort deadline on that caller). The prefixes are
        only intermediates -- a sum's children are flattened, so no other node
        holds one, and the DAG is read from its roots -- so one accumulator now
        carries the merged terms down the chain and only ``expr``'s own sum is
        built. Its coefficients and constant are the same floats the nested build
        produced: at each level the right operand's contribution is combined with
        the prefix's exactly as ``_sum`` combined the two (``R + P`` for the
        constant, ``prefix_coef + right_coef`` per child, both commutative), a
        coefficient that cancels to ``0.0`` and comes back is ``0.0 + c == c``, and
        the final node is built by the same ``_sum_node``. A spine node shared with
        another expression is not memoized now; reaching it again re-walks it to
        the same interned sum.

        The walk stops at a node already memoized or one that is a registered
        operator's lowering (``atom_of``); ``canon`` handles that node as before.
        """
        from discopt.operators import atom_of

        spine = [expr]
        cur = expr.left
        while (
            isinstance(cur, BinaryOp)
            and cur.op in ("+", "-")
            and id(cur) not in self._memo
            and atom_of(cur) is None
        ):
            spine.append(cur)
            cur = cur.left
        # The innermost operand, as the first level's ``_sum`` saw it (coef 1.0).
        acc: dict[int, list] = {}  # id(child) -> [coef, child], see ``_sum``
        node = self.canon(cur)
        if node.kind == "const":
            const_acc = 1.0 * node.payload
        elif node.kind == "sum":
            coeffs, const0 = node.payload
            const_acc = 1.0 * const0
            for cc, ch in zip(coeffs, node.children):
                acc[id(ch)] = [1.0 * cc, ch]
        else:
            const_acc = 0.0
            acc[id(node)] = [1.0, node]
        for e in reversed(spine):
            if e is not expr:
                self._poll_abort()  # ``canon(e)`` would have counted it
            sign = 1.0 if e.op == "+" else -1.0
            right = self.canon(e.right)
            # ``_sum([(1.0, prefix), (sign, right)], 0.0)`` pops ``right`` first:
            # its constant is added to 0.0, then the prefix's constant to that.
            base = 0.0
            if right.kind == "const":
                base += sign * right.payload
            elif right.kind == "sum":
                r_coeffs, r_const = right.payload
                base += sign * r_const
                for cc, ch in zip(r_coeffs, right.children):
                    self._acc_add(acc, sign * cc, ch)
            else:
                self._acc_add(acc, sign, right)
            const_acc = base + const_acc
        return self._sum_node(acc, const_acc)

    @staticmethod
    def _acc_add(acc: dict, coef: float, child: CNode) -> None:
        if coef == 0.0:
            return
        slot = acc.get(id(child))
        if slot is None:
            acc[id(child)] = [coef, child]
        else:
            slot[0] = slot[0] + coef

    def _canon_binary(self, expr: BinaryOp) -> CNode:
        op = expr.op
        if op in ("+", "-"):
            return self._canon_additive_chain(expr)
        if op == "*":
            left, right = expr.left, expr.right
            if isinstance(left, Constant) and left.value.ndim == 0:
                return self._sum([(float(left.value), self.canon(right))], 0.0)
            if isinstance(right, Constant) and right.value.ndim == 0:
                return self._sum([(float(right.value), self.canon(left))], 0.0)
            cl, cr = self.canon(left), self.canon(right)
            if self._distribute_candidates is not None:
                parts = self._distributable_parts(cl, cr)
                if parts is not None:
                    self._distribute_candidates.append(parts[4])
            elif self._distribute_max:
                dist = self._distribute_affine_pair(cl, cr)
                if dist is not None:
                    return dist
            return self._prod([(cl, 1.0), (cr, 1.0)])
        if op == "/":
            left, right = expr.left, expr.right
            if isinstance(right, Constant) and right.value.ndim == 0:
                denom = float(right.value)
                if denom == 0.0:
                    raise UnsupportedCanonicalization("division by zero constant")
                return self._sum([(1.0 / denom, self.canon(left))], 0.0)
            # a / b -> a · b^-1 (structural; sign-definiteness is a dispatch gate).
            return self._prod([(self.canon(left), 1.0), (self.canon(right), -1.0)])
        if op == "**":
            base, rexp = expr.left, expr.right
            if isinstance(rexp, Constant) and rexp.value.ndim == 0:
                return self._pow(self.canon(base), float(rexp.value))
            if isinstance(base, Constant) and base.value.ndim == 0:
                # ``b**e`` with a POSITIVE constant base is ``exp(ln(b) * e)`` —
                # an identity, not an approximation, for every real ``e``. Without
                # it the node is opaque, and an opaque node has no envelope: the
                # relaxation then has no valid objective bound at all and the solve
                # returns ``bound=None`` after one node (#1256, ``10**y`` written
                # for a log-concentration). ``exp`` is in the univariate table with
                # a certified-convex verdict on every box, so the rewrite hands the
                # engine a term it already relaxes.
                b = float(base.value)
                if b > 0.0:
                    return self._call("exp", self._sum([(math.log(b), self.canon(rexp))], 0.0))
                # ``b <= 0`` has no real-valued continuous extension in ``e``
                # (``(-2)**0.5``), so it stays unsupported rather than being given
                # an envelope that is wrong off the integers.
                raise UnsupportedCanonicalization("non-positive constant base")
            raise UnsupportedCanonicalization("non-constant exponent")
        raise UnsupportedCanonicalization(f"binary {op}")

    def _canon_call(self, expr: FunctionCall) -> CNode:
        name = expr.func_name
        args = expr.args
        if name.startswith("norm") and len(args) == 1:
            # ``dm.norm`` of a VECTOR is a reduction over its elements, spelled out
            # here exactly as the POUNCE tape lowers it (``_nl_expr_compiler.
            # _lower_norm``): ``norm1 = sum|e_i|``, ``norminf = max|e_i|``,
            # ``norm2 = sqrt(sum e_i*e_i)``, ``normp = (sum |e_i|**p)**(1/p)``. The
            # canonical node is then the one the user's own scalar spelling of the
            # same norm produces, so it relaxes through the existing abs / max /
            # square / sqrt envelopes and no new envelope is introduced (#1493).
            # Before, the vector argument became an array-valued opaque child and
            # the relaxation build raised ``TypeError`` on it, so no norm of a
            # vector ever had a dual bound.
            spelled = _norm_scalar_spelling(name, args[0])
            if spelled is not None:
                return self.canon(spelled)
            # #1903: the SPECTRAL norm of a matrix (largest singular value) is no
            # fold over elements, but it is a convex function of them with a
            # dedicated envelope (`uniform_relax._build_spectral_norm`). It
            # becomes a multivariable node over the row-major elements, the shape
            # carried in its name so the builder and the interval rule can rebuild
            # the matrix.
            shape = static_shape(args[0])
            if _norm_order(name) == 2.0 and shape is not None and len(shape) == 2:
                if 0 not in shape:
                    elems = scalar_elements(args[0])
                    if elems is not None:
                        return self._callN(
                            f"specnorm:{shape[0]}x{shape[1]}",
                            tuple(self.canon(e) for e in elems),
                        )
        if name == "prod" and len(args) == 1:
            # ``prod`` of an array is the product of its ELEMENTS (``jnp.prod``;
            # the tape's ``*`` fold in ``_nl_expr_compiler``), so it is spelled
            # out exactly as the user's ``x[0] * x[1] * ...`` would be and relaxes
            # through the existing bilinear/multilinear envelopes (#1582). Before,
            # the call stayed opaque with an array-shaped enclosure and the
            # relaxation build refused it, so no ``dm.prod`` model had a bound.
            spelled = _prod_scalar_spelling(args[0])
            if spelled is not None:
                return self.canon(spelled)
        if any(_array_valued(a) for a in args):
            # A call over an array-valued argument has no scalar canonical form
            # (a 2-D ``norm`` is jnp's MATRIX norm, not a fold over elements).
            # Keep the WHOLE call opaque -- a scalar node with its interval
            # enclosure -- rather than handing the builder an array-valued child
            # (#1493: that raised ``TypeError`` deep in the relaxation build).
            raise UnsupportedCanonicalization(f"call {name} of an array-valued argument")
        if len(args) == 1:
            return self._call(name, self.canon(args[0]))
        if len(args) >= 2:
            return self._callN(name, tuple(self.canon(a) for a in args))
        raise UnsupportedCanonicalization(f"call {name}/{len(args)}")


def _array_valued(expr: Expression) -> bool:
    """True when ``expr`` is statically known to be non-scalar."""
    shape = static_shape(expr)
    return shape is not None and shape != ()


def _norm_order(name: str) -> Optional[float]:
    """The ``p`` of a ``norm{p}`` call name, or ``None`` if it is not one."""
    suffix = name[len("norm") :]
    if suffix == "inf":
        return math.inf
    if suffix == "":
        return 2.0
    try:
        p = float(suffix)
    except ValueError:
        return None
    return p if p >= 1.0 else None


def _prod_scalar_spelling(arg: Expression) -> Optional[Expression]:
    """Value-preserving scalar spelling of a one-argument ``prod(arg)`` (#1582).

    The left ``*`` fold over ``arg``'s C-order elements, matching
    ``_nl_expr_compiler``'s lowering. An empty argument is the empty product
    ``1``. ``None`` (unknown shape, or too large to scalarize) keeps the call
    opaque; its interval enclosure is then the scalar ``_prod_interval``.
    """
    shape = static_shape(arg)
    if shape is None:
        return None
    if shape == ():
        return arg
    if int(np.prod(shape)) == 0:
        return Constant(1.0)
    elems = scalar_elements(arg)
    if elems is None:
        return None
    out: Expression = elems[0]
    for e in elems[1:]:
        out = BinaryOp("*", out, e)
    return out


def _norm_scalar_spelling(name: str, arg: Expression) -> Optional[Expression]:
    """Value-preserving scalar spelling of ``norm{p}(arg)``.

    Mirrors ``_nl_expr_compiler._lower_norm`` term for term, including what it
    refuses: a 0-d argument (``jnp.linalg.norm`` raises on it) and a 2-D one
    other than ``ord`` 1 / inf, and anything of more dimensions
    (``jnp.linalg.norm``'s spectral or undefined matrix norms are not folds over
    elements). Those return ``None`` and the caller keeps the call opaque.

    The 2-D ``ord=1`` / ``ord=inf`` cases are the largest absolute COLUMN / ROW
    sum, spelled out as ``max`` of ``sum`` of ``abs`` -- exactly what the tape
    evaluates, so they relax through the existing abs/max envelopes.
    """
    p = _norm_order(name)
    if p is None:
        return None
    shape = static_shape(arg)
    if shape is None or 0 in shape:
        return None
    if len(shape) == 2 and p in (1.0, math.inf):
        mat = scalar_elements(arg)
        if mat is None:
            return None
        rows, cols = shape
        cell: list[list[Expression]] = [
            [UnaryOp("abs", mat[i * cols + j]) for j in range(cols)] for i in range(rows)
        ]
        if p == 1.0:
            lines = [[cell[i][j] for i in range(rows)] for j in range(cols)]
        else:
            lines = cell
        sums: list[Expression] = [
            line[0] if len(line) == 1 else SumOverExpression(line) for line in lines
        ]
        return sums[0] if len(sums) == 1 else maximum(*sums)
    if len(shape) != 1:
        return None
    elems = scalar_elements(arg)
    if elems is None:
        return None
    absolutes: list[Expression] = [UnaryOp("abs", e) for e in elems]
    if p == math.inf:
        if len(absolutes) == 1:
            return absolutes[0]
        # ``dm.maximum``'s balanced binary fold: the tape's ``max`` is binary.
        return maximum(*absolutes)
    if p == 1.0:
        return SumOverExpression(absolutes)
    if p == 2.0:
        return FunctionCall("sqrt", SumOverExpression([e * e for e in elems]))
    powered: list[Expression] = [BinaryOp("**", a, Constant(float(p))) for a in absolutes]
    return BinaryOp("**", SumOverExpression(powered), Constant(1.0 / p))


@dataclasses.dataclass
class CanonicalDAG:
    """The canonical form of one model's objective + constraint bodies."""

    model: Model
    objective: Optional[CNode]
    #: One node per SCALAR constraint row, not per :class:`Constraint` object: an
    #: array-valued body (``A @ x == b`` on a 3-vector) contributes one node per
    #: flat element, matching the NLP evaluator's row convention (#981). Use
    #: :attr:`constraint_index` to get back to the owning ``Constraint``.
    constraints: tuple[CNode, ...]
    #: ``constraint_index[r]`` is the position in ``model._constraints`` of the
    #: ``Constraint`` that row ``r`` came from. Rows of one array-valued
    #: constraint are contiguous and in row-major (``np.ravel``) order.
    constraint_index: tuple[int, ...]
    #: The scalar body expression behind each row, so callers can recover the
    #: row's expression without re-scalarizing.
    constraint_exprs: tuple[Expression, ...]
    #: ``id(expr) -> (expr, CNode)``; every entry pins its key expression (#1283).
    _memo: dict[int, tuple[Expression, CNode]]
    _intern: dict[tuple, CNode]

    def cnode_of(self, expr: Expression) -> CNode:
        """Return the canonical node for ``expr`` (memoized within this build).

        Valid for the pinned trees this DAG was built from and any subexpression
        thereof. Content-addressed: two structurally equal expressions return the
        same interned ``CNode`` object.
        """
        cached = self._memo.get(id(expr))
        if cached is not None:
            return cached[1]
        # A node not seen during the original walk (e.g. a freshly distributed
        # tree): canonicalize it now against the same intern table so identical
        # structure still maps to the same CNode.
        canon = _Canonicalizer(self.model)
        canon._intern = self._intern
        canon._memo = self._memo
        # Seed the opaque counter past every ("opaque", k) token already interned.
        # A fresh _Canonicalizer resets its counter to 0, so an opaque node in the
        # re-canonicalized subtree would otherwise request key ("opaque", 0) — which
        # may already be interned wrapping a DIFFERENT original expression, and _mk
        # would return that stale node (wrong reconstruct, broken CSE identity).
        # Distinct opaque subtrees must get distinct tokens across cnode_of calls
        # too (#636 Finding 3 — latent until distribute_products calls cnode_of).
        opaque_tokens = [k[1] for k in self._intern if k[0] == "opaque"]
        canon._opaque_counter = itertools.count(max(opaque_tokens) + 1 if opaque_tokens else 0)
        return canon.canon(expr)

    @property
    def nodes(self) -> tuple[CNode, ...]:
        return tuple(self._intern.values())


def _walk_model(
    canon: "_Canonicalizer", model: Model
) -> tuple[Optional[CNode], list[CNode], list[int], list[Expression]]:
    """Canonicalize the objective and every scalar constraint row with ``canon``."""
    obj_node: Optional[CNode] = None
    if model._objective is not None:
        obj_node = canon.canon(model._objective.expression)

    con_nodes: list[CNode] = []
    con_index: list[int] = []
    con_exprs: list[Expression] = []
    for i, c in enumerate(model._constraints):
        rows = scalar_elements(c.body)
        if rows is None:
            rows = [c.body]  # not statically scalarizable — unchanged behaviour
        for body in rows:
            con_nodes.append(canon.canon(body))
            con_index.append(i)
            con_exprs.append(body)
    return obj_node, con_nodes, con_index, con_exprs


def canonicalize(model: Model, abort_deadline: Optional[float] = None) -> CanonicalDAG:
    """Hash-cons ``model``'s objective + constraint bodies into a canonical DAG.

    Pure and box-independent. Unsupported nodes become ``opaque`` CNodes wrapping
    the original subexpression (never raises to the caller).

    Array-valued constraint bodies are expanded element-wise first (#981), so the
    returned DAG carries one node per SCALAR row. Before this, a vectorized body
    such as ``(-k) * X[:, 1:] == 0`` reached the relaxation builder as a single
    array-valued node whose interval enclosure is an array — which crashed the
    build (``only 0-dimensional arrays can be converted to Python scalars``) and
    cost the model its entire relaxation, collapsing the dual bound to the trivial
    objective floor. An element that cannot be scalarized statically keeps the
    whole constraint unexpanded, exactly as before.

    ``abort_deadline`` (absolute ``time.perf_counter()``): past it, raise
    :class:`RelaxationBuildAborted` instead of finishing. On a dense quadratic this
    walk alone is ~12 s (QPLIB_3709, 165,300 products) and runs before any of the
    relaxation builder's own polls.
    """
    canon = _Canonicalizer(model, abort_deadline=abort_deadline)
    if canon._distribute_max:
        # #1944: distribution pays only where a pair lands on a product the model
        # already has, so the first walk leaves every product whole and records what
        # could be distributed. Only a model with such a pair is walked again (#2896).
        canon._distribute_candidates = []
    walked = _walk_model(canon, model)
    if canon._distribute_candidates:
        existing = frozenset(
            frozenset((node.children[0].key, node.children[1].key))
            for node in canon._intern.values()
            if node.kind == "prod"
            and len(node.children) == 2
            and node.payload[0] == (1.0, 1.0)
            and all(ch.kind == "var" for ch in node.children)
        )
        if any(not existing.isdisjoint(pairs) for pairs in canon._distribute_candidates):
            canon = _Canonicalizer(model, abort_deadline=abort_deadline)
            canon._existing_pairs = existing
            walked = _walk_model(canon, model)
    obj_node, con_nodes, con_index, con_exprs = walked

    return CanonicalDAG(
        model=model,
        objective=obj_node,
        constraints=tuple(con_nodes),
        constraint_index=tuple(con_index),
        constraint_exprs=tuple(con_exprs),
        _memo=canon._memo,
        _intern=canon._intern,
    )


# --------------------------------------------------------------------------- #
# Reconstruction (for the semantic-equivalence gate)
# --------------------------------------------------------------------------- #
def _flat_var_expr(model: Model) -> list[Expression]:
    """Map each flat variable index to a scalar Expression (Variable or index)."""
    out: list[Expression] = []
    for v in model._variables:
        if v.size == 1:
            out.append(v)
        else:
            for k in range(v.size):
                if len(v.shape) > 1:
                    index: Any = tuple(int(i) for i in np.unravel_index(k, v.shape))
                else:
                    index = k
                out.append(v[index])
    return out


# A canonical ``sum``/``prod`` node is n-ary, but ``Expression`` is binary, so
# reconstruct has to fold it. A left fold is ``n`` deep, and every consumer of the
# reconstructed tree (``evaluate_interval``, ``classify_expr``,
# ``compile_expression``) recurses a frame or two per level. A model whose own
# expressions are shallow can still canonicalize to a very wide node -- the
# product of ten shifted binomials distributes to a 1024-term sum -- and its left
# fold then overran CPython's recursion limit inside the relaxation build
# (#1544). Wide nodes are therefore folded as a balanced tree (``log2 n`` deep).
# Up to this width the legacy left fold is kept, so every node that already
# reconstructed keeps its exact operator tree and floating-point evaluation order
# (interval arithmetic is outward-rounded, so either order is sound).
_RECONSTRUCT_FOLD_WIDTH = 128


def _balanced_fold(
    items: list[Expression], op: Callable[[Expression, Expression], Expression]
) -> Expression:
    """Fold ``items`` with the binary ``op`` as a balanced tree, ``ceil(log2 n)``
    deep. Iterative (pairwise rounds), so it cannot itself recurse deeply."""
    level = list(items)
    while len(level) > 1:
        nxt = [op(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return level[0]


def reconstruct(node: CNode, model: Model, _flat: Optional[list[Expression]] = None) -> Expression:
    """Rebuild an :class:`Expression` from a canonical node.

    The round-trip ``reconstruct(canonicalize(...))`` must be value-equivalent to
    the original everywhere it is defined (the property test). ``opaque`` nodes
    reconstruct to their stored original subexpression verbatim.
    """
    flat = _flat if _flat is not None else _flat_var_expr(model)

    def rec(n: CNode) -> Expression:
        if n.kind == "var":
            expr: Expression = flat[n.payload]
            return expr
        if n.kind == "const":
            return Constant(n.payload)
        if n.kind == "opaque":
            orig: Expression = n.payload  # the original Expression
            return orig
        if n.kind == "call":
            return FunctionCall(n.payload, rec(n.children[0]))
        if n.kind == "callN":
            return FunctionCall(n.payload, *[rec(c) for c in n.children])
        if n.kind == "pow":
            powed: Expression = rec(n.children[0]) ** n.payload
            return powed
        if n.kind == "sum":
            coeffs, const = n.payload
            terms = [
                rec(child) if coef == 1.0 else Constant(coef) * rec(child)
                for coef, child in zip(coeffs, n.children)
            ]
            if len(terms) > _RECONSTRUCT_FOLD_WIDTH:
                wide_sum: Expression = Constant(const) + _balanced_fold(terms, operator.add)
                return wide_sum
            sum_acc: Expression = Constant(const)
            for term in terms:
                sum_acc = sum_acc + term
            return sum_acc
        if n.kind == "prod":
            (exps,) = n.payload
            factors = [
                rec(child) if exp == 1.0 else rec(child) ** exp
                for exp, child in zip(exps, n.children)
            ]
            assert factors
            if len(factors) > _RECONSTRUCT_FOLD_WIDTH:
                return _balanced_fold(factors, operator.mul)
            prod_acc = factors[0]
            for factor in factors[1:]:
                prod_acc = prod_acc * factor
            return prod_acc
        raise ValueError(f"cannot reconstruct CNode kind {n.kind!r}")

    return rec(node)


# --------------------------------------------------------------------------- #
# Atomizer — partition the canonical DAG into maximal nonlinear atoms
# --------------------------------------------------------------------------- #
# Each maximal nonlinear canonical node is one *atom* with one coarse kind. The
# kind fixes the owner family for the structurally-keyed side (product/ratio/
# multivar) directly; single-variable atoms carry kind "univariate" and their
# *envelope* owner is chosen per node box by the dominance dispatcher (rule 1..4
# of the plan §2.4) — a bare ``x**p`` univariate atom routes to the same
# monomial-secant kernel as today, ``sin(x)**2`` over a small integer domain to
# the exact table, a non-convex single-variable composite to the 1-D hull. The
# dominance dispatch (which needs the node box + curvature/finite-domain
# predicates + the concrete envelope builders) is threaded in with the R1.2
# wiring; atomization here is box-independent and pure.

_ATOM_OPAQUE = "opaque"
_ATOM_UNIVARIATE = "univariate"
# multivariable product of positive powers (bilinear / multilinear / monomial):
_ATOM_PRODUCT = "product"
_ATOM_RATIO = "ratio"  # multivariable product with a negative exponent (division)
_ATOM_MULTIVAR = "multivar"  # multivariable call/pow/centropy (curvature-certified owner)


def _support_map(nodes) -> dict[int, frozenset[int]]:
    """Memoized variable-support (set of flat var indices) per CNode, by id."""
    memo: dict[int, frozenset[int]] = {}

    def supp(n: CNode) -> frozenset[int]:
        cached = memo.get(id(n))
        if cached is not None:
            return cached
        if n.kind == "var":
            s = frozenset({n.payload})
        elif n.kind in ("const", "opaque"):
            s = frozenset()
        else:
            acc: set[int] = set()
            for c in n.children:
                acc |= supp(c)
            s = frozenset(acc)
        memo[id(n)] = s
        return s

    for node in nodes:
        supp(node)
    return memo


def var_support(node: CNode) -> frozenset[int]:
    """Flat variable indices referenced by ``node`` (opaque contributes none)."""
    return _support_map([node])[id(node)]


def is_affine(node: CNode) -> bool:
    """True if ``node`` is an affine combination of variables (no nonlinear atom).

    ``var``/``const`` are affine; a ``sum`` is affine iff every child is affine;
    everything else (prod/pow/call/callN/opaque) is a nonlinear atom.
    """
    if node.kind in ("var", "const"):
        return True
    if node.kind == "sum":
        return all(is_affine(c) for c in node.children)
    return False


@dataclasses.dataclass(frozen=True)
class Atom:
    """One maximal nonlinear canonical node and its coarse owner kind."""

    node: CNode
    kind: str
    support: frozenset[int]

    @property
    def is_univariate(self) -> bool:
        return self.kind == _ATOM_UNIVARIATE


@dataclasses.dataclass
class AtomPartition:
    """The set of maximal nonlinear atoms of a canonical DAG (one owner each)."""

    atoms: tuple[Atom, ...]

    def by_kind(self, kind: str) -> tuple[Atom, ...]:
        return tuple(a for a in self.atoms if a.kind == kind)

    @property
    def kinds(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for a in self.atoms:
            out[a.kind] = out.get(a.kind, 0) + 1
        return out


def _classify_atom(node: CNode, support: frozenset[int]) -> str:
    if node.is_opaque:
        return _ATOM_OPAQUE
    if len(support) <= 1:
        # A single-variable nonlinear node (monomial, power, univariate call, or a
        # single-variable additive/multiplicative composite). Owner chosen by the
        # dominance dispatcher per node box.
        return _ATOM_UNIVARIATE
    if node.kind == "prod":
        (exps,) = node.payload
        if any(e < 0 for e in exps):
            return _ATOM_RATIO
        return _ATOM_PRODUCT
    # multivariable pow / call / callN (centropy, norm, ...) -> curvature-certified
    # multivar owner (or opaque fallback if uncertifiable, decided at dispatch).
    return _ATOM_MULTIVAR


def atomize(dag: CanonicalDAG) -> AtomPartition:
    """Partition ``dag``'s objective + constraint bodies into maximal atoms.

    Walks each root; affine combinations contribute no atom (they stay linear
    rows). A ``sum`` that is itself nonlinear but single-variable is ONE
    univariate atom (e.g. nvs09's ``(ln(x-2))**2 + (ln(10-x))**2``); a
    multivariable ``sum`` is split into the atoms of its nonlinear children.
    Every non-``sum`` nonlinear node is an atom of its classified kind. Atoms are
    deduplicated by CNode identity (CSE: one atom per shared subexpression).
    """
    roots: list[CNode] = []
    if dag.objective is not None:
        roots.append(dag.objective)
    roots.extend(dag.constraints)

    supp = _support_map(roots)
    seen: set[int] = set()
    atoms: list[Atom] = []

    _opaque_memo: dict[int, bool] = {}

    def has_opaque(n: CNode) -> bool:
        cached = _opaque_memo.get(id(n))
        if cached is not None:
            return cached
        r = n.is_opaque or any(has_opaque(c) for c in n.children)
        _opaque_memo[id(n)] = r
        return r

    def visit(n: CNode) -> None:
        if is_affine(n):
            return
        s = supp[id(n)]
        # A sum is one univariate atom ONLY when it is genuinely single-variable
        # AND contains no opaque descendant (an opaque node has empty variable
        # support, so it would otherwise hide inside a single-var sum). Otherwise
        # descend so each nonlinear/opaque child becomes its own atom and the
        # affine part stays linear.
        if n.kind == "sum" and (len(s) > 1 or has_opaque(n)):
            for c in n.children:
                visit(c)
            return
        # A non-opaque node with zero variable support is constant-valued (e.g.
        # a ``sin(2.0)`` that did not constant-fold, or a call on parameters). It
        # has no variable to build a 1-D envelope over, so it is NOT a univariate
        # atom; the evaluator/linear path handles the constant. Opaque nodes also
        # have empty support but must still surface as their own fallback atom —
        # hence the ``not is_opaque`` (the #636 Finding-2 zero-variable trap).
        if not s and not n.is_opaque:
            return
        # Otherwise this node is a maximal nonlinear atom.
        if id(n) in seen:
            return
        seen.add(id(n))
        atoms.append(Atom(node=n, kind=_classify_atom(n, s), support=s))

    for r in roots:
        visit(r)

    # Deterministic order for reproducible plans/tests.
    atoms.sort(key=lambda a: _sort_key(a.node))
    return AtomPartition(atoms=tuple(atoms))
