"""Integer-factor bilinear reformulation: relax ``x_i * x_j`` *exactly* when a
factor is an integer variable.

A single continuous McCormick envelope of a bilinear term ``x_i * x_j`` over a
wide box is loose — its integer optimum can sit strictly below the true optimum
(e.g. the ``ex126x`` trim-loss family: discopt's relaxation caps at 19.1 while
the true optimum is 19.6). When one factor is an *integer* variable
``x_i in [lo, hi]`` it can be binary-expanded,

    x_i = lo + sum_k 2^k e_k        (e_k binary,  k = 0 .. ceil(log2(hi-lo+1))-1)

so the product becomes

    x_i * x_j = lo * x_j + sum_k 2^k (e_k * x_j),

and each ``binary x variable`` product ``e_k * x_j`` is lifted to an auxiliary
``v_k`` with its **exact big-M linearization** (``v_k <= U*e_k``,
``v_k <= x_j``, ``v_k >= x_j - U*(1-e_k)``, ``v_k >= 0``). The result is a purely
**linear** model — every bilinear term is gone, so the bilinear MINLP becomes an
equivalent pure MILP that discopt's MILP branch-and-bound solves directly. The
big-M is exact at ``e_k in {0,1}`` (no McCormick gap), so the MILP optimum equals
the true MINLP optimum.

The rewrite is value-preserving: ``x_i = lo + sum 2^k e_k`` reproduces every
integer value of ``x_i`` over ``[lo, hi]`` (combinations exceeding ``hi`` are
ruled out by ``x_i``'s own upper bound), and the product expansion is an
algebraic identity. Only the *relaxation* changes (loose -> exact). The pass is a
no-op when no integer-factor bilinear term exists, so it never regresses a model.

Note: this triggers on *declared* integer factors. Models whose factors are
implied-integer (declared continuous but forced integer by the constraints, as
in ``ex1263``) need the implied-integer detection pass to mark them integer
first; this module is that detector's downstream consumer.
"""

from __future__ import annotations

import math
from typing import Callable, Iterator, Optional

import numpy as np

from discopt._flat_index import flat_index_in_shape
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Expression,
    IndexExpression,
    Model,
    Variable,
    VarType,
    carry_builder_objective,
    carry_validation_guards,
    rewritten_objective,
)
from discopt.mpec import carry_complementarities
from discopt.solver_tuning import _env_flag

from .factorable_reform import _collect_mul_factors
from .term_classifier import (
    _compute_var_offset,
    distribute_products,
    model_distribution_exceeds_budget,
)

# Skip an integer factor whose range needs more than this many bits — the
# expansion adds one binary and one aux product per bit, so a huge range would
# blow up the model for no practical gain (and such a variable is better left to
# spatial branching). 12 bits covers ranges up to 4095.
_MAX_BITS = 12
# Beyond this magnitude a big-M coefficient is numerically meaningless (matches the
# solver's large-bound warning threshold); products with such a factor are not
# big-M-linearizable and the reformulation aborts (issue #286).
_BIGM_BOUND_CAP = 1e15


def _indexed_refs_enabled() -> bool:
    """``DISCOPT_INTEGER_PRODUCT_INDEXED`` (issue #1934; **default ON** since
    2026-10-25, ``=0`` restores the legacy blindness): recognise entries of array
    variables (``x[0] * x[1]``, ``w[0, 1] ** 2``) as integer product factors.

    Until #1934 :func:`_scalar_var_ref` read the indexed variable from
    ``IndexExpression.variable`` / ``.var``, neither of which exists (the node
    stores it in ``.base``), so every indexed reference resolved to ``None`` and
    this whole pass -- bilinear, square and #707 multilinear -- never fired on a
    model written with array variables. Recognising them is value-preserving (the
    same algebraic identity as for a scalar variable) but **bound-changing**: such
    models are now rewritten, and a fully linearized one is re-routed from the
    spatial McCormick path to the MILP engine.

    Why it is the default: least surprise. Without it the solver treats a model
    differently depending only on whether it was spelled with an array or with
    scalars. With it, an array model takes exactly its scalar twin's path, which
    is measured, not assumed (performance-plan §84): over 23 twin pairs under the
    default solve, the witness, the lifted model (rows, flat bounds), the
    certification, the certified objective, the final route and the #1940 race's
    sequence of arms all match, and so do node counts wherever the outcome is
    clock-free (178 checks, 0 failures).

    Graduation panel (``scripts/panel_1934_indexed_integer_products.py --dense``,
    30 s, ABBA, on top of the #1940 race and ``DISCOPT_NATIVE_KERNEL_VECTOR_VARS``):
    cert-clean -- 590 checks, 0 failures, 41/41 certified in both arms. Faster on
    the 33 small generated array models (37.3 s -> 2.2 s; SGM(1 s) 0.652 ->
    0.066) and over all 41 by SGM (0.823 -> 0.557). **Slower on the 8 dense integer
    array QPs** (20.4 s -> 66.7 s; SGM 1.73 -> 6.42), so total wall rises 57.6 s
    -> 68.9 s. That loss is the #1940 race's 5 s lift slice, which the same models
    written with scalar variables already pay by default; keeping this flag off
    would hide it for one spelling, not fix it. The fix belongs in the race, where
    it would serve both spellings. Owner decision, 2026-10-25.

    History: first kept OFF (2026-10-24) when the lift was adopted whenever
    possible and the dense QPs lost 7x with a lost certificate at n=20; and a
    rule "decline the lift when no constraint carries an integer product" was
    falsified then by ``test_nonlinear_to_pwl`` (1.5 s -> 32 s on scalars). Both
    are superseded by the #1940 race."""
    return _env_flag("DISCOPT_INTEGER_PRODUCT_INDEXED", default=True)


def _share_products() -> bool:
    """``DISCOPT_INTEGER_PRODUCT_SHARED`` (#2895, default ON; ``=0`` restores one
    auxiliary column per occurrence): the bilinear lift gives each distinct ``e * x``
    one column. See :meth:`_Expander.bigm_product`.

    Exact: every copy equals the same product at every integral point, so merging them
    removes no feasible point; it only ties the LP. The multilinear path always shared.
    The bilinear one did not, to keep its blowup guard's count unchanged (#707); that
    guard now counts occurrences. Panel: ``performance-plan.md`` section 233."""
    return _env_flag("DISCOPT_INTEGER_PRODUCT_SHARED", default=True)


def _scalar_var_ref(expr: Expression) -> Optional[tuple[Variable, int]]:
    """Return ``(variable, flat_element)`` if *expr* is a scalar variable
    reference (a scalar ``Variable`` or an ``IndexExpression`` selecting one
    scalar element), else ``None``.

    ``flat_element`` is the C-order position within the variable, the element
    :func:`_int_factor_range` reads (``np.asarray(var.lb).flat[elem]``) and the
    one :class:`_Expander` keys its expansion cache on, so ``x[1, 0]`` and
    ``x[-1, 0]`` of a shape-(2, 2) ``x`` share one expansion. Indexed references
    resolve only under :func:`_indexed_refs_enabled`."""
    if isinstance(expr, Variable):
        if expr.size == 1:
            return expr, 0
        return None
    if isinstance(expr, IndexExpression):
        if not _indexed_refs_enabled():
            return None
        var = expr.base
        if not isinstance(var, Variable):
            return None
        shape = tuple(var.shape or ())
        if not shape:
            return None
        # A slice, partial, fancy, bool or out-of-range index is not one scalar
        # element: ``None``, never a guessed slot (#941).
        elem = flat_index_in_shape(expr.index, shape)
        if elem is None:
            return None
        return var, elem
    return None


def _elem_ref(var: Variable, elem: int) -> Expression:
    """The scalar expression naming ``var``'s flat element *elem* -- the inverse
    of :func:`_scalar_var_ref`. A multi-dimensional variable needs the full index
    tuple: ``IndexExpression(w, 3)`` on a shape-(2, 2) ``w`` is a row, not
    ``w[1, 1]``."""
    if var.size == 1:
        return var
    shape = tuple(var.shape)
    if len(shape) == 1:
        return IndexExpression(var, elem)
    return IndexExpression(var, tuple(int(i) for i in np.unravel_index(elem, shape)))


def _int_factor_range(
    var: Variable, elem: int, implied: "frozenset[tuple[int, int]]" = frozenset()
) -> Optional[tuple[int, int]]:
    """Return integer ``(lo, hi)`` if ``var[elem]`` is integer-valued (declared
    ``INTEGER``, or *implied-integer* per the ``implied`` set) with finite bounds
    spanning a range expressible in ``_MAX_BITS`` bits, else ``None``. Binary
    variables are already exact under McCormick, so they are excluded."""
    if var.var_type != VarType.INTEGER and (var._index, elem) not in implied:
        return None
    lo = float(np.asarray(var.lb).flat[elem])
    hi = float(np.asarray(var.ub).flat[elem])
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi < lo:
        return None
    lo_i, hi_i = int(math.floor(lo)), int(math.ceil(hi))
    span = hi_i - lo_i
    if span <= 0 or span > (1 << _MAX_BITS) - 1:
        return None
    return lo_i, hi_i


def _is_free_binary(var: Variable, elem: int) -> bool:
    """Whether ``var[elem]`` is a declared binary that no bound fixes."""
    return (
        var.var_type == VarType.BINARY
        and float(np.asarray(var.lb).flat[elem]) <= 0.0
        and float(np.asarray(var.ub).flat[elem]) >= 1.0
    )


class IntegerProductNotApplicable(ValueError):
    """The documented reasons this pass abstains mid-rewrite (#1497).

    Raised only for (a) a big-M factor whose bound is unbounded or beyond
    ``_BIGM_BOUND_CAP`` (issue #286) and (b) the integer-multilinear monomial
    estimate exceeding its cap (#707/#732). :func:`expand_integer_products`
    catches exactly this and returns the input model; every other exception is
    a defect and propagates. A ``ValueError`` subclass so a caller that caught
    the old bare ``ValueError`` still does.
    """


class _Expander:
    """Creates and caches the binary expansion of integer factor variables and
    accumulates the linking ``x_i == lo + sum 2^k e_k`` constraints."""

    def __init__(
        self,
        model: Model,
        implied=frozenset(),
        participation=None,
        multilinear=False,
        deadline: Optional[Callable[[], bool]] = None,
    ):
        self.model = model
        self._deadline = deadline
        self._visited = 0
        self._column_cap = max(1000, 6 * len(model._variables))
        self.implied = implied
        # When True, also exact-linearize integer-multilinear products (>=3 factors,
        # <=1 continuous) — issue #707. Left off for the pure-bilinear entry points.
        self.multilinear = multilinear
        # (var._index, elem) -> number of bilinear products the factor appears in;
        # the more-shared factor is expanded so its bits are reused (fewer vars).
        self.participation = participation or {}
        self.aux_constraints: list[Constraint] = []
        # (var._index, elem) -> (lo, [(coef, e_k Variable), ...])
        self._cache: dict[tuple[int, int], tuple[int, list[tuple[int, Variable]]]] = {}
        self._counter = 0
        # Warm-start reconstruction spec: one entry per auxiliary column, in the
        # exact order the columns are appended to ``model._variables`` (so the aux
        # block is a suffix of the reformed flat layout and each entry's index ==
        # its append position). Every aux is *exactly determined* by the original
        # variables, so a warm start over the originals extends to the reformed
        # vector by evaluating this spec in order (see ``extend_initial_point``).
        #   ("bit", (var._index, elem), k, lo, nbits): bit k of round(x - lo).
        #   ("prod", (e._index, 0), (other._index, other_elem)): v = e * other.
        self.aux_spec: list[tuple] = []
        # Cleared if an aux column cannot be described (defensive): then the whole
        # spec is discarded and no warm start is mapped rather than one misaligned.
        self.spec_ok = True
        # Caches for the multilinear path (issue #707) so a binary monomial shared
        # across several product terms is lifted once: key -> aux Variable.
        #   _and_cache: tuple(sorted bit _index) -> binary AND aux
        #   _bigm_cache: (e._index, other._index, other_elem) -> big-M product aux
        self._and_cache: dict[tuple, Variable] = {}
        self._bigm_cache: dict[tuple, Variable] = {}
        # Bilinear-path products answered from ``_bigm_cache`` (#2895). The blowup guard
        # counts them, so sharing columns does not change which lifts it accepts.
        self.n_shared = 0
        # Early monomial-blowup guard (#707/#732 blocker a). A multilinear product
        # distributes into ``prod_i (1 + nbits_i)`` binary monomials, each >=2-bit
        # one minting an AND aux + big-M columns. On wide-multiplicity products this
        # explodes the *build* long before the post-build column guard in
        # ``expand_integer_products`` can reject it — nvs09 (10 factors x [3,9] ->
        # 4^10 ~ 1.4M monomials) hangs the reformulation for minutes. We accumulate a
        # cheap per-term estimate (from the factor ranges alone, no columns minted)
        # and abort the whole pass once it exceeds ``_ml_monomial_cap``. Any reform
        # that trips this would be rejected by the post-build/adoption guards anyway
        # (the multilinear aux columns alone, <= the estimate, already blow the
        # ``max(1000, 6*n_orig)`` cap), so the abort yields exactly the flag-OFF model
        # — bound-neutral by construction. The floor sits ~46x above the largest
        # observed legitimate reform (ex1252 cum-est 108) and ~280x below the nvs09
        # blowup, so it never fires on an adoptable reform.
        self._ml_est_columns = 0
        self._ml_monomial_cap = max(5000, 12 * len(model._variables))
        # Configuration metadata for the disjunctive config bound (#732 Stage 2).
        # Collected on the multilinear path only: the flat indices of the
        # integer factors of every exact-linearized product, split into
        # *indicator-like* factors (range {0,1} — the configuration selectors)
        # and *count-like* factors (range span >= 2 — e.g. pump counts). Pure
        # metadata: never enters a bound or feasibility test here; the
        # disjunctive pass uses it to enumerate/peel configuration boxes.
        self.config_indicator_flats: set[int] = set()
        self.config_count_flats: set[int] = set()
        # Coupling-RLT (issue #721, default-OFF ``DISCOPT_MULTILINEAR_COUPLING_RLT``).
        # For a continuous-times-AND product ``v = z*c`` with ``z = AND(bits)`` and a
        # non-negative continuous factor ``c``, the plain big-M envelope of ``v``
        # decouples in the LP: with the bits/``z`` fractional the objective's ``c*z``
        # cost can relax to 0 regardless of ``c`` (ex1252 loosest node: the reformed
        # ``x15*(x0*x3*x18)`` term relaxes to 0 though the cubic rows force
        # ``x15 >= 12.44``, pinning the bound at the objective constant 12658). The
        # RLT rows ``v <= b*c`` and ``v >= sum_b (b*c) - (n-1)*c`` (products of the
        # exact AND hull ``z <= b`` / ``z >= sum b - (n-1)`` with ``c >= 0``) tie ``v``
        # back to ``c``, lifting the bound sound-ly (entry experiment: 12658 ->
        # ~57435 at that node). See docs/dev/performance-plan.md §6.
        self.coupling_rlt = _env_flag("DISCOPT_MULTILINEAR_COUPLING_RLT", default=False)

    def over_cap(self) -> bool:
        return len(self.model._variables) + self.n_shared > self._column_cap

    def tick(self) -> None:
        """Count one node of the rewrite: stop it once the blowup guard is sure to discard
        the result (the columns only grow), and look at the clock now and then."""
        if self.over_cap():
            raise _Abandoned
        self._visited += 1
        if self._visited % _WALK_STRIDE == 0:
            _check(self._deadline)

    def expansion(self, var: Variable, elem: int, lo: int, hi: int):
        key = (var._index, elem)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        nbits = max(1, math.ceil(math.log2(hi - lo + 1)))
        bits: list[tuple[int, Variable]] = []
        ref = _elem_ref(var, elem)
        # x_i - lo - sum 2^k e_k == 0
        link = ref if lo == 0 else BinaryOp("-", ref, Constant(float(lo)))
        for k in range(nbits):
            e_name = self.model._fresh_name(f"_ipx_e{self._counter}")
            e = Variable(e_name, VarType.BINARY, (), 0.0, 1.0, self.model)
            self._counter += 1
            self.model._register_generated_variable(e)  # #1799
            # e_k is bit k of round(x_i - lo): the link row pins sum 2^k e_k to
            # x_i - lo exactly, and the binary digits of a value in [0, 2^nbits-1]
            # are unique.
            self.aux_spec.append(("bit", (var._index, elem), k, lo, nbits))
            bits.append((1 << k, e))
            term = e if k == 0 else BinaryOp("*", Constant(float(1 << k)), e)
            link = BinaryOp("-", link, term)
        self.aux_constraints.append(Constraint(link, "==", 0.0))
        self._cache[key] = (lo, bits)
        return lo, bits

    def bigm_product(self, e: Variable, other: Expression, lo_o: float, hi_o: float) -> Variable:
        """Return an aux ``v == e * other`` (``e`` binary, ``other in [lo_o, hi_o]``)
        via the **exact** big-M linearization

            v <= hi_o * e,   v >= lo_o * e,
            v <= other - lo_o*(1-e),   v >= other - hi_o*(1-e).

        At ``e in {0,1}`` these force ``v = 0`` (e=0) or ``v = other`` (e=1), so the
        product is reproduced exactly — no McCormick gap, and no bilinear term
        remains in the model."""
        # The big-M coefficients ARE the other factor's bounds; an infinite (or
        # astronomically large) bound makes the rows ``v <= hi_o*e`` /
        # ``v >= other - hi_o*(1-e)`` vacuous, so the aux ``v`` (hence the product) is
        # left unbounded and the reformulated "MILP" is spuriously unbounded though
        # the original problem is bounded (carton7, issue #286). Abort the whole
        # pass; the caller's guard returns the original model and the solver keeps
        # the (bound-aware) spatial path. ``_BIGM_BOUND_CAP`` matches discopt's
        # large-bound warning threshold — beyond it the big-M is numerically
        # meaningless, not just at true infinity.
        if not (abs(lo_o) <= _BIGM_BOUND_CAP and abs(hi_o) <= _BIGM_BOUND_CAP):
            raise IntegerProductNotApplicable(
                "cannot big-M-linearize a product with an unbounded factor"
            )
        # Reuse an identical ``e * other`` product if one was already lifted, keyed on
        # the scalar refs. Two columns for one product agree at every integral point but
        # not in the LP: it takes the objective's copy low and a constraint's copy high.
        # Until #2895 the bilinear path minted one per occurrence (``lop97icx``: 420
        # columns for 68 distinct products, LP value 2547 against 3848 for one each).
        _oref = _scalar_var_ref(other) if (self.multilinear or _share_products()) else None
        _ckey = (e._index, _oref[0]._index, _oref[1]) if _oref is not None else None
        if _ckey is not None and _ckey in self._bigm_cache:
            if not self.multilinear:
                self.n_shared += 1
            return self._bigm_cache[_ckey]
        v = Variable(
            self.model._fresh_name(f"_ipx_v{self._counter}"),
            VarType.CONTINUOUS,
            (),
            min(0.0, lo_o),
            max(0.0, hi_o),
            self.model,
        )
        self._counter += 1
        self.model._register_generated_variable(v)
        # v == e * other, both scalar variable references (``other`` is either an
        # original factor or, in the square expansion, another expansion bit — in
        # every case already appended before this product), so v reconstructs as
        # value(e) * value(other) at any point. Record it for warm-start mapping.
        oref = _scalar_var_ref(other)
        if oref is None:  # pragma: no cover - defensive; other is always a scalar ref
            self.spec_ok = False
        else:
            self.aux_spec.append(("prod", (e._index, 0), (oref[0]._index, oref[1])))
        ac = self.aux_constraints
        # discopt's LP extractor folds the RHS into the body (``body sense 0``);
        # every row below is therefore normalized to rhs == 0 with the constant
        # carried inside the body (a nonzero ``Constraint`` rhs is silently
        # dropped by ``extract_lp_data`` — see _extract_constraints_algebraic).
        # v - hi_o*e <= 0
        ac.append(Constraint(BinaryOp("-", v, BinaryOp("*", Constant(hi_o), e)), "<=", 0.0))
        # v - lo_o*e >= 0
        ac.append(Constraint(BinaryOp("-", v, BinaryOp("*", Constant(lo_o), e)), ">=", 0.0))
        # v - other - lo_o*e + lo_o <= 0   (i.e. v <= other - lo_o*(1-e))
        body_u = BinaryOp("-", BinaryOp("-", v, other), BinaryOp("*", Constant(lo_o), e))
        ac.append(Constraint(BinaryOp("+", body_u, Constant(lo_o)), "<=", 0.0))
        # v - other - hi_o*e + hi_o >= 0   (i.e. v >= other - hi_o*(1-e))
        body_l = BinaryOp("-", BinaryOp("-", v, other), BinaryOp("*", Constant(hi_o), e))
        ac.append(Constraint(BinaryOp("+", body_l, Constant(hi_o)), ">=", 0.0))
        if _ckey is not None:
            self._bigm_cache[_ckey] = v
        return v

    def and_product(self, bits: "list[Variable]") -> Variable:
        """Return a **binary** aux ``z = prod_i e_i`` for a set of binary variables
        ``e_i`` via the exact multilinear-AND hull

            z <= e_i  (each i),   z >= sum_i e_i - (n-1),   z in {0,1}.

        At ``e_i in {0,1}`` these force ``z = 1`` iff every ``e_i = 1`` — the exact
        (integral) convex hull of the binary product, tighter than a term-wise
        McCormick envelope. Shared monomials are lifted once (``_and_cache``)."""
        key = tuple(sorted(b._index for b in bits))
        cached = self._and_cache.get(key)
        if cached is not None:
            return cached
        n = len(bits)
        z_name = self.model._fresh_name(f"_ipx_z{self._counter}")
        z = Variable(z_name, VarType.BINARY, (), 0.0, 1.0, self.model)
        self._counter += 1
        self.model._register_generated_variable(z)
        # z is exactly the product of its binary inputs, so it reconstructs from a
        # point over the originals once its inputs are reconstructed. Record the
        # AND spec (evaluated after every input bit, which are appended earlier).
        self.aux_spec.append(("and", (z._index, 0), [(b._index, 0) for b in bits]))
        ac = self.aux_constraints
        # z - e_i <= 0  (each factor upper-bounds the product)
        for b in bits:
            ac.append(Constraint(BinaryOp("-", z, b), "<=", 0.0))
        # z - sum_i e_i + (n-1) >= 0  (bits is non-empty: n >= 2 at every call site)
        s: Expression = bits[0]
        for b in bits[1:]:
            s = BinaryOp("+", s, b)
        body = BinaryOp("+", BinaryOp("-", z, s), Constant(float(n - 1)))
        ac.append(Constraint(body, ">=", 0.0))
        self._and_cache[key] = z
        return z

    def add_coupling_rlt(
        self, v: Variable, bits: "list[Variable]", other: Expression, lo_o: float, hi_o: float
    ) -> None:
        """Add RLT rows tying ``v = AND(bits) * other`` to the per-bit products.

        Let ``z = AND(bits)`` (so ``v == z*other``). The exact AND hull gives
        ``z <= b`` for each bit ``b`` and ``z >= sum_b b - (n-1)``. Multiplying each
        by a **non-negative** ``other`` (``lo_o >= 0``) yields the valid RLT rows

            v <= b*other            (each bit b)
            v >= sum_b (b*other) - (n-1)*other

        where each ``b*other`` is the exact big-M product (reused from the cache when
        already lifted). These hold at every integral point, so they never cut a
        feasible solution, and they tighten the LP envelope of ``v`` toward ``z*other``
        — closing the objective-coupling leak (issue #721). No-op unless the flag is
        on, ``other`` is sign-definite non-negative, and the AND is genuinely
        multi-bit (a single-bit ``z`` already *is* its big-M product, exactly)."""
        if not self.coupling_rlt or lo_o < 0.0 or len(bits) < 2:
            return
        ws = [self.bigm_product(b, other, lo_o, hi_o) for b in bits]
        ac = self.aux_constraints
        # v - b*other <= 0   (v <= b*other), for each bit
        for w in ws:
            ac.append(Constraint(BinaryOp("-", v, w), "<=", 0.0))
        # v - sum_b (b*other) + (n-1)*other >= 0   (v >= sum_b (b*other) - (n-1)*other)
        s: Expression = ws[0]
        for w in ws[1:]:
            s = BinaryOp("+", s, w)
        body = BinaryOp(
            "+", BinaryOp("-", v, s), BinaryOp("*", Constant(float(len(bits) - 1)), other)
        )
        ac.append(Constraint(body, ">=", 0.0))

    def add_bitlink_rlt(
        self,
        ref: Expression,
        lo: int,
        bits: "list[tuple[int, Variable]]",
        other: Expression,
        lo_o: float,
        hi_o: float,
    ) -> None:
        """RLT of the bit-linking equality ``x_i = lo + sum_k 2^k e_k`` times ``other``.

        Multiplying that exact identity by the continuous factor ``other`` gives the
        valid (exact) linear relation

            x_i*other == lo*other + sum_k 2^k (e_k*other)

        where each ``e_k*other`` is the exact big-M product and ``x_i*other`` is left
        as a bilinear term the McCormick relaxer envelopes. This is what actually
        closes the coupling leak: at any node where ``x_i`` is fixed, ``x_i*other``
        is McCormick-exact, so the per-bit products ``e_k*other`` are pinned (the
        bit-linking row alone leaves the ``e_k`` fractional in the LP, which is why
        the AND-hull RLT above is not enough on its own). Requires ``other >= 0``
        (``lo_o >= 0``) so the objective coupling — the only current caller — is
        sign-definite; a sign-mixed factor is skipped (left to plain McCormick)."""
        if not self.coupling_rlt or lo_o < 0.0:
            return
        acc: Expression = BinaryOp("*", ref, other)
        if lo != 0:
            acc = BinaryOp("-", acc, BinaryOp("*", Constant(float(lo)), other))
        for ck, ek in bits:
            w = self.bigm_product(ek, other, lo_o, hi_o)
            term = w if ck == 1 else BinaryOp("*", Constant(float(ck)), w)
            acc = BinaryOp("-", acc, term)
        self.aux_constraints.append(Constraint(acc, "==", 0.0))


def _expand_product(
    lo: int, bits, other: Expression, lo_o: float, hi_o: float, exp: "_Expander"
) -> Expression:
    """Build ``lo*other + sum_k 2^k v_k`` with ``v_k == e_k*other`` big-M-lifted —
    a purely *linear* expression (no bilinear term survives)."""
    out: Optional[Expression] = None
    if lo != 0:
        out = BinaryOp("*", Constant(float(lo)), other)
    for coef, e in bits:
        v = exp.bigm_product(e, other, lo_o, hi_o)
        term = v if coef == 1 else BinaryOp("*", Constant(float(coef)), v)
        out = term if out is None else BinaryOp("+", out, term)
    return out if out is not None else Constant(0.0)


def _expand_square(lo: int, bits, exp: "_Expander") -> Expression:
    """Build the exact linear form of ``x^2`` for ``x = lo + sum_k c_k e_k`` (``e_k``
    binary, ``c_k = 2^k``):

        x^2 = lo^2 + sum_k (2*lo*c_k + c_k^2) e_k + 2 sum_{k<j} c_k c_j (e_k e_j)

    using ``e_k^2 = e_k`` (binary) and lifting each binary-AND ``e_k e_j`` via the
    exact big-M product. Purely linear — no monomial term survives."""
    out: Optional[Expression] = None
    if lo != 0:
        out = Constant(float(lo * lo))
    for ck, ek in bits:
        coef = 2.0 * lo * ck + ck * ck
        term = BinaryOp("*", Constant(coef), ek)
        out = term if out is None else BinaryOp("+", out, term)
    for a in range(len(bits)):
        ca, ea = bits[a]
        for b in range(a + 1, len(bits)):
            cb, eb = bits[b]
            w = exp.bigm_product(ea, eb, 0.0, 1.0)  # binary AND e_a*e_b, exact
            term = BinaryOp("*", Constant(2.0 * ca * cb), w)
            out = term if out is None else BinaryOp("+", out, term)
    return out if out is not None else Constant(0.0)


def _try_expand_square(node: BinaryOp, exp: "_Expander") -> Optional[Expression]:
    """If *node* is ``x**2`` with ``x`` an integer scalar variable, return its exact
    binary-expansion linearization, else ``None``. (Higher powers are left to the
    monomial relaxation; only the square is handled exactly here.)"""
    if not (
        isinstance(node.right, Constant)
        and np.ndim(node.right.value) == 0
        and abs(float(node.right.value) - 2.0) < 1e-12
    ):
        return None
    ref = _scalar_var_ref(node.left)
    if ref is None:
        return None
    rng = _int_factor_range(ref[0], ref[1], exp.implied)
    if rng is None:
        return None
    lo, bits = exp.expansion(ref[0], ref[1], rng[0], rng[1])
    return _expand_square(lo, bits, exp)


def _try_expand_mul(node: BinaryOp, model: Model, exp: _Expander) -> Optional[Expression]:
    """If *node* is a product whose only variable factors are two distinct scalar
    variable references, one of them an integer, return the exact expansion
    (carrying any constant coefficient factors), else ``None``."""
    factors = _collect_mul_factors(node)
    const = 1.0
    var_refs: list[tuple[Expression, Variable, int]] = []
    for f in factors:
        if isinstance(f, Constant):
            if np.ndim(f.value) != 0:
                # An array coefficient (``dm.sum(C * x)``, a builder objective
                # since #1802): a vector product, not the scalar one expanded here;
                # ``float()`` of it raised a bare TypeError.
                return None
            const *= float(f.value)
            continue
        ref = _scalar_var_ref(f)
        if ref is None:
            return None  # a non-scalar / non-constant factor — leave to McCormick
        var_refs.append((f, ref[0], ref[1]))
    if len(var_refs) != 2:
        return None
    (e0, v0, el0), (e1, v1, el1) = var_refs
    if v0._index == v1._index and el0 == el1:
        # x*x square: exact-linearize when x is an integer scalar variable.
        rng = _int_factor_range(v0, el0, exp.implied)
        if rng is None:
            return None
        lo, bits = exp.expansion(v0, el0, rng[0], rng[1])
        sq = _expand_square(lo, bits, exp)
        return BinaryOp("*", Constant(const), sq) if const != 1.0 else sq
    # Each expanded bit adds one big-M aux per product, so expanding the
    # smaller-range factor (fewer bits) minimizes added variables; use product
    # sharing only as a tiebreaker (a cached factor avoids re-adding its bits).
    cands = []
    for (ei, vi, eli), (eo, vo, elo) in (
        ((e0, v0, el0), (e1, v1, el1)),
        ((e1, v1, el1), (e0, v0, el0)),
    ):
        rng = _int_factor_range(vi, eli, exp.implied)
        if rng is not None:
            share = exp.participation.get((vi._index, eli), 0)
            cands.append((rng[1] - rng[0], -share, (vi, eli, rng), (eo, vo, elo)))
    if not cands:
        return None
    cands.sort(key=lambda t: (t[0], t[1]))
    _, _, (vi, eli, (lo, hi)), (other_e, vo, elo) = cands[0]
    base_lo, bits = exp.expansion(vi, eli, lo, hi)
    lo_o = float(np.asarray(vo.lb).flat[elo])
    hi_o = float(np.asarray(vo.ub).flat[elo])
    expanded = _expand_product(base_lo, bits, other_e, lo_o, hi_o, exp)
    # #732 Stage 2: the integer-BILINEAR expansion has the same L2 decoupling as
    # the multilinear one — with the bits fractional in the LP, every
    # ``v_k = e_k·other`` big-M product can relax to 0 (ex1252 multi-line
    # configs: the pump-count couplings ``x9·x3 = 400·x18`` all collapse,
    # pinning those config bounds at ~0). Tie the bit-linking equality to the
    # other factor exactly as ``_try_expand_multilinear`` does. Multilinear-path
    # only (its ``_bigm_cache`` reuses the products just created — no new
    # columns; the pure-bilinear entry stays byte-identical), same default-OFF
    # flag (``DISCOPT_MULTILINEAR_COUPLING_RLT``).
    if exp.multilinear and exp.coupling_rlt:
        ref_i = _elem_ref(vi, eli)
        exp.add_bitlink_rlt(ref_i, base_lo, bits, other_e, lo_o, hi_o)
    if const != 1.0:
        expanded = BinaryOp("*", Constant(const), expanded)
    return expanded


def _classify_multilinear_factors(node: BinaryOp, exp: _Expander):
    """Split a product *node* into ``(const, int_refs, cont_factors)`` where
    ``int_refs`` is a list of ``(var, elem, lo, hi)`` integer variable factors (with
    multiplicity, one per occurrence) and ``cont_factors`` is a list of
    ``(scalar_expr, lo, hi)`` for the continuous variable factors. **No expansion
    columns are created** — this is a pure inspection so a term that fails the
    reformability guard leaves the model untouched. Returns ``None`` when a factor
    is not a scalar variable / constant, or there are fewer than three variable
    factors (the bilinear/square cases are handled elsewhere).

    A declared binary next to an integer factor is an integer factor with the range 0..1,
    like an implied one. (Counted as continuous, it made a second continuous factor, so
    ``c * n1 * n2 * y`` was linearized without ``y``, whose indicator was then unknown to the
    budget gate and the disjunctive bound. ``ex1252`` has implied binaries there, which root
    presolve replaces by the declared ones they are equal to.) Without an integer factor the
    binaries stay with the continuous factors: such products are not this pass's."""
    factors = _collect_mul_factors(node)
    const = 1.0
    var_refs: list[tuple[Expression, Variable, int]] = []
    for f in factors:
        if isinstance(f, Constant):
            if np.ndim(f.value) != 0:
                # An array coefficient (``dm.sum(C * x)``, a builder objective
                # since #1802): a vector product, not the scalar one expanded here;
                # ``float()`` of it raised a bare TypeError.
                return None
            const *= float(f.value)
            continue
        ref = _scalar_var_ref(f)
        if ref is None:
            return None  # a non-scalar / non-constant factor — leave to McCormick
        var_refs.append((f, ref[0], ref[1]))
    if len(var_refs) < 3:
        return None
    int_refs: list[tuple[Variable, int, int, int]] = []
    cont_factors: list[tuple[Expression, float, float]] = []
    has_integer = any(_int_factor_range(v, el, exp.implied) for _, v, el in var_refs)
    for e, v, el in var_refs:
        rng = _int_factor_range(v, el, exp.implied)
        if rng is None and has_integer and _is_free_binary(v, el):
            rng = (0, 1)
        if rng is not None:
            int_refs.append((v, el, rng[0], rng[1]))
        else:
            lo = float(np.asarray(v.lb).flat[el])
            hi = float(np.asarray(v.ub).flat[el])
            cont_factors.append((e, lo, hi))
    return const, int_refs, cont_factors


def _try_expand_multilinear(node: BinaryOp, exp: _Expander) -> Optional[Expression]:
    """Exactly linearize an *integer-multilinear* product (>=3 variable factors,
    every factor but at most one integer/binary-valued). Binary-expand each integer
    factor, distribute the product into binary monomials (using ``e^2 = e``), lift
    each monomial to its exact hull (an ``and_product`` aux, or the bit itself for a
    single-bit monomial), and — for the lone continuous factor, if any —
    big-M-lift ``continuous * monomial``. Returns a purely linear expression, or
    ``None`` when the term is not of this class (e.g. two continuous factors → a
    genuine continuous nonlinearity left to McCormick)."""
    split = _classify_multilinear_factors(node, exp)
    if split is None:
        return None
    const, int_refs, cont_factors = split
    # At most one continuous factor (to the first power): two distinct or a repeated
    # continuous factor is a genuine continuous bilinear/square — not exact-linear.
    # Guard BEFORE creating any expansion column so a bailed term is a true no-op.
    if len(cont_factors) > 1 or not int_refs:
        return None

    # Early monomial-blowup guard (#707/#732 blocker a) — estimate the distributed
    # monomial count from the factor ranges *before* minting any expansion column,
    # and abort the whole pass once the cumulative estimate exceeds the cap (see
    # ``_Expander.__init__``). ``expand_integer_products`` catches the raise and
    # returns the original model, so a blown-up reform degrades to exactly the
    # flag-OFF path instead of hanging (nvs09).
    _est = 1
    for _v, _el, _lo, _hi in int_refs:
        _est *= 1 + max(1, math.ceil(math.log2(_hi - _lo + 1)))
    exp._ml_est_columns += _est
    if exp._ml_est_columns > exp._ml_monomial_cap:
        raise IntegerProductNotApplicable(
            "integer-multilinear reform monomial estimate "
            f"{exp._ml_est_columns} exceeds cap {exp._ml_monomial_cap}"
        )

    int_factors = [exp.expansion(v, el, lo, hi) for (v, el, lo, hi) in int_refs]

    # #732 Stage 2: record the configuration structure of this product (pure
    # metadata for the disjunctive config bound — never enters a bound here).
    for v, el, lo_i, hi_i in int_refs:
        flat = _compute_var_offset(v, exp.model) + el
        if lo_i == 0 and hi_i == 1:
            exp.config_indicator_flats.add(flat)
        elif hi_i - lo_i >= 2:
            exp.config_count_flats.add(flat)

    # Issue #721 (default-OFF coupling RLT): tie each integer factor's bit-linking
    # equality to the continuous factor, so the per-bit products ``e_k*c`` are pinned
    # once ``x_i`` is fixed (the level that actually closes the objective-coupling
    # leak). Done once per (integer factor, continuous factor) pair, before the
    # per-monomial AND-hull RLT below.
    if exp.coupling_rlt and cont_factors:
        _cexpr, _clo, _chi = cont_factors[0]
        for (v, el, _lo0, _hi0), (lo_i, bits_i) in zip(int_refs, int_factors):
            ref_i = _elem_ref(v, el)
            exp.add_bitlink_rlt(ref_i, lo_i, bits_i, _cexpr, _clo, _chi)

    # Distribute the product of the integer factors into monomials over the binary
    # bits. ``poly`` maps a tuple of distinct bit Variables (sorted by index) to its
    # integer coefficient; ``e^2 = e`` collapses repeated bits (repeated integer
    # factor) via the ``any(b is ek ...)`` idempotence check.
    poly: dict[tuple, float] = {(): 1.0}
    for lo, bits in int_factors:
        newpoly: dict[tuple, float] = {}
        for key, coef in poly.items():
            if lo != 0.0:
                newpoly[key] = newpoly.get(key, 0.0) + coef * float(lo)
            for ck, ek in bits:
                nk = (
                    key
                    if any(b is ek for b in key)
                    else tuple(sorted((*key, ek), key=lambda b: b._index))
                )
                newpoly[nk] = newpoly.get(nk, 0.0) + coef * float(ck)
        poly = newpoly

    cont = cont_factors[0] if cont_factors else None
    out: Optional[Expression] = None
    for key, coef in poly.items():
        c = const * coef
        if c == 0.0:
            continue
        # Lift the pure-binary monomial ``prod(key)`` to a single 0/1 quantity — the
        # bit itself, or a binary AND aux; both are ``Variable`` (needed by big-M).
        if len(key) == 0:
            mono: Optional[Variable] = None  # empty product == 1
        elif len(key) == 1:
            mono = key[0]
        else:
            mono = exp.and_product(list(key))
        if cont is not None:
            cexpr, clo, chi = cont
            if mono is None:
                term_expr: Expression = cexpr  # 1 * continuous
            else:
                term_expr = exp.bigm_product(mono, cexpr, clo, chi)  # continuous * 0/1
                # Issue #721: tie a multi-bit AND coupling back to the continuous
                # factor via RLT (default-OFF), closing the objective-coupling leak.
                if len(key) >= 2:
                    exp.add_coupling_rlt(term_expr, list(key), cexpr, clo, chi)
        else:
            if mono is None:
                out = Constant(c) if out is None else BinaryOp("+", out, Constant(c))
                continue
            term_expr = mono
        term = term_expr if c == 1.0 else BinaryOp("*", Constant(c), term_expr)
        out = term if out is None else BinaryOp("+", out, term)
    return out if out is not None else Constant(0.0)


def _rewrite(expr: Expression, model: Model, exp: _Expander) -> Expression:
    """Recursively rewrite integer-factor bilinear products in *expr*."""
    return _rewrite_node(expr, model, exp, set())


def _rewrite_node(expr: Expression, model: Model, exp: _Expander, same: set[int]) -> Expression:
    """:func:`_rewrite` of one node. ``same`` holds the ids of the nodes of the body that
    came back as they are: nothing below them is expanded, so a second reference to one
    needs no second walk (the body outlives the call, so no id is used twice)."""
    if id(expr) in same:
        return expr
    exp.tick()
    if isinstance(expr, BinaryOp):
        if expr.op == "**":
            sq = _try_expand_square(expr, exp)
            if sq is not None:
                return sq
        if expr.op == "*":
            if exp.multilinear:
                ml = _try_expand_multilinear(expr, exp)
                if ml is not None:
                    return ml
            replaced = _try_expand_mul(expr, model, exp)
            if replaced is not None:
                return replaced
        left = _rewrite_node(expr.left, model, exp, same)
        right = _rewrite_node(expr.right, model, exp, same)
        if left is expr.left and right is expr.right:
            same.add(id(expr))
            return expr
        return BinaryOp(expr.op, left, right)
    # Other node types: rebuild children generically via known attributes.
    for attr in ("operand",):
        child = getattr(expr, attr, None)
        if isinstance(child, Expression):
            new = _rewrite_node(child, model, exp, same)
            if new is not child:
                import copy

                clone = copy.copy(expr)
                setattr(clone, attr, new)
                return clone
    for attr in ("args", "terms"):
        seq = getattr(expr, attr, None)
        if isinstance(seq, (list, tuple)):
            new_seq = [
                _rewrite_node(c, model, exp, same) if isinstance(c, Expression) else c for c in seq
            ]
            if any(n is not o for n, o in zip(new_seq, seq)):
                import copy

                clone = copy.copy(expr)
                setattr(clone, attr, type(seq)(new_seq))
                return clone
    same.add(id(expr))
    return expr


def _children(expr: Expression) -> list[Expression]:
    """The subexpressions the detectors look into, left to right."""
    if isinstance(expr, BinaryOp):
        return [expr.left, expr.right]
    out = [getattr(expr, "operand", None)]
    for attr in ("args", "terms"):
        seq = getattr(expr, attr, None)
        if isinstance(seq, (list, tuple)):
            out.extend(seq)
    return [c for c in out if isinstance(c, Expression)]


#: Nodes walked between two looks at the caller's ``deadline`` hook.
_WALK_STRIDE = 4096


def _distinct_nodes(
    expr: Expression, deadline: Optional[Callable[[], bool]] = None
) -> Iterator[Expression]:
    """The nodes of *expr*, each one once, a node before what it is made of.

    A distributed body shares its subexpressions: the objective of a surrogate's next
    point has 15.8 million paths from its root, and walked as a tree it took 5 s."""
    seen = {id(expr)}
    stack = [expr]
    visited = 0
    while stack:
        node = stack.pop()
        visited += 1
        if visited % _WALK_STRIDE == 0:
            _check(deadline)
        yield node
        for c in reversed(_children(node)):
            if id(c) not in seen:
                seen.add(id(c))
                stack.append(c)


def _reference_counts(
    expr: Expression, deadline: Optional[Callable[[], bool]] = None
) -> Iterator[tuple[Expression, int]]:
    """The distinct nodes of *expr*, each with the number of paths from the root to it:
    how often it occurs in *expr* written out as a tree."""
    indegree: dict[int, int] = {id(expr): 0}
    for node in _distinct_nodes(expr, deadline):
        for c in _children(node):
            indegree[id(c)] = indegree.get(id(c), 0) + 1
    paths: dict[int, int] = {id(expr): 1}
    ready = [expr]
    visited = 0
    while ready:
        node = ready.pop()
        visited += 1
        if visited % _WALK_STRIDE == 0:
            _check(deadline)
        n = paths.pop(id(node))
        yield node, n
        for c in _children(node):
            paths[id(c)] = paths.get(id(c), 0) + n
            indegree[id(c)] -= 1
            if indegree[id(c)] == 0:
                ready.append(c)


def _scalar_factors(expr: Expression) -> Optional[list[tuple[Variable, int]]]:
    """The ``(var, elem)`` factors of the product *expr*, without its constants, or
    ``None`` when *expr* is no product or has a factor that is no scalar variable."""
    if not (isinstance(expr, BinaryOp) and expr.op == "*"):
        return None
    refs = [_scalar_var_ref(f) for f in _collect_mul_factors(expr) if not isinstance(f, Constant)]
    return None if any(r is None for r in refs) else refs  # type: ignore[return-value]


def _int_bilinear_factors(expr: Expression, implied) -> list[tuple[Variable, int]]:
    """The integer-valued ones (one or both) of the two factors ``(var, elem)`` of *expr*,
    if it is a product of two distinct scalar variables; else nothing."""
    refs = _scalar_factors(expr)
    if refs is None or len(refs) != 2:
        return []
    (v0, e0), (v1, e1) = refs
    if v0._index == v1._index and e0 == e1:
        return []
    return [(v, e) for v, e in refs if _int_factor_range(v, e, implied)]


def _over_distribution_budget(model: Model, pass_name: str) -> bool:
    """#1456: every detector here distributes EVERY body of the model and walks
    the result, so its cost is the model's whole distribution, which the
    per-call ``_DISTRIBUTE_TERM_BUDGET`` does not bound (``johnall``:
    ``has_nonconvex_integer_bilinear`` never returned at ``time_limit=10``).
    Over the per-pass budget the detector reports "nothing found", which is the
    answer every caller already handles by leaving the model unchanged."""
    return model_distribution_exceeds_budget(model, pass_name=pass_name)


def _integer_factor_vars(model: Model, implied) -> frozenset[int]:
    """``_index`` of every variable that can be an integer factor here: declared
    ``INTEGER``, or carrying an *implied*-integer element. A product with no such
    factor is invisible to every detector and to the rewrite (each requires
    :func:`_int_factor_range` of some factor), so a body referencing none of them
    has nothing for this pass."""
    implied_vars = {vi for vi, _ in implied}
    return frozenset(
        v._index
        for v in model._variables
        if v.var_type == VarType.INTEGER or v._index in implied_vars
    )


def _references_any(expr: Expression, var_indices: frozenset[int]) -> bool:
    """True if the DAG of *expr* references a variable whose ``_index`` is in
    *var_indices*. Walks every ``Expression``-valued attribute (and lists/tuples of
    them) rather than a fixed child list, so no node type can hide a reference;
    shared subexpressions are visited once."""
    seen: set[int] = set()
    stack: list = [expr]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, Variable):
            if node._index in var_indices:
                return True
            continue
        for val in getattr(node, "__dict__", {}).values():
            if isinstance(val, Expression):
                stack.append(val)
            elif isinstance(val, (list, tuple)):
                stack.extend(x for x in val if isinstance(x, Expression))
    return False


class _Abandoned(Exception):
    """The caller's in-pass ``deadline`` hook expired (#1456 item 2), or the rewrite is
    over its column cap already. Raised from the walks and caught at each public entry,
    which then returns the answer it already gives when there is nothing to do: "nothing
    found" from a detector, the input model unchanged from the rewrite. Partial work is
    discarded wholesale, never adopted."""


def _check(deadline: Optional[Callable[[], bool]]) -> None:
    if deadline is not None and deadline():
        raise _Abandoned


def _bodies(model: Model, implied=frozenset(), deadline: Optional[Callable[[], bool]] = None):
    """Distributed constraint bodies and objective, skipping (before the
    distribution, which is the expensive part) every body that references no
    integer-factor variable: such a body can produce no hit for any caller, so
    skipping it is exact. ``truck``: the 1M-term distributed objective has none,
    and walking it cost ~41 s of a 60 s budget."""
    candidates = _integer_factor_vars(model, implied)
    if not candidates:
        return
    for c in model._constraints:
        _check(deadline)
        if isinstance(c, Constraint) and _references_any(c.body, candidates):
            yield distribute_products(c.body)
    _check(deadline)
    if model._objective is not None and _references_any(model._objective.expression, candidates):
        yield distribute_products(model._objective.expression)


def _is_int_square(expr: Expression, implied) -> bool:
    """True if *expr* is an integer ``x**2`` (or ``x*x``) this pass can exactly linearize."""
    if (
        isinstance(expr, BinaryOp)
        and expr.op == "**"
        and isinstance(expr.right, Constant)
        and np.ndim(expr.right.value) == 0
        and abs(float(expr.right.value) - 2.0) < 1e-12
    ):
        ref = _scalar_var_ref(expr.left)
        return ref is not None and _int_factor_range(ref[0], ref[1], implied) is not None
    refs = _scalar_factors(expr)
    if refs is None or len(refs) != 2:
        return False
    (v0, e0), (v1, e1) = refs
    return v0._index == v1._index and e0 == e1 and _int_factor_range(v0, e0, implied) is not None


def _is_int_multilinear(expr: Expression, implied) -> bool:
    """True if *expr* is an *integer-multilinear* product this pass can exactly
    linearize: a ``*`` term with >=3 scalar-variable factors, at least one
    integer-valued (declared or *implied*) and at most one that is neither integer nor
    binary. (Two
    continuous factors is a genuine continuous nonlinearity; fewer than three
    variable factors is the bilinear/square case handled separately.)"""
    refs = _scalar_factors(expr)
    if refs is None or len(refs) < 3:
        return False
    n_int = sum(1 for (vi, eli) in refs if _int_factor_range(vi, eli, implied))
    n_bin = sum(
        1 for (vi, eli) in refs if (vi._index, eli) not in implied and _is_free_binary(vi, eli)
    )
    return n_int >= 1 and len(refs) - n_int - n_bin <= 1


def has_integer_product_work(
    model: Model,
    implied=frozenset(),
    multilinear: bool = False,
    deadline: Optional[Callable[[], bool]] = None,
) -> bool:
    """True if any constraint/objective has an integer-factor bilinear product or
    integer square (integer or *implied*-integer factor) this pass can linearize.
    When *multilinear* is set, also detect integer-multilinear products (issue
    #707). ``deadline`` (a ``PresolveDeadline.abandon_hook``) is checked once per
    body and every :data:`_WALK_STRIDE` nodes of one; on expiry the answer is "nothing
    found"."""
    if _over_distribution_budget(model, "integer-product reform"):
        return False
    try:
        return any(
            _int_bilinear_factors(node, implied)
            or _is_int_square(node, implied)
            or (multilinear and _is_int_multilinear(node, implied))
            for body in _bodies(model, implied, deadline)
            for node in _distinct_nodes(body, deadline)
        )
    except _Abandoned:
        return False


def has_integer_multilinear_work(
    model: Model, implied=frozenset(), deadline: Optional[Callable[[], bool]] = None
) -> bool:
    """True if any constraint/objective has an integer-*multilinear* product
    (>=3 factors, <=1 continuous, >=1 integer/implied-integer) — the class the
    ``DISCOPT_INTEGER_MULTILINEAR_REFORM`` pass linearizes (issue #707).
    ``deadline`` as in :func:`has_integer_product_work`."""
    if _over_distribution_budget(model, "integer-multilinear reform"):
        return False
    try:
        return any(
            _is_int_multilinear(node, implied)
            for body in _bodies(model, implied, deadline)
            for node in _distinct_nodes(body, deadline)
        )
    except _Abandoned:
        return False


def has_nonconvex_integer_bilinear(
    model: Model, deadline: Optional[Callable[[], bool]] = None
) -> bool:
    """True if the model contains a *distinct-variable* integer-factor bilinear
    product ``x_i*x_j`` (``i != j``). Such a term has an indefinite Hessian, so it
    is a cheap, sound **nonconvexity** witness — and it is exactly the structure
    whose loose McCormick relaxation this pass fixes. Used to gate the
    reformulation to nonconvex models (a convex MIQP with only ``x**2`` squares
    has no distinct bilinear term and is left to the convex fast paths) without
    paying for a full convexity classification.

    ``deadline`` as in :func:`has_integer_product_work`: on expiry the witness
    reports "none", the answer every caller handles by leaving the model alone.
    """
    from .implied_integer import detect_implied_integers

    if _over_distribution_budget(model, "integer-bilinear nonconvexity witness"):
        return False
    implied = frozenset(detect_implied_integers(model))
    try:
        return any(
            _int_bilinear_factors(node, implied)
            for body in _bodies(model, implied, deadline)
            for node in _distinct_nodes(body, deadline)
        )
    except _Abandoned:
        return False


def _participation(model: Model, implied, deadline: Optional[Callable[[], bool]] = None) -> dict:
    """Count, per integer factor ``(var._index, elem)``, the number of bilinear
    products it appears in — used to pick the most-shared factor to expand."""
    counts: dict[tuple[int, int], int] = {}
    for body in _bodies(model, implied, deadline):
        for node, times in _reference_counts(body, deadline):
            for vi, eli in _int_bilinear_factors(node, implied):
                counts[(vi._index, eli)] = counts.get((vi._index, eli), 0) + times
    return counts


def expand_integer_products(
    model: Model,
    implied=frozenset(),
    multilinear: bool = False,
    deadline: Optional[Callable[[], bool]] = None,
) -> Model:
    """Return a model equivalent to *model* with integer-factor bilinear products
    binary-expanded + big-M-linearized to their exact (pure-MILP) form. ``implied``
    is an optional set of ``(var._index, elem)`` treated as integer-valued in
    addition to declared integers. When *multilinear* is set, also exact-linearize
    integer-multilinear products (>=3 factors, <=1 continuous — issue #707).
    Returns *model* unchanged when no such product exists, when the rewrite
    abstains for a documented reason (:class:`IntegerProductNotApplicable`), or
    when the blowup guard discards the result. Any other exception propagates:
    returning the input on an arbitrary error made a crashed pass
    indistinguishable from "nothing to do" -- ``transformations.check()``
    reported such a crash as an unchanged model (#1497; CLAUDE.md §3/§7).

    ``deadline`` (a ``PresolveDeadline.abandon_hook``) is checked once per body, and
    every :data:`_WALK_STRIDE` nodes of one, in the detection, the participation count
    and the rewrite; on expiry the pass
    abandons wholesale and returns *model* unchanged -- the partial rewrite is
    discarded, never adopted. ``telecomsp_nor_sun`` at ``time_limit=300`` was
    measured still inside this rewrite at 360 s."""
    try:
        if not has_integer_product_work(model, implied, multilinear=multilinear, deadline=deadline):
            return model
        new_model = Model(model.name)
        new_model._variables = list(model._variables)
        new_model._parameters = list(model._parameters)
        new_model._rebuild_name_index()  # keep the name cache in sync (M7)
        new_model._objective = model._objective
        exp = _Expander(
            new_model,
            implied=implied,
            participation=_participation(model, implied, deadline),
            multilinear=multilinear,
            deadline=deadline,
        )

        # The bulk rows live only in the source's builder; linear, they need no rewrite.
        rebuilt: list[Constraint] = model._builder_linear_constraints()
        for c in model._constraints:
            _check(deadline)
            if not isinstance(c, Constraint):
                rebuilt.append(c)
                continue
            body = _rewrite(distribute_products(c.body), new_model, exp)
            rebuilt.append(c if body is c.body else Constraint(body, c.sense, c.rhs, c.name))

        if new_model._objective is not None:
            obj = new_model._objective
            new_expr = _rewrite(distribute_products(obj.expression), new_model, exp)
            if new_expr is not obj.expression:
                new_model._objective = rewritten_objective(obj, new_expr)

        # Blowup guard. ``distribute_products`` can expand a handful of product
        # terms into a combinatorial number of monomials (nvs17: 7 vars -> 2751),
        # each spawning a big-M aux. The result is a valid pure MILP but far too
        # large to solve, so discard it and keep the original model (the solver
        # falls back to the normal nonconvex path — no regression). Legitimate
        # reforms stay well under the cap (ex126x ~2x, nvs14 ~20x at 160 vars).
        if exp.over_cap():
            return model
        new_model._constraints = rebuilt + exp.aux_constraints
        _attach_warm_start_spec(model, new_model, exp)
        # #732 Stage 2: configuration metadata for the disjunctive config bound
        # (flat indices over the ORIGINAL columns — the aux block is a suffix, so
        # original offsets are unchanged by the reform). Empty sets when the
        # model has no multilinear configuration structure. Dynamic attributes
        # (like the warm-start spec) — read back via ``getattr``.
        setattr(new_model, "_ipx_config_indicators", frozenset(exp.config_indicator_flats))
        setattr(new_model, "_ipx_config_counts", frozenset(exp.config_count_flats))
        # Complementarity provenance (#1147): the rebuilt model shares the
        # original Variable objects, so every declared relation still resolves
        # against it — forward the relation set explicitly rather than dropping
        # it; an unresolvable one raises (ComplementarityProvenanceError).
        carry_complementarities(model, new_model, pass_name="integer-product expansion")
        carry_validation_guards(model, new_model)  # #1498
        carry_builder_objective(model, new_model)  # fast-API objective; after the last aux column
        return new_model
    except (IntegerProductNotApplicable, _Abandoned):
        return model


def _attach_warm_start_spec(model: Model, new_model: Model, exp: "_Expander") -> None:
    """Record on *new_model* how to reconstruct every auxiliary column from a
    point over the ORIGINAL variables, mirroring the binary-multilinear reform's
    ``_bml_aux_spec`` / ``_bml_n_orig_flat``. The aux columns are appended after
    the originals, so the reformed flat layout is ``[originals | aux]`` and each
    aux's flat index equals ``n_orig_flat + its append position``. Purely primal
    metadata: the MILP driver re-validates any seed built from it, so this can
    never affect the dual bound or the certificate."""
    if not exp.spec_ok:
        return
    full_off: dict[int, int] = {}
    off = 0
    for v in new_model._variables:
        full_off[v._index] = off
        off += v.size
    n_orig_flat = sum(v.size for v in model._variables)

    def _flat(key: tuple[int, int]) -> int:
        return full_off[key[0]] + key[1]

    translated: list[tuple] = []
    try:
        for entry in exp.aux_spec:
            if entry[0] == "bit":
                _, src, k, lo, nbits = entry
                translated.append(("bit", _flat(src), k, lo, nbits))
            elif entry[0] == "and":
                _, z_key, in_keys = entry
                translated.append(("and", _flat(z_key), [_flat(kk) for kk in in_keys]))
            else:  # "prod"
                _, e_key, o_key = entry
                translated.append(("prod", _flat(e_key), _flat(o_key)))
    except KeyError:  # pragma: no cover - defensive; every key is a live variable
        return
    setattr(new_model, "_ipx_aux_spec", translated)  # noqa: B010
    setattr(new_model, "_ipx_n_orig_flat", n_orig_flat)  # noqa: B010
    # Stash the pre-lift model so a primal reseed (the #280 one-hot swap) can run
    # assignment-aware moves over the ORIGINAL variables and map the result back
    # through the spec above. Purely primal metadata; never a soundness lever.
    setattr(new_model, "_ipx_source_model", model)  # noqa: B010


def extend_initial_point(reformed: Model, x0) -> Optional[np.ndarray]:
    """Extend a point over the ORIGINAL variables (flat, length
    ``_ipx_n_orig_flat``) to a point over the reformed model's full variable
    vector by evaluating each auxiliary from its recorded definition
    (``e_k`` = bit k of ``round(x - lo)``; ``v = e * other``). Returns ``None``
    when the model carries no reformulation metadata, the point has the wrong
    length or is non-finite, or any entry cannot be reconstructed exactly (a
    non-integer integer-factor value, or one outside its expansion range) — the
    caller then simply does not seed. The MILP driver re-validates whatever is
    passed (bounds, integrality, row feasibility) and recomputes its objective,
    so this mapping is an optimization, never a soundness lever."""
    spec = getattr(reformed, "_ipx_aux_spec", None)
    n0 = getattr(reformed, "_ipx_n_orig_flat", None)
    if spec is None or n0 is None:
        return None
    x = np.asarray(x0, dtype=np.float64).ravel()
    if x.size != n0 or not np.all(np.isfinite(x)):
        return None
    out: list[float] = list(x)
    for entry in spec:
        if entry[0] == "bit":
            _, src, k, lo, nbits = entry
            n = float(x[src]) - lo
            nr = int(round(n))
            # The bit is exactly determined only when x - lo is a non-negative
            # integer representable in this factor's bit width; anything else
            # (fractional or out-of-range seed) cannot be reconstructed — refuse.
            if abs(n - nr) > 1e-6 or nr < 0 or nr > (1 << nbits) - 1:
                return None
            out.append(float((nr >> k) & 1))
        elif entry[0] == "and":  # z = prod of already-reconstructed input bits
            _, _zi, in_idxs = entry
            prod = 1.0
            for ii in in_idxs:
                prod *= float(out[ii])
            out.append(prod)
        else:  # "prod": v = e * other, both already reconstructed above
            _, ei, oi = entry
            out.append(float(out[ei] * out[oi]))
    return np.asarray(out, dtype=np.float64)


def has_reformulation_work(model: Model) -> bool:
    """True if the model has any integer-factor bilinear product — counting both
    declared-integer and *implied*-integer factors — that this pass can linearize."""
    from .implied_integer import detect_implied_integers

    implied = frozenset(detect_implied_integers(model))
    return has_integer_product_work(model, implied)


def reformulate_integer_bilinear(
    model: Model, deadline: Optional[Callable[[], bool]] = None
) -> Model:
    """End-to-end pass: detect implied-integer factor variables, then exactly
    linearize every integer-factor bilinear product into pure-MILP form. This is
    the entry the solver calls; it is a no-op (returns *model*) when nothing
    applies and never mutates the input model's variable types."""
    from .implied_integer import detect_implied_integers

    implied = frozenset(detect_implied_integers(model))
    return expand_integer_products(model, implied, deadline=deadline)


def has_integer_multilinear_reformulation_work(
    model: Model, deadline: Optional[Callable[[], bool]] = None
) -> bool:
    """True if the model has an integer-*multilinear* product (>=3 factors, <=1
    continuous, >=1 declared/implied-integer) that the ``#707`` pass linearizes."""
    from .implied_integer import detect_implied_integers

    implied = frozenset(detect_implied_integers(model))
    return has_integer_multilinear_work(model, implied, deadline)


def reformulate_integer_multilinear(
    model: Model, deadline: Optional[Callable[[], bool]] = None
) -> Model:
    """End-to-end pass (issue #707): detect implied-integer factors, then exactly
    linearize every integer-factor bilinear **and** integer-multilinear product
    (>=3 factors, <=1 continuous). A no-op (returns *model*) when nothing applies.
    Gated by ``DISCOPT_INTEGER_MULTILINEAR_REFORM``; the caller decides whether the
    result is adopted (pure-MILP → MILP engine, else kept on the spatial path)."""
    from .implied_integer import detect_implied_integers

    implied = frozenset(detect_implied_integers(model))
    return expand_integer_products(model, implied, multilinear=True, deadline=deadline)
