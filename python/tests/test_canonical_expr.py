"""Canonical expression DAG tests (issue #632, R1.1).

The load-bearing property is **semantic equivalence**: ``reconstruct(canonicalize)``
must evaluate equal to the original expression at random points, on generated trees
and on every vendored corpus instance. The rest pin the structural guarantees the
downstream dispatch relies on: idempotence, content-addressed interning (CSE),
construction-order determinism, and sound refusal (opaque) for anything the grammar
cannot represent.
"""

from __future__ import annotations

import math
from pathlib import Path

import discopt.modeling as dm
import pytest

pytest.importorskip("jax", reason="JAX is the optional discopt[jax] extra (#1873)")

import jax.numpy as jnp
import numpy as np
from discopt._relax.canonical_expr import (
    CNode,
    atomize,
    canonicalize,
    is_affine,
    reconstruct,
    var_support,
)
from discopt._relax.dag_compiler import compile_expression
from discopt._relax.discretization import DiscretizationState
from discopt._relax.milp_relaxation import build_milp_relaxation
from discopt._relax.term_classifier import classify_nonlinear_terms
from discopt.modeling.core import Constant, CustomCall, from_nl

pytestmark = [pytest.mark.claim_boundary]

_NL_DIR = Path(__file__).parent / "data" / "minlplib_nl"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _values(expr, model, X):
    f = compile_expression(expr, model)
    return np.array([float(f(jnp.asarray(x))) for x in X])


def _assert_equiv(expr, model, lo, hi, n_pts=200, seed=0):
    dag = canonicalize(model)
    node = dag.cnode_of(expr)
    rec = reconstruct(node, model)
    rng = np.random.default_rng(seed)
    nvar = sum(v.size for v in model._variables)
    X = rng.uniform(lo, hi, size=(n_pts, nvar))
    v0 = _values(expr, model, X)
    v1 = _values(rec, model, X)
    fin = np.isfinite(v0) & np.isfinite(v1)
    # Deep random trees can overflow to inf/NaN (exp-of-exp, log of a negative
    # subtraction); those samples carry no signal. Compare wherever BOTH are
    # finite — the round-trip must never diverge there. If almost everything
    # overflowed, this particular tree is uninformative, not a failure.
    if fin.sum() < 10:
        return node
    assert np.allclose(v0[fin], v1[fin], rtol=1e-8, atol=1e-8), (
        f"canonical round-trip diverged: max|Δ|={np.max(np.abs(v0[fin] - v1[fin])):.3e}"
    )
    return node


# --------------------------------------------------------------------------- #
# random expression generator (positive-domain, so log/sqrt/div stay defined)
# --------------------------------------------------------------------------- #
_UNARY = ["exp", "log", "sqrt", "sin", "cos", "tanh", "atan"]


def _rand_expr(rng, vs, depth):
    if depth <= 0 or rng.random() < 0.25:
        if rng.random() < 0.7:
            return vs[rng.integers(len(vs))]
        return Constant(float(rng.uniform(0.5, 3.0)))
    r = rng.random()
    a = _rand_expr(rng, vs, depth - 1)
    if r < 0.24:
        b = _rand_expr(rng, vs, depth - 1)
        return a + b
    if r < 0.44:
        b = _rand_expr(rng, vs, depth - 1)
        return a - b
    if r < 0.60:
        b = _rand_expr(rng, vs, depth - 1)
        return a * b
    if r < 0.72:
        return a ** int(rng.integers(2, 4))
    if r < 0.82:
        return Constant(float(rng.uniform(1.5, 4.0))) * a
    fn = _UNARY[rng.integers(len(_UNARY))]
    return getattr(dm, fn)(a)


@pytest.mark.parametrize("seed", range(40))
def test_semantic_equivalence_generated(seed):
    """>=200 generated trees round-trip value-equivalently (5 trees x 40 seeds)."""
    rng = np.random.default_rng(seed)
    m = dm.Model(f"g{seed}")
    xs = [m.continuous(f"x{i}", lb=0.5, ub=3.0) for i in range(3)]
    m.minimize(xs[0])  # placeholder objective so the model is well-formed
    for _ in range(5):
        expr = _rand_expr(rng, xs, depth=4)
        _assert_equiv(expr, m, np.full(3, 0.5), np.full(3, 3.0), n_pts=120, seed=seed)


_CORPUS = sorted(p.stem for p in _NL_DIR.glob("*.nl"))


@pytest.mark.parametrize("name", _CORPUS)
def test_semantic_equivalence_corpus(name):
    """Every vendored instance's objective + constraint bodies round-trip."""
    model = from_nl(str(_NL_DIR / f"{name}.nl"))
    nvar = sum(v.size for v in model._variables)
    if nvar == 0 or nvar > 60:
        pytest.skip("degenerate or large variable count")
    lo = np.concatenate([np.asarray(v.lb, float).ravel() for v in model._variables])
    hi = np.concatenate([np.asarray(v.ub, float).ravel() for v in model._variables])
    # Sample strictly inside a finite box so transcendental domains stay defined.
    # Clamp infinities to a finite window and guarantee lo < hi per coordinate
    # (some instances have half-open or degenerate bounds).
    lo_f = np.where(np.isfinite(lo), lo, np.where(np.isfinite(hi), hi - 10.0, -5.0))
    hi_f = np.where(np.isfinite(hi), hi, np.where(np.isfinite(lo), lo + 10.0, 5.0))
    a = np.minimum(lo_f, hi_f)
    b = np.maximum(lo_f, hi_f)
    span = np.maximum(b - a, 1e-3)
    lo2, hi2 = a + 0.05 * span, b - 0.05 * span
    hi2 = np.maximum(hi2, lo2 + 1e-6)
    dag = canonicalize(model)
    exprs = []
    if model._objective is not None:
        exprs.append(model._objective.expression)
    exprs.extend(c.body for c in model._constraints)
    rng = np.random.default_rng(0)
    X = rng.uniform(lo2, hi2, size=(60, nvar))
    for expr in exprs:
        node = dag.cnode_of(expr)
        rec = reconstruct(node, model)
        v0 = _values(expr, model, X)
        v1 = _values(rec, model, X)
        fin = np.isfinite(v0) & np.isfinite(v1)
        if fin.sum() == 0:
            continue
        assert np.allclose(v0[fin], v1[fin], rtol=1e-7, atol=1e-7), (
            f"[{name}] round-trip diverged: max|Δ|={np.max(np.abs(v0[fin] - v1[fin])):.3e}"
        )


# --------------------------------------------------------------------------- #
# structural guarantees
# --------------------------------------------------------------------------- #
def test_interning_shares_equal_subtrees():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    m.minimize(x * y + x * y)
    dag = canonicalize(m)
    node = dag.cnode_of(m._objective.expression)
    # x*y + x*y -> 2 * (x*y): a single product child, shared by identity.
    assert node.kind == "sum"
    assert len(node.children) == 1
    assert node.payload[0] == (2.0,)


def test_interning_identity_across_separate_builds_of_same_subtree():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    e1 = dm.exp(x * y)
    e2 = dm.exp(x * y)
    m.minimize(e1 + e2)
    dag = canonicalize(m)
    n1 = dag.cnode_of(e1)
    n2 = dag.cnode_of(e2)
    assert n1 is n2  # content-addressed: structurally equal -> same object


def test_idempotence():
    m = dm.Model()
    x = m.continuous("x", lb=0.5, ub=3)
    y = m.continuous("y", lb=0.5, ub=3)
    expr = (x + 2 * y) ** 2 + x / y - dm.exp(x)
    m.minimize(expr)
    dag = canonicalize(m)
    node = dag.cnode_of(expr)
    rec = reconstruct(node, m)
    dag2 = canonicalize(m)
    node2 = dag2.cnode_of(rec)
    assert node.key == node2.key


def test_determinism_construction_order_independent():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    z = m.continuous("z", lb=1, ub=3)
    a = (x * y) + (y * z) + (x * z)
    b = (z * x) + (y * x) + (z * y)  # same set, different write order
    m.minimize(a)
    dag = canonicalize(m)
    assert dag.cnode_of(a).key == dag.cnode_of(b).key


def test_refusal_variable_exponent_is_opaque():
    m = dm.Model()
    x = m.continuous("x", lb=0.5, ub=2)
    y = m.continuous("y", lb=0.5, ub=1.5)
    e = x**y + x
    m.minimize(e)
    dag = canonicalize(m)
    top = dag.cnode_of(e)
    # the x**y subterm must be opaque; the surrounding sum is fine.
    assert any(c.is_opaque for c in top.children) or top.is_opaque


def test_sign_is_a_call_node():
    """``sign`` used to be refused here ("no sound continuous envelope"); it now
    canonicalizes to a ``call`` node, which ``uniform_relax._build_sign`` relaxes by
    the hull of its three-piece graph."""
    m = dm.Model()
    x = m.continuous("x", lb=-2, ub=2)
    e = dm.sign(x) + x
    m.minimize(e)
    dag = canonicalize(m)
    top = dag.cnode_of(e)
    calls = [c for c in top.children if c.kind == "call"]
    assert [c.payload for c in calls] == ["sign"], top.children
    assert not any(c.is_opaque for c in top.children)


def test_refusal_custom_call_is_opaque():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    cc = CustomCall(lambda a: a * a, x, name="sq")
    m.minimize(cc + x)
    dag = canonicalize(m)
    node = dag.cnode_of(cc)
    assert node.is_opaque
    # opaque reconstructs to the original object verbatim.
    assert reconstruct(node, m) is cc


def test_cnode_of_fresh_opaque_subtree_no_token_collision():
    """#636 Finding 3: ``cnode_of`` on a not-yet-walked opaque subtree must mint a
    NEW ``("opaque", k)`` token, not collide with one already interned.

    ``cnode_of`` re-canonicalizes an unseen subtree with a fresh ``_Canonicalizer``
    that shares ``_intern`` but (pre-fix) reset its opaque counter to 0. A second,
    structurally different opaque node would then request the already-taken
    ``("opaque", 0)`` key and get back the FIRST opaque node — wrapping a different
    original expression. This is exactly the primitive the R1.2 ``distribute_products``
    rebuild will call, so the collision must not exist.
    """
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    a = CustomCall(lambda t: t * t, x, name="opaqueA")  # in the model → interned first
    m.minimize(a + x)
    dag = canonicalize(m)
    # Sanity: the walk interned exactly the opaque node for ``a`` at token 0.
    node_a = dag.cnode_of(a)
    assert node_a.is_opaque
    assert reconstruct(node_a, m) is a

    # A distinct opaque expression never seen during the walk.
    b = CustomCall(lambda t: t + t, x, name="opaqueB")
    node_b = dag.cnode_of(b)
    assert node_b.is_opaque
    # The fix: ``b`` must reconstruct to ``b`` — NOT to the stale ``a`` that shares
    # token 0. It must also be a distinct interned node.
    assert reconstruct(node_b, m) is b
    assert node_b is not node_a


def test_refusal_zero_parameter_divisor_is_opaque():
    """Dividing by a zero-valued parameter folds to const(0)**-1; canonicalize must
    route it to opaque, not raise ZeroDivisionError out to the caller."""
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    p = m.parameter("p", 0.0)
    e = x / p
    m.minimize(e)
    dag = canonicalize(m)  # must not raise
    node = dag.cnode_of(e)
    assert node.is_opaque
    assert reconstruct(node, m) is e


def test_refusal_negative_constant_fractional_power_is_opaque():
    """A negative constant base with a fractional exponent folds to a complex;
    canonicalize must route it to opaque, not raise TypeError out to the caller."""
    m = dm.Model()
    y = m.continuous("y", lb=1, ub=3)
    e = y * (Constant(-2.0) ** Constant(0.5))
    m.minimize(e)
    dag = canonicalize(m)  # must not raise
    node = dag.cnode_of(e)
    # the surrounding product surfaces the undefined constant power as opaque.
    assert node.is_opaque or any(c.is_opaque for c in node.children)


def test_division_is_negative_exponent_product():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    e = x / y
    m.minimize(e)
    dag = canonicalize(m)
    node = dag.cnode_of(e)
    assert node.kind == "prod"
    (exps,) = node.payload
    assert sorted(exps) == [-1.0, 1.0]


def test_no_spurious_cancellation_of_reciprocal():
    """x * (1/x) must NOT collapse to 1 (would change the value at x=0)."""
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    e = x * (Constant(1.0) / x)
    m.minimize(e)
    dag = canonicalize(m)
    node = dag.cnode_of(e)
    assert node.kind == "prod"
    (exps,) = node.payload
    assert sorted(exps) == [-1.0, 1.0]


def test_build_still_works_after_canonicalize():
    """Canonicalize is side-effect free: building the relaxation still works and
    canonicalize does not perturb it (library-only, nothing wired)."""
    model = from_nl(str(_NL_DIR / "nvs09.nl"))
    terms = classify_nonlinear_terms(model)
    relax1, _ = build_milp_relaxation(model, terms, DiscretizationState())
    canonicalize(model)
    relax2, _ = build_milp_relaxation(model, terms, DiscretizationState())
    assert isinstance(canonicalize(model).nodes[0], CNode)
    # shape stable across a canonicalize call
    assert np.asarray(relax1._c).shape == np.asarray(relax2._c).shape


# --------------------------------------------------------------------------- #
# atomizer (issue #632, R1.1 layer 2)
# --------------------------------------------------------------------------- #
def _atoms(model):
    return atomize(canonicalize(model))


def test_atom_nvs09_additive_composite_is_one_univariate_atom():
    # (ln(x-2))**2 + (ln(10-x))**2 references only x -> ONE univariate atom.
    m = dm.Model()
    x = m.continuous("x", lb=2.1, ub=9.9)
    m.minimize(dm.log(x - 2) ** 2 + dm.log(10 - x) ** 2)
    part = _atoms(m)
    uni = part.by_kind("univariate")
    assert len(uni) == 1
    assert uni[0].support == frozenset({0})


def test_atom_trig_square_single_var_is_univariate():
    m = dm.Model()
    x = m.integer("x", lb=0, ub=5)
    m.minimize(dm.sin(3 * x + 1) ** 2)
    part = _atoms(m)
    assert part.by_kind("univariate")
    assert part.kinds.get("univariate", 0) == 1


def test_atom_monomial_product_is_multivar_product():
    # x*x*y -> prod(x^2, y): multivariable positive-power product atom.
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    m.minimize(x * x * y)
    part = _atoms(m)
    prods = part.by_kind("product")
    assert len(prods) == 1
    assert prods[0].support == frozenset({0, 1})


def test_atom_recursive_inner_single_var_composite():
    # cos(x - x*x) references only x -> ONE univariate atom (recursive inner
    # monomial folded inside; matches the issue-267 hand lift by structure).
    m = dm.Model()
    x = m.continuous("x", lb=-1, ub=1)
    m.minimize(dm.cos(x - x * x))
    part = _atoms(m)
    uni = part.by_kind("univariate")
    assert len(uni) == 1
    assert uni[0].support == frozenset({0})


def test_atom_centropy_is_multivar():
    m = dm.Model()
    x = m.continuous("x", lb=0.5, ub=3)
    y = m.continuous("y", lb=0.5, ub=3)
    # centropy(x, y) = x*log(x/y); build it directly as the named call.
    from discopt.modeling.core import FunctionCall

    m.minimize(FunctionCall("centropy", x, y))
    part = _atoms(m)
    assert part.by_kind("multivar")


def test_atom_division_is_ratio():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    m.minimize(x / y)
    part = _atoms(m)
    assert part.by_kind("ratio")
    assert part.kinds.get("ratio", 0) == 1


def test_atom_custom_call_is_opaque_atom():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    m.minimize(CustomCall(lambda a: a * a, x, name="sq") + x)
    part = _atoms(m)
    assert part.by_kind("opaque")


def test_atom_multivar_sum_splits_into_child_atoms():
    # exp(x) + y*z references {x,y,z}; the sum is NOT one atom — it splits into a
    # univariate atom (exp(x)) and a product atom (y*z). The affine part (if any)
    # contributes no atom.
    m = dm.Model()
    x = m.continuous("x", lb=0.5, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    z = m.continuous("z", lb=1, ub=3)
    m.minimize(dm.exp(x) + y * z + 2 * x - 5)
    part = _atoms(m)
    assert part.kinds.get("univariate", 0) == 1
    assert part.kinds.get("product", 0) == 1


def test_pure_affine_has_no_atoms():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=3)
    y = m.continuous("y", lb=0, ub=3)
    m.minimize(2 * x - 3 * y + 4)
    part = _atoms(m)
    assert part.atoms == ()


def test_is_affine_and_support_helpers():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    dag = canonicalize(m if m.minimize(x + 2 * y) or True else m)
    aff = dag.cnode_of(m._objective.expression)
    assert is_affine(aff)
    assert var_support(aff) == frozenset({0, 1})


def test_atomize_is_deterministic():
    m = dm.Model()
    x = m.continuous("x", lb=0.5, ub=3)
    y = m.continuous("y", lb=0.5, ub=3)
    m.minimize(dm.exp(x) + x * y + dm.log(y))
    k1 = [(a.node.key, a.kind) for a in _atoms(m).atoms]
    k2 = [(a.node.key, a.kind) for a in _atoms(m).atoms]
    assert k1 == k2


# --------------------------------------------------------------------------- #
# constant-folding of pure-constant calls (issue #636, Finding 2)
# --------------------------------------------------------------------------- #
def test_constant_call_folds_to_const():
    m = dm.Model()
    m.continuous("z", lb=1, ub=3)
    node = canonicalize(dm.Model()).cnode_of(dm.sin(Constant(2.0)))
    assert node.kind == "const"
    assert abs(node.payload - float(np.sin(2.0))) < 1e-12


def test_constant_call_times_var_is_affine_no_atom():
    # sin(2.0)*z is constant*z = affine — NOT a spurious univariate atom.
    m = dm.Model()
    z = m.continuous("z", lb=1, ub=3)
    m.minimize(dm.sin(Constant(2.0)) * z)
    part = atomize(canonicalize(m))
    assert part.kinds.get("univariate", 0) == 0
    obj = canonicalize(m).cnode_of(m._objective.expression)
    assert is_affine(obj)


def test_constant_call_plus_var_is_affine():
    m = dm.Model()
    z = m.continuous("z", lb=1, ub=3)
    m.minimize(dm.exp(Constant(0.5)) + z)
    assert is_affine(canonicalize(m).cnode_of(m._objective.expression))


def test_genuine_monomials_still_atoms_after_collapse():
    # The single-factor collapse must not swallow real monomials/products.
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    m.minimize(x * x * y + 3 * x * x)  # product atom + univariate (x^2) atom
    kinds = atomize(canonicalize(m)).kinds
    assert kinds.get("product", 0) == 1
    assert kinds.get("univariate", 0) == 1


def test_out_of_domain_constant_call_not_folded_to_nan():
    # log(-1) is nan; folding must abstain (leave the call), never a nan const.
    node = canonicalize(dm.Model()).cnode_of(dm.log(Constant(-1.0)))
    assert node.kind != "const" or math.isfinite(node.payload)


def test_a_factor_before_an_entropy_stands_outside_of_it(monkeypatch):
    """``c * t * log(d * t)`` is ``c / d`` times ``(d t) log(d t)``, however it is written, and
    ``c * x * log(x / s)`` is ``c`` times ``x log(x / s)``: the same nodes."""
    m = dm.Model("entropy")
    x, y = m.continuous("x", lb=0, ub=5), m.continuous("y", lb=0, ub=5)
    u, s = x + 0.3 * y + 0.1, x + y

    def entropies(*bodies):
        for body in bodies:
            m.subject_to(body <= 1)
        roots = canonicalize(m).constraints[-len(bodies) :]
        return [(r.payload[0][0], r.children[0]) if r.kind == "sum" else (1.0, r) for r in roots]

    for t in (x, u):
        plain, *others = entropies(
            t * dm.log(t),
            1.2 * t * dm.log(t),
            t / 3 * dm.log(t),
            t * 1.2 * dm.log(t),
            -t * -dm.log(t),
        )
        assert plain[0] == 1.0 and plain[1].kind == "prod"
        assert all(node is plain[1] for _, node in others)
        assert [c for c, _ in others] == pytest.approx([1.2, 1 / 3, 1.2, 1.0], rel=1e-15)
    plain, other = entropies(x * dm.log(x / s), 2 * x * dm.log(x / s))
    assert other[1] is plain[1] and other[0] == 2.0
    # Another constant or another variable is no multiple.
    for body in ((1.2 * x + 0.5) * dm.log(x + 0.5), 1.2 * u * dm.log(u + 1e-9), 2 * x * dm.log(y)):
        ((c, node),) = entropies(body)
        log = next(ch for ch in node.children if ch.kind == "call")
        assert all(ch is not log.children[0] for ch in node.children)
    # Nor is a sum with one coefficient in its last place off.
    for near in (math.nextafter(0.3, 0.0), math.nextafter(0.3, 1.0)):
        for t in (x + near * y + 0.1, 49 * x + 49 * near * y + 4.9):
            ((_, node),) = entropies(t * dm.log(u))
            log = next(ch for ch in node.children if ch.kind == "call")
            assert all(ch is not log.children[0] for ch in node.children)
    # The factor may be on either side.
    for d in (3.0, 0.7, 49.0, 1.1):
        for t, log in ((u, dm.log(d * u)), (u, dm.log(u / d)), (d * u, dm.log(u))):
            ((_, node),) = entropies(t * log)
            log = next(ch for ch in node.children if ch.kind == "call")
            assert any(ch is log.children[0] for ch in node.children), (d, node.key)
    monkeypatch.setenv("DISCOPT_ENTROPY_FORMS", "0")
    plain, other = entropies(u * dm.log(u), 1.2 * u * dm.log(u))
    assert other[1] is not plain[1]
    monkeypatch.setenv("DISCOPT_ENTROPY_FORMS", "off")
    with pytest.raises(ValueError, match="DISCOPT_ENTROPY_FORMS"):
        entropies(1.2 * x * dm.log(x))
