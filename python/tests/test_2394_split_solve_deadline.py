"""#2394: the multilinear split dropped the solve deadline.

``split_multilinear_products`` returns a new ``Model`` that the native kernel and
its root-bound fallback hold. It did not carry ``_solve_deadline``, so the
fallback's ``MccormickLPRelaxer`` built its incremental structure (one structure
build and six validation builds) with no deadline: on MINLPLib
``autocorr_bern55-41`` each build is 50-70 s, and ``Model.solve`` ran minutes past
``time_limit``. The fixes tested here: the split carries the solve's clocks, the
fallback passes its own grant to the relaxer, and the relaxer's composite-lift
probe build honours the relaxer's deadline.
"""

from __future__ import annotations

import time
from unittest.mock import patch

import discopt.modeling as dm
import numpy as np
from discopt._relax.incremental_mccormick import IncrementalMcCormickLP
from discopt._relax.mccormick_lp import MccormickLPRelaxer
from discopt._relax.model_utils import flat_variable_bounds
from discopt._relax.multilinear_split import split_multilinear_products


def _trilinear():
    m = dm.Model("trilinear")
    x, y, z = (m.continuous(n, lb=-1.0, ub=2.0) for n in "xyz")
    m.minimize(x * y * z + x + y - z)
    return m


def _box(m):
    lb, ub = flat_variable_bounds(m)
    return np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64)


def _structure_builds(model, **kw) -> int:
    full_build = IncrementalMcCormickLP._full_build
    with patch.object(
        IncrementalMcCormickLP, "_full_build", autospec=True, side_effect=full_build
    ) as fb:
        MccormickLPRelaxer(model, **kw)
    return fb.call_count


def test_split_model_takes_the_solve_clocks():
    # ``solve_model`` carries the clocks onto the split with ``_carry_solve_clocks``,
    # the helper every reformulation that returns a new model uses.
    from discopt.solver import _carry_solve_clocks

    m = _trilinear()
    m._solve_deadline = time.perf_counter() - 1.0
    m._convexity_time_budget = 3.5
    out = split_multilinear_products(m, *_box(m))
    assert out is not None
    sm = out[0]
    assert sm is not m
    _carry_solve_clocks(m, sm)
    assert sm._solve_deadline == m._solve_deadline
    assert sm._convexity_time_budget == 3.5
    # The deadline has passed: the relaxer on the split model builds nothing.
    assert _structure_builds(sm) == 0


def test_split_without_clocks_sets_none():
    m = _trilinear()
    sm = split_multilinear_products(m, *_box(m))[0]
    assert getattr(sm, "_solve_deadline", None) is None
    assert getattr(sm, "_convexity_time_budget", None) is None


def test_relaxer_deadline_argument_bounds_structure_builds():
    m = _trilinear()
    assert getattr(m, "_solve_deadline", None) is None
    assert _structure_builds(m) > 0  # the probe fires: builds happen with no deadline
    assert _structure_builds(m, deadline=time.perf_counter() - 1.0) == 0


def test_solve_hands_kernel_a_split_model_with_deadline(monkeypatch):
    import discopt.solver as S

    # An unconstrained multilinear box objective: the exact Boolean elimination
    # route would solve it before the path under test, so pin that route off.
    monkeypatch.setenv("DISCOPT_BOOLEAN_ELIMINATION", "0")

    seen: dict = {}
    kernel = S._try_native_spatial_kernel

    def spy(model, *args, **kwargs):
        seen["split"] = hasattr(model, "_mls_aux_spec")
        seen["deadline"] = getattr(model, "_solve_deadline", None)
        return kernel(model, *args, **kwargs)

    with patch.object(S, "_try_native_spatial_kernel", spy):
        _trilinear().solve(time_limit=5.0)
    assert seen["split"] is True
    assert seen["deadline"] is not None


def test_root_fallback_passes_its_grant_to_the_relaxer(monkeypatch):
    from discopt.solver import _root_relaxation_lower_bound

    deadlines: list = []
    real_init = MccormickLPRelaxer.__init__

    def spy(self, model, **kw):
        deadlines.append(kw.get("deadline"))
        real_init(self, model, **kw)

    monkeypatch.setattr(MccormickLPRelaxer, "__init__", spy)
    m = _trilinear()
    assert getattr(m, "_solve_deadline", None) is None
    lb, ub = _box(m)
    grant = 30.0
    t0 = time.perf_counter()
    bound = _root_relaxation_lower_bound(m, lb, ub, grant)
    t1 = time.perf_counter()
    assert deadlines, "the separated candidate's relaxer was never constructed"
    for d in deadlines:
        assert d is not None
        assert t0 + grant <= d <= t1 + grant
    assert bound is not None and np.isfinite(bound)


def test_composite_lift_probe_honours_relaxer_deadline():
    m = _trilinear()
    relaxer = MccormickLPRelaxer(m, build_incremental=False)
    past = time.perf_counter() - 1.0
    # An aborted probe answers "has a lift" (decline the fast path), uncached.
    assert relaxer._model_has_composite_lift(abort_deadline=past) is True
    assert relaxer._has_composite_lift_cache is None
    # With time, the probe completes and caches the real answer.
    assert relaxer._model_has_composite_lift() is False
    assert relaxer._has_composite_lift_cache is False


# -- per-term O(n_vars) work in the relaxation build (#2394) -------------------
#
# On the 33,265-column split of autocorr_bern55-41 one relaxation build took 402 s
# (two runs), 257 s of it in work linear in the column count repeated for every
# term: ``_flat_size`` summed every variable's size per ``interval_hessian`` call,
# ``_multivar_box_curvature`` rebuilt every variable's offset per certificate, and
# ``_try_convex_lift`` copied both full bound lists per node. With those cached the
# build is 116 s (two runs), with identical output.


def _wide_model(n_extra: int = 400):
    m = dm.Model("wide")
    x = m.continuous("x", lb=0.5, ub=2.0)
    y = m.continuous("y", lb=0.5, ub=2.0)
    pad = [m.continuous(f"p{i}", lb=0.0, ub=1.0) for i in range(n_extra)]
    m.subject_to(dm.exp(x + y) + x * y <= 30.0)
    m.minimize(x + y + sum(pad))
    return m, x, y


def _count_size_reads(fn):
    from discopt.modeling.core import Variable

    real = Variable.size
    count = [0]

    def fget(self):
        count[0] += 1
        return real.fget(self)

    with patch.object(Variable, "size", property(fget)):
        fn()
    return count[0]


def test_interval_hessian_does_not_walk_every_variable():
    from discopt._relax.convexity.interval_ad import interval_hessian

    m, x, y = _wide_model()
    expr = dm.exp(x + y) + x * y
    interval_hessian(expr, m, compact=True)  # warm the model's offset cache
    reads = _count_size_reads(lambda: interval_hessian(expr, m, compact=True))
    assert reads < 50, f"{reads} Variable.size reads for a 2-variable expression"


def test_box_curvature_does_not_walk_every_variable():
    from discopt._relax.milp_relaxation import _build_convexity_box, _multivar_box_curvature

    m, x, y = _wide_model()
    lb, ub = _box(m)
    cbox = _build_convexity_box(m, lb, ub)
    expr = x**2 + y**2 + 0.5 * x * y  # Hessian [[2, .5], [.5, 2]]: strictly diagonally dominant
    idxs = [0, 1]
    assert _multivar_box_curvature(expr, m, idxs, lb, ub, cbox) == "convex"
    reads = _count_size_reads(lambda: _multivar_box_curvature(expr, m, idxs, lb, ub, cbox))
    assert reads < 50, f"{reads} Variable.size reads for a 2-variable certificate"


def test_builder_shares_read_only_original_box():
    from discopt._relax.uniform_relax import _Builder, _get_analysis_cache

    m, _x, _y = _wide_model(n_extra=3)
    lb, ub = _box(m)
    b = _Builder(m, lb, ub, analysis=_get_analysis_cache(m))
    lo1, hi1 = b._orig_box_arrays((0, 1))
    lo2, hi2 = b._orig_box_arrays((0, 1))
    assert lo1 is lo2 and hi1 is hi2  # built once, shared
    assert not lo1.flags.writeable and not hi1.flags.writeable
    np.testing.assert_array_equal(lo1, lb)
    np.testing.assert_array_equal(hi1, ub)
    # A changed entry the caller reads forces a rebuild, so it is never stale.
    b.col_ub[1] = 1.5
    lo3, hi3 = b._orig_box_arrays((0, 1))
    assert hi3 is not hi1 and hi3[1] == 1.5


# -- curvature proofs that can only abstain (#2394) ----------------------------
#
# After the fixes above, the same build took 117 s, ~90 s of it proving (and
# failing to prove) curvature for the split's 33,209 rows ``w - x*y``. Such a sum
# has a constant, zero-diagonal, nonzero Hessian: indefinite on every box. Excluding
# it from the lift brought the build to 12 s with identical output; over the in-repo
# corpus the old path declined all 479 nodes the rule excludes.


def _proofs_in_build(m, box=None):
    import discopt._relax.milp_relaxation as MR
    from discopt._relax.uniform_relax import build_uniform_relaxation

    calls = [0]
    real = MR._multivar_box_curvature

    def counting(*a, **k):
        calls[0] += 1
        return real(*a, **k)

    with patch.object(MR, "_multivar_box_curvature", counting):
        build_uniform_relaxation(m, box=box or _box(m))
    return calls[0]


def _bilinear_row_model(x_lb=-1.0, x_ub=2.0, coef=-1.0):
    m = dm.Model("row")
    x = m.continuous("x", lb=x_lb, ub=x_ub)
    y = m.continuous("y", lb=-1.0, ub=2.0)
    w = m.continuous("w", lb=-10.0, ub=10.0)
    m.subject_to(w + coef * (x * y) == 0.0)
    m.minimize(w + x - y)
    return m


def test_bilinear_row_is_not_sent_to_the_curvature_proof():
    import discopt._relax.uniform_relax as U

    m = _bilinear_row_model()
    assert _proofs_in_build(m) == 0
    # The old path (rule off) did send it, and the proof abstained.
    with patch.object(U._Builder, "_constant_indefinite_sum", lambda self, n: False):
        assert _proofs_in_build(m) == 1


def test_bilinear_rule_keeps_the_cases_it_cannot_decide():
    import discopt._relax.uniform_relax as U

    seen: list[bool] = []
    real = U._Builder._constant_indefinite_sum

    def spy(self, node):
        out = real(self, node)
        seen.append(out)
        return out

    def verdicts(m, box=None):
        seen.clear()
        with patch.object(U._Builder, "_constant_indefinite_sum", spy):
            _proofs_in_build(m, box)
        return list(seen)

    assert verdicts(_bilinear_row_model()) == [True]
    # A coefficient within the certificate's tolerance: Gershgorin can pass.
    assert verdicts(_bilinear_row_model(coef=1e-12)) == [False]
    # A factor of zero width in the box: the product is affine there.
    m = _bilinear_row_model()
    lb, ub = _box(m)
    lb[0] = ub[0] = 1.0
    assert verdicts(m, (lb, ub)) == [False]
    # The Hessian of a square and a product decides it either way; another nonlinear term
    # is not the rule's.
    m = dm.Model("sq")
    x = m.continuous("x", lb=-1.0, ub=2.0)
    y = m.continuous("y", lb=-1.0, ub=2.0)
    m.subject_to(x * x + x * y <= 3.0)
    m.subject_to(x * x + x * y + y * y <= 5.0)
    m.subject_to(dm.exp(x) + x * y <= 9.0)
    m.minimize(x + y)
    assert verdicts(m) == [True, False, False]


def test_indefinite_probe_skips_refinement_with_the_same_verdict():
    from discopt._relax.convexity import interval_ad as IAD
    from discopt._relax.milp_relaxation import _build_convexity_box, _multivar_box_curvature

    m = dm.Model("indef")
    x = m.continuous("x", lb=0.5, ub=2.0)
    y = m.continuous("y", lb=0.5, ub=2.0)
    lb, ub = _box(m)
    cbox = _build_convexity_box(m, lb, ub)
    indefinite = dm.exp(x) * y - x * y * y  # not quadratic, indefinite on the box
    convex = x**2 + y**2 + 0.5 * x * y

    def run(expr, probe):
        calls = [0]
        real = IAD.interval_hessian

        def counting(*a, **k):
            calls[0] += 1
            return real(*a, **k)

        with patch.object(IAD, "interval_hessian", counting):
            v = _multivar_box_curvature(expr, m, [0, 1], lb, ub, cbox, indefinite_probe=probe)
        return v, calls[0]

    v_off, n_off = run(indefinite, False)
    v_on, n_on = run(indefinite, True)
    assert v_off is None and v_on is None
    assert n_on < n_off, (n_on, n_off)
    assert run(convex, True) == run(convex, False) == ("convex", 1)


# -- a long sum no longer exhausts the recursion limit (#2394) -----------------
#
# Building the relaxation of autocorr_bern25-06's multilinear split raised
# ``RecursionError`` in ``canonical_expr``: a sum written term by term is a
# left-folded chain of ``+`` nodes and canonicalization recursed about three frames
# per term. The spine is now walked with a loop; on the in-repo corpus and on
# autocorr_bern55-41 the relaxation is bit-identical to before.


def test_long_left_folded_sum_canonicalizes():
    from discopt._relax.canonical_expr import canonicalize

    m = dm.Model("long_sum")
    xs = [m.continuous(f"x{i}", lb=0.5, ub=2.0) for i in range(60)]
    terms = [xs[i] * xs[j] for i in range(60) for j in range(i + 1, 60) if (i + j) % 2 == 0]
    assert len(terms) >= 800
    obj = terms[0]
    for k, t in enumerate(terms[1:], 1):
        obj = obj - 0.5 * t if k % 3 == 0 else obj + t  # mixed + / -, scaled terms
    m.minimize(obj)
    dag = canonicalize(m)  # RecursionError before #2394
    root = dag.objective
    assert root.kind == "sum" and len(root.children) == len(terms)
    # The same terms as one flat sum canonicalize to the same node.
    flat = dm.Model("flat")
    ys = [flat.continuous(f"x{i}", lb=0.5, ub=2.0) for i in range(60)]
    fterms = [ys[i] * ys[j] for i in range(60) for j in range(i + 1, 60) if (i + j) % 2 == 0]
    coefs = [1.0] + [(-0.5 if k % 3 == 0 else 1.0) for k in range(1, len(fterms))]
    flat.minimize(dm.sum([c * t for c, t in zip(coefs, fterms)]))
    assert canonicalize(flat).objective.key == root.key


def test_additive_chain_reuses_partial_sums_soundly():
    """#2462 changed the contract: the walk no longer builds or memoizes each
    partial sum (that was O(n^2) on a long chain), only the chain's own root. A
    partial sum reused later is re-walked to the node a fresh walk builds."""
    from discopt._relax.canonical_expr import _Canonicalizer

    m = dm.Model("chain")
    a, b, c, d = (m.continuous(n, lb=1.0, ub=2.0) for n in "abcd")
    ab = a * b
    s1 = ab + c
    s2 = s1 - d
    s3 = s2 + a * d
    canon = _Canonicalizer(m)
    top = canon.canon(s3)
    assert id(s3) in canon._memo
    assert id(s1) not in canon._memo and id(s2) not in canon._memo
    assert canon.canon(s2).key == _Canonicalizer(m).canon(s2).key
    assert canon.canon(s1).key == _Canonicalizer(m).canon(s1).key
    assert top.kind == "sum"
