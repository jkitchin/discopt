"""Relaxation builds honor the solve's deadline (QPLIB_3361 / QPLIB_3709).

Both instances are dense nonconvex QPs (3361: 1024 vars, 163,680 products;
3709: 600 vars, 165,300 products) that ran 103-119 s on a 60 s limit and past
590 s on a 30 s one. Two causes, both covered here:

* every relaxation build was one uninterruptible walk of the objective
  (``build_deadline`` only truncates *constraint* rows), so a build started near
  the deadline outlived it. ``abort_deadline`` makes the walk itself poll, and a
  caller with a sound way to go without the relaxation (a node reported
  bound-less, a declined incremental structure or native spec) passes it;
* under the default-on perspective-OA gate every bilinear ``x_i * x_j`` was
  lift-eligible, so each paid a DCP walk plus up to 64 interval-Hessian walks to
  reach the only possible verdict (its Hessian ``[[0,1],[1,0]]`` is indefinite on
  every box). That is bound-neutral to skip, and asserted so below.
"""

from __future__ import annotations

import time
import types

import discopt._relax.incremental_mccormick as IM
import discopt._relax.lp_spatial_bb as LSB
import discopt._relax.milp_relaxation as MR
import discopt._relax.uniform_relax as U
import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.canonical_expr import var_support
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._relax.term_classifier import classify_nonlinear_terms


def _dense_qp(n: int = 24, seed: int = 0) -> dm.Model:
    """A small dense nonconvex box QP: the QPLIB_3361/3709 class in miniature."""
    rng = np.random.default_rng(seed)
    Q = rng.integers(-5, 6, size=(n, n)).astype(float)
    m = dm.Model("dense_qp")
    # Scalar variables, as the QPLIB reader builds them (the native spec's scope).
    x = [m.continuous(f"x{i}", lb=0.0, ub=1.0) for i in range(n)]
    m.minimize(sum(Q[i, j] * x[i] * x[j] for i in range(n) for j in range(i + 1, n)))
    m.subject_to(sum(x) <= n / 2)
    return m


def _arrays(rel):
    milp = rel.model
    return [np.asarray(milp._A_ub.toarray()), np.asarray(milp._b_ub), np.asarray(milp._c)]


def _frozen_clock(monkeypatch, module) -> None:
    """Freeze ``module``'s own clock at 0 so its entry check passes while the
    relaxation builder, on the real clock, sees an already-spent deadline of 1.0."""
    monkeypatch.setattr(module, "time", types.SimpleNamespace(perf_counter=lambda: 0.0))
    assert time.perf_counter() > 1.0


def test_past_abort_deadline_raises_inside_canonicalization_and_caches_nothing():
    m = _dense_qp()
    with pytest.raises(U.RelaxationBuildAborted, match="canonicalization"):
        U.build_uniform_relaxation(m, abort_deadline=time.perf_counter() - 1.0)
    assert U._ANALYSIS_ATTR not in m.__dict__  # the partial DAG was discarded
    U.build_uniform_relaxation(m)  # and a later unbudgeted build still succeeds


def test_past_abort_deadline_raises_inside_the_walk():
    m = _dense_qp()
    U._get_analysis_cache(m)  # warm: the abort must come from the relaxation walk
    # The walk's first poll is either its own stride or the objective's DCP check (#1757).
    with pytest.raises(U.RelaxationBuildAborted, match="node relaxations|DCP check"):
        U.build_uniform_relaxation(m, abort_deadline=time.perf_counter() - 1.0)


def test_unspent_abort_deadline_is_byte_identical():
    m = _dense_qp()
    base = _arrays(U.build_uniform_relaxation(m))
    timed = _arrays(U.build_uniform_relaxation(m, abort_deadline=time.perf_counter() + 3600.0))
    assert len(base) == len(timed) == 3
    for a, b in zip(base, timed):
        assert np.array_equal(a, b)


def test_cold_node_bound_declines_as_unresolved(monkeypatch):
    m = _dense_qp()
    terms = classify_nonlinear_terms(m)
    lb, ub = np.zeros(24), np.ones(24)
    assert LSB._relax_bound(m, terms, lb, ub) is not None  # in-budget: a bound
    _frozen_clock(monkeypatch, LSB)
    assert LSB._relax_bound(m, terms, lb, ub, deadline=1.0) is None


def test_incremental_structure_declines(monkeypatch):
    m = _dense_qp()
    terms = classify_nonlinear_terms(m)
    _frozen_clock(monkeypatch, IM)
    inc = IM.IncrementalMcCormickLP(m, terms, deadline=1.0)
    assert inc.decline_reason is not None
    assert inc.decline_reason.startswith("RelaxationBuildAborted")


def test_native_spec_declines_past_deadline():
    m = _dense_qp()
    box = (np.zeros(24), np.ones(24))
    assert build_spatial_kernel_spec(m, bounds=box) is not None  # in scope
    assert build_spatial_kernel_spec(m, bounds=box, deadline=time.perf_counter() - 1.0) is None


def test_bilinear_products_skip_the_curvature_certificate(monkeypatch):
    assert U.perspective_oa_enabled()  # the default that made every product eligible
    calls = []
    orig = MR._multivar_box_curvature

    def counting(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(MR, "_multivar_box_curvature", counting)
    m = _dense_qp()
    U.build_uniform_relaxation(m)
    # Only the objective sum may reach the certificate; none of its 276 products.
    assert len(calls) <= 1


def test_bilinear_skip_is_bound_neutral(monkeypatch):
    m = _dense_qp()
    skipped = _arrays(U.build_uniform_relaxation(m))
    orig = U._Builder._lift_eligible

    def legacy(self, node):
        # The pre-fix gate: every product lift-eligible under perspective OA.
        if node.kind == "prod" and U._perspective_oa_active():
            return len(var_support(node)) >= 2
        return orig(self, node)

    monkeypatch.setattr(U._Builder, "_lift_eligible", legacy)
    m2 = _dense_qp()  # a fresh model: no shared analysis cache with ``m``
    legacy_arrays = _arrays(U.build_uniform_relaxation(m2))
    assert len(skipped) == len(legacy_arrays) == 3
    for a, b in zip(skipped, legacy_arrays):
        assert np.array_equal(a, b)


def test_armed_classification_polls_through_its_warm_walks(monkeypatch):
    """#1757: before classifying, ``_classify_subtree`` warms two memo walks over the
    whole DAG, which never ticked the deadline; on QPLIB_2880's 176,410-product
    objective sum the stack sat in them 20 s past an armed abort. A deadline already
    past must surface in the warm walks, before the first node is classified."""
    import discopt._relax.convexity.rules as R
    from discopt._relax.convexity import classify_expr

    classified = []
    orig = R._classify_node
    monkeypatch.setattr(R, "_classify_node", lambda *a, **k: classified.append(1) or orig(*a, **k))
    m = _dense_qp(n=80)  # 3,160 products: well over one check stride of nodes
    obj = m._objective.expression
    counter = [0]
    armed = {R._DEADLINE_KEY: time.perf_counter() - 1.0, R._VISIT_COUNT_KEY: counter}
    with pytest.raises(R.ConvexityBudgetExceeded):
        classify_expr(obj, m, armed)
    assert counter[0] >= R._DEADLINE_CHECK_STRIDE  # §6: the poll fired
    assert classified == []  # ... inside the warm walks, not the classification after
    classify_expr(obj, m)  # unarmed: the same expression still classifies
    assert classified  # and that path does reach the per-node classifier


def test_dcp_expiry_is_the_build_abort(monkeypatch):
    """The builder arms ``classify_expr`` with its own abort deadline and reports the
    expiry as ``RelaxationBuildAborted``; unarmed, it passes no deadline at all."""
    import discopt._relax.convexity as C
    from discopt._relax.convexity.rules import _DEADLINE_KEY, ConvexityBudgetExceeded

    seen = []

    def expiring(expr, model, _cache=None):
        seen.append(None if _cache is None else _cache.get(_DEADLINE_KEY))
        if _cache is not None:
            raise ConvexityBudgetExceeded("test expiry")
        return orig(expr, model, _cache)

    orig = C.classify_expr
    monkeypatch.setattr(C, "classify_expr", expiring)

    def model():
        # #2394: a sum of only distinct-variable products is no longer sent to the
        # DCP check at all (constant indefinite Hessian), so ``_dense_qp``'s
        # objective alone never reaches it. One square keeps the objective on the
        # DCP path this test probes.
        m = _dense_qp()
        x0 = m._variables[0]
        m.minimize(m._objective.expression + x0 * x0)
        return m

    U.build_uniform_relaxation(model())
    assert seen and all(d is None for d in seen)  # §6: the DCP check ran, unarmed
    seen.clear()
    dl = time.perf_counter() + 3600.0
    with pytest.raises(U.RelaxationBuildAborted, match="DCP check"):
        U.build_uniform_relaxation(model(), abort_deadline=dl)
    assert seen == [dl]


def test_linear_equality_rlt_polls_the_abort_deadline(monkeypatch):
    """#2492: the RLT passes add rows outside ``rep``, so the one check before them
    could not stop a long pass (nd_netgen-3000-1-1-b-b-ns_7: 16 s past a 4.5 s abort
    deadline in the linear-equality pass). The deadline here passes only once that
    pass has started, so the abort must come from inside it."""
    m = dm.Model("lineq_rlt")
    x = [m.continuous(f"x{i}", lb=0.0, ub=2.0) for i in range(6)]
    m.minimize(x[0] * x[1] - x[2] * x[3] + x[4] * x[5])
    m.subject_to(x[0] + x[1] + x[2] == 2.0)
    m.subject_to(x[3] + x[4] - x[5] == 1.0)
    in_pass = {"on": False}
    clock = types.SimpleNamespace(perf_counter=lambda: 10.0 if in_pass["on"] else 0.0)
    orig = U._emit_linear_equality_rlt

    def entered(ctx, model):
        in_pass["on"] = True
        return orig(ctx, model)

    monkeypatch.setattr(U, "time", clock)
    monkeypatch.setattr(U, "_ABORT_POLL_STRIDE", 1)
    monkeypatch.setattr(U, "_emit_linear_equality_rlt", entered)
    # Unspent through the base build: the relaxation exists without the RLT pass.
    with pytest.raises(U.RelaxationBuildAborted, match="linear-equality RLT"):
        U.build_uniform_relaxation(m, rlt_lineq=True, abort_deadline=5.0)
    in_pass["on"] = False
    monkeypatch.setattr(U, "_emit_linear_equality_rlt", orig)
    U.build_uniform_relaxation(m, rlt_lineq=True, abort_deadline=5.0)  # in budget: builds
