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


def test_split_carries_solve_clocks():
    m = _trilinear()
    m._solve_deadline = time.perf_counter() - 1.0
    m._convexity_time_budget = 3.5
    out = split_multilinear_products(m, *_box(m))
    assert out is not None
    sm = out[0]
    assert sm is not m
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


def test_solve_hands_kernel_a_split_model_with_deadline():
    import discopt.solver as S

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
