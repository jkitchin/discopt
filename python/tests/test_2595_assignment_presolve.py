"""#2595: the LP dive refutes each integer assignment on the kernel spec presolved
for that assignment's box -- duplicate terms and products merged, rows the box
implies dropped -- and falls back to the full spec when the presolve returns
nothing."""

from __future__ import annotations

import collections

import numpy as np
import pytest
from discopt import Model
from discopt import _lp_dive as LD
from discopt._relax.spatial_presolve import presolve_spec

pytestmark = pytest.mark.requires_highs


def _spec(m: Model) -> dict:
    from discopt._relax.spatial_producer import build_spatial_kernel_spec
    from discopt._repr_cache import readonly_model_repr
    from discopt.heuristics import _box

    lb, ub = (np.asarray(v, float) for v in _box(m))
    fl, fu = readonly_model_repr(m).propagate_box(lb, ub, 10_000)
    spec = build_spatial_kernel_spec(m, bounds=(np.asarray(fl, float), np.asarray(fu, float)))
    assert spec is not None, "the kernel producer must take the test model"
    return {k: v for k, v in spec.items() if not k.startswith("meta_")}


def _dup_model() -> Model:
    """``a == b`` is a doubleton the presolve aggregates; it turns ``a*a`` and
    ``b*b`` into two copies of one square, and ``a*c`` and ``b*c`` into two copies
    of one product. ``x + y <= 10`` is implied by the box."""
    m = Model("assignment_presolve_dups")
    a = m.continuous("a", lb=0.0, ub=2.0)
    b = m.continuous("b", lb=0.0, ub=2.0)
    c = m.continuous("c", lb=0.5, ub=2.0)
    x = m.continuous("x", lb=0.0, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=2.0)
    m.subject_to(a - b == 0.0)
    m.subject_to(a * a + b * b + x <= 3.0)
    m.subject_to(a * c - b * c + y >= 0.5)
    m.subject_to(x + y <= 10.0)
    m.subject_to(x * y >= 0.1)
    m.minimize(x + y + a)
    return m


def _term_keys(spec: dict) -> list:
    kind = np.asarray(spec["term_kind"], int)
    ti = np.asarray(spec["term_i"], int)
    tj = np.asarray(spec["term_j"], int)
    return [
        (int(kind[t]), tuple(sorted((int(ti[t]), int(tj[t])))) if kind[t] == 0 else int(ti[t]))
        for t in range(kind.size)
    ]


def test_merge_duplicates_merges_terms_that_aggregation_made_equal():
    """Without the merge, aggregation leaves terms that state the same function of
    the same input; with it, each such group keeps one term and the presolve
    reports the merge. The merge only removes columns, never adds them."""
    spec = _spec(_dup_model())
    plain = presolve_spec(dict(spec))
    merged = presolve_spec(dict(spec), merge_duplicates=True)
    assert plain is not None and merged is not None
    dup_plain = sum(n - 1 for n in collections.Counter(_term_keys(plain[0])).values())
    dup_merged = sum(n - 1 for n in collections.Counter(_term_keys(merged[0])).values())
    stats = merged[2]["stats"]
    assert dup_plain >= 1, "the model must leave a duplicate term without the merge"
    assert dup_merged == 0
    assert stats.get("duplicate_term_merged", 0) + stats.get("duplicate_blf_merged", 0) >= 1
    assert merged[2]["n_cols_after"] < plain[2]["n_cols_after"]


def test_drop_implied_rows_drops_only_rows_the_box_implies():
    """``x + y <= 10`` over ``x, y in [0, 2]`` is implied and goes with the flag;
    without it every linear row stays. A row the box does not imply stays either way."""
    spec = _spec(_dup_model())
    kept = presolve_spec(dict(spec))
    dropped = presolve_spec(dict(spec), drop_implied_rows=True)
    assert kept is not None and dropped is not None
    assert dropped[2]["stats"].get("rows_implied_dropped", 0) >= 1
    assert kept[2]["stats"].get("rows_implied_dropped", 0) == 0
    assert dropped[2]["n_rows_after"] < kept[2]["n_rows_after"]
    # Every row left is still binding somewhere in the box: its largest activity
    # over the box exceeds its right-hand side.
    red = dropped[0]
    ptr = np.asarray(red["fixed_row_ptr"], int)
    cols = np.asarray(red["fixed_cols"], int)
    cf = np.asarray(red["fixed_coeffs"], float)
    lo = np.asarray(red["global_lo"], float)
    hi = np.asarray(red["global_hi"], float)
    rhs = np.asarray(red["fixed_rhs"], float)
    checked = 0
    for r in range(rhs.size):
        s, e = ptr[r], ptr[r + 1]
        top = sum(a * (hi[k] if a > 0 else lo[k]) for k, a in zip(cols[s:e], cf[s:e]))
        assert top > rhs[r] - 1e-9 * (1.0 + abs(rhs[r]))
        checked += 1
    assert checked > 0


def _assignment_model() -> Model:
    """``x * x == y`` with ``y`` integer in [3, 10] and ``x`` in [0, 2.5]: ``y = 4``
    is feasible (``x = 2``), ``y = 8`` is not (``x = 2.83``)."""
    m = Model("assignment_presolve_refute")
    x = m.continuous("x", lb=0.0, ub=2.5)
    y = m.integer("y", lb=3, ub=10)
    w = m.continuous("w", lb=-5.0, ub=5.0)
    u = m.continuous("u", lb=-5.0, ub=5.0)
    m.subject_to(x * x == y)
    m.subject_to(w - x == 0.5)
    m.subject_to(u + w == 1.0)
    m.subject_to(u * u + w * w <= 20.0)
    m.minimize((x - 2.2) ** 2 + 0.1 * u)
    return m


def _assignment_box(eng: LD._KernelNodeLP, m: Model, y: float):
    from discopt.heuristics import _int_mask

    lo, hi = eng.lo0.copy(), eng.hi0.copy()
    im = np.flatnonzero(_int_mask(m))
    lo[im] = y
    hi[im] = y
    return lo, hi


def _kernel_engine(m: Model) -> LD._KernelNodeLP:
    from discopt._optional_highs import require_highspy
    from discopt._repr_cache import readonly_model_repr
    from discopt.heuristics import _box

    hs = require_highspy("test")
    lb, ub = (np.asarray(v, float) for v in _box(m))
    fl, fu = readonly_model_repr(m).propagate_box(lb, ub, 10_000)
    eng = LD.make_node_lp(m, hs, np.asarray(fl, float), np.asarray(fu, float), {})
    assert type(eng) is LD._KernelNodeLP, "the kernel producer must take the test model"
    return eng


def test_refute_assignment_presolves_and_keeps_the_feasible_assignment(monkeypatch):
    """With the presolve on (the default), a feasible assignment is refuted on the
    reduced spec and is not refuted; an infeasible one is refuted. With
    ``DISCOPT_LP_DIVE_ASSIGNMENT_PRESOLVE=0`` the full spec is used and the verdicts
    are the same."""
    import time

    m = _assignment_model()
    eng = _kernel_engine(m)
    # Skip the quick full-spec stage so that the presolved path is what is tested.
    monkeypatch.setattr(LD, "_QUICK_REFUTE_NODES", 0)
    verdicts = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("DISCOPT_LP_DIVE_ASSIGNMENT_PRESOLVE", flag)
        for y in (4.0, 8.0):
            lo, hi = _assignment_box(eng, m, y)
            stats: dict = {}
            v, _ = LD.refute_assignment(eng, lo, hi, time.perf_counter() + 30.0, 500, stats)
            verdicts[(flag, y)] = v
            if flag == "0":
                assert not any(k.startswith("assignment_presolve") for k in stats), stats
    assert verdicts[("1", 4.0)] != "refuted"
    assert verdicts[("0", 4.0)] != "refuted"
    assert verdicts[("1", 8.0)] == "refuted"
    assert verdicts[("0", 8.0)] == "refuted"
    # The feasible assignment did go through the presolved spec.
    monkeypatch.setenv("DISCOPT_LP_DIVE_ASSIGNMENT_PRESOLVE", "1")
    lo, hi = _assignment_box(eng, m, 4.0)
    stats = {}
    LD.refute_assignment(eng, lo, hi, time.perf_counter() + 30.0, 500, stats)
    assert stats.get("assignment_presolved", 0) == 1, stats


def test_quick_stage_settles_easy_assignments_without_presolving(monkeypatch):
    """An assignment settled within ``_QUICK_REFUTE_NODES`` full-spec nodes is never
    presolved, and its verdict is the same as through the presolve."""
    import time

    m = _assignment_model()
    eng = _kernel_engine(m)
    monkeypatch.setenv("DISCOPT_LP_DIVE_ASSIGNMENT_PRESOLVE", "1")
    checked = 0
    default = LD._QUICK_REFUTE_NODES
    assert default > 0
    for y in (4.0, 8.0):
        verdicts = []
        for quick in (default, 0):
            monkeypatch.setattr(LD, "_QUICK_REFUTE_NODES", quick)
            lo, hi = _assignment_box(eng, m, y)
            stats: dict = {}
            v, _ = LD.refute_assignment(eng, lo, hi, time.perf_counter() + 30.0, 500, stats)
            verdicts.append(v)
            if quick:
                assert stats == {"assignment_quick": 1}, stats
                checked += 1
        assert (verdicts[0] == "refuted") == (verdicts[1] == "refuted"), (y, verdicts)
    assert checked == 2


def test_reduced_engine_uses_only_the_lifted_propagation():
    """The reduced engine has no model DAG to consult (its columns are renumbered):
    ``rep`` is ``None`` and ``propagate`` is the kernel's lifted FBBT."""
    from discopt._optional_highs import require_highspy

    spec = _spec(_dup_model())
    out = presolve_spec(dict(spec), merge_duplicates=True, drop_implied_rows=True)
    assert out is not None
    eng = LD._ReducedKernelNodeLP(require_highspy("test"), out[0])
    assert eng.rep is None
    pr = eng.propagate(eng.lo0.copy(), eng.hi0.copy())
    assert pr is not None
    live, lo, hi = eng.k.propagate(eng.lo0.copy(), eng.hi0.copy())
    assert live
    np.testing.assert_array_equal(pr[0], np.asarray(lo, float))
    np.testing.assert_array_equal(pr[1], np.asarray(hi, float))


def test_reduced_nlp_lifts_a_point_the_declared_model_accepts(monkeypatch):
    """``lp_dive`` completes an assignment on its substituted NLP (#2595): with ``y``
    fixed, ``y`` goes as a bound-fixed constant and ``w = x + 0.5`` is eliminated
    although ``w`` sits inside ``w * w`` (``nonlinear_affine``). The reduced NLP's
    point, lifted through the chain, passes ``verify_point`` on the declared model;
    ``DISCOPT_LP_DIVE_REDUCED_NLP=0`` declines."""
    from discopt._relax.primal_heuristics import _is_nlp_feasible
    from discopt.heuristics import (
        _backend,
        _box,
        _clipped_midpoint,
        _evaluator,
        _int_mask,
        _reduced_nlp,
    )
    from discopt.validation.feasibility import verify_point

    m = _assignment_model()
    sizes = [int(np.size(v.lb)) for v in m._variables]
    lo, hi = (np.asarray(v, float) for v in _box(m))
    im = np.flatnonzero(_int_mask(m))
    lo[im] = 4.0
    hi[im] = 4.0
    monkeypatch.setenv("DISCOPT_LP_DIVE_REDUCED_NLP", "0")
    assert _reduced_nlp(m, sizes, lo, hi, {}) is None
    monkeypatch.setenv("DISCOPT_LP_DIVE_REDUCED_NLP", "1")
    stats: dict = {}
    out = _reduced_nlp(m, sizes, lo, hi, stats)
    assert out is not None, stats
    red, chain = out
    n_red = sum(int(np.size(v.lb)) for v in red._variables)
    # y (bound-fixed), and w and u (doubletons, w inside w*w): x is what is left.
    assert n_red == 1, [v.name for v in red._variables]
    assert stats["reduced_nlp"] == 1
    # The declared model's box is untouched by the reduction.
    assert float(np.ravel(m._variables[1].lb)[0]) == 3.0
    res = _backend({})(_evaluator(red), _clipped_midpoint(red), options={})
    assert res is not None and _is_nlp_feasible(res)
    x = np.asarray(chain.postsolve(np.asarray(res.x, float).tolist()), dtype=np.float64)
    assert x.size == sum(sizes)
    assert verify_point(m, x).ok, x
    assert abs(x[0] - 2.0) < 1e-5 and x[1] == 4.0, x
