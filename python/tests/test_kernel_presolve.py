"""#2168 / #2430: the native spatial kernel's column-eliminating presolve.

``discopt._relax.spatial_presolve.presolve_spec`` rewrites a kernel spec into an
equivalent one with fewer free columns. These tests pin each reduction (issue items
a-d), check the expand/compress maps on planted feasible points and on the kernel's
own optima (item e), and, slow, the cstr entry (item f).
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from discopt import _rust
from discopt._relax.spatial_presolve import presolve_spec

INF = 1e20


def make_spec(lo, hi, rows, *, c=None, integ=None, terms=(), blfs=(), n_orig=None):
    """A kernel spec from readable pieces.

    ``rows``: ``(dict col->coef, rhs)`` meaning ``<=``; ``("eq", dict, rhs)`` adds both
    directions. ``terms``: dicts with ``kind, i, out`` and optionally ``j, p, coeff,
    cst``. ``blfs``: ``((A, a0), (B, b0), w)``.
    """
    n = len(lo)
    flat = []
    for r in rows:
        if r[0] == "eq":
            flat.append((r[1], r[2]))
            flat.append(({k: -a for k, a in r[1].items()}, -r[2]))
        else:
            flat.append(r)
    ptr, cols, coefs, rhs = [0], [], [], []
    for row, b in flat:
        for k, a in row.items():
            cols.append(k)
            coefs.append(a)
        rhs.append(b)
        ptr.append(len(cols))
    spec = dict(
        n_cols=n,
        n_orig=n if n_orig is None else n_orig,
        c=np.asarray(c if c is not None else np.zeros(n), dtype=np.float64),
        integrality=np.asarray(integ if integ is not None else np.zeros(n), dtype=np.int64),
        global_lo=np.asarray(lo, dtype=np.float64),
        global_hi=np.asarray(hi, dtype=np.float64),
        fixed_row_ptr=np.asarray(ptr, dtype=np.int64),
        fixed_cols=np.asarray(cols, dtype=np.int64),
        fixed_coeffs=np.asarray(coefs, dtype=np.float64),
        fixed_rhs=np.asarray(rhs, dtype=np.float64),
        term_kind=np.asarray([t["kind"] for t in terms], dtype=np.int64),
        term_i=np.asarray([t["i"] for t in terms], dtype=np.int64),
        term_j=np.asarray([t.get("j", -1) for t in terms], dtype=np.int64),
        term_out=np.asarray([t["out"] for t in terms], dtype=np.int64),
        term_p=np.asarray([t.get("p", 0) for t in terms], dtype=np.int64),
        term_coeff=np.asarray([t.get("coeff", 0.0) for t in terms], dtype=np.float64),
        term_cst=np.asarray([t.get("cst", 0.0) for t in terms], dtype=np.float64),
        obbt_candidates=np.arange(n, dtype=np.int64),
    )
    for s, idx in (("a", 0), ("b", 1)):
        p_, c_, co_, cs_ = [0], [], [], []
        for blf in blfs:
            form, c0 = blf[idx]
            for k, a in form.items():
                c_.append(k)
                co_.append(a)
            cs_.append(c0)
            p_.append(len(c_))
        spec[f"blf_{s}_ptr"] = np.asarray(p_, dtype=np.int64)
        spec[f"blf_{s}_cols"] = np.asarray(c_, dtype=np.int64)
        spec[f"blf_{s}_coeffs"] = np.asarray(co_, dtype=np.float64)
        spec[f"blf_{s}_const"] = np.asarray(cs_, dtype=np.float64)
    spec["blf_w"] = np.asarray([b[2] for b in blfs], dtype=np.int64)
    return spec


def residual(spec, x):
    """Max violation of ``spec``'s rows, box, term and BLF definitions at ``x``."""
    x = np.asarray(x, dtype=np.float64)
    v = 0.0
    ptr = spec["fixed_row_ptr"]
    for r in range(len(spec["fixed_rhs"])):
        s = sum(
            spec["fixed_coeffs"][q] * x[spec["fixed_cols"][q]] for q in range(ptr[r], ptr[r + 1])
        )
        v = max(v, s - spec["fixed_rhs"][r])
    v = max(v, float(np.max(spec["global_lo"] - x[: spec["n_cols"]], initial=0.0)))
    v = max(v, float(np.max(x[: spec["n_cols"]] - spec["global_hi"], initial=0.0)))
    for t in range(len(spec["term_kind"])):
        k, i, o = int(spec["term_kind"][t]), int(spec["term_i"][t]), int(spec["term_out"][t])
        p, a, b = int(spec["term_p"][t]), spec["term_coeff"][t], spec["term_cst"][t]
        if k == 0:
            f = x[i] * x[int(spec["term_j"][t])]
        elif k == 1:
            f = x[i] ** p
        elif k == 2:
            f = (a * x[i] + b) ** 2
        elif k == 3:
            f = np.sqrt(a * x[i] + b)
        else:
            f = (a * x[i] + b) ** p
        v = max(v, abs(x[o] - f))
    for t in range(len(spec["blf_w"])):
        vals = []
        for s in ("a", "b"):
            p0, p1 = spec[f"blf_{s}_ptr"][t], spec[f"blf_{s}_ptr"][t + 1]
            vals.append(
                spec[f"blf_{s}_const"][t]
                + sum(
                    spec[f"blf_{s}_coeffs"][q] * x[spec[f"blf_{s}_cols"][q]] for q in range(p0, p1)
                )
            )
        v = max(v, abs(x[int(spec["blf_w"][t])] - vals[0] * vals[1]))
    return float(v)


def _check_maps(spec, x_star, tol=1e-9, **kw):
    """``x_star`` (feasible in ``spec``) compressed is feasible in the reduced spec, and
    expanding it gives ``x_star`` back. Returns the presolve output."""
    assert residual(spec, x_star) <= tol, "the planted point is not feasible"
    out = presolve_spec(spec, **kw)
    assert out is not None
    red, expand, info = out
    y = info["compress"](x_star)
    assert residual(red, y) <= 1e-7, residual(red, y)
    np.testing.assert_allclose(expand(y), x_star, atol=1e-9)
    return out


def ri(info, j):
    """The reduced (compacted, #2430) index of original column ``j``."""
    keep = info["keep"].tolist()
    assert j in keep, f"column {j} was removed"
    return keep.index(j)


def _kernel(spec, **kw):
    return _rust.solve_spatial_tree_py(**spec, max_nodes=kw.pop("max_nodes", 20000), **kw)


def _same_optimum(spec, reduced, expand):
    """The kernel's optimum on ``spec`` equals the one on ``reduced``; the expanded
    reduced optimum is feasible in ``spec``."""
    r0, r1 = _kernel(spec), _kernel(reduced)
    assert r0["status"] == r1["status"] == "optimal", (r0["status"], r1["status"])
    assert r1["incumbent"] == pytest.approx(r0["incumbent"], abs=1e-5)
    x = expand(np.asarray(r1["incumbent_x"]))
    assert residual(spec, x) <= 1e-5
    assert float(spec["c"] @ x[: spec["n_cols"]]) == pytest.approx(r1["incumbent"], abs=1e-6)


# --- (a) a two-row identity aggregates away ------------------------------------------


def test_a_identity_pair_aggregates_and_expands():
    # x0 = x1 (two rows), x0 + x2 <= 3, min -x1 - x2 ; x2 in [0, 2]
    spec = make_spec(
        [0, 0, 0],
        [5, 5, 2],
        [("eq", {0: 1.0, 1: -1.0}, 0.0), ({0: 1.0, 2: 1.0}, 3.0)],
        c=[0.0, -1.0, -1.0],
    )
    red, expand, info = _check_maps(spec, np.array([1.0, 1.0, 2.0]))
    # x1 carries the objective, so x0 is the one eliminated
    assert info["eliminated"] == [0]
    # #2430: the eliminated column is gone from the index space, not boxed at [0, 0]
    assert info["keep"].tolist() == [1, 2] and red["n_cols"] == 2 and red["n_orig"] == 2
    assert red["obbt_candidates"].tolist() == [0, 1]
    np.testing.assert_allclose(expand(np.array([2.5, 0.5])), [2.5, 2.5, 0.5])
    _same_optimum(spec, red, expand)


# --- (b) negated binary; x_j = x_k + 1 into a square and a BLF side ----------------------


def test_b_negated_binary_and_affine_inputs():
    # cols: 0 y, 1 y' (binaries, y + y' = 1), 2 x, 3 z (x = z + 1), 4 s = x^2,
    # 5 w = (x + y') * z
    lo = [0, 0, -INF, -2, 0, -INF]
    hi = [1, 1, INF, 2, 30, INF]
    spec = make_spec(
        lo,
        hi,
        [
            ("eq", {0: 1.0, 1: 1.0}, 1.0),
            ("eq", {2: 1.0, 3: -1.0}, 1.0),
            ({5: -1.0, 4: 0.1}, 2.0),
            ({3: 1.0, 1: 1.0}, 2.0),
        ],
        c=[0.3, 0.0, 0.0, 0.1, 1.0, -1.0],  # z carries the objective, so x goes
        integ=[1, 1, 0, 0, 0, 0],
        terms=[dict(kind=1, i=2, out=4, p=2)],
        blfs=[(({2: 1.0, 1: 1.0}, 0.0), ({3: 1.0}, 0.0), 5)],
        n_orig=4,
    )
    z = 0.5
    x_star = np.array([1.0, 0.0, z + 1, z, (z + 1) ** 2, (z + 1) * z])
    red, expand, info = _check_maps(spec, x_star)
    assert set(info["eliminated"]) == {1, 2}
    # the square of an affine input is an affine square of the representative
    (t,) = range(len(red["term_kind"]))
    assert int(red["term_kind"][t]) == 2 and int(red["term_i"][t]) == ri(info, 3)
    assert red["term_coeff"][t] == 1.0 and red["term_cst"][t] == 1.0
    # y' = 1 - y and x = z + 1 inside the BLF side: z + 1 + 1 - y = z - y + 2
    a_cols = red["blf_a_cols"][red["blf_a_ptr"][0] : red["blf_a_ptr"][1]].tolist()
    a_coef = red["blf_a_coeffs"][red["blf_a_ptr"][0] : red["blf_a_ptr"][1]].tolist()
    assert dict(zip(a_cols, a_coef)) == {ri(info, 0): -1.0, ri(info, 3): 1.0}
    assert red["blf_a_const"][0] == 2.0
    assert red["integrality"][ri(info, 0)] == 1
    assert red["n_orig"] == 2  # y and z survive of the four originals
    _same_optimum(spec, red, expand)


# --- (c) output / output pairs -----------------------------------------------------------


@pytest.mark.parametrize("scale, rhs", [(-1.0, 0.0), (-1.0, 1.0), (2.0, 0.0)])
def test_c_output_pair_negates_only_without_offset(scale, rhs):
    # w1 = x0 x1, w2 = x2 x3, w1 + scale * w2 = rhs
    lo, hi = [-2, -2, -2, -2, -INF, -INF], [2, 2, 2, 2, INF, INF]
    spec = make_spec(
        lo,
        hi,
        [("eq", {4: 1.0, 5: scale}, rhs), ({0: 1.0, 2: 1.0}, 3.0)],
        c=[0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
        terms=[dict(kind=0, i=0, j=1, out=4), dict(kind=0, i=2, j=3, out=5)],
        n_orig=4,
    )
    out = presolve_spec(spec)
    if rhs != 0.0 or scale != -1.0:
        # w1 = w2 + 1 (an offset), or w1 = -2 w2 (#2430: a scaled pair is not
        # aggregated): neither output is eliminated, nothing else reduces
        assert out is None
        return
    x2, x3 = 1.0, 1.5
    w2 = x2 * x3
    w1 = w2
    x0 = 2.0
    x_star = np.array([x0, w1 / x0, x2, x3, w1, w2])
    red, expand, info = _check_maps(spec, x_star)
    assert info["eliminated"] == [4]  # w2 carries the objective and survives
    assert len(red["term_kind"]) == 1 and len(red["blf_w"]) == 1
    assert int(red["blf_w"][0]) == ri(info, 5)  # x0 x1 is now a product onto w2
    assert red["blf_a_coeffs"][0] == 1.0
    _same_optimum(spec, red, expand)


# --- (d) a product with a fixed factor is linearised --------------------------------------


def test_d_fixed_factor_linearises_product():
    # x0 fixed at 3 by its box, w = x0 * x1 (kind 0) and w = (x0 - 1) * x2 (BLF), w <= 4
    lo, hi = [3, -5, -5, -INF, -INF], [3, 5, 5, INF, INF]
    spec = make_spec(
        lo,
        hi,
        [({3: 1.0}, 4.0), ({4: 1.0, 1: 1.0}, 1.0)],
        c=[0.0, -1.0, 0.0, 0.0, -1.0],
        terms=[dict(kind=0, i=0, j=1, out=3)],
        blfs=[(({0: 1.0}, -1.0), ({2: 1.0}, 0.0), 4)],
        n_orig=3,
    )
    x_star = np.array([3.0, 1.0, -0.5, 3.0, -1.0])
    red, expand, info = _check_maps(spec, x_star)
    assert len(red["term_kind"]) == 0 and len(red["blf_w"]) == 0
    assert info["stats"]["product_linearised"] == 2
    # w = 3 x1 and w' = 2 x2 are scaled pairs, kept as rows (#2430)
    assert info["stats"].get("aggregated", 0) == 0
    assert info["stats"]["doubleton_skipped_scaled"] >= 2
    _same_optimum(spec, red, expand)


def test_fixed_term_input_fixes_output():
    # x0 fixed at 2, s = x0^3 (kind 1), r = sqrt(2 x0 + 5) (kind 3); min x1 + s + r
    spec = make_spec(
        [2, 0, -INF, -INF],
        [2, 1, INF, INF],
        [({1: -1.0}, 0.0)],
        c=[0.0, 1.0, 1.0, 1.0],
        terms=[dict(kind=1, i=0, out=2, p=3), dict(kind=3, i=0, out=3, coeff=2.0, cst=5.0)],
        n_orig=2,
    )
    red, expand, info = _check_maps(spec, np.array([2.0, 0.0, 8.0, 3.0]))
    assert len(red["term_kind"]) == 0
    # the fixed outputs carry objective coefficients, so compaction keeps them; the
    # fixed input x0 has none and occurs nowhere any more, so it is removed (#2430)
    assert info["keep"].tolist() == [1, 2, 3]
    assert red["global_lo"][ri(info, 2)] == red["global_hi"][ri(info, 2)] == 8.0
    assert red["global_lo"][ri(info, 3)] == red["global_hi"][ri(info, 3)] == 3.0
    np.testing.assert_allclose(expand(np.array([0.0, 8.0, 3.0]))[0], 2.0)


def test_integer_aggregation_needs_integral_offset():
    # y integer (carries the objective), x continuous, y = 3 - x: y may not be
    # eliminated (objective with an offset); x may, and its representative y keeps
    # its integrality
    spec = make_spec(
        [0, 0],
        [10, 10],
        [("eq", {0: 1.0, 1: 1.0}, 3.0)],
        c=[1.0, 0.0],
        integ=[1, 0],
    )
    red, expand, info = _check_maps(spec, np.array([1.0, 2.0]))
    assert info["eliminated"] == [1]
    assert red["integrality"][ri(info, 0)] == 1 and red["global_hi"][ri(info, 0)] == 3.0
    # y integer, x continuous, y = x + 0.5: y cannot go (non-integral offset) and x
    # cannot go either (it carries the objective with an offset)
    spec2 = make_spec(
        [0, 0], [10, 10], [("eq", {0: 1.0, 1: -1.0}, 0.5)], c=[0.0, 1.0], integ=[1, 0]
    )
    assert presolve_spec(spec2) is None
    # y = 2 x: a scaled pair is not aggregated (#2430)
    spec3 = make_spec(
        [0, 0], [10, 10], [("eq", {0: 1.0, 1: -2.0}, 0.0)], c=[1.0, 0.0], integ=[1, 0]
    )
    assert presolve_spec(spec3) is None


def test_inconsistent_spec_declines():
    # x0 = x1 + 5 with both boxes [0, 1]: aggregation empties the box
    spec = make_spec([0, 0], [1, 1], [("eq", {0: 1.0, 1: -1.0}, 5.0)])
    assert presolve_spec(spec) is None


def test_eliminated_columns_have_no_occurrence():
    spec = make_spec(
        [0, 0, 0, -INF],
        [4, 4, 4, INF],
        [("eq", {0: 1.0, 1: -1.0}, 0.0), ("eq", {1: 1.0, 2: -1.0}, 0.0)],
        c=[0.0, 0.0, 0.0, 1.0],
        terms=[dict(kind=0, i=0, j=2, out=3)],
        n_orig=3,
    )
    red, expand, info = _check_maps(spec, np.array([2.0, 2.0, 2.0, 4.0]))
    dead = set(info["eliminated"])
    assert len(dead) == 2
    assert not dead & set(info["keep"].tolist())  # #2430: compacted away
    used = set(red["fixed_cols"].tolist()) | set(red["term_i"].tolist())
    used |= set(red["term_out"].tolist()) | set(red["blf_w"].tolist())
    used |= set(red["blf_a_cols"].tolist()) | set(red["blf_b_cols"].tolist())
    assert used <= set(range(red["n_cols"]))
    # x0 x2 with x0 = x2 = x1 is the square of the survivor
    assert len(red["blf_w"]) == 1
    _same_optimum(spec, red, expand)


# --- #2171 review: cascading fixings, exact pairs, the sqrt domain, hook points ---------


def test_cascading_fix_through_a_term_chain():
    """``x * x**2`` (kind 1 then kind 0 on its output) with ``x`` fixed: fixing ``x``
    fixes ``w1 = x**2``, whose substitution pops the product and linearises it while
    ``x`` is still being substituted. Recursing from inside that loop raised
    ``KeyError`` (#2171 review); the fixing is now queued."""
    from discopt._relax.spatial_presolve import _Problem

    spec = make_spec(
        [-3, 0, -INF],
        [3, 9, INF],
        [({2: 1.0}, 50.0)],
        c=[0.0, 0.0, 1.0],
        terms=[dict(kind=1, i=0, out=1, p=2), dict(kind=0, i=0, j=1, out=2)],
        n_orig=1,
    )
    prob = _Problem(spec)
    prob.fix(0, 2.0)
    assert prob.lo[1] == prob.hi[1] == 4.0
    assert not prob.terms
    assert not prob.col_rows.get(0) and not prob.col_rows.get(1)
    # through presolve_spec, with the box fixing x
    spec["global_lo"][0] = spec["global_hi"][0] = 2.0
    red, expand, info = _check_maps(spec, np.array([2.0, 4.0, 8.0]))
    assert info["keep"].tolist() == [2]  # x and x**2 are fixed and occur nowhere
    assert red["global_lo"][0] == red["global_hi"][0] == 8.0
    _same_optimum(spec, red, expand)


def test_cascading_fix_through_a_blf_chain():
    """The BLF variant: ``w1 = x * x`` and ``w2 = (x + 1) * w1`` as BLFs, ``x`` fixed:
    both sides of the second become constant only after the first fixes ``w1``."""
    from discopt._relax.spatial_presolve import _Problem

    spec = make_spec(
        [-3, 0, -INF],
        [3, 9, INF],
        [({2: 1.0}, 50.0)],
        c=[0.0, 0.0, 1.0],
        blfs=[
            (({0: 1.0}, 0.0), ({0: 1.0}, 0.0), 1),
            (({0: 1.0}, 1.0), ({1: 1.0}, 0.0), 2),
        ],
        n_orig=1,
    )
    prob = _Problem(spec)
    prob.fix(0, 2.0)
    assert prob.lo[1] == prob.hi[1] == 4.0
    assert not prob.blfs
    spec["global_lo"][0] = spec["global_hi"][0] = 2.0
    red, expand, info = _check_maps(spec, np.array([2.0, 4.0, 12.0]))
    assert info["keep"].tolist() == [2]
    assert red["global_lo"][0] == red["global_hi"][0] == 12.0
    _same_optimum(spec, red, expand)


def test_cascade_to_an_inconsistent_value_declines():
    # the same chain with w2 <= 5: the cascade fixes w2 = 8 and must decline, not raise
    spec = make_spec(
        [2, 0, -INF],
        [2, 9, INF],
        [({2: 1.0}, 5.0)],
        c=[0.0, 0.0, 1.0],
        terms=[dict(kind=1, i=0, out=1, p=2), dict(kind=0, i=0, j=1, out=2)],
        n_orig=1,
    )
    assert presolve_spec(spec) is None


def test_near_parallel_rows_are_not_an_equality():
    # x0 - x1 <= 0 and -x0 + (1 + 1e-13) x1 <= 0: equal to 12 significant digits, but
    # not exact negatives, so no aggregation (the 1e-12 rounding used to pair them)
    spec = make_spec(
        [0, 0],
        [4, 4],
        [({0: 1.0, 1: -1.0}, 0.0), ({0: -1.0, 1: 1.0 + 1e-13}, 0.0)],
        c=[1.0, 0.0],
    )
    assert presolve_spec(spec) is None


def test_sqrt_argument_kept_in_its_domain():
    """``s = sqrt(x - x_lo)`` with ``x = z - 0.2`` aggregated (``x`` eliminated) and
    ``x`` in ``[x_lo, 2]``: ``z``'s lower end ``x_lo + 0.2`` rounds outward, and the
    composed argument ``z - 0.2 - x_lo`` may dip below 0 by rounding. Every sqrt
    argument on the reduced box must be >= 0."""
    for x_lo in (0.1, 0.3, 1.0 / 3.0, 0.7):
        spec = make_spec(
            [x_lo, -5, -INF],
            [2.0, 5, INF],
            [("eq", {0: 1.0, 1: -1.0}, -0.2)],
            c=[0.0, 1.0, 1.0],
            terms=[dict(kind=3, i=0, out=2, coeff=1.0, cst=-x_lo)],
            n_orig=2,
        )
        red, expand, info = presolve_spec(spec)
        assert info["eliminated"] == [0]
        (t,) = range(len(red["term_kind"]))
        z = ri(info, 1)
        assert int(red["term_kind"][t]) == 3 and int(red["term_i"][t]) == z
        a, c = red["term_coeff"][t], red["term_cst"][t]
        lo, hi = red["global_lo"][z], red["global_hi"][z]
        assert min(a * lo + c, a * hi + c) >= 0.0, (x_lo, a * lo + c)


def test_hook_points_are_not_expanded():
    """``_kernel_presolve_main``'s result map: a kernel LP point is expanded; the point
    the primal hook returned (a model point, with the value the kernel adopted it
    at) is passed through unchanged."""
    import discopt.solver as S

    spec = make_spec(
        [0, 0, 0],
        [5, 5, 2],
        [("eq", {0: 1.0, 1: -1.0}, 0.0), ({0: 1.0, 2: 1.0}, 3.0)],
        c=[0.0, -1.0, -1.0],
    )
    model_point = [1.25, 1.25, 1.75]

    def hook(x, incumbent):
        return (-3.0, model_point)

    kw = {"incumbent_value": lambda x, lp: float(lp), "primal_hook": hook}
    reduced, expand_result = S._kernel_presolve_main(spec, kw)
    assert expand_result is not None and reduced is not spec
    assert reduced["n_cols"] == 2  # x0 eliminated and compacted away (#2430)
    lp_point = np.array([2.5, 0.5, 9.0])  # one envelope column past n_cols
    assert kw["primal_hook"](lp_point, None) == (-3.0, model_point)
    # an LP incumbent: x0 restored from its representative, the tail untouched
    np.testing.assert_allclose(
        expand_result({"incumbent": -3.0 + 1.0, "incumbent_x": lp_point}), [2.5, 2.5, 0.5, 9.0]
    )
    # the hook's incumbent: returned as it is
    assert expand_result({"incumbent": -3.0, "incumbent_x": model_point}) is model_point


def test_a_rejected_hook_value_does_not_tag_an_lp_incumbent():
    """#2446 review: the kernel adopts a hook point only when it improves the
    incumbent by more than 1e-12. A value it rejects must not be recorded, or an LP
    incumbent with the same value would be returned unexpanded."""
    import discopt.solver as S

    spec = make_spec(
        [0, 0, 0],
        [5, 5, 2],
        [("eq", {0: 1.0, 1: -1.0}, 0.0), ({0: 1.0, 2: 1.0}, 3.0)],
        c=[0.0, -1.0, -1.0],
    )

    def hook(x, incumbent):
        return (-2.0, [1.0, 1.0, 1.0])

    kw = {"incumbent_value": lambda x, lp: float(lp), "primal_hook": hook}
    _reduced, expand_result = S._kernel_presolve_main(spec, kw)
    lp_point = np.array([2.5, 0.5, 9.0])
    # not an improvement on -2.0 (equal) or on -3.0 (worse): the kernel keeps its own
    kw["primal_hook"](lp_point, -2.0)
    kw["primal_hook"](lp_point, -3.0)
    np.testing.assert_allclose(
        expand_result({"incumbent": -2.0, "incumbent_x": lp_point}), [2.5, 2.5, 0.5, 9.0]
    )
    # an improvement is recorded, as before
    kw["primal_hook"](lp_point, -1.0)
    assert expand_result({"incumbent": -2.0, "incumbent_x": [1.0, 1.0, 1.0]}) == [1.0, 1.0, 1.0]


# --- (e) differential: planted points and kernel optima -----------------------------------


def _planted(rng):
    """A random spec with doubletons, products and squares through a planted point."""
    n_x = 6
    x = rng.uniform(-2.0, 2.0, n_x)
    cols = list(x)
    lo = list(x - rng.uniform(0.5, 2.0, n_x))
    hi = list(x + rng.uniform(0.5, 2.0, n_x))
    rows, terms, blfs = [], [], []
    integ = [0] * n_x
    # doubletons x_new = a x_k + b
    for _ in range(4):
        k = int(rng.integers(len(cols)))
        a = float(rng.choice([-1.0, 1.0]))  # #2430: only unit multipliers aggregate
        b = float(rng.choice([0.0, 0.0, 1.0, -0.5]))
        v = a * cols[k] + b
        cols.append(v)
        lo.append(v - 10.0)
        hi.append(v + 10.0)
        integ.append(0)
        rows.append(("eq", {len(cols) - 1: 1.0, k: -a}, b))
    # products of random columns, squares, an affine-form product
    for _ in range(3):
        i, j = (int(v) for v in rng.integers(len(cols), size=2))
        cols.append(cols[i] * cols[j])
        lo.append(-INF)
        hi.append(INF)
        integ.append(0)
        terms.append(dict(kind=0, i=i, j=j, out=len(cols) - 1))
    for _ in range(2):
        i = int(rng.integers(len(cols)))
        cols.append(cols[i] ** 2)
        lo.append(0.0)
        hi.append(INF)
        integ.append(0)
        terms.append(dict(kind=1, i=i, out=len(cols) - 1, p=2))
    i, j, k = (int(v) for v in rng.choice(n_x, size=3, replace=False))
    cols.append((cols[i] + 2 * cols[j] - 1) * (cols[k] + 0.5))
    lo.append(-INF)
    hi.append(INF)
    integ.append(0)
    blfs.append((({i: 1.0, j: 2.0}, -1.0), ({k: 1.0}, 0.5), len(cols) - 1))
    # an output/output identity and a few slack inequalities through the point
    a, b = len(cols) - 1, len(cols) - 3
    cols.append(cols[a])
    lo.append(-INF)
    hi.append(INF)
    integ.append(0)
    rows.append(("eq", {len(cols) - 1: 1.0, a: -1.0}, 0.0))
    # a support-3 equality defining a fresh column (stage 4's input)
    i, j = (int(v) for v in rng.choice(n_x, size=2, replace=False))
    cols.append(cols[i] - 2.0 * cols[j] + 0.25)
    lo.append(-INF)
    hi.append(INF)
    integ.append(0)
    rows.append(("eq", {len(cols) - 1: 1.0, i: -1.0, j: 2.0}, 0.25))
    xs = np.array(cols)
    for _ in range(3):
        sup = rng.choice(len(cols), size=3, replace=False)
        coef = {int(s): float(rng.normal()) for s in sup}
        rows.append((coef, float(sum(c * xs[s] for s, c in coef.items())) + 0.1))
    c = np.zeros(len(cols))
    c[rng.choice(n_x, size=2, replace=False)] = rng.normal(size=2)
    c[b] = 0.3
    spec = make_spec(lo, hi, rows, c=c, integ=integ, terms=terms, blfs=blfs, n_orig=n_x)
    return spec, xs


@pytest.mark.parametrize("seed", range(12))
def test_e_planted_point_round_trips(seed):
    spec, x_star = _planted(np.random.default_rng(seed))
    red, expand, info = _check_maps(
        spec,
        x_star,
        tol=1e-7,
    )
    assert info["n_eliminated"] >= 4
    # random points of the reduced box: expand maps reduced row values onto original ones
    rng = np.random.default_rng(1000 + seed)
    lo = np.maximum(red["global_lo"], -50.0)
    hi = np.minimum(red["global_hi"], 50.0)
    for _ in range(5):
        y = rng.uniform(lo, hi)
        x = expand(y)
        # the eliminated columns obey their defining equalities exactly
        y2 = info["compress"](x)
        np.testing.assert_allclose(expand(y2), x, atol=1e-12)
        # every original doubleton equality holds at the expanded point
        assert float(spec["c"] @ x) == pytest.approx(float(red["c"] @ y), abs=1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_e_kernel_optimum_is_preserved(seed):
    spec, _ = _planted(np.random.default_rng(seed))
    # bound every column so the kernel can certify
    spec["global_lo"] = np.maximum(spec["global_lo"], -200.0)
    spec["global_hi"] = np.minimum(spec["global_hi"], 200.0)
    red, expand, _info = presolve_spec(
        spec,
    )
    # 2,000 nodes: every seed but 4 certifies in <= 237; seed 4 is uncertified in both
    # arms even at 50,000 (31 s, over the fast-lane budget), and the cross-bound checks
    # below need no certificate
    r0, r1 = _kernel(spec, max_nodes=2000), _kernel(red, max_nodes=2000)
    assert r0["incumbent"] is not None and r1["incumbent"] is not None
    # each arm's incumbent respects the other arm's rigorous bound (gap tolerance
    # 1e-4 relative), whichever of them certified
    tol = 2e-4 * (1.0 + abs(r0["incumbent"]))
    assert r1["incumbent"] >= r0["bound"] - tol
    assert r0["incumbent"] >= r1["bound"] - tol
    if r0["status"] == r1["status"] == "optimal":
        assert r1["incumbent"] == pytest.approx(r0["incumbent"], abs=tol)
    x = expand(np.asarray(r1["incumbent_x"]))
    assert residual(spec, x) <= 1e-5
    assert float(spec["c"] @ x[: spec["n_cols"]]) == pytest.approx(r1["incumbent"], abs=1e-6)


def test_e_cstr_homog_spec_reduces():
    """The captured #2142 cstr homog spec: SCIP fixes 51 columns; this presolve finds
    the same 51 fixings and aggregates >= 100 columns, without loosening the root."""
    path = (
        Path(__file__).resolve().parents[2]
        / "docs/dev/data/2142-exact-hull/scip/cstr_homog_spec.npz"
    )
    d = dict(np.load(path))
    spec = {k: (int(v) if v.ndim == 0 else v) for k, v in d.items() if not k.startswith("meta_")}
    red, expand, info = presolve_spec(spec)
    assert info["n_fixed"] == 51
    assert info["n_eliminated"] >= 100
    free = int(np.sum(red["global_hi"] > red["global_lo"]))
    # 234 free columns before; SCIP's presolved model has 110. 128 since #2430 kept
    # its 60 scaled pairs as rows (125 when they were aggregated)
    assert free <= 128
    r0 = _rust.solve_spatial_tree_py(**spec, max_nodes=1)
    r1 = _rust.solve_spatial_tree_py(**red, max_nodes=1)
    assert r1["bound"] >= r0["bound"] - 1e-9


# --- solver integration ---------------------------------------------------------------------


@pytest.mark.usefixtures("no_presolve_apply")
def test_solver_flag_routes_main_call_through_presolve(monkeypatch):
    """With ``DISCOPT_KERNEL_PRESOLVE=1`` a kernel-routed solve with a doubleton
    reaches the presolve, and returns the OFF arm's certified optimum."""
    import discopt.modeling as dm
    import discopt.solver as S

    def build():
        m = dm.Model("presolve_route")
        x = m.continuous("x", lb=-3, ub=3)
        y = m.continuous("y", lb=-3, ub=3)
        z = m.continuous("z", lb=-3, ub=3)
        m.subject_to(z == 2 * y + 1)
        m.subject_to(x * y + z * z >= 1.5)
        m.subject_to(x + y <= 2)
        # The pair the presolve merges. It is in the model rather than left to a box
        # OBBT happens to pinch to a point: that held only while the seed was exact to
        # 1e-15, and #2858's node LP route ends 4e-13 away.
        p = m.continuous("p", lb=-9, ub=9)
        q = m.continuous("q", lb=-9, ub=9)
        m.subject_to(p == q)
        m.subject_to(p + x >= 1)
        m.subject_to(q + y <= 3)
        m.minimize(x * z - y)
        return m

    monkeypatch.setenv("DISCOPT_KERNEL_PRESOLVE", "0")
    off = build().solve(time_limit=60)
    monkeypatch.setenv("DISCOPT_KERNEL_PRESOLVE", "1")
    S.KERNEL_PRESOLVE_STATS.clear()
    on = build().solve(time_limit=60)
    assert S.KERNEL_PRESOLVE_STATS["calls"] >= 1, "the kernel was never reached"
    assert S.KERNEL_PRESOLVE_STATS["applied"] >= 1
    assert S.KERNEL_PRESOLVE_STATS["eliminated"] >= 1
    assert off.status == on.status == "optimal"
    assert on.objective == pytest.approx(off.objective, abs=1e-5)
    # x = 3, y = -2, z = -3
    assert on.objective == pytest.approx(-7.0, abs=1e-5)


# --- #2430: compaction, newer spec fields, declines --------------------------------------


def test_compaction_removes_dead_and_objective_free_fixed_columns():
    """#2430: the #2168 presolve left eliminated and fixed columns in the index space
    at box [0, 0], so every node LP still carried them. Now they are removed, except a
    fixed column with an objective coefficient (the kernel's c'x must stay the
    caller's) or one a product still names. Fails on the #2168 module (n_cols kept)."""
    # 0 fixed by its box (c = 0), 1 fixed (c = 2), 2 = 3 (doubleton), 4 = 2 * 3
    spec = make_spec(
        [1, 2, -4, -4, -INF],
        [1, 2, 4, 4, INF],
        [("eq", {2: 1.0, 3: -1.0}, 0.0), ({0: 1.0, 3: 1.0}, 3.0)],
        c=[0.0, 2.0, 0.0, 1.0, 1.0],
        terms=[dict(kind=0, i=2, j=3, out=4)],
        n_orig=4,
    )
    red, expand, info = _check_maps(spec, np.array([1.0, 2.0, -1.0, -1.0, 1.0]))
    assert info["keep"].tolist() == [1, 3, 4]
    assert red["n_cols"] == 3 and red["n_orig"] == 2
    assert info["n_removed"] == 2
    # the objective-bearing fixed column stays, so c'x is unchanged on every point
    y = np.array([2.0, 0.5, 0.25])
    assert float(spec["c"] @ expand(y)) == pytest.approx(float(red["c"] @ y))
    _same_optimum(spec, red, expand)


def test_monomial_rewritten_to_a_power_carries_term_pexp():
    """``s = x**3`` with ``x = z + 1`` eliminated becomes an AffinePow (kind 4) of z;
    a spec that passes ``term_pexp`` must get its exponent there, or the kernel
    refuses the term (``non-finite AffinePow exponent``)."""
    spec = make_spec(
        [-10, -2, -INF],
        [10, 2, INF],
        [("eq", {0: 1.0, 1: -1.0}, 1.0)],
        c=[0.0, 1.0, 1.0],
        terms=[dict(kind=1, i=0, out=2, p=3)],
        n_orig=2,
    )
    spec["term_pexp"] = np.array([np.nan])
    red, expand, info = _check_maps(spec, np.array([1.0, 0.0, 1.0]))
    (t,) = range(len(red["term_kind"]))
    assert int(red["term_kind"][t]) == 4 and red["term_pexp"][t] == 3.0
    _same_optimum(spec, red, expand)


def test_fixed_input_of_a_real_power_uses_term_pexp():
    # w = (x + 1)**1.5 with x fixed at 3: w = 8, not (x + 1)**term_p
    spec = make_spec(
        [3, 0, -INF],
        [3, 1, INF],
        [({1: -1.0}, 0.0)],
        c=[0.0, 1.0, 1.0],
        terms=[dict(kind=4, i=0, out=2, p=0, coeff=1.0, cst=1.0)],
        n_orig=2,
    )
    spec["term_pexp"] = np.array([1.5])
    red, expand, info = presolve_spec(spec)
    assert len(red["term_kind"]) == 0
    w = ri(info, 2)
    assert red["global_lo"][w] == red["global_hi"][w] == pytest.approx(8.0)


def test_square_blf_keeps_equal_sides():
    """A square BLF ``w = (x + y)^2`` with ``y = -z`` eliminated: both sides get the same
    substitution, so the kernel still sees ``A == B`` and ``blf_square`` is kept."""
    spec = make_spec(
        [-1, -2, -1, -INF],
        [1, 2, 1, INF],
        [("eq", {1: 1.0, 2: 1.0}, 0.0)],
        c=[0.0, 0.0, 1.0, 1.0],
        blfs=[(({0: 1.0, 1: 1.0}, 0.0), ({0: 1.0, 1: 1.0}, 0.0), 3)],
        n_orig=3,
    )
    spec["blf_square"] = np.array([1], dtype=np.int64)
    x_star = np.array([0.5, -1.0, 1.0, 0.25])
    red, expand, info = _check_maps(spec, x_star)
    assert info["eliminated"] == [1]
    assert red["blf_square"].tolist() == [1]
    for side in ("a", "b"):
        p0, p1 = red[f"blf_{side}_ptr"][0], red[f"blf_{side}_ptr"][1]
        got = dict(zip(red[f"blf_{side}_cols"][p0:p1].tolist(), red[f"blf_{side}_coeffs"][p0:p1]))
        assert got == {ri(info, 0): 1.0, ri(info, 2): -1.0}
    _same_optimum(spec, red, expand)


def test_square_blf_output_is_not_rescaled():
    # w = x^2 (square BLF) and w = -v: eliminating w would negate one side only
    spec = make_spec(
        [-1, -INF, -INF],
        [1, INF, INF],
        [("eq", {1: 1.0, 2: 1.0}, 0.0)],
        c=[0.0, 1.0, 0.0],
        blfs=[(({0: 1.0}, 0.0), ({0: 1.0}, 0.0), 1)],
        n_orig=1,
    )
    spec["blf_square"] = np.array([1], dtype=np.int64)
    red, expand, info = _check_maps(spec, np.array([0.5, 0.25, -0.25]))
    assert info["eliminated"] == [2]  # v goes; the square's output w stays
    assert int(red["blf_w"][0]) == ri(info, 1)


def test_norm_and_unknown_specs_decline():
    base = make_spec([0, 0], [4, 4], [("eq", {0: 1.0, 1: -1.0}, 0.0)], c=[1.0, 0.0])
    assert presolve_spec(dict(base)) is not None
    assert presolve_spec(dict(base, norm_spec=object())) is None
    assert presolve_spec(dict(base, some_future_field=np.zeros(2))) is None
    # empty univariate arrays are passed through untouched
    empty = dict(base, uni_ptr=np.array([0]), uni_cols=np.array([], dtype=np.int64))
    red, _expand, _info = presolve_spec(empty)
    assert red["uni_ptr"].tolist() == [0]


def uni_arrays(atoms):
    """``atoms``: ``(w, atom, p, cst, {col: coeff})`` -> the kernel's ``uni_*`` arrays."""
    ptr, cols, coefs, meta = [0], [], [], []
    for w, atom, p, cst, form in atoms:
        for k, a in form.items():
            cols.append(k)
            coefs.append(a)
        ptr.append(len(cols))
        meta.extend((float(w), float(atom), float(p), float(cst)))
    return dict(
        uni_ptr=np.asarray(ptr, dtype=np.int64),
        uni_cols=np.asarray(cols, dtype=np.int64),
        uni_coeffs=np.asarray(coefs, dtype=np.float64),
        uni_meta=np.asarray(meta, dtype=np.float64),
        uni_branch_through=True,
    )


def test_univariate_atom_columns_are_frozen_and_renumbered():
    """#2430: a spec with univariate atoms no longer declines. Each column an atom
    references stays (an aggregation picks the other column of the doubleton, a
    fixed argument is kept pinned), and the atom's indices follow compaction."""
    # x0 = x1 (x1 is exp's argument), x2 == 2 (log's argument), x5 = x6 (free pair)
    # atoms: x3 = exp(x1), x4 = log(x2 + 1)
    spec = make_spec(
        [0, 0, 0, -5, -5, 0, 0],
        [2, 2, 3, 50, 50, 4, 4],
        [
            ("eq", {0: 1.0, 1: -1.0}, 0.0),
            ("eq", {2: 1.0}, 2.0),
            ("eq", {5: 1.0, 6: -1.0}, 0.0),
            ({0: 1.0, 3: 1.0, 4: 1.0, 5: 1.0}, 40.0),
        ],
        c=[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
    )
    spec.update(uni_arrays([(3, 1, 0.0, 0.0, {1: 1.0}), (4, 2, 0.0, 1.0, {2: 1.0})]))
    out = presolve_spec(spec)
    assert out is not None
    red, expand, info = out
    keep = info["keep"].tolist()
    assert 0 in info["eliminated"] and 1 in keep  # exp's argument is the representative
    assert 2 in keep and red["global_lo"][ri(info, 2)] == red["global_hi"][ri(info, 2)] == 2.0
    assert 3 in keep and 4 in keep
    assert red["uni_ptr"].tolist() == [0, 1, 2]
    assert red["uni_cols"].tolist() == [ri(info, 1), ri(info, 2)]
    assert red["uni_meta"][0::4].tolist() == [ri(info, 3), ri(info, 4)]
    assert red["uni_meta"][1::4].tolist() == [1.0, 2.0]
    assert red["uni_meta"][3::4].tolist() == [0.0, 1.0]
    assert red["uni_branch_through"] is True
    # one of x5/x6 is eliminated (neither is in an atom), so the space shrank
    assert info["n_cols_after"] < info["n_cols_before"]
    x = np.arange(1, red["n_cols"] + 1, dtype=np.float64)
    y = expand(x)
    assert y[0] == y[1] and y[5] == y[6]
    # the kernel accepts the reduced spec and propagates with the atoms
    lo = np.asarray(red["global_lo"], dtype=np.float64)
    hi = np.asarray(red["global_hi"], dtype=np.float64)
    live, plo, phi = _rust.propagate_spec_py(**red, lo=lo, hi=hi, cutoff=None, rounds=5)
    assert live
    # x4 = log(2 + 1) is implied by the pinned argument (outward-rounded enclosure)
    assert plo[ri(info, 4)] <= np.log(3.0) <= phi[ri(info, 4)]
    assert phi[ri(info, 4)] - plo[ri(info, 4)] < 1e-7


def test_univariate_output_is_never_eliminated():
    """An atom's output in a doubleton is kept; the other column is eliminated."""
    spec = make_spec([-5, 0, -5], [5, 2, 50], [("eq", {0: 1.0, 2: -1.0}, 0.0)], c=[1.0, 0.0, 0.0])
    spec.update(uni_arrays([(2, 1, 0.0, 0.0, {1: 1.0})]))
    red, _expand, info = presolve_spec(spec)
    assert info["eliminated"] == [0]
    assert red["uni_meta"][0] == ri(info, 2)


def test_solver_flag_on_lifted_trilinears_reaches_the_same_optimum(monkeypatch):
    """#2430's class: trilinear products split into model-level products, which the
    kernel lifts again, so each split column is tied to its lifted copy by an
    equality pair (orth_d3m6: 223 such pairs, 446 rows). With the flag the copies are
    merged and compacted away, and the solve certifies the OFF arm's optimum."""
    import discopt.modeling as dm
    import discopt.solver as S

    def build():
        m = dm.Model("lifted_trilinear")
        x = [m.continuous(f"x{i}", lb=-1, ub=1) for i in range(5)]
        m.subject_to(x[0] == 1)
        m.subject_to(x[1] ** 2 + x[2] ** 2 + x[3] ** 2 == 1)
        m.subject_to(x[0] * x[1] * x[4] >= -0.3)
        m.subject_to(x[2] * x[3] * x[4] <= 0.2)
        m.minimize(x[1] * x[2] * x[3] + 0.5 * x[4] + x[0] * x[2])
        return m

    # The fixture's lifted pairs are the subject: the presolve-apply route would fix
    # ``x0`` first and leave fewer of them, so the model is solved as written.
    monkeypatch.setenv("DISCOPT_PRESOLVE_APPLY", "0")
    monkeypatch.setenv("DISCOPT_KERNEL_PRESOLVE", "0")
    off = build().solve(time_limit=60)
    monkeypatch.setenv("DISCOPT_KERNEL_PRESOLVE", "1")
    S.KERNEL_PRESOLVE_STATS.clear()
    on = build().solve(time_limit=60)
    assert "native-spatial" in on.algorithm_route, on.algorithm_route
    assert S.KERNEL_PRESOLVE_STATS["applied"] == 1
    assert S.KERNEL_PRESOLVE_STATS["removed"] >= 8
    assert off.status == on.status == "optimal"
    assert on.objective == pytest.approx(off.objective, abs=1e-5)
    assert on.objective == pytest.approx(-1.5, abs=1e-5)
    assert on.bound <= on.objective + 1e-6


# --- (f) slow: the cstr entry --------------------------------------------------------------

#: The entry run takes ~300 s (20,000 kernel nodes), five times the slow lane's 60 s
#: budget, and no smaller budget separates the arms: at 2,000 nodes the original and
#: presolved specs reach 0.3421 and 0.3412 (``docs/dev/data/2168-kernel-presolve/``).
#: So it is skipped at collection; ``DISCOPT_RUN_2168_ENTRY=1`` re-runs it.
_ENTRY = os.environ.get("DISCOPT_RUN_2168_ENTRY") == "1"


@pytest.mark.slow
@pytest.mark.skipif(not _ENTRY, reason="~300 s; set DISCOPT_RUN_2168_ENTRY=1 (measured 2.7936)")
def test_f_cstr_homog_presolved_beats_bigm_line_at_20k():
    """The captured cstr homog-hull spec, presolved, seeded with the verified incumbent
    value, 20,000 deterministic kernel nodes: the bound passes the big-M default's 20k
    line 2.7875 (the pre-registered kill line; measured 2.7936, original spec 1.9044).
    A kernel-harness pin only: the full solve reaches 2.2395 at 20k and passes the cstr
    bar by certifying instead (performance-plan section 119)."""
    script = (
        Path(__file__).resolve().parents[2] / "docs/dev/data/2168-kernel-presolve/kernel_arm.py"
    )
    env = dict(os.environ, PYTHONHASHSEED="0")
    out = subprocess.run(
        [sys.executable, str(script), "pre", "20000", "seeded"],
        capture_output=True,
        text=True,
        env=env,
        timeout=3000,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    line = next(ln for ln in out.stdout.splitlines() if ln.startswith("RESULT"))
    bound = float(line.split("bound=")[1].split()[0])
    status = line.split("status=")[1].split()[0]
    assert status == "optimal" or bound > 2.7875, line


def test_solver_flag_on_a_univariate_atom_instance_reaches_the_same_optimum(monkeypatch):
    """#2430: ex1225 reaches the kernel with univariate atoms, which the presolve now
    carries (it declined such specs before). ON and OFF certify the same optimum."""
    import discopt.solver as S
    from discopt.modeling.core import from_nl

    path = Path(__file__).parent / "data" / "minlplib_nl" / "ex1225.nl"
    monkeypatch.setenv("DISCOPT_KERNEL_PRESOLVE", "0")
    off = from_nl(str(path)).solve(time_limit=60)
    monkeypatch.setenv("DISCOPT_KERNEL_PRESOLVE", "1")
    S.KERNEL_PRESOLVE_STATS.clear()
    on = from_nl(str(path)).solve(time_limit=60)
    assert "native-spatial" in on.algorithm_route, on.algorithm_route
    assert S.KERNEL_PRESOLVE_STATS["applied"] == 1
    assert S.KERNEL_PRESOLVE_STATS["removed"] >= 1
    assert off.status == on.status == "optimal"
    assert on.objective == pytest.approx(off.objective, abs=1e-6)
    assert on.objective == pytest.approx(31.0, abs=1e-4)  # MINLPLib optimum


def test_kernel_presolve_is_on_by_default_with_an_opt_out(monkeypatch):
    """#2430 graduated the presolve (performance-plan section 127); ``=0`` opts out."""
    from discopt.solver_tuning import SolverTuning

    monkeypatch.delenv("DISCOPT_KERNEL_PRESOLVE", raising=False)
    assert SolverTuning().kernel_presolve is True
    monkeypatch.setenv("DISCOPT_KERNEL_PRESOLVE", "0")
    assert SolverTuning().kernel_presolve is False


# --- #2446 review: substitutions and fixings round outward -------------------------------


def test_substituted_rhs_and_term_fixings_round_outward():
    """A ``<=`` row's rhs after substituting a fixed column stays at or above the exact
    value, and a term output fixed in floating point carries its error into the rows
    it is substituted into. Exact substitutions are unchanged."""
    from fractions import Fraction

    from discopt._relax import spatial_presolve as P

    n_checked = 0
    # the helper: rounded up, exact when exact
    for rhs, a, b in [(1.0, 3.0, 0.1), (1.0, -3.0, 0.1), (0.7, 1.0, 0.1), (2.0, 4.0, 0.5)]:
        r = P._rhs_minus(rhs, a, b, 0.0)
        exact = Fraction(rhs) - Fraction(a) * Fraction(b)
        assert Fraction(r) >= exact
        assert Fraction(float(np.nextafter(r, -np.inf))) < exact  # the smallest such float
        n_checked += 1
    assert P._rhs_minus(2.0, 4.0, 0.5, 0.0) == 0.0  # exact stays exact
    # term values: the bound covers the exact value
    for kind, v, p, co, cst, pe in [
        (1, 0.1, 2, 0.0, 0.0, math.nan),
        (1, 0.1, 3, 0.0, 0.0, math.nan),
        (2, 0.1, 2, 3.0, 0.2, math.nan),
        (5, 0.1, 0, -3.0, 0.2, math.nan),
        (3, 0.1, 0, 3.0, 0.2, math.nan),
        (4, 0.1, 3, 3.0, 0.2, 1.5),
    ]:
        w, err = P._term_value_err(kind, v, p, co, cst, pe)
        u = Fraction(co) * Fraction(v) + Fraction(cst)
        if kind == 1:
            assert abs(Fraction(v) ** p - Fraction(w)) <= Fraction(err)
        elif kind == 2:
            assert abs(u * u - Fraction(w)) <= Fraction(err)
        elif kind == 5:
            assert abs(abs(u) - Fraction(w)) <= Fraction(err)
        else:
            assert 0.0 < err < 1e-12
        n_checked += 1
    # end to end: x0 fixed at 0.1, w = x0**2, rows 3 x0 + x1 <= 1 and w + x2 <= 1
    spec = make_spec(
        [0.1, -5, -5, 0],
        [0.1, 5, 5, 1],
        [({0: 3.0, 1: 1.0}, 1.0), ({3: 1.0, 2: 1.0}, 1.0)],
        terms=[dict(kind=1, i=0, out=3, p=2)],
    )
    prob = P._Problem(spec)
    prob.fix(0, 0.1)
    rows = {tuple(sorted(row)): rhs for row, rhs in prob.rows.values() if row}
    assert Fraction(rows[(1,)]) >= Fraction(1) - 3 * Fraction(0.1)
    assert Fraction(rows[(2,)]) >= Fraction(1) - Fraction(0.1) ** 2
    assert prob.stats["rhs_rounded_out"] >= 2
    n_checked += 3
    assert n_checked == 13
