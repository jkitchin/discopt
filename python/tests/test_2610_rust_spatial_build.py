"""#2610: the Rust builder of the spatial kernel's input.

``crates/discopt-core/src/bnb/spatial_build.rs`` turns a model made of products and
integer powers into the kernel's input with no Python. Two independent checks:

* it equals what ``_relax/spatial_producer.py`` builds on the same box, array for
  array, so a run from Rust searches the problem ``Model.solve()`` searches;
* with the lifted columns filled in from their descriptors, its cost and rows take the
  model's own values at random points. This one does not use the Python builder.

A model outside the covered families is refused with a reason.
"""

from __future__ import annotations

from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.model_utils import flat_variable_bounds
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._repr_cache import readonly_model_repr
from discopt._rust import build_spatial_spec_py
from discopt.modeling.core import from_nl

pytestmark = pytest.mark.smoke

CORPUS = Path(__file__).parent / "data" / "minlplib_nl"


def _box(m):
    lb, ub = (np.asarray(v, dtype=float) for v in flat_variable_bounds(m))
    lo, hi = readonly_model_repr(m).fbbt(max_iter=20, tol=1e-8, time_limit_ms=5000)
    return np.maximum(lo, lb), np.minimum(hi, ub)


def _differing_keys(a, b):
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append(k)
            continue
        x, y = np.asarray(a[k], dtype=float), np.asarray(b[k], dtype=float)
        if x.shape != y.shape or not np.array_equal(x, y, equal_nan=True):
            out.append(k)
    return out


def _nested():
    """Repeated factors, a cancelling term, nested forms, a tiny and a huge constant
    (both print with an exponent, and printing orders the factors)."""
    m = dm.Model("nested")
    x = [m.continuous(f"x{i}", lb=-2 + 0.1 * i, ub=3) for i in range(12)]
    k = m.integer("k", lb=-3, ub=4)
    m.minimize(
        (x[0] + 1e-05 * x[2] - 1) * (x[10] - 1e17) * 1e-12
        + (x[1] * x[2]) ** 3
        - 2.5 * (x[1] * x[2] + x[3]) * x[2]
        + x[11] ** 2 * k
        + (3 * x[4] - 0.7) ** 2
        + (x[5] - x[6] + 0.3) ** 2
    )
    m.subject_to(x[1] + x[2] - x[3] <= 1.5)
    m.subject_to(x[1] - 0.3 * x[2] == 0.1)
    m.subject_to(x[7] ** 4 / 3 - x[8] * x[9] * x[10] >= -7)
    m.subject_to(x[0] * x[1] + 2 * x[2] - x[0] * x[1] <= 4)
    m.subject_to(4 * x[9] == 2)
    return m


def _maximize():
    m = dm.Model("max")
    x, y, z = (m.continuous(n, lb=0.5, ub=4) for n in "xyz")
    m.maximize(7 - x * y + y**3 - (x + z) ** 2)
    m.subject_to(x * z + y <= 9)
    return m


def _open_column():
    """``t`` is unbounded and only ever linear; the objective floor is present."""
    m = dm.Model("open")
    x = m.continuous("x", lb=-1, ub=5)
    y = m.continuous("y", lb=-1, ub=5)
    t = m.continuous("t", lb=-np.inf, ub=np.inf)
    m.minimize(3 * x**2 - 4 * x + x**4 + y**2)
    m.subject_to(t - x * y <= 2)
    return m


MODELS = {"nested": _nested, "maximize": _maximize, "open": _open_column}
NL = ["dispatch", "nvs13", "st_e13"]


def _load(name):
    return MODELS[name]() if name in MODELS else from_nl(str(CORPUS / f"{name}.nl"))


@pytest.mark.parametrize("name", [*MODELS, *NL])
def test_equals_the_python_producer(name):
    m = _load(name)
    lo, hi = _box(m)
    py = build_spatial_kernel_spec(m, bounds=(lo, hi))
    rs, why = build_spatial_spec_py(readonly_model_repr(m), lo, hi)
    assert py is not None and why is None, why
    # The floor sums the same expansion in another order.
    fp, fr = (np.asarray(s.pop("obj_floor", [])) for s in (py, rs))
    np.testing.assert_allclose(fr, fp, rtol=1e-12)
    assert (fp.size > 0) == (name == "open")
    assert _differing_keys(py, rs) == []
    # The comparison sees a change in the last bit of any one array.
    rs["global_hi"] = np.append(rs["global_hi"][:-1], np.nextafter(rs["global_hi"][-1], 9e9))
    assert _differing_keys(py, rs) == ["global_hi"]


def _lift(s, x):
    """The lifted columns at ``x``, from the term descriptors alone."""
    n, n_cols = s["n_orig"], s["n_cols"]

    def row(prefix, k, cst):
        q = slice(s[f"{prefix}ptr"][k], s[f"{prefix}ptr"][k + 1])
        return s[f"{prefix}cols"][q], s[f"{prefix}coeffs"][q], cst

    defs = {}
    for k, w in enumerate(s["blf_w"]):
        a = row("blf_a_", k, s["blf_a_const"][k])
        defs[int(w)] = ([a, row("blf_b_", k, s["blf_b_const"][k])], 1.0)
    for k, w in enumerate(s["term_out"]):
        square = s["term_kind"][k] == 2
        c, d = (s["term_coeff"][k], s["term_cst"][k]) if square else (1.0, 0.0)
        form = (s["term_i"][k : k + 1], np.array([c]), d)
        defs[int(w)] = ([form], 2.0 if square else float(s["term_p"][k]))
    for k in range(len(s["uni_ptr"]) - 1):
        w, _atom, p, c = s["uni_meta"][4 * k : 4 * k + 4]
        defs[int(w)] = ([row("uni_", k, c)], p)
    assert sorted(defs) == list(range(n, n_cols)), "a lifted column has no definition"

    z = np.full(n_cols, np.nan)
    z[:n] = x
    while np.isnan(z).any():
        before = np.isnan(z).sum()
        for w, (forms, p) in defs.items():
            z[w] = np.prod([c @ z[j] + d for j, c, d in forms]) ** p
        assert np.isnan(z).sum() < before
    return z


@pytest.mark.parametrize("name", [*MODELS, *NL])
def test_the_lift_takes_the_models_values(name):
    m = _load(name)
    rep = readonly_model_repr(m)
    lo, hi = _box(m)
    s, why = build_spatial_spec_py(rep, lo, hi)
    assert why is None
    rng = np.random.default_rng(3)
    compared = 0
    for _ in range(5):
        x = rng.uniform(np.maximum(lo, -50), np.minimum(hi, 50))
        z = _lift(s, x)
        cost = s["c"] @ z + s["meta_obj_offset"]
        size = np.abs(s["c"] * z).sum() + abs(s["meta_obj_offset"]) + 1
        assert abs(cost - s["meta_obj_sense_sign"] * rep.evaluate_objective(x)) <= 1e-12 * size
        r = 0
        for i, con in enumerate(m._constraints):
            body = rep.evaluate_constraint(i, x) - float(con.rhs)
            for sign in {"<=": (1,), ">=": (-1,), "==": (1, -1)}[con.sense]:
                q = slice(s["fixed_row_ptr"][r], s["fixed_row_ptr"][r + 1])
                act = s["fixed_coeffs"][q] * z[s["fixed_cols"][q]]
                size = np.abs(act).sum() + abs(s["fixed_rhs"][r]) + 1
                assert abs(act.sum() - s["fixed_rhs"][r] - sign * body) <= 1e-12 * size
                r += 1
                compared += 1
        assert np.all(z >= s["global_lo"] - 1e-9 * (1 + abs(z)))
        assert np.all(z <= s["global_hi"] + 1e-9 * (1 + abs(z)))
    assert compared >= 5 * len(m._constraints) > 0


@pytest.mark.parametrize(
    ("body", "kind"),
    [
        (lambda x, y, z: dm.exp(x), "function"),
        (lambda x, y, z: x / y, "division"),
        (lambda x, y, z: x**1.5, "exponent"),
        (lambda x, y, z: x * y * z, "positive_product"),
    ],
)
def test_refuses_by_name(body, kind):
    m = dm.Model("no")
    x, y, z = (m.continuous(n, lb=1, ub=2) for n in "xyz")
    m.minimize(body(x, y, z))
    s, why = build_spatial_spec_py(readonly_model_repr(m), np.ones(3), 2 * np.ones(3))
    assert s is None
    assert why.split(":")[0] == kind
