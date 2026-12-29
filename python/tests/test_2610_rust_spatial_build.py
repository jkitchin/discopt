"""#2610: the Rust builder of the spatial kernel's input.

``crates/discopt-core/src/bnb/spatial_build.rs`` turns a model made of products,
quotients, powers and functions into the kernel's input with no Python.
Two independent checks:

* it equals what ``_relax/spatial_producer.py`` builds on the same box, array for
  array, so a run from Rust searches the problem ``Model.solve()`` searches;
* with the lifted columns filled in from their descriptors, its cost and rows take the
  model's own values at random points. This one does not use the Python builder.

A model outside the covered families is refused with a reason.
"""

from __future__ import annotations

import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.model_utils import flat_variable_bounds
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._repr_cache import readonly_model_repr
from discopt._rust import build_spatial_spec_py, solve_spatial_node_py
from discopt.modeling.core import from_nl

pytestmark = pytest.mark.smoke

CORPUS = Path(__file__).parent / "data" / "minlplib_nl"


def _box(m):
    lb, ub = (np.asarray(v, dtype=float) for v in flat_variable_bounds(m))
    lo, hi = readonly_model_repr(m).fbbt(max_iter=20, tol=1e-8, time_limit_ms=5000)
    return np.maximum(lo, lb), np.minimum(hi, ub)


def _differing_keys(a, b, exp=False):
    """Keys that differ in any bit. ``exp``: a box of ``b``, the Rust builder's, may be
    wider by a few ulps. It gives every library function the same margin, Python the one
    ulp that numpy's ``exp`` was measured to need."""
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append(k)
            continue
        x, y = np.asarray(a[k], dtype=float), np.asarray(b[k], dtype=float)
        if exp and k in ("global_lo", "global_hi"):
            wider = y <= x if k == "global_lo" else y >= x
            if np.all(wider) and np.allclose(x, y, rtol=1e-14, atol=0):
                continue
        if x.shape != y.shape or not np.array_equal(x, y, equal_nan=True):
            out.append(k)
    return out


def _nested():
    """Repeated factors, a cancelling term, nested forms, a tiny and a huge constant
    (both print with an exponent, and printing orders the factors). The product of three has
    its columns in order: there the builder follows ``multilinear_split``, which the solve
    applies before the producer (#1990, #2925), and not the printing."""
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
    m.subject_to(x[7] ** 4 / 3 - x[7] * x[8] * x[9] >= -7)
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


def _functions():
    """One row per atom and per way a product or quotient is taken apart."""
    m = dm.Model("functions")
    x, y, z = (m.continuous(n, lb=0.5 + 0.1 * i, ub=3) for i, n in enumerate("xyz"))
    m.minimize(dm.exp(x - y) + 2 * x * dm.log(y) + 3 / (x + 1) ** 2 - x**1.5)
    for body in (
        (2 * x + 1) ** -1 * y,
        x / (y * z**2) + x / x,
        (x * y**0.6) ** 0.4,
        -3.5 * x * y * z,
        dm.log2(x) * dm.log10(y) + (x + y) ** -0.5,
        2 * x * dm.log(2 * x),
        0.5**z + dm.sqrt(z) + dm.sqrt(2 * x + y),
        dm.abs(x - y) - dm.abs(x - 1),
        dm.sqrt((x - y) ** 2 + 2 * z**2 + 1),
        ((x - y) ** 2) ** 0.5 * z,
        dm.sin(x) * dm.cos(y) + dm.tanh(z) + (2 * z - 1) ** 2,
    ):
        m.subject_to(body <= 100)
    return m


def _entropies():
    """``c * t * log(d * t)`` in the ways to write it, and relative entropies: one atom each."""
    m = dm.Model("entropies")
    x, y = m.continuous("x", lb=0.5, ub=3), m.continuous("y", lb=0.1, ub=4)
    m.minimize(1.2 * x * dm.log(x) - 0.5 * y)
    for body in (
        x * 1.2 * dm.log(x),
        x / 3 * dm.log(x),
        -x * -dm.log(x),
        2 * x * dm.log10(3 * x) + y * dm.log2(0.7 * y),
        -2 * x * dm.log(x / (x + y)),
        3 * x * dm.log(y / (0.5 * x)),
        # Not a multiple: another constant, another variable.
        (1.2 * x + 0.5) * dm.log(x + 0.5),
        2 * x * dm.log(y),
    ):
        m.subject_to(body <= 50)
    return m


def _divisors(poles=False):
    """Quotients of one divisor, which have the one column for its reciprocal, and with
    ``poles`` a column for each sum that several powers, or a power and a logarithm, take; a
    shifted variable is such a sum."""
    m = dm.Model("divisors")
    x = [m.continuous(f"x{i}", lb=0.1, ub=3) for i in range(3)]
    y = m.continuous("y", lb=-1, ub=2)
    u = x[0] + 0.5 * x[1] - 2
    m.minimize(x[0] + 2 * x[1] - 0.3 * y)
    for body in (x[0] / u, x[1] * x[2] / u, 1 / u, 1 / y, x[2] / y, x[0] / y**3):
        m.subject_to(body <= 7)
    if poles:
        for body in (x[1] / u**3, u**-3, dm.log(x[1] + x[2]), x[0] / (x[1] + x[2])):
            m.subject_to(body <= 5)
        v = 3 * y - 0.7
        for body in (1 / v, x[0] / v**3):
            m.subject_to(body <= 5)
    return m


MODELS = {
    "nested": _nested,
    "maximize": _maximize,
    "open": _open_column,
    "functions": _functions,
    "entropies": _entropies,
    "divisors": _divisors,
    "poles": partial(_divisors, poles=True),
}
NL = ["dispatch", "nvs13", "st_e13", "ex1226", "ex14_1_9", "nvs08", "st_e36", "tspn05"]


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
    assert (fp.size > 0) == (name in ("open", "ex14_1_9"))
    if name in ("functions", "entropies"):
        # `t ln t` has a tighter enclosure than Python's product, and `log2`, `sin`, ...
        # round the last bit differently.
        for side, sign in (("global_lo", 1), ("global_hi", -1)):
            inside = sign * (np.asarray(rs[side]) - np.asarray(py[side]))
            assert np.all(inside >= -1e-12 * (1 + np.abs(py[side])))
            assert np.sum(inside > 1e-9) <= (1 if name == "functions" else 4)
            py[side] = rs[side].copy()
    # A power that is no integer goes through ``exp`` in three of these, and ``poles`` has a
    # logarithm.
    exp = name in ("ex1226", "ex14_1_9", "st_e36", "poles")
    assert _differing_keys(py, rs, exp) == []
    if name == "functions":
        assert set(rs["term_kind"]) == {1, 2, 3, 4, 5} and "norm_spec" in rs
        assert set(rs["uni_meta"][1::4]) == {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
    # The comparison sees a change in the last bit of any one array, a box's inward.
    rs["global_hi"] = np.append(rs["global_hi"][:-1], np.nextafter(py["global_hi"][-1], -9e99))
    assert _differing_keys(py, rs, exp) == ["global_hi"]


def _node_bound_of_a_fourth_power():
    """The kernel's bound of ``x**4`` over ``[-2, 3]``, from a problem that leaves the column of
    the power open below: what is left is the range that the node gives it."""
    m = dm.Model("m")
    x = m.continuous("x", lb=-2, ub=3)
    m.minimize(x**4)
    s = build_spatial_kernel_spec(m, bounds=_box(m))
    (out,) = s["term_out"]
    s["global_lo"][out] = -1e3
    none = {"cut_ptr": np.zeros(1, np.int64), "cut_cols": np.zeros(0, np.int64)}
    none |= {"cut_coeffs": np.zeros(0), "cut_rhs": np.zeros(0)}
    s = {k: v for k, v in s.items() if not k.startswith("meta_")}
    lo, hi = s["global_lo"].copy(), s["global_hi"].copy()
    return solve_spatial_node_py(**s, lo=lo, hi=hi, **none)["bound"]


def test_a_node_gives_a_power_its_own_range():
    assert _node_bound_of_a_fourth_power() == pytest.approx(0.0, abs=1e-9)


_WITHOUT_POWER_RANGE = """
import numpy as np
import test_2610_rust_spatial_build as t

assert -54.1 < t._node_bound_of_a_fourth_power() < -0.5, t._node_bound_of_a_fourth_power()
for name in [*t.MODELS, *t.NL]:
    t.test_equals_the_python_producer(name)
m = t.dm.Model("m")
x, y = m.continuous("x", lb=-2, ub=3), m.continuous("y", lb=-1, ub=1)
m.minimize(x**4 + y * x)
lo, hi = t._box(m)
py = t.build_spatial_kernel_spec(m, bounds=(lo, hi))
rs, why = t.build_spatial_spec_py(t.readonly_model_repr(m), lo, hi)
assert why is None, why
lows = [float(np.min(np.abs(np.asarray(s["global_lo"]) + 54.0))) for s in (py, rs)]
assert max(lows) < 1e-9, lows
print("COMPARED", len(t.MODELS) + len(t.NL) + 1)
"""


def test_the_kernel_and_both_producers_read_the_power_range_switch():
    """``DISCOPT_POWER_RANGE=0``: ``x**4`` over ``[-2, 3]`` has -54 for its lower end in both.

    In a process of its own: the extension reads the switch once.
    """
    here = str(Path(__file__).parent)
    env = dict(os.environ, DISCOPT_POWER_RANGE="0")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [here, env.get("PYTHONPATH")]))
    run = [sys.executable, "-c", _WITHOUT_POWER_RANGE]
    out = subprocess.run(run, env=env, capture_output=True, text=True, timeout=240)
    assert out.returncode == 0, out.stdout + out.stderr
    assert f"COMPARED {len(MODELS) + len(NL) + 1}" in out.stdout


_WITHOUT_ENTROPY_FORMS = """
import test_2610_rust_spatial_build as t

t.test_equals_the_python_producer("entropies")
m = t._entropies()
lo, hi = t._box(m)
own = t.build_spatial_kernel_spec(m, bounds=(lo, hi))
print("PRODUCTS", len(own["blf_w"]))
"""


def test_both_producers_read_the_entropy_forms_switch():
    """``DISCOPT_ENTROPY_FORMS=0``: ``1.2 * x`` times ``log(x)`` is a product of two columns."""
    here = str(Path(__file__).parent)
    products = []
    for on in "01":
        env = dict(os.environ, DISCOPT_ENTROPY_FORMS=on)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [here, env.get("PYTHONPATH")]))
        run = [sys.executable, "-c", _WITHOUT_ENTROPY_FORMS]
        out = subprocess.run(run, env=env, capture_output=True, text=True, timeout=240)
        assert out.returncode == 0, out.stdout + out.stderr
        products.append(int(out.stdout.split("PRODUCTS")[1]))
    assert products[0] > products[1], products


def _power(p, t):
    return t**p


def _last(s, r):
    """Last column and coefficient of fixed row ``r``."""
    e = s["fixed_row_ptr"][r + 1] - 1
    return int(s["fixed_cols"][e]), float(s["fixed_coeffs"][e])


def _lift(s, x):
    """The lifted columns at ``x``, from the term descriptors alone."""
    n, n_cols = s["n_orig"], s["n_cols"]

    def row(prefix, k, cst):
        q = slice(s[f"{prefix}ptr"][k], s[f"{prefix}ptr"][k + 1])
        return s[f"{prefix}cols"][q], s[f"{prefix}coeffs"][q], cst

    atoms = [
        None,
        np.exp,
        np.log,
        np.log10,
        np.log2,
        np.sqrt,
        None,
        np.sin,
        np.cos,
        lambda t: t * np.log(t),
        np.abs,
        np.tanh,
    ]
    defs = {}
    for k, w in enumerate(s["blf_w"]):
        a = row("blf_a_", k, s["blf_a_const"][k])
        defs[int(w)] = ([a, row("blf_b_", k, s["blf_b_const"][k])], float)
    for k, w in enumerate(s["term_out"]):
        kind = s["term_kind"][k]
        c, d = (1.0, 0.0) if kind == 1 else (s["term_coeff"][k], s["term_cst"][k])
        form = (s["term_i"][k : k + 1], np.array([c]), d)
        p = {1: float(s["term_p"][k]), 2: 2.0, 3: 0.5, 4: s["term_pexp"][k], 5: None}[kind]
        defs[int(w)] = ([form], np.abs if p is None else partial(_power, p))
    for k in range(len(s["uni_ptr"]) - 1):
        w, atom, p, c = s["uni_meta"][4 * k : 4 * k + 4]
        if atom == 6:  # the log-space rows of a product that has its own columns
            j = int(s["uni_cols"][s["uni_ptr"][k]])
            r = next(r for r in range(len(s["fixed_rhs"])) if _last(s, r) == (j, 1.0))
            q = slice(s["fixed_row_ptr"][r], s["fixed_row_ptr"][r + 1] - 1)
            defs[j] = ([(s["fixed_cols"][q], -s["fixed_coeffs"][q], 0.0)], float)
            continue
        defs[int(w)] = ([row("uni_", k, c)], atoms[int(atom)] or partial(_power, p))
    for j in set(range(n, n_cols)) - set(defs):  # a sum with a column: rows alone define it
        r = next(r for r in range(len(s["fixed_rhs"])) if _last(s, r) == (j, 1.0))
        q = slice(s["fixed_row_ptr"][r], s["fixed_row_ptr"][r + 1] - 1)
        defs[j] = ([(s["fixed_cols"][q], -s["fixed_coeffs"][q], s["fixed_rhs"][r])], float)

    z = np.full(n_cols, np.nan)
    z[:n] = x
    while np.isnan(z).any():
        before = np.isnan(z).sum()
        for w, (forms, f) in defs.items():
            z[w] = f(np.prod([c @ z[j] + d for j, c, d in forms]))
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
        a = np.maximum(lo, np.minimum(hi - 1, -50))
        x = rng.uniform(a, np.minimum(hi, a + 100))
        z = _lift(s, x)
        cost = s["c"] @ z + s["meta_obj_offset"]
        size = np.abs(s["c"] * z).sum() + abs(s["meta_obj_offset"]) + 1
        assert abs(cost - s["meta_obj_sense_sign"] * rep.evaluate_objective(x)) <= 1e-12 * size
        # The rows of `|t|` and of the log-space sums come first, mixed with the
        # model's own; find each model row by its activity.
        size = np.add.reduceat(
            np.append(np.abs(s["fixed_coeffs"] * z[s["fixed_cols"]]), 0), s["fixed_row_ptr"][:-1]
        )
        size += np.abs(s["fixed_rhs"]) + 1
        act = np.add.reduceat(
            np.append(s["fixed_coeffs"] * z[s["fixed_cols"]], 0), s["fixed_row_ptr"][:-1]
        )
        act -= s["fixed_rhs"]
        r = 0
        for i, con in enumerate(m._constraints):
            body = rep.evaluate_constraint(i, x) - float(con.rhs)
            for sign in {"<=": (1,), ">=": (-1,), "==": (1, -1)}[con.sense]:
                while abs(act[r] - sign * body) > 1e-12 * size[r]:
                    assert act[r] <= 1e-12 * size[r], "a row that is not the model's cuts x"
                    r += 1
                r += 1
                compared += 1
        assert np.all(z >= s["global_lo"] - 1e-9 * (1 + abs(z)))
        assert np.all(z <= s["global_hi"] + 1e-9 * (1 + abs(z)))
    assert compared >= 5 * len(m._constraints) > 0


@pytest.mark.parametrize(
    ("body", "kind"),
    [
        (lambda x, y, z: dm.tan(x), "function"),
        (lambda x, y, z: (x - 3) ** y, "exponent"),
        (lambda x, y, z: (x * y + z) ** 65, "exponent"),
    ],
)
def test_refuses_by_name(body, kind):
    m = dm.Model("no")
    x, y, z = (m.continuous(n, lb=1, ub=2) for n in "xyz")
    m.minimize(body(x, y, z))
    s, why = build_spatial_spec_py(readonly_model_repr(m), np.ones(3), 2 * np.ones(3))
    assert s is None
    assert why.split(":")[0] == kind


def test_covers_variable_powers_and_extremes():
    """Their values are checked in ``spatial_build.rs`` and in the solver crate's tests."""
    m = dm.Model("yes")
    x, y, z = (m.continuous(n, lb=1, ub=2) for n in "xyz")
    m.minimize(x**y + dm.maximum(y, z))
    s, why = build_spatial_spec_py(readonly_model_repr(m), np.ones(3), 2 * np.ones(3))
    assert why is None
    assert s["n_orig"] == 3


def test_the_crate_searches_with_the_options_of_the_default_solve(monkeypatch):
    """``default_tree_config`` is a copy of what ``solver.py`` passes to the kernel; four
    options moved in Python and not there (#2610). ``no_side`` differs on purpose: with it the
    kernel route ends with a bound of -1e12 where it had none, and then does not try the
    relaxation of its root that proves the model (``test_issue1043_incumbent_crossover``)."""
    import os
    import re

    from discopt import solver as s

    for name in [n for n in os.environ if n.startswith("DISCOPT_KERNEL_")]:
        monkeypatch.delenv(name)
    source = Path(__file__).parents[2] / "crates/discopt-core/src/bnb/spatial_solve.rs"
    body = source.read_text().split("pub fn default_tree_config")[1].split("\n}\n")[0]
    rust = dict(re.findall(r"^ {8}(\w+): ([\w.]+),$", body, re.M))
    cut, uni = s._kernel_convex_cut_rounds(), s._kernel_uni_tangent_cut_rounds()
    python = {
        "pseudocost_branching": s._kernel_pseudocost_branching_enabled(),
        "pseudocost_reliability": s._kernel_pseudocost_reliability(),
        "inference_weight": s._kernel_inference_branching_enabled() * s._KERNEL_INFERENCE_WEIGHT,
        "strong_branch_warm": s._kernel_strong_branch_warm_enabled(),
        "cut_rounds_root": cut[0],
        "cut_rounds_node": cut[1],
        "cut_split_forms": s._kernel_convex_cut_split(),
        "uni_cut_rounds_root": uni[0],
        "uni_cut_rounds_node": uni[1],
        "minor_cut_rounds_root": s._kernel_minor_cut_rounds(),
        "int_fix_probe": s._kernel_int_probe_enabled(),
        **s._kernel_spatial_branching_kwargs(),
    }
    assert rust.pop("no_side") == "NO_SIDE"
    got = {k: {"true": True, "false": False}.get(v) for k, v in rust.items()}
    got = {k: float(rust[k]) if v is None else v for k, v in got.items()}
    assert {k: got.get(k) for k in python} == python
