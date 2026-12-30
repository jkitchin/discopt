"""``nlp_solver="ipm"`` / ``"sparse_ipm"`` are aliases of ``"pounce"``, and route as it does.

The aliases used to be rewritten to ``"pounce"`` only on the NLP/MINLP path of
``solve_model``. The Rust crate's eligibility check (``_crate_declines``) ran before that
and read the alias as a non-default option, so on main ``01b992112`` the MINLP below ran
the Python spatial tree under ``"ipm"`` (objective ``-6.2434535465051875``) and the
``discopt-solver`` crate under ``"pounce"`` (``-6.243453546505186``); the LP/QP routes'
``prefer_pounce=nlp_solver == "pounce"`` likewise saw a different value. The alias is now
resolved at the entry of ``Model.solve`` and ``solve_model``, once, with a
``FutureWarning`` (the JAX IPM it named is retired).
"""

from __future__ import annotations

import warnings

import discopt.modeling as dm
import pytest
from discopt.solver import solve_model


def _lp():
    m = dm.Model("lp")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.minimize(-x - 2 * y)
    m.subject_to(x + y <= 5)
    return m


def _qp():
    m = dm.Model("qp")
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=-3, ub=3)
    m.minimize((x - 1) ** 2 + (y + 0.5) ** 2 + x * y)
    m.subject_to(x + y >= 1)
    return m


def _nlp():
    m = dm.Model("nlp")
    x = m.continuous("x", lb=0.5, ub=4)
    y = m.continuous("y", lb=0.5, ub=4)
    m.minimize((x - 1) ** 2 + dm.exp(y) + x * y)
    m.subject_to(x + y >= 2)
    return m


def _minlp():
    m = dm.Model("minlp")
    x = m.continuous("x", lb=-2, ub=3)
    y = m.integer("y", lb=0, ub=3)
    m.minimize(x**4 - 3 * x**2 + x * y)
    m.subject_to(x + y <= 2)
    return m


def _solve(entry, build, nlp_solver, **how):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        if entry == "Model.solve":
            res = build().solve(nlp_solver=nlp_solver, time_limit=30, **how)
        else:
            res = solve_model(build(), nlp_solver=nlp_solver, time_limit=30, **how)
    deprecations = [w for w in rec if "is deprecated" in str(w.message) and "ipm" in str(w.message)]
    return res, deprecations


@pytest.mark.parametrize("alias", ["ipm", "sparse_ipm"])
@pytest.mark.parametrize("entry", ["Model.solve", "solve_model"])
@pytest.mark.parametrize("build", [_lp, _qp, _nlp, _minlp], ids=lambda b: b.__name__[1:])
def test_alias_routes_and_solves_as_pounce(build, entry, alias):
    ref, ref_warnings = _solve(entry, build, "pounce")
    res, alias_warnings = _solve(entry, build, alias)
    assert ref_warnings == []
    assert res.algorithm_route == ref.algorithm_route
    assert res.status == ref.status == "optimal"
    assert res.objective == ref.objective  # bit-identical: the same engine ran
    assert res.gap_certified == ref.gap_certified
    # One warning, attributed to the caller's line rather than discopt's internals.
    assert len(alias_warnings) == 1
    w = alias_warnings[0]
    assert w.category is FutureWarning
    assert f"nlp_solver={alias!r}" in str(w.message) and "POUNCE" in str(w.message)
    assert w.filename == __file__


def test_minlp_alias_reaches_the_rust_crate_like_pounce():
    """The case that diverged: the alias kept the model off the crate."""
    ref, _ = _solve("Model.solve", _minlp, "pounce")
    res, _ = _solve("Model.solve", _minlp, "ipm")
    if not ref.algorithm_route.startswith("rust-"):
        pytest.skip(f"this build does not send the model to the crate: {ref.algorithm_route}")
    assert res.algorithm_route == ref.algorithm_route


@pytest.mark.parametrize("alias", ["ipm", "sparse_ipm"])
def test_alias_under_solver_pounce_is_pounce(alias):
    """``solver="pounce"`` accepts ``nlp_solver="pounce"``, so it accepts its alias too."""
    ref = _lp().solve(solver="pounce", nlp_solver="pounce")
    with pytest.warns(FutureWarning, match="is deprecated"):
        res = _lp().solve(solver="pounce", nlp_solver=alias)
    assert res.algorithm_route == ref.algorithm_route == "pounce:lp-ipm"
    assert res.objective == ref.objective
