"""#2894: two ways the spatial routes lost a feasible point they could have had.

* W2: the heuristics-first point was handed to the native kernel only when the kernel's
  model was the declared model OBJECT. Every pass that returns a rewritten model
  (factorable reform, multilinear split, ...) dropped it.
* W3: an NLP with more equality rows than free columns is refused before iteration 0
  (``Not_Enough_Degrees_Of_Freedom``), so every local NLP on a formulation that states
  redundant equalities (MINLPLib's ``pooling_*stp``) ended with no point.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest


@pytest.fixture
def seed():
    """Publish a heuristics-first point for the test."""
    tokens = []

    def publish(model, x):
        tokens.append(S._HEUR_FIRST_SEED.set((model, np.asarray(x, dtype=float))))

    S.HEUR_FIRST_STATS.clear()
    yield publish
    for t in reversed(tokens):
        S._HEUR_FIRST_SEED.reset(t)


def _model(names=("x", "y"), aux=False):
    m = dm.Model("m")
    x = m.continuous(names[0], lb=0.0, ub=4.0)
    y = m.continuous(names[1], lb=0.0, ub=4.0)
    if aux:
        w = m.continuous("_aux0", lb=0.0, ub=16.0)
        v = m.continuous("_aux1", lb=0.0, ub=64.0)
        m.subject_to(v == w * x)  # depends on the next row's column
        m.subject_to(w == x * y)
        m.minimize(v + w)
    else:
        m.minimize(x * y)
    return m


def test_no_seed_maps_to_none():
    assert S._HEUR_FIRST_SEED.get() is None
    assert S._heur_first_kernel_point(_model(), 2) is None


def test_seed_survives_a_replaced_model_object(seed):
    seed(_model(), [2.0, 3.0])
    np.testing.assert_array_equal(S._heur_first_kernel_point(_model(), 2), [2.0, 3.0])
    assert S.HEUR_FIRST_STATS["kernel_seed_mapped"] == 1


def test_appended_aux_columns_are_filled_from_their_rows(seed):
    seed(_model(), [2.0, 3.0])
    x = S._heur_first_kernel_point(_model(aux=True), 4)
    np.testing.assert_allclose(x, [2.0, 3.0, 6.0, 12.0], atol=1e-9)


def test_other_columns_are_not_seeded(seed):
    seed(_model(), [2.0, 3.0])
    assert S._heur_first_kernel_point(_model(names=("x", "z")), 2) is None
    assert S.HEUR_FIRST_STATS["kernel_seed_other_model"] == 1


def test_undetermined_aux_column_is_not_guessed(seed):
    seed(_model(), [2.0, 3.0])
    m = _model()
    m.continuous("_aux0", lb=0.0, ub=1.0)  # no row defines it
    assert S._heur_first_kernel_point(m, 3) is None


def test_solve_seeds_the_kernel_on_a_rewritten_model(monkeypatch):
    """End to end: the factorable reform lifts ``x*x*y``, so the kernel's model is not
    the declared object; the point is still offered to it."""
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    kernel_models = []
    real = S._try_native_spatial_kernel

    def spy(model, *a, **k):
        kernel_models.append(model)
        return real(model, *a, **k)

    monkeypatch.setattr(S, "_try_native_spatial_kernel", spy)
    m = dm.Model("lift")
    x = m.continuous("x", lb=0.5, ub=3.0)
    y = m.continuous("y", lb=0.5, ub=3.0)
    n = m.integer("n", lb=0, ub=3)
    m.subject_to(x * x * y + n >= 4.0)
    m.subject_to(x * y * y + n <= 8.0)  # no trivial point, so the phase runs
    m.minimize(x * y + n + (x - 1.0) ** 2)
    S.HEUR_FIRST_STATS.clear()
    r = m.solve(time_limit=60, heuristics={"early_primal": False})
    assert r.status == "optimal"
    assert kernel_models and kernel_models[0] is not m, "the premise: a rewritten model"
    assert S.HEUR_FIRST_STATS["kernel_seed_checked"] >= 1
    assert S.HEUR_FIRST_STATS["kernel_seed_other_model"] == 0


# --------------------------------------------------------------------- DOF slab
_DOF = -10


def _redundant(rhs3: float):
    """Three equality rows on two columns: ``x + y == 3``, ``x*y == 2`` and the implied
    ``x**2 + y**2 == 5`` (``rhs3 = 5``); any other ``rhs3`` is inconsistent."""
    m = dm.Model("dof")
    x = m.continuous("x", lb=0.0, ub=5.0)
    y = m.continuous("y", lb=0.0, ub=5.0)
    m.minimize(x)
    m.subject_to(x + y == 3.0)
    m.subject_to(x * y == 2.0)
    m.subject_to(x**2 + y**2 == rhs3)
    return m


def _nlp(m, slab=True):
    pytest.importorskip("pounce")
    from discopt.solvers.nlp_pounce import dof_slab_scope, solve_nlp

    with dof_slab_scope(slab):
        return solve_nlp(S._make_evaluator(m), np.array([0.6, 2.5]), options={"print_level": 0})


def test_redundant_equalities_are_refused_without_the_slab(monkeypatch):
    monkeypatch.delenv("DISCOPT_NLP_DOF_SLAB", raising=False)
    assert _nlp(_redundant(5.0), slab=False).raw_status == _DOF
    monkeypatch.setenv("DISCOPT_NLP_DOF_SLAB", "0")
    assert _nlp(_redundant(5.0)).raw_status == _DOF


def test_undercover_polishes_a_model_with_redundant_equalities(monkeypatch):
    """The one caller that opts in: its sub-MIP fixes a cover, so the point it hands
    over is only as good as that fixing until the sub-NLP moves the cover columns."""
    from discopt import heuristics as H
    from discopt.validation.feasibility import verify_point

    def model():
        m = dm.Model("uc")
        x = m.continuous("x", lb=0.0, ub=4.0)
        y = m.continuous("y", lb=0.0, ub=4.0)
        w = m.continuous("w", lb=0.0, ub=16.0)
        z = m.continuous("z", lb=0.0, ub=32.0)
        for row in (w == x * y, z == 2.0 * x * y, z == 2.0 * w, z + w == 3.0 * x * y):
            m.subject_to(row)
        m.subject_to(x + y == 4.0)
        m.minimize(-w - 0.01 * x)
        return m

    objs = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_NLP_DOF_SLAB", flag)
        m = model()
        r = H.undercover(m, start=np.array([1.0, 3.0, 3.0, 6.0]), time_limit=20.0)
        assert r.x_flat is not None and verify_point(m, r.x_flat).ok
        objs[flag] = r.objective
    assert objs["0"] > -3.99, "the premise: unpolished, the point stays at its fixing"
    assert objs["1"] == pytest.approx(-4.02, abs=1e-3)


def test_redundant_equalities_solve_as_slabs(monkeypatch):
    from discopt.validation.feasibility import verify_point

    monkeypatch.delenv("DISCOPT_NLP_DOF_SLAB", raising=False)
    m = _redundant(5.0)
    r = _nlp(m)
    assert r.raw_status != _DOF
    np.testing.assert_allclose(r.x, [1.0, 2.0], atol=1e-5)
    assert verify_point(m, r.x).ok
    assert r.multipliers is not None and r.multipliers.shape == (3,)


def test_inconsistent_equalities_do_not_come_back_optimal(monkeypatch):
    from discopt.solvers import SolveStatus

    monkeypatch.delenv("DISCOPT_NLP_DOF_SLAB", raising=False)
    assert _nlp(_redundant(6.0)).status != SolveStatus.OPTIMAL


def test_slab_bounds_touch_only_equalities():
    from discopt.solvers.nlp_pounce import _DOF_SLAB_TOL, _slab_row_bounds

    cl = np.array([0.0, -np.inf, 200.0, 1.0])
    cu = np.array([0.0, 4.0, 200.0, 2.0])
    lo, hi = _slab_row_bounds(cl, cu)
    np.testing.assert_array_equal(lo[[1, 3]], cl[[1, 3]])
    np.testing.assert_array_equal(hi[[1, 3]], cu[[1, 3]])
    np.testing.assert_allclose(hi[[0, 2]] - lo[[0, 2]], [2 * _DOF_SLAB_TOL, 400 * _DOF_SLAB_TOL])
    assert np.all(lo <= cl) and np.all(hi >= cu), "a relaxation of the rows"


def test_the_scope_sets_the_iteration_limit_of_the_slab_solve_only(monkeypatch):
    """A limit meant for quick projections stopped the stiff slab problem of
    ``pooling_foulds5stp`` at -7.51 of -8, and the point was lost."""
    pytest.importorskip("pounce")
    from discopt.solvers import SolveStatus
    from discopt.solvers.nlp_pounce import dof_slab_scope, solve_nlp

    monkeypatch.delenv("DISCOPT_NLP_DOF_SLAB", raising=False)

    def run(m, max_iter):
        with dof_slab_scope(max_iter=max_iter):
            return solve_nlp(
                S._make_evaluator(m),
                np.array([0.6, 2.5]),
                options={"print_level": 0, "max_iter": 1},
            )

    assert run(_redundant(5.0), None).status == SolveStatus.ITERATION_LIMIT
    assert run(_redundant(5.0), 200).status == SolveStatus.OPTIMAL
    square = dm.Model("square")
    x, y = square.continuous("x", lb=0.0, ub=5.0), square.continuous("y", lb=0.0, ub=5.0)
    square.minimize((x - 1.0) ** 2 + x * y)
    square.subject_to(x * y == 2.0)
    assert run(square, 200).status == SolveStatus.ITERATION_LIMIT, "not refused: limit kept"


@pytest.mark.parametrize("own, want", [(None, "module"), (7, None)])
def test_undercover_raises_the_slab_limit_unless_the_caller_set_one(monkeypatch, own, want):
    from discopt._relax import undercover as U
    from discopt.solvers import nlp_pounce as NP

    seen = []
    scope = NP.dof_slab_scope

    def spy(enabled=True, max_iter=None):
        seen.append(max_iter)
        return scope(enabled, max_iter)

    monkeypatch.setattr(NP, "dof_slab_scope", spy)
    m = dm.Model("uc")
    x, y = m.continuous("x", lb=0.0, ub=4.0), m.continuous("y", lb=0.0, ub=4.0)
    m.subject_to(x * y >= 1.0)
    m.minimize(x + y)
    U.run_undercover(
        m,
        S._make_evaluator(m),
        [("start", np.array([1.0, 3.0]))],
        time_budget=20.0,
        nlp_options=None if own is None else {"max_iter": own},
    )
    assert seen == [U._SLAB_NLP_MAX_ITER if want == "module" else None]
