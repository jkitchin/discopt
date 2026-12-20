"""#2684: a wide LP's ``time_limit`` was overrun by work that never checked the clock.

Measured on the OR-Library ``us01`` LP (145 rows, 1,053,137 columns), the overrun at
``time_limit=5`` was +4.2 s and at ``time_limit=15`` +2.5 s, from four places, one
test group each:

* the pre-dispatch repr was marshalled twice: a fast-API (builder) model was never
  cached, so an unchanged model paid ~0.8 s per call (``_repr_cache``);
* the scaling diagnostic expanded each fast-API row through the general polynomial
  machinery, a heap-allocated factor list per term: 4.1 s (``scaling.rs``; its
  bit-for-bit equivalence is the Rust test
  ``linear_fast_path_matches_general_expansion``, the end-to-end check is here);
* HiGHS's dependent-equations presolve rule does not poll ``time_limit``: ~5 s on the
  reduced LP against a 3 s limit (``HighsEngine``);
* HiGHS starts its clock at ``run()``, so the time spent passing a large model to it
  was never charged to the limit (``HighsEngine``).
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import _repr_cache as rc


def _builder_model(seed: int = 0):
    rng = np.random.default_rng(seed)
    m = dm.Model("b")
    x = m.continuous("x", shape=(6,), lb=0, ub=1)
    y = m.continuous("y", lb=-2, ub=2)
    A = sp.random(4, 6, density=0.6, random_state=seed, format="csr")
    A.data = rng.uniform(-3, 3, A.data.size)
    m.add_linear_constraints(A, x, "<=", np.ones(4), name="r")
    m.add_linear_objective(rng.uniform(-1, 1, 6), x)
    m.subject_to(y + x[0] >= -1, name="e")
    return m, x, y


@pytest.fixture
def counted(monkeypatch):
    import discopt._rust as rust

    real = rust.model_to_repr
    calls: list[int] = []

    def spy(model, *a, **k):
        calls.append(1)
        return real(model, *a, **k)

    monkeypatch.setattr(rust, "model_to_repr", spy)
    return calls


# ---------------------------------------------------------------- the repr cache


def test_builder_generation_counts_every_mutation():
    from discopt._rust import PyModelBuilder

    b = PyModelBuilder()
    assert b.generation == 0
    m, x, _ = _builder_model()
    g0 = m._builder.generation
    assert g0 > 0
    m.add_linear_constraints(sp.csr_matrix(np.ones((1, 6))), x, "==", [1.0])
    assert m._builder.generation == g0 + 1
    m.add_linear_objective(np.ones(6), x)
    assert m._builder.generation == g0 + 2


def test_unchanged_builder_model_is_marshalled_once(counted):
    m, *_ = _builder_model()
    r1 = rc.readonly_model_repr(m)
    r2 = rc.readonly_model_repr(m)
    assert r1 is r2
    assert len(counted) == 1


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(
            lambda m, x, y: m.add_linear_constraints(
                sp.csr_matrix(np.ones((1, 6))), x, ">=", [0.5]
            ),
            id="builder_row",
        ),
        pytest.param(lambda m, x, y: m.add_linear_objective(np.ones(6), x), id="builder_obj"),
        pytest.param(lambda m, x, y: setattr(x, "ub", np.full(6, 0.5)), id="bound"),
        pytest.param(lambda m, x, y: m.subject_to(y <= 1), id="expression_row"),
        pytest.param(lambda m, x, y: m._materialize_builder_linear_rows(), id="materialised"),
    ],
)
def test_every_builder_change_is_a_miss(counted, mutate):
    import discopt._rust as rust

    m, x, y = _builder_model()
    r1 = rc.readonly_model_repr(m)
    mutate(m, x, y)
    r2 = rc.readonly_model_repr(m)
    assert r2 is not r1
    assert len(counted) == 2
    fresh = rust.model_to_repr(m, m._builder)
    assert r2.n_constraints == fresh.n_constraints
    assert r2.n_vars == fresh.n_vars
    for k in range(fresh.n_var_blocks):
        assert np.array_equal(np.asarray(r2.var_ub(k)), np.asarray(fresh.var_ub(k)))
    assert r2.scaling_diagnostics() == fresh.scaling_diagnostics()


# ------------------------------------------------- scaling diagnostic, fast path


def test_scaling_fast_path_matches_the_expression_model():
    """A fast-API model (fast path) and the same rows as expressions (general
    expansion) give the same diagnostic, field for field."""
    checks = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        A = sp.random(5, 7, density=0.5, random_state=seed, format="csr")
        A.data = 10.0 ** rng.uniform(-6, 6, A.data.size) * rng.choice([-1, 1], A.data.size)
        b = np.ones(5)

        fast = dm.Model("f")
        xf = fast.continuous("x", shape=(7,), lb=0, ub=1)
        fast.add_linear_constraints(A, xf, "<=", b, name="r")
        fast.minimize(xf[0])

        expr = dm.Model("e")
        xe = expr.continuous("x", shape=(7,), lb=0, ub=1)
        for i in range(5):
            row = A.getrow(i)
            if row.nnz:
                expr.subject_to(
                    sum(float(v) * xe[int(j)] for j, v in zip(row.indices, row.data)) <= 1.0,
                    name=f"r_{i}",
                )
        expr.minimize(xe[0])

        df = rc.readonly_model_repr(fast).scaling_diagnostics()
        de = rc.readonly_model_repr(expr).scaling_diagnostics()
        for key in ("worst_row_dynamic_range", "worst_col_dynamic_range", "worst_col_index"):
            assert df[key] == pytest.approx(de[key], rel=1e-12), (seed, key)
            checks += 1
    assert checks == 60


# ------------------------------------------------------------------ HighsEngine


def _std_form():
    from discopt.solvers.lp_milp_highs import StdForm

    # Two copies of one row: a dependent equation for HiGHS's presolve to find.
    return StdForm.from_arrays(
        c=[1.0, 2.0, 3.0],
        A=np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        b=[1.0, 1.0],
        xl=np.zeros(3),
        xu=np.ones(3),
    )


@pytest.fixture
def option_spy(monkeypatch):
    highspy = pytest.importorskip("highspy")
    seen: list[tuple[str, object]] = []
    real = highspy.Highs.setOptionValue

    def spy(self, key, value):
        seen.append((key, value))
        return real(self, key, value)

    monkeypatch.setattr(highspy.Highs, "setOptionValue", spy)
    return seen


@pytest.mark.requires_highs
def test_dependent_equations_rule_is_off_on_a_presolved_run(option_spy, monkeypatch):
    from discopt.solvers.lp_std_engine import HighsEngine

    monkeypatch.delenv("DISCOPT_LP_HIGHS_SKIP_DEPENDENT_EQ", raising=False)
    raw = HighsEngine().solve(_std_form(), time_limit=None, presolve=None, tight_tolerances=True)
    assert raw.status == "optimal"
    assert ("presolve_rule_off", 1 << 10) in option_spy


@pytest.mark.requires_highs
@pytest.mark.parametrize(
    "presolve, env", [(False, None), (None, "0")], ids=["no_presolve", "opt_out"]
)
def test_dependent_equations_rule_is_left_alone(option_spy, monkeypatch, presolve, env):
    from discopt.solvers.lp_std_engine import HighsEngine

    if env is None:
        monkeypatch.delenv("DISCOPT_LP_HIGHS_SKIP_DEPENDENT_EQ", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_LP_HIGHS_SKIP_DEPENDENT_EQ", env)
    raw = HighsEngine().solve(
        _std_form(), time_limit=None, presolve=presolve, tight_tolerances=True
    )
    assert raw.status == "optimal"
    assert not [v for k, v in option_spy if k == "presolve_rule_off"]


@pytest.mark.requires_highs
def test_model_handover_is_charged_to_the_time_limit(option_spy, monkeypatch):
    """The limit HiGHS runs under is what is left after the model was passed."""
    from discopt.solvers import lp_milp_highs
    from discopt.solvers.lp_std_engine import HighsEngine

    real = lp_milp_highs._pass_model

    def slow_pass(*a, **k):
        time.sleep(0.3)
        return real(*a, **k)

    monkeypatch.setattr(lp_milp_highs, "_pass_model", slow_pass)
    raw = HighsEngine().solve(_std_form(), time_limit=5.0, presolve=None, tight_tolerances=True)
    assert raw.status == "optimal"
    limits = [float(v) for k, v in option_spy if k == "time_limit"]
    assert limits[0] == 5.0 and len(limits) == 2
    assert limits[-1] <= 4.7 + 1e-9  # the 0.3 s handover was charged

    option_spy.clear()
    raw = HighsEngine().solve(_std_form(), time_limit=0.2, presolve=None, tight_tolerances=True)
    assert raw.status == "time_limit"  # spent before run(): HiGHS is not started
