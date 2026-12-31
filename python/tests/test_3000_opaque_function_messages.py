"""What a solve of a model with an opaque function prints (#3000, #3001).

``dm.external``, ``dm.custom`` and ``dm.implicit`` are functions that discopt can call and not
look inside. The searches around them used to report that as a failure of their own, up to
hundreds of ``ERROR`` lines, before an answer that was right or a refusal that was clear.

POUNCE logs from Rust to ``logging`` and to file descriptor 2, so both are read here.
"""

from __future__ import annotations

import logging

import discopt.modeling as dm
import numpy as np
import pytest


def _sim(x):
    return np.asarray([float(x[0]) ** 2 * float(x[1]) + np.exp(float(x[1]))])


def _sim_jac(x):
    return np.asarray([[2.0 * x[0] * x[1], x[0] ** 2 + np.exp(x[1])]])


def _sim_hess(x):
    return np.asarray([[[2.0 * x[1], 2.0 * x[0]], [2.0 * x[0], np.exp(x[1])]]])


def _block(hess=_sim_hess):
    return dm.external(_sim, jac=_sim_jac, hess=hess, shape=(1,), name="sim")


def _model(*, integer, hess=_sim_hess, rhs=10.0):
    m = dm.Model("opaque")
    make = m.integer if integer else m.continuous
    y = make("y", shape=(2,), lb=1, ub=3)
    m.minimize(dm.sum(y))
    m.subject_to(_block(hess)(y)[0] >= rhs)
    return m, y


def _bowl():
    """The model of #3000: a block without ``hess`` that only a sampling search takes."""

    def f(x):
        return np.asarray((float(x[0]) - 1.5) ** 2 + (float(x[1]) - 0.5) ** 2)

    def jac(x):
        return np.asarray([2.0 * (float(x[0]) - 1.5), 2.0 * (float(x[1]) - 0.5)])

    m = dm.Model("bowl")
    x = m.continuous("x", shape=(2,), lb=0.0, ub=3.0)
    m.minimize(dm.external(f, jac=jac, shape=(), name="bowl")(x))
    return m, x


@pytest.fixture
def said(caplog, capfd):
    """Everything said at WARNING or above, or written to stdout or stderr."""

    def read():
        out, err = capfd.readouterr()
        records = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        return records, (out + err).strip()

    with caplog.at_level(logging.DEBUG):
        yield read


class TestSamplingSearch:
    @pytest.mark.parametrize("solver, evals", [("direct", 400), ("surrogate", 15)])
    def test_no_error_line_and_the_real_reason(self, solver, evals, said):
        m, x = _bowl()
        r = m.solve(solver=solver, max_evals=evals)
        records, written = said()
        assert r.status == "feasible"
        np.testing.assert_allclose(np.asarray(r.value(x)), [1.5, 0.5], atol=5e-2)
        assert "Hessian" not in " ".join(records) + written
        assert not written
        # One line, about the bound, with the reason that this solver never has one.
        assert len(records) == 1, records
        assert "sampling search" in records[0] and "epigraph" not in records[0]
        assert r.algorithm_route.startswith(solver)
        assert "sampling search" in r.solver_stats["lb_invalid_reason"]

    def test_a_local_search_still_refines_the_point(self):
        """The Hessian is approximated, not given up with the search that asked for it."""
        m, x = _bowl()
        r = m.solve(solver="direct", max_evals=60)
        np.testing.assert_allclose(np.asarray(r.value(x)), [1.5, 0.5], atol=1e-4)


class TestIntegerRefusal:
    def test_external_says_nothing_before_the_refusal(self, said):
        m, _ = _model(integer=True)
        with pytest.raises(ValueError) as err:
            m.solve(time_limit=20)
        records, written = said()
        assert records == [] and not written
        msg = str(err.value)
        assert "dm.external 'sim'" in msg and "integer/binary" in msg
        # What the caller can do, and not what is for a function of another kind.
        assert "solver='mip-nlp'" in msg and "solver='direct'" in msg
        assert "dm.custom" not in msg and "mcbox" not in msg.lower()

    def test_no_outer_approximation_without_a_hessian(self):
        m, _ = _model(integer=True, hess=None)
        with pytest.raises(ValueError, match="dm.external 'sim'") as err:
            m.solve(time_limit=20)
        assert "mip-nlp" not in str(err.value)
        assert "solver='direct'" in str(err.value)

    def test_a_disjunction_brings_the_integers(self, said):
        """Its binaries are not declared, so the searches run, and are quiet."""
        m = dm.Model("disjunction")
        x = m.continuous("x", shape=(2,), lb=1, ub=3)
        m.minimize(dm.sum(x))
        m.subject_to(_block()(x)[0] >= 10.0)
        m.either_or([[x[0] <= 1.5], [x[0] >= 2.5]])
        with pytest.raises(ValueError, match="dm.external 'sim'"):
            m.solve(time_limit=20)
        records, written = said()
        assert records == [] and not written

    def test_custom_keeps_its_own_advice(self, said):
        jnp = pytest.importorskip("jax.numpy")
        m = dm.Model("custom")
        y = m.integer("y", shape=(2,), lb=1, ub=3)
        m.minimize(dm.sum(y))
        # An array method, which the interval arithmetic has no rule for.
        f = dm.custom(lambda v: jnp.asarray(v).dot(jnp.asarray(v)), name="dot")
        m.subject_to(f(y) >= 10.0)
        with pytest.raises(ValueError, match="OUTSIDE the sound reduced-space"):
            m.solve(time_limit=20)
        assert said()[0] == []

    def test_implicit_is_named(self):
        jnp = pytest.importorskip("jax.numpy")
        m = dm.Model("implicit")
        v = m.continuous("v", lb=0.1, ub=50.0)
        m.integer("stages", lb=1, ub=5)
        t = m.implicit(
            lambda u, w: jnp.array([(w[0] - 10.0) * (w[0] + 0.5 * u[0]) - 0.6 * w[0] ** 2]),
            [v],
            n_unknowns=1,
            x0=jnp.array([20.0]),
        )
        m.minimize((t[0] - 18.0) ** 2)
        with pytest.raises(ValueError, match="dm.implicit 'implicit'") as err:
            m.solve(time_limit=20)
        assert "formulation='full_space'" in str(err.value)

    def test_the_recommended_solver_takes_the_model(self):
        """The message sends the caller to ``mip-nlp``."""
        m = dm.Model("taken")
        x = m.continuous("x", shape=(2,), lb=1, ub=3)
        b = m.binary("b")
        m.minimize(dm.sum(x) + 0.6 * b)
        m.subject_to(_block()(x)[0] >= 10.0 - 4.0 * b)
        r = m.solve(solver="mip-nlp", time_limit=20)
        assert r.status == "feasible" and not r.gap_certified
        at = np.asarray(r.value(x), dtype=float)
        assert _sim(at)[0] >= 10.0 - 4.0 * float(r.value(b)) - 1e-5

    def test_a_proof_from_the_other_rows_stands(self):
        """The refusal is of the function. That the rest has no point needs no relaxation."""
        m, y = _model(integer=True)
        m.subject_to(y[0] + y[1] >= 7)
        assert m.solve(time_limit=20).status == "infeasible"


class TestContinuous:
    def test_no_hessian_is_refused_without_an_error_line(self, said):
        m, _ = _model(integer=False, hess=None)
        with pytest.raises(ValueError, match="no Hessian"):
            m.solve(time_limit=20)
        records, written = said()
        assert records == [] and not written

    def test_the_missing_bound_is_put_down_to_the_function(self, said):
        m, y = _model(integer=False)
        r = m.solve(time_limit=20)
        records, _ = said()
        assert r.status == "feasible" and r.bound is None
        assert _sim(np.asarray(r.value(y)))[0] == pytest.approx(10.0, abs=1e-4)
        about = [t for t in records if "dual bound" in t]
        assert len(about) == 1, records
        assert "dm.external 'sim'" in about[0] and "epigraph" not in about[0]
