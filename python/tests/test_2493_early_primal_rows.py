"""#2493: two more candidate sources for the #2471 early primal pass.

1. **Binary-product rows.** A row whose quadratic terms each multiply a binary
   column by a binary or bounded column is linearized exactly (one auxiliary column
   per product, with three tie rows for two binaries and four for a binary times a
   bounded column; ``b*b = b``) and joins the rows Feasibility Jump and the dives
   read.
   On telecomsp_metro every one of its 3528 nonlinear rows is of this kind; the pass
   saw only its 1550 linear rows, and the integer points it built violated the
   others (the polishes ran 15-20 s and failed). Over the linearized rows Feasibility
   Jump finds a verified point in 0.7 s.
2. **The model's declared starting point** (``Model._initial_point``: a ``.nl`` file's
   ``x`` segment, or ``set_initial_point``) is tried first. On arki0011 it is
   feasible as is, at the best known objective; SCIP's first point there, at 0.0 s,
   came from "other solutions", and discopt's 30 s solve found none.

Every candidate is still judged by ``verify_point`` on the declared model, so neither
source can admit an infeasible point.

The ``run`` tests below fail before this change: the pass returned ``None`` on both
models.
"""

from __future__ import annotations

import itertools
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _early_primal as ep
from discopt.validation.feasibility import verify_point


def _binprod_model():
    """Every row is quadratic in binaries, so the pass's rows were empty before
    #2493: the trivial and lock points (all zero) violate both rows, Feasibility Jump
    and the dives had nothing to run on, and a polish with the integers fixed at zero
    is infeasible. The first row forces ``y0 = y1 = y2 = 1``."""
    m = dm.Model("binprod_2493")
    y = m.binary("y", shape=(4,))
    x = m.continuous("x", lb=0.0, ub=2.0)
    m.subject_to(y[0] * y[1] + y[2] * y[2] >= 2.0)
    m.subject_to(y[0] * y[1] + y[1] * y[3] - y[2] >= 0.0)
    m.minimize((x - 1.0) ** 2 + y[0] + y[1] + y[2] + y[3])
    return m


def test_binary_product_rows_are_linearized_exactly():
    m = _binprod_model()
    r = ep.linear_rows(m)
    assert r.n == 5
    assert r.m_binprod == 2 and r.n_linear == 0
    # Products y0*y1 (in both rows, one auxiliary column) and y1*y3; y2*y2 is y2.
    assert r.n_aux == 2
    assert r.A.shape == (2 + 3 * r.n_aux, r.n + r.n_aux)
    assert not r.int_mask[r.n :].any()
    np.testing.assert_array_equal(r.lb[r.n :], 0.0)
    np.testing.assert_array_equal(r.ub[r.n :], 1.0)

    # At every binary point the linearized rows, with each auxiliary column at the
    # value its product rows force, accept the point exactly when the model does.
    A = r.A.toarray()
    checked = 0
    for bits in itertools.product((0.0, 1.0), repeat=4):
        y = np.array(bits)
        x = np.concatenate([y, [1.0]])
        aux = np.array([y[0] * y[1], y[1] * y[3]])
        z = np.concatenate([x, aux])
        act = A @ z
        lin_ok = bool(np.all(act >= r.lo - 1e-9) and np.all(act <= r.up + 1e-9))
        model_ok = bool(verify_point(m, x).ok)
        assert lin_ok == model_ok, bits
        # The product rows admit no other auxiliary value at a binary point.
        for k in range(r.n_aux):
            z2 = z.copy()
            z2[r.n + k] = 1.0 - aux[k]
            act2 = A[2:] @ z2
            assert not np.all((act2 >= r.lo[2:] - 1e-9) & (act2 <= r.up[2:] + 1e-9)), (bits, k)
        checked += 1
    assert checked == 16


def _bc_model():
    """Products of a binary with bounded integer and continuous columns. The first
    row forces ``z0 = 1`` and ``x >= 1``; the second ``z1 = 1`` and ``k >= 3``; the
    zero point violates both, and with ``z`` fixed at zero (the trivial, lock and
    zero-relaxation points) no polish can repair them; the third rules out the
    all-upper point."""
    m = dm.Model("binary_bounded_2493")
    z = m.binary("z", shape=(2,))
    x = m.continuous("x", lb=-2.0, ub=3.0)
    k = m.integer("k", lb=1, ub=4)
    m.subject_to(z[0] * x >= 1.0)
    m.subject_to(2 * z[1] * k + z[0] * z[1] >= 7.0)
    m.subject_to(z[0] * x + z[1] * k <= 6.0)  # rules out the all-upper point
    m.minimize((x - 2.0) ** 2 + k + z[0] + z[1])
    return m


def test_binary_times_bounded_products_are_linearized_exactly():
    m = _bc_model()
    r = ep.linear_rows(m)
    assert r.m_binprod == 3 and r.n_linear == 0
    # Products z0*x, z1*k (four tie rows each) and z0*z1 (three).
    assert r.n_aux == 3
    assert r.A.shape == (3 + 4 + 4 + 3, r.n + r.n_aux)
    # Auxiliary boxes: [min(L, 0), max(U, 0)] for a bounded factor, [0, 1] for two
    # binaries. Pair keys are ordered (z0, z1), (z0, x), (z1, k).
    np.testing.assert_array_equal(r.lb[r.n :], [0.0, -2.0, 0.0])
    np.testing.assert_array_equal(r.ub[r.n :], [1.0, 3.0, 4.0])

    A = r.A.toarray()
    tie = slice(3, None)
    checked = 0
    for z0, z1 in itertools.product((0.0, 1.0), repeat=2):
        for xv in np.linspace(-2.0, 3.0, 11):
            for kv in (1.0, 2.0, 3.0, 4.0):
                x = np.array([z0, z1, xv, kv])
                aux = np.array([z0 * z1, z0 * xv, z1 * kv])
                v = np.concatenate([x, aux])
                act = A @ v
                lin_ok = bool(np.all(act >= r.lo - 1e-9) and np.all(act <= r.up + 1e-9))
                assert lin_ok == bool(verify_point(m, x).ok), (z0, z1, xv, kv)
                # The tie rows and the auxiliary box admit no other auxiliary
                # value at a binary point.
                for a in range(r.n_aux):
                    for d in (-0.5, 0.5):
                        v2 = v.copy()
                        v2[r.n + a] += d
                        act2 = A[tie] @ v2
                        in_box = r.lb[r.n + a] <= v2[r.n + a] <= r.ub[r.n + a]
                        assert not (
                            in_box
                            and np.all((act2 >= r.lo[tie] - 1e-9) & (act2 <= r.up[tie] + 1e-9))
                        ), (z0, z1, xv, kv, a, d)
                checked += 1
    assert checked == 176


def test_unbounded_and_continuous_products_are_not_linearized():
    m = dm.Model("not_linearized")
    y = m.binary("y", shape=(2,))
    x = m.continuous("x", lb=0.0, ub=2.0)
    w = m.continuous("w", lb=0.0)  # no finite upper bound
    m.subject_to(y[0] * y[1] >= 1.0)
    m.subject_to(x * w <= 1.5)  # continuous x continuous
    m.subject_to(w * y[0] <= 1.5)  # binary x unbounded
    m.subject_to(x * x + y[1] <= 3.0)  # square of a non-binary column
    m.minimize(x + w + y[0] + y[1])
    r = ep.linear_rows(m)
    assert r.m_binprod == 1 and r.n_aux == 1


def test_run_finds_a_point_through_binary_times_bounded_rows(monkeypatch):
    import discopt._relax.primal_heuristics as ph

    m = _bc_model()
    monkeypatch.setattr(ph, "subnlp", lambda *a, **k: None)
    seed = ep.run(m, deadline=time.perf_counter() + 5.0)
    assert seed is not None
    assert seed.source in ("fj", "clique", "shift"), seed.source
    vr = verify_point(m, seed.x, with_objective=True)
    assert vr.ok


def test_run_finds_a_point_through_the_linearized_rows(monkeypatch):
    import discopt._relax.primal_heuristics as ph

    m = _binprod_model()
    # The point must come from the heuristics over the linearized rows themselves,
    # not from a polish.
    monkeypatch.setattr(ph, "subnlp", lambda *a, **k: None)
    seed = ep.run(m, deadline=time.perf_counter() + 5.0)
    assert seed is not None
    assert seed.source in ("fj", "clique", "shift"), seed.source
    assert seed.x.shape == (5,)
    vr = verify_point(m, seed.x, with_objective=True)
    assert vr.ok
    assert vr.objective == pytest.approx(seed.objective, rel=1e-9, abs=1e-9)


def test_all_linear_decline_ignores_the_linearized_rows():
    # A model whose rows are all binary products is not "all rows linear": the
    # decline for LP/MILP models must not fire on it (its rows are nonlinear).
    m = _binprod_model()
    r = ep.linear_rows(m)
    assert r.n_linear != r.m_all


# ----------------------------------------------------------- starting point
def _start_model():
    """A continuous model on which no trivial or lock point is feasible."""
    m = dm.Model("start_2493")
    x = m.continuous("x", shape=(2,), lb=-5.0, ub=5.0)
    m.subject_to(x[0] * x[1] == 2.0)
    m.subject_to(x[0] - x[1] >= 1.0)
    m.minimize(x[0] ** 2 + x[1] ** 2)
    return m, x


def test_start_point_is_none_without_a_declared_point():
    m, _ = _start_model()
    assert ep.start_point(m, ep.linear_rows(m)) is None


def test_run_tries_the_declared_starting_point_first(monkeypatch):
    import discopt._relax.primal_heuristics as ph

    m, x = _start_model()
    monkeypatch.setattr(ph, "subnlp", lambda *a, **k: None)
    assert ep.run(m, deadline=time.perf_counter() + 5.0) is None
    m.set_initial_point({x: [2.0, 1.0]})
    seed = ep.run(m, deadline=time.perf_counter() + 5.0)
    assert seed is not None and seed.source == "start"
    np.testing.assert_allclose(seed.x, [2.0, 1.0])
    assert verify_point(m, seed.x).ok


def test_an_infeasible_starting_point_is_not_adopted(monkeypatch):
    import discopt._relax.primal_heuristics as ph

    m, x = _start_model()
    monkeypatch.setattr(ph, "subnlp", lambda *a, **k: None)
    m.set_initial_point({x: [1.0, 1.0]})  # x0 * x1 = 1, not 2
    assert ep.run(m, deadline=time.perf_counter() + 5.0) is None


def test_a_partial_starting_point_fills_the_rest_with_zero_and_clips():
    m = dm.Model("partial")
    a = m.continuous("a", lb=1.0, ub=3.0)
    b = m.integer("b", lb=0, ub=4)
    m.subject_to(a * b >= 2.0)
    m.minimize(a + b)
    m._initial_point = {("b", 0): 2.6}  # as ``from_nl`` attaches a partial x segment
    r = ep.linear_rows(m)
    np.testing.assert_array_equal(ep.start_point(m, r), [1.0, 3.0])


# ------------------------------------------------------- last-resort MILP point
def _milp_model():
    """The linear part of the objective, minimised over the linear rows with
    integrality, picks ``x = 3, y2 = 1``, which also satisfies the nonlinear row."""
    m = dm.Model("milp_2493")
    y = m.binary("y", shape=(4,))
    x = m.continuous("x", lb=0.0, ub=3.0)
    m.subject_to(y[0] + y[1] + y[2] + y[3] == 1)
    m.subject_to(x * x + x * y[0] >= 1.0)
    # Quadratic, so ``linear_rows`` reads its linear part (``-6 x`` and the ``y``
    # costs); a cubic objective has no quadratic form and would leave ``c`` at 0.
    m.minimize((x - 3.0) ** 2 + 2.0 * y[0] + 3.0 * y[1] + y[2] + 4.0 * y[3])
    return m


@pytest.mark.requires_highs
def test_run_falls_back_to_the_milp_point_when_nothing_else_verifies(monkeypatch):
    import discopt._relax.primal_heuristics as ph

    m = _milp_model()
    # crudeoil_lee2_09's situation: no candidate and no polish produces a point.
    monkeypatch.setattr(ep, "candidates", lambda r, deadline: iter(()))
    monkeypatch.setattr(ph, "subnlp", lambda *a, **k: None)
    seed = ep.run(m, deadline=time.perf_counter() + 5.0)
    assert seed is not None and seed.source == "milp", seed
    np.testing.assert_allclose(seed.x, [0.0, 0.0, 1.0, 0.0, 3.0])
    assert verify_point(m, seed.x).ok


def test_milp_point_runs_only_when_nothing_else_verified(monkeypatch):
    # Where the earlier candidates find a point, the pass is unchanged by #2493.
    calls: list = []
    monkeypatch.setattr(ep, "milp_point", lambda *a, **k: calls.append(1))
    seed = ep.run(_milp_model(), deadline=time.perf_counter() + 5.0)
    assert seed is not None and seed.source != "milp"
    assert calls == []


def test_milp_point_is_skipped_without_highs(monkeypatch):
    import discopt._relax.primal_heuristics as ph

    monkeypatch.setattr(ep, "_highs_available", lambda: False)
    monkeypatch.setattr(ep, "candidates", lambda r, deadline: iter(()))
    monkeypatch.setattr(ph, "subnlp", lambda *a, **k: None)
    assert ep.run(_milp_model(), deadline=time.perf_counter() + 5.0) is None


@pytest.mark.requires_highs
def test_milp_point_satisfies_the_linearized_binary_product_rows():
    m = _binprod_model()
    r = ep.linear_rows(m)
    x = ep.milp_point(r, time.perf_counter() + 5.0)
    assert x is not None and x.shape == (r.n,)
    np.testing.assert_allclose(x[:3], [1.0, 1.0, 1.0])  # forced by the first row
    assert verify_point(m, x).ok
