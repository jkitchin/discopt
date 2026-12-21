"""What a wide LP's ``SolveResult`` reports: its time profile and its no-bound warning.

Found on set-partitioning LPs (800 x 100,000 and up) while measuring the LP engines:

1. **Native time read as Python.** A row with ~1,000 nonzeros makes the model "deep"
   (``_max_expr_node_count`` above ``_DEEP_SOLVE_DEPTH_GATE``), so ``solve_model``
   runs on a worker thread with a large stack. The ``_timing`` totals are per thread
   and were never carried back, so the caller's stamp saw none of the worker's FFI
   time: an 800 x 100,000 LP on the Rust simplex reported ``rust_time = 0`` with
   9.8 s inside ``solve_lp_warm_csc_py`` (cProfile).
2. **``solver="pounce"`` was never charged.** The convex LP/QP interior-point call in
   ``convex_ipm_pounce`` had no ``charge("pounce")``: a 2.3 s ``lp-ipm`` solve
   reported ``rust_time = pounce_time = 0``.
3. **A wrong diagnosis on an LP time limit.** The no-bound warning told an LP that
   stopped on its time limit that "a nonlinear term with no envelope is the usual
   cause" and to try an epigraph reformulation. A linear model has no envelope to
   miss; the limit came first.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
import scipy.sparse as sp

import discopt.modeling as dm
from discopt._relax.factorable_reform import _max_expr_node_count
from discopt.solver import _DEEP_SOLVE_DEPTH_GATE

pytestmark = pytest.mark.smoke


def _spp_lp(rows: int, cols: int, per_col: int, seed: int = 1) -> dm.Model:
    """The LP relaxation of a random set-partitioning model (planted feasible cover)."""
    r = np.random.default_rng(seed)
    members = [r.permutation(rows)]  # one column covering every row: always feasible
    members += [r.choice(rows, per_col, replace=False) for _ in range(cols - 1)]
    lens = np.array([len(c) for c in members])
    idx = np.concatenate(members)
    A = sp.csr_matrix(
        (np.ones(idx.size), (idx, np.repeat(np.arange(cols), lens))), shape=(rows, cols)
    )
    m = dm.Model("spp_lp")
    x = m.continuous("x", shape=(cols,), lb=0.0, ub=1.0)
    m.add_linear_constraints(A, x, "==", np.ones(rows), name="cover")
    m.add_linear_objective(r.integers(1, 11, cols).astype(float), x)
    return m


def test_worker_thread_native_time_is_carried_back(monkeypatch):
    """A deep LP's Rust-simplex time lands in ``rust_time``, not ``python_time``."""
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "rust")
    m = _spp_lp(20, 2000, 4)
    # The premise: this model takes the worker-thread path. If the gate moves, the
    # test must be re-sized rather than silently testing the inline path.
    assert _max_expr_node_count(m) > _DEEP_SOLVE_DEPTH_GATE
    res = m.solve(time_limit=60)
    assert res.status == "optimal"
    assert "Rust simplex" in (res.algorithm_route or "")
    assert res.rust_time > 0.0, res.rust_time
    # The buckets still partition the wall.
    assert res.rust_time + res.python_time == pytest.approx(res.wall_time, abs=1e-9)


def test_pounce_lp_ipm_is_charged_to_pounce():
    """``solver="pounce"`` on an LP reports its POUNCE time, inside ``rust_time``."""
    pytest.importorskip("pounce")
    res = _spp_lp(20, 300, 4).solve(time_limit=60, solver="pounce")
    assert res.algorithm_route == "pounce:lp-ipm"
    assert res.status == "optimal"
    assert res.pounce_time > 0.0, res.pounce_time
    assert res.pounce_time <= res.rust_time + 1e-12


def test_lp_time_limit_warning_names_the_limit(caplog):
    """An LP that stops on its time limit is not told to reformulate a nonlinear term."""
    m = _spp_lp(400, 60_000, 5)
    with caplog.at_level(logging.WARNING, logger="discopt.solver"):
        res = m.solve(time_limit=0.05)
    assert res.status == "time_limit" and res.bound is None, (res.status, res.bound)
    msgs = [r.getMessage() for r in caplog.records if "No valid dual bound" in r.getMessage()]
    assert len(msgs) == 1, msgs
    assert "stopped on its time_limit" in msgs[0]
    assert "envelope" not in msgs[0] and "epigraph" not in msgs[0]


def test_model_is_linear_classifies_nonlinear_as_not_linear():
    """The warning's gate: a nonlinear model keeps the relaxation diagnosis."""
    from discopt.modeling.core import _model_is_linear

    lin = _spp_lp(5, 20, 2)
    assert _model_is_linear(lin)
    nl = dm.Model("nl")
    y = nl.continuous("y", lb=0.1, ub=2.0)
    nl.minimize(dm.log(y) * y)
    assert not _model_is_linear(nl)
