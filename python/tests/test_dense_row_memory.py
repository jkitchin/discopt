"""POUNCE does not hold what every column of dense rows leaves for the end of a factorization.

A dense LP of 1,200 rows and 2,500 columns took it 7 to 12 GB
(``discopt.solvers._dense_rows``).
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp

pounce = pytest.importorskip("pounce")

from discopt.solvers import _dense_rows as dense  # noqa: E402

TREE = "POUNCE_FERAL_MIN_PAR_FLOPS"
EARLY = "POUNCE_FERAL_EARLY_ASSEMBLY"


def _python(code: str, **env: str) -> str:
    clean = {k: v for k, v in os.environ.items() if k not in (TREE, EARLY)}
    run = subprocess.run(
        [sys.executable, "-c", code], env={**clean, **env}, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    return run.stdout.strip()


def test_the_import_asks_for_early_assembly_unless_told():
    show = f"import os, discopt; print(os.environ[{EARLY!r}])"
    assert _python(show) == "wide_parents"
    assert _python(show, **{EARLY: "off"}) == "off"
    # POUNCE takes no notice of a word it does not know in the environment, but refuses it here.
    problem = pounce.Problem(n=1, m=0, problem_obj=object(), lb=[0.0], ub=[1.0], cl=[], cu=[])
    problem.add_option("feral_early_assembly", "wide_parents")


def test_the_blocks_are_counted(monkeypatch):
    monkeypatch.delenv(TREE, raising=False)
    a = np.ones((1000, 300))
    a[:, 0] = 0.0
    rows = dense.rows_of_columns(300, a, None, sp.csr_matrix(a[:5]))
    assert rows[0] == 0 and set(rows[1:]) == {1005}
    assert dense.wants_blocks_early(rows)
    assert not dense.wants_blocks_early(rows[:200])
    assert not dense.wants_blocks_early(np.full(10**6, 900))  # no heavy leaf
    cols = np.tile(np.arange(300), 1000)
    option = dense.tree_options(300, 1000, lambda: cols, {})
    assert list(option) == ["feral_min_par_flops"]
    assert dense.tree_options(300, 1000, cols, {"feral_min_par_flops": 1e8}) == {}
    assert dense.tree_options(300, 100, None, {}) == {}
    monkeypatch.setenv(TREE, "5")
    assert dense.tree_options(300, 1000, cols, {}) == {}


def test_the_environment_is_given_back(monkeypatch):
    monkeypatch.delenv(TREE, raising=False)
    heavy = np.full(300, 1000)
    with dense.blocks_early(heavy[:10]):
        assert TREE not in os.environ
    with pytest.raises(KeyError), dense.blocks_early(heavy):
        with dense.blocks_early(heavy):
            assert int(os.environ[TREE]) > 1e18
        assert TREE in os.environ
        raise KeyError
    assert TREE not in os.environ
    monkeypatch.setenv(TREE, "5")
    with dense.blocks_early(heavy):
        assert os.environ[TREE] == "5"
    assert os.environ[TREE] == "5"


def _model(kind: str) -> dm.Model:
    m = dm.Model(kind)
    x = m.continuous("x", shape=3, lb=0, ub=4)
    m.subject_to(x[0] + x[1] + x[2] >= 3)
    m.subject_to(x[0] - x[1] <= 1)
    m.minimize({"lp": x[0] + 2 * x[1] + 4 * x[2], "nlp": dm.exp(x[0]) + x[1] ** 2 + x[2]}[kind])
    return m


def test_every_way_to_the_engine_asks(monkeypatch):
    """The LP, QP and NLP calls of its nonlinear engine by an option, and the convex engine by
    the environment."""
    import pounce.qp
    from discopt.solvers import lp_pounce, qp_pounce

    monkeypatch.delenv(TREE, raising=False)
    monkeypatch.setattr(dense, "_LIGHT_COLUMN", 0)
    monkeypatch.setattr(dense, "HELD_BLOCKS_MAX", 0)
    seen = []

    problem = pounce.Problem

    class Recorded:
        def __init__(self, **parts):
            self._problem = problem(**parts)

        def __getattr__(self, name):
            return getattr(self._problem, name)

        def add_option(self, key, value):
            if key == "feral_min_par_flops":
                seen.append(value)
            self._problem.add_option(key, value)

    monkeypatch.setattr(pounce, "Problem", Recorded)
    c, a, b = np.array([1.0, 2.0]), np.array([[1.0, 1.0]]), np.array([1.0])
    box = [(0.0, 3.0)] * 2
    assert lp_pounce.solve_lp(c, A_eq=a, b_eq=b, bounds=box).objective == pytest.approx(1.0)
    lp_pounce.solve_lp_kkt(c, a, b, np.zeros(2), np.full(2, 3.0))
    assert len(seen) == 2
    q = 2 * np.eye(2)
    qp_pounce.solve_qp(q, c, A_eq=a, b_eq=b, bounds=box)
    qp_pounce.solve_qp_kkt(q, c, a, b, np.zeros(2), np.full(2, 3.0))
    assert len(seen) == 4
    assert _model("nlp").solve(solver="pounce").status == "local_optimal"
    assert len(seen) > 4

    engine, during = pounce.qp.solve_qp, []

    def solve_qp(*args, **kwargs):
        during.append(os.environ.get(TREE))
        return engine(*args, **kwargs)

    solve_qp.__signature__ = inspect.signature(engine)
    monkeypatch.setattr(pounce.qp, "solve_qp", solve_qp)
    r = _model("lp").solve(solver="pounce")
    assert r.objective == pytest.approx(4.0, abs=1e-5)
    assert during and all(int(v) > 1e18 for v in during)
    assert TREE not in os.environ


PEAK = """
import resource, sys
import numpy as np
import discopt.modeling as dm
rows, columns = {size}
a = np.random.default_rng(0).uniform(0.1, 1.0, (rows, columns))
m = dm.Model("dense")
x = m.continuous("x", shape=columns, lb=0, ub=1)
m.subject_to(a @ x >= 0.6 * a.sum(axis=1))
m.minimize(dm.sum(x))
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
before = peak()
r = m.solve(solver="pounce")
print((peak() - before) * (1 if sys.platform == "darwin" else 1024))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="no resource module")
@pytest.mark.parametrize(
    "size, share",
    [((240, 1500), 0.9), ((1000, 300), 0.25)],  # 0.5 and 0.12; held, 1.5 and 0.4 to 0.7
    ids=["light", "heavy"],
)
def test_the_blocks_are_not_held(size, share):
    rows, columns = size
    held = 4 * columns * rows**2
    used = int(_python(PEAK.format(size=size), OPENBLAS_NUM_THREADS="1"))
    assert used < share * held
