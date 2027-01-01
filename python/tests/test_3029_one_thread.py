"""``threads=1`` keeps a solve on one thread (#3029).

FERAL, POUNCE's linear solver, builds a thread pool for every solver that factorizes, with one
thread per CPU: a solve of two variables reserved 2.7 GB of address space on 36 cores, and
``Model.solve(threads=1)`` changed nothing about it.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import discopt.solver as solver_mod
import numpy as np
import pytest
from discopt import Model, _one_thread, _rust
from discopt._relax.convexity.rules import _run_with_deep_recursion
from discopt.modeling.core import from_nl

pytestmark = pytest.mark.smoke

CORPUS = Path(__file__).parent / "data" / "minlplib_nl"

#: Threads of a pool in the probe, on a machine with any number of CPUs.
POOL = 24

PROBE = """
import json, sys, threading, warnings
import numpy as np
from discopt import Model

warnings.filterwarnings("ignore")


def small():  # the report's
    m = Model("small")
    x, y = m.continuous("x", lb=0, ub=8), m.continuous("y", lb=0, ub=8)
    m.subject_to(x * y >= 18)
    m.maximize(30 - x - y)
    return m


def large():  # past the size below which no pool is built for any number of threads
    m = Model("large")
    x = m.continuous("x", shape=(120,), lb=-3, ub=3)
    for i in range(119):
        m.subject_to(x[i] * x[i + 1] + x[i] <= 1.0)
    m.minimize(sum((x[i] - 0.5) ** 2 * (1 + 0.1 * x[i]) for i in range(120)))
    return m


def integer():
    m = Model("integer")
    x, y = m.continuous("x", lb=0, ub=8), m.integer("y", lb=0, ub=8)
    m.subject_to(x**2 + y**2 <= 30)
    m.maximize(x + 2 * y)
    return m


def linear():
    rng = np.random.default_rng(0)
    m = Model("linear")
    x = m.binary("x", shape=(40,))
    for _ in range(12):
        a = rng.integers(5, 50, 40)
        m.subject_to(sum(int(a[i]) * x[i] for i in range(40)) <= int(a.sum() // 2))
    m.maximize(sum(int(c) * x[i] for i, c in enumerate(rng.integers(5, 50, 40))))
    return m


def threads():
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("Threads:"))


most = looks = 0
done = threading.Event()


def look():
    global most, looks
    while not done.is_set():
        most, looks = max(most, threads()), looks + 1


options = json.loads(sys.argv[1])
small().solve()  # what a first solve imports has threads of its own
watcher = threading.Thread(target=look)
watcher.start()
before = threads()
answers = []
for build in (small, large, integer, linear):
    r = build().solve(time_limit=60, **options)
    answers.append([r.status, r.objective, r.bound])
done.set()
watcher.join()
print(json.dumps({"more": most - before, "looks": looks, "answers": answers}))
"""


def _probe(options, **env):
    """The most threads that the solves of :data:`PROBE` had at once besides those before."""
    drop = ("FERAL_PARALLEL", "POUNCE_FERAL_NUM_THREADS", "DISCOPT_MILP_THREADS")
    base = {k: v for k, v in os.environ.items() if k not in drop}
    # numpy and scipy bring a BLAS each, whose threads are not the solver's to count.
    base |= {"RAYON_NUM_THREADS": str(POOL), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    run = subprocess.run(
        [sys.executable, "-c", PROBE, json.dumps(options)],
        env=base | env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout.splitlines()[-1])


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts threads in /proc")
@pytest.mark.requires_rust_solver
def test_no_pool_is_started_with_one_thread():
    one = _probe({"threads": 1})
    # The same count sees a pool where there is one.
    pools = _probe({}, FERAL_PARALLEL="1")
    assert one["looks"] > 100 and pools["looks"] > 100
    assert pools["more"] >= POOL
    # The search has a thread of its own, so that Ctrl-C is heard, and a pool of one is a thread.
    assert one["more"] <= 3, one
    for (status, objective, bound), (status2, objective2, bound2) in zip(
        one["answers"], pools["answers"]
    ):
        assert status == status2 == "optimal"
        assert objective == pytest.approx(objective2, abs=1e-6, rel=1e-6)
        assert bound == pytest.approx(bound2, abs=1e-3, rel=1e-3)


@pytest.mark.requires_rust_solver
@pytest.mark.parametrize("name, nodes", [("ex1224", 2), ("nvs04", 2), ("nvs11", 2), ("nvs14", 1)])
def test_the_search_is_the_same(name, nodes):
    """The factors have the same bits on one thread, so a serial search does too."""
    given, one = (from_nl(str(CORPUS / f"{name}.nl")).solve(threads=t) for t in (None, 1))
    assert given.gap_certified and given.node_count >= nodes
    assert ": discopt-solver" in given.algorithm_route
    assert (one.status, one.objective, one.bound, one.node_count, one.algorithm_route) == (
        given.status,
        given.objective,
        given.bound,
        given.node_count,
        given.algorithm_route,
    )
    assert given.x.keys() == one.x.keys()
    for name in given.x:
        np.testing.assert_array_equal(one.x[name], given.x[name])


def _flag():
    """The extension's flag for this thread."""
    held = _rust.set_one_thread(False)
    _rust.set_one_thread(held)
    return held


def test_the_scope_ends_with_the_solve():
    seen = []

    @_one_thread.scoped
    def solve(model, threads=None):
        seen.append((_one_thread.active(), _flag(), solver_mod._milp_tree_threads() == 1))
        if threads == 1 and model is not None:
            solve(None)  # a sub-solve that names no number
            solve(None, threads=4)
            _run_with_deep_recursion(lambda: solve(None), depth_need=10**5)

    solve(0, 1)
    assert seen == [(True, True, True)] * 4
    seen.clear()
    solve(0, threads=1)
    assert seen == [(True, True, True)] * 4
    assert not _one_thread.active() and not _flag()
    seen.clear()
    for threads in (None, 0, 2, "1"):
        solve(0, threads=threads)
    assert [s[:2] for s in seen] == [(False, False)] * 4
    with pytest.raises(ZeroDivisionError), _one_thread.scope():
        assert _flag()
        1 / 0  # noqa: B018
    assert not _one_thread.active() and not _flag()


def test_the_tree_of_the_milp_engine_is_serial_whatever_the_variable_says(monkeypatch):
    monkeypatch.setenv("DISCOPT_MILP_THREADS", "3")
    assert solver_mod._milp_tree_threads() == 3
    with _one_thread.scope():
        assert solver_mod._milp_tree_threads() == 1


def test_a_small_system_gets_no_pool_and_a_users_number_stands(monkeypatch):
    for name in ("POUNCE_FERAL_NUM_THREADS", "FERAL_PARALLEL"):
        monkeypatch.delenv(name, raising=False)
    one = {"feral_num_threads": 1}
    assert _one_thread.factor_options(2, 1, {}) == one
    assert _one_thread.factor_options(15, 100, {}) == one
    assert _one_thread.factor_options(16, 100, {}) == {}
    assert _one_thread.factor_options(2, 1, {"feral_num_threads": 4}) == {}
    with _one_thread.scope():
        assert _one_thread.factor_options(10**6, 10**6, {}) == one
        with _one_thread.conic_solve(), _one_thread.conic_solve():
            assert os.environ["POUNCE_FERAL_NUM_THREADS"] == "1"
        assert "POUNCE_FERAL_NUM_THREADS" not in os.environ
        monkeypatch.setenv("POUNCE_FERAL_NUM_THREADS", "3")
        with _one_thread.conic_solve():
            assert os.environ["POUNCE_FERAL_NUM_THREADS"] == "3"
        assert _one_thread.factor_options(2, 1, {}) == {}
    assert os.environ["POUNCE_FERAL_NUM_THREADS"] == "3"
    monkeypatch.delenv("POUNCE_FERAL_NUM_THREADS")
    with _one_thread.conic_solve():
        assert "POUNCE_FERAL_NUM_THREADS" not in os.environ
    monkeypatch.setenv("FERAL_PARALLEL", "1")
    assert _one_thread.factor_options(2, 1, {}) == {}


def test_no_route_says_that_it_ignores_one_thread():
    """It is the one number that all of them keep."""
    given = {"model": Model("m"), "kwargs": {}}
    names = lambda threads: solver_mod._options_ignored_by("scip", {**given, "threads": threads})  # noqa: E731
    assert "threads" in names(2)
    assert "threads" not in names(1) and "threads" not in names(None)
    ignores = dict(solver_mod._MIP_NLP_IGNORED_OPTIONS)["threads"]
    assert ignores(2) and not ignores(1) and not ignores(None)


@pytest.mark.parametrize("threads", [None, 1])
def test_a_wave_of_nodes_is_solved_one_after_the_other(python_routes, monkeypatch, threads):
    """The Python tree spreads the NLPs of its nodes over rayon's pool, but not with one
    thread, and finds the same."""
    pounce = pytest.importorskip("pounce")
    real, waves = pounce.solve_nlp_batch, []

    def spy(problems, *, parallel=True, options=None, **rest):
        waves.append((len(problems), parallel, (options or {}).get("feral_num_threads")))
        return real(problems, parallel=parallel, options=options, **rest)

    monkeypatch.setattr(pounce, "solve_nlp_batch", spy)
    n = solver_mod._POUNCE_BATCH_MIN_VARS
    m = Model("waves")
    k, x = m.integer("k", shape=(3,), lb=0, ub=4), m.continuous("x", shape=(n,), lb=0, ub=4)
    m.subject_to(sum(x[i] ** 2 for i in range(n)) + sum(k[i] ** 2 for i in range(3)) <= 60)
    m.minimize(
        sum((k[i] - 1.3 - 0.3 * i) ** 2 for i in range(3))
        + sum((x[i] - 0.4 * k[i % 3]) ** 2 for i in range(n))
    )
    r = m.solve(time_limit=60, threads=threads, nlp_bb=True, nlp_solver="pounce")
    assert r.status == "optimal" and r.objective == pytest.approx(0.26, abs=1e-5)
    assert max(size for size, *_ in waves) > 1
    assert {spread for _, spread, _ in waves} == {threads is None}
    assert {pool for *_, pool in waves} == {1}  # n + 2m is small, so with any number
