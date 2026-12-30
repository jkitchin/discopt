"""The deep-recursion worker's stack is sized from the model's depth, and the
early FBBT pre-phase runs on that worker.

* The worker had a fixed 512 MiB stack. That is address space reserved on every
  deep solve, and a deep model is just a row with ~1,000 nonzeros: under
  ``ulimit -v 1000000`` a 100k x 200 LP that needs 0.5 GB aborted the process in
  glibc. The stack is now 1 KiB per expression node, clamped to [32 MiB, 512 MiB]
  (measured need: ~88 bytes a node, Rust root FBBT).
* ``Model.solve``'s early FBBT check (``_declared_box_fbbt_refutes``) ran Rust FBBT on
  the main thread, before ``solve_model``'s worker: a 40,000-term bilinear chain
  (160,003 nodes) segfaulted there on the 8 MiB main stack.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt._relax.convexity import rules
from discopt._relax.factorable_reform import _max_expr_node_count

pytestmark = pytest.mark.smoke

MIB = 1024 * 1024


def _wide_lp(cols: int, rows: int) -> dm.Model:
    """Each row holds ~3 * cols / rows unit entries, so a row's sum is deep."""
    r = np.random.default_rng(1)
    idx = np.concatenate([r.choice(rows, 3, replace=False) for _ in range(cols)])
    a = sp.csr_matrix((np.ones(idx.size), (idx, np.repeat(np.arange(cols), 3))), shape=(rows, cols))
    a = sp.hstack([a, sp.identity(rows)]).tocsr()
    n = cols + rows
    m = dm.Model("wide")
    x = m.continuous("x", shape=(n,), lb=0.0, ub=1.0)
    m.add_linear_constraints(a, x, "==", np.ones(rows), name="c")
    m.add_linear_objective(r.integers(1, 9, n).astype(float), x)
    return m


def test_stack_rule_floor_per_node_and_ceiling():
    f = rules._deep_recursion_stack_bytes
    assert f(10_000, nodes=1_000) == 32 * MIB  # floor
    assert f(10_000, nodes=100_000) == 100_000 * 1024  # 1 KiB a node
    assert f(10_000, nodes=10_000_000) == 512 * MIB  # the old fixed size is the ceiling
    assert f(400_000) == 400_000 * 128  # depth_need only: 128 bytes a frame
    assert f(100) == 32 * MIB
    assert f(10**9) == 512 * MIB


@pytest.mark.usefixtures("python_routes")
def test_wide_lp_worker_gets_a_depth_sized_stack(monkeypatch):
    m = _wide_lp(20_000, 40)
    depth = _max_expr_node_count(m)
    from discopt.solver import _DEEP_SOLVE_DEPTH_GATE

    assert depth > _DEEP_SOLVE_DEPTH_GATE  # the model takes the worker path
    sizes: list[int] = []
    real = threading.stack_size

    def spy(size: int = 0) -> int:
        if size:
            sizes.append(size)
        return real(size)

    monkeypatch.setattr(threading, "stack_size", spy)
    res = m.solve(time_limit=60)
    assert res.status == "optimal"
    assert sizes, "no deep-recursion worker was started"
    # Before: every worker asked for 512 MiB.
    assert all(32 * MIB <= s < 512 * MIB for s in sizes), sizes
    assert 32 * MIB in sizes  # the whole-solve worker: 1 KiB x depth is under the floor
    assert 1024 * depth < 32 * MIB


def test_early_fbbt_runs_on_the_deep_worker(monkeypatch):
    import discopt._repr_cache as rc
    from discopt.solver import _DEEP_SOLVE_DEPTH_GATE, _declared_box_fbbt_refutes

    n = 400
    m = dm.Model("chain")
    x = m.continuous("x", shape=(n + 1,), lb=0.5, ub=2.0)
    body = 0
    for i in range(n):
        body = body + x[i] * x[i + 1]
    m.subject_to(body <= n)
    m.minimize(dm.sum(x))
    assert _max_expr_node_count(m) > _DEEP_SOLVE_DEPTH_GATE
    seen: list[str] = []
    real = rc.readonly_model_repr

    def spy(model):
        seen.append(threading.current_thread().name)
        return real(model)

    monkeypatch.setattr(rc, "readonly_model_repr", spy)
    assert _declared_box_fbbt_refutes(m, 60.0) is False  # the box is not empty
    # Before: "MainThread", where Rust FBBT on a 160k-node chain segfaulted.
    assert seen == ["convexity-classify"]


_CAPPED = textwrap.dedent(
    """
    import resource, sys, threading
    sys.path.insert(0, {tests!r})
    from test_deep_worker_stack import _wide_lp
    import discopt.solver as _solver
    # The python_routes fixture, in this process: the worker measured is the Python
    # LP route's, which the crate's final answer would otherwise skip.
    _solver._crate_declines = lambda options: "a test of the Python routes"
    m = _wide_lp(20_000, 40)
    size = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmSize"))
    cap = (size + 384 * 1024) * 1024  # 384 MiB of address space over the built model
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    started = []
    real = threading.Thread.start
    def start(self):
        real(self)
        started.append(self.name)
    threading.Thread.start = start
    res = m.solve(time_limit=60)
    print("STATUS", res.status, "WORKERS", started.count("convexity-classify"), flush=True)
    """
)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc, sets RLIMIT_AS")
def test_deep_solve_runs_under_an_address_space_cap():
    # Measured headroom over the built model: this code needs 129-256 MiB; the fixed
    # 512 MiB stack fell back inline (no worker) at 256 and 384 MiB and raised out of
    # ``solve`` at 600 MiB. One BLAS thread: each OpenBLAS thread reserves its own
    # buffers, which is not what this test measures.
    env = dict(os.environ, DISCOPT_LP_ENGINE="rust", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    code = _CAPPED.format(tests=os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=240, env=env
    )
    assert out.returncode == 0, out.stderr[-2000:]
    line = next(ln for ln in out.stdout.splitlines() if ln.startswith("STATUS"))
    _, status, _, workers = line.split()
    assert status == "optimal"
    # Before: the 512 MiB stack could not be mapped, so the deep path never started a
    # worker (``can't start new thread`` -> inline fallback on the 8 MiB main stack).
    assert int(workers) > 0


@pytest.mark.usefixtures("python_routes")
def test_deep_solve_native_time_is_carried_back_once(monkeypatch):
    """The solve's deep worker is the thread ``_run_with_deep_recursion`` starts, which
    carries its timing back (#2750). A second carry-back in ``_scoped_deep_recursion``
    (an earlier version of this branch) credited the caller twice: 3.02 s of Rust time
    in a 2.21 s solve, against 1.54 s once."""
    import time

    from discopt import _timing

    monkeypatch.setenv("DISCOPT_LP_ENGINE", "rust")
    # Large enough that the simplex runs on the solve's worker (on 20k x 40 nearly all
    # of the Rust time is spent before it, and a double count does not show).
    m = _wide_lp(100_000, 200)
    before = _timing.snapshot()
    t0 = time.perf_counter()
    res = m.solve(time_limit=60)
    wall = time.perf_counter() - t0
    caller = _timing.since(before)
    assert res.status == "optimal"
    assert res.rust_time > 0.5  # the simplex ran (and was measured)
    assert caller.get("rust", 0.0) <= wall
    assert caller.get("rust", 0.0) == pytest.approx(res.rust_time, rel=1e-6, abs=1e-6)


_LONG_SUMS = """
import sys, warnings
import discopt.modeling as dm
warnings.simplefilter("error")
n = 5000
def total(term):
    e = 0
    for i in range(n):
        e = e + term(i)
    return e
def convex(m, x, b):
    m.subject_to(total(lambda i: dm.exp(x[i % 5]) / n) <= 4.0); m.minimize(-x[0] - x[1])
def quotients(m, x, b):
    m.subject_to(total(lambda i: x[i % 5] / x[(i + 1) % 5] / n) <= 1.2); m.minimize(-x[0] * x[1])
def cubic(m, x, b):
    m.minimize(total(lambda i: (i % 7 - 3) * (b[i % 5] * b[(i + 1) % 5] * b[(i + 2) % 5])))
def squares(m, x, b):
    m.minimize(total(lambda i: (x[i % 5] - 1) ** 2)); m.subject_to(x[0] + x[1] >= 3)
m = dm.Model("long")
x = [m.continuous(f"x{i}", lb=0.5, ub=2.0) for i in range(5)]
b = [m.binary(f"b{i}") for i in range(5)]
globals()[sys.argv[1]](m, x, b)
r = m.solve(time_limit=30)
print("RESULT", r.status, r.objective, r.algorithm_route)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="ulimit")
@pytest.mark.requires_rust_solver
@pytest.mark.parametrize(
    "shape, value, route",
    [
        ("convex", -4.0, "rust-convex"),
        ("quotients", -4.0, "rust-spatial"),
        ("cubic", -5.0, "rust-spatial"),
        ("squares", 500.0, "rust-convex"),
    ],
)
def test_a_sum_of_thousands_of_terms_needs_little_stack(shape, value, route):
    """A sum written with ``+`` is as deep as it is long. The Rust walks over it went one
    call deeper per term, so 5,000 terms ended the process on a small stack, and a convex
    model lost its route. Here the main thread has 1 MB and each Rust thread 256 KB."""
    env = dict(os.environ, RUST_MIN_STACK=str(256 * 1024))
    run = subprocess.run(
        ["sh", "-c", 'ulimit -s 1024 && exec "$0" -c "$1" "$2"', sys.executable, _LONG_SUMS, shape],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    status, objective, *by = run.stdout.split("RESULT")[1].split()
    assert status == "optimal" and " ".join(by).startswith(route), run.stdout
    assert abs(float(objective) - value) <= 1e-4 * abs(value)
