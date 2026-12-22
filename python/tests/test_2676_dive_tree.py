"""#2676: the LP dive's parallel tree, its near-feasible node LPs, and the spec's lift
certificates (``performance-plan.md`` section 202)."""

import threading
import time

import discopt._lp_dive as LD
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import Model


def _tree(nodes, workers=1, max_nodes=1000, seconds=20.0, stop=None):
    return LD._Tree(nodes, workers, max_nodes, time.perf_counter() + seconds, stop)


def test_one_worker_is_the_serial_depth_first_order():
    t = _tree([(1,)])
    seen = []

    def expand(w, node):
        seen.append(node)
        kids = [node + (2,), node + (1,)] if len(node) < 3 else []
        if node == (1, 1, 1):
            t.push(w, kids, nodes=1, assignment=("leaf", node))
        else:
            t.push(w, kids, nodes=1)

    def assign(a):
        seen.append(a)
        t.push(0, [(9, 9, 9)])  # the rest of its box goes first

    assert t.search(expand, assign) is None
    assert seen == [
        (1,), (1, 1), (1, 1, 1), ("leaf", (1, 1, 1)), (9, 9, 9), (1, 1, 2),
        (1, 2), (1, 2, 1), (1, 2, 2),
    ]  # fmt: skip
    assert t.nodes == 8 and not t.unfinished()


def test_an_idle_worker_steals_the_node_nearest_the_root():
    t = _tree([], workers=2)
    t.push(0, ["shallow", "mid", "deep"])
    assert t._take(1) == ("shallow", None)
    assert t._take(0) == ("deep", None)
    t.push(1, ["own"])
    assert t._take(1) == ("own", None)


def test_every_node_is_expanded_once_and_assignments_stay_on_the_calling_thread():
    t = _tree([(0, 7)], workers=3)
    lock, seen, on = threading.Lock(), [], set()
    caller = threading.get_ident()

    def expand(w, node):
        d, i = node
        with lock:
            seen.append(i)
            on.add(threading.get_ident())
        time.sleep(0.002)  # as an LP solve does, let the others run
        kids = [(d + 1, 2 * i), (d + 1, 2 * i + 1)] if d < 6 else []
        t.push(w, kids, nodes=1, assignment=i if d == 6 else None)

    def assign(i):
        assert threading.get_ident() == caller

    assert t.search(expand, assign) is None
    assert len(seen) == len(set(seen)) == t.nodes == 127
    assert len(on) == 3
    assert not t.unfinished() and t.busy == 0


def test_the_first_point_ends_the_search():
    t = _tree([1], workers=3)

    def expand(w, i):
        time.sleep(0.001)
        t.push(w, [i + 1, i + 1], nodes=1, assignment=i if i == 5 else None)

    np.testing.assert_array_equal(t.search(expand, lambda a: np.array([a])), [5])
    assert threading.active_count() < 50 and t.done


def test_a_helpers_exception_reaches_the_caller():
    t = _tree([], workers=2)
    t.push(0, [0, 1, 2, 3])
    caller = threading.get_ident()
    failed = threading.Event()

    def expand(w, i):
        if threading.get_ident() != caller:
            failed.set()
            raise ZeroDivisionError("in a helper")
        assert failed.wait(10)
        t.push(w, [], nodes=1)

    with pytest.raises(ZeroDivisionError, match="in a helper"):
        t.search(expand, lambda a: None)


@pytest.mark.parametrize("why", ["stop", "deadline", "nodes"])
def test_the_search_ends_on_stop_deadline_and_node_limit(why):
    stop = threading.Event()
    t = _tree([0], workers=2, seconds=0.2 if why == "deadline" else 20.0, stop=stop)
    t.max_nodes = 50 if why == "nodes" else 10**9

    def expand(w, i):
        time.sleep(0.001)
        t.push(w, [i, i], nodes=1)
        if why == "stop" and t.nodes > 20:
            stop.set()

    t0 = time.perf_counter()
    assert t.search(expand, lambda a: None) is None
    assert time.perf_counter() - t0 < 10.0
    assert t.unfinished()
    if why == "nodes":
        assert 50 <= t.nodes <= 51


def _chain(d):
    """Three rows ``a_i x_i = b_i x_{i+1}`` whose fixed ends are ``d`` off (as in the
    core's test): no point satisfies them, and rounding hides the proof."""
    a, b = np.array([4 / 3, 8 / 7, 9 / 7]), np.array([8 / 7, 14 / 11, 5 / 3])
    A = np.zeros((3, 4))
    A[[0, 1, 2], [0, 1, 2]], A[[0, 1, 2], [1, 2, 3]] = a, -b
    end = float(np.prod(a / b)) + d
    lo, hi = np.array([1.0, -1e10, -1e10, end]), np.array([1.0, 1e10, 1e10, end])
    return LD._RustLp(sp.csc_matrix(A), np.zeros(3), np.zeros(3), np.zeros(4), lo, hi)


def test_a_near_point_steers_the_dive_and_is_counted():
    st, x, _obj, basis = _chain(3e-6).solve(None, 5.0)
    assert st == "near_optimal" and x.size == 4 and basis is not None
    assert _chain(8e-6).solve(None, 5.0) == ("numerical", None, None, None)
    assert _chain(1e-4).solve(None, 5.0)[0] == "infeasible"

    class Node:
        other_status: dict = {}

        def rust_lp(self, lb, ub):
            return _chain(self.d)

    node, box = Node(), np.zeros(4)
    node.d = 3e-6
    st, x, _ = LD._NodeLP._solve_rust(node, box, box, None, time.perf_counter() + 5)
    assert st == "optimal" and x.size == 4
    node.d = 8e-6
    st, x, _ = LD._NodeLP._solve_rust(node, box, box, None, time.perf_counter() + 5)
    assert st == "unknown" and x is None
    assert node.other_status == {"near_optimal": 1, "numerical": 1}


def test_an_obbt_probe_takes_no_bound_from_a_near_point():
    probe = LD._RustProbe(_chain(3e-6))
    assert probe.minimize(np.zeros(4), 5.0) == ("other", None, None)


def _dive_model():
    m = Model("tree_threads")
    x = m.continuous("x", lb=0.5, ub=4.0)
    y = m.continuous("y", lb=0.5, ub=4.0)
    k = m.integer("k", shape=(4,), lb=0, ub=3)
    m.subject_to(x * y >= 2 + k[0])
    m.subject_to(x + y + k[1] + k[2] <= 6.5)
    m.subject_to(2 * k[0] + 3 * k[1] + 5 * k[2] + 7 * k[3] == 17)
    m.minimize(x + 2 * y)
    return m


@pytest.mark.parametrize("deterministic, want", [(False, 3), (True, 1)])
def test_the_rust_engine_searches_in_parallel_unless_deterministic(
    monkeypatch, deterministic, want
):
    from discopt import heuristics

    monkeypatch.setenv("DISCOPT_LP_DIVE_ENGINE", "rust")
    r = heuristics.lp_dive(_dive_model(), time_limit=30, threads=3, deterministic=deterministic)
    assert r.stats["engine"] == "kernel" and r.stats["tree_threads"] == want
    assert r.status == "found", r.stats


@pytest.mark.requires_highs
def test_the_highs_engine_searches_on_one_thread(monkeypatch):
    """Several ``Highs`` node LPs at once in one process ended in a segmentation fault."""
    from discopt import heuristics

    monkeypatch.setenv("DISCOPT_LP_DIVE_ENGINE", "highs")
    r = heuristics.lp_dive(_dive_model(), time_limit=30, threads=3)
    assert r.stats["tree_threads"] == 1 and r.status == "found", r.stats


def test_the_spec_asks_for_a_lift_certificate_only_of_its_1d_atoms(monkeypatch):
    """The certificate is read for the probe build's univariate atoms alone; asked of the
    products too it was a third of the spec build on gastrans582."""
    import discopt._relax.uniform_relax as ur
    from discopt._relax.spatial_producer import build_spatial_kernel_spec

    real, kinds = ur._Builder._lift_certificate, []

    def spy(self, node):
        kinds.append(node.kind)
        return real(self, node)

    monkeypatch.setattr(ur._Builder, "_lift_certificate", spy)
    m = Model("lift_ask_1d")
    x = m.continuous("x", lb=1.0, ub=3.0)
    y = m.continuous("y", lb=1.0, ub=3.0)
    m.subject_to(x * y >= 2.0)
    m.subject_to((x**2 + y**2) ** 0.5 <= 4.0)
    m.minimize(x + y)
    asked_all = ur.build_uniform_relaxation(m, skip_convex_lift=True, record_lift_cols=True)
    everything = list(kinds)
    kinds.clear()
    assert build_spatial_kernel_spec(m) is not None
    assert kinds and "pow" in kinds
    assert len(kinds) < len(everything), (kinds, everything)
    some = frozenset(asked_all.lift_certified_cols)
    assert some
    again = ur.build_uniform_relaxation(m, skip_convex_lift=True, record_lift_cols=some)
    assert again.lift_certified_cols == some


def test_waiting_is_set_only_while_an_open_assignment_waits():
    """Section 204: ``complete`` reads it to keep its fallbacks for a free moment."""
    waiting = threading.Event()
    t = LD._Tree([], 2, 1000, time.perf_counter() + 20.0, None, waiting)
    assert not waiting.is_set()
    t.push(1, [], assignment="a")
    t.push(1, [], assignment="b")
    assert waiting.is_set()
    assert t._take(0) == (None, "b") and waiting.is_set()
    assert t._take(0) == (None, "a") and not waiting.is_set()


def test_an_assignment_left_at_the_deadline_is_not_taken():
    t = LD._Tree([], 1, 1000, time.perf_counter() - 1.0, None)
    t.push(0, [], assignment="a")
    assert t._take(0) == (None, None) and t.unfinished()


def _square_model():
    m = Model("dive_assignments_2676")
    x = m.continuous("x", lb=0.0, ub=2.5)
    y = m.integer("y", lb=3, ub=10)
    m.subject_to(x * x == y)
    m.minimize((x - 2.2) ** 2)
    return m


@pytest.mark.parametrize("threads", [1, 3])
def test_the_worker_that_finds_an_assignment_refutes_it(monkeypatch, threads):
    """Section 204: refutation is not queued for the calling thread, the NLP is."""
    monkeypatch.setenv("DISCOPT_LP_DIVE_ENGINE", "rust")
    found, refuted_by, completed_by = [], [], []
    push, refute = LD._Tree.push, LD.refute_assignment
    here = threading.local()

    def refute_assignment(*a, **k):
        refuted_by.append((threading.get_ident(), k["threads"]))
        here.open = True
        return "open", 1

    def spy(self, w, children, **k):
        if k.get("assignment") is not None:
            assert getattr(here, "open", False), "queued before it was refuted"
            found.append(threading.get_ident())
        return push(self, w, children, **k)

    monkeypatch.setattr(LD, "refute_assignment", refute_assignment)
    monkeypatch.setattr(LD._Tree, "push", spy)
    assert refute is not refute_assignment

    def complete(lb, ub, x):
        completed_by.append(threading.get_ident())
        return None

    LD.search(
        _square_model(), time.perf_counter() + 20.0, complete, threads=threads, tree_threads=threads
    )
    assert found and [t for t, _ in refuted_by] and set(found) <= {t for t, _ in refuted_by}
    assert {n for _, n in refuted_by} == {1}
    assert set(completed_by) == {threading.get_ident()}


@pytest.mark.parametrize("queue, attempts", [(False, 3), (True, 1)])
def test_a_completion_keeps_its_fallbacks_for_when_nothing_waits(monkeypatch, queue, attempts):
    from discopt import heuristics
    from discopt._relax import primal_heuristics

    calls = []

    def never(out):
        calls.append(out)
        return False

    def search(model, deadline, complete, *, waiting, stats, **k):
        if queue:
            waiting.set()
        assert complete(np.array([1.7, 3.0]), np.array([1.8, 3.0]), np.zeros(2)) is None
        stats["reason"] = "probe"
        return None

    monkeypatch.setenv("DISCOPT_LP_DIVE_ENGINE", "rust")
    monkeypatch.setattr(primal_heuristics, "_is_nlp_feasible", never)
    monkeypatch.setattr(LD, "search", search)
    r = heuristics.lp_dive(_square_model(), time_limit=20.0)
    assert r.status != "found" and len(calls) == attempts
    assert r.stats.get("attempts_cut", 0) == int(queue)
