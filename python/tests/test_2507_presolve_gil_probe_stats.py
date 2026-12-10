"""#2507: root presolve releases the GIL, and probing reports what it did.

Root presolve's probing pass can use the whole presolve budget on a large model and
held the GIL for the whole run, stopping every other Python thread. These tests pin:

* the per-sweep ``probe_stats`` the probing deltas carry (candidates, probes run,
  useful probes, position of the last useful one);
* that presolve releases the GIL, so another Python thread keeps running.

A useless-probe work limit was measured and retired (see the #2507 issue): useful
probes are spread through the whole probe order.
"""

from __future__ import annotations

import threading
import time

import discopt.modeling as dm
import pytest
from discopt._relax.presolve_pipeline import run_root_presolve
from discopt._rust import model_to_repr


def _padded_model(n_pad: int):
    """``n_pad`` binaries in no row, then a binary ``y`` that probing fixes to 0.

    x1, x2 in [0, 1], x1 >= y, x2 >= y, x1 + x2 <= 1.5: y = 1 needs x1 + x2 >= 2.
    FBBT alone cannot fix y; probing y = 1 refutes it.
    """
    m = dm.Model("pad")
    for k in range(n_pad):
        m.binary(f"b{k}")
    x1 = m.continuous("x1", lb=0, ub=1)
    x2 = m.continuous("x2", lb=0, ub=1)
    y = m.binary("y")
    m.subject_to(x1 - y >= 0)
    m.subject_to(x2 - y >= 0)
    m.subject_to(x1 + x2 <= 1.5)
    m.minimize(x1)
    return m


def _probing_deltas(stats):
    deltas = [d for d in stats["deltas"] if d["pass_name"] == "probing"]
    assert deltas, "the probing pass did not run"
    return deltas


@pytest.mark.parametrize("env", ["0", "1", None])
def test_probe_stats_count_every_binary(monkeypatch, env):
    """Both probe modes probe every binary and fix only y; unset means the
    worklist probe, the default since its §5 panel (#2507)."""
    if env is None:
        monkeypatch.delenv("DISCOPT_PROBE_WORKLIST", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_PROBE_WORKLIST", env)
    worklist = env != "0"
    n_pad = 6
    stats = run_root_presolve(model_to_repr(_padded_model(n_pad)))[1]
    first = dict(_probing_deltas(stats)[0]["probe_stats"])
    visits = first.pop("worklist_row_visits")
    assert first == {
        "candidates": n_pad + 1,
        "probed": n_pad + 1,
        "useful": 1,
        "last_useful": n_pad + 1,
    }
    # The worklist probe ran (and not under the `=0` opt-out): the base propagation
    # visits all three rows, and y's probe visits rows y appears in.
    if worklist:
        assert visits >= 3
    else:
        assert visits == 0


def _wide_model(n: int):
    """n on/off pairs (x_i <= 10 y_i) under one coupling row: probing has real work."""
    m = dm.Model("wide")
    xs, ys = [], []
    for i in range(n):
        xs.append(m.continuous(f"x{i}", lb=0, ub=10))
        ys.append(m.binary(f"y{i}"))
        m.subject_to(xs[i] - 10 * ys[i] <= 0)
        m.subject_to(xs[i] * xs[i] <= 50 + ys[i])
    m.subject_to(dm.sum(xs) >= 3)
    m.minimize(dm.sum(ys))
    return m


def test_presolve_releases_the_gil():
    repr_ = model_to_repr(_wide_model(400))
    count = [0]
    stop = [False]

    def spin():
        while not stop[0]:
            count[0] += 1

    th = threading.Thread(target=spin)
    th.start()
    try:
        time.sleep(0.05)
        i0 = count[0]
        time.sleep(0.2)
        idle_rate = (count[0] - i0) / 0.2
        c0 = count[0]
        t0 = time.perf_counter()
        run_root_presolve(repr_)
        dt = time.perf_counter() - t0
        during = count[0] - c0
    finally:
        stop[0] = True
        th.join()
    # The probe must have something to measure: a presolve too short to observe
    # would pass whether or not the GIL is released.
    assert dt >= 0.2, f"presolve took {dt:.3f} s; enlarge the model"
    # With the GIL held the spinner gets only the interpreter's switch slots
    # (measured on v0.15.0: 52 thousand/s, ~0.2% of its idle rate); released, it
    # runs at close to its idle rate.
    rate = during / dt
    assert rate > 0.1 * idle_rate, (
        f"spinner ran {rate:.0f}/s during presolve, idle {idle_rate:.0f}/s"
    )
