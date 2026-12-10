"""#2507: root probing's work limit (``DISCOPT_PROBE_MAX_USELESS``) and the GIL.

Root presolve's probing pass probed every binary on every sweep, with only the
presolve wall budget to stop it, and held the GIL for the whole run. These tests pin:

* the per-sweep ``probe_stats`` the probing deltas now carry;
* the limit: unset (the default) probes every binary; ``N`` stops a sweep after
  ``N`` consecutive useless probes; a malformed value is refused loudly;
* that presolve releases the GIL, so another Python thread keeps running.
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


def _presolve(model, monkeypatch, limit):
    if limit is None:
        monkeypatch.delenv("DISCOPT_PROBE_MAX_USELESS", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_PROBE_MAX_USELESS", limit)
    return run_root_presolve(model_to_repr(model))[1]


def test_default_probes_every_binary(monkeypatch):
    n_pad = 6
    stats = _presolve(_padded_model(n_pad), monkeypatch, None)
    first = _probing_deltas(stats)[0]["probe_stats"]
    assert first["candidates"] == n_pad + 1
    assert first["probed"] == n_pad + 1
    assert not first["stopped_by_useless"]
    assert first["useful"] >= 1


def test_limit_stops_a_sweep_after_a_useless_run(monkeypatch):
    n_pad = 6
    stats = _presolve(_padded_model(n_pad), monkeypatch, "3")
    first = _probing_deltas(stats)[0]["probe_stats"]
    assert first["stopped_by_useless"]
    assert first["probed"] == 3
    assert first["useful"] == 0


def test_limit_zero_is_no_limit(monkeypatch):
    model = _padded_model(6)
    base = _presolve(model, monkeypatch, None)
    zero = _presolve(model, monkeypatch, "0")
    assert list(base["bounds_lo"]) == list(zero["bounds_lo"])
    assert list(base["bounds_hi"]) == list(zero["bounds_hi"])
    assert not _probing_deltas(zero)[0]["probe_stats"]["stopped_by_useless"]


def test_malformed_limit_is_refused(monkeypatch):
    with pytest.raises(BaseException, match="DISCOPT_PROBE_MAX_USELESS"):
        _presolve(_padded_model(2), monkeypatch, "lots")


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


def test_presolve_releases_the_gil(monkeypatch):
    monkeypatch.delenv("DISCOPT_PROBE_MAX_USELESS", raising=False)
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
