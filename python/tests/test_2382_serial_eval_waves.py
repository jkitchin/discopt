"""#2382: overlapping node waves share pounce's serial-evaluation setting.

``_serial_tape_eval_in_wave`` sets ``POUNCE_NL_PARALLEL_EVAL=0`` for a
``solve_nlp_batch`` wave (#1917). Before #2382 a second, overlapping wave took
the first wave's temporary ``0`` for a user value, and the first wave's exit
removed it while the second was still running. The waves are now
reference-counted under a lock.
"""

from __future__ import annotations

import os

import pytest
from discopt import solver as S

V = S._POUNCE_PARALLEL_EVAL_ENV


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.delenv(V, raising=False)
    monkeypatch.setattr(S, "_SERIAL_EVAL_WAVES", 0)
    monkeypatch.setattr(S, "_SERIAL_EVAL_SET", False)
    yield
    os.environ.pop(V, None)


def _fail_once(real, exc=OSError("simulated")):
    calls = {"n": 0}

    def fake(*args):
        calls["n"] += 1
        if calls["n"] == 1:
            raise exc
        return real(*args)

    return fake, calls


def test_overlapping_waves_keep_setting_until_last_exits():
    a = S._serial_tape_eval_in_wave()
    b = S._serial_tape_eval_in_wave()
    a.__enter__()
    b.__enter__()
    assert os.environ.get(V) == "0"
    a.__exit__(None, None, None)
    assert os.environ.get(V) == "0", "first wave's exit dropped the setting"
    b.__exit__(None, None, None)
    assert V not in os.environ
    assert S._SERIAL_EVAL_WAVES == 0 and S._SERIAL_EVAL_SET is False


def test_user_value_untouched_by_overlapping_waves(monkeypatch):
    monkeypatch.setenv(V, "1")
    with S._serial_tape_eval_in_wave():
        with S._serial_tape_eval_in_wave():
            assert os.environ[V] == "1"
        assert os.environ[V] == "1"
    assert os.environ[V] == "1"
    assert S._SERIAL_EVAL_WAVES == 0


def test_failed_putenv_leaves_no_count_and_next_wave_recovers(monkeypatch):
    fake, calls = _fail_once(os.putenv)
    monkeypatch.setattr(os, "putenv", fake)
    with pytest.raises(OSError):
        with S._serial_tape_eval_in_wave():
            pass
    assert calls["n"] == 1
    assert V not in os.environ
    assert S._SERIAL_EVAL_WAVES == 0 and S._SERIAL_EVAL_SET is False
    with S._serial_tape_eval_in_wave():
        assert os.environ.get(V) == "0"
    assert V not in os.environ


def _wave_with_failed_removal(monkeypatch):
    fake, calls = _fail_once(os.unsetenv)
    monkeypatch.setattr(os, "unsetenv", fake)
    with pytest.raises(OSError):
        with S._serial_tape_eval_in_wave():
            assert os.environ.get(V) == "0"
    assert calls["n"] == 1
    assert os.environ.get(V) == "0"  # the leftover
    assert S._SERIAL_EVAL_WAVES == 0 and S._SERIAL_EVAL_SET is True


def test_failed_unsetenv_next_wave_removes_leftover(monkeypatch):
    _wave_with_failed_removal(monkeypatch)
    with S._serial_tape_eval_in_wave():
        assert os.environ.get(V) == "0"
    assert V not in os.environ
    assert S._SERIAL_EVAL_SET is False


def test_failed_unsetenv_then_user_sets_value_is_kept(monkeypatch):
    _wave_with_failed_removal(monkeypatch)
    os.environ[V] = "1"
    with S._serial_tape_eval_in_wave():
        assert os.environ[V] == "1"
    assert os.environ[V] == "1"
    assert S._SERIAL_EVAL_SET is False


def test_failed_unsetenv_then_user_clears_reapplies_serial(monkeypatch):
    _wave_with_failed_removal(monkeypatch)
    del os.environ[V]
    with S._serial_tape_eval_in_wave():
        assert os.environ.get(V) == "0"
    assert V not in os.environ
    assert S._SERIAL_EVAL_SET is False


def test_waves_on_threads_never_see_setting_dropped():
    import threading

    n_threads, rounds = 8, 200
    start = threading.Barrier(n_threads)
    seen_bad = []
    checks = [0]
    lock = threading.Lock()

    def worker():
        start.wait()
        for _ in range(rounds):
            with S._serial_tape_eval_in_wave():
                v = os.environ.get(V)
                with lock:
                    checks[0] += 1
                    if v != "0":
                        seen_bad.append(v)

    ts = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert checks[0] == n_threads * rounds
    assert seen_bad == []
    assert V not in os.environ and S._SERIAL_EVAL_WAVES == 0
