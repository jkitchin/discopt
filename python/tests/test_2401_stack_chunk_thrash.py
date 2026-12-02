"""#2401: a solve must not thrash CPython's frame-stack chunks, whatever the caller depth.

CPython 3.12 (and 3.13 < 3.13.13, 3.14 < 3.14.4) ``munmap``s a 16 KiB frame-stack
chunk as soon as its first frame returns (python/cpython#142183). A hot call whose
frame lands first in a chunk then maps, faults in and unmaps a chunk on every call.
Measured on ``ex8_1_6`` (CPython 3.12.3, 1.5 s per solve, caller frame swept in
384-byte steps over 16 KiB): 9 of 44 caller depths thrashed (up to 111k minor faults)
before the fix, 0 of 44 after.

The behavioural test reproduces the mechanism without a solve: a hot leaf call,
invoked from a caller whose frame size is swept across a whole chunk. The control
arm must thrash at some depth (otherwise the probe measured nothing, CLAUDE.md §6);
the arm run through ``_runs_in_fresh_stack_chunk`` must not thrash at any depth.
"""

from __future__ import annotations

import sys

import pytest
from discopt import solver as S

# Page-fault counts come from ``getrusage``; Windows has no ``resource`` module.
resource = pytest.importorskip("resource")

_AFFECTED = S._stack_chunks_thrash()

# A leaf with a ~1.6 KiB frame, so the window of caller depths in which it is the first
# frame of a chunk is ~200 slots wide and a 64-slot sweep step cannot miss it.
_LEAF_SLOTS = 200
_STEP = 64
_CALLS = 1000


def _leaf(a, b):
    return a + b


_leaf.__code__ = _leaf.__code__.replace(co_stacksize=_LEAF_SLOTS)


def _hot(n):
    s = 0
    for i in range(n):
        s = _leaf(s, i)
    return s


def _caller(fn, n):
    return fn(n)


def _faults_at_each_depth(fn) -> list[int]:
    """Minor faults of ``fn(_CALLS)`` called from frames swept across a 16 KiB chunk."""
    out = []
    for pad in range(0, 2048 + _STEP, _STEP):
        padded = type(_caller)(
            _caller.__code__.replace(co_stacksize=_caller.__code__.co_stacksize + pad),
            _caller.__globals__,
        )
        padded(fn, 10)  # warm-up: a first call may legitimately fault in a fresh chunk
        before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        padded(fn, _CALLS)
        out.append(resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before)
    return out


@pytest.mark.smoke
def test_version_gate():
    gate = S._stack_chunks_thrash
    assert gate("cpython", (3, 12, 13))
    # The 3.13 backport, python/cpython#146123, is first in v3.13.13.
    assert gate("cpython", (3, 13, 12))
    assert not gate("cpython", (3, 13, 13))
    assert not gate("cpython", (3, 13, 18))
    assert gate("cpython", (3, 14, 3))
    assert not gate("cpython", (3, 14, 4))
    assert not gate("cpython", (3, 15, 0))
    assert not gate("pypy", (3, 12, 0))


@pytest.mark.smoke
def test_trampoline_frame_cannot_fit_a_16k_chunk_and_gets_128k():
    """The sizes the fix relies on (``Python/pystate.c``: 16 KiB chunks, data after a
    3-word header, a new chunk sized to the frame plus 1,000 slots, doubling)."""
    co = S._fresh_chunk_call.__code__
    slots = co.co_stacksize + co.co_nlocals  # a lower bound on the frame size
    assert slots * 8 > 16 * 1024 - 3 * 8, "the trampoline would fit an ordinary chunk"
    chunk = 16 * 1024
    while chunk < 8 * (slots + 1000):
        chunk *= 2
    assert chunk == 128 * 1024
    assert chunk - 8 * slots > 64 * 1024, "too little room above the trampoline"


@pytest.mark.smoke
def test_solve_model_runs_in_a_fresh_chunk_innermost():
    """The wrapper sits directly on the solve body (so a ``_scoped_deep_recursion``
    worker thread gets it too), and only on interpreters with the bug."""
    chain = []
    fn = S.solve_model
    while hasattr(fn, "__wrapped__"):
        chain.append(fn.__code__.co_qualname)  # ``wraps`` copies ``__qualname__``
        fn = fn.__wrapped__
    assert fn.__code__.co_name == "solve_model"
    innermost = chain[-1]
    if _AFFECTED:
        assert innermost.startswith("_runs_in_fresh_stack_chunk."), chain
    else:
        assert not any(q.startswith("_runs_in_fresh_stack_chunk.") for q in chain), chain


@pytest.mark.smoke
@pytest.mark.skipif(not _AFFECTED, reason="interpreter caches a spare stack chunk")
def test_nested_calls_reuse_the_outer_chunk_and_the_flag_resets():
    seen = []

    @S._runs_in_fresh_stack_chunk
    def solve(depth):
        seen.append(S._FRESH_CHUNK.active)
        if depth:
            solve(depth - 1)
        if depth == 0:
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        solve(1)
    assert seen == [True, True]
    assert S._FRESH_CHUNK.active is False


@pytest.mark.skipif(not _AFFECTED, reason="interpreter caches a spare stack chunk")
@pytest.mark.skipif(
    not sys.platform.startswith(("linux", "darwin")), reason="needs ru_minflt fault counts"
)
def test_no_caller_depth_thrashes_inside_the_wrapper():
    control = _faults_at_each_depth(_hot)
    # Prove the probe fired: some depth thrashes without the fix (~1 fault per call).
    assert max(control) >= _CALLS // 2, (
        f"control never thrashed (max {max(control)} faults per {_CALLS} calls): the "
        "version gate or the probe is wrong"
    )

    fixed = _faults_at_each_depth(S._runs_in_fresh_stack_chunk(_hot))
    assert len(fixed) == len(control) > 30
    assert max(fixed) < _CALLS // 20, fixed
