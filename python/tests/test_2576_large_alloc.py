"""#2576: on macOS the Rust extension gives freed large blocks back to the kernel.

macOS's ``malloc`` keeps a freed block of 128 KiB or more resident in its
large-block cache, counted in the physical footprint. Building a problem frees
many such blocks in the extension (the ``model_to_repr`` memo and its
rehashes, the buffers behind zero-copy arrays), and on #2293's reproducer they
were 0.4-1.0 GiB of the memory left after the build. The extension now serves
large allocations with their own mappings on macOS
(``discopt_core::large_alloc``); this checks that one such block, once freed,
no longer counts.
"""

from __future__ import annotations

import sys

import discopt._rust as R
import pytest

MIB = 1 << 20


def test_the_returning_allocator_is_installed_on_macos_only():
    *_, installed = R._large_alloc_probe(MIB)
    assert installed == (sys.platform == "darwin")


@pytest.mark.skipif(sys.platform != "darwin", reason="the allocator is installed on macOS only")
def test_a_freed_large_block_leaves_the_footprint():
    before, held, after, installed = R._large_alloc_probe(64 * MIB)
    assert installed
    assert None not in (before, held, after)
    # The probe fired: the block was resident while held.
    assert held - before >= 60 * MIB, (before, held)
    # Under macOS's own allocator `after` stays ~64 MiB up (the cached block).
    left = (after - before) / MIB
    assert after - before < 8 * MIB, f"{left:.1f} MiB still resident after the free"
