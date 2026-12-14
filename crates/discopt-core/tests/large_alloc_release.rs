//! `LargeMmap` returns a freed large block to the kernel (#2576).
//!
//! Its own test binary, with one test, so no other test allocates while the
//! process-wide resident figure is read.
#![cfg(unix)]

use discopt_core::large_alloc::{resident_bytes, LargeMmap};
use std::alloc::{GlobalAlloc, Layout};

#[test]
fn a_freed_large_block_leaves_the_process() {
    // Under macOS's `System` allocator the resident figure stays up after the
    // free: the block is kept in the large-block cache.
    let Some(before) = resident_bytes() else {
        eprintln!("no resident-memory reader on this platform; nothing checked");
        return;
    };
    let mib = 1u64 << 20;
    let n = 64 * mib as usize;
    let layout = Layout::from_size_align(n, 8).unwrap();
    let a = LargeMmap;
    unsafe {
        let p = a.alloc(layout);
        assert!(!p.is_null());
        for i in (0..n).step_by(4096) {
            p.add(i).write_volatile(1); // not elided as a dead store
        }
        let held = resident_bytes().unwrap();
        assert!(
            held >= before + 60 * mib,
            "the probe did not make the block resident ({} MiB over the start)",
            held.saturating_sub(before) / mib
        );
        a.dealloc(p, layout);
    }
    let after = resident_bytes().unwrap();
    assert!(
        after < before + 8 * mib,
        "freed 64 MiB but resident is still {} MiB over the start",
        after.saturating_sub(before) / mib
    );
}
