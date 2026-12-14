//! A global allocator that gives large blocks back to the kernel (#2576).
//!
//! `LargeMmap` serves every allocation of at least [`THRESHOLD`] bytes with its
//! own anonymous `mmap` and `munmap`s it on free; smaller ones go to
//! [`System`]. The point is what happens on free. macOS's `malloc` keeps a
//! freed block of 128 KiB or more mapped, resident and dirty in its large-block
//! cache (`MALLOC_LARGE (empty)` in `vmmap`), counted in the physical footprint
//! until a later allocation of that size reuses it, and
//! `malloc_zone_pressure_relief` returns none of it. Building a problem frees
//! many such blocks that nothing reuses: the expression memo of `model_to_repr`
//! and its rehashes, and the Rust buffers behind zero-copy NumPy arrays.
//!
//! Measured on #2293's reproducer at N=8192 (229,376 rows), macOS arm64,
//! POUNCE 640c1645, `main` 94ffd73b, 3 interleaved repeats, the extension
//! built with `System` -> with `LargeMmap`; after the build: KiB of RSS per
//! row, freed large blocks still held (`MALLOC_LARGE (empty)`), peak RSS over
//! the start in MiB, physical footprint:
//! - linear: 3.08 -> 1.20-1.26; 429 -> 31-33 MiB; 787 -> 406-416; 914 -> 508-569M
//! - nonlinear, taped: 6.56-6.58 -> 2.70-2.75; 1.0G -> 134 MiB; 1562-1567 ->
//!   770-779; 1.8G -> 979-991M
//! - shared, taped: 5.17-5.19 -> 3.06; 592 -> 168 MiB; 1260-1265 -> 809-811;
//!   1.4G -> 1.0G
//! - nonlinear, trees: 3.11-3.13 -> 2.74-2.82; 100 -> 16 MiB; 1588-1595 ->
//!   772-790; 930-942 -> 857-864M
//! - shared, trees: 3.59-3.66 -> 3.36-3.39; 98-99 -> 53 MiB; 1151-1156 ->
//!   857-863; 987-999 -> 923-942M
//!
//! Build time was unchanged within the repeat spread. What is still held is
//! NumPy's and POUNCE's own frees, which this allocator does not serve.
//!
//! The extension installs it on macOS only: on Linux the same reproducer
//! already measures what macOS does with the cache off (`MallocLargeCache=0`,
//! linear 1.09 KiB/row on both; #2575), so there is no cache to bypass. It compiles
//! on every Unix so that its tests run in the per-PR CI, which has only Linux
//! runners; the release workflow's wheel smoke solves with it installed on
//! both macOS architectures.
//!
//! The cost is a fresh mapping, and so fresh page faults, for every large
//! allocation instead of a reused cached block, and a `realloc` of a mapped
//! block to a different span always copies. Neither moved build time above.

use std::alloc::{GlobalAlloc, Layout, System};

/// Smallest allocation served by its own mapping. Above macOS's 128 KiB
/// large-block threshold so the per-allocation `mmap` stays rare.
pub const THRESHOLD: usize = 1 << 20;

/// Granularity a mapping's length is rounded to: a multiple of the 4 KiB and
/// 16 KiB page sizes. `mmap` itself rounds up to the real page size.
const GRANULE: usize = 1 << 14;

/// Largest alignment served by a mapping. `mmap` returns page-aligned
/// addresses, and 4 KiB is the smallest page on any supported target.
const MAX_ALIGN: usize = 1 << 12;

/// See the module documentation.
pub struct LargeMmap;

#[inline]
fn mapped(layout: &Layout) -> bool {
    layout.size() >= THRESHOLD && layout.align() <= MAX_ALIGN
}

#[inline]
fn span(size: usize) -> usize {
    (size + GRANULE - 1) & !(GRANULE - 1)
}

unsafe fn map(size: usize) -> *mut u8 {
    let p = libc::mmap(
        std::ptr::null_mut(),
        span(size),
        libc::PROT_READ | libc::PROT_WRITE,
        libc::MAP_PRIVATE | libc::MAP_ANON,
        -1,
        0,
    );
    if p == libc::MAP_FAILED {
        std::ptr::null_mut()
    } else {
        p.cast()
    }
}

// SAFETY: `dealloc` and `realloc` choose the mapping or `System` path with the
// same `mapped` test `alloc` used, on the layout the caller must pass back
// unchanged, so every block is returned to the allocator that made it.
unsafe impl GlobalAlloc for LargeMmap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if mapped(&layout) {
            map(layout.size())
        } else {
            System.alloc(layout)
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if mapped(&layout) {
            map(layout.size()) // anonymous mappings are zero-filled
        } else {
            System.alloc_zeroed(layout)
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if mapped(&layout) {
            libc::munmap(ptr.cast(), span(layout.size()));
        } else {
            System.dealloc(ptr, layout)
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = Layout::from_size_align_unchecked(new_size, layout.align());
        match (mapped(&layout), mapped(&new)) {
            (false, false) => System.realloc(ptr, layout, new_size),
            (true, true) if span(layout.size()) == span(new_size) => ptr,
            _ => {
                let q = self.alloc(new);
                if !q.is_null() {
                    std::ptr::copy_nonoverlapping(ptr, q, layout.size().min(new_size));
                    self.dealloc(ptr, layout);
                }
                q
            }
        }
    }
}

/// This process's resident memory in bytes: the physical footprint on macOS
/// (what memory pressure acts on, and what counts the large-block cache), the
/// resident set from `/proc/self/statm` on Linux. `None` elsewhere or on error.
pub fn resident_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V2,
                (&mut info as *mut libc::rusage_info_v2).cast(),
            )
        };
        (rc == 0).then_some(info.ri_phys_footprint)
    }
    #[cfg(target_os = "linux")]
    {
        let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
        let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        (page > 0).then(|| pages * page as u64)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    unsafe fn filled(a: &LargeMmap, layout: Layout) -> *mut u8 {
        let p = a.alloc(layout);
        assert!(!p.is_null());
        assert_eq!(p as usize % layout.align(), 0);
        for i in 0..layout.size() {
            *p.add(i) = (i % 251) as u8;
        }
        p
    }

    unsafe fn check(p: *const u8, n: usize) {
        for i in 0..n {
            assert_eq!(*p.add(i), (i % 251) as u8, "byte {i}");
        }
    }

    #[test]
    fn sizes_on_both_sides_of_the_threshold_round_trip() {
        let a = LargeMmap;
        let mut checked = 0;
        for size in [
            1,
            4096,
            THRESHOLD - 1,
            THRESHOLD,
            THRESHOLD + 1,
            5 * MIB + 3,
        ] {
            for align in [1, 8, 64, 4096, 1 << 14] {
                let layout = Layout::from_size_align(size, align).unwrap();
                unsafe {
                    let p = filled(&a, layout);
                    check(p, size);
                    a.dealloc(p, layout);
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 30);
    }

    #[test]
    fn zeroed_allocations_are_zero() {
        let a = LargeMmap;
        for size in [100, THRESHOLD, 3 * MIB] {
            let layout = Layout::from_size_align(size, 8).unwrap();
            unsafe {
                let p = a.alloc_zeroed(layout);
                assert!(!p.is_null());
                assert!((0..size).all(|i| *p.add(i) == 0));
                a.dealloc(p, layout);
            }
        }
    }

    #[test]
    fn realloc_keeps_the_prefix_across_the_threshold() {
        let a = LargeMmap;
        // small -> small, small -> mapped, mapped -> mapped (same span, larger
        // span, smaller span), mapped -> small
        let path = [
            100,
            200,
            THRESHOLD + 7,
            THRESHOLD + 100,
            4 * MIB,
            2 * MIB + 1,
            THRESHOLD - 1,
            64,
        ];
        unsafe {
            let mut layout = Layout::from_size_align(path[0], 16).unwrap();
            let mut p = filled(&a, layout);
            for &n in &path[1..] {
                let keep = layout.size().min(n);
                p = a.realloc(p, layout, n);
                assert!(!p.is_null());
                check(p, keep);
                layout = Layout::from_size_align(n, 16).unwrap();
                for i in keep..n {
                    *p.add(i) = (i % 251) as u8;
                }
            }
            a.dealloc(p, layout);
        }
    }
}
