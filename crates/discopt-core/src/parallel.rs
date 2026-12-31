//! Whether this platform can actually run a parallel wave.
//!
//! Rayon builds its global thread pool lazily, on first use, and if that build
//! fails it **panics** rather than returning an error:
//!
//! ```text
//! thread '<unnamed>' panicked at rayon-core/src/registry.rs:171:10:
//! The global thread pool has not been initialized.:
//! ThreadPoolBuildError { kind: IOError(Os { code: 6, kind: WouldBlock }) }
//! ```
//!
//! That is what happens under Pyodide/emscripten, which has no pthreads. The
//! panic crosses the PyO3 boundary as `pyo3_runtime.PanicException`, which
//! derives from `BaseException` *by design* (pyo3 `src/panic.rs`: "so that it
//! will typically propagate all the way through the stack and cause the Python
//! interpreter to exit"). So no `except Exception` fallback on the Python side
//! can catch it, and every serial fallback discopt has is bypassed.
//!
//! The fix is to ask the question before calling, not to catch the panic
//! afterwards: a panic from inside a rayon *task* is a real bug and must stay
//! loud, so nothing here widens a catch. This only declines to enter the
//! parallel branch on a platform that cannot run it.
//!
//! The probe is a capability test, not a platform test. `cfg(target_os =
//! "emscripten")` would cover today's case and silently miss the next
//! threadless target (wasi, a seccomp sandbox, a thread-limited container that
//! is at its limit); spawning one thread asks exactly what rayon is about to
//! ask. It runs once per process and is then a relaxed atomic load.

use std::cell::Cell;
use std::sync::OnceLock;

/// True when this process can spawn an OS thread, so rayon's global pool can
/// be built.
///
/// Cached: the spawn happens at most once per process. A `false` here is not
/// an error — callers take their serial path, which is always present because
/// the parallel branches are optimizations over a serial default.
pub fn threads_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| match std::thread::Builder::new().spawn(|| {}) {
        Ok(handle) => handle.join().is_ok(),
        Err(_) => false,
    })
}

thread_local! {
    static ONE: Cell<bool> = const { Cell::new(false) };
}

/// Ends what [`one_thread`] began.
#[must_use = "the work stays on this thread only while this lives"]
#[derive(Debug)]
pub struct OneThread(bool);

impl Drop for OneThread {
    fn drop(&mut self) {
        ONE.set(self.0);
    }
}

/// Where `on`, keep what is computed here on one thread while the guard lives (#3029): trees and
/// batches are searched one node after the other, and no factorization starts a thread pool. A
/// thread that is started and waited for has it from [`crate::clock::watched`]. Inside another
/// such scope it stays on, whatever `on` is.
pub fn one_thread(on: bool) -> OneThread {
    OneThread(set_one_thread(on || ONE.get()))
}

/// Begin or end the scope of [`one_thread`] without a guard, for a caller in another language:
/// what held before, which it gives back at the end.
pub fn set_one_thread(on: bool) -> bool {
    ONE.replace(on)
}

/// Whether [`one_thread`] holds here.
pub fn is_one_thread() -> bool {
    ONE.get()
}

/// Whether work may be spread over threads here: there are some ([`threads_available`]), and the
/// caller did not ask for one ([`one_thread`]).
pub fn may_spread() -> bool {
    !is_one_thread() && threads_available()
}

/// Whether a symmetric factorization of order `n` is to run without FERAL's thread pool.
///
/// Every solver of FERAL builds a pool of its own, one thread per CPU, at its first factorization
/// and whatever the size (#3029): a model of two variables reserved 2.7 GB of address space on 36
/// cores, and on 4 a quarter of its time went into starting threads. Below the two sizes here no
/// part of a factorization is given to a second thread, and at any size the factors have the same
/// bits without it.
pub fn factors_alone(n: usize) -> bool {
    use feral::dense::factor::INTRAFRONT_MIN_AREA;
    use feral::numeric::factorize::PAR_MIN_FLOPS;
    /// Most columns that FERAL eliminates before it updates the rest of a front.
    const PANEL: usize = 128;
    // The columns of every front times the square of its rows add up to `n^3` at most.
    let work = (n as u64).saturating_pow(3);
    is_one_thread() || (work < PAR_MIN_FLOPS && n.saturating_mul(PANEL) < INTRAFRONT_MIN_AREA)
}

/// `work`, where [`one_thread`] holds in a rayon pool of one thread: for a library that asks rayon
/// for its number of threads, as the question alone starts the global pool.
pub fn contained<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    #[cfg(feature = "parallel")]
    if is_one_thread() {
        if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(1).build() {
            return pool.install(work);
        }
    }
    work()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_are_available_on_a_hosted_platform() {
        // The test suite itself runs threads, so anything but `true` here means
        // the probe is broken rather than the platform being threadless.
        assert!(threads_available());
    }

    #[test]
    fn the_probe_is_cached_and_stable() {
        let first = threads_available();
        for _ in 0..1000 {
            assert_eq!(threads_available(), first);
        }
    }

    #[test]
    fn one_thread_lasts_as_long_as_its_guard_and_goes_with_the_work() {
        assert!(!is_one_thread() && may_spread());
        {
            let _outer = one_thread(true);
            assert!(is_one_thread() && !may_spread());
            {
                let _inner = one_thread(false);
                assert!(is_one_thread(), "an inner scope does not take it back");
            }
            assert!(is_one_thread());
            let same = crate::clock::watched();
            let (with, without) = std::thread::scope(|s| {
                let with = s.spawn(|| {
                    let _same = same.watch();
                    is_one_thread()
                });
                let without = s.spawn(is_one_thread);
                (with.join().unwrap(), without.join().unwrap())
            });
            assert!(with && !without);
        }
        assert!(!is_one_thread());
        let _off = one_thread(false);
        assert!(!is_one_thread());
    }

    #[test]
    fn a_small_factorization_is_alone_and_a_large_one_only_on_one_thread() {
        // 215^3 < 10^7 < 216^3, FERAL's own floor for its tree.
        assert!([0, 1, 100, 215].into_iter().all(factors_alone));
        assert!(![216, 1000, usize::MAX].into_iter().any(factors_alone));
        let _one = one_thread(true);
        assert!([1, 1000, usize::MAX].into_iter().all(factors_alone));
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn contained_work_sees_one_worker() {
        let _one = one_thread(true);
        assert_eq!(contained(rayon::current_num_threads), 1);
    }
}
