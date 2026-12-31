//! What a solve did in all of its searches together (#3012).
//!
//! An answer has the counts of the searches that it was put together from. A solve can make
//! more of them: a side search for a point, or one that is given up. This counts where the work
//! is done, so nothing is left out, whatever becomes of its result.
//!
//! [`begin`] opens a tally for this thread and, by [`crate::clock::watched`], for those that it
//! starts. Without one the counting does nothing.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// The counts, shared by the threads of a solve.
#[derive(Debug, Default)]
pub struct Tally {
    mips: AtomicUsize,
    mip_nodes: AtomicUsize,
    lp_iterations: AtomicUsize,
    nlps: AtomicUsize,
    nlp_iterations: AtomicUsize,
    nlp_nanos: AtomicU64,
}

/// What a [`Tally`] holds at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counts {
    /// Searches of the MILP engine for a linear program with integers. The engine's own
    /// sub-MIPs are a part of the search that makes them.
    pub mips: usize,
    /// Nodes of the engine's searches.
    pub mip_nodes: usize,
    /// Simplex pivots of the engine's searches, those for a program without integers among them.
    pub lp_iterations: usize,
    /// Runs of the interior-point solver.
    pub nlps: usize,
    /// Its iterations.
    pub nlp_iterations: usize,
    /// The time in it, functions of the caller included. Runs on several threads at once add up.
    pub nlp_time: Duration,
}

impl Counts {
    /// No work.
    pub const NONE: Counts = Counts {
        mips: 0,
        mip_nodes: 0,
        lp_iterations: 0,
        nlps: 0,
        nlp_iterations: 0,
        nlp_time: Duration::ZERO,
    };
}

impl Tally {
    /// The counts so far.
    pub fn counts(&self) -> Counts {
        let of = |n: &AtomicUsize| n.load(Ordering::Relaxed);
        Counts {
            mips: of(&self.mips),
            mip_nodes: of(&self.mip_nodes),
            lp_iterations: of(&self.lp_iterations),
            nlps: of(&self.nlps),
            nlp_iterations: of(&self.nlp_iterations),
            nlp_time: Duration::from_nanos(self.nlp_nanos.load(Ordering::Relaxed)),
        }
    }
}

thread_local! {
    static HERE: RefCell<Option<Arc<Tally>>> = const { RefCell::new(None) };
}

/// Ends what [`begin`] began and brings back the tally before it.
#[must_use = "work is counted only while this lives"]
pub struct Tallied(Option<Arc<Tally>>);

impl Drop for Tallied {
    fn drop(&mut self) {
        HERE.set(self.0.take());
    }
}

/// Count the work of this thread in `tally`, or with `None` not at all.
pub fn begin(tally: Option<Arc<Tally>>) -> Tallied {
    Tallied(HERE.replace(tally))
}

/// The tally of this thread, for one that it starts.
pub fn here() -> Option<Arc<Tally>> {
    HERE.with_borrow(Clone::clone)
}

/// One search of the MILP engine, with `integers` or for a linear program without.
pub fn mip(integers: bool, nodes: usize, lp_iterations: usize) {
    HERE.with_borrow(|t| {
        if let Some(t) = t {
            t.mips.fetch_add(usize::from(integers), Ordering::Relaxed);
            t.mip_nodes.fetch_add(nodes, Ordering::Relaxed);
            t.lp_iterations.fetch_add(lp_iterations, Ordering::Relaxed);
        }
    });
}

/// One run of the interior-point solver.
pub fn nlp(iterations: usize, time: Duration) {
    HERE.with_borrow(|t| {
        if let Some(t) = t {
            t.nlps.fetch_add(1, Ordering::Relaxed);
            t.nlp_iterations.fetch_add(iterations, Ordering::Relaxed);
            let nanos = u64::try_from(time.as_nanos()).unwrap_or(u64::MAX);
            t.nlp_nanos.fetch_add(nanos, Ordering::Relaxed);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_counts_where_a_tally_is_open_and_in_the_threads_that_share_it() {
        nlp(9, Duration::from_secs(9)); // nobody counts
        let outer = Arc::new(Tally::default());
        let _outer = begin(Some(outer.clone()));
        mip(true, 5, 100);
        {
            let inner = Arc::new(Tally::default());
            let _inner = begin(Some(inner.clone()));
            mip(false, 1, 7);
            assert_eq!(inner.counts().lp_iterations, 7);
            assert_eq!(inner.counts().mips, 0);
        }
        let watched = crate::clock::watched();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                nlp(1, Duration::from_secs(1)); // not yet
                let _on = watched.watch();
                nlp(4, Duration::from_millis(20));
            });
        });
        let counts = outer.counts();
        let expected = Counts {
            mips: 1,
            mip_nodes: 5,
            lp_iterations: 100,
            nlps: 1,
            nlp_iterations: 4,
            nlp_time: Duration::from_millis(20),
        };
        assert_eq!(counts, expected);
    }
}
