//! Whether to stop: a deadline has passed, or the caller of a solve has asked (#2610).
//!
//! Every loop that can run long asks [`over`] or [`past`] about its deadline. A raised flag answers
//! as if the deadline were over, so it takes the paths a time limit takes, and those
//! leave a valid bound.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

thread_local! {
    static FLAG: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
    // Whether this thread has seen its flag raised: it stays so, for a check that was cut
    // short must not be read as complete when the caller lowers the flag.
    static SEEN: Cell<bool> = const { Cell::new(false) };
}

/// Whether `deadline` is over, or the flag this thread [`watch`]es is raised.
pub fn past(deadline: Instant) -> bool {
    raised() || Instant::now() >= deadline
}

/// [`past`] for a deadline that may be missing: then only the flag counts.
pub fn over(deadline: Option<Instant>) -> bool {
    raised() || deadline.is_some_and(|d| Instant::now() >= d)
}

/// Whether the flag this thread watches is, or was, raised.
pub fn raised() -> bool {
    if SEEN.get() {
        return true;
    }
    let up = FLAG.with_borrow(|f| f.as_ref().is_some_and(|f| f.load(Ordering::Relaxed)));
    if up {
        SEEN.set(true);
    }
    up
}

/// The flag this thread watches, for a thread it starts.
pub fn watched() -> Option<Arc<AtomicBool>> {
    FLAG.with_borrow(Clone::clone)
}

/// Ends what [`watch`] began and brings back the flag before it.
#[must_use = "the flag is watched only while this lives"]
pub struct Watch(Option<Arc<AtomicBool>>, bool);

/// Watch `flag`, or none, on this thread. A thread it starts watches [`watched`].
pub fn watch(flag: Option<Arc<AtomicBool>>) -> Watch {
    Watch(FLAG.replace(flag), SEEN.replace(false))
}

impl Drop for Watch {
    fn drop(&mut self) {
        FLAG.set(self.0.take());
        SEEN.set(self.1);
    }
}

/// Where a search stands: nodes, open nodes, bound and best value.
type Told = dyn FnMut(usize, usize, f64, Option<f64>);

thread_local! {
    static TELL: RefCell<Option<Box<Told>>> = const { RefCell::new(None) };
    static NO_BOUND: Cell<bool> = const { Cell::new(false) };
}

/// Ends what [`tell`] or [`hold_bound`] began.
#[must_use = "it lasts only while this lives"]
pub struct Telling(Option<Option<Box<Told>>>, bool);

/// Have the linear search this thread starts report to `f`. Unlike a debug hook this
/// changes nothing about the search: it only reads, and only on this thread.
pub fn tell(f: Option<Box<Told>>) -> Telling {
    Telling(Some(TELL.replace(f)), NO_BOUND.replace(false))
}

/// Report no bound for now: the one the search holds is not proved for the caller's model.
pub fn hold_bound() -> Telling {
    Telling(None, NO_BOUND.replace(true))
}

/// Tell the listener, if there is one, where the search stands.
pub fn report(nodes: usize, open: usize, bound: f64, best: Option<f64>) {
    TELL.with_borrow_mut(|f| {
        if let Some(f) = f {
            let bound = if NO_BOUND.get() {
                f64::NEG_INFINITY
            } else {
                bound
            };
            f(nodes, open, bound, best);
        }
    });
}

impl Drop for Telling {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            TELL.set(f);
        }
        NO_BOUND.set(self.1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_raised_flag_counts_as_a_passed_deadline() {
        let far = Instant::now() + Duration::from_secs(3600);
        assert!(!past(far) && past(Instant::now()));
        let flag = Arc::new(AtomicBool::new(false));
        let outer = watch(Some(Arc::clone(&flag)));
        assert!(!past(far));
        flag.store(true, Ordering::Relaxed);
        assert!(past(far) && over(None));
        flag.store(false, Ordering::Relaxed);
        assert!(past(far), "seen once, it counts");
        {
            let _inner = watch(None);
            assert!(!past(far) && !over(None));
        }
        assert!(past(far));
        assert!(std::thread::spawn(move || !past(far)).join().unwrap());
        drop(outer);
        assert!(!past(far) && !over(None) && over(Some(Instant::now())));
    }
}
