//! Whether to stop: a deadline has passed, or the caller of a solve has asked (#2610).
//!
//! Every loop that can run long asks [`past`] about its deadline. A raised flag answers
//! as if the deadline were over, so it takes the paths a time limit takes, and those
//! leave a valid bound.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

thread_local! {
    static FLAG: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Whether `deadline` is over, or the flag this thread [`watch`]es is raised.
pub fn past(deadline: Instant) -> bool {
    raised() || Instant::now() >= deadline
}

/// Whether the flag this thread watches is raised.
pub fn raised() -> bool {
    FLAG.with_borrow(|f| f.as_ref().is_some_and(|f| f.load(Ordering::Relaxed)))
}

/// Ends what [`watch`] began and brings back the flag before it.
#[must_use = "the flag is watched only while this lives"]
pub struct Watch(Option<Arc<AtomicBool>>);

/// Watch `flag`, or none, on this thread. Threads that a solve starts do not see it.
pub fn watch(flag: Option<Arc<AtomicBool>>) -> Watch {
    Watch(FLAG.replace(flag))
}

impl Drop for Watch {
    fn drop(&mut self) {
        FLAG.set(self.0.take());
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
        assert!(past(far));
        {
            let _inner = watch(None);
            assert!(!past(far));
        }
        assert!(past(far));
        assert!(std::thread::spawn(move || !past(far)).join().unwrap());
        drop(outer);
        assert!(!past(far));
    }
}
