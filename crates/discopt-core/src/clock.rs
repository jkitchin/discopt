//! Whether to stop: a deadline has passed, or the caller of a solve has asked (#2610).
//!
//! Every loop that can run long asks [`over`] or [`past`] about its deadline. A raised flag answers
//! as if the deadline were over, so it takes the paths a time limit takes, and those
//! leave a valid bound.
//!
//! [`Instant`] is the solver's own time: it stands still while a debugger [`hold`]s the
//! search (#2933). A search weighs its work against the time it took, so time spent at a
//! prompt would otherwise make it another search.

use std::cell::{Cell, RefCell};
use std::ops::{Add, AddAssign, Sub};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// How the time of a solve differs from the wall clock's.
#[derive(Debug, Default)]
struct Held {
    /// Nanoseconds for which it was held.
    nanos: AtomicU64,
    /// Where it stands still.
    still: Option<std::time::Instant>,
}

thread_local! {
    /// Shared by the threads of a solve.
    static HELD: RefCell<Option<Arc<Held>>> = const { RefCell::new(None) };
}

/// A moment in the solver's time: [`std::time::Instant`] without what a debugger held.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Instant(std::time::Instant);

impl Instant {
    /// This moment.
    pub fn now() -> Self {
        let now = std::time::Instant::now();
        Instant(HELD.with_borrow(|h| {
            let Some(h) = h else { return now };
            let held = Duration::from_nanos(h.nanos.load(Ordering::Relaxed));
            h.still.or(now.checked_sub(held)).unwrap_or(now)
        }))
    }

    /// The time since.
    pub fn elapsed(&self) -> Duration {
        Instant::now().duration_since(*self)
    }

    /// The time from `earlier` to this moment, zero if that is later.
    pub fn duration_since(&self, earlier: Instant) -> Duration {
        self.0.saturating_duration_since(earlier.0)
    }

    /// [`Self::duration_since`], by the name the standard library has for it.
    pub fn saturating_duration_since(&self, earlier: Instant) -> Duration {
        self.duration_since(earlier)
    }

    /// The time from `earlier` to this moment, `None` if that is later.
    pub fn checked_duration_since(&self, earlier: Instant) -> Option<Duration> {
        self.0.checked_duration_since(earlier.0)
    }

    /// The moment `d` later, if there is one.
    pub fn checked_add(&self, d: Duration) -> Option<Instant> {
        self.0.checked_add(d).map(Instant)
    }

    /// The moment `d` earlier, if there is one.
    pub fn checked_sub(&self, d: Duration) -> Option<Instant> {
        self.0.checked_sub(d).map(Instant)
    }
}

impl Add<Duration> for Instant {
    type Output = Instant;
    fn add(self, d: Duration) -> Instant {
        Instant(self.0 + d)
    }
}

impl AddAssign<Duration> for Instant {
    fn add_assign(&mut self, d: Duration) {
        self.0 += d;
    }
}

impl Sub<Duration> for Instant {
    type Output = Instant;
    fn sub(self, d: Duration) -> Instant {
        Instant(self.0 - d)
    }
}

impl Sub for Instant {
    type Output = Duration;
    fn sub(self, earlier: Instant) -> Duration {
        self.duration_since(earlier)
    }
}

/// Ends what [`holdable`] began. Time goes on where the wall clock is.
#[must_use = "time can be held only while this lives"]
pub struct Holdable(Option<Arc<Held>>);

/// Let this thread, and those it starts, [`hold`] the solver's time.
pub fn holdable() -> Holdable {
    Holdable(HELD.replace(Some(Arc::default())))
}

/// Have the solver's time stand still on this thread and those it starts. What a search does
/// is then the same however slow the machine is, so two of them can be compared. For tests:
/// a time limit would never be reached.
pub fn still() -> Holdable {
    let held = Held {
        still: Some(std::time::Instant::now()),
        ..Held::default()
    };
    Holdable(HELD.replace(Some(Arc::new(held))))
}

impl Drop for Holdable {
    fn drop(&mut self) {
        HELD.set(self.0.take());
    }
}

/// Run `f` outside the solver's time, if it is [`holdable`] here.
pub fn hold<T>(f: impl FnOnce() -> T) -> T {
    let from = std::time::Instant::now();
    let out = f();
    let took = u64::try_from(from.elapsed().as_nanos()).unwrap_or(u64::MAX);
    HELD.with_borrow(|h| {
        if let Some(h) = h {
            h.nanos.fetch_add(took, Ordering::Relaxed);
        }
    });
    out
}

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
    if SEEN.get() || stopped() {
        return true;
    }
    let up = FLAG.with_borrow(|f| f.as_ref().is_some_and(|f| f.load(Ordering::Relaxed)));
    if up {
        SEEN.set(true);
    }
    up
}

thread_local! {
    /// Whether [`stop`] was called, `None` where nobody has said [`stoppable`]. Shared by the
    /// threads of a solve.
    static STOP: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Ends what [`stoppable`] began.
#[must_use = "a stop is heard only while this lives"]
pub struct Stoppable(Option<Arc<AtomicBool>>);

/// Let what the searches of this thread, and of those it starts, call back end them with
/// [`stop`]. It is apart from the flag of [`watch`], which is the caller's: that one is raised for good, and a search that is
/// begun anew after a stop would take it back.
pub fn stoppable() -> Stoppable {
    Stoppable(STOP.replace(Some(Arc::default())))
}

impl Drop for Stoppable {
    fn drop(&mut self) {
        STOP.set(self.0.take());
    }
}

/// End the searches that are [`stoppable`] here, as a raised flag does.
pub fn stop() {
    STOP.with_borrow(|s| {
        if let Some(s) = s {
            s.store(true, Ordering::Relaxed);
        }
    });
}

/// Whether [`stop`] was called.
pub fn stopped() -> bool {
    STOP.with_borrow(|s| s.as_ref().is_some_and(|s| s.load(Ordering::Relaxed)))
}

/// The flag this thread watches, its [`Holdable`] time and whether it is [`stopped`], for a
/// thread it starts.
#[derive(Clone, Debug)]
pub struct Watched {
    flag: Option<Arc<AtomicBool>>,
    held: Option<Arc<Held>>,
    stop: Option<Arc<AtomicBool>>,
}

/// What a thread started here has to [`Watched::watch`].
pub fn watched() -> Watched {
    Watched {
        flag: FLAG.with_borrow(Clone::clone),
        held: HELD.with_borrow(Clone::clone),
        stop: STOP.with_borrow(Clone::clone),
    }
}

impl Watched {
    /// [`watch`] the same flag on this thread, in the same time and with the same [`stop`].
    pub fn watch(self) -> (Watch, Holdable, Stoppable) {
        let time = Holdable(HELD.replace(self.held));
        (watch(self.flag), time, Stoppable(STOP.replace(self.stop)))
    }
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

/// Whether [`hold_bound`] is in force.
pub(crate) fn is_bound_held() -> bool {
    NO_BOUND.get()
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

    #[test]
    fn held_time_does_not_pass() {
        let nap = Duration::from_millis(40);
        let start = Instant::now();
        hold(|| std::thread::sleep(nap));
        assert!(start.elapsed() >= nap, "nothing to hold yet");
        let whole = holdable();
        let (start, wall) = (Instant::now(), std::time::Instant::now());
        hold(|| std::thread::sleep(nap));
        assert!(wall.elapsed() >= nap && start.elapsed() < nap / 2);
        // A thread it starts is in the same time, whoever holds it.
        let same = watched();
        let there = std::thread::spawn(move || {
            let _same = same.watch();
            hold(|| std::thread::sleep(nap));
            Instant::now()
        });
        let there = there.join().unwrap();
        assert!(there.duration_since(start) < nap / 2 && start.elapsed() < nap / 2);
        drop(whole);
        assert!(start.elapsed() >= 2 * nap);
    }

    #[test]
    fn time_can_stand_still() {
        let nap = Duration::from_millis(40);
        let still = still();
        let start = Instant::now();
        std::thread::sleep(nap);
        let same = watched();
        let there = std::thread::spawn(move || {
            let _same = same.watch();
            Instant::now()
        });
        assert!(there.join().unwrap() == start && Instant::now() == start);
        drop(still);
        assert!(start.elapsed() >= nap);
    }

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

    #[test]
    fn a_stop_is_heard_by_all_threads_of_a_solve() {
        stop(); // nobody is stoppable here
        assert!(!stopped() && !over(None));
        let whole = stoppable();
        let (first, second) = (watched(), watched());
        let there = std::thread::spawn(move || {
            let _same = first.watch();
            let before = over(None);
            stop();
            (before, over(None))
        });
        assert_eq!(there.join().unwrap(), (false, true));
        assert!(
            stopped() && over(None),
            "a thread that it started has stopped it"
        );
        let there = std::thread::spawn(move || {
            let same = second.watch();
            let heard = over(None);
            drop(same);
            (heard, over(None))
        });
        assert_eq!(there.join().unwrap(), (true, false));
        {
            let _anew = stoppable();
            assert!(!over(None), "the next search begins anew");
        }
        assert!(over(None));
        drop(whole);
        assert!(!over(None));
    }
}
