//! Whether to stop: a deadline has passed, or the caller of a solve has asked (#2610).
//!
//! Every loop that can run long asks [`over`] or [`past`] about its deadline. A raised flag answers
//! as if the deadline were over, so it takes the paths a time limit takes, and those
//! leave a valid bound.
//!
//! [`Instant`] is the solver's own time: it stands still while a debugger [`hold`]s the
//! search (#2933). A search weighs its work against the time it took, so time spent at a
//! prompt would otherwise make it another search.
//!
//! A clock answers one of two questions (#912). The caller's time limit says when to stop
//! (role 1). A share of it, or a number of seconds given to one stage, says how much work
//! that stage does (role 2), and makes the answer a function of how fast the machine is that
//! minute. Under [`determine`] every role-2 budget asks [`budget`] or [`stage_end`], which
//! give the time to the role-1 deadline instead: each stage then ends on its own work cap,
//! or at the caller's limit, and two runs that the limit does not stop do the same work.

use crate::parallel::{self, OneThread};
use crate::tally::{self, Tallied, Tally};
use std::cell::{Cell, RefCell};
use std::ops::{Add, AddAssign, Sub};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

thread_local! {
    /// Nanoseconds for which this solve was held, shared by its threads.
    static HELD: RefCell<Option<Arc<AtomicU64>>> = const { RefCell::new(None) };
    /// [`hasten`]: since when, and how many times faster than the wall, time runs here.
    static HASTE: Cell<Option<(std::time::Instant, f64)>> = const { Cell::new(None) };
    /// [`determine`]: the caller's time, or `None` where the search is not deterministic.
    static ROLE1: Cell<Option<Role1>> = const { Cell::new(None) };
}

fn held() -> Duration {
    HELD.with_borrow(|h| match h {
        Some(h) => Duration::from_nanos(h.load(Ordering::Relaxed)),
        None => Duration::ZERO,
    })
}

/// A moment in the solver's time: [`std::time::Instant`] without what a debugger held.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Instant(std::time::Instant);

impl Instant {
    /// This moment.
    pub fn now() -> Self {
        let mut now = std::time::Instant::now();
        if let Some((since, times)) = HASTE.get() {
            let gone = now.saturating_duration_since(since).mul_f64(times);
            now = since.checked_add(gone).unwrap_or(now);
        }
        Instant(now.checked_sub(held()).unwrap_or(now))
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
pub struct Holdable(Option<Arc<AtomicU64>>);

/// Let this thread, and those it starts, [`hold`] the solver's time.
pub fn holdable() -> Holdable {
    Holdable(HELD.replace(Some(Arc::new(AtomicU64::new(0)))))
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
            h.fetch_add(took, Ordering::Relaxed);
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

/// The flag this thread watches, its [`Holdable`] time, whether it is [`stopped`], how fast
/// its time runs ([`hasten`]), whether the search is deterministic ([`determine`]), who counts
/// its work ([`crate::tally`]) and whether that stays on one thread
/// ([`crate::parallel::one_thread`]), for a thread it starts.
#[derive(Clone, Debug)]
pub struct Watched {
    flag: Option<Arc<AtomicBool>>,
    held: Option<Arc<AtomicU64>>,
    stop: Option<Arc<AtomicBool>>,
    haste: Option<(std::time::Instant, f64)>,
    role1: Option<Role1>,
    tally: Option<Arc<Tally>>,
    one_thread: bool,
}

/// What a thread started here has to [`Watched::watch`].
pub fn watched() -> Watched {
    Watched {
        flag: FLAG.with_borrow(Clone::clone),
        held: HELD.with_borrow(Clone::clone),
        stop: STOP.with_borrow(Clone::clone),
        haste: HASTE.get(),
        role1: ROLE1.get(),
        tally: tally::here(),
        one_thread: parallel::is_one_thread(),
    }
}

/// Ends what [`Watched::watch`] began: the time of the thread as it was before.
#[must_use = "the time is shared only while this lives"]
pub struct Timed(
    #[allow(dead_code)] Holdable,
    #[allow(dead_code)] Hastened,
    #[allow(dead_code)] Determined,
    #[allow(dead_code)] Tallied,
    #[allow(dead_code)] OneThread,
);

impl Watched {
    /// [`watch`] the same flag on this thread, in the same time and with the same [`stop`].
    pub fn watch(self) -> (Watch, Timed, Stoppable) {
        let time = Timed(
            Holdable(HELD.replace(self.held)),
            Hastened(HASTE.replace(self.haste)),
            Determined(ROLE1.replace(self.role1)),
            tally::begin(self.tally),
            parallel::one_thread(self.one_thread),
        );
        (watch(self.flag), time, Stoppable(STOP.replace(self.stop)))
    }
}

/// Ends what [`hasten`] began.
#[must_use = "time runs faster only while this lives"]
pub struct Hastened(Option<(std::time::Instant, f64)>);

impl Drop for Hastened {
    fn drop(&mut self) {
        HASTE.set(self.0.take());
    }
}

/// Make the solver's time on this thread, and on those it starts, run `times` as fast as the
/// wall from now on: a machine that slow, for a test of what depends on the clock. A deadline
/// comes as much sooner. With 0 it stands still, and no pause of the machine changes a search.
/// A hook for tests, not an option of a search.
#[doc(hidden)]
pub fn hasten(times: f64) -> Hastened {
    assert!(times.is_finite() && times >= 0.0, "time runs forward");
    Hastened(HASTE.replace(Some((std::time::Instant::now(), times))))
}

/// The caller's own time of a deterministic search (role 1).
#[derive(Clone, Copy, Debug)]
struct Role1 {
    /// When it ends, `None` for never.
    deadline: Option<Instant>,
    /// How long it is.
    limit: Option<Duration>,
}

/// Ends what [`determine`] began.
#[must_use = "the search is deterministic only while this lives"]
pub struct Determined(Option<Role1>);

impl Drop for Determined {
    fn drop(&mut self) {
        ROLE1.set(self.0.take());
    }
}

/// Make the search on this thread, and on those it starts, deterministic when `on`, with
/// `limit` the caller's own time (role 1), from now: [`budget`] and [`stage_end`] then give
/// the time to its end. A search that is deterministic already stays so, with the time it
/// had: what a nested solve is given may be a share of it, and that share is role 2.
pub fn determine(on: bool, limit: Option<Duration>) -> Determined {
    let was = ROLE1.get();
    let deadline = limit.and_then(|t| Instant::now().checked_add(t));
    Determined(match was {
        Some(_) => ROLE1.replace(was),
        None if on => ROLE1.replace(Some(Role1 { deadline, limit })),
        None => ROLE1.replace(None),
    })
}

/// The caller's time limit of a deterministic search, `None` without one or where the search
/// is not deterministic.
pub fn limit() -> Option<Duration> {
    ROLE1.get().and_then(|r| r.limit)
}

/// Whether the search here is deterministic ([`determine`]).
pub fn is_deterministic() -> bool {
    ROLE1.get().is_some()
}

/// The longest time a deterministic search without a deadline gives a stage: about 34 years,
/// which no clock it is added to runs past.
pub const UNLIMITED: Duration = Duration::from_secs(1 << 30);

/// A role-2 budget of `time`: that time, or under [`determine`] the time left to the
/// caller's deadline ([`UNLIMITED`] without one). The stage then ends on its own work cap.
pub fn budget(time: Duration) -> Duration {
    match ROLE1.get() {
        None => time,
        Some(r) => match r.deadline {
            None => UNLIMITED,
            Some(d) => d.saturating_duration_since(Instant::now()),
        },
    }
}

/// A role-2 end of a stage: `end`, or under [`determine`] the caller's deadline, and without
/// one a time no search reaches ([`UNLIMITED`] from now).
pub fn stage_end(end: Instant) -> Instant {
    match ROLE1.get() {
        None => end,
        Some(r) => r.deadline.unwrap_or_else(|| Instant::now() + UNLIMITED),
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

    /// #2610: a deterministic search keeps the caller's time through nested solves, and its
    /// role-2 budgets are the time to that deadline.
    #[test]
    fn determine_nests_and_restores() {
        let hour = Duration::from_secs(3600);
        assert!(!is_deterministic() && limit().is_none());
        assert_eq!(budget(Duration::from_secs(2)), Duration::from_secs(2));
        let end = Instant::now() + Duration::from_secs(7);
        assert_eq!(stage_end(end), end);
        {
            let _off = determine(false, Some(hour));
            assert!(!is_deterministic(), "off is off");
        }
        {
            let _outer = determine(true, Some(hour));
            assert!(is_deterministic() && limit() == Some(hour));
            let left = budget(Duration::from_secs(2));
            assert!(left > hour - Duration::from_secs(60) && left <= hour);
            assert!(stage_end(end) > end + Duration::from_secs(3000));
            {
                // A nested solve given a share of the time does not shorten the caller's.
                let _inner = determine(true, Some(Duration::from_secs(1)));
                assert_eq!(limit(), Some(hour));
                let _off = determine(false, None);
                assert_eq!(limit(), Some(hour));
            }
            assert_eq!(limit(), Some(hour));
        }
        assert!(!is_deterministic());
        {
            let _none = determine(true, None);
            assert!(is_deterministic() && limit().is_none());
            assert_eq!(budget(Duration::from_secs(2)), UNLIMITED);
            let far = stage_end(end);
            assert!(far.duration_since(end) > UNLIMITED - Duration::from_secs(60));
        }
        assert!(!is_deterministic());
        assert_eq!(budget(Duration::from_secs(2)), Duration::from_secs(2));
    }

    #[test]
    fn time_can_stand_still() {
        let nap = Duration::from_millis(5);
        {
            let _still = hasten(0.0);
            let begun = Instant::now();
            std::thread::sleep(nap);
            assert_eq!(Instant::now(), begun);
        }
        let begun = Instant::now();
        std::thread::sleep(nap);
        assert!(begun.elapsed() >= nap);
    }

    /// #2610: [`hasten`] makes the solver's time run faster, here and on a thread started
    /// here, which also searches deterministically when this one does.
    #[test]
    fn hasten_and_determine_reach_a_thread() {
        let nap = Duration::from_millis(30);
        let (start, wall) = (Instant::now(), std::time::Instant::now());
        let fast = hasten(50.0);
        std::thread::sleep(nap);
        assert!(start.elapsed() >= nap * 40, "{:?}", start.elapsed());
        let _det = determine(true, Some(Duration::from_secs(10)));
        let same = watched();
        let there = std::thread::spawn(move || {
            let _same = same.watch();
            let since = Instant::now();
            std::thread::sleep(nap);
            (since.elapsed(), is_deterministic(), limit())
        });
        let (gone, det, lim) = there.join().unwrap();
        assert!(gone >= nap * 40, "{gone:?}");
        assert!(det && lim == Some(Duration::from_secs(10)));
        // A thread not given this one's time has its own.
        let other = std::thread::spawn(is_deterministic).join().unwrap();
        assert!(!other);
        drop(fast);
        let (since, wall2) = (Instant::now(), std::time::Instant::now());
        std::thread::sleep(nap);
        assert!(since.elapsed() < wall2.elapsed() + nap, "back to the wall");
        assert!(wall.elapsed() >= nap * 2);
    }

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
