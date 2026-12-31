//! Polynomials over 0/1 variables that nearly all meet, solved exactly by fixing one variable
//! after the other (#2610).
//!
//! [`crate::boolean`] eliminates variables, which takes 2 to the power of the variables that one
//! meets when it goes. In a dense polynomial that is all of them. Here the variables are -1 and
//! 1 instead of 0 and 1, and a node of the search keeps the polynomial in the variables that are
//! still free. It is worth at least its constant less the sum of the absolute values of its
//! other coefficients. Fixing a variable merges monomials whose coefficients then cancel, so
//! that bound rises on its own, and a node costs a few additions per monomial that is left.
//!
//! Flipping the signs of some variables may leave every monomial as it is. All such sets are
//! the kernel of a matrix over GF(2), and each one of a basis lets a variable be fixed.
//!
//! What the search takes is estimated before the start by random dives (Knuth 1975), and it is
//! not begun where the time would not do. All numbers are whole, so the answer has no
//! tolerance.

use crate::boolean::Terms;
use discopt_core::clock::{self, Instant};
use discopt_core::parallel::threads_available;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::Mutex;

/// A set of variables is a word.
const MAX_VARS: usize = 64;
/// Most variables in a monomial, which has 2 to the power of them in signs.
const MAX_DEGREE: usize = 12;
/// Most monomials, with those that fixing the first of their variables leaves.
const MAX_ITEMS: usize = 1 << 18;
/// The search is shared out by the values of so many variables.
const PART: usize = 12;
/// Coefficients read per second by one thread, to see before the start that the time is
/// enough: about half of what was measured.
const ITEMS_PER_SECOND: f64 = 2e9;
/// What it may take where the caller sets no limit, in seconds.
const LONGEST: f64 = 3600.0;
/// Random dives for the estimate.
const DIVES: usize = 400;
/// Coefficients read in the search for a good point before the start.
const POINT_WORK: u64 = 100_000_000;

pub(crate) struct Found {
    pub choice: HashMap<usize, bool>,
    pub nodes: u64,
}

/// An optimal 0/1 value of each variable, or `None` when it would take too much, or longer
/// than the seconds of `other`, which another method needs.
pub(crate) fn least(
    terms: &Terms,
    deadline: Option<Instant>,
    threads: usize,
    other: Option<f64>,
) -> Option<Found> {
    let spins = Spins::of(terms)?;
    let (value, at) = spins.good_point(deadline)?;
    // As in the elimination: under `determine` the caller's whole limit counts.
    let left = match clock::is_deterministic() {
        true => clock::limit().map(|t| t.as_secs_f64()),
        false => deadline.map(|d| d.saturating_duration_since(Instant::now()).as_secs_f64()),
    };
    let threads = match threads > 1 && threads_available() {
        true => threads,
        false => 1,
    };
    let seconds = spins.estimate(value) / (ITEMS_PER_SECOND * threads as f64);
    let most = left.map_or(LONGEST, |t| 0.5 * t);
    if seconds > other.map_or(most, |t| most.min(t)) {
        return None;
    }
    let (value, at, nodes) = spins.search(value, at, threads, deadline)?;
    assert_eq!(value, spins.value(at), "an optimum without its point");
    let one = |(k, &v): (usize, &usize)| (v, at >> k & 1 == 1);
    Some(Found {
        choice: spins.vars.iter().enumerate().map(one).collect(),
        nodes,
    })
}

/// The polynomial in signs, without its constant and divided by what all coefficients share.
/// A set of variables has a bit for the place of each in the order.
struct Spins {
    /// The variable at each place.
    vars: Vec<usize>,
    /// Places where the variable may be 1, because a flip leaves the polynomial as it is.
    fixed: Vec<bool>,
    monomials: Vec<(u64, i32)>,
    /// The coefficients by set: the monomials and what they become as their first variables
    /// are fixed, sorted by the first place, with the constant at the end.
    coefficients: Vec<i32>,
    /// Where the sets begin whose first place is this one or later.
    start: Vec<usize>,
    /// Each set without its first place.
    rest: Vec<u32>,
}

impl Spins {
    fn of(terms: &Terms) -> Option<Spins> {
        let mut vars: Vec<usize> = terms.keys().flatten().copied().collect();
        vars.sort_unstable();
        vars.dedup();
        let degree = terms.keys().map(Vec::len).max()?;
        if vars.len() > MAX_VARS || !(1..=MAX_DEGREE).contains(&degree) {
            return None;
        }
        let place: HashMap<usize, usize> = vars.iter().enumerate().map(|(k, &v)| (v, k)).collect();
        // With x = (1 + s) / 2 a product of k variables is 2^-k times the sum over its subsets.
        let mut signs: BTreeMap<u64, i64> = BTreeMap::new();
        for (of, &c) in terms {
            let whole = of.iter().fold(0u64, |set, v| set | 1 << place[v]);
            let c = c.checked_mul(1 << (degree - of.len()))?;
            let mut part = whole;
            while part != 0 {
                let sum = signs.entry(part).or_default();
                *sum = sum.checked_add(c)?;
                part = (part - 1) & whole;
            }
            if signs.len() > MAX_ITEMS {
                return None;
            }
        }
        signs.retain(|_, c| *c != 0);
        let shared = signs.values().fold(0i64, |mut a, &c| {
            let mut b = c;
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a.abs()
        });
        if shared == 0 {
            return None; // a constant
        }
        let mut sum = 0i32;
        let mut given = Vec::with_capacity(signs.len());
        for (set, c) in signs {
            let c = i32::try_from(c / shared).ok()?;
            sum = sum.checked_add(c.checked_abs()?)?;
            given.push((set, c));
        }
        let order = order(&given, vars.len());
        let mut to = [0; MAX_VARS];
        order.iter().enumerate().for_each(|(k, &v)| to[v] = k);
        let monomials: Vec<(u64, i32)> = (given.iter())
            .map(|&(set, c)| (places(set).fold(0, |s, v| s | 1 << to[v]), c))
            .collect();
        let mut all: BTreeMap<(u32, u64), i32> = BTreeMap::new();
        for &(set, c) in &monomials {
            all.insert((set.trailing_zeros(), set), c);
        }
        for &(set, _) in &monomials {
            let mut set = set;
            while set != 0 {
                set &= set - 1;
                all.entry((set.trailing_zeros(), set)).or_default();
            }
        }
        if all.len() > MAX_ITEMS {
            return None;
        }
        let at: HashMap<u64, u32> = all.keys().zip(0u32..).map(|(k, i)| (k.1, i)).collect();
        let sets: Vec<u64> = all.keys().map(|k| k.1).collect();
        let n = vars.len();
        Some(Spins {
            vars: order.iter().map(|&v| vars[v]).collect(),
            fixed: free_signs(&monomials, n),
            start: (0..=n)
                .map(|j| sets.partition_point(|s| *s != 0 && (s.trailing_zeros() as usize) < j))
                .collect(),
            rest: sets
                .iter()
                .filter(|s| **s != 0)
                .map(|s| at[&(s & (s - 1))])
                .collect(),
            coefficients: all.into_values().collect(),
            monomials,
        })
    }

    /// The value where the variables at the places in `ones` are 1 and the others -1.
    fn value(&self, ones: u64) -> i32 {
        let signed = |&(set, c): &(u64, i32)| match (set & !ones).count_ones() % 2 {
            0 => c,
            _ => -c,
        };
        self.monomials.iter().map(signed).sum()
    }

    /// `to`: the polynomial `from` with the variable at `place` fixed. Its bound.
    fn fix(&self, from: &[i32], to: &mut [i32], place: usize, one: bool) -> i32 {
        let (own, next) = (self.start[place], self.start[place + 1]);
        to[next..].copy_from_slice(&from[next..]);
        for (&k, &c) in self.rest[own..next].iter().zip(&from[own..next]) {
            to[k as usize] += if one { c } else { -c };
        }
        let last = to.len() - 1;
        to[last] - to[next..last].iter().map(|c| c.abs()).sum::<i32>()
    }

    /// Arrays for the polynomial at each depth, the first one filled.
    fn levels(&self) -> Vec<Vec<i32>> {
        vec![self.coefficients.clone(); self.vars.len() + 1]
    }

    /// The best point of a tabu search with several starts, which is what the bounds are
    /// compared with from the beginning.
    fn good_point(&self, deadline: Option<Instant>) -> Option<(i32, u64)> {
        let n = self.vars.len();
        let mut with = vec![Vec::new(); n];
        for (k, m) in self.monomials.iter().enumerate() {
            places(m.0).for_each(|v| with[v].push(k as u32));
        }
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let mut best = (i32::MAX, 0);
        let mut work = 0;
        // Not much more than a search of a small polynomial would read.
        let most = POINT_WORK.min((self.coefficients.len() as u64) << (n / 2));
        while work < most {
            if clock::over(deadline) {
                return None;
            }
            let mut ones = random.next() & (u64::MAX >> (MAX_VARS - n));
            let mut value = self.value(ones);
            let mut now: Vec<i32> = (self.monomials.iter())
                .map(|&(set, c)| {
                    if (set & !ones).count_ones().is_multiple_of(2) {
                        c
                    } else {
                        -c
                    }
                })
                .collect();
            // What the monomials with each variable are worth together: a flip takes it twice.
            let mut own: Vec<i64> = (with.iter())
                .map(|of| of.iter().map(|&k| i64::from(now[k as usize])).sum())
                .collect();
            best = best.min((value, ones));
            let mut until = vec![0; n];
            let mut since = 0;
            for step in 1.. {
                let better = |v: usize| i64::from(value) - 2 * own[v] < i64::from(best.0);
                let open = (0..n).filter(|&v| until[v] < step || better(v));
                let Some(v) = open.max_by_key(|&v| own[v]) else {
                    break;
                };
                value = (i64::from(value) - 2 * own[v]) as i32;
                ones ^= 1 << v;
                for &k in &with[v] {
                    let k = k as usize;
                    now[k] = -now[k];
                    places(self.monomials[k].0).for_each(|w| own[w] += 2 * i64::from(now[k]));
                }
                work += (4 * with[v].len() + n) as u64;
                until[v] = step + 3 + (random.next() % 8) as usize;
                since += 1;
                if value < best.0 {
                    best = (value, ones);
                    since = 0;
                }
                if since > 20 * n {
                    break;
                }
            }
        }
        Some(best)
    }

    /// How many coefficients a search below `value` reads, by the mean of random dives.
    fn estimate(&self, value: i32) -> f64 {
        let mut levels = self.levels();
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        let mut sum = 0.0;
        for _ in 0..DIVES {
            let mut like = 1.0;
            for place in 0..self.vars.len() {
                let (above, below) = levels.split_at_mut(place + 1);
                let (from, to) = (&above[place], &mut below[0]);
                let first = random.next() & 1 == 1 || self.fixed[place];
                let mut into = None;
                let mut open = 0.0;
                for one in [!first, first] {
                    if self.fixed[place] && !one {
                        continue;
                    }
                    sum += like * (from.len() - self.start[place]) as f64;
                    if self.fix(from, to, place, one) < value {
                        open += 1.0;
                        into = Some(one);
                    }
                }
                let Some(one) = into else {
                    break;
                };
                if one != first {
                    self.fix(from, to, place, one);
                }
                like *= open;
            }
        }
        sum / DIVES as f64
    }

    /// The least value if it is below `value`, else `value`, with a point and the nodes.
    fn search(
        &self,
        value: i32,
        at: u64,
        threads: usize,
        deadline: Option<Instant>,
    ) -> Option<(i32, u64, u64)> {
        let depth = PART.min(self.vars.len());
        let shared = Shared {
            best: AtomicI32::new(value),
            point: Mutex::new((value, at)),
            late: AtomicBool::new(false),
            deadline,
        };
        let next = AtomicUsize::new(0);
        let work = || {
            let mut levels = self.levels();
            let mut nodes = 0;
            loop {
                let part = next.fetch_add(1, Ordering::Relaxed);
                if part >> depth != 0 || shared.late.load(Ordering::Relaxed) {
                    return nodes;
                }
                let ones = part as u64;
                if (0..depth).any(|j| self.fixed[j] && ones >> j & 1 == 0) {
                    continue;
                }
                let mut bound = i32::MIN;
                for j in 0..depth {
                    let (above, below) = levels.split_at_mut(j + 1);
                    bound = self.fix(&above[j], &mut below[0], j, ones >> j & 1 == 1);
                }
                if bound < shared.best.load(Ordering::Relaxed) {
                    self.below(&mut levels[depth..], depth, ones, &shared, &mut nodes);
                }
            }
        };
        let nodes = match threads {
            1 => work(),
            _ => std::thread::scope(|scope| {
                let started: Vec<_> = (0..threads)
                    .map(|_| {
                        let watched = clock::watched();
                        scope.spawn(|| {
                            let _watch = watched.watch();
                            work()
                        })
                    })
                    .collect();
                (started.into_iter())
                    .map(|t| t.join().expect("no thread panics"))
                    .sum()
            }),
        };
        let (best, at) = *shared.point.lock().expect("no thread panics");
        (!shared.late.into_inner()).then_some((best, at, nodes))
    }

    fn below(
        &self,
        levels: &mut [Vec<i32>],
        place: usize,
        ones: u64,
        of: &Shared,
        nodes: &mut u64,
    ) {
        *nodes += 1;
        if nodes.is_multiple_of(1 << 16) && clock::over(of.deadline) {
            of.late.store(true, Ordering::Relaxed);
        }
        let (above, below) = levels.split_at_mut(1);
        if below.is_empty() {
            let value = *above[0].last().expect("the constant");
            let mut point = of.point.lock().expect("no thread panics");
            if value < point.0 {
                *point = (value, ones);
                of.best.store(value, Ordering::Relaxed);
            }
            return;
        }
        for one in [true, false] {
            if (self.fixed[place] && !one) || of.late.load(Ordering::Relaxed) {
                continue;
            }
            let bound = self.fix(&above[0], &mut below[0], place, one);
            if bound < of.best.load(Ordering::Relaxed) {
                self.below(below, place + 1, ones | u64::from(one) << place, of, nodes);
            }
        }
    }
}

/// What the threads of a search have in common.
struct Shared {
    best: AtomicI32,
    point: Mutex<(i32, u64)>,
    late: AtomicBool,
    deadline: Option<Instant>,
}

fn places(mut set: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let v = (set != 0).then(|| set.trailing_zeros() as usize);
        set &= set.wrapping_sub(1);
        v
    })
}

/// The variables in the order they are fixed: always one with much weight in the monomials
/// that the ones before it have a part in, so that these shrink and cancel.
fn order(monomials: &[(u64, i32)], n: usize) -> Vec<usize> {
    let mut whole = vec![0.0; n];
    for &(set, c) in monomials {
        places(set).for_each(|v| whole[v] += f64::from(c.abs()));
    }
    let mut out: Vec<usize> = Vec::with_capacity(n);
    let mut taken = 0u64;
    while out.len() < n {
        let mut near = vec![0.0; n];
        for &(set, c) in monomials.iter().filter(|m| m.0 & taken != 0) {
            let free = set & !taken;
            let weight = f64::from(c.abs()) * 0.25f64.powi(free.count_ones() as i32);
            places(free).for_each(|v| near[v] += weight);
        }
        let key = |v: usize| (near[v], whole[v]);
        let v = (0..n)
            .filter(|&v| taken >> v & 1 == 0)
            .reduce(|a, b| if key(b) > key(a) { b } else { a })
            .expect("one is left");
        taken |= 1 << v;
        out.push(v);
    }
    out
}

/// The places whose variable may be taken as 1. A set of variables whose flip changes no
/// monomial meets each in an even number of them; for each set of a basis of these, one
/// variable that no other set of the basis has.
fn free_signs(monomials: &[(u64, i32)], n: usize) -> Vec<bool> {
    // The monomials as rows over GF(2), reduced: `rows[k]` has its last place in no other.
    let mut rows: Vec<u64> = Vec::new();
    let last = |row: u64| 63 - row.leading_zeros();
    for &(set, _) in monomials {
        let mut row = set;
        for &r in &rows {
            if row >> last(r) & 1 == 1 {
                row ^= r;
            }
        }
        if row != 0 {
            for r in rows.iter_mut().filter(|r| **r >> last(row) & 1 == 1) {
                *r ^= row;
            }
            rows.push(row);
        }
    }
    let bound = rows.iter().fold(0u64, |s, &r| s | 1 << last(r));
    // A set of the kernel for each place that ends no row, reduced so that each has its first
    // place alone.
    let mut kernel: Vec<u64> = (0..n)
        .filter(|&j| bound >> j & 1 == 0)
        .map(|j| {
            let with = rows.iter().filter(|r| **r >> j & 1 == 1);
            with.fold(1 << j, |s, &r| s | 1 << last(r))
        })
        .collect();
    let mut fixed = vec![false; n];
    for (j, fixed) in fixed.iter_mut().enumerate() {
        if let Some(k) = kernel.iter().position(|s| s >> j & 1 == 1) {
            let set = kernel.swap_remove(k);
            for other in kernel.iter_mut().filter(|s| **s >> j & 1 == 1) {
                *other ^= set;
            }
            *fixed = true;
        }
    }
    fixed
}

/// Marsaglia's xorshift, so that a run can be repeated.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A polynomial with small coefficients in monomials of the given degrees.
    fn polynomial(n: usize, count: usize, degrees: &[usize], seed: u64) -> Terms {
        let mut random = Random(seed);
        let mut terms = Terms::new();
        for k in 0..count {
            let mut of = std::collections::BTreeSet::new();
            while of.len() < degrees[k % degrees.len()] {
                of.insert((random.next() >> 20) as usize % n);
            }
            let c = (random.next() >> 20) as i64 % 21 - 10;
            *terms.entry(of.into_iter().collect()).or_default() += c;
        }
        terms
    }

    fn at(terms: &Terms, one: &dyn Fn(usize) -> bool) -> i64 {
        let whole = terms.iter().filter(|(of, _)| of.iter().all(|&v| one(v)));
        whole.map(|(_, c)| c).sum()
    }

    /// `s_1 s_2 ..` in 0/1 variables, for each monomial of `signs`.
    fn of_signs(signs: &Terms) -> Terms {
        let mut out = Terms::new();
        for (of, &c) in signs {
            for part in 0..1usize << of.len() {
                let some: Vec<usize> = (0..of.len()).filter(|k| part >> k & 1 == 1).collect();
                let sign = if (of.len() - some.len()) % 2 == 0 {
                    1
                } else {
                    -1
                };
                let set = some.iter().map(|&k| of[k]).collect();
                *out.entry(set).or_default() += sign * (c << some.len());
            }
        }
        out
    }

    #[test]
    fn agrees_with_every_point() {
        let mut flips = 0;
        for seed in 1..40u64 {
            let n = 6 + seed as usize % 9;
            let given = polynomial(n, 12 * n, &[1, 2, 3, 4], seed * 977);
            // Of even degree, so that a flip of all variables changes nothing.
            let even = of_signs(&polynomial(n, 6 * n, &[2, 4], seed * 1013));
            for terms in [given, even] {
                let least_of_all = (0..1usize << n)
                    .map(|p| at(&terms, &|v| p >> v & 1 == 1))
                    .min();
                for threads in [1, 3] {
                    let found = least(&terms, None, threads, None).expect("small");
                    let value = at(&terms, &|v| found.choice.get(&v) == Some(&true));
                    assert_eq!(Some(value), least_of_all, "seed {seed}");
                }
                flips += Spins::of(&terms)
                    .unwrap()
                    .fixed
                    .iter()
                    .filter(|f| **f)
                    .count();
            }
        }
        assert!(flips >= 39, "no polynomial with a flip was tried");
    }

    #[test]
    fn the_search_needs_no_good_point() {
        let terms = polynomial(16, 300, &[2, 3, 4], 5);
        let spins = Spins::of(&terms).unwrap();
        let (value, _, few) = spins.search(i32::MAX, 0, 1, None).unwrap();
        let (good, point) = spins.good_point(None).unwrap();
        let (same, kept, fewer) = spins.search(good, point, 1, None).unwrap();
        assert_eq!((value, kept), (same, point), "the point was the best one");
        assert!(fewer <= few);
        // And one that nothing is below is kept.
        assert_eq!(spins.search(value - 1, 7, 1, None).unwrap().0, value - 1);
    }

    #[test]
    fn flips_are_found_where_they_are() {
        // Two parts, and one variable that is in odd monomials only with itself twice.
        let sets = [vec![0, 1], vec![1, 2], vec![0, 2], vec![3, 4], vec![5]];
        let monomials: Vec<(u64, i32)> = (sets.iter())
            .map(|of| (of.iter().fold(0, |s, v| s | 1 << v), 1))
            .collect();
        let fixed = free_signs(&monomials, 6);
        assert_eq!(fixed, [true, false, false, true, false, false]);
        assert_eq!(free_signs(&[(0b111, 2), (0b1, 1)], 3), [false, true, false]);
    }

    #[test]
    fn what_it_takes_is_known_before() {
        let terms = of_signs(&polynomial(26, 1500, &[4], 11));
        let spins = Spins::of(&terms).unwrap();
        let (value, point) = spins.good_point(None).unwrap();
        let (_, _, nodes) = spins.search(value, point, 1, None).unwrap();
        // The estimate counts coefficients; a node reads at most all of them.
        let per_node = spins.estimate(value) / nodes as f64;
        assert!(
            per_node > 1.0 && per_node < 4.0 * spins.coefficients.len() as f64,
            "{per_node}"
        );
        // A dense polynomial that would take years is left alone at once.
        let large = of_signs(&polynomial(64, 20_000, &[4], 3));
        assert!(least(&large, None, 1, None).is_none());
    }

    #[test]
    fn a_deadline_ends_it() {
        let terms = of_signs(&polynomial(40, 6000, &[4], 23));
        let spins = Spins::of(&terms).unwrap();
        let soon = Instant::now().checked_add(std::time::Duration::from_millis(50));
        assert!(spins.search(i32::MAX, 0, 2, soon).is_none());
    }
}
