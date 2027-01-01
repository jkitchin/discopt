//! A good point of a polynomial over 0/1 variables without constraints.
//!
//! One variable is flipped at a time, the one that helps most or hurts least, and it then
//! stays for some steps (tabu search). What a flip changes is kept for every variable, so a
//! step reads the variables once and the monomials of the one that is flipped. The best points
//! make new ones to start from: where two agree the value stays, and elsewhere it is drawn
//! (Lü, Glover and Hao 2010).
//!
//! It proves nothing. [`crate::spins`] searches below its point, and where no exact method
//! has the time, the general search starts from it.

use crate::boolean::Terms;
use crate::thin::{Plan, Planner};
use discopt_core::clock::{self, Instant};
use std::collections::HashMap;

/// Sets of variables that are improved together, one after the other.
const PLANS: usize = 16;
/// What it takes to make one, in reads of the polynomial.
const PLAN_WORK: u64 = 100;
/// Points kept to make new ones of.
const POOL: usize = 10;
/// A search ends after so many steps per variable without a better point.
const PATIENCE: usize = 20;
/// Steps between two looks at the clock.
const LOOK: usize = 256;

/// Pseudo-random numbers (xorshift64).
pub(crate) struct Random(pub u64);

impl Random {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// One of `0..n`.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        ((u128::from(self.next()) * n as u128) >> 64) as usize
    }
}

/// The polynomial without its constant, with the variables numbered from 0 on.
pub(crate) struct Flips {
    vars: Vec<usize>,
    coefficients: Vec<i64>,
    /// The variables of each monomial, and the monomials of each variable.
    of: Lists,
    with: Lists,
}

/// Lists one after the other, and where each begins.
struct Lists {
    begin: Vec<usize>,
    all: Vec<u32>,
}

impl Lists {
    fn at(&self, k: usize) -> &[u32] {
        &self.all[self.begin[k]..self.begin[k + 1]]
    }
}

/// A point with what follows from it.
struct State {
    on: Vec<bool>,
    value: i64,
    /// Variables of each monomial that are 0.
    off: Vec<u32>,
    /// What a flip of each variable adds to the value.
    change: Vec<i64>,
}

/// What a search may take, and what it has taken.
struct Work {
    done: u64,
    most: u64,
    deadline: Option<Instant>,
}

impl Work {
    fn over(&self) -> bool {
        self.done >= self.most || clock::over(self.deadline)
    }
}

impl Flips {
    pub(crate) fn of(terms: &Terms) -> Flips {
        let mut vars: Vec<usize> = terms.keys().flatten().copied().collect();
        vars.sort_unstable();
        vars.dedup();
        let place: HashMap<usize, u32> = (0..).zip(&vars).map(|(k, &v)| (v, k)).collect();
        let mut of = Lists {
            begin: vec![0],
            all: Vec::new(),
        };
        let mut coefficients = Vec::new();
        let mut count = vec![0; vars.len() + 1];
        for (monomial, &c) in terms.iter().filter(|(m, &c)| !m.is_empty() && c != 0) {
            for v in monomial {
                of.all.push(place[v]);
                count[place[v] as usize + 1] += 1;
            }
            of.begin.push(of.all.len());
            coefficients.push(c);
        }
        for k in 0..vars.len() {
            count[k + 1] += count[k];
        }
        let mut with = Lists {
            all: vec![0; of.all.len()],
            begin: count.clone(),
        };
        for k in 0..coefficients.len() {
            for &v in of.at(k) {
                with.all[count[v as usize]] = k as u32;
                count[v as usize] += 1;
            }
        }
        Flips {
            vars,
            coefficients,
            of,
            with,
        }
    }

    /// The variables of each monomial, numbered from 0 on.
    pub(crate) fn monomials(&self) -> impl Iterator<Item = &[u32]> {
        (0..self.coefficients.len()).map(|k| self.of.at(k))
    }

    pub(crate) fn coefficients(&self) -> &[i64] {
        &self.coefficients
    }

    /// How many variables there are.
    pub(crate) fn count(&self) -> usize {
        self.vars.len()
    }

    pub(crate) fn value(&self, on: &[bool]) -> i64 {
        let whole = |m: &[u32]| m.iter().all(|&v| on[v as usize]);
        let there = self.monomials().zip(&self.coefficients);
        there.filter(|(m, _)| whole(m)).map(|(_, c)| c).sum()
    }

    /// Numbers that the polynomial has: the monomials with their variables.
    pub(crate) fn size(&self) -> usize {
        self.of.all.len()
    }

    /// The best point found: its value and the variables that are 1. It ends by itself once
    /// it has looked much longer than the best point took.
    pub(crate) fn good_point(&self, most: u64, deadline: Option<Instant>) -> (i64, Vec<usize>) {
        let n = self.vars.len();
        if n == 0 {
            return (0, Vec::new()); // no work is ever done on it, and that is what ends a search
        }
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let mut work = Work {
            done: 0,
            most,
            deadline,
        };
        let mut plans = self.plans(&mut random);
        // Best first.
        let mut pool: Vec<(i64, Vec<bool>)> = Vec::new();
        let (mut idle, mut renewed, mut found) = (0, 0, 0);
        loop {
            let on = match pool.len() == POOL {
                false => (0..n).map(|_| random.next() >> 63 == 1).collect(),
                true => self.mixed(&pool, &mut random),
            };
            let point = match &mut plans {
                None => self.improved(on, &mut random, &mut work),
                Some(plans) => self.replanned(on, plans, &mut random, &mut work),
            };
            if pool.first().is_none_or(|b| point.0 < b.0) {
                found = work.done;
            }
            // Where the last ones brought nothing, the pool is one valley: only its best stays.
            let is_new = !pool.contains(&point)
                && (pool.len() < POOL || pool.last().is_some_and(|w| point.0 < w.0));
            if is_new {
                let at = pool.partition_point(|p| p.0 <= point.0);
                pool.insert(at, point);
                pool.truncate(POOL);
                idle = 0;
            } else {
                idle += 1;
                if idle == POOL {
                    pool.truncate(1);
                    (idle, renewed) = (0, renewed + 1);
                }
            }
            if work.over() || renewed >= 3 && work.done > 8 * found {
                break;
            }
        }
        let (value, on) = pool.swap_remove(0);
        let ones = self.vars.iter().zip(on).filter(|(_, on)| *on);
        (value, ones.map(|(&v, _)| v).collect())
    }

    /// The first of the plans, or none where few variables would be free in one: single flips
    /// do better there.
    fn plans(&self, random: &mut Random) -> Option<(Planner<'_>, Vec<Plan>)> {
        let mut planner = Planner::new(self)?;
        let first = planner.plan(random);
        (3 * first.free() >= self.vars.len()).then(|| (planner, vec![first]))
    }

    /// The best point that the plans lead to from `on`.
    fn replanned(
        &self,
        mut on: Vec<bool>,
        (planner, plans): &mut (Planner<'_>, Vec<Plan>),
        random: &mut Random,
        work: &mut Work,
    ) -> (i64, Vec<bool>) {
        let mut tables = Vec::new();
        let mut value = self.value(&on);
        let (mut since, mut steps) = (0, 0);
        // Once in any case: the point given may be a random one.
        while steps == 0 || since < 2 * PLANS && !work.over() {
            if steps > 0 && plans.len() < PLANS {
                plans.push(planner.plan(random));
                work.done += PLAN_WORK * self.size() as u64;
            }
            let plan = match steps < plans.len() {
                true => &plans[plans.len() - 1],
                false => &plans[random.below(plans.len())],
            };
            plan.improve(self, &mut on, &mut tables, random);
            work.done += plan.work() + self.size() as u64;
            let next = self.value(&on);
            debug_assert!(next <= value);
            since = if next < value { 0 } else { since + 1 };
            value = next;
            steps += 1;
        }
        (value, on)
    }

    /// A point between two of the pool.
    fn mixed(&self, pool: &[(i64, Vec<bool>)], random: &mut Random) -> Vec<bool> {
        let n = self.vars.len();
        let one = random.below(pool.len());
        let other = (one + 1 + random.below(pool.len() - 1)) % pool.len();
        let (a, mut b) = (&pool[one].1, pool[other].1.clone());
        let apart = |b: &[bool]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        if 2 * apart(&b) > n {
            // Where a flip of everything changes nothing the two may be nearly the same.
            let turned: Vec<bool> = b.iter().map(|on| !on).collect();
            if self.state(turned.clone()).value == pool[other].0 {
                b = turned;
            }
        }
        let near = apart(&b) < 4;
        let mut on: Vec<bool> = (a.iter().zip(&b))
            .map(|(&a, &b)| if random.next() >> 63 == 1 { a } else { b })
            .collect();
        if near {
            for _ in 0..n.div_ceil(8) {
                on[random.below(n)] ^= true;
            }
        }
        on
    }

    fn state(&self, on: Vec<bool>) -> State {
        let mut s = State {
            value: 0,
            off: Vec::with_capacity(self.coefficients.len()),
            change: vec![0; on.len()],
            on,
        };
        for (k, &c) in self.coefficients.iter().enumerate() {
            let of = self.of.at(k);
            let mut off = of.iter().filter(|&&v| !s.on[v as usize]);
            let (first, more) = (off.next(), off.count());
            s.off.push(first.map_or(0, |_| 1 + more as u32));
            match first {
                None => {
                    s.value += c;
                    of.iter().for_each(|&v| s.change[v as usize] -= c);
                }
                Some(&v) if more == 0 => s.change[v as usize] += c,
                Some(_) => {}
            }
        }
        s
    }

    /// Flips `v`; returns how many numbers it read.
    fn flip(&self, s: &mut State, v: usize) -> usize {
        let was = s.on[v];
        s.on[v] = !was;
        s.value += s.change[v];
        s.change[v] = -s.change[v];
        let mut read = 0;
        for &k in self.with.at(v) {
            let (k, c) = (k as usize, self.coefficients[k as usize]);
            let of = self.of.at(k);
            read += of.len();
            // How many of the others are 0. The monomial counts for the flips of the others
            // while there is none, and for that of the only one.
            let others = s.off[k] - u32::from(!was);
            s.off[k] = others + u32::from(was);
            let c = if was { c } else { -c };
            if others == 0 {
                for &u in of {
                    if u as usize != v {
                        s.change[u as usize] += c;
                    }
                }
            } else if others == 1 {
                let only = of.iter().find(|&&u| u as usize != v && !s.on[u as usize]);
                s.change[*only.expect("one is 0") as usize] -= c;
            }
        }
        read
    }

    /// The best point of a search that starts at `on`.
    fn improved(&self, on: Vec<bool>, random: &mut Random, work: &mut Work) -> (i64, Vec<bool>) {
        let n = on.len();
        let mut s = self.state(on);
        work.done += self.size() as u64;
        // Down as far as single flips go, whichever comes first.
        let mut still = 0;
        for v in (0..n).cycle() {
            if still == n || v == 0 && work.over() {
                break;
            }
            still += 1;
            work.done += 1;
            if s.change[v] < 0 {
                work.done += self.flip(&mut s, v) as u64;
                still = 0;
            }
        }
        let mut best = (s.value, s.on.clone());
        let mut until = vec![0; n];
        let mut since = 0;
        for step in 1.. {
            if since > PATIENCE * n || step % LOOK == 0 && work.over() {
                break;
            }
            // A flip that leads below the best point is always allowed.
            let mut least = (i64::MAX, n);
            for (v, (&change, &until)) in s.change.iter().zip(&until).enumerate() {
                if change < least.0 && (until < step || s.value + change < best.0) {
                    least = (change, v);
                }
            }
            let (change, v) = least;
            if v == n {
                break; // a few variables, and none may move
            }
            if s.value < best.0 && change >= 0 {
                best = (s.value, s.on.clone());
                since = 0;
            }
            work.done += (n + self.flip(&mut s, v)) as u64;
            until[v] = step + (3 + n / 100 + random.below(8)).min(n / 2);
            since += 1;
        }
        if s.value < best.0 {
            best = (s.value, s.on);
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn polynomial(n: usize, count: usize, random: &mut Random) -> Terms {
        let mut terms = Terms::new();
        for _ in 0..count {
            let degree = random.below(5);
            let mut of: Vec<usize> = (0..degree).map(|_| 3 * random.below(n)).collect();
            of.sort_unstable();
            of.dedup();
            *terms.entry(of).or_default() += random.below(41) as i64 - 20;
        }
        terms
    }

    /// Without the constant.
    fn value(terms: &Terms, ones: &[usize]) -> i64 {
        (terms.iter())
            .filter(|(m, _)| !m.is_empty() && m.iter().all(|v| ones.contains(v)))
            .map(|(_, c)| c)
            .sum()
    }

    #[test]
    fn a_constant_has_one_point() {
        for terms in [Terms::new(), Terms::from([(Vec::new(), 7)])] {
            assert_eq!(Flips::of(&terms).good_point(1, None), (0, Vec::new()));
        }
    }

    #[test]
    fn a_flip_changes_what_it_says() {
        let mut random = Random(77);
        let mut checked = 0;
        for n in [1, 2, 5, 17] {
            let terms = polynomial(n, 12 * n, &mut random);
            let flips = Flips::of(&terms);
            let n = flips.vars.len();
            let mut s = flips.state((0..n).map(|k| k % 3 == 0).collect());
            for _ in 0..200 {
                let v = random.below(n);
                let next = s.value + s.change[v];
                flips.flip(&mut s, v);
                assert_eq!(s.value, next);
                let anew = flips.state(s.on.clone());
                assert_eq!((&anew.change, &anew.off), (&s.change, &s.off));
                let ones: Vec<usize> = (0..n).filter(|&k| s.on[k]).map(|k| flips.vars[k]).collect();
                assert_eq!(s.value, value(&terms, &ones));
                checked += 1;
            }
        }
        assert_eq!(checked, 800);
    }

    #[test]
    fn the_best_of_all_points_of_small_ones() {
        let mut random = Random(78);
        for _ in 0..60 {
            let n = 1 + random.below(12);
            let terms = polynomial(n, 6 * n, &mut random);
            let flips = Flips::of(&terms);
            let (found, ones) = flips.good_point(u64::MAX, None);
            assert_eq!(found, value(&terms, &ones), "the point has its value");
            let of = |p: usize| -> Vec<usize> {
                (0..n).filter(|k| p >> k & 1 == 1).map(|k| 3 * k).collect()
            };
            let least = (0..1 << n).map(|p| value(&terms, &of(p))).min();
            assert_eq!(Some(found), least);
        }
    }

    #[test]
    fn little_work_gives_a_point_too() {
        let mut random = Random(79);
        let terms = polynomial(300, 3000, &mut random);
        let flips = Flips::of(&terms);
        let (first, ones) = flips.good_point(1, None);
        assert_eq!(first, value(&terms, &ones));
        let (better, _) = flips.good_point(20_000_000, None);
        assert!(better < first, "more work found nothing better");
        // Twice the same.
        assert_eq!(
            flips.good_point(1_000_000, None),
            flips.good_point(1_000_000, None)
        );
    }
}
