//! The best values of many variables of a 0/1 polynomial at a time, the others as they are.
//!
//! Elimination takes 2 to the power of the variables that one meets when it goes. Where that
//! is too much for all variables, a few are fixed so that the others are narrow: a [`Plan`].
//! With the values of those few, the best values of all others together follow at once. A
//! search that goes through several plans, each with other variables fixed, sees far beyond
//! what flips of one variable reach (Hamze and de Freitas 2004, Selby 2014).
//!
//! The tables hold coefficients. A function of 0/1 variables is a sum of products of them, and
//! the way from its coefficients to its values and back is a sum over the subsets of each set.
//! What one variable leaves behind is therefore added to the next table by its products.

use crate::flips::{Flips, Random};

/// Most variables that one meets when it goes.
const WIDTH: usize = 12;
/// Entries of all tables of a plan.
const ENTRIES: usize = 1 << 18;
/// Pairs of variables that are looked at to see who meets whom.
const PAIRS: usize = 1 << 24;

/// Which variables are free, in the order they go.
pub(crate) struct Plan {
    steps: Vec<Step>,
    /// The monomials with a free variable.
    monomials: Vec<Part>,
    /// Their variables that are fixed.
    fixed: Vec<u32>,
    /// Entries of all tables.
    entries: usize,
}

/// One variable goes. A set in its table has bit 0 for it and the next ones for `meets`.
struct Step {
    variable: u32,
    /// Those it meets, the next one to go first.
    meets: Vec<u32>,
    /// Its table, and where what it leaves behind goes: for each set of `meets` the entry.
    table: usize,
    onto: Vec<u32>,
}

/// A monomial in a plan.
struct Part {
    monomial: u32,
    entry: u32,
    /// Its fixed variables end here; they begin where those of the last one end.
    end: u32,
}

/// Makes the plans of a polynomial.
pub(crate) struct Planner<'a> {
    of: &'a Flips,
    /// Who meets whom in a monomial.
    neighbours: Vec<Vec<u32>>,
    /// How often each variable was free. One that was so more often is rather fixed.
    free: Vec<u32>,
    /// The width of the last plan.
    width: Option<usize>,
}

impl<'a> Planner<'a> {
    pub(crate) fn new(of: &'a Flips) -> Option<Planner<'a>> {
        let pairs: usize = of.monomials().map(|m| m.len() * m.len()).sum();
        if pairs > PAIRS {
            return None;
        }
        let mut neighbours = vec![Vec::new(); of.count()];
        for m in of.monomials() {
            for &v in m {
                neighbours[v as usize].extend(m.iter().copied().filter(|&w| w != v));
            }
        }
        for list in &mut neighbours {
            list.sort_unstable();
            list.dedup();
        }
        Some(Planner {
            of,
            free: vec![0; neighbours.len()],
            neighbours,
            width: None,
        })
    }

    /// The next plan: as wide as the first one, for which it is tried how wide its tables may
    /// be, or less.
    pub(crate) fn plan(&mut self, random: &mut Random) -> Plan {
        let fits = |order: &[(u32, Vec<u32>)]| {
            order.iter().map(|(_, m)| 2 << m.len()).sum::<usize>() <= ENTRIES
        };
        let mut width = self.width.unwrap_or(1);
        let mut best = order(&self.neighbours, &self.free, width, random);
        if self.width.is_none() {
            while width < WIDTH {
                let next = order(&self.neighbours, &self.free, width + 1, random);
                if !fits(&next) {
                    break;
                }
                width += 1;
                best = next;
            }
        }
        while width > 1 && !fits(&best) {
            width -= 1;
            best = order(&self.neighbours, &self.free, width, random);
        }
        self.width = Some(width);
        Plan::with(self.of, best, &mut self.free)
    }
}

impl Plan {
    fn with(of: &Flips, best: Vec<(u32, Vec<u32>)>, free: &mut [u32]) -> Plan {
        let mut place = vec![usize::MAX; free.len()];
        for (k, (v, _)) in best.iter().enumerate() {
            place[*v as usize] = k;
            free[*v as usize] += 1;
        }
        let mut steps: Vec<Step> = Vec::with_capacity(best.len());
        let mut entries = 0;
        for (variable, mut meets) in best {
            meets.sort_unstable_by_key(|&w| place[w as usize]);
            let table = entries;
            entries += 2 << meets.len();
            steps.push(Step {
                variable,
                meets,
                table,
                onto: Vec::new(),
            });
        }
        for k in 0..steps.len() {
            let Some(&next) = steps[k].meets.first() else {
                continue;
            };
            let to = &steps[place[next as usize]];
            let bits: Vec<u32> = steps[k].meets.iter().map(|&w| to.bit(w)).collect();
            let mut onto = vec![to.table as u32; 1 << bits.len()];
            for (b, bit) in bits.iter().enumerate() {
                for set in 1 << b..2 << b {
                    onto[set] = onto[set ^ 1 << b] + bit;
                }
            }
            steps[k].onto = onto;
        }
        let (mut monomials, mut fixed) = (Vec::new(), Vec::new());
        for (k, m) in of.monomials().enumerate() {
            let first = m.iter().map(|&v| place[v as usize]).min();
            let Some(step) = first.and_then(|p| steps.get(p)) else {
                continue;
            };
            let mut entry = step.table as u32;
            for &v in m {
                match place[v as usize] {
                    usize::MAX => fixed.push(v),
                    _ => entry += step.bit(v),
                }
            }
            monomials.push(Part {
                monomial: k as u32,
                entry,
                end: fixed.len() as u32,
            });
        }
        Plan {
            steps,
            monomials,
            fixed,
            entries,
        }
    }

    /// Variables that are free.
    pub(crate) fn free(&self) -> usize {
        self.steps.len()
    }

    /// Numbers that [`Self::improve`] reads, more or less.
    pub(crate) fn work(&self) -> u64 {
        (4 * self.entries + self.monomials.len() + self.fixed.len()) as u64
    }

    /// Gives the free variables their best values for those of the others. Of two that are
    /// as good a random one is taken.
    pub(crate) fn improve(
        &self,
        of: &Flips,
        on: &mut [bool],
        tables: &mut Vec<i64>,
        random: &mut Random,
    ) {
        // Coefficients may leave the range on the way. What wraps comes back: the values fit.
        tables.clear();
        tables.resize(self.entries, 0);
        let mut begin = 0;
        for part in &self.monomials {
            let end = part.end as usize;
            if self.fixed[begin..end].iter().all(|&v| on[v as usize]) {
                let entry = &mut tables[part.entry as usize];
                *entry = entry.wrapping_add(of.coefficients()[part.monomial as usize]);
            }
            begin = end;
        }
        for step in &self.steps {
            let size = 1 << step.meets.len();
            let (own, later) = tables[step.table..].split_at_mut(2 * size);
            values(own);
            let coin = random.next();
            // For each set of `meets` the least value, and in the table which one has it.
            let mut left = [0i64; 1 << WIDTH];
            for (set, pair) in own.as_chunks::<2>().0.iter().enumerate() {
                left[set] = pair[0].min(pair[1]);
            }
            for set in 0..size {
                let (zero, one) = (own[2 * set], own[2 * set + 1]);
                let is_one = one < zero || one == zero && coin >> (set % 64) & 1 == 1;
                own[2 * set] = i64::from(is_one);
            }
            let left = &mut left[..size];
            products(left);
            for (&c, &to) in left.iter().zip(&step.onto) {
                let entry = &mut later[to as usize - step.table - 2 * size];
                *entry = entry.wrapping_add(c);
            }
        }
        for step in self.steps.iter().rev() {
            let bits = step.meets.iter().enumerate();
            let set = bits.fold(0, |s, (b, &w)| s | usize::from(on[w as usize]) << b);
            on[step.variable as usize] = tables[step.table + 2 * set] == 1;
        }
    }
}

impl Step {
    /// The bit of `v` in the table.
    fn bit(&self, v: u32) -> u32 {
        if v == self.variable {
            return 1;
        }
        let at = self.meets.iter().position(|&w| w == v);
        2 << at.expect("they meet")
    }
}

/// From the coefficient of each product to the value at each point.
fn values(table: &mut [i64]) {
    let mut half = 1;
    while half < table.len() {
        for block in table.chunks_exact_mut(2 * half) {
            let (without, with) = block.split_at_mut(half);
            for (a, b) in without.iter().zip(with) {
                *b = b.wrapping_add(*a);
            }
        }
        half *= 2;
    }
}

/// The way back.
fn products(table: &mut [i64]) {
    let mut half = 1;
    while half < table.len() {
        for block in table.chunks_exact_mut(2 * half) {
            let (without, with) = block.split_at_mut(half);
            for (a, b) in without.iter().zip(with) {
                *b = b.wrapping_sub(*a);
            }
        }
        half *= 2;
    }
}

/// The variables that stay free in the order they go, each with those it then meets, at most
/// `width`. The one that meets fewest goes next. If that is too many, one that meets many is
/// fixed.
fn order(
    neighbours: &[Vec<u32>],
    free: &[u32],
    width: usize,
    random: &mut Random,
) -> Vec<(u32, Vec<u32>)> {
    let n = neighbours.len();
    let mut meets = neighbours.to_vec();
    let mut here = vec![true; n];
    // By how many they meet. One that has changed stands in its old place too.
    let mut by_count: Vec<Vec<u32>> = vec![Vec::new(); n.max(1)];
    for (v, list) in (0..).zip(&meets) {
        by_count[list.len()].push(v);
    }
    let least = free.iter().min().copied().unwrap_or(0);
    let mut out: Vec<(u32, Vec<u32>)> = Vec::with_capacity(n);
    let mut stays = vec![false; n];
    let mut count = 0;
    while count < n {
        let some = &mut by_count[count];
        if some.is_empty() {
            count += 1;
            continue;
        }
        let mut v = some.swap_remove(random.below(some.len()));
        if !here[v as usize] || meets[v as usize].len() != count {
            continue;
        }
        let goes = count <= width;
        if !goes {
            some.push(v);
            let mut most = 0.0;
            for u in (0..n).filter(|&u| here[u]) {
                let often = f64::from(free[u] - least + 1);
                let any = 0.5 + (random.next() >> 11) as f64 / (1u64 << 54) as f64;
                let key = meets[u].len() as f64 * often * any;
                if key > most {
                    (most, v) = (key, u as u32);
                }
            }
        }
        here[v as usize] = false;
        let list = std::mem::take(&mut meets[v as usize]);
        for &w in &list {
            let of = &mut meets[w as usize];
            of.retain(|&u| u != v);
            if goes {
                let new: Vec<u32> = (list.iter().copied())
                    .filter(|u| *u != w && !of.contains(u))
                    .collect();
                of.extend(new);
            }
            let now = of.len();
            by_count[now].push(w);
            count = count.min(now);
        }
        if goes {
            out.push((v, list));
            stays[v as usize] = true;
        }
    }
    // One that was fixed later is a number for those that went before.
    for (_, list) in &mut out {
        list.retain(|&w| stays[w as usize]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boolean::Terms;

    fn polynomial(n: usize, count: usize, most: usize, random: &mut Random) -> Terms {
        let mut terms = Terms::new();
        for _ in 0..count {
            let degree = 1 + random.below(most);
            let mut of: Vec<usize> = (0..degree).map(|_| random.below(n)).collect();
            of.sort_unstable();
            of.dedup();
            *terms.entry(of).or_default() += random.below(9) as i64 - 4;
        }
        terms
    }

    #[test]
    fn no_values_of_the_free_ones_are_better() {
        let mut random = Random(5);
        let (mut checked, mut partly) = (0, 0);
        for round in 0..60 {
            let n = 6 + random.below(9);
            let terms = polynomial(n, 4 * n, 1 + round % 4, &mut random);
            let of = Flips::of(&terms);
            let mut planner = Planner::new(&of).unwrap();
            for width in [1, 2, 4] {
                // Narrower than it has to be, to have some that are fixed.
                let order = order(&planner.neighbours, &planner.free, width, &mut random);
                let plan = Plan::with(&of, order, &mut planner.free);
                partly += usize::from(plan.free() < of.count());
                let start: Vec<bool> = (0..of.count()).map(|_| random.below(2) == 1).collect();
                let mut on = start.clone();
                plan.improve(&of, &mut on, &mut Vec::new(), &mut random);
                let is_free: Vec<usize> = plan.steps.iter().map(|s| s.variable as usize).collect();
                for v in (0..of.count()).filter(|v| !is_free.contains(v)) {
                    assert_eq!(on[v], start[v], "a fixed one was moved");
                }
                let found = of.value(&on);
                let least = (0..1usize << is_free.len())
                    .map(|p| {
                        let mut at = start.clone();
                        for (k, &v) in is_free.iter().enumerate() {
                            at[v] = p >> k & 1 == 1;
                        }
                        of.value(&at)
                    })
                    .min();
                assert_eq!(Some(found), least, "{} free of {}", is_free.len(), n);
                checked += 1;
            }
        }
        assert_eq!(checked, 180);
        assert!(partly > 60, "too few plans that fix something: {partly}");
    }

    #[test]
    fn large_coefficients_wrap_and_come_back() {
        let mut random = Random(6);
        let mut terms = polynomial(12, 60, 3, &mut random);
        let sum: i64 = terms.values().map(|c| c.abs()).sum();
        let times = ((1i64 << 62) - 1) / sum;
        let small = Flips::of(&terms);
        terms.values_mut().for_each(|c| *c *= times);
        let large = Flips::of(&terms);
        let plan = Planner::new(&large).unwrap().plan(&mut random);
        assert_eq!(plan.free(), 12);
        let mut on = vec![false; large.count()];
        plan.improve(&large, &mut on, &mut Vec::new(), &mut random);
        let least = (0..1 << 12)
            .map(|p| small.value(&(0..12).map(|k| p >> k & 1 == 1).collect::<Vec<_>>()))
            .min();
        assert_eq!(Some(small.value(&on)), least);
    }

    #[test]
    fn every_variable_is_free_in_some_plan() {
        let mut random = Random(7);
        let of = Flips::of(&polynomial(400, 1600, 2, &mut random));
        let mut planner = Planner::new(&of).unwrap();
        for _ in 0..12 {
            let plan = planner.plan(&mut random);
            assert!(plan.entries <= ENTRIES && plan.free() > of.count() / 2);
        }
        assert!(planner.free.iter().all(|&f| f > 0));
    }
}
