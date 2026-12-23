//! Exact 0-1 knapsack pricing with conflicts and rank-1 cut penalties.
//!
//! `min sum_j c_j x_j + sum_k sigma_k floor(sum_j num_kj x_j / den_k)` subject to
//! `w x <= C`, some items forced, some pairs excluded, `sigma >= 0`. This is the pricing
//! problem of a bin packing or generalized assignment block once Ryan-Foster branching or
//! subset-row cuts (Jepsen, Petersen, Spoorendonk & Pisinger 2008) are in the master.
//!
//! Items are decided one after the other; a label is a partial choice. A label is dropped
//! when even the best completion that ignores conflicts and penalties (a plain knapsack
//! table) cannot beat the best known choice, or when another label dominates it: no
//! heavier, bars nothing the other allows, and cheaper even after paying one more penalty
//! for each cut in which it is closer to the next multiple of `den`.
//!
//! Written from the paper; no third-party code.

/// Largest number of items.
pub const MAX_ITEMS: usize = 256;
type Set = [u64; MAX_ITEMS / 64];

/// One rank-1 cut with its penalty.
#[derive(Clone, Debug)]
pub struct Penalty {
    /// Items and their multipliers.
    pub items: Vec<(usize, u32)>,
    /// Common denominator.
    pub den: u32,
    /// Cost per unit of the floor; nonnegative.
    pub sigma: f64,
}

/// See the module documentation. Weights are positive or zero.
#[derive(Clone, Debug, Default)]
pub struct KnapsackProblem {
    /// Item weights.
    pub weight: Vec<usize>,
    /// Item costs, any sign.
    pub cost: Vec<f64>,
    /// Items that must be packed.
    pub must: Vec<bool>,
    /// Capacity.
    pub capacity: usize,
    /// Pairs that exclude each other.
    pub apart: Vec<(usize, usize)>,
    /// Rank-1 cuts.
    pub cuts: Vec<Penalty>,
}

/// Why no answer was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Declined {
    /// Too many items or a table that is too large.
    Size,
    /// The label or comparison limit was reached.
    Work,
}

struct Label {
    cost: f64,
    weight: usize,
    /// Items that can no longer be packed.
    barred: Set,
    taken: Set,
    /// Residues, one per cut with a positive penalty.
    rest: Vec<u32>,
}

fn has(s: &Set, j: usize) -> bool {
    s[j / 64] >> (j % 64) & 1 == 1
}

fn put(s: &mut Set, j: usize) {
    s[j / 64] |= 1 << (j % 64);
}

/// Cost of a choice, penalties included.
fn value(p: &KnapsackProblem, taken: &Set) -> f64 {
    let mut v = 0.0;
    for (j, cost) in p.cost.iter().enumerate() {
        if has(taken, j) {
            v += cost;
        }
    }
    for c in &p.cuts {
        let s: u32 = c
            .items
            .iter()
            .filter(|&&(j, _)| has(taken, j))
            .map(|q| q.1)
            .sum();
        v += c.sigma * f64::from(s / c.den);
    }
    v
}

/// The `keep` cheapest undominated choices, cheapest first, with their costs. The first is
/// optimal. An empty list means that no choice is feasible.
pub fn price(
    p: &KnapsackProblem,
    keep: usize,
    max_labels: usize,
    max_work: usize,
) -> Result<Vec<(f64, Vec<usize>)>, Declined> {
    let n = p.weight.len();
    let cap = p.capacity;
    if n > MAX_ITEMS || (n + 1).saturating_mul(cap + 1) > max_work {
        return Err(Declined::Size);
    }
    let cuts: Vec<&Penalty> = p.cuts.iter().filter(|c| c.sigma > 0.0).collect();
    let mut bars = vec![[0u64; MAX_ITEMS / 64]; n];
    for &(a, b) in &p.apart {
        put(&mut bars[a], b);
        put(&mut bars[b], a);
    }
    // Items that can never pay are left out, unless forced.
    let mut order: Vec<usize> = (0..n)
        .filter(|&j| p.must[j] || (p.cost[j] < 0.0 && p.weight[j] <= cap))
        .collect();
    let rate = |j: usize| p.cost[j] / (p.weight[j].max(1) as f64);
    order.sort_by(|&a, &b| {
        p.must[b]
            .cmp(&p.must[a])
            .then(rate(a).total_cmp(&rate(b)))
            .then(a.cmp(&b))
    });
    let m = order.len();
    // rest_best[t][c]: the cheapest completion with items t.. and room c.
    let width = cap + 1;
    let mut table = vec![0.0f64; (m + 1) * width];
    for t in (0..m).rev() {
        let (j, w) = (order[t], p.weight[order[t]]);
        let (head, tail) = table.split_at_mut((t + 1) * width);
        let (row, next) = (&mut head[t * width..], &tail[..width]);
        for c in 0..width {
            let with = if c >= w {
                next[c - w] + p.cost[j]
            } else {
                f64::INFINITY
            };
            row[c] = if p.must[j] { with } else { next[c].min(with) };
        }
    }
    if table[cap] == f64::INFINITY {
        return Ok(Vec::new());
    }
    // A first choice: follow the table, stepping over barred items.
    let mut best = f64::INFINITY;
    {
        let (mut taken, mut barred, mut c, mut ok) = ([0; 4], [0; 4], cap, true);
        for (t, &j) in order.iter().enumerate() {
            let next = &table[(t + 1) * width..];
            let w = p.weight[j];
            let fits = c >= w && !has(&barred, j);
            if fits && (p.must[j] || next[c - w] + p.cost[j] < next[c]) {
                put(&mut taken, j);
                for (b, s) in barred.iter_mut().zip(&bars[j]) {
                    *b |= s;
                }
                c -= w;
            } else if p.must[j] {
                ok = false;
                break;
            }
        }
        if ok {
            best = value(p, &taken);
        }
    }
    let scale: f64 = 1.0
        + p.cost.iter().map(|c| c.abs()).sum::<f64>()
        + cuts.iter().map(|c| c.sigma).sum::<f64>();
    let slack = 1e-12 * scale;

    // Multiplier of each item in each cut, and the position after which a cut is settled.
    let mut mult = vec![Vec::new(); m];
    let mut last = vec![0usize; cuts.len()];
    for (k, c) in cuts.iter().enumerate() {
        for (t, &j) in order.iter().enumerate() {
            if let Some(&(_, a)) = c.items.iter().find(|q| q.0 == j) {
                mult[t].push((k, a));
                last[k] = t;
            }
        }
    }
    let mut labels = vec![Label {
        cost: 0.0,
        weight: 0,
        barred: [0; 4],
        taken: [0; 4],
        rest: vec![0; cuts.len()],
    }];
    let mut work = 0usize;
    for t in 0..m {
        let (j, w) = (order[t], p.weight[order[t]]);
        let next = &table[(t + 1) * width..(t + 2) * width];
        let mut grown: Vec<Label> = Vec::new();
        for l in &labels {
            if l.weight + w > cap || has(&l.barred, j) {
                continue;
            }
            let mut cost = l.cost + p.cost[j];
            let mut rest = l.rest.clone();
            for &(k, a) in &mult[t] {
                let s = rest[k] + a;
                cost += cuts[k].sigma * f64::from(s / cuts[k].den);
                rest[k] = s % cuts[k].den;
            }
            let weight = l.weight + w;
            if cost + next[cap - weight] > best + slack {
                continue;
            }
            let (mut barred, mut taken) = (l.barred, l.taken);
            for (b, s) in barred.iter_mut().zip(&bars[j]) {
                *b |= s;
            }
            put(&mut taken, j);
            grown.push(Label {
                cost,
                weight,
                barred,
                taken,
                rest,
            });
        }
        if p.must[j] {
            labels = grown;
        } else {
            labels.retain(|l| l.cost + next[cap - l.weight] <= best + slack);
            labels.append(&mut grown);
        }
        // What only concerns decided items no longer tells labels apart.
        let settled: Vec<usize> = (0..cuts.len()).filter(|&k| last[k] == t).collect();
        for l in &mut labels {
            for &k in &settled {
                l.rest[k] = 0;
            }
            l.barred[j / 64] &= !(1 << (j % 64));
            // Packing nothing more is a choice once every forced item is in.
            if order[t + 1..].first().is_none_or(|&i| !p.must[i]) && l.cost < best {
                best = l.cost;
            }
        }
        labels.sort_by(|a, b| a.weight.cmp(&b.weight).then(a.cost.total_cmp(&b.cost)));
        let mut kept: Vec<Label> = Vec::with_capacity(labels.len());
        'next: for l in labels.drain(..) {
            for k in &kept {
                work += 1;
                let mut gap = l.cost - k.cost;
                if gap < 0.0 || k.barred.iter().zip(&l.barred).any(|(a, b)| a & !b != 0) {
                    continue;
                }
                for (q, c) in cuts.iter().enumerate() {
                    if k.rest[q] > l.rest[q] {
                        gap -= c.sigma;
                        if gap < 0.0 {
                            break;
                        }
                    }
                }
                if gap >= 0.0 {
                    continue 'next;
                }
            }
            kept.push(l);
        }
        labels = kept;
        if labels.len() > max_labels || work > max_work {
            return Err(Declined::Work);
        }
    }
    labels.sort_by(|a, b| a.cost.total_cmp(&b.cost).then(a.weight.cmp(&b.weight)));
    Ok(labels
        .iter()
        .take(keep.max(1))
        .map(|l| {
            (
                value(p, &l.taken),
                (0..n).filter(|&j| has(&l.taken, j)).collect(),
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn below(&mut self, k: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % k
        }
    }

    fn random(seed: u64) -> KnapsackProblem {
        let mut r = Rng(seed * 7919 + 13);
        let n = 3 + r.below(8) as usize;
        let weight: Vec<usize> = (0..n).map(|_| r.below(12) as usize).collect();
        let cost = (0..n).map(|_| 0.25 * (r.below(48) as f64 - 38.0)).collect();
        let must = (0..n).map(|_| r.below(10) == 0).collect();
        let capacity = r.below(30) as usize;
        let mut apart = Vec::new();
        for _ in 0..r.below(5) {
            let (a, b) = (r.below(n as u64) as usize, r.below(n as u64) as usize);
            if a != b {
                apart.push((a, b));
            }
        }
        let cuts = (0..r.below(6))
            .map(|_| {
                let den = 2 + r.below(2) as u32;
                let items = (0..n)
                    .filter_map(|j| {
                        let a = r.below(4) as u32;
                        (a > 0).then_some((j, a))
                    })
                    .collect();
                Penalty {
                    items,
                    den,
                    sigma: 0.5 * r.below(6) as f64,
                }
            })
            .collect();
        KnapsackProblem {
            weight,
            cost,
            must,
            capacity,
            apart,
            cuts,
        }
    }

    #[test]
    fn agrees_with_enumeration() {
        let (mut feasible, mut empty) = (0, 0);
        for seed in 1..=3000 {
            let p = random(seed);
            let n = p.weight.len();
            let mut best = f64::INFINITY;
            for mask in 0u64..1 << n {
                let set: Set = [mask, 0, 0, 0];
                let w: usize = (0..n).filter(|&j| has(&set, j)).map(|j| p.weight[j]).sum();
                if w > p.capacity
                    || (0..n).any(|j| p.must[j] && !has(&set, j))
                    || p.apart.iter().any(|&(a, b)| has(&set, a) && has(&set, b))
                {
                    continue;
                }
                best = best.min(value(&p, &set));
            }
            let got = price(&p, 5, 100_000, 100_000_000).unwrap();
            if best == f64::INFINITY {
                empty += 1;
                assert!(got.is_empty(), "seed {seed}");
                continue;
            }
            feasible += 1;
            assert_eq!(got[0].0, best, "seed {seed}");
            for (v, items) in &got {
                let mut set: Set = [0; 4];
                items.iter().for_each(|&j| put(&mut set, j));
                assert_eq!(*v, value(&p, &set));
                assert!(items.iter().map(|&j| p.weight[j]).sum::<usize>() <= p.capacity);
                assert!(p
                    .apart
                    .iter()
                    .all(|&(a, b)| !(has(&set, a) && has(&set, b))));
            }
        }
        assert!(feasible > 2000 && empty > 50, "{feasible} {empty}");
    }

    #[test]
    fn declines_beyond_its_limits() {
        let mut p = random(5);
        p.capacity = 1000;
        assert_eq!(price(&p, 1, 10, 100), Err(Declined::Size));
        p.weight = vec![1; MAX_ITEMS + 1];
        assert_eq!(price(&p, 1, 10, usize::MAX), Err(Declined::Size));
    }
}
