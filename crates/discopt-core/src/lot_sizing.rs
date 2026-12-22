//! Single-item lot sizing by dynamic programming over the inventory level.
//!
//! Period `t`: `s[t-1] + q[t] - s[t] = demand[t]` with integral levels `s[t]` in
//! `[lo, hi]`. A period may stand idle (`q = 0`), or produce `least <= q <= most` for
//! `setup + make q`. Stock left over costs `stock` per level. The recursion is the
//! pseudo-polynomial one of Florian, Lenstra & Rinnooy Kan (1980); production is a sliding
//! window over the previous levels, kept as a monotone queue, so a period costs time
//! linear in its levels.
//!
//! Written from the paper; no third-party code.

/// One period.
#[derive(Clone, Debug)]
pub struct Period {
    /// Demand in grid units, any sign.
    pub demand: i64,
    /// Lowest level at the end of the period.
    pub lo: i64,
    /// Highest level at the end of the period.
    pub hi: i64,
    /// Least production when producing; nonnegative.
    pub least: i64,
    /// Most production.
    pub most: i64,
    /// Cost of one unit of stock.
    pub stock: f64,
    /// Cost of one unit of production.
    pub make: f64,
    /// Cost of producing at all.
    pub setup: f64,
    /// The period may stand idle.
    pub idle: bool,
    /// The period may produce.
    pub open: bool,
}

/// `production < 0` stands for an idle period.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Its cost, the least there is.
    pub cost: f64,
    /// `(production, level at the end)` per period; production is -1 when idle.
    pub periods: Vec<(i64, i64)>,
}

/// The cheapest plan from an empty stock, or `None` when there is none.
pub fn cheapest(ps: &[Period]) -> Option<Plan> {
    let mut from: Vec<Vec<i64>> = Vec::with_capacity(ps.len());
    let (mut prev, mut base) = (vec![0.0f64], 0i64);
    let mut queue: Vec<usize> = Vec::new();
    let mut key: Vec<f64> = Vec::new();
    for p in ps {
        if p.hi < p.lo {
            return None;
        }
        let size = (p.hi - p.lo + 1) as usize;
        let top = prev.len() as i64;
        let mut cur = vec![f64::INFINITY; size];
        // The level before, or -1 - level when the period produces.
        let mut choice = vec![0i64; size];
        // Level before + production = level after + demand.
        let shift = p.lo + p.demand - base;
        if p.idle {
            for k in 0..size as i64 {
                let at = shift + k;
                if at >= 0 && at < top {
                    cur[k as usize] = prev[at as usize];
                    choice[k as usize] = at;
                }
            }
        }
        if p.open && p.most >= p.least {
            key.clear();
            key.extend(prev.iter().enumerate().map(|(k, v)| v - p.make * k as f64));
            queue.clear();
            let (mut front, mut next) = (0usize, 0i64);
            for k in 0..size as i64 {
                // Levels before from `at - most` to `at - least`.
                let at = shift + k;
                let last = (at - p.least).min(top - 1);
                while next <= last {
                    let v = key[next as usize];
                    while queue.len() > front && key[queue[queue.len() - 1]] > v {
                        queue.pop();
                    }
                    queue.push(next as usize);
                    next += 1;
                }
                while front < queue.len() && (queue[front] as i64) < at - p.most {
                    front += 1;
                }
                if front < queue.len() {
                    let v = key[queue[front]] + p.make * at as f64 + p.setup;
                    if v < cur[k as usize] {
                        cur[k as usize] = v;
                        choice[k as usize] = -1 - queue[front] as i64;
                    }
                }
            }
        }
        for (k, v) in cur.iter_mut().enumerate() {
            *v += p.stock * (p.lo + k as i64) as f64;
        }
        from.push(choice);
        prev = cur;
        base = p.lo;
    }
    let (at, &cost) = prev.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1))?;
    if !cost.is_finite() {
        return None;
    }
    let mut periods = vec![(0, 0); ps.len()];
    let mut level = base + at as i64;
    for t in (0..ps.len()).rev() {
        let c = from[t][(level - ps[t].lo) as usize];
        let start = if t > 0 { ps[t - 1].lo } else { 0 };
        if c >= 0 {
            periods[t] = (-1, level);
            level = start + c;
        } else {
            let before = start - 1 - c;
            periods[t] = (level + ps[t].demand - before, level);
            level = before;
        }
    }
    Some(Plan { cost, periods })
}

/// `min v[k]` over `k` in `[at + lo, at + hi]` for `at = 0..size`, `INFINITY` when empty.
fn window_min(v: &[f64], lo: i64, hi: i64, size: usize) -> Vec<f64> {
    let mut queue: Vec<usize> = Vec::new();
    let (mut front, mut next) = (0usize, 0i64);
    (0..size as i64)
        .map(|at| {
            while next <= (at + hi).min(v.len() as i64 - 1) {
                while queue.len() > front && v[queue[queue.len() - 1]] > v[next as usize] {
                    queue.pop();
                }
                queue.push(next as usize);
                next += 1;
            }
            while front < queue.len() && (queue[front] as i64) < at + lo {
                front += 1;
            }
            queue.get(front).map_or(f64::INFINITY, |&k| v[k])
        })
        .collect()
}

/// Per period the least cost of a plan that stands idle in it and of one that produces in
/// it (`INFINITY` without one): one pass forwards, one backwards.
pub fn choices(ps: &[Period]) -> Vec<(f64, f64)> {
    if ps.iter().any(|p| p.hi < p.lo) {
        return vec![(f64::INFINITY, f64::INFINITY); ps.len()];
    }
    let size = |p: &Period| (p.hi - p.lo + 1) as usize;
    let base = |t: usize| if t > 0 { ps[t - 1].lo } else { 0 };
    // after[t][s]: least cost of the periods after t from level lo + s.
    let mut after: Vec<Vec<f64>> = ps.iter().map(|p| vec![0.0; size(p)]).collect();
    for t in (1..ps.len()).rev() {
        let p = &ps[t];
        // From level `base + k` before, level `lo + e` after: production is
        // lo + e + demand - base - k.
        let rest: Vec<f64> = after[t]
            .iter()
            .enumerate()
            .map(|(e, v)| v + p.stock * (p.lo + e as i64) as f64)
            .collect();
        let shift = base(t) - p.lo - p.demand;
        let before = size(&ps[t - 1]);
        let mut cur = vec![f64::INFINITY; before];
        if p.open && p.most >= p.least {
            let key: Vec<f64> = rest
                .iter()
                .enumerate()
                .map(|(e, v)| v + p.make * e as f64)
                .collect();
            let win = window_min(&key, shift + p.least, shift + p.most, before);
            for (k, (c, w)) in cur.iter_mut().zip(win).enumerate() {
                *c = w - p.make * (shift + k as i64) as f64 + p.setup;
            }
        }
        if p.idle {
            for (k, c) in cur.iter_mut().enumerate() {
                let e = shift + k as i64;
                if e >= 0 && (e as usize) < rest.len() {
                    *c = c.min(rest[e as usize]);
                }
            }
        }
        after[t - 1] = cur;
    }
    let mut prev = vec![0.0f64];
    let mut out = Vec::with_capacity(ps.len());
    for (t, p) in ps.iter().enumerate() {
        let shift = p.lo + p.demand - base(t);
        let n = size(p);
        let mut idle = vec![f64::INFINITY; n];
        let mut made = vec![f64::INFINITY; n];
        if p.idle {
            for (e, v) in idle.iter_mut().enumerate() {
                let k = shift + e as i64;
                if k >= 0 && (k as usize) < prev.len() {
                    *v = prev[k as usize];
                }
            }
        }
        if p.open && p.most >= p.least {
            let key: Vec<f64> = prev
                .iter()
                .enumerate()
                .map(|(k, v)| v - p.make * k as f64)
                .collect();
            let win = window_min(&key, shift - p.most, shift - p.least, n);
            for (e, (v, w)) in made.iter_mut().zip(win).enumerate() {
                *v = w + p.make * (shift + e as i64) as f64 + p.setup;
            }
        }
        let stock = |e: usize| p.stock * (p.lo + e as i64) as f64;
        let total = |v: &[f64]| {
            (0..n)
                .map(|e| v[e] + stock(e) + after[t][e])
                .fold(f64::INFINITY, f64::min)
        };
        out.push((total(&idle), total(&made)));
        prev = (0..n).map(|e| idle[e].min(made[e]) + stock(e)).collect();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cost_of(ps: &[Period], t: usize, level: i64) -> f64 {
        if t == ps.len() {
            return 0.0;
        }
        let p = &ps[t];
        let mut best = f64::INFINITY;
        for made in -1..=p.most.max(0) {
            let (q, c) = if made < 0 {
                if !p.idle {
                    continue;
                }
                (0, 0.0)
            } else {
                if !p.open || made < p.least || made > p.most {
                    continue;
                }
                (made, p.setup + p.make * made as f64)
            };
            let after = level + q - p.demand;
            if after < p.lo || after > p.hi {
                continue;
            }
            best = best.min(c + p.stock * after as f64 + cost_of(ps, t + 1, after));
        }
        best
    }

    #[test]
    fn agrees_with_enumeration() {
        let mut state = 88172645463325252u64;
        let mut below = |k: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % k) as i64
        };
        let (mut feasible, mut empty) = (0, 0);
        for _ in 0..3000 {
            let ps: Vec<Period> = (0..1 + below(4))
                .map(|_| {
                    let lo = below(3) - 1;
                    let least = below(3);
                    Period {
                        demand: below(6) - 1,
                        lo,
                        hi: lo + below(6),
                        least,
                        most: least + below(7) - 1,
                        stock: 0.5 * (below(9) - 3) as f64,
                        make: 0.5 * (below(13) - 6) as f64,
                        setup: 0.5 * (below(20) - 4) as f64,
                        idle: below(6) > 0,
                        open: below(6) > 0,
                    }
                })
                .collect();
            let best = cost_of(&ps, 0, 0);
            let got = cheapest(&ps);
            for (t, (idle, made)) in choices(&ps).into_iter().enumerate() {
                let mut one = ps.clone();
                one[t].open = false;
                assert_eq!(idle, cost_of(&one, 0, 0));
                one[t].open = ps[t].open;
                one[t].idle = false;
                assert_eq!(made, cost_of(&one, 0, 0));
            }
            if best == f64::INFINITY {
                empty += 1;
                assert_eq!(got, None);
                continue;
            }
            feasible += 1;
            let plan = got.unwrap();
            assert_eq!(plan.cost, best); // every number is a multiple of 1/2
            let (mut level, mut paid) = (0, 0.0);
            for (p, &(made, after)) in ps.iter().zip(&plan.periods) {
                if made >= 0 {
                    assert!(p.open && made >= p.least && made <= p.most);
                    paid += p.setup + p.make * made as f64;
                } else {
                    assert!(p.idle);
                }
                assert_eq!(after, level + made.max(0) - p.demand);
                assert!(after >= p.lo && after <= p.hi);
                paid += p.stock * after as f64;
                level = after;
            }
            assert_eq!(paid, best);
        }
        assert!(feasible > 1000 && empty > 500, "{feasible} {empty}");
    }
}
