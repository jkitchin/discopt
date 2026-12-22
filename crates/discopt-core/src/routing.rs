//! Elementary shortest paths with resource constraints: route pricing for vehicle
//! routing by column generation (#2793).
//!
//! Finds the cheapest route `0 -> v1 -> ... -> vk -> 0` that visits no customer twice,
//! stays within the vehicle capacity and meets every time window, by forward labelling
//! with dominance (Feillet et al. 2004). Arc costs are reduced costs and may be negative.
//!
//! Rank-1 cuts of the master are priced exactly (Jepsen et al. 2008; limited memory:
//! Pecin et al. 2017): a cut with multipliers `num / den` and dual `-penalty` adds
//! `penalty` whenever its running sum along the route reaches `den`; leaving the cut's
//! memory set resets the sum. A label dominates another one whose sums are smaller only
//! after paying the penalties it might owe and the other might not.
//!
//! Written for this repository from the cited papers; no code is taken from elsewhere.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// A rank-1 cut seen by the labelling.
#[derive(Clone, Debug)]
pub struct RouteCut {
    /// Multiplier numerator per node (0 for nodes outside the cut).
    pub num: Vec<u32>,
    /// Common denominator.
    pub den: u32,
    /// Cost of one unit of the cut's coefficient (`-dual`, `>= 0`).
    pub penalty: f64,
    /// Nodes in the cut's memory; every bit set for a full-memory cut.
    pub memory: u128,
}

/// One route-pricing problem over nodes `0..n`, node 0 being the depot.
#[derive(Clone, Debug)]
pub struct RouteProblem {
    /// Number of nodes, at most 128.
    pub n: usize,
    /// Arc costs, row-major; `INFINITY` for a missing arc.
    pub cost: Vec<f64>,
    /// Travel time including the service time at the tail, row-major, `>= 0`.
    pub time: Vec<f64>,
    /// Demand per node, `>= 0`.
    pub demand: Vec<f64>,
    /// Vehicle capacity.
    pub capacity: f64,
    /// Earliest start of service per node. The vehicle waits when it is early.
    pub open: Vec<f64>,
    /// Latest start of service per node.
    pub close: Vec<f64>,
    /// Per node, the customers that may not be on a route with it.
    pub conflict: Vec<u128>,
    /// Customers every route must visit.
    pub required: u128,
    /// Pairs of customers that are on a route both or not at all.
    pub together: Vec<(usize, usize)>,
    /// Rank-1 cuts with a nonzero dual.
    pub cuts: Vec<RouteCut>,
}

/// Result of [`price_routes`].
#[derive(Clone, Debug, Default)]
pub struct RouteResult {
    /// Customer sequences, cheapest first, with their costs.
    pub routes: Vec<(f64, Vec<usize>)>,
    /// Whether the cheapest route is proven the cheapest.
    pub complete: bool,
    /// Labels created.
    pub labels: usize,
}

struct Label {
    cost: f64,
    load: f64,
    time: f64,
    node: usize,
    /// Customers this route cannot visit any more (visited, in conflict, out of reach).
    closed: u128,
    /// Customers visited.
    visited: u128,
    parent: usize,
    sums: Box<[u32]>,
    alive: bool,
}

#[derive(PartialEq)]
struct Key {
    time: f64,
    load: f64,
    label: usize,
}
impl Eq for Key {}
impl Ord for Key {
    fn cmp(&self, o: &Self) -> Ordering {
        // Reversed: `BinaryHeap` pops the earliest, then lightest, then oldest label.
        o.time
            .total_cmp(&self.time)
            .then(o.load.total_cmp(&self.load))
            .then(o.label.cmp(&self.label))
    }
}
impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl RouteProblem {
    /// Whether the arrays fit together and the resources never decrease.
    pub fn valid(&self) -> bool {
        let n = self.n;
        (1..=128).contains(&n)
            && self.cost.len() == n * n
            && self.time.len() == n * n
            && [
                self.demand.len(),
                self.open.len(),
                self.close.len(),
                self.conflict.len(),
            ]
            .iter()
            .all(|&k| k == n)
            && self
                .together
                .iter()
                .all(|&(i, j)| i < n && j < n && i != 0 && j != 0)
            && self.required & 1 == 0
            && self.cost.iter().all(|c| !c.is_nan())
            && self.time.iter().all(|t| *t >= 0.0)
            && self.demand.iter().all(|d| *d >= 0.0)
            && self
                .cuts
                .iter()
                .all(|c| c.num.len() == n && c.den > 0 && c.penalty >= 0.0)
    }
}

/// Whether `a` makes `b` useless: every completion of `b` is one of `a`, not dearer.
/// `tracked` holds the customers whose visit decides whether a route is allowed at all
/// (required or paired); two labels are comparable only when they agree on them.
fn dominates(a: &Label, b: &Label, cuts: &[RouteCut], tracked: u128, exact: bool) -> bool {
    if a.cost > b.cost || a.load > b.load || a.time > b.time {
        return false;
    }
    if (a.visited ^ b.visited) & tracked != 0 {
        return false;
    }
    if exact && (a.closed & !b.closed) != 0 {
        return false;
    }
    if cuts.is_empty() || !exact {
        return true;
    }
    let mut owed = a.cost;
    for (k, c) in cuts.iter().enumerate() {
        if a.sums[k] > b.sums[k] {
            owed += c.penalty;
            if owed > b.cost {
                return false;
            }
        }
    }
    true
}

/// The cheapest routes. With `exact` false, dominance ignores which customers were
/// visited: fast, no proof. `max_labels` and `stop` (polled every 1024 labels) end the
/// search early, which also leaves `complete` false.
pub fn price_routes(
    p: &RouteProblem,
    keep: usize,
    exact: bool,
    max_labels: usize,
    stop: &dyn Fn() -> bool,
) -> RouteResult {
    let n = p.n;
    let mut out = RouteResult {
        complete: exact,
        ..Default::default()
    };
    let mut labels: Vec<Label> = Vec::new();
    let mut at: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut heap = BinaryHeap::new();
    // (cost, last label) of the best finished routes, cheapest first.
    let mut best: Vec<(f64, usize)> = Vec::new();
    labels.push(Label {
        cost: 0.0,
        load: 0.0,
        time: p.open[0],
        node: 0,
        closed: 1,
        visited: 0,
        parent: usize::MAX,
        sums: vec![0; p.cuts.len()].into(),
        alive: true,
    });
    heap.push(Key {
        time: p.open[0],
        load: 0.0,
        label: 0,
    });
    let tracked = p
        .together
        .iter()
        .fold(p.required, |m, &(i, j)| m | 1u128 << i | 1u128 << j);
    let mut polled = 0usize;
    while let Some(Key { label: id, .. }) = heap.pop() {
        if !labels[id].alive {
            continue;
        }
        polled += 1;
        if labels.len() >= max_labels || (polled % 1024 == 0 && stop()) {
            out.complete = false;
            break;
        }
        let i = labels[id].node;
        if i != 0 {
            let c = labels[id].cost + p.cost[i * n];
            let back = labels[id].time + p.time[i * n];
            let v = labels[id].visited;
            let allowed = p.required & !v == 0
                && p.together
                    .iter()
                    .all(|&(i, j)| (v >> i & 1) == (v >> j & 1));
            if allowed && c.is_finite() && back <= p.close[0] {
                let worst = best.last().map_or(f64::INFINITY, |b| b.0);
                if best.len() < keep || c < worst {
                    let pos = best.partition_point(|b| b.0 <= c);
                    best.insert(pos, (c, id));
                    best.truncate(keep.max(1));
                }
            }
        }
        for (j, at_j) in at.iter_mut().enumerate().skip(1) {
            let from = &labels[id];
            if from.closed >> j & 1 == 1 {
                continue;
            }
            let c = p.cost[i * n + j];
            let load = from.load + p.demand[j];
            let time = (from.time + p.time[i * n + j]).max(p.open[j]);
            if !c.is_finite() || load > p.capacity || time > p.close[j] {
                continue;
            }
            let mut cost = from.cost + c;
            let mut sums = from.sums.clone();
            for (k, cut) in p.cuts.iter().enumerate() {
                if cut.memory >> j & 1 == 0 {
                    sums[k] = 0;
                    continue;
                }
                sums[k] += cut.num[j];
                while sums[k] >= cut.den {
                    sums[k] -= cut.den;
                    cost += cut.penalty;
                }
            }
            let mut closed = from.closed | 1u128 << j | p.conflict[j];
            for k in 1..n {
                // Out of reach by capacity. (By time would need the triangle inequality.)
                if closed >> k & 1 == 0 && load + p.demand[k] > p.capacity {
                    closed |= 1u128 << k;
                }
            }
            let visited = from.visited | 1u128 << j;
            // A customer this route owes and can no longer reach: no completion is allowed.
            let owed = p.together.iter().fold(p.required & !visited, |m, &(i, j)| {
                match (visited >> i & 1, visited >> j & 1) {
                    (1, 0) => m | 1u128 << j,
                    (0, 1) => m | 1u128 << i,
                    _ => m,
                }
            });
            if owed & closed != 0 {
                continue;
            }
            let new = Label {
                cost,
                load,
                time,
                node: j,
                closed,
                visited,
                parent: id,
                sums,
                alive: true,
            };
            if at_j
                .iter()
                .any(|&q| dominates(&labels[q], &new, &p.cuts, tracked, exact))
            {
                continue;
            }
            at_j.retain(|&q| {
                let gone = dominates(&new, &labels[q], &p.cuts, tracked, exact);
                if gone {
                    labels[q].alive = false;
                }
                !gone
            });
            let nid = labels.len();
            labels.push(new);
            at_j.push(nid);
            heap.push(Key {
                time,
                load,
                label: nid,
            });
        }
    }
    out.labels = labels.len();
    for (c, mut id) in best {
        let mut path = Vec::new();
        while labels[id].node != 0 {
            path.push(labels[id].node);
            id = labels[id].parent;
        }
        path.reverse();
        out.routes.push((c, path));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift, so the test needs no dependency.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn route_cost(p: &RouteProblem, path: &[usize]) -> Option<f64> {
        let (mut c, mut load, mut t, mut at) = (0.0, 0.0, p.open[0], 0usize);
        let mut sums = vec![0u32; p.cuts.len()];
        let mut closed = 0u128;
        for &j in path {
            if closed >> j & 1 == 1 {
                return None;
            }
            closed |= 1u128 << j | p.conflict[j];
            c += p.cost[at * p.n + j];
            load += p.demand[j];
            t = (t + p.time[at * p.n + j]).max(p.open[j]);
            if load > p.capacity || t > p.close[j] {
                return None;
            }
            for (k, cut) in p.cuts.iter().enumerate() {
                if cut.memory >> j & 1 == 0 {
                    sums[k] = 0;
                } else {
                    sums[k] += cut.num[j];
                    while sums[k] >= cut.den {
                        sums[k] -= cut.den;
                        c += cut.penalty;
                    }
                }
            }
            at = j;
        }
        let on = |v: usize| path.contains(&v);
        if (1..p.n).any(|v| p.required >> v & 1 == 1 && !on(v))
            || p.together.iter().any(|&(i, j)| on(i) != on(j))
        {
            return None;
        }
        c += p.cost[at * p.n];
        (c.is_finite() && t + p.time[at * p.n] <= p.close[0]).then_some(c)
    }

    fn brute(p: &RouteProblem, path: &mut Vec<usize>, best: &mut f64) {
        if !path.is_empty() {
            if let Some(c) = route_cost(p, path) {
                *best = best.min(c);
            }
        }
        for j in 1..p.n {
            if !path.contains(&j) {
                path.push(j);
                brute(p, path, best);
                path.pop();
            }
        }
    }

    fn random(seed: u64, n: usize, cuts: usize) -> RouteProblem {
        let mut r = Rng(0x9E37_79B9_7F4A_7C15 ^ (seed + 1));
        let mut cost: Vec<f64> = (0..n * n).map(|_| 10.0 * r.next() - 6.0).collect();
        for c in cost.iter_mut() {
            if r.next() < 0.1 {
                *c = f64::INFINITY;
            }
        }
        let time = (0..n * n).map(|_| 1.0 + 4.0 * r.next()).collect();
        let demand = (0..n)
            .map(|i| {
                if i == 0 {
                    0.0
                } else {
                    (1.0 + 4.0 * r.next()).floor()
                }
            })
            .collect();
        let open: Vec<f64> = (0..n)
            .map(|i| if i == 0 { 0.0 } else { 8.0 * r.next() })
            .collect();
        let close = open
            .iter()
            .enumerate()
            .map(|(i, a)| {
                if i == 0 {
                    25.0
                } else {
                    a + 3.0 + 6.0 * r.next()
                }
            })
            .collect();
        let mut conflict = vec![0u128; n];
        if r.next() < 0.5 {
            conflict[1] |= 1 << 2;
            conflict[2] |= 1 << 1;
        }
        let cuts = (0..cuts)
            .map(|_| RouteCut {
                num: (0..n)
                    .map(|i| {
                        if i > 0 && r.next() < 0.6 {
                            1 + (2.0 * r.next()) as u32
                        } else {
                            0
                        }
                    })
                    .collect(),
                den: 2 + (2.0 * r.next()) as u32,
                penalty: 3.0 * r.next(),
                memory: if r.next() < 0.5 {
                    u128::MAX
                } else {
                    (r.next() * 256.0) as u128
                },
            })
            .collect();
        let required = if r.next() < 0.4 { 1 << 3 } else { 0 };
        let together = if r.next() < 0.4 {
            vec![(4, 5)]
        } else {
            Vec::new()
        };
        RouteProblem {
            n,
            cost,
            time,
            demand,
            capacity: 9.0,
            open,
            close,
            conflict,
            required,
            together,
            cuts,
        }
    }

    #[test]
    fn matches_enumeration() {
        let mut routes = 0;
        for seed in 0..240 {
            let p = random(seed, 7, (seed % 4) as usize);
            assert!(p.valid());
            let mut best = f64::INFINITY;
            brute(&p, &mut Vec::new(), &mut best);
            let got = price_routes(&p, 5, true, usize::MAX, &|| false);
            assert!(got.complete);
            match got.routes.first() {
                None => assert!(best.is_infinite(), "seed {seed}"),
                Some((c, path)) => {
                    assert!((c - best).abs() < 1e-9, "seed {seed}: {c} vs {best}");
                    assert!((route_cost(&p, path).unwrap() - c).abs() < 1e-9);
                    routes += 1;
                }
            }
            for (c, path) in &got.routes {
                assert!(
                    (route_cost(&p, path).unwrap() - c).abs() < 1e-9,
                    "seed {seed}"
                );
            }
        }
        assert!(routes > 120, "only {routes} instances had a route");
    }

    #[test]
    fn a_limit_gives_no_proof() {
        let p = random(3, 7, 0);
        assert!(!price_routes(&p, 5, true, 3, &|| false).complete);
        let h = price_routes(&p, 5, false, usize::MAX, &|| false);
        assert!(!h.complete);
        for (c, path) in &h.routes {
            assert!((route_cost(&p, path).unwrap() - c).abs() < 1e-9);
        }
    }
}
