//! Exact route pricing: bidirectional labelling over a dynamic ng-route relaxation.
//!
//! An elementary route needs a label to remember every customer it has visited, and the
//! number of undominated labels explodes when capacity, not time, limits a route. The
//! *ng-route* relaxation (Baldacci, Mingozzi & Roberti 2011) lets a label forget: node `j`
//! has a memory `near[j]`, and arriving at `j` drops everything outside it. A forgotten
//! customer may be visited again, so the cheapest ng-route is a lower bound for every
//! elementary route. [`price_exact`] stops when that bound reaches the caller's cutoff, or
//! when an elementary route below the cutoff turned up; otherwise it enlarges the memories
//! along the cycles it found (Roberti & Mingozzi 2014) and searches again. The memories
//! only grow, so the search ends, in the worst case as plain elementary labelling.
//!
//! Each pass labels from both ends (Righini & Salani 2006). The backward search is the
//! forward search on the reversed problem (arcs transposed, a window `[lo, hi]` becoming
//! `[-hi, -lo]`); the side with fewer labels advances until the two meet in the critical
//! resource, and a route is a forward and a backward label joined by one arc.
//!
//! Written from the papers; no third-party code.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::routing::RouteProblem;

/// Buckets of the critical resource per node, for dominance checks.
const BUCKETS: usize = 64;
/// Non-elementary routes used to enlarge the memories after one pass.
const LOOSE: usize = 40;

/// Result of [`price_exact`].
#[derive(Clone, Debug, Default)]
pub struct ExactRoutes {
    /// Elementary routes below the cutoff, cheapest first, with their costs.
    pub routes: Vec<(f64, Vec<usize>)>,
    /// No elementary route is cheaper than this; `None` when a limit was hit.
    pub bound: Option<f64>,
    /// Labels created over all passes.
    pub labels: usize,
    /// Labelling passes.
    pub passes: usize,
}

struct Label {
    cost: f64,
    /// Resources: `[critical, other]`.
    at: [f64; 2],
    node: usize,
    /// Remembered customers this label cannot visit, and those out of reach.
    closed: u128,
    /// Remembered visited customers.
    seen: u128,
    /// Every visited customer.
    visited: u128,
    /// Every customer barred by a visited one.
    barred: u128,
    /// Visits no customer twice and no two in conflict.
    simple: bool,
    alive: bool,
    parent: usize,
    sums: Box<[u32]>,
}

struct Entry {
    cost: f64,
    at: [f64; 2],
    closed: u128,
    id: usize,
}

#[derive(PartialEq)]
struct Key(f64, f64, usize);
impl Eq for Key {}
impl Ord for Key {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0)
            .then(o.1.total_cmp(&self.1))
            .then(o.2.cmp(&self.2))
    }
}
impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// Per resource and node: `(limit, customers)` in rising order of the limit. A label with
/// more than `limit` of the resource cannot reach any customer listed up to there.
type Reach = Vec<Vec<(f64, u128)>>;

/// One search direction: arcs, resource use and windows as seen by that direction.
struct Side {
    n: usize,
    cost: Vec<f64>,
    use_: [Vec<f64>; 2],
    lo: [Vec<f64>; 2],
    hi: [Vec<f64>; 2],
    reach: [Reach; 2],
    labels: Vec<Label>,
    heap: BinaryHeap<Key>,
    /// `buckets[node * BUCKETS + b]`, each sorted by cost.
    buckets: Vec<Vec<Entry>>,
    done: Vec<usize>,
}

/// What both directions share within one pass.
struct Pass<'a> {
    p: &'a RouteProblem,
    /// Per node the customers a visit bars, itself included.
    bars: &'a [u128],
    near: &'a [u128],
    tracked: u128,
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|k| a[(k % n) * n + k / n]).collect()
}

impl Side {
    fn new(
        n: usize,
        cost: Vec<f64>,
        use_: [Vec<f64>; 2],
        lo: [Vec<f64>; 2],
        hi: [Vec<f64>; 2],
    ) -> Self {
        let mut reach: [Reach; 2] = [Vec::new(), Vec::new()];
        for r in 0..2 {
            // Least use of the resource between two customers over any customer path.
            let mut d: Vec<f64> = (0..n * n)
                .map(|k| {
                    if cost[k].is_finite() {
                        use_[r][k]
                    } else {
                        f64::INFINITY
                    }
                })
                .collect();
            for m in 1..n {
                for i in 1..n {
                    let a = d[i * n + m];
                    if a.is_finite() {
                        for j in 1..n {
                            let v = a + d[m * n + j];
                            if v < d[i * n + j] {
                                d[i * n + j] = v;
                            }
                        }
                    }
                }
            }
            let slack = |v: f64| 1e-9 * (1.0 + v.abs());
            for i in 0..n {
                let mut row: Vec<(f64, u128)> = (1..n)
                    .filter(|&j| j != i)
                    .map(|j| (hi[r][j] + slack(hi[r][j]) - d[i * n + j], 1u128 << j))
                    .collect();
                row.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut all = 0u128;
                for e in row.iter_mut() {
                    all |= e.1;
                    e.1 = all;
                }
                reach[r].push(row);
            }
        }
        Side {
            n,
            cost,
            use_,
            lo,
            hi,
            reach,
            labels: Vec::new(),
            heap: BinaryHeap::new(),
            buckets: Vec::new(),
            done: Vec::new(),
        }
    }

    fn start(&mut self, cuts: usize) {
        self.labels.clear();
        self.heap.clear();
        self.done.clear();
        self.buckets.clear();
        self.buckets.resize_with(self.n * BUCKETS, Vec::new);
        let at = [self.lo[0][0], self.lo[1][0]];
        self.labels.push(Label {
            cost: 0.0,
            at,
            node: 0,
            closed: 1,
            seen: 0,
            visited: 0,
            barred: 0,
            simple: true,
            alive: true,
            parent: usize::MAX,
            sums: vec![0; cuts].into(),
        });
        self.heap.push(Key(at[0], at[1], 0));
    }

    fn next(&self) -> f64 {
        self.heap.peek().map_or(f64::INFINITY, |k| k.0)
    }

    fn out_of_reach(&self, node: usize, at: &[f64; 2]) -> u128 {
        (0..2).fold(0, |m, r| {
            let row = &self.reach[r][node];
            match row.partition_point(|e| e.0 < at[r]) {
                0 => m,
                k => m | row[k - 1].1,
            }
        })
    }

    fn bucket(&self, node: usize, v: f64) -> usize {
        let (lo, hi) = (self.lo[0][node], self.hi[0][node]);
        if hi > lo {
            (((v - lo) / (hi - lo) * BUCKETS as f64) as usize).min(BUCKETS - 1)
        } else {
            0
        }
    }

    /// Whether every completion of `b` is one of `a`, not dearer.
    fn dominates(&self, pass: &Pass, a: &Entry, b: &Entry, new: &Label, a_new: bool) -> bool {
        if a.cost > b.cost || a.at[0] > b.at[0] || a.at[1] > b.at[1] || a.closed & !b.closed != 0 {
            return false;
        }
        if pass.tracked == 0 && pass.p.cuts.is_empty() {
            return true;
        }
        let (la, lb) = if a_new {
            (new, &self.labels[b.id])
        } else {
            (&self.labels[a.id], new)
        };
        if (la.visited ^ lb.visited) & pass.tracked != 0 {
            return false;
        }
        let mut owed = a.cost;
        for (k, c) in pass.p.cuts.iter().enumerate() {
            if la.sums[k] > lb.sums[k] {
                owed += c.penalty;
                if owed > b.cost {
                    return false;
                }
            }
        }
        true
    }

    /// Extend the label with the least critical resource along every arc.
    fn advance(&mut self, pass: &Pass) {
        let Some(Key(_, _, id)) = self.heap.pop() else {
            return;
        };
        if !self.labels[id].alive {
            return;
        }
        self.done.push(id);
        let (n, i) = (self.n, self.labels[id].node);
        let p = pass.p;
        for j in 1..n {
            let from = &self.labels[id];
            let c = self.cost[i * n + j];
            if from.closed >> j & 1 == 1 || !c.is_finite() {
                continue;
            }
            let mut at = [0.0; 2];
            for r in 0..2 {
                at[r] = (from.at[r] + self.use_[r][i * n + j]).max(self.lo[r][j]);
            }
            if at[0] > self.hi[0][j] || at[1] > self.hi[1][j] {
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
            let bit = 1u128 << j;
            let visited = from.visited | bit;
            // `closed` holds the remembered bars plus customers out of reach; the latter
            // stay out of reach, and are found again from the resources.
            let closed = (from.closed & pass.near[j]) | pass.bars[j] | self.out_of_reach(j, &at);
            let owed = p.together.iter().fold(p.required & !visited, |m, &(a, b)| {
                match (visited >> a & 1, visited >> b & 1) {
                    (1, 0) => m | 1u128 << b,
                    (0, 1) => m | 1u128 << a,
                    _ => m,
                }
            });
            if owed & closed != 0 {
                continue;
            }
            let new = Label {
                cost,
                at,
                node: j,
                closed,
                seen: (from.seen & pass.near[j]) | bit,
                visited,
                barred: from.barred | pass.bars[j],
                simple: from.simple && from.barred & bit == 0,
                alive: true,
                parent: id,
                sums,
            };
            let nid = self.labels.len();
            let entry = Entry {
                cost,
                at,
                closed,
                id: nid,
            };
            let b = self.bucket(j, at[0]);
            let base = j * BUCKETS;
            let beaten = self.buckets[base..=base + b].iter().any(|bk| {
                bk.iter()
                    .take_while(|e| e.cost <= cost)
                    .any(|e| self.dominates(pass, e, &entry, &new, false))
            });
            if beaten {
                continue;
            }
            for q in base + b..base + BUCKETS {
                let mut bk = std::mem::take(&mut self.buckets[q]);
                let first = bk.partition_point(|e| e.cost < cost);
                let mut k = first;
                for s in first..bk.len() {
                    if self.dominates(pass, &entry, &bk[s], &new, true) {
                        self.labels[bk[s].id].alive = false;
                    } else {
                        bk.swap(k, s);
                        k += 1;
                    }
                }
                bk.truncate(k);
                self.buckets[q] = bk;
            }
            let bk = &mut self.buckets[base + b];
            let pos = bk.partition_point(|e| e.cost <= cost);
            bk.insert(pos, entry);
            self.heap.push(Key(at[0], at[1], nid));
            self.labels.push(new);
        }
    }

    fn path(&self, mut id: usize) -> Vec<usize> {
        let mut out = Vec::new();
        while self.labels[id].node != 0 {
            out.push(self.labels[id].node);
            id = self.labels[id].parent;
        }
        out
    }
}

/// A list of the `keep` cheapest `(cost, forward label, backward label)` below `cap`.
struct Best {
    keep: usize,
    cap: f64,
    items: Vec<(f64, usize, usize)>,
}

impl Best {
    fn limit(&self) -> f64 {
        if self.items.len() < self.keep {
            self.cap
        } else {
            self.items[self.keep - 1].0
        }
    }
    fn add(&mut self, c: f64, f: usize, b: usize) {
        if c < self.limit() {
            let pos = self.items.partition_point(|e| e.0 <= c);
            self.items.insert(pos, (c, f, b));
            self.items.truncate(self.keep);
        }
    }
}

/// The two directions of `p`, the critical resource first, and whether customers must be
/// remembered everywhere because an arc between them uses no resource.
fn sides(p: &RouteProblem) -> (Side, Side, u128) {
    let n = p.n;
    let finite = |v: &f64| v.is_finite();
    // No elementary route is later than this, nor carries more.
    let horizon = p.open.iter().cloned().fold(0.0, f64::max)
        + (0..n)
            .map(|i| {
                p.time[i * n..(i + 1) * n]
                    .iter()
                    .filter(|t| finite(t))
                    .cloned()
                    .fold(0.0, f64::max)
            })
            .sum::<f64>();
    let total: f64 = p.demand.iter().sum();
    let widen = |v: f64| v + 1e-9 * (1.0 + v.abs());
    let cost: Vec<f64> = (0..n * n)
        .map(|k| {
            if k / n != k % n && p.time[k].is_finite() {
                p.cost[k]
            } else {
                f64::INFINITY
            }
        })
        .collect();
    let time = (
        p.time.clone(),
        p.open.clone(),
        p.close
            .iter()
            .map(|c| widen(c.min(horizon)))
            .collect::<Vec<_>>(),
    );
    let mut lo = p.demand.clone();
    lo[0] = 0.0;
    let load = (
        (0..n * n)
            .map(|k| if k % n == 0 { 0.0 } else { p.demand[k % n] })
            .collect::<Vec<_>>(),
        lo,
        vec![widen(p.capacity.min(total)); n],
    );
    let span = time.2[0] - time.1[0];
    let width = (1..n)
        .map(|i| (time.2[i] - time.1[i]).max(0.0))
        .sum::<f64>()
        / (n.max(2) - 1) as f64;
    let by_time = total <= 0.0 || (span > 0.0 && width < 0.5 * span);
    let (a, b) = if by_time { (time, load) } else { (load, time) };
    let mut global = 0u128;
    let least = [
        1e-3 * (a.2[0] - a.1[0]).max(0.0),
        1e-3 * (b.2[0] - b.1[0]).max(0.0),
    ];
    for i in 1..n {
        for j in 1..n {
            let k = i * n + j;
            if cost[k].is_finite()
                && !(a.0[k] > 0.0 && a.0[k] >= least[0])
                && !(b.0[k] > 0.0 && b.0[k] >= least[1])
            {
                global |= 1u128 << i | 1u128 << j;
            }
        }
    }
    let neg = |v: &[f64]| v.iter().map(|x| -x).collect::<Vec<_>>();
    let back = Side::new(
        n,
        transpose(&cost, n),
        [transpose(&a.0, n), transpose(&b.0, n)],
        [neg(&a.2), neg(&b.2)],
        [neg(&a.1), neg(&b.1)],
    );
    let ahead = Side::new(n, cost, [a.0, b.0], [a.1, b.1], [a.2, b.2]);
    (ahead, back, global)
}

/// The cheapest elementary routes below `cutoff`, with a lower bound on every elementary
/// route. `near` holds the starting memories, one mask per node, and returns the enlarged
/// ones. With an infinite `cutoff` the bound is the cost of the cheapest route
/// (`INFINITY` without one). `stop` is polled every 1024 labels.
pub fn price_exact(
    p: &RouteProblem,
    keep: usize,
    cutoff: f64,
    near: &mut [u128],
    max_labels: usize,
    stop: &dyn Fn() -> bool,
) -> ExactRoutes {
    let n = p.n;
    let mut out = ExactRoutes::default();
    let bars: Vec<u128> = (0..n)
        .map(|v| {
            if v == 0 {
                1
            } else {
                1 | 1u128 << v | p.conflict[v]
            }
        })
        .collect();
    let tracked = p
        .together
        .iter()
        .fold(p.required, |m, &(i, j)| m | 1u128 << i | 1u128 << j);
    let (mut fwd, mut bwd, global) = sides(p);
    for (v, m) in near.iter_mut().enumerate() {
        *m |= 1 | 1u128 << v | tracked | global;
    }
    loop {
        out.passes += 1;
        let pass = Pass {
            p,
            bars: &bars,
            near,
            tracked,
        };
        fwd.start(p.cuts.len());
        bwd.start(p.cuts.len());
        let mut polled = 0usize;
        // Every forward label up to the meeting point and every backward one beyond it.
        while fwd.next() + bwd.next() <= 0.0 {
            polled += 1;
            let made = fwd.labels.len() + bwd.labels.len();
            if out.labels + made >= max_labels || (polled.is_multiple_of(1024) && stop()) {
                out.labels += made;
                return out;
            }
            if fwd.labels.len() <= bwd.labels.len() {
                fwd.advance(&pass);
            } else {
                bwd.advance(&pass);
            }
        }
        out.labels += fwd.labels.len() + bwd.labels.len();

        // Backward labels by node, cheapest first. The empty one stands for "return now".
        let mut at: Vec<Vec<usize>> = vec![Vec::new(); n];
        at[0].push(0);
        for &b in &bwd.done {
            if b != 0 && bwd.labels[b].alive {
                at[bwd.labels[b].node].push(b);
            }
        }
        for v in at.iter_mut() {
            v.sort_by(|&a, &b| bwd.labels[a].cost.total_cmp(&bwd.labels[b].cost));
        }
        let mut good = Best {
            keep: keep.max(1),
            cap: cutoff,
            items: Vec::new(),
        };
        let mut loose = Best {
            keep: LOOSE,
            cap: cutoff,
            items: Vec::new(),
        };
        let mut low = f64::INFINITY;
        let mut joins = 0usize;
        for &f in &fwd.done {
            let a = &fwd.labels[f];
            if !a.alive {
                continue;
            }
            for (j, at_j) in at.iter().enumerate() {
                if a.node == 0 && j == 0 {
                    continue; // the empty route
                }
                let arc = a.node * n + j;
                let c = fwd.cost[arc];
                if !c.is_finite() || (j != 0 && a.closed >> j & 1 == 1) {
                    continue;
                }
                let head = a.cost + c;
                let need = [a.at[0] + fwd.use_[0][arc], a.at[1] + fwd.use_[1][arc]];
                for &bi in at_j {
                    let b = &bwd.labels[bi];
                    let mut total = head + b.cost;
                    if total >= good.limit().max(loose.limit()) {
                        low = low.min(total);
                        break;
                    }
                    joins += 1;
                    if joins.is_multiple_of(65536) && stop() {
                        return out;
                    }
                    if a.closed & b.seen != 0 || need[0] + b.at[0] > 0.0 || need[1] + b.at[1] > 0.0
                    {
                        continue;
                    }
                    let visited = a.visited | b.visited;
                    if p.required & !visited != 0
                        || p.together
                            .iter()
                            .any(|&(i, j)| (visited >> i ^ visited >> j) & 1 == 1)
                    {
                        continue;
                    }
                    for (k, cut) in p.cuts.iter().enumerate() {
                        if a.sums[k] + b.sums[k] >= cut.den {
                            total += cut.penalty;
                        }
                    }
                    low = low.min(total);
                    if a.simple && b.simple && a.barred & b.visited == 0 {
                        good.add(total, f, bi);
                    } else {
                        loose.add(total, f, bi);
                    }
                }
            }
        }
        let route = |f: usize, b: usize| {
            let mut path = fwd.path(f);
            path.reverse();
            path.extend(bwd.path(b));
            path
        };
        // Close enough to no elementary route below the cutoff, or one was found: with an
        // infinite cutoff it must also be the cheapest ng-route.
        let best = good.items.first().map_or(f64::INFINITY, |e| e.0);
        if loose.items.is_empty() || (best < cutoff && (cutoff.is_finite() || best <= low)) {
            out.bound = Some(low);
            out.routes = good
                .items
                .iter()
                .map(|&(c, f, b)| (c, route(f, b)))
                .collect();
            return out;
        }
        let mut grew = false;
        for &(_, f, b) in &loose.items {
            let path = route(f, b);
            for q in 1..path.len() {
                let bit = 1u128 << path[q];
                if let Some(s) = (0..q).rev().find(|&s| bars[path[s]] & bit != 0) {
                    // Both ends: the backward search meets the pair in the other order.
                    let pair = bit | 1u128 << path[s];
                    for &v in &path[s + 1..q] {
                        grew |= pair & !near[v] != 0;
                        near[v] |= pair;
                    }
                }
            }
        }
        if !grew {
            // Only rounding can bring us here; give up the proof rather than loop.
            return out;
        }
    }
}

/// Every elementary route that costs at most `limit`, or `None` when it takes more than
/// `max_labels` labels in either direction or there are more than `max_routes`.
///
/// Forward paths are extended depth first with every visited customer remembered and
/// without dominance, so no route is lost. A path goes on only when some backward ng-route
/// label can complete it within `limit` (Baldacci, Christofides & Mingozzi 2008 prune with
/// completion bounds in the same way): whatever completes the path is a backward ng-route
/// itself, or is dominated by one that is not dearer and closes no other customer.
pub fn enumerate(
    p: &RouteProblem,
    limit: f64,
    near: &[u128],
    max_labels: usize,
    max_routes: usize,
    stop: &dyn Fn() -> bool,
) -> Option<Vec<(f64, Vec<usize>)>> {
    struct Path {
        cost: f64,
        at: [f64; 2],
        node: usize,
        visited: u128,
        barred: u128,
        depth: usize,
        sums: Box<[u32]>,
    }
    let n = p.n;
    let bars: Vec<u128> = (0..n)
        .map(|v| {
            if v == 0 {
                1
            } else {
                1 | 1u128 << v | p.conflict[v]
            }
        })
        .collect();
    let tracked = p
        .together
        .iter()
        .fold(p.required, |m, &(i, j)| m | 1u128 << i | 1u128 << j);
    let (fwd, mut bwd, global) = sides(p);
    let near: Vec<u128> = near
        .iter()
        .enumerate()
        .map(|(v, m)| m | 1 | 1u128 << v | tracked | global)
        .collect();
    let pass = Pass {
        p,
        bars: &bars,
        near: &near,
        tracked,
    };
    bwd.start(p.cuts.len());
    let mut polled = 0usize;
    while !bwd.heap.is_empty() {
        polled += 1;
        if bwd.labels.len() >= max_labels || (polled.is_multiple_of(1024) && stop()) {
            return None;
        }
        bwd.advance(&pass);
    }
    let mut at: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &b in &bwd.done {
        if b != 0 && bwd.labels[b].alive {
            at[bwd.labels[b].node].push(b);
        }
    }
    for v in at.iter_mut() {
        v.sort_by(|&a, &b| bwd.labels[a].cost.total_cmp(&bwd.labels[b].cost));
    }
    // The two directions add the same numbers in another order.
    let size = fwd
        .cost
        .iter()
        .filter(|c| c.is_finite())
        .fold(limit.abs(), |m, c| m.max(c.abs()));
    let limit = limit + 1e-12 * n as f64 * (1.0 + size);

    let mut out = Vec::new();
    let mut trail: Vec<usize> = Vec::new();
    let mut stack = vec![Path {
        cost: 0.0,
        at: [fwd.lo[0][0], fwd.lo[1][0]],
        node: 0,
        visited: 0,
        barred: 0,
        depth: 0,
        sums: vec![0; p.cuts.len()].into(),
    }];
    let mut made = 0usize;
    while let Some(a) = stack.pop() {
        trail.truncate(a.depth.saturating_sub(1));
        if a.node != 0 {
            trail.push(a.node);
            // Return now.
            let arc = a.node * n;
            let total = a.cost + fwd.cost[arc];
            let fits = (0..2).all(|r| a.at[r] + fwd.use_[r][arc] <= fwd.hi[r][0]);
            let allowed = p.required & !a.visited == 0
                && p.together
                    .iter()
                    .all(|&(i, j)| (a.visited >> i ^ a.visited >> j) & 1 == 0);
            if total <= limit && fits && allowed {
                if out.len() >= max_routes {
                    return None;
                }
                out.push((total, trail.clone()));
            }
        }
        for (j, at_j) in at.iter().enumerate().skip(1) {
            let arc = a.node * n + j;
            let c = fwd.cost[arc];
            if !c.is_finite() || a.barred >> j & 1 == 1 {
                continue;
            }
            let head = a.cost + c;
            let need = [a.at[0] + fwd.use_[0][arc], a.at[1] + fwd.use_[1][arc]];
            let goes_on = at_j
                .iter()
                .map(|&b| &bwd.labels[b])
                .take_while(|b| head + b.cost <= limit)
                .any(|b| {
                    if a.visited & b.closed != 0
                        || need[0] + b.at[0] > 0.0
                        || need[1] + b.at[1] > 0.0
                    {
                        return false;
                    }
                    let seen = a.visited | b.visited;
                    if p.required & !seen != 0
                        || p.together
                            .iter()
                            .any(|&(i, j)| (seen >> i ^ seen >> j) & 1 == 1)
                    {
                        return false;
                    }
                    let mut total = head + b.cost;
                    for (k, cut) in p.cuts.iter().enumerate() {
                        if a.sums[k] + b.sums[k] >= cut.den {
                            total += cut.penalty;
                        }
                    }
                    total <= limit
                });
            if !goes_on {
                continue;
            }
            made += 1;
            if made >= max_labels || (made.is_multiple_of(1024) && stop()) {
                return None;
            }
            let mut cost = head;
            let mut sums = a.sums.clone();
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
            stack.push(Path {
                cost,
                at: [need[0].max(fwd.lo[0][j]), need[1].max(fwd.lo[1][j])],
                node: j,
                visited: a.visited | 1u128 << j,
                barred: a.barred | bars[j],
                depth: a.depth + 1,
                sums,
            });
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    Some(out)
}
