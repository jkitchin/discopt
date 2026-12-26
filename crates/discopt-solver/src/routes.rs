//! Vehicle routes as blocks (#2610): [`RouteOracle`].
//!
//! With the tour of a vehicle in 0/1 variables of arcs, its cheapest route is a shortest
//! path with resources, which `discopt_core::routing_ng` finds by labels. That is a proof for
//! the block only if every point of the block is such a route. So nothing is taken from the
//! caller but which variable is which arc; the rest is read from the rows:
//!
//! * flow balance at every customer, as a combination of rows, and at most one departure;
//! * potentials, such as times or loads, that grow along every arc between customers. They
//!   rule out tours without the depot, and give travel times and windows;
//! * a row that limits a sum over the arcs, such as a capacity.
//!
//! What a route has to keep that is not of this kind is left out, so the bound is one of
//! fewer constraints, and its points are checked by the caller of the oracle.
//!
//! After `discopt/decomposition/dantzig_wolfe/routing.py`, which has the caller state times,
//! windows and demands, and trusts them.

use crate::pricing::BlockPricer;
use crate::{
    ModelError, PricingAnswer, PricingBlock, PricingOracle, PricingProblem, Restriction, Var,
};
use discopt_core::clock::Instant;
use discopt_core::routing::{RouteCut, RouteProblem};
use discopt_core::routing_ng::{enumerate, price_exact};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Routes that one call gives, labels it may take, and customers each node remembers first.
const ROUTES: usize = 20;
const LABELS: usize = 5_000_000;
const NEAR: usize = 8;
/// More than any resource.
const MUCH: f64 = 1e18;
/// What the side of a resource gives way, relative to its size, for the rounding of its sum.
const MARGIN: f64 = 1e-9;

/// A [`PricingOracle`] for blocks that are the tour of one vehicle from a depot and back,
/// past each customer once at most.
///
/// Node 0 is the depot, and a tour has at most 127 customers. Travel times, time windows,
/// loads and capacities are read from the constraints of the block. A block is left to the
/// crate if its constraints do not make it a tour: they have to hold the flow balance of
/// each customer, at most one departure from the depot, and for every arc between customers
/// a row like `time_j >= time_i + travel_ij - big * (1 - x_ij)` with travel above 0.
///
/// ```
/// use discopt_solver::{DantzigWolfeOptions, Expr, Model, ObjectiveSense, RouteOracle, VarType};
///
/// // Three customers on a line, a load of 1 each, and two vehicles that carry 2.
/// let at = [0.0f64, 1.0, 2.0, 4.0];
/// let mut m = Model::new();
/// let (mut tours, mut cost) = (Vec::new(), Expr::from(0.0));
/// let mut visits = vec![Expr::from(0.0); 4];
/// for _ in 0..2 {
///     let mut arcs = vec![vec![None; 4]; 4];
///     let load = [0; 4].map(|_| m.add_var(VarType::Continuous, 1.0, 2.0).unwrap());
///     let mut flow = vec![Expr::from(0.0); 4];
///     let mut leaves = Expr::from(0.0);
///     for (i, j) in (0..16).map(|k| (k / 4, k % 4)).filter(|(i, j)| i != j) {
///         let x = m.add_var(VarType::Binary, 0.0, 1.0)?;
///         arcs[i][j] = Some(x);
///         cost += (at[i] - at[j]).abs() * x;
///         flow[i] -= 1.0 * x;
///         flow[j] += 1.0 * x;
///         visits[j] += 1.0 * x;
///         if i == 0 {
///             leaves += 1.0 * x;
///         } else if j > 0 {
///             // load_j >= load_i + 1 where x is 1
///             m.add_constraint(-1.0, load[j] - load[i] - 2.0 * x, f64::INFINITY)?;
///         }
///     }
///     for f in flow {
///         m.add_constraint(0.0, f, 0.0)?;
///     }
///     m.add_constraint(0.0, leaves, 1.0)?;
///     tours.push(arcs);
/// }
/// let visits: Vec<_> = visits.into_iter().skip(1)
///     .map(|v| m.add_constraint(1.0, v, 1.0))
///     .collect::<Result<_, _>>()?;
/// m.set_objective(ObjectiveSense::Minimize, cost)?;
/// let routes = RouteOracle::new(tours)?;
/// let how = DantzigWolfeOptions { oracles: vec![&routes], ..Default::default() };
/// let s = m.solve_dantzig_wolfe_with(&visits, &how)?;
/// assert_eq!(s.objective.map(f64::round), Some(10.0)); // 2 to and fro, and 8
/// # Ok::<(), discopt_solver::ModelError>(())
/// ```
#[derive(Clone, Debug)]
pub struct RouteOracle {
    tours: Vec<Vec<Vec<Option<Var>>>>,
}

impl RouteOracle {
    /// For the vehicles `tours`: `tours[k][i][j]` is 1 where vehicle `k` goes from node `i`
    /// to node `j`, and `None` where it cannot.
    pub fn new(tours: Vec<Vec<Vec<Option<Var>>>>) -> Result<Self, ModelError> {
        let bad = |why: String| ModelError::BadOption {
            name: "tours".into(),
            value: "arcs".into(),
            why,
        };
        for t in &tours {
            if t.iter().any(|row| row.len() != t.len()) {
                return Err(bad("each tour is a square of arcs".into()));
            }
            if t.is_empty() || t.len() > 128 {
                return Err(bad(format!("a tour has 1 to 128 nodes, not {}", t.len())));
            }
        }
        Ok(RouteOracle { tours })
    }
}

impl PricingOracle for RouteOracle {
    fn read(&self, block: &PricingBlock) -> Option<Box<dyn BlockPricer>> {
        let at: HashMap<Var, usize> = block
            .vars
            .iter()
            .enumerate()
            .map(|(t, &v)| (v, t))
            .collect();
        let tour = (self.tours.iter())
            .find(|t| t.iter().flatten().flatten().any(|v| at.contains_key(v)))?;
        let routes = Routes::read(block, &at, tour)?;
        Some(Box::new(routes))
    }
}

/// Values that grow along a tour, a variable per customer.
struct Growing {
    /// The variable of each node, and whether it falls instead.
    of: Vec<Option<usize>>,
    falls: bool,
    /// Least growth per arc between customers.
    by: Vec<f64>,
    /// Least value at the first customer and most at the last, by node, and the range of
    /// each. In terms of a value that grows.
    first: Vec<f64>,
    last: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
}

impl Growing {
    /// Every growth is the same for all ways into a node, like a load.
    fn is_load(&self, n: usize, live: &[bool]) -> bool {
        (1..n).all(|j| {
            let mut ways = (1..n)
                .filter(|&i| live[i * n + j])
                .map(|i| self.by[i * n + j]);
            let first = ways.next();
            ways.all(|w| Some(w) == first)
        })
    }

    /// Whether the values are held from below at the start, so that their growth counts.
    fn starts(&self, n: usize, live: &[bool]) -> bool {
        (1..n).all(|j| !live[j] || self.first[j] > -MUCH)
    }
}

/// The tours of one vehicle, by place in the block. Arcs are numbered `i * n + j`.
struct Routes {
    n: usize,
    /// The variable of each arc that can be used.
    arc: Vec<Option<usize>>,
    /// Variables that are the sum of some arcs.
    sums: Vec<(usize, Vec<usize>)>,
    /// All other variables.
    rest: Vec<usize>,
    growing: Vec<Growing>,
    /// Some row forbids that the vehicle stays.
    leaves: bool,
    time: Vec<f64>,
    open: Vec<f64>,
    close: Vec<f64>,
    demand: Vec<f64>,
    capacity: f64,
    near: Vec<u128>,
    /// Only arcs and their sums are priced.
    listable: bool,
    /// A point that the bounds allow.
    base: Vec<f64>,
}

/// A row over arcs (by number) and other variables (by place).
struct Mixed {
    lo: f64,
    hi: f64,
    arcs: BTreeMap<usize, f64>,
    rest: BTreeMap<usize, f64>,
}

impl Mixed {
    /// The row with all signs changed.
    fn turned(&self) -> Mixed {
        let turn = |m: &BTreeMap<usize, f64>| m.iter().map(|(&k, v)| (k, -v)).collect();
        Mixed {
            lo: -self.hi,
            hi: -self.lo,
            arcs: turn(&self.arcs),
            rest: turn(&self.rest),
        }
    }
}

/// The least of `a x` for `lo <= x <= hi`.
fn least(a: f64, lo: f64, hi: f64) -> f64 {
    if a == 0.0 {
        0.0
    } else {
        (a * lo).min(a * hi)
    }
}

impl Routes {
    /// `None` unless the rows of `block` make the arcs `tour` a tour.
    fn read(
        block: &PricingBlock,
        at: &HashMap<Var, usize>,
        tour: &[Vec<Option<Var>>],
    ) -> Option<Self> {
        let n = tour.len();
        let ends = |t: usize| (block.lower[t], block.upper[t]);
        let mut arc = vec![None; n * n];
        let mut number: HashMap<usize, usize> = HashMap::new();
        let mut closed = BTreeSet::new();
        for (i, j) in (0..n * n).map(|a| (a / n, a % n)).filter(|(i, j)| i != j) {
            let Some(v) = tour[i][j] else { continue };
            // An arc elsewhere: part of the tour's rows couple blocks, and this one holds
            // points that are no tours.
            let &t = at.get(&v)?;
            if !block.integer[t] || block.lower[t] < 0.0 || block.upper[t] > 1.0 {
                return None;
            }
            if block.upper[t] < 1.0 {
                closed.insert(t);
            } else if number.insert(t, i * n + j).is_none() {
                arc[i * n + j] = Some(t);
            } else {
                return None; // two arcs with one variable
            }
        }
        let live: Vec<bool> = arc.iter().map(Option::is_some).collect();
        let mut rows: Vec<Mixed> = (block.rows.iter())
            .map(|(lo, terms, hi)| {
                let mut row = Mixed {
                    lo: *lo,
                    hi: *hi,
                    arcs: BTreeMap::new(),
                    rest: BTreeMap::new(),
                };
                for &(t, a) in terms
                    .iter()
                    .filter(|t| t.1 != 0.0 && !closed.contains(&t.0))
                {
                    match number.get(&t) {
                        Some(&k) => row.arcs.insert(k, a),
                        None => row.rest.insert(t, a),
                    };
                }
                row
            })
            .collect();
        // Variables that are the sum of arcs are written out where they are read.
        let mut sums: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for r in rows
            .iter()
            .filter(|r| (r.lo, r.hi) == (0.0, 0.0) && r.rest.len() == 1)
        {
            let (&y, &c) = r.rest.first_key_value()?;
            if r.arcs.values().all(|a| *a == -c) {
                sums.entry(y)
                    .or_insert_with(|| r.arcs.keys().copied().collect());
            }
        }
        for r in &mut rows {
            let known: Vec<usize> = r
                .rest
                .keys()
                .copied()
                .filter(|y| sums.contains_key(y))
                .collect();
            for y in known {
                let c = r.rest.remove(&y).expect("just seen");
                sums[&y]
                    .iter()
                    .for_each(|&k| *r.arcs.entry(k).or_insert(0.0) += c);
            }
            r.arcs.retain(|_, a| *a != 0.0);
        }
        rows.extend(sums.iter().map(|(&y, of)| Mixed {
            lo: ends(y).0,
            hi: ends(y).1,
            arcs: of.iter().map(|&k| (k, 1.0)).collect(),
            rest: BTreeMap::new(),
        }));
        if !balanced(&rows, n, &live) {
            return None;
        }
        // Each row as an upper limit, twice if it has two sides.
        let mut upper = Vec::new();
        for r in rows {
            let turned = r.turned();
            for r in [r, turned] {
                if r.hi < MUCH {
                    upper.push(r);
                }
            }
        }
        let rest_least = |r: &Mixed, but: &[usize]| -> f64 {
            let of = r.rest.iter().filter(|t| !but.contains(t.0));
            of.map(|(&t, &a)| least(a, ends(t).0, ends(t).1)).sum()
        };
        let arcs_least = |r: &Mixed, but: &dyn Fn(usize) -> bool| -> f64 {
            let of = r.arcs.iter().filter(|a| !but(*a.0));
            of.map(|(_, a)| a.min(0.0)).sum()
        };
        let leave = |a: usize| a / n == 0;
        let come = |a: usize| a.is_multiple_of(n);
        let one = |end: &dyn Fn(usize) -> bool| {
            upper.iter().any(|r| {
                let all = (0..n * n).filter(|&a| live[a] && end(a));
                let full = all
                    .into_iter()
                    .all(|a| r.arcs.get(&a).is_some_and(|f| *f >= 1.0));
                full && r.hi - rest_least(r, &[]) - arcs_least(r, end) < 2.0 - 1e-6
            })
        };
        if !one(&leave) && !one(&come) {
            return None;
        }
        let leaves = upper.iter().any(|r| {
            let left = r.hi - rest_least(r, &[]);
            left < -1e-6 * r.hi.abs().max(1.0)
        });

        let growing = growing(&upper, n, &live, &ends, &rest_least, &arcs_least);
        let grows =
            |g: &&Growing| (0..n * n).all(|a| leave(a) || come(a) || !live[a] || g.by[a] > 0.0);
        let inner = (0..n * n).any(|a| live[a] && !leave(a) && !come(a));
        if inner && !growing.iter().any(|g| grows(&g)) {
            return None; // a tour without the depot may be in a point
        }
        let mut out = Routes {
            n,
            time: vec![0.0; n * n],
            open: vec![0.0; n],
            close: vec![MUCH; n],
            demand: vec![0.0; n],
            capacity: MUCH,
            near: vec![0; n],
            leaves,
            rest: (0..block.vars.len())
                .filter(|t| !number.contains_key(t) && !sums.contains_key(t) && !closed.contains(t))
                .collect(),
            base: (0..block.vars.len())
                .map(|t| 0.0f64.max(ends(t).0).min(ends(t).1))
                .collect(),
            sums: sums.into_iter().collect(),
            arc,
            growing,
            listable: false,
        };
        out.listable = out.rest.iter().all(|&t| !block.priced[t]);
        out.resources(&upper, &live, &rest_least);
        Some(out)
    }

    /// Times and windows from the values that grow, and a load.
    fn resources(
        &mut self,
        upper: &[Mixed],
        live: &[bool],
        rest_least: &dyn Fn(&Mixed, &[usize]) -> f64,
    ) {
        let n = self.n;
        let used: Vec<&Growing> = self.growing.iter().filter(|g| g.starts(n, live)).collect();
        let time = (used.iter())
            .position(|g| !g.is_load(n, live))
            .or((!used.is_empty()).then_some(0));
        if let Some(g) = time.map(|t| used[t]) {
            let on = || (1..n).filter(|&j| live[j]);
            let base = on().map(|j| g.first[j]).fold(f64::INFINITY, f64::min);
            let base = if base.is_finite() { base } else { 0.0 };
            let size = (1..n)
                .flat_map(|j| [g.hi[j], g.first[j], g.last[j]])
                .filter(|v| v.abs() < MUCH)
                .fold(base.abs().max(1.0), |t, v| t.max(v.abs()));
            let margin = MARGIN * size * n as f64;
            let most = |v: f64| if v < MUCH { v - base + margin } else { MUCH };
            let ends: Vec<f64> = (1..n).map(|i| most(g.last[i])).collect();
            let end = ends.iter().copied().fold(0.0, f64::max);
            // A way back without a limit, and there is none.
            let limited = end < MUCH;
            for j in 1..n {
                self.open[j] = (g.lo[j] - base).max(0.0);
                self.close[j] = most(g.hi[j]);
                if live[j] {
                    self.time[j] = (g.first[j] - base).max(0.0);
                }
                self.time[j * n] = if limited { end - ends[j - 1] } else { 0.0 };
                for i in 1..n {
                    if live[i * n + j] {
                        self.time[i * n + j] = g.by[i * n + j];
                    }
                }
            }
            self.close[0] = end;
        }
        // The sum over arcs that leaves the least room, by the arcs into each customer or
        // those out of it.
        let mut best = 0.0;
        for r in upper {
            for into in [true, false] {
                let weight = |v: usize| {
                    let ways = (0..n).map(|w| if into { w * n + v } else { v * n + w });
                    let live = ways.filter(|&a| live[a]);
                    let all = live.map(|a| r.arcs.get(&a).copied().unwrap_or(0.0));
                    all.fold(f64::INFINITY, f64::min)
                };
                let demand: Vec<f64> = (0..n).map(weight).collect();
                // The way to or from the depot counts too.
                let capacity =
                    r.hi - rest_least(r, &[]) - if demand[0] < MUCH { demand[0] } else { 0.0 };
                let finite = |d: &f64| if *d < MUCH { *d } else { 0.0 };
                if demand[1..].iter().any(|d| *d < 0.0) || !capacity.is_finite() || capacity <= 0.0
                {
                    continue;
                }
                let sum: f64 = demand[1..].iter().map(finite).sum();
                if sum / capacity > best {
                    best = sum / capacity;
                    self.demand = demand.iter().map(finite).collect();
                    self.demand[0] = 0.0;
                    self.capacity = capacity + MARGIN * n as f64 * capacity.max(sum).max(1.0);
                }
            }
        }
        if best == 0.0 {
            // A second value that grows: each customer adds at least what the least way into it
            // does, and the first one what it starts with.
            let other = (0..used.len()).find(|&t| Some(t) != time);
            if let Some(g) = other.map(|t| used[t]) {
                let into = |j: usize| {
                    let ways = (1..n).filter(|&i| live[i * n + j]).map(|i| g.by[i * n + j]);
                    let first = if live[j] { g.first[j] } else { f64::INFINITY };
                    ways.fold(first, f64::min)
                };
                let demand: Vec<f64> = (0..n).map(|j| if j == 0 { 0.0 } else { into(j) }).collect();
                let most = (1..n).map(|j| g.hi[j]).fold(0.0, f64::max);
                if demand.iter().all(|d| *d >= 0.0) && most < MUCH {
                    self.demand = demand
                        .iter()
                        .map(|d| if *d < MUCH { *d } else { 0.0 })
                        .collect();
                    self.capacity = most + MARGIN * n as f64 * most.max(1.0);
                }
            }
        }
    }

    /// The customer that `sum` counts the visits of; `Some(0)` for an empty sum.
    fn visits(&self, sum: &[usize]) -> Option<usize> {
        let mut of = BTreeSet::new();
        for t in sum {
            match self.sums.iter().find(|s| s.0 == *t) {
                Some((_, arcs)) => of.extend(arcs.iter().copied()),
                None => {
                    if let Some(a) = self.arc.iter().position(|a| *a == Some(*t)) {
                        of.insert(a);
                    } else if self.rest.contains(t) {
                        return None;
                    }
                }
            }
        }
        if of.is_empty() {
            return Some(0);
        }
        let n = self.n;
        let all = |v: usize, into: bool| -> BTreeSet<usize> {
            let ways = (0..n).map(|w| if into { w * n + v } else { v * n + w });
            ways.filter(|&a| self.arc[a].is_some()).collect()
        };
        (1..n).find(|&v| all(v, true) == of || all(v, false) == of)
    }

    /// The labelling problem, whether the vehicle may stay, and what rounding can cost.
    fn problem(&self, p: &PricingProblem) -> Option<(RouteProblem, bool, f64)> {
        let n = self.n;
        if self.rest.iter().any(|&t| p.cost[t] != 0.0) {
            return None;
        }
        let mut cost = vec![f64::INFINITY; n * n];
        let mut size = 0.0;
        let mut forced = Vec::new();
        for (a, t) in self
            .arc
            .iter()
            .enumerate()
            .filter_map(|(a, t)| Some((a, (*t)?)))
        {
            if p.upper[t] >= 1.0 {
                cost[a] = p.cost[t];
                size += p.cost[t].abs();
            }
            if p.lower[t] > 0.0 {
                forced.push(a);
            }
        }
        let mut stays = !self.leaves && forced.is_empty();
        let mut required = 0u128;
        for (y, arcs) in &self.sums {
            for &a in arcs {
                if p.upper[*y] < 1.0 {
                    cost[a] = f64::INFINITY;
                } else {
                    cost[a] += p.cost[*y];
                    size += p.cost[*y].abs();
                }
            }
            if p.lower[*y] > 0.0 {
                stays = false; // some arc is used
                if let Some(v @ 1..) = self.visits(&[*y]) {
                    required |= 1 << v;
                }
            }
        }
        // A forced arc is the only way out of its tail and into its head.
        for a in forced {
            let (i, j) = (a / n, a % n);
            for w in 0..n {
                if w != j {
                    cost[i * n + w] = f64::INFINITY;
                }
                if w != i {
                    cost[w * n + j] = f64::INFINITY;
                }
            }
            for v in [i, j].into_iter().filter(|v| *v != 0) {
                required |= 1 << v;
            }
        }
        let mut conflict = vec![0u128; n];
        let (mut together, mut cuts) = (Vec::new(), Vec::new());
        for r in p.restrictions {
            match r {
                Restriction::Apart(a, b) => {
                    let (a, b) = (self.visits(a)?, self.visits(b)?);
                    // Alone each is at most 1 anyway.
                    if a != 0 && b != 0 && a != b {
                        conflict[a] |= 1 << b;
                        conflict[b] |= 1 << a;
                    }
                }
                Restriction::Together(a, b) => match (self.visits(a)?, self.visits(b)?) {
                    (0, 0) => {}
                    (0, v) | (v, 0) => {
                        (0..n).for_each(|w| cost[w * n + v] = f64::INFINITY);
                    }
                    (a, b) if a == b => {}
                    pair => together.push(pair),
                },
                Restriction::TwoOfThree(rows, price) => {
                    let mut num = vec![0; n];
                    for r in rows {
                        let v = self.visits(r)?;
                        num[v] += u32::from(v != 0);
                    }
                    size += price;
                    cuts.push(RouteCut {
                        num,
                        den: 2,
                        penalty: *price,
                        memory: u128::MAX,
                    });
                }
                Restriction::Within(..) => return None,
            }
        }
        let loss = f64::EPSILON * 4.0 * (n + cuts.len() + 2) as f64 * size;
        let problem = RouteProblem {
            n,
            cost,
            time: self.time.clone(),
            demand: self.demand.clone(),
            capacity: self.capacity,
            open: self.open.clone(),
            close: self.close.clone(),
            conflict,
            required,
            together,
            cuts,
        };
        problem.valid().then_some((problem, stays, loss))
    }

    /// The point of the block with this route: the arcs, their sums, and the least values
    /// of what grows.
    fn point(&self, route: &[usize]) -> Vec<f64> {
        let n = self.n;
        let mut x = self.base.clone();
        let stops: Vec<usize> = [0]
            .into_iter()
            .chain(route.iter().copied())
            .chain([0])
            .collect();
        let mut on = BTreeSet::new();
        for w in stops.windows(2).filter(|w| w[0] != w[1]) {
            on.insert(w[0] * n + w[1]);
        }
        for (a, t) in self.arc.iter().enumerate() {
            if let Some(t) = t {
                x[*t] = f64::from(u8::from(on.contains(&a)));
            }
        }
        for (y, arcs) in &self.sums {
            x[*y] = arcs.iter().filter(|a| on.contains(a)).count() as f64;
        }
        for g in &self.growing {
            let mut value = 0.0;
            for (s, &v) in route.iter().enumerate() {
                value = if s == 0 {
                    g.first[v]
                } else {
                    (value + g.by[route[s - 1] * n + v]).max(g.lo[v])
                };
                if let Some(t) = g.of[v].filter(|_| value.abs() < MUCH) {
                    x[t] = if g.falls { -value } else { value };
                }
            }
        }
        x
    }

    fn remember(&mut self, p: &RouteProblem) {
        if self.near.iter().any(|m| *m != 0) {
            return;
        }
        let n = self.n;
        for i in 1..n {
            let mut others: Vec<usize> =
                (1..n).filter(|&j| p.cost[i * n + j].is_finite()).collect();
            others.sort_by(|&a, &b| p.cost[i * n + a].total_cmp(&p.cost[i * n + b]));
            self.near[i] = others.iter().take(NEAR).fold(0, |m, j| m | 1u128 << j);
        }
    }
}

impl BlockPricer for Routes {
    fn price(&mut self, problem: &PricingProblem) -> Option<PricingAnswer> {
        let (p, stays, loss) = self.problem(problem)?;
        self.remember(&p);
        // A route dearer than none does not matter.
        let cutoff = if stays { 0.0 } else { f64::INFINITY };
        let over = || problem.deadline.is_some_and(|d| Instant::now() >= d);
        let found = price_exact(&p, ROUTES, cutoff, &mut self.near, LABELS, &over);
        let bound = found.bound?;
        let mut points: Vec<Vec<f64>> = found.routes.iter().map(|r| self.point(&r.1)).collect();
        if stays {
            points.push(self.point(&[]));
        }
        let bound = if stays { bound.min(0.0) } else { bound };
        Some(PricingAnswer {
            points,
            bound: Some(bound - loss),
        })
    }

    fn list(&mut self, problem: &PricingProblem, limit: f64, most: usize) -> Option<Vec<Vec<f64>>> {
        if !self.listable {
            return None;
        }
        let (p, stays, loss) = self.problem(problem)?;
        self.remember(&p);
        let over = || problem.deadline.is_some_and(|d| Instant::now() >= d);
        let found = enumerate(&p, limit + loss, &self.near, LABELS, most, &over)?;
        let mut out: Vec<Vec<f64>> = found.iter().map(|r| self.point(&r.1)).collect();
        if stays && limit >= -loss {
            out.push(self.point(&[]));
        }
        Some(out)
    }
}

/// Whether what enters each customer less what leaves it is a combination of `rows` that are
/// equal to 0. Only whole numbers are allowed on the way, so that nothing is rounded.
fn balanced(rows: &[Mixed], n: usize, live: &[bool]) -> bool {
    let whole = |v: &[f64]| v.iter().all(|a| *a == a.round() && a.abs() < 1e9);
    let mut basis: Vec<(usize, Vec<f64>)> = Vec::new();
    let reduce = |mut v: Vec<f64>, basis: &[(usize, Vec<f64>)]| {
        for (at, b) in basis {
            let f = v[*at];
            if f != 0.0 {
                v.iter_mut().zip(b).for_each(|(v, b)| *v -= f * b);
            }
        }
        v
    };
    for r in rows
        .iter()
        .filter(|r| (r.lo, r.hi) == (0.0, 0.0) && r.rest.is_empty())
    {
        let mut v = vec![0.0; n * n];
        r.arcs.iter().for_each(|(&a, &c)| v[a] = c);
        // Fractions as in `(sum in - sum out) / 2 = 0`.
        let scale = r.arcs.values().fold(f64::INFINITY, |t, c| t.min(c.abs()));
        v.iter_mut().for_each(|c| *c /= scale);
        if !whole(&v) {
            continue;
        }
        let mut v = reduce(v, &basis);
        let Some(at) = v.iter().position(|c| c.abs() == 1.0) else {
            continue;
        };
        let sign = v[at];
        v.iter_mut().for_each(|c| *c *= sign);
        if whole(&v) {
            basis.push((at, v));
        }
    }
    (1..n).all(|k| {
        let mut v = vec![0.0; n * n];
        for w in (0..n).filter(|&w| w != k) {
            v[w * n + k] = f64::from(u8::from(live[w * n + k]));
            v[k * n + w] = -f64::from(u8::from(live[k * n + w]));
        }
        let left = reduce(v, &basis);
        left.iter().all(|c| *c == 0.0)
    })
}

/// `p - q >= by` wherever the arc is used.
struct Step {
    arc: usize,
    p: usize,
    q: usize,
    by: f64,
}

/// The least of the arcs of a row but those of a kind.
type ArcsLeast<'a> = dyn Fn(&Mixed, &dyn Fn(usize) -> bool) -> f64 + 'a;

/// Values that `rows`, all upper limits, make grow along every arc between customers.
fn growing(
    rows: &[Mixed],
    n: usize,
    live: &[bool],
    ends: &dyn Fn(usize) -> (f64, f64),
    rest_least: &dyn Fn(&Mixed, &[usize]) -> f64,
    arcs_least: &ArcsLeast,
) -> Vec<Growing> {
    let inner = |a: usize| a / n != 0 && !a.is_multiple_of(n);
    let mut steps = Vec::new();
    for r in rows.iter().filter(|r| r.rest.len() == 2) {
        let two: Vec<(usize, f64)> = r.rest.iter().map(|(&t, &c)| (t, c)).collect();
        let (a, b) = (two[0], two[1]);
        if a.1 != -b.1 {
            continue;
        }
        // `c q - c p <= hi - arcs`
        let (p, q, c) = if a.1 < 0.0 {
            (a.0, b.0, b.1)
        } else {
            (b.0, a.0, a.1)
        };
        for (&arc, f) in r.arcs.iter().filter(|t| inner(*t.0)) {
            let room = r.hi - f - arcs_least(r, &|a| a == arc);
            let by = -room / c;
            // Rounded down, unless there was nothing to round.
            let by = if by == by.round() {
                by
            } else {
                by - MARGIN * by.abs().max(1.0)
            };
            steps.push(Step { arc, p, q, by });
        }
    }
    // The customer of a variable is the one all its arcs touch.
    let mut touch: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for s in &steps {
        let both = BTreeSet::from([s.arc / n, s.arc % n]);
        for t in [s.p, s.q] {
            let here = touch.entry(t).or_insert_with(|| both.clone());
            *here = here.intersection(&both).copied().collect();
        }
    }
    // Two customers alone: it does not matter which is which.
    let mut node: BTreeMap<usize, usize> = BTreeMap::new();
    for s in &steps {
        for (t, other) in [(s.p, s.q), (s.q, s.p)] {
            let taken = node.get(&other).copied();
            let mut free = touch[&t].iter().copied().filter(|v| Some(*v) != taken);
            if let (false, Some(v)) = (node.contains_key(&t), free.next()) {
                node.insert(t, v);
            }
        }
    }
    // Variables that meet in a row belong together.
    let mut group: BTreeMap<usize, usize> = node.keys().map(|&t| (t, t)).collect();
    for s in &steps {
        if let (Some(&a), Some(&b)) = (group.get(&s.p), group.get(&s.q)) {
            group.values_mut().filter(|g| **g == b).for_each(|g| *g = a);
        }
    }
    let mut out = Vec::new();
    let names: BTreeSet<usize> = group.values().copied().collect();
    for name in names {
        let mut of = vec![None; n];
        let own = || group.iter().filter(|g| *g.1 == name).map(|g| *g.0);
        if own().any(|t| of[node[&t]].replace(t).is_some()) {
            continue;
        }
        for falls in [false, true] {
            let mut g = Growing {
                falls,
                by: vec![f64::NEG_INFINITY; n * n],
                first: vec![f64::NEG_INFINITY; n],
                last: vec![f64::INFINITY; n],
                lo: vec![f64::NEG_INFINITY; n],
                hi: vec![f64::INFINITY; n],
                of: of.clone(),
            };
            for s in &steps {
                let (i, j) = (s.arc / n, s.arc % n);
                let way = if falls {
                    (of[i], of[j])
                } else {
                    (of[j], of[i])
                };
                if way == (Some(s.p), Some(s.q)) {
                    g.by[s.arc] = g.by[s.arc].max(s.by);
                }
            }
            if (0..n * n).any(|a| inner(a) && live[a] && g.by[a] < 0.0) {
                continue;
            }
            for v in 1..n {
                let Some(t) = of[v] else { continue };
                let (lo, hi) = ends(t);
                (g.lo[v], g.hi[v]) = if falls { (-hi, -lo) } else { (lo, hi) };
            }
            (g.first, g.last) = (g.lo.clone(), g.hi.clone());
            // Rows of the ways from and to the depot.
            for r in rows {
                for (&arc, f) in r.arcs.iter().filter(|t| !inner(*t.0)) {
                    let v = arc / n + arc % n;
                    let Some((t, &c)) = of[v].and_then(|t| Some((t, r.rest.get(&t)?))) else {
                        continue;
                    };
                    let room = r.hi - f - arcs_least(r, &|a| a == arc) - rest_least(r, &[t]);
                    let c = if falls { -c } else { c };
                    let side = room / c;
                    let slack = if side == side.round() {
                        0.0
                    } else {
                        MARGIN * side.abs().max(1.0)
                    };
                    if side.is_nan() {
                        continue;
                    }
                    if c > 0.0 && arc % n == 0 {
                        g.last[v] = g.last[v].min(side + slack);
                    } else if c < 0.0 && arc / n == 0 {
                        g.first[v] = g.first[v].max(side - slack);
                    }
                }
            }
            out.push(g);
        }
    }
    out
}
