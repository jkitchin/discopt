//! Quadratic functions of 0/1 variables where each variable meets only near ones, such as spins on a
//! grid, by strips of the graph that are solved exactly.
//!
//! ```text
//! min  c + sum a_i x_i + sum q_ij x_i x_j,    x in {0, 1}^n
//! ```
//!
//! [`crate::boolean`] eliminates one variable after the other, which takes 2 to the power of the
//! variables on a front that sweeps the graph. On a grid that is its side, and for 16 by 16 cells with 8
//! spins each it is 2^64. A strip a few cells wide has a front of 12 to 20. So the function is written as
//! a sum with one part for each strip, where the strips overlap. The sum of the least values of the
//! parts is a bound, for every way of writing it (Lagrangian decomposition, Guignard and Kim 1987; for
//! such functions Wainwright, Jaakkola and Willsky 2005 and Komodakis, Paragios and Tziritas 2007).
//!
//! *The strips.* The graph is cut into blocks, dense sets of at most 8 variables, or of at most 4 where
//! that gives no strips. Distances between
//! blocks give corners, far from each other, and the blocks on the shortest ways between two corners are a
//! side. The distance from a side makes layers, and a strip is as many layers in a row as the front
//! allows ([`Strip::of`]). Two sides give two directions, so each part of the graph is in several strips.
//!
//! *The best way of writing it.* What strips can trade is a cost for each state of a cell: a block, the
//! ends of an edge, or a short cycle. With the soft minimum `-T log sum exp(-value / T)` in the place of the
//! least value, the bound is smooth and its derivatives are differences of the chances of the states,
//! which two sweeps over each strip give. A quasi-Newton method climbs it, for one `T` after the other.
//!
//! *States that are ruled out.* Sweeps both ways also give the least value of a strip with each state of
//! a cell. What a state costs more than the best, added up over all strips with the cell, is added to
//! the bound of any point with that state. If no such point can be better than the best one known, the state goes,
//! from all strips. That raises the bound again, and at the end often no state is left. Variables that are
//! settled, or settled by another one, leave a smaller function that still has all better points.
//!
//! **The bound is proved**: for it all costs are whole numbers after scaling, the parts add up to
//! the function exactly, and sums of whole numbers below 2^53 have no rounding. What the scaling rounds
//! off is counted. Where the coefficients are multiples of a unit, such as 0.1, a better point is better
//! by that unit.
//!
//! *The point* comes from the same strips (Hamze and de Freitas 2004; Selby 2014): with the variables
//! outside of one fixed, the best values inside are found in one sweep. A pool of such points trades
//! connected parts of the graph, as each part can be taken from the point where it is better.
//!
//! *Time.* A narrow strip takes milliseconds and a wide one a second, so the narrow ones go first. Where
//! their first bound is far off, as on a sparse graph that a tree does well, they are all there is. Else
//! the tree gets its turn before the wide ones ([`solve`]).

use crate::boolean::Case;
use crate::poly::exact;
use crate::{BuildRefusal, Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_solve::SolveMethod;
use discopt_core::clock::{self, Instant};
use discopt_core::expr::ModelRepr;
use discopt_core::parallel::threads_available;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

type Q = BigRational;

/// Fewest variables. Below, a tree is as fast.
const LEAST: usize = 30;
/// Most variables that one may meet.
const MEETS: usize = 48;
/// Most variables in a cell.
const CELL: usize = 8;
/// Two blocks are joined weakly if one of them is joined to another by this many times as many edges.
const WEAK: usize = 3;
/// Widths of the front, one after the other.
const WIDTHS: [usize; 3] = [13, 17, 20];
/// `T` at the start and at the end, in parts of the mean coefficient, and its factor from one to the
/// next.
const WARM: f64 = 0.05;
const COLD: f64 = 0.006;
const COOL: f64 = 0.6;
/// Below this `T` entries are brought back near 1 more often.
const FINE: f64 = 0.02;
/// Most steps of the quasi-Newton method at each `T`. It ends before when the last [`LOOK`] steps gained
/// less than this part of what is missing. And pairs of steps that it keeps.
const STEPS: usize = 120;
const LOOK: usize = 10;
const SLOW: f64 = 0.005;
const MEMORY: usize = 6;
/// Rounds at the last `T` that rule out fewer than one state in so many, before it is given up.
const STALE: usize = 3;
const FEW: usize = 200;
/// The sum of all coefficients after scaling is below 2 to this.
const BITS: i32 = 44;
/// Entries of an index that are looked up at a time.
const LOW: usize = 6;
/// Tables kept at a time on the way back, in tables of the full width.
const KEPT: usize = 24;
/// Points that are kept at a time.
const POOL: usize = 32;
/// In a round so many of them get a part of another one, one in so many of all variables, or with this
/// chance one thrown at random.
const ROUND: usize = 16;
const PARTS: [usize; 6] = [2, 3, 5, 10, 20, 40];
const THROWN: f64 = 0.2;
/// Rounds without a better point after which that ends; and it ends after so many entries of strips,
/// before the first bound and then in parts of what the bound took.
const IDLE: usize = 100;
const FIRST: f64 = 3e9;
const SHARE: f64 = 0.3;
/// Points made from the chances that the strips give after each climb.
const ROUNDED: usize = 8;
/// When settled variables are one in so many, points are searched in the model without them. And it takes the
/// place of the model when the bound is stuck, or when one in so many is left.
const SOME: usize = 20;
const REST: usize = 10;
/// How far the first bound of the narrow strips may be from the best point, in parts of its value, and how
/// far the last one, for the wide strips to be worth it.
const FAR: f64 = 0.05;
const NEAR: f64 = 0.01;
/// What the tree gets before the wide strips, at least, if that is not more than half of the time.
const TREE: Duration = Duration::from_secs(15);
/// The rounding of one operation.
const U: f64 = f64::EPSILON / 2.0;

/// The function, over the variables that are not fixed.
struct Net {
    /// The column of each variable.
    column: Vec<usize>,
    line: Vec<Q>,
    pairs: Vec<(usize, usize, Q)>,
    number: Q,
    /// The column that is fixed at 0: every point has a mirror image with the same value.
    fixed: Option<usize>,
}

impl Net {
    fn of(case: &Case) -> Option<Self> {
        let (mut line, mut pairs): (BTreeMap<usize, Q>, Vec<(usize, usize, Q)>) =
            Default::default();
        let mut number = Q::zero();
        for (m, c) in &case.objective.0 {
            match m[..] {
                [] => number += c,
                [(j, _)] => *line.entry(j).or_insert_with(Q::zero) += c,
                [(i, _), (j, _)] => pairs.push((i, j, c.clone())),
                _ => return None,
            }
        }
        // `x -> 1 - x` changes the slope of `x_i` by `2 a_i + sum_j q_ij`.
        let two = Q::from_integer(2.into());
        let mut turn: BTreeMap<usize, Q> = line.iter().map(|(&j, c)| (j, c * &two)).collect();
        let mut degree: BTreeMap<usize, usize> = BTreeMap::new();
        for (i, j, c) in &pairs {
            for k in [i, j] {
                *turn.entry(*k).or_insert_with(Q::zero) += c;
                *degree.entry(*k).or_default() += 1;
            }
        }
        let fixed = if turn.values().all(Zero::is_zero) {
            degree.iter().max_by_key(|t| *t.1).map(|t| *t.0)
        } else {
            None
        };
        let column: Vec<usize> = turn.keys().copied().filter(|&j| Some(j) != fixed).collect();
        if column.len() < LEAST {
            return None;
        }
        let of: HashMap<usize, usize> = column.iter().enumerate().map(|(k, &j)| (j, k)).collect();
        let own = (pairs.into_iter())
            .filter_map(|(i, j, c)| Some((*of.get(&i)?, *of.get(&j)?, c)))
            .collect();
        let line = (column.iter())
            .map(|j| line.get(j).cloned().unwrap_or_else(Q::zero))
            .collect();
        Some(Net {
            column,
            line,
            pairs: own,
            number,
            fixed,
        })
    }

    /// The unit of which all coefficients are multiples, and by how much they miss that in all.
    fn unit(&self) -> Option<(Q, Q)> {
        let all =
            || (self.line.iter().chain(self.pairs.iter().map(|t| &t.2))).filter(|c| !c.is_zero());
        let near = Q::new(1.into(), 1_000_000_000.into());
        let mut unit = Q::one();
        for _ in 0..7 {
            let parts = || all().map(|c| c / &unit);
            if parts().all(|p| (&p - p.round()).abs() <= near) {
                let mut common = num_bigint::BigInt::zero();
                let mut off = Q::zero();
                for p in parts() {
                    off += (&p - p.round()).abs() * &unit;
                    let mut other = p.round().to_integer();
                    while !other.is_zero() {
                        (common, other) = (other.clone(), &common % &other);
                    }
                }
                return Some((unit * Q::from_integer(common.abs()), off));
            }
            unit /= Q::from_integer(10.into());
        }
        None
    }
}

/// All of `0..n` by distance from a vertex at the edge, one component after the other.
fn breadth_first(n: usize, next: &dyn Fn(usize) -> Vec<usize>) -> Vec<usize> {
    let mut seen = vec![false; n];
    let mut out = Vec::with_capacity(n);
    for s in 0..n {
        if seen[s] {
            continue;
        }
        let mut from = s;
        for last in [false, false, true] {
            let mut own = vec![from];
            let mut here = HashMap::from([(from, ())]);
            let mut k = 0;
            while k < own.len() {
                for w in next(own[k]) {
                    if here.insert(w, ()).is_none() {
                        own.push(w);
                    }
                }
                k += 1;
            }
            if last {
                own.iter().for_each(|&v| seen[v] = true);
                out.extend(own);
                break;
            }
            from = own[own.len() - 1];
        }
    }
    out
}

/// Two numbers for each block: its distances from two sides of the graph. A step between blocks that few
/// edges join, such as from one field of a grid to the next on a diagonal, is as long as two.
fn layers(blocks: &[Vec<usize>], net: &Whole) -> [Vec<usize>; 2] {
    let m = blocks.len();
    let mut of = vec![0; net.n()];
    for (b, set) in blocks.iter().enumerate() {
        set.iter().for_each(|&v| of[v] = b);
    }
    let joined: Vec<BTreeMap<usize, usize>> = (blocks.iter().enumerate())
        .map(|(b, set)| {
            let mut to = BTreeMap::new();
            for t in set.iter().flat_map(|&v| &net.meets[v]) {
                *to.entry(of[t.0]).or_default() += 1;
            }
            to.remove(&b);
            to
        })
        .collect();
    let most: Vec<usize> = (joined.iter())
        .map(|to| to.values().copied().max().unwrap_or(0))
        .collect();
    let next: Vec<Vec<(usize, usize)>> = (joined.iter().enumerate())
        .map(|(b, to)| {
            to.iter()
                .map(|(&c, &k)| (c, 1 + usize::from(WEAK * k <= most[b].min(most[c]))))
                .collect()
        })
        .collect();
    let order = breadth_first(m, &|b| next[b].iter().map(|t| t.0).collect());
    let far = |from: &[usize]| {
        let mut d = vec![usize::MAX; m];
        // The blocks at the next distance, and those at the one after it.
        let (mut here, mut later) = (from.to_vec(), Vec::new());
        let mut at = 0;
        // A part that this does not reach has its own first layer.
        for first in 0..=m {
            while !here.is_empty() || !later.is_empty() {
                let mut then = Vec::new();
                for b in std::mem::take(&mut here) {
                    if d[b] != usize::MAX {
                        continue;
                    }
                    d[b] = at;
                    for &(c, far) in next[b].iter().filter(|t| d[t.0] == usize::MAX) {
                        if far == 1 {
                            later.push(c);
                        } else {
                            then.push(c);
                        }
                    }
                }
                here = std::mem::replace(&mut later, then);
                at += 1;
            }
            at = 0;
            if first < m && d[order[first]] == usize::MAX {
                here.push(order[first]);
            }
        }
        d
    };
    let edge = |b: usize| far(&[b]).into_iter().max().unwrap_or(0);
    let last = |d: &[usize]| {
        (0..m)
            .max_by_key(|&b| (d[b], std::cmp::Reverse(b)))
            .unwrap_or(0)
    };
    // The far end of the far end.
    let a = last(&far(&[last(&far(&[order[0]]))]));
    let from_a = far(&[a]);
    let b = last(&from_a);
    let mut near: Vec<usize> = (from_a.iter().zip(far(&[b])))
        .map(|(x, y)| (*x).min(y))
        .collect();
    let mut corner = || {
        let most = near.iter().copied().max().unwrap_or(0);
        let ties: Vec<usize> = (0..m).filter(|&c| near[c] == most).take(200).collect();
        let c = { ties }
            .into_iter()
            .max_by_key(|&c| (edge(c), std::cmp::Reverse(c)));
        let c = c.unwrap_or(0);
        let own = far(&[c]);
        near.iter_mut()
            .zip(&own)
            .for_each(|(x, y)| *x = (*x).min(*y));
        own
    };
    let (c, d) = (corner(), corner());
    // The blocks on the shortest ways from `a` to another corner, and how far the others are.
    [c, d].map(|own| {
        let way = own[a];
        let side: Vec<usize> = (0..m).filter(|&x| from_a[x] + own[x] == way).collect();
        far(&side)
    })
}

/// A set of at most [`CELL`] variables with a cost for each of its states.
struct Cells {
    of: Vec<Vec<usize>>,
    known: HashMap<Vec<usize>, usize>,
    with: Vec<Vec<usize>>,
}

impl Cells {
    fn id(&mut self, mut set: Vec<usize>) -> usize {
        set.sort_unstable();
        if let Some(&c) = self.known.get(&set) {
            return c;
        }
        let c = self.of.len();
        set.iter().for_each(|&v| self.with[v].push(c));
        self.known.insert(set.clone(), c);
        self.of.push(set);
        c
    }

    fn holds(&self, u: usize, v: usize, kept: &dyn Fn(usize) -> bool) -> bool {
        (self.with[u].iter()).any(|&c| self.of[c].contains(&v) && kept(c))
    }

    fn new(net: &Whole, blocks: &[Vec<usize>], most: usize) -> Self {
        let mut out = Cells {
            of: Vec::new(),
            known: HashMap::new(),
            with: vec![Vec::new(); net.n()],
        };
        for b in blocks.iter().filter(|b| !b.is_empty()) {
            out.id(b.clone());
        }
        for (u, v, _) in &net.pairs {
            if !out.holds(*u, *v, &|_| true) {
                out.id(net.grown(*u, *v, most, &|_| true));
            }
        }
        out
    }
}

/// One step of a sweep. A front of variables moves over the strip, each in a slot, and the table has an
/// entry for each of their values. Entries where a slot without a variable is not 0 are not used.
#[derive(Clone, Debug)]
enum Step {
    /// A variable comes in.
    Enter { slot: usize, v: usize },
    /// One goes: for both of its values, the better.
    Leave { slot: usize },
    /// One goes and another takes its slot; the cell is the two, the one that goes first if `first`.
    Swap {
        slot: usize,
        v: usize,
        cell: usize,
        first: bool,
    },
    /// The costs of a cell, and the slots of its variables.
    Cell { cell: usize, slots: Vec<usize> },
}

/// A part of the graph with a narrow front.
struct Strip {
    steps: Vec<Step>,
    /// Slots in use before each step, counted from the first to the last one.
    bits: Vec<usize>,
    /// The steps from which a sweep is done again on the way back.
    parts: Vec<usize>,
    /// Its cells, and where the costs of each begin.
    cells: Vec<usize>,
    at: Vec<usize>,
    size: usize,
    inside: Vec<usize>,
    /// Edges inside, and a cell and two places for each; and a cell and a place for each variable.
    edges: Vec<(usize, [usize; 3])>,
    place: Vec<[usize; 2]>,
}

impl Strip {
    /// The variables `inside`, in the order in which the front should come to them, or `None` if it
    /// is then wider than `width`.
    fn of(net: &Whole, cells: &mut Cells, inside: &[usize], width: usize) -> Option<Self> {
        let mut rank = vec![usize::MAX; net.n()];
        inside.iter().enumerate().for_each(|(k, &v)| rank[v] = k);
        let has = |cells: &Cells, c: usize| cells.of[c].iter().all(|&v| rank[v] != usize::MAX);
        // Every edge inside needs a cell inside, and so does every variable.
        for &v in inside {
            for &(u, _) in &net.meets[v] {
                if u > v && rank[u] != usize::MAX && !cells.holds(u, v, &|c| has(cells, c)) {
                    cells.id(vec![u, v]);
                }
            }
            if !cells.with[v].iter().any(|&c| has(cells, c)) {
                cells.id(vec![v]);
            }
        }
        let mut own: Vec<usize> = inside
            .iter()
            .flat_map(|&v| cells.with[v].iter().copied())
            .collect();
        own.sort_unstable();
        own.dedup();
        own.retain(|&c| has(cells, c));
        let local: HashMap<usize, usize> = own.iter().enumerate().map(|(k, &c)| (c, k)).collect();
        let with: Vec<Vec<usize>> = (inside.iter())
            .map(|&v| {
                cells.with[v]
                    .iter()
                    .filter_map(|c| local.get(c).copied())
                    .collect()
            })
            .collect();
        let set = |k: usize| &cells.of[own[k]];

        let mut missing: Vec<usize> = (0..own.len()).map(|k| set(k).len()).collect();
        let mut open: Vec<usize> = with.iter().map(Vec::len).collect();
        let mut slot_of: Vec<Option<usize>> = vec![None; inside.len()];
        let mut came = vec![false; inside.len()];
        let mut slots: Vec<Option<usize>> = vec![None; width];
        let (mut steps, mut bits) = (Vec::new(), vec![0]);
        let used =
            |slots: &[Option<usize>]| slots.iter().rposition(Option::is_some).map_or(0, |k| k + 1);
        let mut first = 0;
        for _ in 0..inside.len() {
            // What comes next: the one after which the front is smallest.
            let mut best: Option<(i64, usize)> = None;
            for &u in slots.iter().flatten() {
                for &k in with[u].iter().filter(|&&k| missing[k] > 0) {
                    for v in set(k).iter().map(|&v| rank[v]).filter(|&v| !came[v]) {
                        let mut done: BTreeMap<usize, usize> = BTreeMap::new();
                        for &c in with[v].iter().filter(|&&c| missing[c] == 1) {
                            set(c)
                                .iter()
                                .for_each(|&w| *done.entry(rank[w]).or_default() += 1);
                        }
                        let go = done.iter().filter(|(&w, &k)| open[w] == k).count() as i64;
                        let key = (-go, v);
                        if best.is_none_or(|b| key < b) {
                            best = Some(key);
                        }
                    }
                }
            }
            while came.get(first) == Some(&true) {
                first += 1;
            }
            let v = best.map_or(first, |b| b.1);
            came[v] = true;
            let mut done = Vec::new();
            for &k in &with[v] {
                missing[k] -= 1;
                if missing[k] == 0 {
                    done.push(k);
                }
            }
            // One that only waits for the pair with `v` hands over its slot.
            let pair = done.iter().copied().find(|&k| {
                set(k).len() == 2 && set(k).iter().any(|&w| rank[w] != v && open[rank[w]] == 1)
            });
            if let Some(k) = pair {
                let u = rank[set(k)[usize::from(rank[set(k)[0]] == v)]];
                let slot = slot_of[u]?;
                let first = rank[set(k)[0]] == u;
                steps.push(Step::Swap {
                    slot,
                    v,
                    cell: k,
                    first,
                });
                (slots[slot], slot_of[u], slot_of[v]) = (Some(v), None, Some(slot));
                open[u] = 0;
                open[v] -= 1;
                done.retain(|&c| c != k);
            } else {
                let slot = slots.iter().position(Option::is_none)?;
                steps.push(Step::Enter { slot, v });
                (slots[slot], slot_of[v]) = (Some(v), Some(slot));
            }
            bits.push(used(&slots));
            for k in done {
                let places = set(k)
                    .iter()
                    .map(|&w| slot_of[rank[w]])
                    .collect::<Option<Vec<_>>>()?;
                steps.push(Step::Cell {
                    cell: k,
                    slots: places,
                });
                bits.push(used(&slots));
                set(k).iter().for_each(|&w| open[rank[w]] -= 1);
            }
            for slot in (0..width).rev() {
                if slots[slot].is_some_and(|u| open[u] == 0) {
                    let u = slots[slot].take()?;
                    slot_of[u] = None;
                    steps.push(Step::Leave { slot });
                    bits.push(used(&slots));
                }
            }
        }
        settle(&mut steps, &mut bits, width);
        let mut at = Vec::with_capacity(own.len());
        let mut size = 0;
        for k in 0..own.len() {
            at.push(size);
            size += 1 << set(k).len();
        }
        let place = (with.iter().enumerate())
            .map(|(v, w)| {
                [
                    w[0],
                    set(w[0]).iter().position(|&u| rank[u] == v).unwrap_or(0),
                ]
            })
            .collect();
        let mut edges = Vec::new();
        for (e, (u, v, _)) in net.pairs.iter().enumerate() {
            if rank[*u] != usize::MAX && rank[*v] != usize::MAX {
                let k = with[rank[*u]]
                    .iter()
                    .copied()
                    .find(|&k| set(k).contains(v))?;
                let of = |w: usize| set(k).iter().position(|&x| x == w);
                edges.push((e, [k, of(*u)?, of(*v)?]));
            }
        }
        // The ways back: a new part where the front is small, before too much has to be kept.
        let most = bits.iter().copied().max().unwrap_or(0);
        let (mut parts, mut sum, mut low) = (vec![0], 0usize, 0);
        for (k, b) in bits.iter().enumerate().take(steps.len()).skip(1) {
            sum += 1 << b;
            if *b <= bits[low] || low <= parts[parts.len() - 1] {
                low = k;
            }
            if sum > KEPT << most {
                parts.push(low);
                sum = bits[low..=k].iter().map(|b| 1usize << b).sum();
                low = k;
            }
        }
        parts.dedup();
        Some(Strip {
            steps,
            bits,
            parts,
            cells: own,
            at,
            size,
            inside: inside.to_vec(),
            edges,
            place,
        })
    }

    fn work(&self) -> f64 {
        self.bits.iter().map(|&b| (1u64 << b) as f64).sum()
    }
}

/// Give the slots out anew, the low ones to what stays long, so that tables are small in between.
fn settle(steps: &mut [Step], bits: &mut [usize], width: usize) {
    // From when to when each slot is in use; a swap goes on with the same slot.
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut since = vec![0; width];
    for (k, step) in steps.iter().enumerate() {
        match step {
            Step::Enter { slot, .. } => since[*slot] = k,
            Step::Leave { slot } => spans.push((since[*slot], k, *slot)),
            _ => {}
        }
    }
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by_key(|&i| (spans[i].0 as i64 - spans[i].1 as i64, spans[i].0));
    let mut taken: Vec<Vec<(usize, usize)>> = vec![Vec::new(); width];
    let mut to = vec![0; spans.len()];
    for i in order {
        let (from, end, _) = spans[i];
        let free = |t: &Vec<(usize, usize)>| t.iter().all(|&(a, b)| b < from || end < a);
        let Some(slot) = taken.iter().position(free) else {
            return;
        };
        taken[slot].push((from, end));
        to[i] = slot;
    }
    let mut now = vec![0; width];
    let mut begin: HashMap<usize, usize> = HashMap::new();
    begin.extend(spans.iter().enumerate().map(|(i, s)| (s.0, i)));
    let mut used = vec![false; width];
    for (k, step) in steps.iter_mut().enumerate() {
        match step {
            Step::Enter { slot, .. } => {
                now[*slot] = to[begin[&k]];
                *slot = now[*slot];
                used[*slot] = true;
            }
            Step::Leave { slot } => {
                *slot = now[*slot];
                used[*slot] = false;
            }
            Step::Swap { slot, .. } => *slot = now[*slot],
            Step::Cell { slots, .. } => slots.iter_mut().for_each(|s| *s = now[*s]),
        }
        bits[k + 1] = used.iter().rposition(|u| *u).map_or(0, |s| s + 1);
    }
}

/// How entries are joined: for the sum of all points, or for the least one.
trait Ring {
    const NONE: f64;
    const ONE: f64;
    fn both(a: f64, b: f64) -> f64;
    fn or(a: f64, b: f64) -> f64;
}

struct Sum;
struct Min;

impl Ring for Sum {
    const NONE: f64 = 0.0;
    const ONE: f64 = 1.0;
    #[inline(always)]
    fn both(a: f64, b: f64) -> f64 {
        a * b
    }
    #[inline(always)]
    fn or(a: f64, b: f64) -> f64 {
        a + b
    }
}

impl Ring for Min {
    const NONE: f64 = f64::INFINITY;
    const ONE: f64 = 0.0;
    #[inline(always)]
    fn both(a: f64, b: f64) -> f64 {
        a + b
    }
    #[inline(always)]
    fn or(a: f64, b: f64) -> f64 {
        if b < a {
            b
        } else {
            a
        }
    }
}

/// Call `f` with the halves of `t` where the bit of `slot` is 0 and where it is 1, piece by piece.
#[inline(always)]
fn halves(t: &mut [f64], slot: usize, mut f: impl FnMut(&mut [f64], &mut [f64])) {
    for both in t.chunks_exact_mut(2 << slot) {
        let (a, b) = both.split_at_mut(1 << slot);
        f(a, b);
    }
}

/// The places of a cell in the index of an entry: for the low bits looked up, for the others counted.
struct Look {
    low: [u8; 1 << LOW],
    high: Vec<(usize, usize)>,
}

impl Look {
    #[inline(always)]
    fn of(slots: &[usize]) -> Self {
        let mut low = [0; 1 << LOW];
        for (r, to) in low.iter_mut().enumerate() {
            for (j, &s) in slots.iter().enumerate() {
                if s < LOW && r >> s & 1 == 1 {
                    *to |= 1 << j;
                }
            }
        }
        let high = slots.iter().enumerate().filter(|t| *t.1 >= LOW);
        Look {
            low,
            high: high.map(|(j, &s)| (s - LOW, j)).collect(),
        }
    }

    #[inline(always)]
    fn high(&self, block: usize) -> usize {
        self.high.iter().map(|&(s, j)| (block >> s & 1) << j).sum()
    }

    /// A number for each block that is the same where the high part is, and how many there are.
    #[inline(always)]
    fn rows(&self) -> usize {
        1 << self.high.len()
    }

    #[inline(always)]
    fn row(&self, block: usize) -> usize {
        (self.high.iter().enumerate())
            .map(|(k, &(s, _))| (block >> s & 1) << k)
            .sum()
    }

    /// The state of the cell in the high part of a row.
    #[inline(always)]
    fn of_row(&self, row: usize) -> usize {
        (self.high.iter().enumerate())
            .map(|(k, &(_, j))| (row >> k & 1) << j)
            .sum()
    }
}

/// `t[i] = t[i] and cost[state of the cell in i]`
#[inline(always)]
fn apply<R: Ring>(t: &mut [f64], slots: &[usize], cost: &[f64]) {
    let look = Look::of(slots);
    if t.len() < 1 << LOW {
        for (v, &l) in t.iter_mut().zip(&look.low) {
            *v = R::both(*v, cost[l as usize]);
        }
        return;
    }
    let mut rows = vec![[0.0; 1 << LOW]; look.rows()];
    for (k, row) in rows.iter_mut().enumerate() {
        let high = look.of_row(k);
        for (v, &l) in row.iter_mut().zip(&look.low) {
            *v = cost[high | l as usize];
        }
    }
    for (b, part) in t.chunks_exact_mut(1 << LOW).enumerate() {
        let row = &rows[look.row(b)];
        for (v, w) in part.iter_mut().zip(row) {
            *v = R::both(*v, *w);
        }
    }
}

/// `out[state] = or over i of a[i] and b[i]`
#[inline(always)]
fn gather<R: Ring>(a: &[f64], b: &[f64], slots: &[usize], out: &mut [f64]) {
    let look = Look::of(slots);
    out.fill(R::NONE);
    if a.len() < 1 << LOW {
        for ((x, y), &l) in a.iter().zip(b).zip(&look.low) {
            let to = &mut out[l as usize];
            *to = R::or(*to, R::both(*x, *y));
        }
        return;
    }
    let mut rows = vec![[R::NONE; 1 << LOW]; look.rows()];
    for (k, (x, y)) in (a.chunks_exact(1 << LOW).zip(b.chunks_exact(1 << LOW))).enumerate() {
        let row = &mut rows[look.row(k)];
        for ((to, x), y) in row.iter_mut().zip(x).zip(y) {
            *to = R::or(*to, R::both(*x, *y));
        }
    }
    for (k, row) in rows.iter().enumerate() {
        let high = look.of_row(k);
        for (v, &l) in row.iter().zip(&look.low) {
            let to = &mut out[high | l as usize];
            *to = R::or(*to, *v);
        }
    }
    debug_assert!(look.high(0) == 0);
}

/// The costs of a pair as `[from][to]`.
#[inline(always)]
fn pair(cost: &[f64], first: bool) -> [[f64; 2]; 2] {
    // the first variable of the cell is the low bit
    if first {
        [[cost[0], cost[2]], [cost[1], cost[3]]]
    } else {
        [[cost[0], cost[1]], [cost[2], cost[3]]]
    }
}

/// Tables of one thread, kept from one sweep to the next.
#[derive(Default)]
struct Bench {
    table: Vec<f64>,
    back: Vec<f64>,
    kept: Vec<Vec<f64>>,
    starts: Vec<Vec<f64>>,
}

/// Bring the greatest entry of a sum near to 1, and the logarithm of what that took.
#[inline(always)]
fn level(t: &mut [f64]) -> f64 {
    let mut most = [0.0f64; 8];
    for c in t.chunks(8) {
        for (m, v) in most.iter_mut().zip(c) {
            *m = if *v > *m { *v } else { *m };
        }
    }
    let m = most.iter().copied().fold(0.0, f64::max);
    if m == 0.0 || (1e-6..1e6).contains(&m) {
        return 0.0;
    }
    let by = 1.0 / m;
    t.iter_mut().for_each(|v| *v *= by);
    m.ln()
}

impl Strip {
    /// Whether the entries are levelled after step `k`: where a cell or many small steps shrink them, and
    /// if `fine` after each that does.
    #[inline(always)]
    fn levels(&self, k: usize, fine: bool) -> bool {
        match self.steps[k] {
            Step::Cell { .. } => true,
            Step::Swap { .. } => fine || self.bits[k] <= 13,
            _ => false,
        }
    }

    /// Step `k` forwards.
    #[inline(always)]
    fn ahead<R: Ring>(&self, k: usize, t: &mut Vec<f64>, costs: &[f64]) {
        match &self.steps[k] {
            Step::Enter { slot, .. } => {
                t.resize(1 << self.bits[k + 1], R::NONE);
                halves(t, *slot, |a, b| b.copy_from_slice(a));
            }
            Step::Leave { slot } => {
                halves(t, *slot, |a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                        *x = R::or(*x, *y);
                        *y = R::NONE;
                    }
                });
                t.truncate(1 << self.bits[k + 1]);
            }
            Step::Swap {
                slot, cell, first, ..
            } => {
                let [[aa, ab], [ba, bb]] = pair(&costs[self.at[*cell]..], *first);
                halves(t, *slot, |a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                        let (p, q) = (*x, *y);
                        *x = R::or(R::both(p, aa), R::both(q, ba));
                        *y = R::or(R::both(p, ab), R::both(q, bb));
                    }
                });
            }
            Step::Cell { cell, slots } => apply::<R>(t, slots, &costs[self.at[*cell]..]),
        }
    }

    /// Step `k` backwards: `back` is what the steps after it make of each entry, and `t` the table before it.
    /// The share of each state of its cell goes to `out`.
    #[inline(always)]
    fn astern<R: Ring>(
        &self,
        k: usize,
        t: &[f64],
        back: &mut Vec<f64>,
        costs: &[f64],
        out: &mut [f64],
    ) {
        match &self.steps[k] {
            Step::Enter { slot, .. } => {
                halves(back, *slot, |a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                        *x = R::or(*x, *y);
                        *y = R::NONE;
                    }
                });
                back.truncate(1 << self.bits[k]);
            }
            Step::Leave { slot } => {
                back.resize(1 << self.bits[k], R::NONE);
                halves(back, *slot, |a, b| b.copy_from_slice(a));
            }
            Step::Swap {
                slot, cell, first, ..
            } => {
                let cost = &costs[self.at[*cell]..];
                let [[aa, ab], [ba, bb]] = pair(cost, *first);
                let mut sums = [[R::NONE; 4]; 4];
                let size = 1 << *slot;
                for (old, new) in t
                    .chunks_exact(2 * size)
                    .zip(back.chunks_exact_mut(2 * size))
                {
                    let (p, q) = old.split_at(size);
                    let (a, b) = new.split_at_mut(size);
                    let mut one = |i: usize, p: f64, q: f64, a: &mut f64, b: &mut f64| {
                        let (u, v) = (*a, *b);
                        sums[0][i] = R::or(sums[0][i], R::both(p, u));
                        sums[1][i] = R::or(sums[1][i], R::both(p, v));
                        sums[2][i] = R::or(sums[2][i], R::both(q, u));
                        sums[3][i] = R::or(sums[3][i], R::both(q, v));
                        *a = R::or(R::both(aa, u), R::both(ab, v));
                        *b = R::or(R::both(ba, u), R::both(bb, v));
                    };
                    if size < 4 {
                        for i in 0..size {
                            one(i, p[i], q[i], &mut a[i], &mut b[i]);
                        }
                        continue;
                    }
                    let (p, q) = (p.chunks_exact(4), q.chunks_exact(4));
                    let new = a.chunks_exact_mut(4).zip(b.chunks_exact_mut(4));
                    for ((p, q), (a, b)) in p.zip(q).zip(new) {
                        for i in 0..4 {
                            one(i, p[i], q[i], &mut a[i], &mut b[i]);
                        }
                    }
                }
                let sums = sums.map(|s| R::or(R::or(s[0], s[1]), R::or(s[2], s[3])));
                let shares = [
                    R::both(sums[0], aa),
                    R::both(sums[1], ab),
                    R::both(sums[2], ba),
                    R::both(sums[3], bb),
                ];
                let to = &mut out[self.at[*cell]..];
                // `shares` is by `[from][to]`
                let (i, j) = if *first { (2, 1) } else { (1, 2) };
                (to[0], to[i], to[j], to[3]) = (shares[0], shares[1], shares[2], shares[3]);
            }
            Step::Cell { cell, slots } => {
                let at = self.at[*cell];
                let size = 1 << slots.len();
                apply::<R>(back, slots, &costs[at..]);
                gather::<R>(t, back, slots, &mut out[at..at + size]);
            }
        }
    }

    /// The front over the whole strip and back. Returns what it comes to (for a sum, its logarithm), and
    /// leaves the share of each state of each cell in `out`, if that is given.
    #[inline(always)]
    fn sweep<R: Ring>(
        &self,
        costs: &[f64],
        out: Option<&mut [f64]>,
        (sum, fine): (bool, bool),
        on: &mut Bench,
    ) -> f64 {
        let Bench {
            table,
            back,
            kept,
            starts,
        } = on;
        table.clear();
        table.push(R::ONE);
        starts.resize(self.parts.len().max(starts.len()), Vec::new());
        let (mut log, mut part) = (0.0, 0);
        for k in 0..self.steps.len() {
            if self.parts.get(part) == Some(&k) {
                starts[part].clone_from(table);
                part += 1;
            }
            self.ahead::<R>(k, table, costs);
            if sum && self.levels(k, fine) {
                log += level(table);
            }
        }
        let whole = if sum { log + table[0].ln() } else { table[0] };
        let none = if sum {
            table[0] == 0.0
        } else {
            whole == f64::INFINITY
        };
        let Some(out) = out else {
            return whole;
        };
        if none {
            out.fill(R::NONE);
            return if sum { f64::NEG_INFINITY } else { whole };
        }
        back.clear();
        back.push(R::ONE);
        let mut end = self.steps.len();
        for (part, &from) in self.parts.iter().enumerate().rev() {
            table.clone_from(&starts[part]);
            kept.resize(kept.len().max(end - from), Vec::new());
            for k in from..end {
                kept[k - from].clone_from(table);
                if k + 1 < end {
                    self.ahead::<R>(k, table, costs);
                    if sum && self.levels(k, fine) {
                        level(table);
                    }
                }
            }
            for k in (from..end).rev() {
                self.astern::<R>(k, &kept[k - from], back, costs, out);
                if sum && self.levels(k, fine) {
                    level(back);
                }
            }
            end = from;
        }
        whole
    }

    /// A point with the least cost: for each variable inside its value. Ties are broken by `dice`.
    #[inline(always)]
    fn best(&self, costs: &[f64], on: &mut Bench, dice: &mut Dice) -> Option<Vec<bool>> {
        let Bench {
            table,
            kept,
            starts,
            ..
        } = on;
        table.clear();
        table.push(0.0);
        starts.resize(self.parts.len().max(starts.len()), Vec::new());
        let mut part = 0;
        for k in 0..self.steps.len() {
            if self.parts.get(part) == Some(&k) {
                starts[part].clone_from(table);
                part += 1;
            }
            self.ahead::<Min>(k, table, costs);
        }
        if table[0] == f64::INFINITY {
            return None;
        }
        let mut x = vec![false; self.inside.len()];
        let (mut i, mut end) = (0usize, self.steps.len());
        let mut first = |a: f64, b: f64| a < b || (a == b && dice.below(2) == 0);
        for (part, &from) in self.parts.iter().enumerate().rev() {
            table.clone_from(&starts[part]);
            kept.resize(kept.len().max(end - from), Vec::new());
            for k in from..end {
                kept[k - from].clone_from(table);
                if k + 1 < end {
                    self.ahead::<Min>(k, table, costs);
                }
            }
            for k in (from..end).rev() {
                let t = &kept[k - from];
                match &self.steps[k] {
                    Step::Enter { slot, v } => {
                        x[*v] = i >> slot & 1 == 1;
                        i &= !(1 << slot);
                    }
                    Step::Leave { slot } => {
                        if !first(t[i], t[i | 1 << slot]) {
                            i |= 1 << slot;
                        }
                    }
                    Step::Swap {
                        slot,
                        v,
                        cell,
                        first: order,
                    } => {
                        let to = i >> slot & 1;
                        x[*v] = to == 1;
                        let cost = pair(&costs[self.at[*cell]..], *order);
                        i &= !(1 << slot);
                        if !first(t[i] + cost[0][to], t[i | 1 << slot] + cost[1][to]) {
                            i |= 1 << slot;
                        }
                    }
                    Step::Cell { .. } => {}
                }
            }
            end = from;
        }
        Some(x)
    }

    fn sum(&self, costs: &[f64], fine: bool, out: &mut [f64], on: &mut Bench) -> f64 {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has what the function is compiled for.
            return unsafe { self.sum_wide(costs, fine, out, on) };
        }
        self.sweep::<Sum>(costs, Some(out), (true, fine), on)
    }

    fn min(&self, costs: &[f64], out: &mut [f64], on: &mut Bench) -> f64 {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: as above.
            return unsafe { self.min_wide(costs, out, on) };
        }
        self.sweep::<Min>(costs, Some(out), (false, false), on)
    }

    fn point(&self, costs: &[f64], on: &mut Bench, dice: &mut Dice) -> Option<Vec<bool>> {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: as above.
            return unsafe { self.point_wide(costs, on, dice) };
        }
        self.best(costs, on, dice)
    }

    // The same operations in the same order, four at a time, so the same numbers.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_wide(&self, costs: &[f64], fine: bool, out: &mut [f64], on: &mut Bench) -> f64 {
        self.sweep::<Sum>(costs, Some(out), (true, fine), on)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn min_wide(&self, costs: &[f64], out: &mut [f64], on: &mut Bench) -> f64 {
        self.sweep::<Min>(costs, Some(out), (false, false), on)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn point_wide(
        &self,
        costs: &[f64],
        on: &mut Bench,
        dice: &mut Dice,
    ) -> Option<Vec<bool>> {
        self.best(costs, on, dice)
    }
}

/// A source of numbers that is the same on every machine (xorshift).
struct Dice(u64);

impl Dice {
    /// The one with the number `k` of a round.
    fn from(seed: u64, k: usize) -> Self {
        let mixed = (seed ^ (k as u64 + 1)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Dice((mixed ^ mixed >> 31) | 1)
    }

    /// True with the chance `p`.
    fn chance(&mut self, p: f64) -> bool {
        (self.below(1 << 30) as f64) < p * f64::from(1 << 30)
    }

    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) % n as u64) as usize
    }
}

/// Do `work` for each of `0..n`, shared out over `threads`, each with tables of its own.
pub(crate) fn spread<T: Send, B: Default>(
    threads: usize,
    n: usize,
    work: impl Fn(usize, &mut B) -> T + Sync,
) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<(usize, T)>> = Mutex::new(Vec::with_capacity(n));
    let one = || {
        let mut on = B::default();
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                return;
            }
            let own = work(k, &mut on);
            if let Ok(mut to) = out.lock() {
                to.push((k, own));
            }
        }
    };
    if threads <= 1 || n <= 1 {
        one();
    } else {
        std::thread::scope(|scope| {
            for _ in 0..threads.min(n) {
                scope.spawn(one);
            }
        });
    }
    let mut out = out.into_inner().unwrap_or_default();
    out.sort_unstable_by_key(|t| t.0);
    out.into_iter().map(|t| t.1).collect()
}

/// What a variable is in a smaller model: a number, or another variable or its opposite.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Tie {
    Is(bool),
    To(usize, bool),
}

/// The function in whole numbers.
#[derive(Clone)]
struct Whole {
    line: Vec<f64>,
    meets: Vec<Vec<(usize, f64)>>,
    pairs: Vec<(usize, usize, f64)>,
    /// One is `2^-scale`.
    scale: i32,
    /// By how much a value is off at most, in these numbers.
    off: f64,
    /// The mean size of a product.
    mean: f64,
}

impl Whole {
    fn of(net: &Net) -> Option<Self> {
        let all = net.line.iter().chain(net.pairs.iter().map(|t| &t.2));
        let sum = { all }.map(|c| c.abs()).sum::<Q>().to_f64()?;
        if !(sum.is_finite() && sum > 0.0) {
            return None;
        }
        let scale = BITS - 1 - sum.log2().ceil() as i32;
        let by = exact(2f64.powi(scale))?;
        let mut off = Q::zero();
        let mut whole = |c: &Q| {
            let v = c * &by;
            let r = v.round();
            off += (v - &r).abs();
            r.to_f64()
        };
        let line = net
            .line
            .iter()
            .map(&mut whole)
            .collect::<Option<Vec<_>>>()?;
        let mut pairs = Vec::with_capacity(net.pairs.len());
        for (i, j, c) in &net.pairs {
            pairs.push((*i, *j, whole(c)?));
        }
        let out = Whole::new(line, pairs, scale, off.to_f64()?.next_up());
        (out.mean > 0.0 && out.meets.iter().all(|m| m.len() <= MEETS)).then_some(out)
    }

    fn new(line: Vec<f64>, pairs: Vec<(usize, usize, f64)>, scale: i32, off: f64) -> Self {
        let mut meets = vec![Vec::new(); line.len()];
        for &(i, j, w) in &pairs {
            meets[i].push((j, w));
            meets[j].push((i, w));
        }
        let mean = pairs.iter().map(|t| t.2.abs()).sum::<f64>() / pairs.len().max(1) as f64;
        Whole {
            line,
            meets,
            pairs,
            scale,
            off,
            mean,
        }
    }

    fn n(&self) -> usize {
        self.line.len()
    }

    /// The same function where `x` is as `ties` has it, over the `n` variables that are left, and a number.
    fn tied(&self, ties: &[Tie], n: usize) -> (Whole, f64) {
        // `x = f + s y`
        let of = |v: usize| match ties[v] {
            Tie::Is(b) => (f64::from(b), 0.0, 0),
            Tie::To(k, turned) => (f64::from(turned), if turned { -1.0 } else { 1.0 }, k),
        };
        let (mut number, mut line) = (0.0, vec![0.0; n + 1]);
        let mut pairs: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        for (v, w) in self.line.iter().enumerate() {
            let (f, s, k) = of(v);
            number += w * f;
            line[k] += w * s;
        }
        for &(u, v, w) in &self.pairs {
            let ((f, s, a), (g, t, b)) = (of(u), of(v));
            number += w * f * g;
            line[a] += w * s * g;
            line[b] += w * f * t;
            if a == b {
                line[a] += w * s * t;
            } else if s * t != 0.0 {
                *pairs.entry((a.min(b), a.max(b))).or_default() += w * s * t;
            }
        }
        line.truncate(n);
        pairs.retain(|_, w| *w != 0.0);
        let pairs = pairs.into_iter().map(|((a, b), w)| (a, b, w)).collect();
        (Whole::new(line, pairs, self.scale, self.off), number)
    }

    /// Dense sets of variables, each variable in one: the largest first.
    fn blocks(&self, most: usize) -> Vec<Vec<usize>> {
        let n = self.n();
        let order = breadth_first(n, &|v| self.meets[v].iter().map(|t| t.0).collect());
        let mut of = vec![usize::MAX; n];
        let mut out: Vec<Vec<usize>> = Vec::new();
        for size in (3..=most).rev() {
            for &v in &order {
                if of[v] != usize::MAX {
                    continue;
                }
                let free = |w: usize| of[w] == usize::MAX;
                let near = self.meets[v].iter().map(|t| t.0).filter(|&u| free(u));
                let own = near
                    .map(|u| self.grown(v, u, most, &free))
                    .find(|own| own.len() >= size);
                if let Some(mut own) = own {
                    own.iter().for_each(|&w| of[w] = out.len());
                    own.sort_unstable();
                    out.push(own);
                }
            }
        }
        // What is left goes where it meets most, if that is more than one and there is room.
        for &v in &order {
            if of[v] != usize::MAX {
                continue;
            }
            let mut count: BTreeMap<usize, usize> = BTreeMap::new();
            for t in self.meets[v].iter().filter(|t| of[t.0] != usize::MAX) {
                *count.entry(of[t.0]).or_default() += 1;
            }
            count.retain(|&b, k| *k > 1 && out[b].len() < most);
            let best = count.iter().max_by_key(|t| (*t.1, std::cmp::Reverse(*t.0)));
            let b = best.map_or(out.len(), |t| *t.0);
            if b == out.len() {
                out.push(Vec::new());
            }
            of[v] = b;
            out[b].push(v);
            out[b].sort_unstable();
        }
        out
    }

    /// What the edge of `u` and `v` grows to: a triangle or a cycle of four, and then
    /// variables that meet about half of it.
    fn grown(&self, u: usize, v: usize, most: usize, free: &dyn Fn(usize) -> bool) -> Vec<usize> {
        let meets = |a: usize, b: usize| self.meets[a].iter().any(|t| t.0 == b);
        let mut set = vec![u, v];
        let third = (self.meets[u].iter().map(|t| t.0)).find(|&w| w != v && free(w) && meets(w, v));
        if let Some(w) = third {
            set.push(w);
        } else {
            let four = self.meets[u]
                .iter()
                .map(|t| t.0)
                .filter(|&w| w != v && free(w));
            let four = four.flat_map(|x| self.meets[x].iter().map(move |t| (x, t.0)));
            let four = { four }.find(|&(_, y)| y != u && y != v && free(y) && meets(y, v));
            let Some((x, y)) = four else {
                return set;
            };
            set.extend([x, y]);
        }
        while set.len() < most {
            let mut count: BTreeMap<usize, usize> = BTreeMap::new();
            for t in set.iter().flat_map(|&a| &self.meets[a]) {
                if free(t.0) && !set.contains(&t.0) {
                    *count.entry(t.0).or_default() += 1;
                }
            }
            let next = count.iter().max_by_key(|t| (*t.1, std::cmp::Reverse(*t.0)));
            match next {
                Some((&w, &k)) if k >= 2 && 2 * k + 2 >= set.len() => set.push(w),
                _ => break,
            }
        }
        set
    }

    fn value(&self, x: &[bool]) -> f64 {
        let line: f64 = self.line.iter().zip(x).filter(|t| *t.1).map(|t| t.0).sum();
        let pairs = self.pairs.iter().filter(|t| x[t.0] && x[t.1]);
        line + pairs.map(|t| t.2).sum::<f64>()
    }
}

/// Strips that cover the graph.
struct Cover {
    strips: Vec<Strip>,
    /// Where each begins in a vector over all of them.
    at: Vec<usize>,
    size: usize,
    /// The strips with a cell, and where its states begin there.
    of_cell: Vec<Vec<(usize, usize)>>,
    /// What the states of each cell cost, and where a cell begins.
    own: Vec<f64>,
    cell_at: Vec<usize>,
}

impl Cover {
    fn of(
        whole: &Whole,
        blocks: &[Vec<usize>],
        layers: &[Vec<usize>; 2],
        cells: &mut Cells,
        width: usize,
    ) -> Option<Self> {
        let mut strips: Vec<Strip> = Vec::new();
        for (own, other) in [(0, 1), (1, 0)] {
            let (lay, along) = (&layers[own], &layers[other]);
            let most = lay.iter().copied().max()?;
            let mut end = 0;
            let mut a = 0;
            while a <= most && end <= most {
                let mut kept = None;
                let mut to = (end + 1).max(a + 1);
                while to <= most + 1 {
                    let mut set: Vec<usize> = (0..blocks.len())
                        .filter(|&b| (a..to).contains(&lay[b]))
                        .collect();
                    set.sort_unstable_by_key(|&b| (along[b], lay[b], b));
                    let mut seen = vec![false; whole.n()];
                    let all = set.iter().flat_map(|&b| blocks[b].iter().copied());
                    let inside: Vec<usize> = all
                        .filter(|&v| !std::mem::replace(&mut seen[v], true))
                        .collect();
                    match Strip::of(whole, cells, &inside, width) {
                        Some(s) => kept = Some((s, to)),
                        None => break,
                    }
                    to += 1;
                }
                if let Some((s, to)) = kept {
                    strips.push(s);
                    end = to;
                }
                a += 1;
            }
        }
        let mut of_cell = vec![Vec::new(); cells.of.len()];
        let (mut at, mut size) = (Vec::with_capacity(strips.len()), 0);
        for (a, s) in strips.iter().enumerate() {
            at.push(size);
            size += s.size;
            for (&c, &from) in s.cells.iter().zip(&s.at) {
                of_cell[c].push((a, from));
            }
        }
        let (mut cell_at, mut entries) = (Vec::with_capacity(cells.of.len()), 0);
        for c in &cells.of {
            cell_at.push(entries);
            entries += 1usize << c.len();
        }
        // Each cost goes to the cell that most strips have.
        let mut own = vec![0.0; entries];
        let best = |u: usize, v: usize| {
            let with = cells.with[u]
                .iter()
                .copied()
                .filter(|&c| cells.of[c].contains(&v));
            with.max_by_key(|&c| (of_cell[c].len(), c))
                .filter(|&c| !of_cell[c].is_empty())
        };
        let mut add = |u: usize, v: usize, w: f64| -> Option<()> {
            let c = best(u, v)?;
            let bit = |w: usize| {
                cells.of[c]
                    .iter()
                    .position(|&x| x == w)
                    .map_or(0, |k| 1usize << k)
            };
            let both = bit(u) | bit(v);
            for (s, to) in own[cell_at[c]..][..1 << cells.of[c].len()]
                .iter_mut()
                .enumerate()
            {
                if s & both == both {
                    *to += w;
                }
            }
            Some(())
        };
        for &(u, v, w) in &whole.pairs {
            add(u, v, w)?;
        }
        for (v, &w) in whole.line.iter().enumerate() {
            add(v, v, w)?;
        }
        Some(Cover {
            strips,
            at,
            size,
            of_cell,
            own,
            cell_at,
        })
    }

    /// Take from each entry its mean over the strips with its cell.
    fn centre(&self, x: &mut [f64]) {
        for (c, with) in self.of_cell.iter().enumerate() {
            if with.is_empty() {
                continue;
            }
            let end = self.cell_at.get(c + 1).copied().unwrap_or(self.own.len());
            for s in 0..end - self.cell_at[c] {
                let mean = with
                    .iter()
                    .map(|&(a, from)| x[self.at[a] + from + s])
                    .sum::<f64>()
                    / with.len() as f64;
                with.iter()
                    .for_each(|&(a, from)| x[self.at[a] + from + s] -= mean);
            }
        }
    }
}

/// The best point known, and its value in whole numbers.
type Point = (f64, Vec<bool>);

/// The least values of parts that add up to the function.
struct Proof {
    bound: f64,
    ruled_out: usize,
}

/// A step of the quasi-Newton method, the change of the slope, and their product.
type Pair = (Vec<f64>, Vec<f64>, f64);

struct Climb<'a> {
    whole: &'a Whole,
    cover: &'a Cover,
    threads: usize,
    /// What the strips have traded, in units of [`Whole::mean`].
    trade: Vec<f64>,
    /// The states that a better point may have, as in [`Cover::own`].
    open: &'a mut Vec<bool>,
    deadline: Option<Instant>,
    sweeps: usize,
    /// The chance of each state in each strip, at the last point.
    chance: Vec<f64>,
}

impl Climb<'_> {
    /// The soft least value, and its slope.
    fn soft(&mut self, trade: &[f64], t: f64) -> (f64, Vec<f64>) {
        let (cover, whole) = (self.cover, self.whole);
        let open = &*self.open;
        let found = spread(self.threads, cover.strips.len(), |a, on: &mut Bench| {
            let s = &cover.strips[a];
            let own = &trade[cover.at[a]..][..s.size];
            let mut costs = vec![0.0; s.size];
            let mut least = 0.0;
            for (k, (&c, &from)) in s.cells.iter().zip(&s.at).enumerate() {
                let end = s.at.get(k + 1).copied().unwrap_or(s.size);
                let by = 1.0 / (whole.mean * cover.of_cell[c].len() as f64);
                let to = &mut costs[from..end];
                let mut low = f64::INFINITY;
                for (i, v) in to.iter_mut().enumerate() {
                    *v = if open[cover.cell_at[c] + i] {
                        cover.own[cover.cell_at[c] + i] * by + own[from + i]
                    } else {
                        f64::INFINITY
                    };
                    low = if *v < low { *v } else { low };
                }
                if low == f64::INFINITY {
                    low = 0.0;
                }
                least += low;
                to.iter_mut().for_each(|v| *v = (-(*v - low) / t).exp());
            }
            let mut out = vec![0.0; s.size];
            let log = s.sum(&costs, t < FINE, &mut out, on);
            for (k, &from) in s.at.iter().enumerate() {
                let end = s.at.get(k + 1).copied().unwrap_or(s.size);
                let to = &mut out[from..end];
                let sum: f64 = to.iter().sum();
                if sum > 0.0 {
                    to.iter_mut().for_each(|v| *v /= sum);
                }
            }
            (least - t * log, out)
        });
        self.sweeps += 1;
        let value = found.iter().map(|f| f.0).sum();
        let mut slope = Vec::with_capacity(cover.size);
        found.iter().for_each(|f| slope.extend_from_slice(&f.1));
        self.chance.clone_from(&slope);
        cover.centre(&mut slope);
        (value, slope)
    }

    fn over(&self) -> bool {
        clock::over(self.deadline) || clock::raised()
    }

    /// Climb at `t`; `missing` is how far the bound is from where it should be, in whole numbers.
    /// Returns whether `t` is large enough for numbers of this size.
    fn climb(&mut self, t: f64, missing: f64) -> bool {
        let mut kept: VecDeque<Pair> = VecDeque::new();
        let dot = |a: &[f64], b: &[f64]| -> f64 {
            let mut s = [0.0; 4];
            for (a, b) in a.chunks(4).zip(b.chunks(4)) {
                for ((s, a), b) in s.iter_mut().zip(a).zip(b) {
                    *s += a * b;
                }
            }
            s[0] + s[1] + s[2] + s[3]
        };
        let at = self.trade.clone();
        let (mut value, mut slope) = self.soft(&at, t);
        if !value.is_finite() {
            return false;
        }
        let mut path = Vec::with_capacity(STEPS);
        for _ in 0..STEPS {
            if self.over() {
                return true;
            }
            // upwards: `way` is the slope times an estimate of the curvature
            let mut way = slope.clone();
            let mut by = Vec::with_capacity(kept.len());
            for (s, y, sy) in kept.iter().rev() {
                let a = dot(s, &way) / sy;
                way.iter_mut().zip(y).for_each(|(w, y)| *w -= a * y);
                by.push(a);
            }
            let size = kept.back().map_or(0.5 * t, |(_, y, sy)| sy / dot(y, y));
            way.iter_mut().for_each(|w| *w *= size);
            for ((s, y, sy), a) in kept.iter().zip(by.iter().rev()) {
                let b = dot(y, &way) / sy;
                way.iter_mut().zip(s).for_each(|(w, s)| *w += (a - b) * s);
            }
            let rise = dot(&slope, &way);
            let mut step = 1.0;
            let next = loop {
                let to: Vec<f64> = self
                    .trade
                    .iter()
                    .zip(&way)
                    .map(|(x, w)| x + step * w)
                    .collect();
                let (v, g) = self.soft(&to, t);
                if v.is_finite() && v >= value + 1e-4 * step * rise {
                    break Some((to, v, g));
                }
                step *= 0.5;
                if step < 1e-3 || self.over() {
                    break None;
                }
            };
            let Some((to, v, g)) = next else {
                return true;
            };
            let s: Vec<f64> = to.iter().zip(&self.trade).map(|(a, b)| a - b).collect();
            let y: Vec<f64> = slope.iter().zip(&g).map(|(a, b)| a - b).collect();
            let sy = dot(&s, &y);
            if sy > 1e-14 {
                kept.push_back((s, y, sy));
                if kept.len() > MEMORY {
                    kept.pop_front();
                }
            }
            (self.trade, value, slope) = (to, v, g);
            path.push(value);
            let slow = SLOW * missing / self.whole.mean;
            if path.len() > LOOK && value - path[path.len() - 1 - LOOK] < slow {
                return true;
            }
        }
        true
    }

    /// The bound in whole numbers, and the states that no point below `goal` or at it can have.
    fn prove(&mut self, goal: f64) -> Option<Proof> {
        let (cover, whole) = (self.cover, self.whole);
        // The parts: what the first strip with a cell has is what the others leave.
        let mut costs = vec![0.0; cover.size];
        for (c, with) in cover.of_cell.iter().enumerate() {
            let Some((&(first, from), others)) = with.split_first() else {
                continue;
            };
            let base = cover.cell_at[c];
            let end = cover.cell_at.get(c + 1).copied().unwrap_or(cover.own.len());
            for s in 0..end - base {
                let share = (cover.own[base + s] / with.len() as f64).round();
                let mut rest = cover.own[base + s];
                let open = self.open[base + s];
                for &(a, from) in others {
                    let k = cover.at[a] + from + s;
                    let v = share + (self.trade[k] * whole.mean).round();
                    rest -= v;
                    costs[k] = if open { v } else { f64::INFINITY };
                }
                costs[cover.at[first] + from + s] = if open { rest } else { f64::INFINITY };
            }
        }
        // No sum may reach 2^53.
        let most = |a: usize| -> f64 {
            let s = &cover.strips[a];
            let costs = &costs[cover.at[a]..][..s.size];
            let of = |k: usize| &costs[s.at[k]..s.at.get(k + 1).copied().unwrap_or(s.size)];
            let size = |k: usize| {
                of(k)
                    .iter()
                    .filter(|v| v.is_finite())
                    .fold(0.0, |m, v| v.abs().max(m))
            };
            (0..s.at.len()).map(size).sum()
        };
        let sizes: f64 = (0..cover.strips.len()).map(most).sum();
        if !(sizes < 2f64.powi(50)) {
            return None;
        }
        let found = spread(self.threads, cover.strips.len(), |a, on: &mut Bench| {
            let s = &cover.strips[a];
            let mut out = vec![0.0; s.size];
            let least = s.min(&costs[cover.at[a]..][..s.size], &mut out, on);
            (least, out)
        });
        let bound: f64 = found.iter().map(|f| f.0).sum();
        let mut ruled_out = 0;
        if bound < f64::INFINITY {
            for (c, with) in cover.of_cell.iter().enumerate() {
                let base = cover.cell_at[c];
                let end = cover.cell_at.get(c + 1).copied().unwrap_or(cover.own.len());
                for s in 0..if with.is_empty() { 0 } else { end - base } {
                    let more: f64 = with
                        .iter()
                        .map(|&(a, from)| found[a].1[from + s] - found[a].0)
                        .sum();
                    if self.open[base + s] && bound + more > goal {
                        self.open[base + s] = false;
                        ruled_out += 1;
                    }
                }
            }
        }
        Some(Proof { bound, ruled_out })
    }

    /// How likely each variable is 1, as the strips see it.
    fn chances(&self, n: usize) -> Vec<f64> {
        let (mut sum, mut count) = (vec![0.0; n], vec![0.0f64; n]);
        for (a, s) in self.cover.strips.iter().enumerate() {
            let own = &self.chance[self.cover.at[a]..][..s.size];
            for (&v, &[k, place]) in s.inside.iter().zip(&s.place) {
                let end = s.at.get(k + 1).copied().unwrap_or(s.size);
                let ones = own[s.at[k]..end]
                    .iter()
                    .enumerate()
                    .filter(|t| t.0 >> place & 1 == 1);
                sum[v] += ones.map(|t| t.1).sum::<f64>();
                count[v] += 1.0;
            }
        }
        sum.iter()
            .zip(&count)
            .map(|(s, c)| s / c.max(1.0))
            .collect()
    }
}

/// A search for a good point, strip by strip.
struct Seek<'a> {
    whole: &'a Whole,
    cover: &'a Cover,
    /// The strips that have a variable or one that it meets.
    near: Vec<Vec<usize>>,
    deadline: Option<Instant>,
}

impl<'a> Seek<'a> {
    fn new(whole: &'a Whole, cover: &'a Cover, deadline: Option<Instant>) -> Self {
        let mut near = vec![Vec::new(); whole.line.len()];
        for (a, s) in cover.strips.iter().enumerate() {
            for &v in &s.inside {
                near[v].push(a);
                whole.meets[v].iter().for_each(|t| near[t.0].push(a));
            }
        }
        for v in &mut near {
            v.sort_unstable();
            v.dedup();
        }
        Seek {
            whole,
            cover,
            near,
            deadline,
        }
    }

    /// Improve a point until no strip has a better one. Where `moved` is given, only those variables are
    /// not as such a search left them.
    fn polish(
        &self,
        mut x: Vec<bool>,
        moved: Option<&[usize]>,
        dice: &mut Dice,
        on: &mut Bench,
    ) -> (Point, f64) {
        let (whole, cover) = (self.whole, self.cover);
        let n = cover.strips.len();
        let (mut value, mut work) = (whole.value(&x), 0.0);
        if n == 0 {
            return ((value, x), work);
        }
        let mut look = vec![moved.is_none(); n];
        for &v in moved.into_iter().flatten() {
            self.near[v].iter().for_each(|&a| look[a] = true);
        }
        let mut is_in = vec![false; x.len()];
        let mut at = dice.below(n);
        while let Some(a) = (0..n).map(|k| (at + k) % n).find(|&a| look[a]) {
            if clock::over(self.deadline) || clock::raised() {
                break;
            }
            (look[a], at) = (false, a + 1);
            let s = &cover.strips[a];
            let mut costs = vec![0.0; s.size];
            let mut add = |cell: usize, both: usize, w: f64| {
                let end = s.at.get(cell + 1).copied().unwrap_or(s.size);
                for (i, v) in costs[s.at[cell]..end].iter_mut().enumerate() {
                    if i & both == both {
                        *v += w;
                    }
                }
            };
            for (e, [cell, i, j]) in &s.edges {
                add(*cell, 1 << i | 1 << j, whole.pairs[*e].2);
            }
            s.inside.iter().for_each(|&v| is_in[v] = true);
            for (&v, &[cell, i]) in s.inside.iter().zip(&s.place) {
                let others = whole.meets[v].iter().filter(|t| !is_in[t.0] && x[t.0]);
                add(
                    cell,
                    1 << i,
                    whole.line[v] + others.map(|t| t.1).sum::<f64>(),
                );
            }
            s.inside.iter().for_each(|&v| is_in[v] = false);
            work += s.work();
            let Some(own) = s.point(&costs, on, dice) else {
                break;
            };
            let old: Vec<bool> = s.inside.iter().map(|&v| x[v]).collect();
            s.inside.iter().zip(&own).for_each(|(&v, &to)| x[v] = to);
            let now = whole.value(&x);
            if now < value {
                value = now;
                for (&v, _) in s
                    .inside
                    .iter()
                    .zip(old.iter().zip(&own))
                    .filter(|t| t.1 .0 != t.1 .1)
                {
                    self.near[v]
                        .iter()
                        .filter(|&&b| b != a)
                        .for_each(|&b| look[b] = true);
                }
            }
        }
        ((value, x), work)
    }

    /// Improve all of `from`.
    fn all(&self, from: &[Vec<bool>], threads: usize, dice: &mut Dice) -> Vec<Point> {
        let seed = dice.0;
        dice.below(2);
        spread(threads, from.len(), |k, on: &mut Bench| {
            let x = from[k].clone();
            self.polish(x, None, &mut Dice::from(seed, k), on).0
        })
    }

    /// A part of one point goes into another one, which is then improved, until [`IDLE`] rounds in a row
    /// find no better one or the strips come to `most` entries.
    fn cross(&self, pool: &mut [Point], threads: usize, most: f64, dice: &mut Dice) {
        let (n, size) = (self.whole.n(), pool.len());
        let (mut idle, mut work) = (0, 0.0);
        let least = |pool: &[Point]| pool.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let (mut best, mut turn) = (least(pool), 0);
        while idle < IDLE
            && work < most
            && size > 1
            // All variables may be settled.
            && n > 0
            && !clock::over(self.deadline)
            && !clock::raised()
        {
            let (seed, from) = (dice.0, &*pool);
            let found = spread(threads, size.min(ROUND), |k, on: &mut Bench| {
                let mut dice = Dice::from(seed, k);
                let a = (turn + k) % size;
                let b = (a + 1 + dice.below(size - 1)) % size;
                let part = self.region(PARTS[dice.below(PARTS.len())], dice.below(n));
                let mut x = from[a].1.clone();
                let thrown = dice.chance(THROWN);
                for &v in &part {
                    x[v] = if thrown {
                        dice.chance(0.5)
                    } else {
                        from[b].1[v]
                    };
                }
                let (mut p, work) = self.polish(x, Some(&part), &mut dice, on);
                self.take(&mut p, &from[a].1, &mut dice);
                (a, p, work)
            });
            for (a, p, entries) in found {
                work += entries;
                if p.0 <= pool[a].0 {
                    pool[a] = p;
                }
            }
            (turn, idle) = ((turn + ROUND) % size, idle + 1);
            let now = least(pool);
            if now < best {
                (best, idle) = (now, 0);
            }
            dice.below(2);
        }
    }

    /// Take from `y` all that makes `x` better: where the two differ, each connected part changes the
    /// value on its own. Returns whether it is better than before.
    fn take(&self, x: &mut Point, y: &[bool], dice: &mut Dice) -> bool {
        let whole = self.whole;
        let mut open: Vec<bool> = x.1.iter().zip(y).map(|(a, b)| a != b).collect();
        let mut better = false;
        for v in 0..y.len() {
            if !open[v] {
                continue;
            }
            let (mut part, mut k) = (vec![v], 0);
            open[v] = false;
            while k < part.len() {
                for t in &whole.meets[part[k]] {
                    if std::mem::replace(&mut open[t.0], false) {
                        part.push(t.0);
                    }
                }
                k += 1;
            }
            let one = |b: bool| f64::from(b);
            let mut change = 0.0;
            for &v in &part {
                change += whole.line[v] * (one(y[v]) - one(x.1[v]));
                for &(u, w) in &whole.meets[v] {
                    // An edge inside the part is met from both of its ends.
                    let inside = x.1[u] != y[u] && part.len() > 1 && part.contains(&u);
                    let own = w * (one(y[u] && y[v]) - one(x.1[u] && x.1[v]));
                    change += if inside {
                        0.5 * own
                    } else if x.1[u] == y[u] {
                        own
                    } else {
                        0.0
                    };
                }
            }
            if change < 0.0 || (change == 0.0 && dice.below(2) == 0) {
                part.iter().for_each(|&v| x.1[v] = y[v]);
                better |= change < 0.0;
            }
        }
        if better {
            x.0 = whole.value(&x.1);
        }
        better
    }

    /// The variables next to `first`, about one in `part` of all.
    fn region(&self, part: usize, first: usize) -> Vec<usize> {
        let n = self.whole.line.len();
        let mut own = vec![first];
        let mut seen = vec![false; n];
        seen[own[0]] = true;
        let mut k = 0;
        while k < own.len() && own.len() < n / part {
            for t in &self.whole.meets[own[k]] {
                if !std::mem::replace(&mut seen[t.0], true) {
                    own.push(t.0);
                }
            }
            k += 1;
        }
        own
    }
}

/// Put `p` in place of the worst one, if it is better and new.
fn join(pool: &mut Vec<Point>, p: Point) {
    if pool.iter().any(|q| q.0 == p.0 && q.1 == p.1) {
        return;
    }
    if pool.len() < POOL {
        pool.push(p);
        return;
    }
    let worst = pool.iter_mut().max_by(|a, b| a.0.total_cmp(&b.0));
    if let Some(q) = worst.filter(|q| q.0 > p.0) {
        *q = p;
    }
}

/// The ties that all open states of each cell agree on, and how many variables are left, or `None` if
/// nothing is open.
fn settled(n: usize, cover: &Cover, cells: &Cells, open: &[bool]) -> Option<(Vec<Tie>, usize)> {
    // Each variable points to another one, or to `n`, which is 0, and is the same or the opposite.
    struct Roots(Vec<(usize, bool)>);
    impl Roots {
        fn of(&mut self, v: usize) -> (usize, bool) {
            let (mut at, mut turned) = (v, false);
            while self.0[at].0 != at {
                turned ^= self.0[at].1;
                at = self.0[at].0;
            }
            self.0[v] = (at, turned);
            (at, turned)
        }
        /// `u` is `v`, or its opposite if `turned`.
        fn tie(&mut self, u: usize, v: usize, turned: bool) -> bool {
            let ((a, s), (b, t)) = (self.of(u), self.of(v));
            if a == b {
                return s ^ t == turned;
            }
            let (low, high) = (a.min(b), a.max(b));
            self.0[low] = (high, s ^ t ^ turned);
            true
        }
    }
    let mut roots = Roots((0..=n).map(|v| (v, false)).collect());
    for (c, of) in cells.of.iter().enumerate().take(cover.of_cell.len()) {
        if cover.of_cell[c].is_empty() {
            continue;
        }
        let own = &open[cover.cell_at[c]..][..1 << of.len()];
        let states = || own.iter().enumerate().filter(|t| *t.1).map(|t| t.0);
        let (ones, all) = states().fold((0, usize::MAX), |(a, b), s| (a | s, b & s));
        states().next()?;
        for (i, &u) in of.iter().enumerate() {
            let (some, each) = (ones >> i & 1 == 1, all >> i & 1 == 1);
            if some == each && !roots.tie(u, n, each) {
                return None;
            }
            for (j, &v) in of.iter().enumerate().skip(i + 1) {
                let turned = |s: usize| (s >> i ^ s >> j) & 1 == 1;
                let (any, every) = (states().any(turned), states().all(turned));
                if any == every && !roots.tie(u, v, every) {
                    return None;
                }
            }
        }
    }
    let mut place = vec![None; n];
    let mut left = 0;
    let ties = (0..n).map(|v| match roots.of(v) {
        (k, turned) if k == n => Tie::Is(turned),
        (k, turned) => {
            let to = *place[k].get_or_insert_with(|| {
                left += 1;
                left - 1
            });
            Tie::To(to, turned)
        }
    });
    let ties = ties.collect();
    Some((ties, left))
}

/// The blocks of the first model and their layers.
struct Places {
    most: usize,
    blocks: Vec<Vec<usize>>,
    layers: [Vec<usize>; 2],
}

/// How long and with what a search goes on.
struct Seeking<'a> {
    most: f64,
    threads: usize,
    deadline: Option<Instant>,
    dice: &'a mut Dice,
}

/// A model that holds all points better than the best one known.
struct Smaller {
    whole: Whole,
    /// What its value leaves out.
    number: f64,
    /// What the variables of the first model are in it.
    ties: Vec<Tie>,
}

impl Smaller {
    fn of(whole: Whole) -> Self {
        Smaller {
            number: 0.0,
            ties: (0..whole.n()).map(|v| Tie::To(v, false)).collect(),
            whole,
        }
    }

    fn up(&self, x: &[bool]) -> Vec<bool> {
        let of = |t: &Tie| match *t {
            Tie::Is(b) => b,
            Tie::To(k, turned) => x[k] != turned,
        };
        self.ties.iter().map(of).collect()
    }

    fn down(&self, x: &[bool]) -> Vec<bool> {
        let mut out = vec![false; self.whole.n()];
        for (t, &v) in self.ties.iter().zip(x).rev() {
            if let Tie::To(k, turned) = *t {
                out[k] = v != turned;
            }
        }
        out
    }

    /// What is left of each of `blocks`; a variable may then be in several.
    fn blocks(&self, blocks: &[Vec<usize>]) -> Vec<Vec<usize>> {
        let of = |b: &Vec<usize>| {
            let to = b.iter().filter_map(|&v| match self.ties[v] {
                Tie::Is(_) => None,
                Tie::To(k, _) => Some(k),
            });
            let mut to: Vec<usize> = to.collect();
            to.sort_unstable();
            to.dedup();
            to
        };
        blocks.iter().map(of).collect()
    }

    /// Better points among `pool`, whose variables are those of `all`, for `most` entries of strips.
    fn search(&self, by: &Places, pool: &mut Vec<Point>, width: usize, seek: &mut Seeking) {
        let blocks = self.blocks(&by.blocks);
        let mut cells = Cells::new(&self.whole, &blocks, by.most);
        let Some(cover) = Cover::of(&self.whole, &blocks, &by.layers, &mut cells, width) else {
            return;
        };
        let search = Seek::new(&self.whole, &cover, seek.deadline);
        let from: Vec<Vec<bool>> = pool.iter().map(|p| self.down(&p.1)).collect();
        let mut own = search.all(&from, seek.threads, seek.dice);
        search.cross(&mut own, seek.threads, seek.most, seek.dice);
        for p in own {
            join(pool, (p.0 + self.number, self.up(&p.1)));
        }
    }

    /// The best of `best` and the points of this model.
    fn better(&self, pool: &[Point], best: Point) -> Point {
        match pool.iter().min_by(|a, b| a.0.total_cmp(&b.0)) {
            Some(p) if p.0 + self.number < best.0 => (p.0 + self.number, self.up(&p.1)),
            _ => best,
        }
    }

    fn tied(&self, ties: &[Tie], left: usize) -> Smaller {
        let (whole, more) = self.whole.tied(ties, left);
        let of = |t: &Tie| match *t {
            Tie::Is(b) => Tie::Is(b),
            Tie::To(k, turned) => match ties[k] {
                Tie::Is(b) => Tie::Is(b != turned),
                Tie::To(j, other) => Tie::To(j, other != turned),
            },
        };
        Smaller {
            whole,
            number: self.number + more,
            ties: self.ties.iter().map(of).collect(),
        }
    }
}

/// What the strips are made from.
struct Plan {
    case: Case,
    net: Net,
    whole: Whole,
    places: Places,
    /// The narrowest front that there are strips for.
    least: usize,
}

impl Plan {
    fn of(model: &ModelRepr, widths: &[usize]) -> Option<Self> {
        let case = Case::of(model)?;
        let net = Net::of(&case)?;
        let whole = Whole::of(&net)?;
        // Smaller blocks where the narrowest strips need them.
        let (places, least) = widths.iter().find_map(|&w| {
            [CELL, CELL / 2].into_iter().find_map(|most| {
                let blocks = whole.blocks(most);
                let layers = layers(&blocks, &whole);
                let mut cells = Cells::new(&whole, &blocks, most);
                Cover::of(&whole, &blocks, &layers, &mut cells, w)?;
                let places = Places {
                    most,
                    blocks,
                    layers,
                };
                Some((places, w))
            })
        })?;
        Some(Plan {
            case,
            net,
            whole,
            places,
            least,
        })
    }
}

/// How far `found` is open, in parts of its value.
fn gap(found: &Solution) -> f64 {
    match (found.objective, found.bound) {
        (Some(v), Some(b)) => (v - b).abs() / v.abs().max(1e-9),
        _ => f64::INFINITY,
    }
}

/// Solve `model`, if it is such a function and its graph has strips, from `start`: by narrow strips, by
/// `tree` for a while, by wide strips, and by `tree` again. Narrow strips take seconds and say whether
/// wide ones can do it, which take minutes.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    start: &CheckedPoint,
    tree: &dyn Fn(&SolveOptions) -> Result<Solution, BuildRefusal>,
) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.strips || hooked {
        return None;
    }
    let (started, sense) = (Instant::now(), model.objective_sense);
    let plan = Plan::of(model, &WIDTHS)?;
    let left = || (opts.time_limit).map_or(Duration::MAX, |t| t.saturating_sub(started.elapsed()));
    // Whether that is all, as it is closed or there is no time left.
    let done = |found: &mut Solution| {
        if found.status == SolveStatus::Unresolved && left().is_zero() {
            found.status = SolveStatus::TimeLimit;
        }
        found.status != SolveStatus::Unresolved
    };
    let mut found = crate::with_point(crate::unstarted(model, opts), start, sense);
    (found.method, found.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    let (narrow, wide) = WIDTHS.split_at(1);
    if narrow.contains(&plan.least) {
        found = by_strips(model, opts, start, &plan, narrow, Some(FAR))?;
        if done(&mut found) {
            return Some(found);
        }
    }
    if !narrow.contains(&plan.least) || gap(&found) < NEAR {
        let took = started.elapsed();
        if opts.time_limit.is_some() {
            found = crate::then_search(found, opts, started, sense, |rest| {
                let mut some = rest.clone();
                some.time_limit = Some(clock::budget((left() / 2).min(TREE.max(2 * took))));
                tree(&some).map(unresolved)
            });
            if done(&mut found) {
                return Some(found);
            }
        }
        // They take longer than the narrow ones did.
        if left() > took {
            found = crate::then_search(found, opts, started, sense, |rest| {
                let none = || unresolved(crate::unstarted(model, rest));
                let point = PointCheck::new(model).ok().zip(rest.start.as_ref());
                let point = point.and_then(|(mut check, x)| check.check(x).ok());
                let start = point.as_ref().unwrap_or(start);
                Ok(by_strips(model, rest, start, &plan, wide, None).unwrap_or_else(none))
            });
            if done(&mut found) {
                return Some(found);
            }
        }
    }
    Some(crate::then_search(found, opts, started, sense, tree))
}

/// `found` where its time was only a part of what there is.
fn unresolved(mut found: Solution) -> Solution {
    if found.status == SolveStatus::TimeLimit {
        found.status = SolveStatus::Unresolved;
    }
    found
}

/// The strips alone, with fronts of `widths`. It gives up where the first bound is farther than `far` from
/// the best point, in parts of its value.
fn by_strips(
    model: &ModelRepr,
    opts: &SolveOptions,
    start: &CheckedPoint,
    plan: &Plan,
    widths: &[usize],
    far: Option<f64>,
) -> Option<Solution> {
    let begun = Instant::now();
    let limit: Option<Duration> = opts.time_limit.map(clock::budget);
    let deadline = limit.and_then(|t| begun.checked_add(t));
    let Plan {
        case,
        net,
        whole,
        places,
        least,
    } = plan;
    let (least, whole) = (*least, whole.clone());
    let threads = if threads_available() {
        opts.tree_threads()
    } else {
        1
    };
    let sign = if case.maximize { -1.0 } else { 1.0 };
    let (scale, rounded_off) = (whole.scale, whole.off);
    let by = 2f64.powi(-scale);

    // Rounding each coefficient to a multiple of the unit changes no value by more than `off`.
    let (unit, off) = match net.unit() {
        Some((u, off)) => (u.to_f64()?, off.to_f64()?.next_up()),
        None => (0.0, 0.0),
    };
    let tolerance = |value: f64| 0.9 * opts.abs_gap.max(opts.rel_gap * value.abs());
    let number = net.number.to_f64()?;
    // By how much a point has to be better, and what is then proved below the best one.
    let margin = |best: f64| {
        let t = tolerance(best * by + number);
        if unit - 2.0 * off > t {
            (unit - 2.0 * off, 2.0 * off)
        } else {
            (t, t)
        }
    };
    let goal = |best: f64| {
        let m = (margin(best).0 * 2f64.powi(scale)).next_down();
        (best - m + 2.0 * rounded_off).ceil() + 1.0
    };
    // A bound of the function for one in whole numbers.
    let real = |v: f64| {
        let low = (v - rounded_off).next_down() * by;
        let sum = low + number;
        sum - 4.0 * U * (low.abs() + number.abs())
    };

    let mut best: Point = {
        let x: Vec<bool> = (net.column.iter().map(|&j| start.x[j] != case.ends[j].0)).collect();
        let turned = net.fixed.is_some_and(|j| start.x[j] != case.ends[j].0);
        let x: Vec<bool> = x.into_iter().map(|v| v != turned).collect();
        (whole.value(&x), x)
    };
    let (mut bound, mut closed, mut sweeps, mut first) = (f64::NEG_INFINITY, false, 0, true);
    let mut pooled = vec![best.1.clone()];
    let mut fresh = true;
    let mut now = Smaller::of(whole);
    'models: loop {
        let here = Places {
            most: places.most,
            blocks: now.blocks(&places.blocks),
            layers: places.layers.clone(),
        };
        let mut cells = Cells::new(&now.whole, &here.blocks, here.most);
        let mut open: Vec<bool> = Vec::new();
        let mut next: Option<(Vec<Tie>, usize)> = None;
        let mut fewer: Option<(Vec<Tie>, usize)> = None;
        let n = now.whole.n();
        let mut dice = Dice::from(0x2545_F491_4F6C_DD1D, sweeps);
        let mut pool: Vec<Point> = (pooled.iter().map(|x| now.down(x)))
            .map(|x| (now.whole.value(&x), x))
            .collect();
        // Points are improved on the narrowest strips.
        let Some(narrow) = Cover::of(&now.whole, &here.blocks, &here.layers, &mut cells, least)
        else {
            break;
        };
        for &width in widths {
            let made = (width != least)
                .then(|| Cover::of(&now.whole, &here.blocks, &here.layers, &mut cells, width));
            let cover = match &made {
                None => &narrow,
                Some(Some(cover)) => cover,
                Some(None) => continue,
            };
            let of_all: f64 = cover.strips.iter().map(Strip::work).sum();
            if let Some(log) = &opts.log {
                log.line(&format!(
                    "{} strips with a front of {width} of {} variables, {} cells, {of_all:.2e} entries",
                    cover.strips.len(),
                    now.whole.n(),
                    cover.of_cell.iter().filter(|w| !w.is_empty()).count()
                ));
            }
            open.resize(cover.own.len(), true);
            let search = Seek::new(&now.whole, &narrow, deadline);
            let strong = Seek::new(&now.whole, cover, deadline);
            first = false;
            let mut climb = Climb {
                whole: &now.whole,
                cover,
                threads,
                trade: vec![0.0; cover.size],
                open: &mut open,
                deadline,
                sweeps: 0,
                chance: Vec::new(),
            };
            let (mut t, mut stale, mut warmer) = (WARM, 0, 0.0f64);
            let mut missing = match climb.prove(goal(best.0) - now.number) {
                Some(p) => (goal(best.0) - now.number - p.bound).max(0.0),
                None => break,
            };
            loop {
                let before = climb.sweeps;
                let fits = climb.climb(t, missing);
                if let Some(far) = far.filter(|_| fresh) {
                    let Some(proof) = climb.prove(goal(best.0) - now.number) else {
                        break;
                    };
                    let low = proof.bound + now.number;
                    if (best.0 - low) * by > far * (best.0 * by + number).abs() {
                        bound = bound.max(low);
                        sweeps += climb.sweeps;
                        break 'models;
                    }
                }
                if !climb.over() {
                    let chances = climb.chances(n);
                    let rounded: Vec<Vec<bool>> = (0..ROUNDED)
                        .map(|k| match k {
                            0 => chances.iter().map(|&p| p > 0.5).collect(),
                            _ => chances.iter().map(|&p| dice.chance(p)).collect(),
                        })
                        .collect();
                    for p in strong.all(&rounded, threads, &mut dice) {
                        join(&mut pool, p);
                    }
                    if fresh {
                        let mut from: Vec<Vec<bool>> = pool.drain(..).map(|p| p.1).collect();
                        from.resize_with(POOL, || (0..n).map(|_| dice.chance(0.5)).collect());
                        pool = search.all(&from, threads, &mut dice);
                    }
                    let work = match fresh {
                        true => FIRST,
                        false => SHARE * (climb.sweeps - before) as f64 * of_all,
                    };
                    // All better points have what is settled.
                    match &fewer {
                        Some((ties, left)) if (n - left) * SOME > n && *left > 0 => {
                            let small = Smaller::of(now.whole.clone()).tied(ties, *left);
                            let mut seek = Seeking {
                                most: work,
                                threads,
                                deadline,
                                dice: &mut dice,
                            };
                            small.search(&here, &mut pool, least, &mut seek);
                        }
                        _ => search.cross(&mut pool, threads, work, &mut dice),
                    }
                }
                fresh = false;
                best = now.better(&pool, best);
                let to = goal(best.0) - now.number;
                let Some(proof) = climb.prove(to) else {
                    break;
                };
                closed = proof.bound > to;
                if !closed {
                    bound = bound.max(proof.bound + now.number);
                }
                missing = (to - proof.bound).max(0.0);
                let left = climb.open.iter().filter(|o| **o).count();
                fewer = if closed {
                    None
                } else {
                    settled(n, cover, &cells, climb.open)
                };
                closed |= fewer.is_none();
                let gone = fewer.as_ref().map_or(0, |f| n - f.1);
                if let Some(log) = &opts.log {
                    log.line(&format!(
                        "T {t:.3}: objective {:.9e} bound {:.9e}, {left} states of cells left, {gone} variables settled",
                        sign * (best.0 * by + number),
                        sign * real((proof.bound + now.number).min(best.0)),
                    ));
                }
                if closed || climb.over() {
                    sweeps += climb.sweeps;
                    break 'models;
                }
                // Where the numbers get too small, a warmer `t`.
                if !fits {
                    warmer = 1.2 * t;
                }
                let then = (t * COOL).max(COLD).max(warmer);
                stale = match then >= t && fits {
                    true if proof.ruled_out * FEW < left => stale + 1,
                    _ => 0,
                };
                t = then;
                if stale >= STALE || (n - gone) * REST < n {
                    if gone * SOME > n {
                        next = fewer.take();
                    }
                    break;
                }
            }
            sweeps += climb.sweeps;
            if next.is_some() {
                break;
            }
        }
        let Some((ties, left)) = next else {
            break;
        };
        pooled = pool.iter().map(|p| now.up(&p.1)).collect();
        now = now.tied(&ties, left);
    }
    if first {
        return None;
    }
    let ones: std::collections::HashSet<usize> = (net.column.iter().zip(&best.1))
        .filter(|t| *t.1)
        .map(|t| *t.0)
        .collect();
    let (point, _) = case.point(model, &|j| ones.contains(&j))?;
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    (out.nodes, out.solutions) = (sweeps, out.solutions + 1);
    let low = if closed {
        let value = best.0 * by + number;
        let low = value - rounded_off * by - margin(best.0).1;
        low - 4.0 * U * ((best.0 * by).abs() + number.abs())
    } else {
        real(bound)
    };
    if low.is_finite() {
        out.bound = Some(sign * low.min(sign * point.objective));
    }
    if closed {
        out.status = SolveStatus::Optimal;
    }
    (out.objective, out.x) = (Some(point.objective), Some(point.x));
    Some(out)
}

#[cfg(test)]
#[path = "strips_tests.rs"]
mod tests;
