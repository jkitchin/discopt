//! Polynomials over 0/1 variables, solved exactly by eliminating one variable after the
//! other (#2610).
//!
//! The method is bucket elimination (Dechter 1999), for such polynomials the "basic
//! algorithm" of Crama, Hansen & Jaumard (1990). It is taken where no constraint holds a
//! variable but its bounds: every variable is binary, or fixed, or bounded and in no
//! power, and then some optimum has it at an end (Rosenberg 1972). A free variable that
//! only carries the objective, as `.nl` files write one, is put back in.
//!
//! The coefficients are the exact values of the model's numbers scaled to integers, and
//! nothing can overflow, so the optimum is one without tolerances.

use crate::poly::{exact, Poly};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{Solution, SolveMethod, SolveOptions, SolveStatus};
use discopt_core::clock;
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

/// Most variables a table is over (2^24 numbers are 128 MB).
const MAX_WIDTH: usize = 24;
/// Entries of all tables together; a run of it takes some seconds.
const MAX_CELLS: u64 = 1 << 33;
/// Entries handled per second, to see before the start that the time is enough.
const CELLS_PER_SECOND: f64 = 1e9;
/// Bits for the choices made, all tables together (512 MB).
const MAX_CHOICES: u64 = 1 << 32;
/// The scaled coefficients may sum to this.
const MAX_SUM: i64 = 1 << 62;
/// The solver's infinity.
const INF: f64 = 1e20;

/// Solve `model` if it is such a polynomial and its variables meet in few enough at a
/// time; `None` leaves it to the other methods.
pub(crate) fn solve_boolean(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    let case = Case::of(model)?;
    let (terms, scale) = integers(&case.objective)?;
    let choice = least(&terms, deadline)?;
    let mut value = BigRational::zero();
    for (vars, &c) in &terms {
        if vars.iter().all(|v| choice.get(v) == Some(&true)) {
            value += BigRational::from_integer(c.into());
        }
    }
    value /= &scale;
    let mut x: Vec<f64> = (0..model.n_vars)
        .map(|j| match choice.get(&j) {
            Some(true) => case.ends[j].1,
            _ => case.ends[j].0,
        })
        .collect();
    let own = if case.maximize { -&value } else { value };
    if let Some((tau, factor)) = &case.carrier {
        x[*tau] = (&own / factor).to_f64()?;
    }
    let point = PointCheck::new(model).ok()?.check(&x).ok()?;
    let sign = if case.maximize { -1.0 } else { 1.0 };
    // Rounded to the side where it stays a bound, and shown on its own side of the point.
    let bound = (sign * own.to_f64()?).next_down();
    let bound = sign * bound.min(sign * point.objective);
    if let Some(log) = &opts.log {
        log.line(&format!(
            "solved by elimination: objective {:.9e}",
            point.objective
        ));
    }
    Some(Solution {
        method: SolveMethod::Boolean,
        status: SolveStatus::Optimal,
        objective: Some(point.objective),
        x: Some(point.x),
        bound: Some(bound),
        nodes: 0,
        rejected_points: 0,
        local_calls: 0,
        local_improvements: 0,
        local_iterations: 0,
        root_bound: None,
        root_at: None,
        infeasible_how: None,
        refuted: None,
        bound_contradicted: false,
        solutions: 1,
    })
}

struct Case {
    /// To be minimised, over one 0/1 variable per column.
    objective: Poly,
    maximize: bool,
    /// The value of each column at 0 and at 1.
    ends: Vec<(f64, f64)>,
    /// The variable that carries the objective, and its factor there.
    carrier: Option<(usize, BigRational)>,
}

impl Case {
    fn of(model: &ModelRepr) -> Option<Case> {
        if model.constraints.len() > 1 || model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let bounds = |j: usize| (model.variables[j].lb[0], model.variables[j].ub[0]);
        let plain = |j: usize| Poly::line(j, BigRational::one(), BigRational::zero());
        let maximize = model.objective_sense == ObjectiveSense::Maximize;
        let mut objective = Poly::of(model, model.objective, &plain)?;
        let mut carrier = None;
        if let Some(row) = model.constraints.first() {
            // `minimise k t + constant, a t + g <= rhs`, with nothing else on `t`.
            let mut linear = objective.0.iter().filter(|(m, _)| !m.is_empty());
            let (tau, factor) = match (linear.next(), linear.next()) {
                (Some((m, k)), None) if m.len() == 1 && m[0].1 == 1 => (m[0].0, k.clone()),
                _ => return None,
            };
            let v = &model.variables[tau];
            let free = v.lb[0] <= -INF && v.ub[0] >= INF;
            if !free || v.var_type != VarType::Continuous {
                return None;
            }
            let shift = objective.0.get(&Vec::new()).cloned();
            if shift.is_some() {
                return None;
            }
            let mut body = Poly::of(model, row.body, &plain)?;
            let a = body.0.remove(&vec![(tau, 1)])?;
            if body.0.keys().flatten().any(|t| t.0 == tau) {
                return None;
            }
            // Whether the row holds `t` from below, and whether the objective pushes it
            // down.
            let below = match row.sense {
                ConstraintSense::Eq => None,
                ConstraintSense::Le => Some(a.is_negative()),
                ConstraintSense::Ge => Some(a.is_positive()),
            };
            if below.is_some_and(|b| b != (factor.is_positive() != maximize)) {
                return None;
            }
            // `t = (rhs - g) / a` at an optimum.
            let g = Poly::constant(exact(row.rhs)?).plus(body, &-BigRational::one());
            objective = Poly::default().plus(g, &(&factor / a));
            carrier = Some((tau, factor));
        }
        let mut ends = vec![(0.0, 0.0); model.n_vars];
        let mut lines = Vec::with_capacity(model.n_vars);
        for (j, v) in model.variables.iter().enumerate() {
            let (l, u) = bounds(j);
            let whole = v.var_type != VarType::Continuous;
            let (l, u) = match v.var_type {
                VarType::Binary => (l.max(0.0).ceil(), u.min(1.0).floor()),
                VarType::Integer => (l.ceil(), u.floor()),
                VarType::Continuous => (l, u),
            };
            if carrier.as_ref().is_some_and(|c| c.0 == j) {
                lines.push(Poly::default());
                continue;
            }
            if !(l <= u && l > -INF && u < INF) || (whole && u - l > 1.0) {
                return None;
            }
            // A power is written out at the two ends; between them it is not linear.
            let bent = |m: &Vec<(usize, u32)>| m.iter().any(|&(k, p)| k == j && p > 1);
            if !whole && l != u && objective.0.keys().any(bent) {
                return None;
            }
            ends[j] = (l, u);
            let (low, high) = (exact(l)?, exact(u)?);
            lines.push(Poly::line(j, high - &low, low));
        }
        let mut out = Poly::default();
        let mut work = 0;
        let sign = match maximize {
            true => -BigRational::one(),
            false => BigRational::one(),
        };
        for (m, c) in &objective.0 {
            let mut term = Poly::constant(c * &sign);
            for &(j, p) in m {
                for _ in 0..p {
                    term = flat(term.times(&lines[j], &mut work)?);
                }
            }
            out = out.plus(term, &BigRational::one());
        }
        Some(Case {
            objective: out,
            maximize,
            ends,
            carrier,
        })
    }
}

fn flat(p: Poly) -> Poly {
    flattened(p, &|_| true)
}

/// `p` with exponent 1 on the `binary` variables, whose powers are themselves.
pub(crate) fn flattened(p: Poly, binary: &dyn Fn(usize) -> bool) -> Poly {
    let mut out = Poly::default();
    for (mut m, c) in p.0 {
        m.iter_mut().filter(|t| binary(t.0)).for_each(|t| t.1 = 1);
        out.add(m, c);
    }
    out
}

/// Coefficients by set of variables, in increasing order.
type Terms = BTreeMap<Vec<usize>, i64>;

/// `p` times a whole number that makes its coefficients whole, and that number.
fn integers(p: &Poly) -> Option<(Terms, BigRational)> {
    let mut scale = BigRational::one().to_integer();
    for c in p.0.values() {
        // The denominators are powers of two unless the model divides.
        let d = c.denom();
        let common = (&scale * d) / gcd(scale.clone(), d.clone());
        scale = common;
        if scale.bits() > 200 {
            return None;
        }
    }
    let scale = BigRational::from_integer(scale);
    let mut out = Terms::new();
    let mut sum = 0i64;
    for (m, c) in &p.0 {
        let c = (c * &scale).to_integer().to_i64()?;
        if !m.is_empty() {
            sum = sum.checked_add(c.checked_abs()?)?;
        }
        out.insert(m.iter().map(|t| t.0).collect(), c);
    }
    // The constant takes part in no sum of a table.
    (sum < MAX_SUM).then_some((out, scale))
}

fn gcd<T: Clone + Zero + std::ops::Rem<Output = T>>(mut a: T, mut b: T) -> T {
    while !b.is_zero() {
        (a, b) = (b.clone(), a % b);
    }
    a
}

/// A function of the variables `of`, bit `k` of the index being the value of `of[k]`.
struct Table {
    of: Vec<usize>,
    cells: Vec<i64>,
}

/// The variables in the order they go, and with whom each met when it did.
type Order = Vec<(usize, Vec<usize>)>;

/// An optimal 0/1 value of each variable, or `None` when it would take too much.
fn least(terms: &Terms, deadline: Option<Instant>) -> Option<HashMap<usize, bool>> {
    let mut meets: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for vars in terms.keys() {
        for &v in vars {
            let set = meets.entry(v).or_default();
            set.extend(vars.iter().copied().filter(|&w| w != v));
        }
    }
    // Where flipping every variable changes nothing, one of them may be 0.
    let whole = meets.clone();
    let mut terms = std::borrow::Cow::Borrowed(terms);
    let mut choice = HashMap::new();
    if unchanged_by_flipping(&terms) {
        let most = meets.iter().max_by_key(|(_, m)| m.len()).map(|(&v, _)| v)?;
        choice.insert(most, false);
        terms.to_mut().retain(|vars, _| !vars.contains(&most));
        meets.remove(&most);
        meets.values_mut().for_each(|m| {
            m.remove(&most);
        });
    }
    let (order, cells) = best_order(&whole, &meets, deadline)?;
    // Under `determine`, measured against the caller's whole limit, not the time left: what
    // is left depends on how fast the machine was until now.
    let left = match clock::is_deterministic() {
        true => clock::limit().map(|t| t.as_secs_f64()),
        false => deadline.map(|d| d.saturating_duration_since(Instant::now()).as_secs_f64()),
    };
    if left.is_some_and(|t| cells as f64 / CELLS_PER_SECOND > 0.5 * t) {
        return None;
    }

    let mut waiting: Vec<Option<(&Vec<usize>, i64)>> =
        terms.iter().map(|(vars, &c)| Some((vars, c))).collect();
    let mut with: HashMap<usize, Vec<usize>> = HashMap::new();
    for (k, vars) in terms.keys().enumerate() {
        vars.iter()
            .for_each(|&v| with.entry(v).or_default().push(k));
    }
    let mut tables: Vec<Table> = Vec::new();
    let mut choices: Vec<(usize, Vec<usize>, Vec<u64>)> = Vec::with_capacity(order.len());
    for (v, others) in order {
        if clock::over(deadline) {
            return None;
        }
        let size = 1usize << others.len();
        let at = |w: usize| others.binary_search(&w).expect("it met this one");
        // The monomials of `v`, as a function of the others where `v` is 1.
        let mut one = vec![0i64; size];
        for k in &with[&v] {
            if let Some((vars, c)) = waiting[*k].take() {
                let on = vars.iter().filter(|&&w| w != v).map(|&w| 1usize << at(w));
                one[on.sum::<usize>()] += c;
            }
        }
        for bit in 0..others.len() {
            for block in one.chunks_mut(2 << bit) {
                let (off, on) = block.split_at_mut(1 << bit);
                on.iter_mut().zip(off).for_each(|(a, b)| *a += *b);
            }
        }
        let mut zero = vec![0i64; size];
        let (mine, rest): (Vec<Table>, Vec<Table>) =
            tables.into_iter().partition(|t| t.of.contains(&v));
        tables = rest;
        for t in mine {
            let place = |k: usize| others.binary_search(&t.of[k]).ok();
            let bits: Vec<(usize, usize)> = (0..t.of.len())
                .filter_map(|k| Some((place(k)?, 1 << k)))
                .collect();
            let own = 1usize << t.of.iter().position(|&w| w == v).expect("partitioned");
            // The index into `t` from the two halves of the index here.
            let half = others.len().div_ceil(2);
            let part = |from: usize, count: usize| -> Vec<usize> {
                (0..1usize << count)
                    .map(|i| {
                        let on = bits.iter().filter(|(p, _)| {
                            *p >= from && *p < from + count && i >> (p - from) & 1 == 1
                        });
                        on.map(|b| b.1).sum()
                    })
                    .collect()
            };
            let (low, high) = (part(0, half), part(half, others.len() - half));
            for (i, (z, o)) in zero.iter_mut().zip(&mut one).enumerate() {
                let k = low[i & (low.len() - 1)] | high[i >> half];
                *z += t.cells[k];
                *o += t.cells[k | own];
            }
        }
        let mut picked = vec![0u64; size.div_ceil(64)];
        for (i, (z, o)) in zero.iter_mut().zip(&one).enumerate() {
            if *o < *z {
                *z = *o;
                picked[i / 64] |= 1 << (i % 64);
            }
        }
        if !others.is_empty() {
            tables.push(Table {
                of: others.clone(),
                cells: zero,
            });
        }
        choices.push((v, others, picked));
    }
    for (v, others, picked) in choices.into_iter().rev() {
        let on = others.iter().enumerate().filter(|(_, w)| choice[*w]);
        let i: usize = on.map(|(k, _)| 1usize << k).sum();
        choice.insert(v, picked[i / 64] >> (i % 64) & 1 == 1);
    }
    Some(choice)
}

/// Whom each variable meets in a monomial.
type Graph = BTreeMap<usize, BTreeSet<usize>>;
/// Variables of a lower rank go first.
type Ranks = HashMap<usize, usize>;

/// The order with the fewest entries in its tables among greedy ones and ones that go
/// through the graph from one end to the other. Where it is long and thin, as a tournament of
/// many rounds, the latter meet about one layer at a time and a greedy order wanders.
///
/// The ends are looked for in `whole`, the graph before a variable was fixed: those that
/// variable met have one less to meet now, and look like an end. The layered orders are after `_choose_order` in `python/discopt/_boolean_elimination.py`.
fn best_order(whole: &Graph, meets: &Graph, deadline: Option<Instant>) -> Option<(Order, u64)> {
    let backwards = |ranks: &Ranks| -> Ranks {
        let last = ranks.values().max().copied().unwrap_or(0);
        ranks.iter().map(|(&v, &k)| (v, last - k)).collect()
    };
    let (walk, layers) = (breadth_first(whole), layers(whole));
    let (walk_back, layers_back) = (backwards(&walk), backwards(&layers));
    let none = Ranks::new();
    let tries = [
        (&walk, false),
        (&walk_back, false),
        (&none, true),
        (&none, false),
        (&layers, true),
        (&layers_back, true),
    ];
    let mut best: Option<(Order, u64)> = None;
    for (ranks, by_fill) in tries {
        let most = best
            .as_ref()
            .map_or(MAX_CELLS.min(MAX_CHOICES), |b| b.1 - 1);
        best = order(meets, ranks, by_fill, most, deadline).or(best);
    }
    best
}

/// The steps from the nearest of `from` to each variable that can be reached.
fn steps(meets: &Graph, from: &[usize]) -> BTreeMap<usize, usize> {
    let mut out: BTreeMap<usize, usize> = from.iter().map(|&v| (v, 0)).collect();
    let mut queue: VecDeque<usize> = from.iter().copied().collect();
    while let Some(v) = queue.pop_front() {
        let next = out[&v] + 1;
        for &w in &meets[&v] {
            out.entry(w).or_insert_with(|| {
                queue.push_back(w);
                next
            });
        }
    }
    out
}

/// The connected parts of the graph.
fn parts(meets: &Graph) -> Vec<Vec<usize>> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for &v in meets.keys() {
        if !seen.contains(&v) {
            let part: Vec<usize> = steps(meets, &[v]).into_keys().collect();
            seen.extend(part.iter().copied());
            out.push(part);
        }
    }
    out
}

/// The place of each variable in a walk in breadth from an end of its part, those that meet
/// fewer first (Cuthill and McKee 1969; the end after George and Liu 1979).
fn breadth_first(meets: &Graph) -> Ranks {
    let few = |v: &usize| (meets[v].len(), *v);
    let mut ranks = Ranks::new();
    for part in parts(meets) {
        let mut start = *part
            .iter()
            .min_by_key(|v| few(v))
            .expect("no part is empty");
        let mut depth = 0;
        for _ in 0..8 {
            let far = steps(meets, &[start]);
            let most = far.values().max().copied().unwrap_or(0);
            if most <= depth {
                break;
            }
            depth = most;
            let ends = far.iter().filter(|(_, &d)| d == most).map(|(v, _)| v);
            start = *ends.min_by_key(|v| few(v)).expect("one is the farthest");
        }
        let mut queue = VecDeque::from([start]);
        ranks.insert(start, ranks.len());
        while let Some(v) = queue.pop_front() {
            let mut near: Vec<usize> = meets[&v].iter().copied().collect();
            near.sort_unstable_by_key(few);
            for w in near {
                if !ranks.contains_key(&w) {
                    ranks.insert(w, ranks.len());
                    queue.push_back(w);
                }
            }
        }
    }
    ranks
}

/// The layer of each variable: its steps from those that meet the fewest, on one side of its
/// part.
fn layers(meets: &Graph) -> Ranks {
    let (mut ranks, mut base) = (Ranks::new(), 0);
    for part in parts(meets) {
        let fewest = part.iter().map(|v| meets[v].len()).min().unwrap_or(0);
        let ends: Vec<usize> = (part.iter().copied())
            .filter(|v| meets[v].len() == fewest)
            .collect();
        let here = steps(meets, &ends[..1]);
        let other = *ends.iter().max_by_key(|v| here[v]).expect("not empty");
        let there = steps(meets, &[other]);
        let mut side: Vec<usize> = (ends.iter().copied())
            .filter(|v| here[v] < there[v])
            .collect();
        if side.is_empty() {
            side.push(ends[0]);
        }
        let found = steps(meets, &side);
        let last = found.values().max().copied().unwrap_or(0);
        ranks.extend(found.into_iter().map(|(v, k)| (v, base + k)));
        base += last + 1;
    }
    ranks
}

/// An order of elimination and the entries of all its tables: by `ranks`, and among equals
/// always the variable that adds the fewest pairs, or that meets the fewest. `None` with more
/// than `most` entries or a table that is too wide.
fn order(
    meets: &Graph,
    ranks: &Ranks,
    by_fill: bool,
    most: u64,
    deadline: Option<Instant>,
) -> Option<(Order, u64)> {
    let mut meets = meets.clone();
    let cost = |meets: &Graph, v: usize| {
        let near = &meets[&v];
        let rank = ranks.get(&v).copied().unwrap_or(0);
        // Past the width it cannot go anyway.
        if !by_fill || near.len() > MAX_WIDTH {
            return (rank, near.len() * near.len(), near.len());
        }
        let missing = near.iter().map(|w| near.difference(&meets[w]).count() - 1);
        (rank, missing.sum(), near.len())
    };
    let mut queue: BTreeSet<((usize, usize, usize), usize)> =
        meets.keys().map(|&v| (cost(&meets, v), v)).collect();
    let mut known: HashMap<usize, _> = queue.iter().map(|&(c, v)| (v, c)).collect();
    let (mut out, mut cells) = (Order::new(), 0u64);
    while let Some((_, v)) = queue.pop_first() {
        let near = meets.remove(&v).expect("in the queue");
        if near.len() > MAX_WIDTH || clock::over(deadline) {
            return None;
        }
        cells += (1u64 << near.len()) * (near.len() as u64 + 2);
        if cells > most {
            return None;
        }
        let mut stale = near.clone();
        for &w in &near {
            let set = meets.get_mut(&w).expect("it meets v");
            set.remove(&v);
            set.extend(near.iter().copied().filter(|&u| u != w));
            if by_fill {
                stale.extend(set.iter().copied());
            }
        }
        for w in stale {
            let new = cost(&meets, w);
            let old = known.insert(w, new).expect("known since the start");
            queue.remove(&(old, w));
            queue.insert((new, w));
        }
        out.push((v, near.into_iter().collect()));
    }
    Some((out, cells))
}

/// Whether `terms` has the same value at `x` and `1 - x` for every `x`.
fn unchanged_by_flipping(terms: &Terms) -> bool {
    let mut other: BTreeMap<Vec<usize>, i128> = BTreeMap::new();
    let mut work = 0u64;
    for (vars, &c) in terms {
        work += 1 << vars.len().min(40);
        if work > 5_000_000 {
            return false;
        }
        // `prod (1 - x)` is the sum over the subsets, with sign.
        for subset in 0..1u64 << vars.len() {
            let some = (vars.iter().enumerate()).filter(|(k, _)| subset >> k & 1 == 1);
            let some: Vec<usize> = some.map(|(_, &v)| v).collect();
            let sign = if some.len().is_multiple_of(2) { 1 } else { -1 };
            *other.entry(some).or_default() += sign * i128::from(c);
        }
    }
    other.retain(|_, c| *c != 0);
    let mut same = |(vars, &c): (&Vec<usize>, &i64)| {
        c == 0 || other.remove(vars).is_some_and(|o| o == i128::from(c))
    };
    terms.iter().all(&mut same) && other.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, Var};

    /// Random polynomials over all their points, by both the elimination and the model.
    #[test]
    fn agrees_with_every_point() {
        let mut state = 0x77u64;
        let mut below = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut taken = 0;
        for case in 0..80 {
            let mut m = Model::new();
            let n = 6;
            let ends: Vec<(f64, f64)> = (0..n)
                .map(|k| match k {
                    4 => (-1.5, 2.25),
                    5 => (3.0, 3.0),
                    _ => (0.0, 1.0),
                })
                .collect();
            let x: Vec<Var> = (0..n)
                .map(|k| {
                    let kind = [VarType::Binary, VarType::Continuous][usize::from(k >= 4)];
                    m.add_var(kind, ends[k].0, ends[k].1).unwrap()
                })
                .collect();
            let terms: Vec<(f64, Vec<usize>)> = (0..9)
                .map(|_| {
                    let c = below(21) as f64 / 8.0 - 1.25;
                    let some = (0..n).filter(|_| below(3) == 0).collect();
                    (c, some)
                })
                .collect();
            let square = below(n as u64 - 2) as usize; // of a binary one
            let e: Expr = terms
                .iter()
                .map(|(c, some)| some.iter().fold(Expr::from(*c), |e, &j| e * x[j]))
                .sum::<Expr>()
                + 0.5 * x[square].pow(2.0);
            let maximize = case % 2 == 0;
            let sense = match maximize {
                true => ObjectiveSense::Maximize,
                false => ObjectiveSense::Minimize,
            };
            if case % 3 == 0 {
                let t = m.add_var(VarType::Continuous, f64::NEG_INFINITY, f64::INFINITY);
                let t = t.unwrap();
                // `2 t = e`, or the side that binds.
                let (l, u) = match (case % 2 == 0, case % 4 < 2) {
                    (_, true) => (0.0, 0.0),
                    (true, _) => (f64::NEG_INFINITY, 0.0),
                    (false, _) => (0.0, f64::INFINITY),
                };
                m.add_constraint(l, 2.0 * t - e, u).unwrap();
                m.set_objective(sense, 2.0 * t).unwrap();
            } else {
                m.set_objective(sense, e).unwrap();
            }
            let mut best = f64::INFINITY;
            for mask in 0..1u32 << n {
                let at = |j: usize| {
                    if mask >> j & 1 == 1 {
                        ends[j].1
                    } else {
                        ends[j].0
                    }
                };
                let v: f64 = terms
                    .iter()
                    .map(|(c, some)| some.iter().fold(*c, |p, &j| p * at(j)))
                    .sum::<f64>()
                    + 0.5 * at(square).powi(2);
                best = best.min(if maximize { -v } else { v });
            }
            let (repr, _) = crate::kept::Kept::of(&m, None).split();
            let s = solve_boolean(&repr, &SolveOptions::default()).expect("small");
            let v = s.objective.unwrap() * if maximize { -1.0 } else { 1.0 };
            assert!((v - best).abs() < 1e-9, "{case}: {v} {best}");
            assert!((s.bound.unwrap() - s.objective.unwrap()).abs() < 1e-9);
            taken += 1;
        }
        assert_eq!(taken, 80);
    }

    /// Layers of a few variables, each meeting those of the next one only: every order gives
    /// the same value, and the one that is taken goes along the layers.
    #[test]
    fn a_long_graph_is_eliminated_along_its_length() {
        let (wide, long) = (6, 30);
        let mut meets = Graph::new();
        for k in 1..long {
            for (a, b) in (0..wide).flat_map(|a| (0..wide).map(move |b| (a, b))) {
                let (v, w) = ((k - 1) * wide + a, k * wide + b);
                meets.entry(v).or_default().insert(w);
                meets.entry(w).or_default().insert(v);
            }
        }
        assert_eq!(layers(&meets)[&(wide * (long - 1))], long - 1);
        let mut less = meets.clone();
        let mid = wide * (long / 2);
        less.remove(&mid);
        less.values_mut().for_each(|m| {
            m.remove(&mid);
        });
        let (order, cells) = best_order(&meets, &less, None).unwrap();
        assert_eq!(order.len(), wide * long - 1);
        assert!(cells < (wide * long * (2 * wide + 2)) as u64 * (1 << (2 * wide)));
        let mut all: Vec<usize> = order.into_iter().map(|(v, _)| v).collect();
        all.sort_unstable();
        assert!(all.into_iter().eq(less.into_keys()));
    }

    /// Sums that flipping does not change lose nothing by the variable that is fixed.
    #[test]
    fn a_flip_that_changes_nothing() {
        // `(x_i - x_{i+1})^2` around an odd ring, to be large.
        let mut terms = Terms::new();
        let n = 7;
        for i in 0..n {
            let j = (i + 1) % n;
            *terms.entry(vec![i]).or_default() -= 1;
            *terms.entry(vec![j]).or_default() -= 1;
            *terms.entry(vec![i.min(j), i.max(j)]).or_default() += 2;
        }
        assert!(unchanged_by_flipping(&terms));
        let x = least(&terms, None).unwrap();
        let cut = (0..n).filter(|&i| x[&i] != x[&((i + 1) % n)]).count();
        assert_eq!((x.len(), cut), (n, n - 1));
        *terms.get_mut(&vec![0]).unwrap() += 1;
        assert!(!unchanged_by_flipping(&terms));
    }

    #[test]
    fn what_is_no_such_polynomial() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, 0.0, 1.0).unwrap();
        let y = m.add_var(VarType::Integer, 0.0, 2.0).unwrap();
        let z = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
        let mut refused = |e: Expr| {
            m.set_objective(ObjectiveSense::Minimize, e).unwrap();
            let (repr, _) = crate::kept::Kept::of(&m, None).split();
            assert!(solve_boolean(&repr, &SolveOptions::default()).is_none());
        };
        refused(x * z);
        m.set_bounds(y, 0.0, 1.0).unwrap();
        let mut refused = |e: Expr| {
            m.set_objective(ObjectiveSense::Minimize, e).unwrap();
            let (repr, _) = crate::kept::Kept::of(&m, None).split();
            solve_boolean(&repr, &SolveOptions::default()).is_none()
        };
        assert!(refused(x.pow(2.0) - x));
        assert!(refused(z.exp()));
        assert!(!refused(x * z - y.pow(3.0)));
    }
}
