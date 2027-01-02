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
//!
//! What it takes is known before the start: two to the power of the variables each one meets
//! when it goes. The tables hold the smallest integers that the coefficients allow, several
//! threads fill one, and the choices are kept for a part of the order at a time ([`Plan`]).

use crate::flips::Flips;
use crate::poly::{exact, Poly};
use crate::spins;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_solve::{Solution, SolveMethod, SolveOptions, SolveStatus};
use discopt_core::clock;
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use discopt_core::parallel::threads_available;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::{AddAssign, Range};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Most variables a table is over.
const MAX_WIDTH: usize = 28;
/// Entries of all tables together.
const MAX_CELLS: u64 = 1 << 37;
/// Entries filled per second by one thread, to see before the start that the time is enough:
/// half of the 5e8 to 6.5e8 measured.
const CELLS_PER_SECOND: f64 = 3e8;
/// Bits for the choices of one part of the order (512 MB).
const MAX_CHOICES: u64 = 1 << 32;
/// Bytes of the tables and choices held at a time.
const MAX_BYTES: u64 = 3 << 30;
/// An entry's place in its table has this many low bits, looked up once for all blocks.
const BLOCK: usize = 12;
/// Tables from this size on are filled by several threads.
const SHARED: usize = 1 << 16;
/// The scaled coefficients may sum to this.
const MAX_SUM: i64 = 1 << 62;
/// Numbers read to find a point for [`spins`] to look below, and a start for other methods.
const POINT_WORK: u64 = 100_000_000;
const START_WORK: u64 = 10_000_000_000;
/// The longest search for a start.
const START_MAX: Duration = Duration::from_secs(5);
/// The solver's infinity.
const INF: f64 = 1e20;

/// What is known of such a polynomial.
pub(crate) enum Answer {
    Solved(Solution),
    /// The exact methods would take too long. The other methods start from this point.
    Start(CheckedPoint),
}

/// Solve `model` if it is such a polynomial; `None` leaves it to the other methods.
pub(crate) fn solve_boolean(model: &ModelRepr, opts: &SolveOptions) -> Option<Answer> {
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    let case = Case::of(model)?;
    let whole = integers(&case.objective);
    let point = |one: &dyn Fn(usize) -> bool| case.point(model, one);
    let found = (whole.as_ref()).and_then(|terms| least(terms, deadline, opts.tree_threads()));
    let Some(Least { choice, nodes, how }) = found else {
        // Decimal data may have no common scale. A point is as good for data nearby.
        let terms = whole.or_else(|| nearby(&case.objective))?;
        let (_, ones) = Flips::of(&terms).good_point(START_WORK, start_deadline(opts));
        let ones: HashSet<usize> = ones.into_iter().collect();
        let (start, _) = point(&|j| ones.contains(&j))?;
        if let Some(log) = &opts.log {
            log.line(&format!("a point to start from: {:.9e}", start.objective));
        }
        return Some(Answer::Start(start));
    };
    let (point, own) = point(&|j| choice.get(&j) == Some(&true))?;
    let sign = if case.maximize { -1.0 } else { 1.0 };
    // Rounded to the side where it stays a bound, and shown on its own side of the point.
    let bound = (sign * own.to_f64()?).next_down();
    let bound = sign * bound.min(sign * point.objective);
    if let Some(log) = &opts.log {
        log.line(&format!(
            "solved by {how}: objective {:.9e}",
            point.objective
        ));
    }
    Some(Answer::Solved(Solution {
        method: SolveMethod::Boolean,
        status: SolveStatus::Optimal,
        objective: Some(point.objective),
        x: Some(point.x),
        bound: Some(bound),
        nodes: usize::try_from(nodes).unwrap_or(usize::MAX),
        rejected_points: 0,
        local_calls: 0,
        local_improvements: 0,
        local_iterations: 0,
        root_bound: None,
        root_at: None,
        infeasible_how: None,
        refuted: None,
        bound_contradicted: false,
        warning: None,
        solutions: 1,
    }))
}

/// When the search for a start ends: a twentieth of the time.
fn start_deadline(opts: &SolveOptions) -> Option<Instant> {
    let time = opts.time_limit.map_or(START_MAX, |t| START_MAX.min(t / 20));
    Instant::now().checked_add(clock::budget(time))
}

pub(crate) struct Case {
    /// To be minimised, over one 0/1 variable per column.
    pub(crate) objective: Poly,
    pub(crate) maximize: bool,
    /// The value of each column at 0 and at 1.
    pub(crate) ends: Vec<(f64, f64)>,
    /// The variable that carries the objective, and its factor there.
    carrier: Option<(usize, BigRational)>,
}

impl Case {
    /// The model's point where the columns with `one` are 1, and its exact value.
    pub(crate) fn point(
        &self,
        model: &ModelRepr,
        one: &dyn Fn(usize) -> bool,
    ) -> Option<(CheckedPoint, BigRational)> {
        let there = (self.objective.0.iter()).filter(|(of, _)| of.iter().all(|t| one(t.0)));
        let value: BigRational = there.map(|(_, c)| c).sum();
        let own = if self.maximize { -value } else { value };
        let mut x: Vec<f64> = (self.ends.iter().enumerate())
            .map(|(j, ends)| if one(j) { ends.1 } else { ends.0 })
            .collect();
        if let Some((tau, factor)) = &self.carrier {
            x[*tau] = (&own / factor).to_f64()?;
        }
        Some((PointCheck::new(model).ok()?.check(&x).ok()?, own))
    }

    pub(crate) fn of(model: &ModelRepr) -> Option<Case> {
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
pub(crate) type Terms = BTreeMap<Vec<usize>, i64>;

/// `p` times a whole number that makes its coefficients whole.
fn integers(p: &Poly) -> Option<Terms> {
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
    (sum < MAX_SUM).then_some(out)
}

/// `p` times a number, rounded to whole coefficients of up to 50 bits.
fn nearby(p: &Poly) -> Option<Terms> {
    let of: Vec<(Vec<usize>, f64)> = (p.0.iter())
        .filter(|(m, _)| !m.is_empty())
        .map(|(m, c)| Some((m.iter().map(|t| t.0).collect(), c.to_f64()?)))
        .collect::<Option<_>>()?;
    let sum: f64 = of.iter().map(|(_, c)| c.abs()).sum();
    let scale = (1i64 << 50) as f64 / sum;
    scale.is_normal().then(|| {
        let round = |(m, c): (Vec<usize>, f64)| (m, (c * scale).round() as i64);
        of.into_iter().map(round).collect()
    })
}

pub(crate) fn gcd<T: Clone + Zero + std::ops::Rem<Output = T>>(mut a: T, mut b: T) -> T {
    while !b.is_zero() {
        (a, b) = (b.clone(), a % b);
    }
    a
}

/// The whole numbers a table holds.
trait Cell: Copy + Ord + Default + AddAssign + TryFrom<i64> + Into<i64> + Send + Sync {}
impl Cell for i16 {}
impl Cell for i32 {}
impl Cell for i64 {}

/// `c`, one of the coefficients whose sum chose the type.
fn cell<T: Cell>(c: i64) -> T {
    T::try_from(c).ok().expect("the sum of all fits")
}

/// A function of the variables at the places `of` in the order, increasing: bit `k` of the
/// index is the value of `of[k]`. So the one to go next is bit 0 of every table it is in.
struct Table<T> {
    of: Vec<usize>,
    cells: Vec<T>,
}

/// The variables in the order they go, and with whom each met when it did.
type Order = Vec<(usize, Vec<usize>)>;

/// An optimal 0/1 value of each variable, and what found it.
struct Least {
    choice: HashMap<usize, bool>,
    nodes: u64,
    how: &'static str,
}

/// By elimination or, where that would take too much or longer, by [`spins`]. `None` when
/// both would take too much.
fn least(terms: &Terms, deadline: Option<Instant>, threads: usize) -> Option<Least> {
    let by_signs = |other: Option<f64>| {
        let flips = Flips::of(terms);
        // Not much more than a search of a small polynomial would read.
        let half = (terms.keys().flatten().collect::<HashSet<_>>().len() / 2).min(32);
        let work = POINT_WORK.min((flips.size() as u64) << half);
        let (_, ones) = flips.good_point(work, deadline);
        let found = spins::least(terms, deadline, threads, other, &ones)?;
        Some(Least {
            choice: found.choice,
            nodes: found.nodes,
            how: "fixing signs",
        })
    };
    let mut seconds = None;
    let choice = eliminated(terms, deadline, threads, &mut |own| {
        seconds = Some(own);
        // The other one takes a moment to say what it needs.
        own < 1.0
    });
    if let Some(choice) = choice {
        return Some(Least {
            choice,
            nodes: 0,
            how: "elimination",
        });
    }
    by_signs(seconds).or_else(|| {
        seconds?;
        let choice = eliminated(terms, deadline, threads, &mut |_| true)?;
        Some(Least {
            choice,
            nodes: 0,
            how: "elimination",
        })
    })
}

/// An optimal 0/1 value of each variable by elimination, or `None` when it would take too
/// much or `go` refuses the seconds that it would take.
fn eliminated(
    terms: &Terms,
    deadline: Option<Instant>,
    threads: usize,
    go: &mut dyn FnMut(f64) -> bool,
) -> Option<HashMap<usize, bool>> {
    let mut meets: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for vars in terms.keys() {
        for &v in vars {
            let set = meets.entry(v).or_default();
            set.extend(vars.iter().copied().filter(|&w| w != v));
        }
    }
    if meets.is_empty() {
        return Some(HashMap::new()); // a constant: there is nothing to choose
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
    let (order, _) = best_order(&whole, &meets, deadline)?;
    let steps = Steps::of(&terms, order);
    let sum: i64 = steps.terms.iter().flatten().map(|t| t.1.abs()).sum();
    let bytes = match sum {
        _ if i16::try_from(sum).is_ok() => 2,
        _ if i32::try_from(sum).is_ok() => 4,
        _ => 8,
    };
    let plan = Plan::of(&steps.others, bytes)?;
    // Under `determine`, measured against the caller's whole limit, not the time left: what
    // is left depends on how fast the machine was until now.
    let left = match clock::is_deterministic() {
        true => clock::limit().map(|t| t.as_secs_f64()),
        false => deadline.map(|d| d.saturating_duration_since(Instant::now()).as_secs_f64()),
    };
    let threads = match threads > 1 && threads_available() {
        true => threads,
        false => 1,
    };
    let rate = CELLS_PER_SECOND * threads as f64;
    let seconds = plan.cells as f64 / rate;
    if left.is_some_and(|t| seconds > 0.5 * t) || !go(seconds) {
        return None;
    }
    let (best, x) = match bytes {
        2 => steps.solve::<i16>(&plan, threads, deadline),
        4 => steps.solve::<i32>(&plan, threads, deadline),
        _ => steps.solve::<i64>(&plan, threads, deadline),
    }?;
    // The point has the value that the tables gave without it.
    let own = |t: &(Vec<usize>, i64)| t.0.iter().all(|&w| x[w]).then_some(t.1);
    let reached = (steps.terms.iter().enumerate())
        .filter(|(k, _)| x[*k])
        .flat_map(|(_, t)| t.iter().filter_map(own));
    assert_eq!(best, reached.sum::<i64>(), "an optimum without its point");
    choice.extend(steps.vars.iter().copied().zip(x));
    Some(choice)
}

/// The elimination, with the variables numbered by their places in the order.
struct Steps {
    vars: Vec<usize>,
    /// With whom each meets when it goes, increasing; all go later.
    others: Vec<Vec<usize>>,
    /// The monomials that go with each, without itself.
    terms: Vec<Vec<(Vec<usize>, i64)>>,
}

impl Steps {
    fn of(terms: &Terms, order: Order) -> Steps {
        let place: HashMap<usize, usize> =
            order.iter().enumerate().map(|(k, s)| (s.0, k)).collect();
        let sorted = |vars: &[usize]| {
            let mut at: Vec<usize> = vars.iter().map(|v| place[v]).collect();
            at.sort_unstable();
            at
        };
        let mut own = vec![Vec::new(); order.len()];
        for (vars, &c) in terms.iter().filter(|(vars, _)| !vars.is_empty()) {
            let at = sorted(vars);
            own[at[0]].push((at[1..].to_vec(), c));
        }
        Steps {
            others: order.iter().map(|(_, o)| sorted(o)).collect(),
            vars: order.into_iter().map(|(v, _)| v).collect(),
            terms: own,
        }
    }

    /// The least value, and where it is taken.
    fn solve<T: Cell>(
        &self,
        plan: &Plan,
        threads: usize,
        deadline: Option<Instant>,
    ) -> Option<(i64, Vec<bool>)> {
        let mut known = vec![None; self.vars.len()];
        let mut best = 0;
        let mut kept = vec![Vec::new()];
        let Some((last, first)) = plan.parts.split_last() else {
            return Some((0, Vec::new()));
        };
        for part in first {
            let tables = kept.last().cloned().expect("one per part");
            let run = self.run::<T>(part, tables, &known, threads, deadline, false)?;
            best += run.value;
            kept.push(run.tables);
        }
        for part in plan.parts.iter().rev() {
            let tables = kept.pop().expect("one per part");
            let run = self.run::<T>(part, tables, &known, threads, deadline, true)?;
            if part == last {
                best += run.value;
            }
            for (k, others, picked) in run.choices.into_iter().rev() {
                let on = others.iter().enumerate();
                let i: usize = on
                    .filter(|(_, &w)| known[w] == Some(true))
                    .map(|(b, _)| 1usize << b)
                    .sum();
                known[k] = Some(picked[i / 64] >> (i % 64) & 1 == 1);
            }
        }
        let x: Option<Vec<bool>> = known.into_iter().collect();
        Some((best, x?))
    }

    /// Take out the variables of `part`, those that are `known` being numbers.
    fn run<T: Cell>(
        &self,
        part: &Range<usize>,
        mut tables: Vec<Arc<Table<T>>>,
        known: &[Option<bool>],
        threads: usize,
        deadline: Option<Instant>,
        choose: bool,
    ) -> Option<Run<T>> {
        let (mut value, mut choices) = (0i64, Vec::new());
        for k in part.clone() {
            if clock::over(deadline) {
                return None;
            }
            let others: Vec<usize> = (self.others[k].iter().copied())
                .filter(|&w| known[w].is_none())
                .collect();
            let (mine, rest): (Vec<_>, Vec<_>) = tables.into_iter().partition(|t| t.of[0] == k);
            tables = rest;
            let step = Step::of(&self.terms[k], &others, &mine, known);
            let mut cells = vec![T::default(); 1 << others.len()];
            let mut picked = vec![0u64; if choose { cells.len().div_ceil(64) } else { 0 }];
            step.fill(&mut cells, &mut picked, threads);
            if others.is_empty() {
                value += cells[0].into();
            } else {
                let of = others.clone();
                tables.push(Arc::new(Table { of, cells }));
            }
            if choose {
                choices.push((k, others, picked));
            }
        }
        Some(Run {
            value,
            tables,
            choices,
        })
    }
}

/// What [`Steps::run`] leaves.
struct Run<T> {
    /// Of the variables that met no other one.
    value: i64,
    tables: Vec<Arc<Table<T>>>,
    /// Each variable, those it met, and a bit for each of their values.
    choices: Vec<(usize, Vec<usize>, Vec<u64>)>,
}

/// How to come to the point as well as the value. A bit for every entry of every table can be
/// more than the tables themselves take. So the order is in parts: the first pass keeps the
/// tables at the start of each, and the second takes the parts from the last to the first and
/// keeps the bits of one. All later variables are known by then, which leaves less to do.
struct Plan {
    parts: Vec<Range<usize>>,
    /// Entries of both passes.
    cells: u64,
}

impl Plan {
    /// `None` where it takes more than [`MAX_CELLS`] or [`MAX_BYTES`].
    fn of(others: &[Vec<usize>], bytes: u64) -> Option<Plan> {
        Plan::within(others, bytes, MAX_CHOICES)
    }

    fn within(others: &[Vec<usize>], bytes: u64, choices: u64) -> Option<Plan> {
        let size = |k: usize| 1u64 << others[k].len();
        let mut parts = Vec::new();
        let (mut end, mut again, mut most) = (others.len(), 0u64, 0u64);
        while end > 0 {
            let (mut start, mut sum) = (end, 0u64);
            while start > 0 {
                let met = &others[start - 1];
                let next = sum + (1u64 << met.partition_point(|&w| w < end));
                if next > choices && start < end {
                    break;
                }
                (start, sum) = (start - 1, next);
            }
            // The last part is gone through once.
            again += if end == others.len() { 0 } else { sum };
            most = most.max(sum);
            parts.push(start..end);
            end = start;
        }
        parts.reverse();
        let cells = (0..others.len()).map(size).sum::<u64>() + again;
        // A table lasts until its first variable goes, or, where a part starts before that,
        // until the second pass is there.
        let (mut held, mut change) = (0u64, vec![0i64; others.len() + 1]);
        for (k, met) in others.iter().enumerate() {
            let Some(&until) = met.first() else { continue };
            let part = parts.partition_point(|p| p.start <= k);
            if parts.get(part).is_some_and(|p| p.start <= until) {
                held += size(k) * bytes;
            } else {
                change[k] += (size(k) * bytes) as i64;
                change[until + 1] -= (size(k) * bytes) as i64;
            }
        }
        let (mut now, mut peak) = (0i64, 0i64);
        for c in change {
            now += c;
            peak = peak.max(now);
        }
        let bytes = held + peak as u64 + most / 8;
        (cells <= MAX_CELLS && bytes <= MAX_BYTES).then_some(Plan { parts, cells })
    }
}

/// One variable against those it meets. An entry's index has [`BLOCK`] low bits, whose part
/// in everything here is the same in all blocks, and high bits, one value in a block.
struct Step<'a, T> {
    width: usize,
    /// The monomials over the low bits only, as a function of them.
    low: Vec<T>,
    /// The other monomials: their high bits, their low bits and the coefficient.
    mixed: Vec<(usize, usize, T)>,
    tables: Vec<Look<'a, T>>,
}

/// Where a step finds its entries in a table: pairs, for the variable at 0 and at 1.
struct Look<'a, T> {
    pairs: &'a [[T; 2]],
    /// The part of the index that the known variables give.
    start: usize,
    low: Vec<u32>,
    /// A high bit, and what it adds to the index.
    high: Vec<(usize, usize)>,
}

impl<'a, T: Cell> Step<'a, T> {
    fn of(
        terms: &[(Vec<usize>, i64)],
        others: &[usize],
        tables: &'a [Arc<Table<T>>],
        known: &[Option<bool>],
    ) -> Step<'a, T> {
        let bits = others.len().min(BLOCK);
        let mut low = vec![T::default(); 1 << bits];
        let mut mixed = Vec::new();
        let at = |w: usize| others.binary_search(&w).ok();
        for (vars, c) in terms {
            if vars.iter().any(|&w| known[w] == Some(false)) {
                continue;
            }
            let on: usize = vars.iter().filter_map(|&w| at(w)).map(|b| 1 << b).sum();
            match (on >> bits, on & ((1 << bits) - 1)) {
                (0, l) => low[l] += cell(*c),
                (h, l) => mixed.push((h, l, cell(*c))),
            }
        }
        over_subsets(&mut low);
        let look = |t: &'a Arc<Table<T>>| {
            let mut look = Look {
                pairs: t.cells.as_chunks().0,
                start: 0,
                low: vec![0],
                high: Vec::new(),
            };
            let mut adds = vec![0u32; bits];
            for (k, &w) in t.of.iter().enumerate().skip(1) {
                let add = 1usize << (k - 1);
                match at(w) {
                    Some(b) if b < bits => adds[b] = add as u32,
                    Some(b) => look.high.push((1 << (b - bits), add)),
                    None if known[w] == Some(true) => look.start += add,
                    None => debug_assert!(known[w].is_some()),
                }
            }
            for add in adds {
                look.low.extend_from_within(..);
                let half = look.low.len() / 2;
                look.low[half..].iter_mut().for_each(|i| *i += add);
            }
            look
        };
        Step {
            width: bits,
            low,
            mixed,
            tables: tables.iter().map(look).collect(),
        }
    }

    /// The smaller value of each entry, and in `picked`, unless it is empty, whether the
    /// variable is 1 there. `cells` is zero before.
    fn fill(&self, cells: &mut [T], picked: &mut [u64], threads: usize) {
        if threads < 2 || cells.len() < SHARED {
            return self.blocks(0, cells, picked);
        }
        // Small pieces, each to the next thread that is free: another program may have a core.
        let blocks = (cells.len() >> self.width).div_ceil(8 * threads);
        let each = blocks << self.width;
        let mut picked = picked.chunks_mut(each / 64);
        let pieces = cells.chunks_mut(each).enumerate();
        let pieces = pieces.map(|(k, part)| (k * blocks, part, picked.next().unwrap_or_default()));
        let pieces = Mutex::new(pieces);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let next = pieces.lock().expect("no thread panics").next();
                    let Some((first, part, picked)) = next else {
                        return;
                    };
                    self.blocks(first, part, picked);
                });
            }
        });
    }

    fn blocks(&self, first: usize, cells: &mut [T], picked: &mut [u64]) {
        let size = 1 << self.width;
        let mut one = vec![T::default(); size];
        let mut more = vec![T::default(); size];
        let mut picked = picked.chunks_mut(size.div_ceil(64));
        for (b, zero) in cells.chunks_mut(size).enumerate() {
            let high = first + b;
            one.copy_from_slice(&self.low);
            let (mut all, mut some) = (T::default(), false);
            for &(_, l, c) in self.mixed.iter().filter(|m| m.0 & high == m.0) {
                if l == 0 {
                    all += c;
                } else {
                    more[l] += c;
                    some = true;
                }
            }
            if some {
                over_subsets(&mut more);
                one.iter_mut().zip(&more).for_each(|(o, &m)| *o += m);
                more.fill(T::default());
            }
            one.iter_mut().for_each(|o| *o += all);
            for t in &self.tables {
                let on = t.high.iter().filter(|h| h.0 & high != 0);
                let pairs = &t.pairs[t.start + on.map(|h| h.1).sum::<usize>()..];
                for ((z, o), &i) in zero.iter_mut().zip(&mut one).zip(&t.low) {
                    let [at_zero, at_one] = pairs[i as usize];
                    *z += at_zero;
                    *o += at_one;
                }
            }
            if let Some(picked) = picked.next() {
                let halves = zero.chunks(64).zip(one.chunks(64));
                for (word, (z, o)) in picked.iter_mut().zip(halves) {
                    let less = z.iter().zip(o).enumerate();
                    *word = less.map(|(k, (z, o))| u64::from(o < z) << k).sum();
                }
            }
            for (z, &o) in zero.iter_mut().zip(&one) {
                *z = (*z).min(o);
            }
        }
    }
}

/// The sum over the subsets of each index, from the coefficients of the monomials.
fn over_subsets<T: Cell>(of: &mut [T]) {
    let mut half = 1;
    while half < of.len() {
        for block in of.chunks_mut(2 * half) {
            let (off, on) = block.split_at_mut(half);
            on.iter_mut().zip(off).for_each(|(a, b)| *a += *b);
        }
        half *= 2;
    }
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
        let most = best.as_ref().map_or(MAX_CELLS, |b| b.1 - 1);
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
        cells += 1u64 << near.len();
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

    fn solved(model: &ModelRepr) -> Option<Solution> {
        match solve_boolean(model, &SolveOptions::default())? {
            Answer::Solved(s) => Some(s),
            Answer::Start(_) => panic!("not solved"),
        }
    }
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
            let s = solved(&repr).expect("small");
            let v = s.objective.unwrap() * if maximize { -1.0 } else { 1.0 };
            assert!((v - best).abs() < 1e-9, "{case}: {v} {best}");
            assert!((s.bound.unwrap() - s.objective.unwrap()).abs() < 1e-9);
            taken += 1;
        }
        assert_eq!(taken, 80);
    }

    /// Fixed variables, and binary ones whose terms cancel, leave a number. It is solved, and
    /// not searched for a good point until the time for that is over.
    #[test]
    fn a_polynomial_without_variables_is_its_value() {
        type Of = fn(&[Var]) -> Expr;
        let cases: [(VarType, (f64, f64), f64, Of); 5] = [
            (VarType::Continuous, (3.0, 3.0), 9.0, |x| x[0].pow(2.0)),
            (VarType::Integer, (-2.0, -2.0), -8.0, |x| {
                x[0].pow(2.0) * x[1]
            }),
            (VarType::Binary, (0.0, 1.0), 7.0, |x| {
                x[0].pow(2.0) - x[0] + 7.0
            }),
            (VarType::Binary, (0.0, 1.0), 0.0, |x| {
                x[0] * x[1] - x[1] * x[0]
            }),
            (VarType::Binary, (1.0, 1.0), -0.5, |x| 0.5 - x[0] * x[1]),
        ];
        for (k, (kind, (l, u), value, of)) in cases.into_iter().enumerate() {
            for sense in [ObjectiveSense::Minimize, ObjectiveSense::Maximize] {
                for row in [false, true] {
                    let mut m = Model::new();
                    let x = [0, 1].map(|_| m.add_var(kind, l, u).unwrap());
                    if row {
                        let t = m.add_var(VarType::Continuous, f64::NEG_INFINITY, f64::INFINITY);
                        let t = t.unwrap();
                        m.add_constraint(0.0, t - of(&x), 0.0).unwrap();
                        m.set_objective(sense, t).unwrap();
                    } else {
                        m.set_objective(sense, of(&x)).unwrap();
                    }
                    let (repr, _) = crate::kept::Kept::of(&m, None).split();
                    let s = solved(&repr).expect("a polynomial");
                    assert_eq!((s.status, s.nodes), (SolveStatus::Optimal, 0), "{k} {row}");
                    assert_eq!(s.objective, Some(value), "{k} {row}");
                    let gap = match sense {
                        ObjectiveSense::Minimize => value - s.bound.unwrap(),
                        ObjectiveSense::Maximize => s.bound.unwrap() - value,
                    };
                    assert!((0.0..1e-14).contains(&gap), "{k} {row}: {gap}");
                }
            }
        }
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

    /// Layers of variables with random products in each two that follow each other: the
    /// tables give what a walk over the states of the layers does, whatever holds their
    /// numbers, on one thread and on several, and with the choices of a few variables at a
    /// time.
    #[test]
    fn parts_threads_and_types_agree_with_a_walk_over_layers() {
        let (wide, long) = (9, 4);
        let mut state = 0x1234_5678_9abcu64;
        let mut below = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut terms = Terms::new();
        let mut walk = vec![0i64; 1 << wide];
        for k in 1..long {
            let mut value = vec![0i64; 1 << (2 * wide)];
            for _ in 0..200 {
                let on = (0..1 + below(4)).map(|_| 1 << below(2 * wide as u64));
                let on: usize = on.fold(0, |a, b| a | b);
                let c = below(41) as i64 - 20;
                value[on] += c;
                let vars = (0..2 * wide).filter(|b| on >> b & 1 == 1);
                let vars = vars.map(|b| (k - 1) * wide + b).collect();
                *terms.entry(vars).or_default() += c;
            }
            for bit in 0..2 * wide {
                for x in (0..value.len()).filter(|x| x >> bit & 1 == 1) {
                    value[x] += value[x ^ 1 << bit];
                }
            }
            let least = |b: usize| {
                let from = walk.iter().enumerate();
                from.map(|(a, w)| w + value[a | b << wide]).min().unwrap()
            };
            walk = (0..1 << wide).map(least).collect();
        }
        let best = *walk.iter().min().unwrap();
        let mut meets = Graph::new();
        for vars in terms.keys() {
            for &v in vars {
                let others = vars.iter().copied().filter(|&w| w != v);
                meets.entry(v).or_default().extend(others);
            }
        }
        let (order, _) = best_order(&meets, &meets, None).unwrap();
        let steps = Steps::of(&terms, order);
        let widest = steps.others.iter().map(Vec::len).max().unwrap();
        assert!(
            1 << widest >= SHARED,
            "{widest}: one thread, whatever is asked"
        );
        let whole = Plan::of(&steps.others, 8).unwrap();
        let split = Plan::within(&steps.others, 8, 1 << (widest - 3)).unwrap();
        assert!(whole.parts.len() == 1 && split.parts.len() > 2);
        assert!(split.cells > whole.cells);
        // WASI starts no thread, and `eliminated` asks for none there.
        let threads: &[usize] = if threads_available() { &[1, 3] } else { &[1] };
        let mut looked = 0;
        for plan in [&whole, &split] {
            for &threads in threads {
                for (value, x) in [
                    steps.solve::<i16>(plan, threads, None).unwrap(),
                    steps.solve::<i32>(plan, threads, None).unwrap(),
                    steps.solve::<i64>(plan, threads, None).unwrap(),
                ] {
                    let at: HashMap<usize, bool> = steps.vars.iter().copied().zip(x).collect();
                    let on = terms.iter().filter(|(vars, _)| vars.iter().all(|v| at[v]));
                    assert_eq!(on.map(|t| t.1).sum::<i64>(), best);
                    assert_eq!(value, best);
                    looked += 1;
                }
            }
        }
        assert_eq!(looked, 6 * threads.len());
    }

    /// What is taken and what is not: 1e9 entries of tables over at most 23 variables, whose
    /// choices fit, and a table over 29 variables, which does not.
    #[test]
    fn what_a_wide_graph_takes_is_known_before() {
        let layered = |wide: usize, long: usize| -> Vec<Vec<usize>> {
            let last = wide * long;
            (0..last)
                .map(|k| (k + 1..last.min((k / wide + 2) * wide)).collect())
                .collect()
        };
        let plan = Plan::of(&layered(12, 60), 2).unwrap();
        assert!(plan.parts.len() == 1 && (1 << 29..1 << 31).contains(&plan.cells));
        // Too many choices for one part; the second pass over a part costs less than the first.
        let others = layered(13, 200);
        let plan = Plan::of(&others, 2).unwrap();
        let once: u64 = others.iter().map(|o| 1 << o.len()).sum();
        assert!(plan.parts.len() > 1 && plan.cells < 2 * once);
        let ends = plan.parts.windows(2).all(|p| p[0].end == p[1].start);
        assert!(ends && plan.parts[0].start == 0);
        assert!(Plan::of(&layered(15, 60), 8).is_none());
        assert!(Plan::of(&[], 2).unwrap().parts.is_empty());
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
        let x = least(&terms, None, 1).unwrap().choice;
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
            assert!(solved(&repr).is_none());
        };
        refused(x * z);
        m.set_bounds(y, 0.0, 1.0).unwrap();
        let mut refused = |e: Expr| {
            m.set_objective(ObjectiveSense::Minimize, e).unwrap();
            let (repr, _) = crate::kept::Kept::of(&m, None).split();
            solved(&repr).is_none()
        };
        assert!(refused(x.pow(2.0) - x));
        assert!(refused(z.exp()));
        assert!(!refused(x * z - y.pow(3.0)));
    }
}
