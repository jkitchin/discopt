//! A model in blocks without a scale that linear rows hold together, by the multipliers of its
//! best point.
//!
//! For `min sum_k f_k(x_k)` over linear rows `sum_k A_k x_k = b` and a box, and any `u`,
//!
//! ```text
//! L(u) = sum_k min { f_k(x_k) + u A_k x_k } - u b
//! ```
//!
//! is a bound ([`crate::columns`]). Finding the best `u` by column generation takes many rounds:
//! three models of two or three blocks were open after 60 s of it. But where `L` reaches the optimum
//! at all, it does so at the multipliers of the optimal point, as `f_k + u A_k` then has its least
//! value there. A local solver gives them with the point, and a single round decides.
//!
//! It also decides if the point is not the optimum: then a block costs less elsewhere, and with
//! enough copies of the blocks the model does too, with a little of that in it. So a short look comes
//! first. If it finds such a block, this goes into the point, the others make room for it, a local
//! solve goes on from there, and its multipliers are the next ones
//! (`docs/dev/performance/3046-prices-again.md`).
//!
//! It is tried on blocks that [`crate::scale`] solves, which are those of a mixture in phases: the
//! rows are the balances of the components, `u` their chemical potentials with the sign changed,
//! and `f_k + u A_k` is how far the energy of phase `k` lies above the tangent plane (Michelsen
//! 1982). On 72 models with blocks of any other kind, pricing the rows gave a better bound than the
//! search on one (`docs/dev/performance-plan.md`, section 311).
//!
//! And it is tried where every variable is a block of its own with all rows priced, and some of
//! them are not linear: a budget spread over things that give `x e^(-a x^2)` each. The rows
//! are then sums of functions of one variable, and so is `L`. What a search makes of such a row is a
//! relaxation of each term, which adds up over the terms; here every variable goes to its global
//! minimum instead, and with many terms the gap of `L` is small (Aubin and Ekeland 1976; section 316).

use crate::blocks::split;
use crate::columns::{self, BlockAt};
use crate::pounce_local::{solve_dense, PounceLocal};
use crate::scale;
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{
    LocalSolver, Paused, Solution, SolveMethod, SolveOptions, SolveStatus,
};
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{ExprId, ModelRepr, VarInfo, VarType};
use std::collections::{BTreeSet, HashMap};
use std::time::Duration;

/// Of the time, where the search for a first point ends, where the looks for a better one do, and
/// where the search of the blocks does that follows if none of them costs less elsewhere.
const ENDS: [f64; 3] = [1.0 / 6.0, 1.0 / 3.0, 0.85];
/// Most variables.
const VARIABLES: usize = 200;
/// Most nodes, so that a block that stalls ends without a time limit as well.
const NODES: usize = 100_000;
/// Points of a range at which a function of one variable is looked at, and how far that goes from
/// the best point.
const SAMPLES: usize = 400;
const FAR: f64 = 1e3;
/// Of the gap that the whole may have, the part for the blocks.
const GAP: f64 = 0.8;
/// Most better points that are tried one after the other.
const ROUNDS: usize = 10;
/// Nodes for each kind of block in the first look at it.
const LOOK: usize = 30;
/// Of the size that a point of a block without a scale has, how much of it is put into the model.
const SIZES: [f64; 3] = [0.5, 0.2, 0.05];
/// What a change of the size of a block costs less than one of each of its columns.
const ALONE: f64 = 1e-2;
/// Two values that differ by less, relative to them, are one.
const SAME: f64 = 1e-4;
/// How often half of that is tried where the rest of the model has no room for it.
const HALVINGS: i32 = 12;
/// Most points to start a local solve from in one round, and the longest one.
const STARTS: usize = 12;
const LOCAL: Duration = Duration::from_secs(1);
/// A point is better if it is by this part of the gap.
const STEP: f64 = 0.1;

/// The rows to price: every linear one that reads more than one block, or has a scale.
fn coupling(model: &ModelRepr) -> Option<BTreeSet<usize>> {
    let linear = model.constraints.iter().enumerate();
    let linear: BTreeSet<usize> = (linear.filter(|(_, c)| model.arena.is_linear(c.body)))
        .map(|(i, _)| i)
        .collect();
    let blocks = split(model, &BTreeSet::new(), &linear)?;
    let priced: BTreeSet<usize> = (blocks.coupling.iter())
        .filter(|(i, terms)| {
            let own = terms.first().and_then(|t| t.1);
            let one = own.is_some() && terms.iter().all(|t| t.1 == own);
            !one || model.constraints[*i].rhs != 0.0
        })
        .map(|(i, _)| *i)
        .collect();
    (!priced.is_empty()).then_some(priced)
}

/// Every row, if each variable is then a block of its own, but for those that are linear everywhere,
/// and a row that is not linear reads more than one block. With the number of blocks.
pub(crate) fn alone(model: &ModelRepr) -> Option<(BTreeSet<usize>, usize)> {
    let continuous = |v: &VarInfo| v.var_type == VarType::Continuous;
    if !model.variables.iter().all(continuous) {
        return None;
    }
    let all: BTreeSet<usize> = (0..model.constraints.len()).collect();
    let blocks = split(model, &BTreeSet::new(), &all)?;
    let curved = |i: usize| !model.arena.is_linear(model.constraints[i].body);
    let shared = (blocks.coupling.iter()).any(|(i, terms)| {
        let mut on: Vec<usize> = terms.iter().filter_map(|t| t.1).collect();
        on.sort_unstable();
        on.dedup();
        on.len() > 1 && curved(*i)
    });
    let linear = |t: &ExprId| model.arena.is_linear(*t);
    let flat = |k: usize| {
        let own = (blocks.coupling.iter()).flat_map(|(_, terms)| terms);
        let own = own.filter(|t| t.1 == Some(k)).map(|t| &t.0 .1);
        own.chain(blocks.blocks[k].goal.iter().map(|t| &t.1))
            .all(linear)
    };
    let one = |k: usize| blocks.blocks[k].own.len() == 1 || flat(k);
    let count = blocks.blocks.len();
    (shared && (0..count).all(one)).then_some((all, count))
}

/// At least what the blocks of [`alone`] can give at the multipliers `u` of the rows, as the model is
/// minimised: each function of one variable at some points of its range and at `x`. And the best of
/// these points for every variable.
pub(crate) fn at_most(model: &ModelRepr, u: &[f64], x: &[f64]) -> Option<(f64, Vec<f64>)> {
    let all: BTreeSet<usize> = (0..model.constraints.len()).collect();
    let blocks = split(model, &BTreeSet::new(), &all)?;
    let mut least = vec![f64::INFINITY; blocks.blocks.len()];
    let mut fixed = 0.0;
    let (mut y, mut at) = (x.to_vec(), x.to_vec());
    for k in 0..=SAMPLES + 1 {
        if k > 0 {
            for (y, (v, &x)) in y.iter_mut().zip(model.variables.iter().zip(x)) {
                let (lo, hi) = (v.lb[0].max(x - FAR), v.ub[0].min(x + FAR));
                *y = lo + (hi - lo) * (k - 1) as f64 / SAMPLES as f64;
            }
        }
        let value = |t: &(f64, ExprId)| t.0 * model.arena.evaluate(t.1, &y);
        let mut own: Vec<f64> = (blocks.blocks.iter())
            .map(|b| b.goal.iter().map(value).sum())
            .collect();
        fixed = blocks.goal.iter().map(value).sum();
        for ((i, terms), &u) in blocks.coupling.iter().zip(u) {
            let row = &model.constraints[*i];
            let u = columns::signed(u, row.sense);
            fixed -= u * row.rhs;
            for (t, block) in terms {
                match block {
                    Some(b) => own[*b] += u * value(t),
                    None => fixed += u * value(t),
                }
            }
        }
        for ((least, v), block) in least.iter_mut().zip(own).zip(&blocks.blocks) {
            if v < *least {
                *least = v;
                block.own.iter().for_each(|&j| at[j] = y[j]);
            }
        }
    }
    let sum = fixed + least.iter().sum::<f64>();
    sum.is_finite().then_some((sum, at))
}

/// What a round of prices says, as the model is minimised.
struct Round {
    /// A bound of the model.
    bound: f64,
    /// At most the bound that these prices can give.
    most: f64,
    /// Where a better point may be found, if `most` is too low.
    starts: Vec<Vec<f64>>,
    /// For each block that costs less elsewhere, points of the model with less and less of that
    /// one in it.
    steps: Vec<Vec<Vec<f64>>>,
}

/// The model, and what is known of it.
struct Prices<'a> {
    model: &'a ModelRepr,
    /// The rows that are priced, the number of blocks without them, and whether every block is a
    /// variable.
    priced: BTreeSet<usize>,
    count: usize,
    single: bool,
    /// The slopes of the priced rows, where these are linear, and the columns of the blocks.
    rows: Vec<HashMap<usize, f64>>,
    blocks: Vec<Vec<usize>>,
    opts: SolveOptions,
    /// For the looks, and for the search of the blocks.
    ends: [Option<Instant>; 2],
    /// Whether the blocks were searched, so that all that follows has the time for that.
    late: bool,
    gap: f64,
    /// Nodes, and local solves.
    nodes: usize,
    solves: usize,
}

impl Prices<'_> {
    fn left(&self, search: bool) -> Option<Duration> {
        let now = Instant::now();
        self.ends[usize::from(search || self.late)].map(|d| d.saturating_duration_since(now))
    }

    /// The blocks at the multipliers `u` of the rows, each kind with at most `nodes` nodes, and for
    /// a `search` with the time for that. `x` is the point that `u` is of.
    fn round(&mut self, u: &[f64], x: &[f64], (nodes, search): (usize, bool)) -> Option<Round> {
        let inner = SolveOptions {
            time_limit: self.left(search),
            max_nodes: self.opts.max_nodes.saturating_sub(self.nodes).min(NODES),
            log: None,
            first_point: None,
            memory: None,
            start: None,
            ..self.opts.clone()
        };
        let u: Vec<f64> = self.priced.iter().map(|&i| u[i]).collect();
        let share = GAP * self.gap / self.count as f64;
        let found = columns::at_prices(self.model, &inner, &self.priced, (&u, x), (share, nodes))?;
        self.nodes += found.nodes;
        self.blocks = found.blocks.iter().map(|b| b.own.clone()).collect();
        // Together they miss the gap, so one of them misses its part of it.
        let mut lower: Vec<_> = (found.blocks.into_iter())
            .filter(|b| b.gain > self.gap / self.count as f64)
            .collect();
        lower.sort_by(|a, b| b.gain.total_cmp(&a.gain));
        // Two of a kind that are at one point are the same start.
        let near = |a: f64, b: f64| (a - b).abs() <= SAME * a.abs().max(b.abs());
        let here = |a: &BlockAt, b: &BlockAt| {
            let both = a.own.iter().zip(&b.own);
            a.x == b.x && both.into_iter().all(|(&i, &j)| near(x[i], x[j]))
        };
        lower.dedup_by(|a, b| here(a, b));
        let sizes: &[f64] = if self.single { &[1.0] } else { &SIZES };
        let starts = (lower.iter())
            .flat_map(|b| sizes.iter().map(move |&t| (b, t)))
            .map(|(b, t)| {
                self.fits(b, x, t)
                    .next()
                    .unwrap_or_else(|| self.with(b, x, t))
            })
            .take(STARTS);
        let steps = lower
            .iter()
            .take(STARTS)
            .map(|b| self.fits(b, x, 1.0).collect());
        Some(Round {
            bound: found.bound,
            most: found.most,
            starts: starts.collect(),
            steps: steps.collect(),
        })
    }

    /// `x` with the block at `size` times the point that costs it less.
    fn with(&self, b: &BlockAt, x: &[f64], size: f64) -> Vec<f64> {
        let mut y = x.to_vec();
        for (&j, v) in b.own.iter().zip(&b.x) {
            let var = &self.model.variables[j];
            y[j] = (size * v).max(var.lb[0]).min(var.ub[0]);
        }
        y
    }

    /// The same with the rows kept, for the halves of `size` that leave room for it.
    fn fits<'b>(
        &'b self,
        b: &'b BlockAt,
        x: &'b [f64],
        size: f64,
    ) -> impl Iterator<Item = Vec<f64>> + 'b {
        let halves = (0..HALVINGS).map(move |k| size * 0.5f64.powi(k));
        halves.filter_map(move |t| self.with_room(&self.with(b, x, t), x, &b.own))
    }

    /// `y`, which is `x` but for the columns `own`, with the others changed so that the priced rows
    /// have the values they have at `x`; `None` where these then pass a bound.
    ///
    /// The local solver would move `own` back to where it was to mend the rows. Another block
    /// without a scale costs the same by the multipliers in any size, so that changes first. What is
    /// left is changed in proportion to the values. Both with the least sum of squares.
    fn with_room(&self, y: &[f64], x: &[f64], own: &[usize]) -> Option<Vec<f64>> {
        let vars = &self.model.variables;
        let fixed = |j: usize| own.contains(&j) || vars[j].var_type != VarType::Continuous;
        // How much each change moves the columns.
        let mut moves: Vec<Vec<(usize, f64)>> = (0..x.len())
            .filter(|&j| !fixed(j))
            .map(|j| vec![(j, x[j] * ALONE)])
            .collect();
        let others = self.blocks.iter().filter(|b| !b.iter().any(|&j| fixed(j)));
        moves.extend(others.map(|b| b.iter().map(|&j| (j, x[j])).collect()));
        let across = |r: &HashMap<usize, f64>| -> Vec<f64> {
            let by = |t: &(usize, f64)| r.get(&t.0).map_or(0.0, |a| a * t.1);
            moves.iter().map(|m| m.iter().map(by).sum()).collect()
        };
        // A row that only reads `own` is left to the local solver.
        let rows: Vec<(&HashMap<usize, f64>, Vec<f64>)> = (self.rows.iter())
            .map(|r| (r, across(r)))
            .filter(|(_, a)| a.iter().any(|&a| a != 0.0))
            .collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let mut normal: Vec<f64> = (rows.iter())
            .flat_map(|(_, a)| rows.iter().map(|(_, b)| dot(a, b)))
            .collect();
        let off = |r: &HashMap<usize, f64>| {
            own.iter()
                .filter_map(|j| Some((x[*j] - y[*j]) * r.get(j)?))
                .sum()
        };
        let mut off: Vec<f64> = rows.iter().map(|(r, _)| off(r)).collect();
        let by = solve_dense(&mut normal, &mut off)?;
        let mut z = y.to_vec();
        for (k, m) in moves.iter().enumerate() {
            let size: f64 = rows.iter().zip(&by).map(|((_, a), by)| a[k] * by).sum();
            m.iter().for_each(|&(j, v)| z[j] += size * v);
        }
        let inside = |(z, v): (&f64, &VarInfo)| v.lb[0] <= *z && *z <= v.ub[0];
        z.iter().zip(vars).all(inside).then_some(z)
    }

    /// A first look at what [`Self::round`] would say.
    fn look(&mut self, u: &[f64], x: &[f64]) -> Option<Round> {
        if !self.single {
            return self.round(u, x, (LOOK, false));
        }
        let (most, at) = at_most(self.model, u, x)?;
        Some(Round {
            bound: f64::NEG_INFINITY,
            most,
            starts: vec![at],
            steps: Vec::new(),
        })
    }

    /// The best point of the model that a local solve finds from one of those of `seen`, if it is
    /// better than one with the value `value` and the multipliers `u`, as the model is minimised.
    fn better(
        &mut self,
        seen: &Round,
        (value, u): (f64, &[f64]),
        local: &mut PounceLocal,
    ) -> Option<(f64, Vec<f64>)> {
        let sign = crate::benders::sign(self.model);
        let mut check = PointCheck::new(self.model).ok()?;
        let mut cost = |x: &Vec<f64>| {
            let p = check.check(x).ok()?;
            Some((sign * p.objective, p.x))
        };
        let least = value - STEP * self.gap;
        let mut best: Option<(f64, Vec<f64>)> = None;
        let mut keep = |new: Option<(f64, Vec<f64>)>| {
            let Some(new) = new else { return };
            if new.0 < best.as_ref().map_or(least, |b| b.0) {
                best = Some(new);
            }
        };
        for y in &seen.starts {
            let Some(time) = self.for_a_solve() else {
                break;
            };
            let (lo, hi) = self.ends_at(y);
            self.solves += 1;
            keep(local.solve(y, &lo, &hi, time.into()).and_then(|x| cost(&x)));
        }
        // With little enough of a block that costs less the model does too. From there the solver
        // goes on with the multipliers as they are, as it finds the old point again otherwise.
        for steps in &seen.steps {
            let all = steps.iter().filter_map(&mut cost);
            let Some((at, y)) = all.min_by(|a, b| a.0.total_cmp(&b.0)) else {
                continue;
            };
            let Some(time) = self.for_a_solve().filter(|_| at < value) else {
                continue;
            };
            let (lo, hi) = self.ends_at(&y);
            let barrier = STEP * self.gap / y.len() as f64;
            let force = |d: f64| barrier / d.max(barrier);
            let from = Paused {
                rows: u.to_vec(),
                lower: y.iter().zip(&lo).map(|(y, lo)| force(y - lo)).collect(),
                upper: y.iter().zip(&hi).map(|(y, hi)| force(hi - y)).collect(),
                x: y.clone(),
                barrier,
            };
            self.solves += 1;
            keep(
                local
                    .resume(&from, &lo, &hi, time.into())
                    .and_then(|x| cost(&x)),
            );
            keep(Some((at, y)));
        }
        best
    }

    /// The time for a local solve, if there is some.
    fn for_a_solve(&self) -> Option<Duration> {
        let time = self.left(false).map_or(LOCAL, |t| t.min(LOCAL));
        (!time.is_zero()).then_some(time)
    }

    /// The box with the integers of `y`.
    fn ends_at(&self, y: &[f64]) -> (Vec<f64>, Vec<f64>) {
        (self.model.variables.iter().zip(y))
            .map(|(v, y)| match v.var_type {
                VarType::Continuous => (v.lb[0], v.ub[0]),
                VarType::Binary | VarType::Integer => (y.round(), y.round()),
            })
            .unzip()
    }
}

/// `model` by the multipliers of its best point, which `look` finds in at most the nodes it is
/// given; `None` where its blocks are of another kind. The status is `Unresolved` where a gap is
/// left, and the bound holds.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
    look: impl Fn(&ModelRepr, &SolveOptions, &mut PounceLocal) -> Option<Solution>,
) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    let small = model.n_vars <= VARIABLES && model.variables.iter().all(|v| v.size == 1);
    if !opts.extra.faces || hooked || !small {
        return None;
    }
    let started = Instant::now();
    let phases = || {
        let priced = coupling(model)?;
        // Which rows are priced decides, and the multipliers do not.
        let blocks = columns::blocks(model, &priced, &vec![0.0; priced.len()])?;
        let own = |b: &ModelRepr| crate::linear::is_linear(b) || scale::has_none(b, opts);
        let flat = |b: &(ModelRepr, usize)| crate::linear::is_linear(&b.0);
        let of_kind = blocks.iter().all(|b| own(&b.0)) && !blocks.iter().all(flat);
        of_kind.then(|| (priced, blocks.iter().map(|b| b.1).sum::<usize>()))
    };
    let (priced, count, single) = match phases() {
        Some((priced, count)) => (priced, count, false),
        None => alone(model).map(|(priced, count)| (priced, count, true))?,
    };
    let [first_ends, looks_end, search_ends] =
        ENDS.map(|part| Some(clock::budget(opts.time_limit?.mul_f64(part))));
    let inner = SolveOptions {
        time_limit: first_ends,
        max_nodes: 1,
        log: None,
        first_point: None,
        memory: None,
        ..opts.clone()
    };
    let first = look(model, &inner, local)?;
    if matches!(first.status, SolveStatus::Optimal | SolveStatus::Infeasible) {
        return Some(first);
    }
    let sign = crate::benders::sign(model);
    let (mut value, mut x) = (sign * first.objective?, first.x.clone()?);
    let mut rates = local.multipliers_by_distance(&x, model)?;
    let slopes = (!single).then(|| local.row_slopes(&x)).flatten();
    let rows = slopes.map_or(Vec::new(), |all| {
        priced.iter().map(|&i| all[i].clone()).collect()
    });
    let mut prices = Prices {
        model,
        priced,
        count,
        single,
        rows,
        blocks: Vec::new(),
        ends: [looks_end, search_ends].map(|t| t.and_then(|t| started.checked_add(t))),
        late: false,
        opts: opts.clone(),
        // A share of the usual kind would not do for a block, as it has the least value 0 there.
        gap: (opts.rel_gap * value.abs()).max(opts.abs_gap),
        nodes: first.nodes,
        solves: 0,
    };
    let gap = prices.gap;
    let part = discopt_core::debug::within("the blocks at the multipliers of the best point");
    let mut bound = f64::NEG_INFINITY;
    let mut rounds = 0;
    loop {
        let done = |bound: f64| crate::benders::near(value, bound.min(value), opts);
        let low = |r: &Round| r.most < value - gap;
        // The first point may have taken the time for a look.
        let mut seen = prices.look(&rates, &x);
        bound = seen.as_ref().map_or(bound, |s| bound.max(s.bound));
        let searched = !done(bound) && !seen.as_ref().is_some_and(low);
        if searched {
            prices.late = true;
            seen = prices.round(&rates, &x, (NODES, true));
            bound = seen.as_ref().map_or(bound, |s| bound.max(s.bound));
        }
        let Some(seen) = seen.filter(|_| !done(bound)) else {
            break;
        };
        // Where a block costs less elsewhere no search of the blocks closes the gap at these
        // multipliers, and the point can be better with the block there.
        let next = (rounds < ROUNDS && low(&seen))
            .then(|| prices.better(&seen, (value, &rates), local))
            .flatten()
            .and_then(|(v, y)| Some((local.multipliers_by_distance(&y, model)?, v, y)));
        let Some(next) = next else {
            if !single && !searched {
                let all = prices.round(&rates, &x, (NODES, false));
                bound = all.map_or(bound, |r| bound.max(r.bound));
            }
            break;
        };
        (rates, value, x) = next;
        rounds += 1;
    }
    drop(part);
    let own = first.bound.map_or(f64::NEG_INFINITY, |b| sign * b);
    let bound = bound.max(own);
    if let Some(log) = &opts.log {
        let better = match rounds {
            0 => String::new(),
            1 => ", the second one tried".into(),
            n => format!(", number {} of those tried", n + 1),
        };
        log.line(&format!(
            "{count} blocks at the multipliers of the best point{better}: bound {:.9e}, best point \
             {:.9e}",
            sign * bound,
            sign * value
        ));
    }
    let contradicted = bound > value + 1e-6 * value.abs().max(1.0);
    // A point that misses a row by the tolerance can be a little better than all that do not.
    let bound = bound.min(value);
    Some(Solution {
        method: SolveMethod::Decomposition,
        status: match crate::benders::near(value, bound, opts) && !contradicted {
            true => SolveStatus::Optimal,
            false => SolveStatus::Unresolved,
        },
        objective: Some(sign * value),
        bound_contradicted: first.bound_contradicted || contradicted,
        x: Some(x),
        bound: bound.is_finite().then_some(sign * bound),
        nodes: prices.nodes,
        solutions: first.solutions + rounds,
        local_calls: first.local_calls + prices.solves,
        local_improvements: first.local_improvements + rounds,
        root_bound: None,
        root_at: None,
        ..first
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole;
    use crate::{Expr, Model, Var};
    use discopt_core::expr::ObjectiveSense::{self, Maximize, Minimize};
    use discopt_core::expr::VarType::Continuous;

    /// The energy of a phase with `x` and `y` of two components (Redlich and Kister 1948).
    fn phase(x: Var, y: Var, a: f64, b: f64) -> Expr {
        let all = || x + y;
        let ideal = x * (x / all()).log() + y * (y / all()).log();
        ideal + a * x * y / all() + b * x * y * (x - y) / all().pow(2.0)
    }

    /// Phases of a mixture of `feed`, each with its `a` and `b`.
    fn mixture(feed: [f64; 2], phases: &[(f64, f64)], sense: ObjectiveSense) -> Model {
        let mut m = Model::new();
        let (mut goal, mut sums) = (Expr::from(0.0), [Expr::from(0.0), Expr::from(0.0)]);
        for &(a, b) in phases {
            let [x, y] = feed.map(|f| m.add_var(Continuous, 1e-7, f).unwrap());
            goal += phase(x, y, a, b);
            sums[0] += x;
            sums[1] += y;
        }
        let sign = if sense == Minimize { 1.0 } else { -1.0 };
        m.set_objective(sense, sign * goal).unwrap();
        for (sum, f) in sums.into_iter().zip(feed) {
            m.add_constraint(f, sum, f).unwrap();
        }
        m
    }

    fn opts(faces: bool, nodes: usize) -> SolveOptions {
        let mut o = SolveOptions {
            max_nodes: nodes,
            ..SolveOptions::default()
        };
        o.extra.faces = faces;
        o
    }

    #[test]
    fn a_mixture_is_solved_by_the_potentials_of_its_best_point() {
        for sense in [Minimize, Maximize] {
            let m = whole(&mixture([0.45, 0.55], &[(2.6, 0.3); 2], sense));
            let s = crate::solve(&m, &opts(true, 1_000)).unwrap();
            assert_eq!(
                s.status,
                SolveStatus::Optimal,
                "{:?} {:?}",
                s.objective,
                s.bound
            );
            assert_eq!(
                s.method,
                discopt_core::bnb::spatial_solve::SolveMethod::Decomposition
            );
            let without = crate::solve(&m, &opts(false, 1_000)).unwrap();
            assert_ne!(
                without.status,
                SolveStatus::Optimal,
                "no test: the tree does it"
            );
            // Both have the point.
            assert!((s.objective.unwrap() - without.objective.unwrap()).abs() < 1e-6);
        }
    }

    /// Phases of a mixture of three components with the same energy, whose first best point is not
    /// the optimum.
    fn three_components(phases: usize) -> Model {
        let feed = [0.4313, 0.2934, 0.4472];
        let of_pairs = [
            (0, 1, 2.6397, -0.9861),
            (0, 2, 3.0774, -0.0761),
            (1, 2, 2.6145, 0.134),
        ];
        let mut m = Model::new();
        let (mut goal, mut sums) = (Expr::from(0.0), [(); 3].map(|()| Expr::from(0.0)));
        for _ in 0..phases {
            let n = feed.map(|f| m.add_var(Continuous, 1e-6, f).unwrap());
            let all = || n[0] + n[1] + n[2];
            for (sum, n) in sums.iter_mut().zip(n) {
                *sum += n;
                goal += n * (n / all()).log();
            }
            for (i, j, a, b) in of_pairs {
                let (x, y) = (n[i], n[j]);
                goal += a * x * y / all() + b * x * y * (x - y) / all().pow(2.0);
            }
        }
        m.set_objective(Minimize, goal).unwrap();
        for (sum, f) in sums.into_iter().zip(feed) {
            m.add_constraint(f, sum, f).unwrap();
        }
        m
    }

    /// At the multipliers of the first point a phase costs less elsewhere, so that one has no
    /// proof, and prices that are not found again leave the model to the tree. The point with some
    /// of that phase is better, and its multipliers prove it.
    #[test]
    fn a_better_point_is_priced_again() {
        let m = whole(&three_components(3));
        let s = crate::solve(&m, &opts(true, 3_000)).unwrap();
        assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
        assert!((s.objective.unwrap() + 0.23277).abs() < 1e-4, "{s:?}");
        assert!(s.local_improvements > 0);
        // That of the root, which is priced first.
        let first_best = crate::solve(&m, &opts(false, 1))
            .unwrap()
            .objective
            .unwrap();
        assert!(
            first_best > s.objective.unwrap() + 5e-4,
            "no test: {first_best} is best"
        );
    }

    /// Room for a block comes from the others, and from the size of one of the same kind first.
    #[test]
    fn a_block_gets_room_in_the_rows() {
        let m = whole(&three_components(3));
        let mut local = PounceLocal::new(&m).unwrap();
        let (a, b) = ([0.15, 0.06, 0.03], [0.1313, 0.1734, 0.3872]);
        let x = [a, a, b].concat();
        let rows = local.row_slopes(&x).unwrap();
        let prices = Prices {
            model: &m,
            priced: BTreeSet::from([0, 1, 2]),
            count: 3,
            single: false,
            rows,
            blocks: vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]],
            opts: opts(true, 100),
            ends: [None; 2],
            late: false,
            gap: 1e-4,
            nodes: 0,
            solves: 0,
        };
        let sums = |x: &[f64]| [0, 1, 2].map(|i| x[i] + x[i + 3] + x[i + 6]);
        let mut checks = 0;
        for size in [0.0, 0.01, 0.1, 0.3] {
            let of_it = BlockAt {
                own: vec![0, 1, 2],
                x: vec![0.02, 0.2934, 0.04],
                gain: 1.0,
            };
            let y = prices.with(&of_it, &x, size);
            assert!(sums(&y)
                .iter()
                .zip(sums(&x))
                .any(|(a, b)| (a - b).abs() > 1e-3));
            let z = prices.with_room(&y, &x, &of_it.own).unwrap();
            assert_eq!(z[..3], y[..3]);
            for (a, b) in sums(&z).iter().zip(sums(&x)) {
                assert!((a - b).abs() < 1e-9, "{size}: {a} {b}");
            }
            if size == 0.0 {
                // What the first phase had goes to the second, which is the same.
                for (k, a) in a.iter().enumerate() {
                    assert!((z[3 + k] / (2.0 * a) - 1.0).abs() < 1e-2, "{z:?}");
                }
            }
            checks += 1;
        }
        // There is no room for all of a component.
        let full = BlockAt {
            own: vec![0, 1, 2],
            x: vec![0.4313, 0.2934, 0.4472],
            gain: 1.0,
        };
        let y = prices.with(&full, &x, 1.5);
        assert!(prices.with_room(&y, &x, &full.own).is_none());
        assert_eq!(checks, 4);
    }

    #[test]
    fn it_agrees_with_the_tree() {
        let (mut state, mut closed, mut checks) = (11u64, 0, 0);
        let mut within = |lo: f64, hi: f64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * (state >> 12) as f64 / (1u64 << 52) as f64
        };
        for _ in 0..12 {
            let x = within(0.1, 0.9);
            let phases = [(); 2].map(|()| (within(0.5, 3.0), within(-0.8, 0.8)));
            let m = whole(&mixture([x, 1.0 - x], &phases, Minimize));
            let a = crate::solve(&m, &opts(true, 5_000)).unwrap();
            let b = crate::solve(&m, &opts(false, 200)).unwrap();
            assert!(a.bound.unwrap() <= b.objective.unwrap() + 1e-9);
            assert!(b.bound.unwrap() <= a.objective.unwrap() + 1e-9);
            closed += usize::from(a.status == SolveStatus::Optimal);
            checks += 1;
        }
        assert!(checks == 12 && closed >= 10, "{closed} of {checks}");
    }

    /// `x^2 + y^2 - 3 z^2` with `x + y + z` in some range: any multiplier of the right sign gives
    /// a bound, and one of the wrong sign is not used.
    #[test]
    fn a_multiplier_of_the_wrong_sign_makes_no_bound() {
        let mut checks = 0;
        for (lower, upper) in [(f64::NEG_INFINITY, 1.0), (0.5, f64::INFINITY), (0.5, 0.5)] {
            let mut m = Model::new();
            let v = [(); 3].map(|()| m.add_var(Continuous, 0.0, 1.0).unwrap());
            let square = |v: Var| v.pow(2.0);
            m.set_objective(Minimize, square(v[0]) + square(v[1]) - 3.0 * square(v[2]))
                .unwrap();
            m.add_constraint(lower, v[0] + v[1] + v[2], upper).unwrap();
            let r = whole(&m);
            let least = crate::solve(&r, &opts(false, 10_000)).unwrap();
            assert_eq!(least.status, SolveStatus::Optimal);
            for u in [-3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0] {
                let (rows, x) = (BTreeSet::from([0]), least.x.as_ref().unwrap());
                let s = columns::at_prices(&r, &opts(true, 10_000), &rows, (&[u], x), (1e-7, 9999));
                let s = s.unwrap();
                let bound = s.bound;
                assert!(bound <= s.most, "{u}: {bound} {}", s.most);
                assert!(
                    bound <= least.objective.unwrap() + 1e-9,
                    "{u} in {lower}..{upper}"
                );
                checks += 1;
            }
        }
        assert_eq!(checks, 21);
    }

    /// Only what holds with equality has a force.
    #[test]
    fn multipliers_come_from_the_point() {
        for (sense, sign) in [(Minimize, 1.0), (Maximize, -1.0)] {
            let mut m = Model::new();
            let v = [(); 3].map(|()| m.add_var(Continuous, 0.0, 1.0).unwrap());
            let goal = (v[0] - 1.0).pow(2.0) + 2.0 * v[1].pow(2.0) + 7.0 * v[2];
            m.set_objective(sense, sign * goal).unwrap();
            m.add_constraint(0.4, v[0] + v[1] + v[2], 0.4).unwrap();
            m.add_constraint(f64::NEG_INFINITY, v[0] - v[1], 5.0)
                .unwrap();
            let r = whole(&m);
            // 2 (x - 1) + u = 0 and 4 y + u = 0 where x + y = 0.4: y < 0, so y = 0.
            let mut local = PounceLocal::new(&r).unwrap();
            let u = local.multipliers_by_distance(&[0.4, 0.0, 0.0], &r).unwrap();
            assert!((u[0] - 1.2).abs() < 1e-12 && u[1].abs() < 1e-12, "{u:?}");
        }
    }

    /// `sum c_j x_j` as little as possible for returns `sum a_ij x_j exp(-b_j x_j^2) >= r_i`.
    fn returns(n: usize, rows: usize, sense: ObjectiveSense) -> Model {
        let mut state = 5u64;
        let mut within = |lo: f64, hi: f64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * (state >> 12) as f64 / (1u64 << 52) as f64
        };
        let mut m = Model::new();
        let x: Vec<Var> = (0..n)
            .map(|_| m.add_var(Continuous, 0.0, 10.0).unwrap())
            .collect();
        let sign = if sense == Minimize { 1.0 } else { -1.0 };
        let cost = x
            .iter()
            .fold(Expr::from(0.0), |e, &x| e + within(1.0, 5.0) * x);
        m.set_objective(sense, sign * cost).unwrap();
        for _ in 0..rows {
            let of = |x: Var| within(0.5, 3.0) * (x * (-within(0.02, 0.2) * x.pow(2.0)).exp());
            let sum = x
                .iter()
                .copied()
                .map(of)
                .fold(Expr::from(0.0), |e, t| e + t);
            m.add_constraint(0.9 * n as f64, sum, f64::INFINITY)
                .unwrap();
        }
        m
    }

    /// Every variable goes to its global minimum by itself.
    #[test]
    fn a_budget_over_many_things_is_solved_by_its_prices() {
        for sense in [Minimize, Maximize] {
            let m = whole(&returns(30, 3, sense));
            let [with, without] = [true, false].map(|faces| {
                let s = crate::solve(&m, &opts(faces, 300)).unwrap();
                (s.status, s.objective.unwrap(), s.bound.unwrap())
            });
            assert_eq!(with.0, SolveStatus::Optimal, "{with:?}");
            assert_ne!(without.0, SolveStatus::Optimal, "no test: the tree does it");
            let sign = if sense == Minimize { 1.0 } else { -1.0 };
            assert!(sign * (with.1 - with.2) >= 0.0, "{with:?}");
            assert!(sign * (without.1 - with.1) >= -1e-3, "{with:?} {without:?}");
        }
    }

    /// Against the tree on small ones, which it closes.
    #[test]
    fn the_prices_of_a_budget_give_a_bound() {
        let mut checks = 0;
        for (n, rows) in [(2, 1), (3, 1), (3, 2), (4, 1)] {
            let m = whole(&returns(n, rows, Minimize));
            let mut local = PounceLocal::new(&m).unwrap();
            let least = crate::solve(&m, &opts(false, 50_000)).unwrap();
            assert_eq!(least.status, SolveStatus::Optimal);
            let look = |m: &ModelRepr, o: &SolveOptions, _: &mut PounceLocal| {
                let o = SolveOptions {
                    start: least.x.clone(),
                    ..o.clone()
                };
                Some(Solution {
                    status: SolveStatus::Unresolved,
                    ..crate::solve(m, &o).ok()?
                })
            };
            let s = solve(&m, &opts(true, 50_000), &mut local, look).expect("of this kind");
            let (bound, value) = (s.bound.unwrap(), least.objective.unwrap());
            assert!(bound <= value + 1e-9, "{n} {rows}: {bound} {value}");
            checks += 1;
        }
        assert_eq!(checks, 4);
    }

    #[test]
    fn other_models_are_left_alone() {
        let mut m = Model::new();
        let v = [(); 4].map(|()| m.add_var(Continuous, 0.1, 1.0).unwrap());
        // The block of `v[2]` and `v[3]` has a scale.
        let goal = v[0] * v[1] + v[2] * v[3] + v[2].exp();
        m.set_objective(Minimize, goal).unwrap();
        m.add_constraint(1.0, v[0] + v[2], 1.0).unwrap();
        let r = whole(&m);
        let mut local = PounceLocal::new(&r).unwrap();
        let look = |_: &ModelRepr, _: &SolveOptions, _: &mut PounceLocal| -> Option<Solution> {
            panic!("no search for a model of another kind")
        };
        assert!(solve(&r, &opts(true, 100), &mut local, look).is_none());
    }
}
