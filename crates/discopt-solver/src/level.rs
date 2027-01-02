//! A model that stays the same along a direction, without it.
//!
//! `(x - y)^2 + x - y` with free `x` and `y` has the value of `(0, 0)` at every `(t, t)`, so a
//! search over boxes has an unbounded box in which nothing is worse than its best point, and
//! splits it for ever. So does one of integers, `3 x - 6 y` with `x - 2 y >= 1/2`. This is that
//! model with fewer of its columns free.
//!
//! Let `D` be the directions of [`Moves`] along which the objective gains nothing, every row
//! gains room or nothing, and no bound is in the way. Some rows and bounds gain room along one
//! `d` of them, the others, `E`, along none: a row that one of them gained on is not in `E`. Then:
//!
//! - The rows that `d` gains room on can go. A point of the others with whole steps of `d` added
//!   is a point of all after enough of them, at the same value.
//!   Not one that says more than its two sides do: `sqrt(10 - z) + x <= 0` has room without end
//!   for a free `x`, and keeps `z <= 10`. A row with a function that has no value somewhere, or a
//!   quotient, stays, and is in `E`.
//! - What is left is the same along the whole space `N` of the directions that `E` does not change
//!   by, both ways. So a point has an image of the same value in which a column of `N` is 0, for
//!   a basis of `N` in echelon form, each vector with a column of its own. With integers only the
//!   lattice of `N` with whole entries there is used, and a column is one of `0..h` for the number
//!   `h` on the diagonal of its basis in Hermite form.
//!
//! All of this is in exact arithmetic on the numbers of the model, and so is what is claimed of
//! the model from a search of this one.
//!
//! `0.1`, `0.3` and `1/3` are binary fractions that tie only nearly ([`Level::near`]). For a model
//! with such numbers the directions are those of the fractions meant, and each keeps a column for
//! how far a point is along it: with `x = x' + t d`, a row `a x >= b` is `a x' + (a d) t >= b`,
//! where `a d` is 4e-17 or so and is scaled to about 1. That is what the numbers as stored gain
//! 16 digits out, and a search of this model sees it as one more column, while the ones without an
//! end are as good as gone. The model is a relaxation: `t` is not whole, and the rows that gain
//! room are left out. So its bound holds, and a point of it counts if the model accepts it.

use crate::linear::INF;
use crate::moves::{self, Line, Lines, Moves, Ways, SHUT};
use crate::{poly, remaining};
use discopt_core::bnb::point_check::{operands, CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_build::BuildRefusal;
use discopt_core::bnb::spatial_solve::{check_nesting, Solution, SolveOptions, SolveStatus};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::{stands_for, within, Columns};
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr,
    ObjectiveSense, VarInfo, VarType,
};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

type Q = BigRational;

/// The time to find the directions: a share of what is left, and at most this.
const SHARE: u32 = 20;
const MOST: Duration = Duration::from_secs(1);
/// Most work of the elimination: the squared lengths of the numbers, in words.
const WORK: u64 = 2_000_000;
/// The most values that an integer column keeps, and the largest entry of a step. Directions of
/// larger numbers are those of rounded ones, or of no use.
const LARGEST: f64 = 1000.0;
/// What a row gains along the direction of the linear program, if it gains anything.
const GAIN: f64 = 1e-6;
/// The steps of a column of [`Back::far`] that count as none.
const NO_STEP: f64 = 1e-9;
/// How far a whole number goes along a direction, for others to be added to it: short of 2^53.
const REACH: f64 = 9.0e15;
/// Most columns with an open side that are looked at.
const MAX_OPEN: usize = 2000;
/// The same before the rows are read, which shut some of them. That takes a second for 100,000.
const MAX_TO_READ: usize = 10 * MAX_OPEN;

/// The model without its level directions.
pub(crate) struct Level {
    pub(crate) model: ModelRepr,
    back: Arc<Back>,
    /// By the columns of [`Back::far`]: what a row or bound that was left out gains, which is to
    /// be at least 0, and how far each column goes, as a share of [`REACH`].
    room: Vec<Entries>,
    spans: Vec<Entries>,
}

/// What [`Level::nearly`] knows of a model that it does not solve.
pub(crate) struct Known {
    pub(crate) point: Option<CheckedPoint>,
    pub(crate) bound: Option<f64>,
    /// The relaxation has no end, and the model may have none.
    pub(crate) endless: bool,
}

/// Entries by column or row.
type Entries = Vec<(usize, f64)>;

/// The way between the points of the two.
struct Back {
    /// The columns fixed at 0 or taken down to fewer values, each with that number, 0 for a fixed
    /// one, and the step that does it: 1 in the first case. In this order.
    steps: Vec<(usize, f64, Entries)>,
    /// For a model of [`Level::near`] each step, in the order of their columns for how many of them
    /// there are, and how many a 1 in it stands for.
    far: Vec<(usize, f64)>,
    /// The direction of the rows that were left out, whole in the integers.
    up: Entries,
    /// These rows, each with what its body gains along that, and the same for bounds.
    rows: Entries,
    bounds: Entries,
}

/// A column written by others, by column: what [`eliminate`] finds.
type Solved = BTreeMap<usize, Line>;

/// The equations `lines` solved for as many columns, the first in `order` before others.
fn eliminate(lines: &[&Line], order: &[usize], ways: &[Ways]) -> Option<Solved> {
    let mut rank = vec![usize::MAX; ways.len()];
    order.iter().enumerate().for_each(|(k, &j)| rank[j] = k);
    let mut work = 0u64;
    let mut add = |to: &mut Line, by: &Q, line: &Line| {
        for (&k, v) in line {
            let term = by * v;
            let words = (term.numer().bits() + term.denom().bits()) / 64 + 1;
            work += words * words;
            let at = to.entry(k).or_insert_with(Q::zero);
            *at += term;
            if at.is_zero() {
                to.remove(&k);
            }
        }
        work <= WORK
    };
    let mut solved = Solved::new();
    for line in lines {
        let mut own: Line = (line.iter().filter(|(&j, _)| ways[j] != SHUT))
            .map(|(&j, v)| (j, v.clone()))
            .collect();
        let known: Vec<usize> = (own.keys().copied())
            .filter(|j| solved.contains_key(j))
            .collect();
        for j in known {
            let by = own.remove(&j).expect("one of its keys");
            if !add(&mut own, &by, &solved[&j]) {
                return None;
            }
        }
        let Some(&pivot) = own.keys().min_by_key(|&&j| rank[j]) else {
            continue;
        };
        let a = -own.remove(&pivot).expect("one of its keys");
        own.values_mut().for_each(|v| *v /= &a);
        for other in solved.values_mut() {
            if let Some(by) = other.remove(&pivot) {
                if !add(other, &by, &own) {
                    return None;
                }
            }
        }
        solved.insert(pivot, own);
    }
    Some(solved)
}

/// A basis of the directions that `solved` leaves, each with its own column of those that are
/// written by none, where it is 1 and the others are 0.
fn basis(solved: &Solved, ways: &[Ways]) -> Vec<(usize, Line)> {
    let free = (0..ways.len()).filter(|j| ways[*j] != SHUT && !solved.contains_key(j));
    free.map(|f| {
        let mut own: Line = (solved.iter())
            .filter_map(|(&p, by)| Some((p, by.get(&f)?.clone())))
            .collect();
        own.insert(f, Q::one());
        (f, own)
    })
    .collect()
}

/// `to - by * line`
fn take_off(to: &mut Line, by: &Q, line: &Line) {
    for (&k, v) in line {
        let at = to.entry(k).or_insert_with(Q::zero);
        *at -= by * v;
        if at.is_zero() {
            to.remove(&k);
        }
    }
}

fn entry(line: &Line, j: usize) -> Q {
    line.get(&j).cloned().unwrap_or_else(Q::zero)
}

/// Make the entries at `j` of all `lines` but one 0 by whole steps of one from another, as Euclid
/// does, and return the one that is left, with a positive entry. `None` where all are 0.
fn combine(lines: &mut Vec<Line>, j: usize) -> Option<Line> {
    loop {
        let (least, by) = (lines.iter().enumerate())
            .map(|(k, line)| (k, entry(line, j)))
            .filter(|(_, v)| !v.is_zero())
            .min_by(|a, b| a.1.abs().cmp(&b.1.abs()))?;
        let own = lines.swap_remove(least);
        for other in lines.iter_mut() {
            let times = (entry(other, j) / &by).floor();
            take_off(other, &times, &own);
        }
        if lines.iter().all(|other| !other.contains_key(&j)) {
            return Some(match by.is_negative() {
                true => own.into_iter().map(|(k, v)| (k, -v)).collect(),
                false => own,
            });
        }
        lines.push(own);
    }
}

/// The steps of `all`, a basis with a column each, that are whole at each of `integer`, as a basis
/// in which each has a 0 at the columns of those before it. With the column of each.
fn lattice(all: Vec<(usize, Line)>, integer: &BTreeSet<usize>, n: usize) -> Vec<(usize, Line)> {
    let (columns, mut steps): (Vec<usize>, Vec<Line>) = all.into_iter().unzip();
    let mut inside = BTreeSet::new();
    inside.extend(steps.iter().flat_map(|s| s.keys().copied()));
    for &j in inside.intersection(integer) {
        // `n` is no column: the entry that whole steps of 1 take out of `j`.
        let share = |step: &mut Line| {
            let own = entry(step, j);
            step.insert(n, own);
            step.retain(|_, v| !v.is_zero());
        };
        steps.iter_mut().for_each(share);
        steps.push(Line::from([(n, Q::one())]));
        combine(&mut steps, n);
        steps.retain(|s| !s.is_empty());
    }
    let mut out = Vec::with_capacity(columns.len());
    for f in columns {
        out.extend(combine(&mut steps, f).map(|step| (f, step)));
    }
    out
}

/// The numbers of `line` in floating point, if none is large.
fn plain(line: &Line) -> Option<Vec<(usize, f64)>> {
    let number = |(&j, v): (&usize, &Q)| Some((j, v.to_f64().filter(|f| f.abs() <= LARGEST)?));
    line.iter().map(number).collect()
}

impl Level {
    /// `None` for a model without level directions, or with none that a search would mind: of
    /// columns that occur only linearly and are no integers, where a linear program ends.
    pub(crate) fn of(model: &ModelRepr, opts: &SolveOptions) -> Option<Self> {
        Self::with(model, opts, false)
    }

    /// The same for directions that are level but for the rounding of the numbers of `model`.
    /// For [`Self::nearly`], and after [`Self::of`].
    pub(crate) fn near(model: &ModelRepr, opts: &SolveOptions) -> Option<Self> {
        Self::with(model, opts, true)
    }

    fn with(model: &ModelRepr, opts: &SolveOptions, near: bool) -> Option<Self> {
        let started = Instant::now();
        // Who knows the columns and rows of the model as given.
        let asked = opts.judge.is_some() || crate::falls::is_judged();
        let hooked = opts.completion.is_some() || discopt_core::caller_cuts::is_on();
        if asked || hooked || opts.switched {
            return None;
        }
        let whole = |j: &usize| model.variables[*j].var_type != VarType::Continuous;
        let side = |j: usize| {
            (model.variables[j].lb.iter().any(|l| *l <= -INF))
                || (model.variables[j].ub.iter().any(|u| *u >= INF))
        };
        let mut all = 0..model.variables.len();
        if all.clone().filter(|j| side(*j)).count() > MAX_TO_READ {
            return None;
        }
        if !all.any(|j| whole(&j) && side(j)) && !moves::bends(model, side) {
            return None;
        }
        let time = clock::budget(opts.time_limit.map_or(MOST, |t| MOST.min(t / SHARE)));
        check_nesting(model).ok()?;
        let _reading = poly::until(started.checked_add(time));
        let mut moves = Moves::of(model)?;
        // No direction gains room on a row that is a domain too: it stays as it is.
        let total = total(&model.arena);
        for (row, (sense, _)) in model.constraints.iter().zip(&mut moves.rows) {
            if !total[row.body.0] {
                *sense = ConstraintSense::Eq;
            }
        }
        moves.confine();
        let stored = moves;
        let fractions = match near {
            true => Some(stored.in_fractions()?),
            false => None,
        };
        let moves = fractions.as_ref().unwrap_or(&stored);
        let open: Vec<usize> = (0..model.n_vars)
            .filter(|&j| moves.ways[j] != SHUT)
            .collect();
        let of_use = |j: &usize| whole(j) || moves.still.iter().any(|line| line.contains_key(j));
        if open.len() > MAX_OPEN || !open.iter().any(of_use) {
            return None;
        }
        let left = time.saturating_sub(started.elapsed());
        let mut with_room = gains(moves, &open, left, opts)?;
        let sides = |&j: &usize| (j, (model.variables[j].lb[0], model.variables[j].ub[0]));
        with_room.sides = with_room.bounds.iter().map(sides).collect();
        let integer: BTreeSet<usize> = open.iter().copied().filter(whole).collect();
        // What gains room along no direction stays as it is along all of them.
        let mut ways = moves.ways.clone();
        for &j in &open {
            if moves.ways[j] != (true, true) && !with_room.bounds.contains(&j) {
                ways[j] = SHUT;
            }
        }
        let mut lines: Vec<&Line> = moves.still.iter().chain([&moves.goal]).collect();
        let kept = moves.rows.iter().enumerate();
        lines.extend(kept.filter_map(|(i, r)| (!with_room.rows.contains(&i)).then_some(&r.1)));
        lines.retain(|line| !line.is_empty());
        // First the directions without an integer.
        let mut order: Vec<usize> = open.iter().copied().filter(|j| ways[*j] != SHUT).collect();
        let all = basis(&eliminate(&lines, &order, &ways)?, &ways);
        if !all.iter().flat_map(|(_, d)| d.keys()).any(of_use) {
            return None;
        }
        let mut still = ways.clone();
        integer.iter().for_each(|&j| still[j] = SHUT);
        let smooth = basis(&eliminate(&lines, &order, &still)?, &still);
        // Then, with a column of each of those fixed, the others, which have each an integer that
        // the continuous columns are written by.
        let mut rest = ways.clone();
        smooth.iter().for_each(|(f, _)| rest[*f] = SHUT);
        // A column with an end, where it is known how far its direction goes.
        order.sort_by_key(|j| (whole(j), near && with_room.bounds.contains(j)));
        let rest = basis(&eliminate(&lines, &order, &rest)?, &rest);
        let rest = lattice(rest, &integer, model.n_vars);
        let mut less = model.clone();
        let mut steps = Vec::new();
        for (f, step) in smooth.iter().chain(&rest) {
            let values = entry(step, *f);
            let most = (values.clone() - Q::one()).to_f64()?;
            let fixed = !integer.contains(f);
            let (v, step) = (&mut less.variables[*f], plain(step)?);
            (v.lb[0], v.ub[0]) = (0.0, if fixed { 0.0 } else { most });
            steps.push((*f, if fixed { 0.0 } else { most + 1.0 }, step));
        }
        let up = match with_room.is_empty() {
            true => Line::new(),
            false => with_room.direction(moves, &smooth.iter().chain(&rest).collect::<Vec<_>>())?,
        };
        let fixed: BTreeSet<usize> = steps.iter().map(|s| s.0).collect();
        let mut bounds = Vec::new();
        for &j in with_room.bounds.iter() {
            bounds.push((j, entry(&up, j).to_f64()?));
            let v = &mut less.variables[j];
            if !fixed.contains(&j) {
                (v.lb[0], v.ub[0]) = (f64::NEG_INFINITY, f64::INFINITY);
            }
        }
        let gain = |i: usize| Some((i, along(&moves.rows[i].1, &up).to_f64()?));
        let rows: Option<Vec<_>> = with_room.rows.iter().map(|&i| gain(i)).collect();
        let mut at = 0..;
        (less.constraints).retain(|_| !with_room.rows.contains(&at.next().expect("without end")));
        let (mut far, mut room, mut spans) = (Vec::new(), Vec::new(), Vec::new());
        if near {
            let all: Vec<&(usize, Line)> = smooth.iter().chain(&rest).collect();
            far = drifts(&mut less, &stored, &with_room, &all)?;
            let by_step = |of: &dyn Fn(&Line) -> Q, size: Option<f64>| -> Option<Entries> {
                let own = all.iter().zip(&far).enumerate();
                let own: Option<Entries> = own
                    .map(|(k, (step, (_, scale)))| {
                        Some((model.n_vars + k, of(&step.1).to_f64()? * scale))
                    })
                    .collect();
                let mut own = own?;
                own.retain(|(_, v)| *v != 0.0);
                let most = own.iter().fold(0.0f64, |m, (_, v)| m.max(v.abs()));
                let size = size.unwrap_or(most);
                own.iter_mut().for_each(|(_, v)| *v /= size);
                Some(own)
            };
            for &i in &with_room.rows {
                let (sense, line) = &moves.rows[i];
                let up = *sense == ConstraintSense::Ge;
                let gain = |d: &Line| if up { along(line, d) } else { -along(line, d) };
                room.push(by_step(&gain, None)?);
            }
            for &j in &with_room.bounds {
                let up = moves.ways[j].1;
                let gain = |d: &Line| if up { entry(d, j) } else { -entry(d, j) };
                room.push(by_step(&gain, None)?);
            }
            let moved: BTreeSet<usize> = all.iter().flat_map(|s| s.1.keys().copied()).collect();
            for j in moved {
                spans.push(by_step(&|d: &Line| entry(d, j), Some(REACH))?);
            }
        }
        let back = Back {
            steps,
            far,
            up: plain(&up)?,
            rows: rows?,
            bounds,
        };
        Some(Level {
            model: less,
            back: Arc::new(back),
            room,
            spans,
        })
    }

    /// The model with no column further out than the share `reach` of [`REACH`], and no row or
    /// bound that was left out with less room there.
    fn within(&self, reach: f64) -> ModelRepr {
        let mut less = self.model.clone();
        let n = less.n_vars - self.back.far.len();
        for v in &mut less.variables[n..] {
            if v.lb[0] == v.ub[0] {
                (v.lb[0], v.ub[0]) = (f64::NEG_INFINITY, f64::INFINITY);
            }
        }
        let mut row = |own: &Entries, sense: ConstraintSense, rhs: f64| {
            let arena = &mut less.arena;
            let terms = (own.iter())
                .map(|&(j, v)| {
                    let left = arena.add(ExprNode::Constant(v));
                    let right = arena.add(ExprNode::Variable {
                        name: less.variables[j].name.clone(),
                        index: j,
                        size: 1,
                        shape: Vec::new(),
                    });
                    let op = BinOp::Mul;
                    arena.add(ExprNode::BinaryOp { op, left, right })
                })
                .collect();
            let body = arena.add(ExprNode::SumOver { terms });
            less.constraints.push(ConstraintRepr {
                body,
                sense,
                rhs,
                name: None,
            });
        };
        for own in self.room.iter().filter(|own| !own.is_empty()) {
            row(own, ConstraintSense::Ge, 0.0);
        }
        for own in self.spans.iter().filter(|own| !own.is_empty()) {
            row(own, ConstraintSense::Le, reach);
            row(own, ConstraintSense::Ge, -reach);
        }
        less
    }

    /// The answer for `model` from a relaxation of [`Self::near`], or what that says of it. `solve`
    /// is asked again for a point near enough to be written down, as whole numbers past 2^53 have
    /// gaps, and nearer where the objective there is only what rounding leaves of large numbers.
    pub(crate) fn nearly(
        &self,
        model: &ModelRepr,
        opts: &SolveOptions,
        solve: impl Fn(&ModelRepr, &SolveOptions) -> Result<Solution, BuildRefusal>,
    ) -> Result<Solution, Known> {
        let started = Instant::now();
        if let Some(log) = &opts.log {
            log.line(&format!(
                "directions along which only rounding changes anything: {}",
                self.drifting().count(),
            ));
        }
        let mut known = Known {
            point: None,
            bound: None,
            endless: false,
        };
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let Ok(mut check) = PointCheck::new(model) else {
            return Err(known);
        };
        let mut work = (0, 0);
        for reach in [None, Some(1.0), Some(0.1), Some(0.01)] {
            let less = reach.map(|share| self.within(share));
            let less = less.as_ref().unwrap_or(&self.model);
            let left = remaining(opts, started);
            let own = SolveOptions {
                time_limit: left.time_limit.map(|t| t / 8),
                start: opts.start.clone().map(|x| self.back.image(x)),
                finder: None,
                memory: None,
                ..left
            };
            let (from, of) = (Arc::clone(&self.back), model.clone());
            let found = {
                let _part = within("along directions that only rounding changes");
                let point = move |x: Vec<f64>, _| from.far_enough(&of, &x, 0.0);
                let _form = stands_for(less, model, Columns::Curved, point, |b| b);
                solve(less, &own)
            };
            let Ok(mut found) = found else {
                return Err(known);
            };
            work = (work.0 + found.nodes, work.1 + found.solutions);
            if reach.is_none() {
                if found.status == SolveStatus::Infeasible {
                    return Ok(found);
                }
                known.bound = found.bound.filter(|b| b.is_finite());
                known.endless = found.status == SolveStatus::Unbounded;
            }
            for more in [0.0, 1.0] {
                let Some(x) = &found.x else { break };
                let Ok(p) = check.check(&self.back.far_enough(model, x, more)) else {
                    continue;
                };
                let best = known.point.as_ref().map(|q| sign * q.objective);
                if best.is_none_or(|v| sign * p.objective < v) {
                    known.point = Some(p);
                }
                break;
            }
            let bound = known.bound.unwrap_or(-sign * f64::INFINITY);
            if let Some(p) = known.point.as_ref().filter(|p| {
                crate::linear::gap_closed(p.objective, bound, opts)
                    && check.stands(&p.x, opts.abs_gap.max(opts.rel_gap * p.objective.abs()))
            }) {
                found.status = SolveStatus::Optimal;
                (found.x, found.objective) = (Some(p.x.clone()), Some(p.objective));
                found.bound = Some(bound);
                (found.nodes, found.solutions) = work;
                return Ok(found);
            }
        }
        Err(known)
    }

    /// The columns of [`Back::far`] that a row or the objective follows.
    fn drifting(&self) -> impl Iterator<Item = &VarInfo> {
        let n = self.model.n_vars - self.back.far.len();
        self.model.variables[n..]
            .iter()
            .filter(|v| v.lb[0] < v.ub[0])
    }

    /// The answer for `model` from that of `solve` for this one, if it has one. `None` too where
    /// none of its points leads to one that `model` accepts.
    pub(crate) fn solve(
        &self,
        model: &ModelRepr,
        opts: &SolveOptions,
        solve: impl FnOnce(&ModelRepr, &SolveOptions) -> Result<Option<Solution>, BuildRefusal>,
    ) -> Option<Solution> {
        let started = Instant::now();
        if let Some(log) = &opts.log {
            let fixed = self.back.steps.iter().filter(|s| s.1 == 0.0).count();
            log.line(&format!(
                "directions along which nothing changes: {fixed} variables fixed, {} integers \
                 with few values, {} rows and {} bounds left out",
                self.back.steps.len() - fixed,
                self.back.rows.len(),
                self.back.bounds.len(),
            ));
        }
        let to = Arc::clone(&self.back);
        let own = SolveOptions {
            start: opts.start.clone().map(|x| self.back.image(x)),
            finder: (opts.finder.clone()).map(|f| f.then(move |x| to.image(x.to_vec()))),
            memory: None,
            ..remaining(opts, started)
        };
        let (from, of) = (Arc::clone(&self.back), model.clone());
        let mut found = {
            let _part = within("without the directions it stays the same along");
            let point = move |x: Vec<f64>, _| from.far_enough(&of, &x, 0.0);
            let _form = stands_for(&self.model, model, Columns::Curved, point, |b| b);
            solve(&self.model, &own).ok()??
        };
        let Some(x) = found.x.take() else {
            return Some(found);
        };
        let mut check = PointCheck::new(model).ok()?.switched(opts.switched);
        // One more step for a row that is met but for rounding.
        let mut points = [0.0, 1.0, 10.0].iter();
        let p =
            points.find_map(|&more| check.check(&self.back.far_enough(model, &x, more)).ok())?;
        let value = found.objective.replace(p.objective);
        found.x = Some(p.x);
        if found.status == SolveStatus::Optimal && value != found.objective {
            let closed = |(v, b)| crate::linear::gap_closed(v, b, opts);
            if !found.objective.zip(found.bound).is_some_and(closed) {
                return None;
            }
        }
        Some(found)
    }
}

/// Gives each of `steps` a column in `less`, where the rows without room and the objective follow
/// it by what they gain in the numbers of `stored`, and returns these. It is fixed at 0 where that
/// is nothing. `None` where it is for all, or a function would follow, or a number of it is none
/// that can be stored.
fn drifts(
    less: &mut ModelRepr,
    stored: &Moves,
    with_room: &Room,
    steps: &[&(usize, Line)],
) -> Option<Vec<(usize, f64)>> {
    let mut far = Vec::new();
    let mut terms: Vec<Vec<ExprId>> = vec![Vec::new(); stored.rows.len() + 1];
    for (k, (f, step)) in steps.iter().enumerate() {
        if stored.still.iter().any(|line| !along(line, step).is_zero()) {
            return None;
        }
        // The objective is last.
        let lines = stored.rows.iter().map(|r| &r.1).chain([&stored.goal]);
        let own: Vec<(usize, Q)> = (lines.enumerate())
            .filter(|(i, _)| !with_room.rows.contains(i))
            .map(|(i, line)| (i, along(line, step)))
            .filter(|(_, v)| !v.is_zero())
            .collect();
        let most = own.iter().map(|(_, v)| v.abs()).max();
        let scale = match &most {
            Some(most) => 2.0f64.powi(-most.to_f64()?.log2().floor() as i32),
            None => 2.0f64.powi(52),
        };
        let by = poly::exact(scale)?;
        let j = less.n_vars;
        let name = format!("along {k}");
        let column = less.arena.add(ExprNode::Variable {
            name: name.clone(),
            index: j,
            size: 1,
            shape: Vec::new(),
        });
        for (i, v) in own {
            let v = v * &by;
            let mut own = v
                .to_f64()
                .filter(|f| poly::exact(*f).as_ref() == Some(&v))?;
            // The line of an objective is that of the one to minimize.
            if i == stored.rows.len() && less.objective_sense == ObjectiveSense::Maximize {
                own = -own;
            }
            let own = less.arena.add(ExprNode::Constant(own));
            terms[i].push(less.arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: own,
                right: column,
            }));
        }
        // `f` is one of `0..h` and `h t`, and has an end if its bound is one that gains room.
        let (mut lb, mut ub) = match most {
            Some(_) => (f64::NEG_INFINITY, f64::INFINITY),
            None => (0.0, 0.0),
        };
        let alone = steps.iter().filter(|s| s.1.contains_key(f)).count() == 1;
        if most.is_some() && alone && with_room.bounds.contains(f) {
            let h = entry(step, *f);
            let end = |v: Q| (v / &h / &by).to_f64();
            let side = with_room.sides[f];
            match stored.ways[*f].1 {
                true => lb = end(poly::exact(side.0)? - &h + Q::one())?.next_down(),
                false => ub = end(poly::exact(side.1)?)?.next_up(),
            }
        }
        less.variables.push(VarInfo {
            name,
            var_type: VarType::Continuous,
            offset: j,
            size: 1,
            shape: Vec::new(),
            lb: vec![lb],
            ub: vec![ub],
        });
        less.n_vars += 1;
        far.push((k, scale));
    }
    let goal = terms.pop()?;
    let arena = &mut less.arena;
    let mut add = |to: &mut ExprId, mut more: Vec<ExprId>| {
        if !more.is_empty() {
            more.insert(0, *to);
            *to = arena.add(ExprNode::SumOver { terms: more });
        }
    };
    let kept = (0..terms.len()).filter(|i| !with_room.rows.contains(i));
    for (i, row) in kept.zip(&mut less.constraints) {
        add(&mut row.body, std::mem::take(&mut terms[i]));
    }
    add(&mut less.objective, goal);
    let mut drifting = less.variables[less.n_vars - far.len()..].iter();
    let any = drifting.any(|v| v.lb[0] < v.ub[0]);
    any.then_some(far)
}

/// Which nodes have a value at every point, whatever the columns are. What is not known to have
/// one does not.
fn total(arena: &ExprArena) -> Vec<bool> {
    let number = |id: &ExprId| arena.try_constant_value_pub(*id);
    let mut all: Vec<bool> = Vec::with_capacity(arena.len());
    // A node stands after its operands.
    for id in 0..arena.len() {
        let node = arena.get(ExprId(id));
        let own = match node {
            ExprNode::BinaryOp { op, right, .. } => match op {
                BinOp::Add | BinOp::Sub | BinOp::Mul => true,
                BinOp::Div => number(right).is_some_and(|by| by != 0.0),
                BinOp::Pow => number(right).is_some_and(|by| by >= 0.0 && by.fract() == 0.0),
            },
            ExprNode::FunctionCall { func, .. } => matches!(
                func,
                MathFunc::Exp
                    | MathFunc::Expm1
                    | MathFunc::Sinh
                    | MathFunc::Cosh
                    | MathFunc::Sin
                    | MathFunc::Cos
                    | MathFunc::Atan
                    | MathFunc::Atan2
                    | MathFunc::Tanh
                    | MathFunc::Asinh
                    | MathFunc::Erf
                    | MathFunc::Sigmoid
                    | MathFunc::Softplus
                    | MathFunc::NormCdf
                    | MathFunc::LogNormCdf
                    | MathFunc::Abs
                    | MathFunc::Sign
                    | MathFunc::SignedPower(_)
                    | MathFunc::Min
                    | MathFunc::Max
            ),
            _ => true,
        };
        let of = |of: Vec<ExprId>| of.iter().all(|of| all[of.0]);
        let own = own && operands_of(node).is_some_and(of);
        all.push(own);
    }
    all
}

/// The operands of a node of scalars, a column among them.
fn operands_of(node: &ExprNode) -> Option<Vec<ExprId>> {
    match node {
        ExprNode::Variable { .. } => Some(Vec::new()),
        _ => operands(node).ok(),
    }
}

/// `line` of `d`
fn along(line: &Line, d: &Line) -> Q {
    line.iter().filter_map(|(j, c)| Some(c * d.get(j)?)).sum()
}

/// The rows and bounds that gain room along a direction, the same one for all, and that.
#[derive(Default)]
struct Room {
    rows: BTreeSet<usize>,
    bounds: BTreeSet<usize>,
    near: Vec<f64>,
    /// The bounds of these columns.
    sides: BTreeMap<usize, (f64, f64)>,
}

/// What can gain room along a direction that costs nothing: a linear program, in floating point.
fn gains(moves: &Moves, open: &[usize], time: Duration, opts: &SolveOptions) -> Option<Room> {
    let mut lp = Lines::new(&moves.ways);
    let eq = ConstraintSense::Eq;
    for line in moves.still.iter().chain([&moves.goal]) {
        if !line.is_empty() {
            lp.row(line, eq)?;
        }
    }
    let (mut goal, mut rows, mut bounds) = (Line::new(), Vec::new(), Vec::new());
    // What is gained counts up to 1, as a direction has no length.
    let mut gain = |lp: &mut Lines, line: &Line, sign: Q| {
        let most = (line.values()).fold(Q::zero(), |m, v| if v.abs() > m { v.abs() } else { m });
        let own = lp.column(0.0, 1.0);
        let mut line: Line = line.iter().map(|(&j, v)| (j, v * &sign / &most)).collect();
        line.insert(own, -Q::one());
        goal.insert(own, -Q::one());
        lp.row(&line, ConstraintSense::Ge)?;
        Some(own)
    };
    for (i, (sense, line)) in moves.rows.iter().enumerate() {
        match sense {
            _ if line.is_empty() => {}
            ConstraintSense::Eq => lp.row(line, eq)?,
            ConstraintSense::Ge => rows.push((i, gain(&mut lp, line, Q::one())?)),
            ConstraintSense::Le => rows.push((i, gain(&mut lp, line, -Q::one())?)),
        }
    }
    for &j in open.iter().filter(|&&j| moves.ways[j] != (true, true)) {
        let sign = if moves.ways[j].1 { Q::one() } else { -Q::one() };
        bounds.push((j, gain(&mut lp, &Line::from([(j, Q::one())]), sign)?));
    }
    if goal.is_empty() {
        return Some(Room::default());
    }
    let own = SolveOptions {
        time_limit: Some(time),
        interrupt: opts.interrupt.clone(),
        ..SolveOptions::default()
    };
    let found = {
        let _part = within(crate::NO_END);
        crate::solve(&lp.minimize(&goal)?, &own).ok()?
    };
    let near = (found.x).filter(|_| found.status == SolveStatus::Optimal)?;
    let some = |all: Vec<(usize, usize)>| {
        let all = all.into_iter().filter(|(_, own)| near[*own] > GAIN);
        all.map(|(i, _)| i).collect()
    };
    let (rows, bounds) = (some(rows), some(bounds));
    Some(Room {
        rows,
        bounds,
        near,
        sides: BTreeMap::new(),
    })
}

impl Room {
    fn is_empty(&self) -> bool {
        self.rows.is_empty() && self.bounds.is_empty()
    }

    /// The direction along which all of these gain room and nothing else changes: a sum of whole
    /// `steps`, which are in echelon form, with the simplest numbers near to that of the linear
    /// program.
    fn direction(&self, moves: &Moves, steps: &[&(usize, Line)]) -> Option<Line> {
        let mut near = self.near.clone();
        let mut times = Vec::with_capacity(steps.len());
        for (f, step) in steps {
            let own = near[*f] / entry(step, *f).to_f64()?;
            for (&j, v) in step {
                near[j] -= own * v.to_f64()?;
            }
            times.push(own);
        }
        let size = times.iter().fold(0.0f64, |m, t| m.max(t.abs()));
        (0..20).find_map(|k| {
            let parts = 2.0f64.powi(k) / size;
            let mut d = Line::new();
            for (by, (_, step)) in times.iter().zip(steps) {
                take_off(&mut d, &-poly::exact((by * parts).round())?, step);
            }
            let gains = |line: &Line, sense| {
                let own = along(line, &d);
                match sense {
                    ConstraintSense::Le => own.is_negative(),
                    _ => own.is_positive(),
                }
            };
            let side = |j: usize| match moves.ways[j].1 {
                true => ConstraintSense::Ge,
                false => ConstraintSense::Le,
            };
            let all = (self.rows.iter()).all(|&i| gains(&moves.rows[i].1, moves.rows[i].0))
                && (self.bounds.iter()).all(|&j| gains(&Line::from([(j, Q::one())]), side(j)));
            all.then_some(d)
        })
    }
}

impl Back {
    /// The point of the smaller model that `x` stands for.
    fn image(&self, mut x: Vec<f64>) -> Vec<f64> {
        let mut all = Vec::with_capacity(self.steps.len());
        for (f, values, step) in &self.steps {
            let times = match *values {
                0.0 => x[*f],
                h => (x[*f] / h).floor(),
            };
            step.iter().for_each(|&(j, v)| x[j] -= times * v);
            all.push(times);
        }
        x.extend(self.far.iter().map(|&(k, scale)| all[k] / scale));
        x
    }

    /// `x` and as many steps as all rows and bounds of `model` need, and `more`.
    fn far_enough(&self, model: &ModelRepr, x: &[f64], more: f64) -> Vec<f64> {
        let (x, along) = x.split_at(model.n_vars);
        let mut x = x.to_vec();
        for (t, &(k, scale)) in along.iter().zip(&self.far) {
            // What is 0 but for a tolerance would be millions of steps.
            if t.abs() > NO_STEP {
                let times = (t * scale).round();
                (self.steps[k].2.iter()).for_each(|&(j, v)| x[j] += times * v);
            }
        }
        let x = &x[..];
        let mut times = 0.0f64;
        for &(i, gain) in &self.rows {
            let row = &model.constraints[i];
            times = times.max((row.rhs - model.evaluate_expr(row.body, x)) / gain);
        }
        for &(j, gain) in &self.bounds {
            let v = &model.variables[j];
            let end = if gain > 0.0 { v.lb[0] } else { v.ub[0] };
            times = times.max((end - x[j]) / gain);
        }
        let times = times.ceil() + more;
        let mut x = x.to_vec();
        self.up.iter().for_each(|&(j, v)| x[j] += times * v);
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole as repr;
    use crate::{solve, solve_if_convex, Expr, Model, ObjectiveSense, Var};

    const OPEN: f64 = f64::INFINITY;

    /// xorshift
    struct Random(u64);

    impl Random {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 20) % n
        }

        fn number(&mut self, most: i64) -> f64 {
            (self.below(2 * most as u64 + 1) as i64 - most) as f64
        }
    }

    fn sum(a: &[f64], x: &[Var]) -> Expr {
        (a.iter().zip(x)).fold(Expr::from(0.0), |sum, (&a, &x)| sum + a * x)
    }

    /// A model of whole numbers. Its rows, and at times a square, are made of few lines, so that
    /// most of these stay the same along some directions.
    fn random(r: &mut Random) -> Model {
        let n = 2 + r.below(3) as usize;
        let mut m = Model::new();
        let x: Vec<Var> = (0..n)
            .map(|_| {
                let kind = [VarType::Continuous, VarType::Integer][r.below(2) as usize];
                let lo = [-OPEN, -OPEN, -3.0][r.below(3) as usize];
                let hi = [OPEN, OPEN, 4.0][r.below(3) as usize];
                m.add_var(kind, lo, hi).unwrap()
            })
            .collect();
        let count = 1 + r.below(2) as usize;
        let lines: Vec<Vec<f64>> = (0..count)
            .map(|_| (0..n).map(|_| r.number(6)).collect())
            .collect();
        let mut of = || {
            let by: Vec<f64> = (0..count).map(|_| r.number(2)).collect();
            (0..n)
                .map(|j| by.iter().zip(&lines).map(|(b, l)| b * l[j]).sum())
                .collect::<Vec<f64>>()
        };
        let (cost, square, rows) = (of(), of(), [of(), of()]);
        // What has no value everywhere, of one of the lines. That is whole, and no end of these
        // domains is, where rounding would decide.
        let inner = sum(&lines[0], &x);
        let domain = match r.below(8) {
            0 => (r.number(6) + 0.5 - inner).sqrt(),
            1 => (inner + r.number(6) + 0.5).log(),
            2 => (0.3 * inner).asin(),
            3 => (inner + 0.5).pow(-1.0),
            _ => Expr::from(0.0),
        };
        for (k, row) in rows.iter().enumerate() {
            let side = r.number(8) + 0.5 * (k as f64);
            let mut body = sum(row, &x);
            if k == 0 {
                body += domain.clone();
            }
            m.add_constraint(-OPEN, body, side.abs()).unwrap();
        }
        let mut objective = sum(&cost, &x);
        if r.below(2) == 0 {
            objective += sum(&square, &x).pow(2.0);
        }
        m.set_objective(ObjectiveSense::Minimize, objective)
            .unwrap();
        m
    }

    fn holds(m: &ModelRepr, x: &[f64]) -> bool {
        let inside = m.variables.iter().zip(x).all(|(v, &x)| {
            let whole = v.var_type == VarType::Continuous || x.fract() == 0.0;
            whole && v.lb[0] <= x && x <= v.ub[0]
        });
        let row = |c: &discopt_core::expr::ConstraintRepr| {
            let own = m.evaluate_expr(c.body, x);
            match c.sense {
                ConstraintSense::Le => own <= c.rhs + 1e-9,
                ConstraintSense::Ge => own >= c.rhs - 1e-9,
                ConstraintSense::Eq => (own - c.rhs).abs() <= 1e-9,
            }
        };
        inside && m.constraints.iter().all(row)
    }

    /// Each point of the one is a point of the other at the same value, so that neither is better:
    /// what a search of the smaller one proves holds for the model.
    #[test]
    fn points_lead_there_and_back() {
        let mut r = Random(0x2545_f491_4f6c_dd1d);
        let (mut models, mut there, mut back, mut with_room) = (0, 0, 0, 0);
        for _ in 0..400 {
            let m = repr(&random(&mut r));
            let Some(less) = Level::of(&m, &SolveOptions::default()) else {
                continue;
            };
            models += 1;
            with_room += usize::from(!less.back.up.is_empty());
            let value = |m: &ModelRepr, x: &[f64]| m.evaluate_expr(m.objective, x);
            for _ in 0..60 {
                let x: Vec<f64> = (0..m.n_vars).map(|_| r.number(12)).collect();
                if holds(&m, &x) {
                    let own = less.back.image(x.clone());
                    assert!(holds(&less.model, &own), "{x:?} -> {own:?}");
                    let gap = value(&m, &x) - value(&less.model, &own);
                    assert!(gap.abs() <= 1e-6, "{x:?} -> {own:?}: {gap}");
                    there += 1;
                }
                let own: Vec<f64> = (less.model.variables.iter().zip(&x))
                    .map(|(v, x)| x.clamp(v.lb[0], v.ub[0]))
                    .collect();
                if holds(&less.model, &own) {
                    let x = less.back.far_enough(&m, &own, 0.0);
                    assert!(holds(&m, &x), "{own:?} -> {x:?}");
                    let gap = value(&m, &x) - value(&less.model, &own);
                    assert!(gap.abs() <= 1e-6, "{own:?} -> {x:?}: {gap}");
                    back += 1;
                }
            }
        }
        let counts = (models, with_room, there, back);
        assert!(models >= 100 && with_room >= 30, "{counts:?}");
        assert!(there >= 1000 && back >= 1000, "{counts:?}");
    }

    fn opts() -> SolveOptions {
        SolveOptions {
            time_limit: Some(Duration::from_secs(20)),
            max_nodes: 20_000,
            ..SolveOptions::default()
        }
    }

    fn closes(m: &Model, best: f64) {
        let m = repr(m);
        let s = solve(&m, &opts()).unwrap();
        assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
        assert!((s.objective.unwrap() - best).abs() < 1e-5, "{s:?}");
        assert!(PointCheck::new(&m).unwrap().check(&s.x.unwrap()).is_ok());
    }

    /// `(x - y)^2 + x - y` is -1/4 on a whole line. The search split an open box for ever.
    #[test]
    fn a_square_of_a_difference_closes() {
        let mut m = Model::new();
        let [x, y] = [(); 2].map(|()| m.add_var(VarType::Continuous, -OPEN, OPEN).unwrap());
        let sense = ObjectiveSense::Minimize;
        m.set_objective(sense, (x - y).pow(2.0) + x - y).unwrap();
        closes(&m, -0.25);
        let s = solve_if_convex(&repr(&m), &opts(), None).unwrap().unwrap();
        assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
        // Not convex, and along another line.
        m.set_objective(sense, (x + 2.0 * y).sin() + 0.1 * (x + 2.0 * y).pow(2.0))
            .unwrap();
        closes(&m, -0.794_582_338);
    }

    /// The objective is a sum of the rows: the relaxation is flat, and no split of one integer
    /// raises the bound. `-9 x + 6 y` is a multiple of 3, and `8 x + 2 y + 8 z` is even.
    #[test]
    fn a_flat_milp_closes() {
        let free = |m: &mut Model| m.add_var(VarType::Integer, -OPEN, OPEN).unwrap();
        let mut m = Model::new();
        let [x, y] = [(); 2].map(|()| free(&mut m));
        m.add_constraint(1.0, 6.0 * y - 9.0 * x, OPEN).unwrap();
        m.set_objective(ObjectiveSense::Minimize, 18.0 * y - 27.0 * x)
            .unwrap();
        closes(&m, 9.0);
        let mut m = Model::new();
        let [x, y, z] = [(); 3].map(|()| free(&mut m));
        m.add_constraint(3.0, 8.0 * x + 2.0 * y + 8.0 * z, OPEN)
            .unwrap();
        m.add_constraint(10.0, x - 3.0 * y - 3.0 * z, OPEN).unwrap();
        m.set_objective(ObjectiveSense::Minimize, 26.0 * x + 18.0 * z)
            .unwrap();
        closes(&m, 32.0);
    }

    /// `1/3` in floating point is not a third: the two columns tie only nearly, and far out the
    /// model has better points than `x - y / 3` has.
    #[test]
    fn what_ties_only_nearly_stays() {
        for (by, times, ties) in [(0.25, 4.0, true), (1.0 / 3.0, 3.0, false)] {
            let mut m = Model::new();
            let [x, y] = [(); 2].map(|()| m.add_var(VarType::Integer, -OPEN, OPEN).unwrap());
            m.add_constraint(0.5, x - by * y, OPEN).unwrap();
            m.set_objective(ObjectiveSense::Minimize, times * x - y)
                .unwrap();
            let less = Level::of(&repr(&m), &SolveOptions::default());
            assert_eq!(less.is_some(), ties, "{by}");
        }
    }

    /// `f(z) + x <= 0` has room without end for a free `x`, and keeps `z` where `f` has a value:
    /// without the row the objective had no end.
    #[test]
    fn a_row_that_is_a_domain_too_stays() {
        // With the sign of `z` in the objective, and the end of the domain on that side.
        type Case = (fn(Var) -> Expr, f64, f64);
        let cases: [Case; 14] = [
            (|z| (10.0 - z).sqrt(), -1.0, 10.0),
            (|z| (10.0 - z).pow(1.5), -1.0, 10.0),
            (|z| (z + 5.0).log(), 1.0, -5.0),
            (|z| (z + 5.0).log2(), 1.0, -5.0),
            (|z| (z + 5.0).log10(), 1.0, -5.0),
            (|z| (z + 5.0).log1p(), 1.0, -6.0),
            (|z| (z + 5.0).pow(-0.5), 1.0, -5.0),
            (|z| z.asin(), -1.0, 1.0),
            (|z| z.acos(), 1.0, -1.0),
            (|z| z.atanh(), -1.0, 1.0),
            (|z| z.acosh(), 1.0, 1.0),
            (|z| (z - 2.0).entropy(), 1.0, 2.0),
            (|z| (z - 2.0) * (z - 2.0).log(), 1.0, 2.0),
            (|z| (1.0 + z.exp()).log() * (z - 2.0).sqrt().sin(), 1.0, 2.0),
        ];
        let kinds = [VarType::Continuous, VarType::Integer];
        for (k, (f, sign, end)) in cases.into_iter().enumerate() {
            for (kind, flat) in kinds.into_iter().flat_map(|k| [(k, false), (k, true)]) {
                let mut m = Model::new();
                let mut free = |kind| m.add_var(kind, -OPEN, OPEN).unwrap();
                let (z, x) = (free(VarType::Continuous), free(kind));
                let [u, v] = [(); 2].map(|()| free(VarType::Continuous));
                m.add_constraint(-OPEN, f(z) + x, 0.0).unwrap();
                // With and without a direction that the objective is level along.
                let level = if flat { 1.0 } else { 0.0 };
                m.set_objective(ObjectiveSense::Minimize, sign * z + level * (u - v).sin())
                    .unwrap();
                let m = repr(&m);
                let s = solve(&m, &opts()).unwrap();
                let case = format!("{k} {kind:?} {flat}: {s:?}");
                assert_eq!(s.status, SolveStatus::Optimal, "{case}");
                let (value, bound) = (s.objective.unwrap(), s.bound.unwrap());
                let best = sign * end - level;
                assert!(
                    (value - best).abs() < 1e-3 && bound <= best + 1e-6,
                    "{case}"
                );
                assert!(PointCheck::new(&m).unwrap().check(&s.x.unwrap()).is_ok());
            }
        }
    }

    /// A quotient has no value at one place only, and a row with one keeps that out.
    #[test]
    fn a_row_with_a_quotient_stays() {
        let quotients: [fn(Var) -> Expr; 3] =
            [|z| 1.0 / z, |z| z.pow(-1.0), |z| (z + 1.0) / (z * z + z)];
        for f in quotients {
            for kind in [VarType::Continuous, VarType::Integer] {
                let mut m = Model::new();
                let z = m.add_var(VarType::Integer, -OPEN, 3.0).unwrap();
                let x = m.add_var(kind, -OPEN, OPEN).unwrap();
                m.add_constraint(-OPEN, f(z) + x, 0.0).unwrap();
                m.set_objective(ObjectiveSense::Minimize, (z - 0.25).pow(2.0))
                    .unwrap();
                closes(&m, 0.5625);
            }
        }
        // By a number it has one everywhere, and the row may go.
        for stays in [false, true] {
            let mut m = Model::new();
            let [x, u, v] = [(); 3].map(|()| m.add_var(VarType::Continuous, -OPEN, OPEN).unwrap());
            let z = m.add_var(VarType::Continuous, -1.0, 1.0).unwrap();
            let body = if stays { 1.0 / z } else { z.exp() / 3.0 };
            m.add_constraint(-OPEN, body + x, 0.0).unwrap();
            m.set_objective(ObjectiveSense::Minimize, (u - v).sin() + z)
                .unwrap();
            let less = Level::of(&repr(&m), &SolveOptions::default()).unwrap();
            assert_eq!(less.model.constraints.len(), usize::from(stays));
        }
    }

    /// Three whole numbers and maybe a continuous one, in rows of thirds and tenths, where the
    /// objective is made of the rows but for rounding.
    fn nearly_level(r: &mut Random) -> Model {
        const NUMBERS: [f64; 9] = [
            1.0 / 3.0,
            2.0 / 3.0,
            0.1,
            0.2,
            0.7,
            1.0,
            2.0,
            1.3,
            0.1 * 3.0,
        ];
        let mut m = Model::new();
        let n = 3 + r.below(2) as usize;
        let x: Vec<Var> = (0..n)
            .map(|j| {
                let kind = [VarType::Integer, VarType::Continuous][usize::from(j == 3)];
                let lo = [-OPEN, -OPEN, -3.0][r.below(3) as usize];
                let hi = [OPEN, OPEN, 5.0][r.below(3) as usize];
                m.add_var(kind, lo, hi).unwrap()
            })
            .collect();
        let mut line = || -> Vec<f64> {
            let sign = |r: &mut Random| [1.0, 1.0, -1.0][r.below(3) as usize];
            (0..n)
                .map(|_| sign(r) * NUMBERS[r.below(9) as usize])
                .collect()
        };
        let rows = [line(), line()];
        let by = [1.0 + r.below(2) as f64, r.below(2) as f64];
        let cost: Vec<f64> = (0..n)
            .map(|j| by[0] * rows[0][j] + by[1] * rows[1][j])
            .collect();
        for row in &rows {
            let side = r.number(60) / 10.0;
            m.add_constraint(side, sum(row, &x), OPEN).unwrap();
        }
        m.set_objective(ObjectiveSense::Minimize, sum(&cost, &x))
            .unwrap();
        m
    }

    /// The exact value of the linear `body` at `x`.
    fn exactly(m: &ModelRepr, body: ExprId, x: &[f64]) -> Q {
        let plain = |j: usize| poly::Poly::line(j, Q::one(), Q::zero());
        let line = poly::Poly::of(m, body, &plain).unwrap();
        let term = |(at, c): (&poly::Monomial, &Q)| match at.first() {
            Some(&(j, _)) => c * poly::exact(x[j]).unwrap(),
            None => c.clone(),
        };
        line.0.iter().map(term).sum()
    }

    /// The relaxation has each point of the model, at the same value, in exact arithmetic: a
    /// bound of it is one of the model. A step of a continuous column may be a fraction, and the
    /// way between the points is in floating point, which is then as far off as its numbers are.
    #[test]
    fn a_relaxation_has_every_point_of_the_model() {
        let mut r = Random(0x9e37_79b9_7f4a_7c15);
        let (mut models, mut exact, mut points) = (0, 0, 0);
        for _ in 0..600 {
            let m = repr(&nearly_level(&mut r));
            let Some(less) = Level::near(&m, &SolveOptions::default()) else {
                continue;
            };
            models += 1;
            exact += usize::from(m.n_vars == 3);
            let left_out: BTreeSet<usize> = less.back.rows.iter().map(|r| r.0).collect();
            for k in 0..40 {
                let far = [1i64, 1 << 20, 1 << 40][k % 3];
                let x: Vec<f64> = (m.variables.iter())
                    .map(|v| (r.number(50) * far as f64 + r.number(9)).clamp(v.lb[0], v.ub[0]))
                    .collect();
                let own = less.back.image(x.clone());
                let size = x.iter().fold(1.0f64, |m, v| m.max(v.abs()));
                let off = if m.n_vars == 3 { 0.0 } else { 1e-12 * size };
                let off = poly::exact(off).unwrap();
                let same = |body, other, what: &str| {
                    let gap = exactly(&m, body, &x) - exactly(&less.model, other, &own);
                    assert!(gap.abs() <= off, "{what} at {x:?}: {gap}");
                };
                // Its rows are those of the model that were kept, in their order.
                let mut kept = less.model.constraints.iter();
                for (i, row) in m.constraints.iter().enumerate() {
                    if !left_out.contains(&i) {
                        let other = kept.next().unwrap();
                        assert_eq!((row.sense, row.rhs), (other.sense, other.rhs));
                        same(row.body, other.body, "a row");
                    }
                }
                same(m.objective, less.model.objective, "the objective");
                for (v, x) in less.model.variables.iter().zip(&own) {
                    let off = off.to_f64().unwrap();
                    let inside = v.lb[0] - off <= *x && *x <= v.ub[0] + off;
                    // One that no number follows is left at 0.
                    let counts = v.name.starts_with("along") && v.lb[0] == v.ub[0];
                    assert!(inside || counts, "{x} in {}", v.name);
                }
                points += 1;
            }
        }
        assert!(
            models >= 200 && exact >= 80 && points >= 8_000,
            "{models} {exact}"
        );
    }

    /// What is said of such a model is so for every point that two of its columns in a grid and the
    /// third far out give, and a proven value has a point.
    #[test]
    fn nearly_level_models_are_proved() {
        let mut r = Random(0x0bad_cafe_1234_5678);
        let (mut closed, mut looked) = (0, 0);
        for k in 0..60 {
            let m = repr(&nearly_level(&mut r));
            let own = SolveOptions {
                time_limit: Some(Duration::from_secs(1)),
                max_nodes: 200,
                ..SolveOptions::default()
            };
            let s = solve(&m, &own).unwrap();
            closed += usize::from(
                s.status != SolveStatus::TimeLimit && s.status != SolveStatus::NodeLimit,
            );
            let allowed = poly::exact(1e-4).unwrap();
            let bound = match s.status {
                SolveStatus::Infeasible => poly::exact(1e300),
                _ => s.bound.and_then(poly::exact),
            };
            for _ in 0..4_000 {
                let far = [1.0, 1.0, 2.0f64.powi(20), 2.0f64.powi(48)][r.below(4) as usize];
                let x: Vec<f64> = (m.variables.iter())
                    .map(|v| (r.number(30) * far + r.number(30)).clamp(v.lb[0], v.ub[0]))
                    .collect();
                let rows = (m.constraints.iter())
                    .all(|c| exactly(&m, c.body, &x) >= poly::exact(c.rhs).unwrap());
                if let (true, Some(bound)) = (rows, &bound) {
                    looked += 1;
                    let value = exactly(&m, m.objective, &x);
                    assert!(
                        value + &allowed >= *bound,
                        "{k}: {x:?} is better than {bound}"
                    );
                }
            }
        }
        assert!(closed >= 50 && looked >= 10_000, "{closed} {looked}");
    }

    /// `2 x - 3 y` in thirds and tenths, with room only on one side: what it has by rounding is
    /// worth a row 1e15 steps out, and no whole numbers near 0 give it.
    #[test]
    fn a_milp_with_better_points_far_out_is_proved() {
        let mut m = Model::new();
        let x: Vec<Var> = (0..3)
            .map(|j| {
                let hi = [OPEN, OPEN, 4.0][j];
                m.add_var(VarType::Integer, -OPEN, hi).unwrap()
            })
            .collect();
        let y = m.add_var(VarType::Continuous, -4.0, OPEN).unwrap();
        let all: Vec<Var> = x.iter().copied().chain([y]).collect();
        for (row, side) in [
            ([1.0, 2.0, 1.0, 2.0], -1.5),
            ([-0.7, 3.0, -3.0, -0.7], 6.0),
            ([1.0, 3.0, -0.7, 3.0], -0.7999999999999998),
        ] {
            m.add_constraint(side, sum(&row, &all), OPEN).unwrap();
        }
        let cost = [0.30000000000000004, 5.0, -2.0, 1.3];
        m.set_objective(ObjectiveSense::Minimize, sum(&cost, &all))
            .unwrap();
        // 4.525 is the best of small numbers, and was all that was found.
        closes(&m, 4.5);
    }

    /// A model that is level in fractions, whose best point is near.
    #[test]
    fn a_milp_that_gains_nothing_far_out_is_proved() {
        let mut m = Model::new();
        let a = m.add_var(VarType::Integer, -3.0, OPEN).unwrap();
        let b = m.add_var(VarType::Integer, -OPEN, 5.0).unwrap();
        let c = m.add_var(VarType::Integer, -OPEN, OPEN).unwrap();
        let all = [a, b, c];
        for (row, side) in [
            ([-1.0, -0.7, -3.0], 0.40000000000000036),
            ([-0.7, -0.7, 0.1], 2.5999999999999996),
            ([3.0, -1.0, 0.3333333333333333], -6.666666666666667),
        ] {
            m.add_constraint(side, sum(&row, &all), OPEN).unwrap();
        }
        let cost = [0.7666666666666667, -0.5666666666666667, 0.14444444444444443];
        m.set_objective(ObjectiveSense::Minimize, sum(&cost, &all))
            .unwrap();
        closes(&m, -116.0 / 90.0);
    }

    /// The objective falls by 2e-16 in a step that no row minds. It had the bound -0.6, which
    /// is where the linear program ends for the numbers meant.
    #[test]
    fn what_falls_by_rounding_has_no_bound() {
        let mut m = Model::new();
        let a = m.add_var(VarType::Integer, -3.0, OPEN).unwrap();
        let b = m.add_var(VarType::Integer, -OPEN, OPEN).unwrap();
        let c = m.add_var(VarType::Continuous, -OPEN, OPEN).unwrap();
        let all = [a, b, c];
        for (row, side) in [
            ([5.0, -3.0, 0.1], 2.8),
            ([0.6666666666666666, 1.3, -0.6666666666666666], -6.2),
        ] {
            m.add_constraint(side, sum(&row, &all), OPEN).unwrap();
        }
        let cost = [10.666666666666666, -4.7, -0.4666666666666666];
        m.set_objective(ObjectiveSense::Minimize, sum(&cost, &all))
            .unwrap();
        for nodes in [1, 100, 20_000] {
            let own = SolveOptions {
                max_nodes: nodes,
                ..opts()
            };
            let s = solve(&repr(&m), &own).unwrap();
            assert_eq!(s.status, SolveStatus::Unbounded, "{nodes}");
            assert_eq!(s.bound, None, "{nodes}");
        }
    }
}
