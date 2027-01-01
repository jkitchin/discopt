//! A system in stages that is linear in its state for a given control, by dynamic programming
//! with bounds.
//!
//! In a reactor with a choice of catalyst along its length, a population with a harvest or a
//! switched linear system,
//!
//! ```text
//! min sum_k c_k(u_k) z_k + d_k(u_k)   with   W_k(u_k) z_k = O_k(u_k) z_(k-1) + f_k(u_k),   u_k in [0, 1]
//! ```
//!
//! all that is not linear is a control times a state. What a stage hands on is a few numbers `m`, and
//! the least cost to come from there, `V(m)`, is the least of many linear functions, one for each
//! choice of the later controls: it is concave. Where constants stand beside the states, 1 is one more
//! state, and `V(a m) = a V(m)` for `a >= 0`. With two states, or one and the 1, `V` is then given by
//! its values in the directions of a plane, and three things are known without a search:
//!
//! - Between two directions of a grid `V` is at least what their two values give as a linear function.
//! - For a control in `[a, b]` the next `m` is on the line between the ones for `a` and `b` but for
//!   at most `(b - a)^2 / 8` times a second derivative, and on a line a concave function is least at
//!   an end.
//! - `V(m + e) >= V(m) + V(e)`, so what is off the line costs no more than `V` of it.
//!
//! From the last stage to the first these give a lower bound of each `V`, and so one of the
//! model. The errors are of the second order in both widths whatever the number of controls, where a
//! tree splits each control. Ends of states and rows that do not give a state are left out, with a
//! price from the best point where they hold it, which keeps the bound (`docs/dev/performance/3042-stages.md`).

use crate::columns;
use crate::pounce_local::{Duals, PounceLocal};
use crate::timestep::{power_of, read, reads, Read, Term};
use discopt_core::bnb::curvature::Along;
use discopt_core::bnb::spatial_solve::{
    first_point, Solution, SolveMethod, SolveOptions, SolveStatus,
};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{ConstraintSense, ExprArena, ModelRepr, ObjectiveSense, VarInfo, VarType};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::Duration;

/// Of the time, the part that this may take.
const SHARE: u32 = 2;
/// Fewest stages. The search does well on fewer.
const FEWEST: usize = 3;
/// Most states of one stage.
const STATES: usize = 8;
/// Directions in a quarter of the plane for the first bound of `V`.
const ROUGH: usize = 250;
/// Directions in the cone that can be reached, and intervals of a control, at first.
const DIRECTIONS: usize = 500;
const INTERVALS: usize = 8;
/// The angles of a cone, in radians. A narrow one loses digits, one of half a plane is none.
const NARROWEST: f64 = 1e-3;
const WIDEST: f64 = 3.0;
/// What is added to each side of a cone, of its angle.
const WIDER: f64 = 1e-3;
/// Least share of a side of the cone in the direction of the best point.
const NEAREST: f64 = 1e-3;
/// Of the gap that the whole may have, the part for the intervals of the controls.
const FOR_CONTROLS: f64 = 0.25;
/// Of the gap that a part may have, what the next round is to leave.
const ENOUGH: f64 = 0.6;
/// How near the best point is to an end that holds it, of its value or of 1 if that is more.
const AT_END: f64 = 1e-4;
/// Of the gap, by how much other controls have to be better for a local solve from there.
const BETTER: f64 = 0.1;
/// Most values looked up in all; more than 32 bits hold.
const WORK: u64 = 20_000_000_000;
/// Most directions for a stage.
const FINEST: usize = 1_000_000;
/// Most values of controls in all stages.
const MOVES: usize = 1_000_000;
/// Most values of a control that takes whole numbers.
const WHOLE: f64 = 1_000.0;
/// Most values of `V` that are kept.
const KEPT: usize = 20_000_000;
/// What rounding may take from a value, of the largest that it is made of. A dozen operations on
/// `f64` take less than 1e-14.
const ROUND: f64 = 1e-12;
/// The value where nothing is known. A number, as `0 * -inf` is none and `min` passes over that.
const UNKNOWN: f64 = -1e300;

/// Whether a value is not made of [`UNKNOWN`].
fn known(v: f64) -> bool {
    v.is_finite() && v > 1e-100 * UNKNOWN
}

/// A sum of terms in the stage's control.
type Coef = Vec<Term>;
/// The control, and its value or values.
type Control = Option<(usize, Along)>;

fn along(arena: &ExprArena, of: &Coef, u: &Control) -> Option<Along> {
    let zero = (usize::MAX, Along::number(0.0));
    let (j, x) = u.as_ref().unwrap_or(&zero);
    of.iter().try_fold(Along::number(0.0), |all, t| {
        let mut own = Along::number(1.0);
        for &v in &t.num {
            own = own.times(&Along::number(v));
        }
        for &v in &t.den {
            own = own.times(&Along::number(v).power(-1.0)?);
        }
        for &f in &t.of {
            own = own.times(&Along::expression(arena, f, *j, x)?);
        }
        Some(all.plus(&own))
    })
}

/// `within z + into m + from = 0` for what comes in, `m' = out z + more` for what goes on, and the
/// cost `cost z + own`. What goes on is numbers of the next stage's rows or, where a control is on both
/// sides of these, the states themselves.
#[derive(Default)]
struct Stage {
    control: Option<usize>,
    states: Vec<usize>,
    within: Vec<Vec<Coef>>,
    into: Vec<Vec<Coef>>,
    from: Vec<Coef>,
    out: Vec<Vec<Coef>>,
    more: Vec<Coef>,
    cost: Vec<Coef>,
    own: Coef,
    /// Whether a constant counts from here on, and so 1 is a state.
    one: bool,
}

struct Chain {
    stages: Vec<Stage>,
    /// What the objective has beside the stages.
    constant: Coef,
    /// The stage of each state and control.
    stage_of: BTreeMap<usize, usize>,
    /// Rows that the stages do not hold, which can have a price.
    left: Vec<(usize, Vec<Part>)>,
}

/// Which variables are controls: for given values of these the rest is linear. `None` if there is
/// no such choice. What has no end is none. Of the two sides of a product it is the one with fewer
/// variables, or else that in fewer rows, or as `other` says. What is in no product can be either.
fn controls(
    model: &ModelRepr,
    (rows, goal): (&[Vec<Read>], &[Read]),
    other: bool,
) -> Option<Vec<Option<bool>>> {
    let n = model.n_vars;
    let mut side: Vec<Option<bool>> = (model.variables.iter())
        .map(|v| match v.var_type {
            VarType::Continuous if v.lb[0].is_finite() && v.ub[0].is_finite() => None,
            kind => Some(kind != VarType::Continuous),
        })
        .collect();
    let mut stands = vec![0; n];
    for row in rows {
        let on: BTreeSet<usize> = row.iter().flat_map(|(_, on)| reads(on)).collect();
        on.into_iter().for_each(|j| stands[j] += 1);
    }
    let mut beside: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for (t, on) in rows.iter().flatten().chain(goal) {
        let mut once = BTreeSet::new();
        for (&f, on) in t.of.iter().zip(on) {
            match power_of(&model.arena, f) {
                Some((j, 1.0)) if once.insert(j) => {}
                _ => on.iter().for_each(|&j| side[j] = Some(true)),
            }
        }
        match reads(on).into_iter().collect::<Vec<_>>()[..] {
            [] | [_] => {}
            [a, b] => {
                beside[a].insert(b);
                beside[b].insert(a);
            }
            _ => return None,
        }
    }
    // Each variable next to `from` and so on is on another side than what it is beside.
    let spread = |side: &mut Vec<Option<bool>>, from: usize| {
        let (mut part, mut stack) = (vec![from], vec![from]);
        while let Some(a) = stack.pop() {
            for &b in &beside[a] {
                match side[b] {
                    Some(_) if side[b] == side[a] => return None,
                    Some(_) => {}
                    None => {
                        side[b] = side[a].map(|v| !v);
                        part.push(b);
                        stack.push(b);
                    }
                }
            }
        }
        Some(part)
    };
    for j in (0..n).filter(|&j| side[j].is_some()).collect::<Vec<_>>() {
        spread(&mut side, j)?;
    }
    for j in 0..n {
        if side[j].is_none() && !beside[j].is_empty() {
            side[j] = Some(true);
            let part = spread(&mut side, j)?;
            let of = |control: bool| {
                let all = part.iter().filter(|&&j| side[j] == Some(control));
                all.fold((0, 0), |(n, rows), &j| (n + 1, rows + stands[j]))
            };
            let (controls, states) = (of(true), of(false));
            if controls > states || controls == states && other {
                part.iter().for_each(|&j| side[j] = side[j].map(|v| !v));
            }
        }
    }
    Some(side)
}

/// For each row one of its variables, each of them once; rows that are too many have none. `None` if
/// that leaves a variable out.
fn matched(on: &[BTreeSet<usize>]) -> Option<Vec<Option<usize>>> {
    let mut row_of: BTreeMap<usize, usize> = BTreeMap::new();
    let mut given: Vec<Option<usize>> = vec![None; on.len()];
    for start in 0..on.len() {
        // The rows from which a variable was first seen, until one that is free.
        let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
        let mut queue = VecDeque::from([start]);
        let mut free = None;
        'look: while let Some(r) = queue.pop_front() {
            for &j in &on[r] {
                if seen.contains_key(&j) {
                    continue;
                }
                seen.insert(j, r);
                match row_of.get(&j) {
                    Some(&other) => queue.push_back(other),
                    None => {
                        free = Some(j);
                        break 'look;
                    }
                }
            }
        }
        while let Some(j) = free {
            let r = seen[&j];
            row_of.insert(j, r);
            free = given[r].replace(j);
        }
    }
    (on.iter().flatten().all(|j| row_of.contains_key(j))).then_some(given)
}

/// The equations, as the variables in each that are no control: those that are sure to be states,
/// and those that can be either.
struct Equations {
    sure: Vec<BTreeSet<usize>>,
    either: Vec<BTreeSet<usize>>,
    rows_of: BTreeMap<usize, Vec<usize>>,
}

impl Equations {
    fn new(rows: &[Vec<Read>], is_state: impl Fn(usize) -> Option<bool>) -> Equations {
        let of = |want: Option<bool>| -> Vec<BTreeSet<usize>> {
            let all = rows
                .iter()
                .map(|row| row.iter().flat_map(|(_, on)| reads(on)));
            all.map(|on| on.filter(|&j| is_state(j) == want).collect())
                .collect()
        };
        let (sure, either) = (of(Some(true)), of(None));
        let mut rows_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (r, (a, b)) in sure.iter().zip(&either).enumerate() {
            a.iter()
                .chain(b)
                .for_each(|&j| rows_of.entry(j).or_default().push(r));
        }
        Equations {
            sure,
            either,
            rows_of,
        }
    }

    /// What row `r` can give beside what is `known`. Where there is a sure state, what can be either is
    /// a control.
    fn open(&self, r: usize, known: impl Fn(usize) -> bool) -> BTreeSet<usize> {
        let of = |on: &BTreeSet<usize>| on.iter().copied().filter(|&j| !known(j)).collect();
        let sure: BTreeSet<usize> = of(&self.sure[r]);
        if sure.is_empty() {
            of(&self.either[r])
        } else {
            sure
        }
    }

    /// Rows that give their states without others, apart for each end of a chain.
    fn starts(&self) -> Vec<Vec<usize>> {
        let mut alike: BTreeMap<BTreeSet<usize>, Vec<usize>> = BTreeMap::new();
        for r in 0..self.sure.len() {
            let open = self.open(r, |_| false);
            if (1..=STATES).contains(&open.len()) {
                alike.entry(open).or_default().push(r);
            }
        }
        alike.retain(|open, rows| open.len() <= rows.len());
        // States that stand in a row with each other are at one end.
        let given: BTreeMap<usize, usize> = (alike.keys().enumerate())
            .flat_map(|(k, open)| open.iter().map(move |&j| (j, k)))
            .collect();
        let mut out: Vec<Vec<usize>> = Vec::new();
        let all: Vec<&Vec<usize>> = alike.values().collect();
        let mut done = vec![false; all.len()];
        for first in 0..all.len() {
            let (mut part, mut stack) = (Vec::new(), vec![first]);
            while let Some(k) = stack.pop() {
                if std::mem::replace(&mut done[k], true) {
                    continue;
                }
                part.extend(all[k]);
                let open = self.open(all[k][0], |_| false);
                let near = open.iter().flat_map(|j| &self.rows_of[j]);
                let near = near.flat_map(|&r| self.sure[r].iter().chain(&self.either[r]));
                stack.extend(near.filter_map(|j| given.get(j)).filter(|&&k| !done[k]));
            }
            if !part.is_empty() {
                out.push(part);
            }
        }
        out
    }

    /// The stages from `start` on, each as its rows and the state that each of these gives; `None` if that
    /// does not give all that are sure to be states.
    fn grown(&self, start: &[usize]) -> Option<Vec<Vec<(usize, usize)>>> {
        let mut out: Vec<Vec<(usize, usize)>> = vec![Vec::new()];
        let mut known: BTreeSet<usize> = BTreeSet::new();
        let mut used = vec![false; self.sure.len()];
        let mut here: BTreeSet<usize> = start.iter().copied().collect();
        loop {
            let open = |r: usize| self.open(r, |j| known.contains(&j));
            let mut rows: Vec<(usize, BTreeSet<usize>)> = (here.iter())
                .filter(|&&r| !used[r])
                .map(|&r| (r, open(r)))
                .filter(|(_, open)| !open.is_empty())
                .collect();
            let all: BTreeSet<usize> = rows.iter().flat_map(|r| r.1.clone()).collect();
            if all.is_empty() {
                break;
            }
            if all.len() > STATES {
                return None;
            }
            // Equations between states of one stage.
            let more: BTreeSet<usize> = (all.iter().flat_map(|j| &self.rows_of[j]).copied())
                .filter(|r| !used[*r] && !here.contains(r))
                .collect();
            let more = more.into_iter().map(|r| (r, open(r)));
            rows.extend(more.filter(|(_, open)| open.is_subset(&all)));
            let sets: Vec<BTreeSet<usize>> = rows.iter().map(|r| r.1.clone()).collect();
            let given = matched(&sets)?;
            let stage: Vec<(usize, usize)> = (rows.iter().zip(given))
                .filter_map(|(row, j)| Some((row.0, j?)))
                .collect();
            stage.iter().for_each(|&(r, _)| used[r] = true);
            known.extend(&all);
            here = all.iter().flat_map(|j| &self.rows_of[j]).copied().collect();
            out.push(stage);
        }
        (self.sure.iter().flatten().all(|j| known.contains(j))).then_some(out)
    }
}

/// Where a control stands: in the rows of a stage, with states of this one, with states of the one
/// before or alone, and in the cost with a state.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Place {
    Own(usize),
    Before(usize),
    Alone(usize),
}

/// A term without the state it is a multiple of, that state, and the control in the rest.
type Part = (Term, Option<usize>, Option<usize>);

/// `None` if the term is not linear in the states or reads two controls.
fn parts(arena: &ExprArena, (t, on): &Read, control: &[bool]) -> Option<Part> {
    let mut out = Term {
        num: t.num.clone(),
        den: t.den.clone(),
        of: Vec::new(),
    };
    let mut state = None;
    for (&f, on) in t.of.iter().zip(on) {
        if on.iter().all(|&j| control[j]) {
            out.of.push(f);
            continue;
        }
        match power_of(arena, f) {
            Some((j, 1.0)) if state.is_none() => state = Some(j),
            _ => return None,
        }
    }
    let all: BTreeSet<usize> = reads(on).into_iter().filter(|&j| control[j]).collect();
    (all.len() < 2).then_some((out, state, all.first().copied()))
}

impl Chain {
    /// The first that there is; a model can have as many starts as it has stages, and each is tried
    /// until the `deadline`.
    fn of(model: &ModelRepr, deadline: Option<Instant>) -> Option<Chain> {
        if !model.variables.iter().all(|v| v.size == 1) {
            return None;
        }
        let arena = &model.arena;
        let (mut goal, rows) = read(model)?;
        // A variable that is fixed is a number. Rows that are no equations are left out.
        let ends = |j: usize| (model.variables[j].lb[0], model.variables[j].ub[0]);
        let put = |(t, on): &mut Read| {
            for k in (0..t.of.len()).rev() {
                let power = power_of(arena, t.of[k]);
                if let Some((j, p)) = power.filter(|&(j, _)| ends(j).0 == ends(j).1) {
                    let side = if p > 0.0 { &mut t.num } else { &mut t.den };
                    side.extend(vec![ends(j).0; p.abs() as usize]);
                    t.of.remove(k);
                    on.remove(k);
                }
            }
        };
        goal.iter_mut().for_each(put);
        let (mut kept, mut row_of, mut others) = (Vec::new(), Vec::new(), Vec::new());
        for (i, (mut row, c)) in rows.into_iter().zip(&model.constraints).enumerate() {
            row.iter_mut().for_each(put);
            if row.iter().all(|(_, on)| on.is_empty()) {
                continue;
            }
            if c.sense == ConstraintSense::Eq {
                kept.push(row);
                row_of.push(i);
            } else {
                others.push((i, row));
            }
        }
        let all = (&goal[..], &kept[..], &row_of[..], &others[..]);
        let tried = [false, true].map(|other| controls(model, (&kept, &goal), other));
        let second = tried[1].as_ref().filter(|s| Some(*s) != tried[0].as_ref());
        (tried[0].iter().chain(second)).find_map(|side| {
            let equations = Equations::new(&kept, |j| side[j].map(|control| !control));
            (equations.starts().iter())
                .take_while(|_| !clock::over(deadline))
                .filter_map(|start| equations.grown(start))
                .find_map(|stages| Chain::from(model, all, &stages))
        })
    }

    /// The chain with the states and rows of `grown`, for given controls one stage after the other.
    #[allow(clippy::type_complexity)]
    fn from(
        model: &ModelRepr,
        (goal, kept, row_of, others): (&[Read], &[Vec<Read>], &[usize], &[(usize, Vec<Read>)]),
        grown: &[Vec<(usize, usize)>],
    ) -> Option<Chain> {
        let arena = &model.arena;
        let ends = |j: usize| (model.variables[j].lb[0], model.variables[j].ub[0]);
        let level: BTreeMap<usize, usize> = (grown.iter().enumerate())
            .flat_map(|(k, rows)| rows.iter().map(move |&(_, j)| (j, k)))
            .collect();
        let control: Vec<bool> = (0..model.n_vars).map(|j| !level.contains_key(&j)).collect();
        let apart = |row: &[Read]| -> Option<Vec<Part>> {
            row.iter().map(|t| parts(arena, t, &control)).collect()
        };
        let goal = apart(goal)?;
        let given: Vec<(usize, usize)> = grown.iter().flatten().copied().collect();
        let used: BTreeSet<usize> = given.iter().map(|g| g.0).collect();
        let rows: Vec<Vec<Part>> = (given.iter())
            .map(|g| apart(&kept[g.0]))
            .collect::<Option<_>>()?;
        let rhs: Vec<f64> = (given.iter())
            .map(|g| model.constraints[row_of[g.0]].rhs)
            .collect();
        let unused = kept.iter().enumerate().filter(|(r, _)| !used.contains(r));
        let left = unused.map(|(r, row)| (row_of[r], row));
        let left = left.chain(others.iter().map(|(i, row)| (*i, row)));
        let left: Vec<_> = left.filter_map(|(i, row)| Some((i, apart(row)?))).collect();
        let given: Vec<usize> = given.into_iter().map(|g| g.1).collect();
        let last = level.values().copied().max()?;
        if last < FEWEST {
            return None;
        }
        let mut of_level: Vec<Vec<usize>> = vec![Vec::new(); last + 1];
        for (r, j) in given.iter().enumerate() {
            of_level[level[j]].push(r);
        }
        let mut places: BTreeMap<usize, BTreeSet<Place>> = BTreeMap::new();
        for (k, rows_here) in of_level.iter().enumerate() {
            for (_, state, c) in rows_here.iter().flat_map(|&r| &rows[r]) {
                let place = match state.map(|j| level[&j]) {
                    Some(l) if l == k => Place::Own(k),
                    Some(l) if l + 1 == k => Place::Before(k),
                    Some(_) => return None,
                    None => Place::Alone(k),
                };
                if let Some(c) = c {
                    places.entry(*c).or_default().insert(place);
                }
            }
        }
        for (_, state, c) in &goal {
            match (state, c) {
                (Some(j), None) => {
                    level.get(j)?;
                }
                (Some(j), Some(c)) => {
                    places
                        .entry(*c)
                        .or_default()
                        .insert(Place::Own(*level.get(j)?));
                }
                // A control in no row is a model of its own.
                (None, Some(c)) => {
                    places.get(c)?;
                }
                (None, None) => {}
            }
        }
        // The states of a stage are handed on, and not what the next one's rows make of them, where
        // a control is on both sides.
        let mut by_states = vec![false; last + 1];
        for p in places.values() {
            for place in p {
                if let Place::Before(k) = *place {
                    by_states[k] |= p.contains(&Place::Own(k));
                }
            }
        }
        let mut stage_of: BTreeMap<usize, usize> = BTreeMap::new();
        let mut control_of: Vec<Option<usize>> = vec![None; last + 1];
        let mut alone = Vec::new();
        for (&c, p) in &places {
            let (lo, hi) = ends(c);
            if !(lo.is_finite() && hi.is_finite()) {
                return None;
            }
            let of = |place: &Place| match *place {
                Place::Own(k) => Some(k),
                Place::Before(k) => Some(if by_states[k] { k } else { k - 1 }),
                Place::Alone(_) => None,
            };
            let mut at: Vec<usize> = p.iter().filter_map(of).collect();
            at.dedup();
            match at[..] {
                [] => alone.push((c, p)),
                [k] if control_of[k].is_none() => {
                    control_of[k] = Some(c);
                    stage_of.insert(c, k);
                }
                _ => return None,
            }
        }
        for (c, p) in alone {
            let (Some(Place::Alone(k)), 1) = (p.first(), p.len()) else {
                return None;
            };
            let mut could = [k - 1, *k].into_iter().skip(usize::from(by_states[*k]));
            let k = could.find(|&k| control_of[k].is_none())?;
            control_of[k] = Some(c);
            stage_of.insert(c, k);
        }
        // A control that is alone in rows of more than one stage is in none.
        for (c, p) in &places {
            let s = stage_of[c];
            let fits = |place: &Place| match *place {
                Place::Alone(k) => s == k || s + 1 == k && !by_states[k],
                _ => true,
            };
            if !p.iter().all(fits) {
                return None;
            }
        }
        let mut stages: Vec<Stage> = (0..=last)
            .map(|k| {
                let n = of_level[k].len();
                Stage {
                    control: control_of[k],
                    states: of_level[k].iter().map(|&r| given[r]).collect(),
                    within: vec![vec![Coef::new(); n]; n],
                    into: vec![Vec::new(); n],
                    from: vec![Coef::new(); n],
                    cost: vec![Coef::new(); n],
                    ..Stage::default()
                }
            })
            .collect();
        let one = || Term {
            num: vec![1.0],
            ..Term::default()
        };
        for k in 1..=last {
            let (head, tail) = stages.split_at_mut(k);
            let (before, here) = (&mut head[k - 1], &mut tail[0]);
            let place = |s: &Stage, j: usize| s.states.iter().position(|&i| i == j);
            // The states that are handed on, with their numbers.
            let mut handed: BTreeMap<usize, usize> = BTreeMap::new();
            for (r, &i) in of_level[k].iter().enumerate() {
                let mut number = None;
                let mut numbers = vec![Term {
                    num: vec![-1.0, rhs[i]],
                    ..Term::default()
                }];
                for (t, state, c) in &rows[i] {
                    let own = c.is_none_or(|c| stage_of[&c] == k);
                    match *state {
                        Some(j) if level[&j] == k => {
                            let at = place(here, j)?;
                            here.within[r][at].push(t.clone());
                        }
                        Some(j) if by_states[k] => {
                            let at = place(before, j)?;
                            let e = *handed.entry(j).or_insert_with(|| {
                                before.out.push(vec![Coef::new(); before.states.len()]);
                                before.more.push(Coef::new());
                                here.into.iter_mut().for_each(|row| row.push(Coef::new()));
                                before.out.len() - 1
                            });
                            before.out[e][at] = vec![one()];
                            here.into[r][e].push(t.clone());
                        }
                        None if c.is_none() => numbers.push(t.clone()),
                        None if own => here.from[r].push(t.clone()),
                        _ => {
                            let e = *number.get_or_insert_with(|| {
                                before.out.push(vec![Coef::new(); before.states.len()]);
                                before.more.push(Coef::new());
                                here.into.iter_mut().for_each(|row| row.push(Coef::new()));
                                here.into[r][before.out.len() - 1].push(one());
                                before.out.len() - 1
                            });
                            match *state {
                                Some(j) => {
                                    let at = place(before, j)?;
                                    before.out[e][at].push(t.clone());
                                }
                                None => before.more[e].push(t.clone()),
                            }
                        }
                    }
                }
                // With what is handed on anyway, where a row hands on something.
                match number {
                    Some(e) => before.more[e].extend(numbers),
                    None => here.from[r].extend(numbers),
                }
            }
        }
        stage_of.extend(level);
        let mut chain = Chain {
            stages,
            constant: Coef::new(),
            stage_of,
            left,
        };
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        chain.add(sign, &goal)?;
        chain.ended().then_some(chain)
    }

    /// Add terms to the objective; `None` if one of them reads two stages.
    fn add(&mut self, by: f64, terms: &[Part]) -> Option<()> {
        let stage = |j: &usize| self.stage_of.get(j).copied();
        let whole = |(_, state, c): &Part| match (state, c) {
            (Some(j), Some(c)) => stage(j).is_some() && stage(j) == stage(c),
            (Some(j), None) | (None, Some(j)) => stage(j).is_some(),
            (None, None) => true,
        };
        if !terms.iter().all(whole) {
            return None;
        }
        for (t, state, c) in terms {
            let mut t = t.clone();
            t.num.push(by);
            match (state, c) {
                (Some(j), _) => {
                    let s = &mut self.stages[self.stage_of[j]];
                    let at = s.states.iter().position(|i| i == j)?;
                    s.cost[at].push(t);
                }
                (None, Some(c)) => self.stages[self.stage_of[c]].own.push(t),
                (None, None) => self.constant.push(t),
            }
        }
        Some(())
    }

    /// Where constants count; whether what comes in is never more than a plane.
    fn ended(&mut self) -> bool {
        let mut one = false;
        let mut fits = true;
        for s in self.stages.iter_mut().rev() {
            let zero = |c: &Coef| c.iter().all(|t| t.num.contains(&0.0));
            // What nothing is handed to has only the 1.
            one |= ![&s.from, &s.more].into_iter().flatten().all(zero)
                || !zero(&s.own)
                || s.handed() == 0;
            s.one = one;
            fits &= s.handed() + usize::from(s.one) <= 2;
        }
        fits
    }

    /// Whether what the stages leave out holds the best point.
    fn held(&self, model: &ModelRepr, x: &[f64]) -> bool {
        let near = |v: f64, end: f64| (v - end).abs() <= AT_END * v.abs().max(1.0);
        let row = |(i, _): &(usize, Vec<Part>)| {
            let c = &model.constraints[*i];
            c.sense == ConstraintSense::Eq || near(model.arena.evaluate(c.body, x), c.rhs)
        };
        let mut states = self.stages.iter().flat_map(|s| &s.states);
        states.any(|&j| {
            let v = &model.variables[j];
            near(x[j], v.lb[0]) || near(x[j], v.ub[0])
        }) || self.left.iter().any(row)
    }

    /// Put a price on what the stages leave out: `duals` for the objective as it is minimised.
    /// Any price of the right sign gives a bound.
    fn price(&mut self, model: &ModelRepr, duals: &Duals) {
        let number = |num: Vec<f64>| Term {
            num,
            ..Term::default()
        };
        let states: Vec<usize> = (self.stages.iter())
            .flat_map(|s| s.states.clone())
            .collect();
        for j in states {
            let v = &model.variables[j];
            let ends = [
                (-duals.lower[j].max(0.0), v.lb[0]),
                (duals.upper[j].max(0.0), v.ub[0]),
            ];
            for (by, end) in ends
                .into_iter()
                .filter(|(by, end)| *by != 0.0 && end.is_finite())
            {
                let terms = [
                    (number(Vec::new()), Some(j), None),
                    (number(vec![-1.0, end]), None, None),
                ];
                // It reads one stage.
                let _ = self.add(by, &terms);
            }
        }
        for (i, mut terms) in std::mem::take(&mut self.left) {
            let c = &model.constraints[i];
            let by = columns::signed(duals.rows[i], c.sense);
            let own = |s: &Stage| (s.own.len(), s.cost.iter().map(Vec::len).collect::<Vec<_>>());
            let before: Vec<_> = self.stages.iter().map(own).collect();
            let constant = self.constant.len();
            terms.push((number(vec![-1.0, c.rhs]), None, None));
            if by == 0.0 || self.add(by, &terms).is_none() || self.ended() {
                continue;
            }
            // With this one the 1 would be a state too many.
            for (s, (own, cost)) in self.stages.iter_mut().zip(before) {
                s.own.truncate(own);
                s.cost.iter_mut().zip(cost).for_each(|(c, n)| c.truncate(n));
            }
            self.constant.truncate(constant);
        }
        self.ended();
    }
}

/// Rows by columns.
type Square = [[f64; 2]; 2];

fn times(a: &Square, b: &Square) -> Square {
    [0, 1].map(|r| [0, 1].map(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c]))
}

fn sizes(a: &Square) -> Square {
    a.map(|r| r.map(f64::abs))
}

/// Coordinates of what comes into a stage, `m = from w`.
#[derive(Clone, Copy)]
struct Frame {
    from: Square,
    to: Square,
    /// All that can come in has `w >= 0`.
    cone: bool,
}

impl Frame {
    fn units(u: [f64; 2]) -> Frame {
        Frame {
            from: [[u[0], 0.0], [0.0, u[1]]],
            to: [[1.0 / u[0], 0.0], [0.0, 1.0 / u[1]]],
            cone: false,
        }
    }

    /// All between two directions, with `m` halfway if it is not near one of them.
    fn between(rays: Square, m: [f64; 2]) -> Option<Frame> {
        let inverse = |a: &Square| {
            let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
            let of = [
                [a[1][1] / det, -a[0][1] / det],
                [-a[1][0] / det, a[0][0] / det],
            ];
            (of.iter().flatten().all(|v| v.is_finite())).then_some(of)
        };
        let to = inverse(&rays)?;
        let w = to.map(|r| r[0] * m[0] + r[1] * m[1]);
        let size = w[0].abs() + w[1].abs();
        let by = w.map(|w| {
            if size > 0.0 {
                (w / size).max(NEAREST)
            } else {
                1.0
            }
        });
        let from = rays.map(|r| [r[0] * by[0], r[1] * by[1]]);
        Some(Frame {
            from,
            to: inverse(&from)?,
            cone: true,
        })
    }

    fn of(&self, m: [f64; 2]) -> [f64; 2] {
        self.to.map(|r| r[0] * m[0] + r[1] * m[1])
    }
}

/// `V` in the directions `(1 - t, t)` of each quarter of the plane of a frame, or the first of
/// these, with `t` in equal steps.
struct Table {
    frame: Frame,
    steps: usize,
    values: Vec<f64>,
    /// The largest of the values that are known.
    largest: f64,
}

impl Table {
    /// At most `V` of these coordinates, but for rounding.
    #[inline(always)]
    fn at(&self, w: [f64; 2]) -> f64 {
        let (a, b) = (w[0].abs(), w[1].abs());
        let size = a + b;
        if size == 0.0 {
            return 0.0;
        }
        let quarter = 2 * usize::from(w[0] < 0.0) + usize::from(w[1] < 0.0);
        let along = b / size * self.steps as f64;
        let k = (along as usize).min(self.steps - 1);
        let part = along - k as f64;
        // Outside of a cone nothing is known.
        match self.values.get(quarter * (self.steps + 1) + k..) {
            Some([v, w, ..]) => size * ((1.0 - part) * v + part * w),
            _ => UNKNOWN,
        }
    }
}

/// What stages make of what comes in, for some values of the control: `m'`, and as a third row
/// the cost.
struct Moves {
    /// The values, and whether all between two are possible too.
    values: Vec<Option<f64>>,
    between: bool,
    steps: Vec<[[f64; 2]; 3]>,
    /// For each value, or each two with what is between, how far the numbers of the steps, or of the
    /// line between two, may be off.
    off: Vec<[[f64; 2]; 3]>,
}

struct Swept {
    bound: f64,
    /// What the intervals of the controls cost at most, along the best point.
    for_controls: f64,
    /// `V` after each stage.
    tables: Vec<Table>,
}

fn middle(v: (f64, f64)) -> f64 {
    0.5 * (v.0 + v.1)
}

impl Stage {
    /// The number of numbers that come in.
    fn handed(&self) -> usize {
        self.into.first().map_or(0, Vec::len)
    }

    /// The states for what comes in, one column for each number of it and one for the 1.
    fn response(&self, arena: &ExprArena, u: &Control) -> Option<Vec<Vec<Along>>> {
        let n = self.states.len();
        let minus = Along::number(-1.0);
        let mut a: Vec<Vec<Along>> = Vec::with_capacity(n);
        for r in 0..n {
            let mut row: Vec<Along> = (self.within[r].iter())
                .map(|c| along(arena, c, u))
                .collect::<Option<_>>()?;
            for c in self.into[r].iter().chain(self.one.then_some(&self.from[r])) {
                row.push(along(arena, c, u)?.times(&minus));
            }
            a.push(row);
        }
        for c in 0..n {
            let least = |r: usize| a[r][c].v.0.max(-a[r][c].v.1);
            let best = (c..n).max_by(|&r, &s| least(r).total_cmp(&least(s)))?;
            a.swap(c, best);
            let by = a[c][c].power(-1.0)?;
            a[c].iter_mut().for_each(|v| *v = v.times(&by));
            let pivot = a[c].clone();
            for (r, row) in a.iter_mut().enumerate() {
                if r != c && row[c] != Along::number(0.0) {
                    let f = row[c].times(&minus);
                    for (v, p) in row.iter_mut().zip(&pivot).skip(c + 1) {
                        *v = v.plus(&f.times(p));
                    }
                }
            }
        }
        Some(a.into_iter().map(|row| row[n..].to_vec()).collect())
    }

    /// The rows of [`Step`]: what goes on, and the cost.
    fn step(&self, arena: &ExprArena, u: &Control, one: bool) -> Option<[[Along; 2]; 3]> {
        let states = self.response(arena, u)?;
        let mut all = [[Along::number(0.0); 2]; 3];
        let last = self.handed();
        let more = self.out.iter().zip(&self.more).enumerate();
        for (e, (out, more)) in more.chain([(2, (&self.cost, &self.own))]) {
            for (c, z) in out.iter().zip(&states) {
                let c = along(arena, c, u)?;
                for (v, z) in all[e].iter_mut().zip(z) {
                    *v = v.plus(&c.times(z));
                }
            }
            if self.one {
                all[e][last] = all[e][last].plus(&along(arena, more, u)?);
            }
        }
        if one {
            all[self.out.len()][last] = Along::number(1.0);
        }
        Some(all)
    }

    /// The values of the control that are tried, and whether all between two are possible too.
    fn values(&self, model: &ModelRepr, intervals: usize) -> Option<(Vec<Option<f64>>, bool)> {
        let Some(j) = self.control else {
            return Some((vec![None], false));
        };
        let v = &model.variables[j];
        let (lo, hi) = (v.lb[0], v.ub[0]);
        if v.var_type != VarType::Continuous {
            let (lo, hi) = (lo.ceil(), hi.floor());
            let count = (0.0..=WHOLE)
                .contains(&(hi - lo))
                .then_some((hi - lo) as usize)?;
            return Some(((0..=count).map(|k| Some(lo + k as f64)).collect(), false));
        }
        let at = |k: usize| match k {
            0 => lo,
            k if k == intervals => hi,
            k => (lo + (hi - lo) * (k as f64 / intervals as f64)).clamp(lo, hi),
        };
        Some(((0..=intervals).map(|k| Some(at(k))).collect(), true))
    }

    fn moves(&self, model: &ModelRepr, intervals: usize, one: bool) -> Option<Moves> {
        let arena = &model.arena;
        let (values, between) = self.values(model, intervals)?;
        let control = |lo: f64, hi: f64| self.control.map(|j| (j, Along::variable(lo, hi)));
        let (mut steps, mut off) = (Vec::new(), Vec::new());
        for &u in &values {
            let u = u.unwrap_or(0.0);
            let all = self.step(arena, &control(u, u), one)?;
            steps.push(all.map(|r| r.map(|v| middle(v.v))));
            off.push(all.map(|r| r.map(|v| v.v.1 - v.v.0)));
        }
        if between {
            let mut lines = Vec::with_capacity(off.len() - 1);
            for e in 1..values.len() {
                let (a, b) = (values[e - 1]?, values[e]?);
                let bent = self.step(arena, &control(a, b), one)?;
                let width = (b - a) * (b - a) * (1.0 + ROUND) / 8.0;
                let mut miss = [[0.0; 2]; 3];
                for (r, row) in miss.iter_mut().enumerate() {
                    for (i, v) in row.iter_mut().enumerate() {
                        let dd = bent[r][i].dd;
                        *v = dd.1.max(-dd.0) * width + off[e - 1][r][i].max(off[e][r][i]);
                    }
                }
                lines.push(miss);
            }
            off = lines;
        }
        Some(Moves {
            values,
            between,
            steps,
            off,
        })
    }
}

impl Moves {
    /// The ends of each part of the values, and how far off it is.
    fn parts(&self) -> impl Iterator<Item = ([usize; 2], &[[f64; 2]; 3])> {
        let back = usize::from(self.between);
        (self.off.iter().enumerate()).map(move |(k, off)| ([k, k + back], off))
    }
}

impl Chain {
    /// What comes into each stage at `x`.
    fn path(&self, arena: &ExprArena, x: &[f64]) -> Option<Vec<[f64; 2]>> {
        let mut out = vec![[1.0, 0.0]];
        for (s, next) in self.stages.iter().zip(&self.stages[1..]) {
            let u = s.control.map(|j| (j, Along::variable(x[j], x[j])));
            let mut m = [0.0; 2];
            for (e, (row, more)) in s.out.iter().zip(&s.more).enumerate() {
                m[e] = middle(along(arena, more, &u)?.v);
                for (c, &j) in row.iter().zip(&s.states) {
                    m[e] += middle(along(arena, c, &u)?.v) * x[j];
                }
            }
            if next.one {
                m[s.out.len()] = 1.0;
            }
            out.push(m);
        }
        Some(out)
    }

    /// Units of what comes in, with which the numbers of a point are alike: powers of 2, and 1 for
    /// the 1.
    fn units(&self, path: &[[f64; 2]]) -> Vec<[f64; 2]> {
        let unit = |v: f64, most: f64| {
            let v = v.abs().max(1e-3 * most);
            let fits = v.is_finite() && v > 0.0;
            if fits {
                v.log2().round().exp2()
            } else {
                1.0
            }
        };
        (self.stages.iter().zip(path))
            .map(|(s, m)| {
                let d = s.handed();
                let most = m[..d].iter().fold(0.0f64, |a, v| a.max(v.abs()));
                let of = |i: usize| if i < d { unit(m[i], most) } else { 1.0 };
                [of(0), of(1)]
            })
            .collect()
    }

    fn moves(
        &self,
        model: &ModelRepr,
        intervals: usize,
        deadline: Option<Instant>,
    ) -> Option<Vec<Moves>> {
        let next = self.stages.iter().skip(1).map(|n| n.one).chain([false]);
        (self.stages.iter().zip(next))
            .map(|(s, one)| {
                let late = deadline.is_some_and(|d| Instant::now() >= d);
                s.moves(model, intervals, one).filter(|_| !late)
            })
            .collect()
    }

    /// Coordinates in which only what can come into a stage has to be looked at, from the first to
    /// the last.
    fn frames(&self, moves: &[Moves], path: &[[f64; 2]], units: &[[f64; 2]]) -> Vec<Frame> {
        let mut out = Vec::with_capacity(self.stages.len());
        // The directions, as angles in the units of the stage.
        let mut reach = Some((0.0f64, 0.0f64));
        for (k, s) in self.stages.iter().enumerate() {
            let whole = Frame::units(units[k]);
            let plane = s.handed() + usize::from(s.one) == 2;
            let wide = |(a, b): (f64, f64)| {
                let more = (0.5 * (NARROWEST - (b - a))).max(WIDER * (b - a));
                (a - more, b + more)
            };
            if plane {
                reach = reach.map(wide).filter(|(a, b)| b - a < WIDEST);
            }
            let ray = |t: f64| [t.cos() * units[k][0], t.sin() * units[k][1]];
            let rays = reach.map(|(a, b)| [ray(a), ray(b)]);
            let cone =
                |r: Square| Frame::between([[r[0][0], r[1][0]], [r[0][1], r[1][1]]], path[k]);
            out.push(rays.filter(|_| plane).and_then(cone).unwrap_or(whole));
            let Some(to) = units.get(k + 1) else {
                break;
            };
            let mut next: Option<(f64, f64, f64)> = None;
            let mut lost = rays.is_none();
            for ray in rays.iter().flatten() {
                for (ends, off) in moves[k].parts() {
                    let miss = [0, 1].map(|e| off[e][0] * ray[0].abs() + off[e][1] * ray[1].abs());
                    for step in ends.map(|e| &moves[k].steps[e]) {
                        let on = [0, 1].map(|e| step[e][0] * ray[0] + step[e][1] * ray[1]);
                        // The box around it may not hold 0.
                        lost |= on[0].abs() <= miss[0] && on[1].abs() <= miss[1];
                        for (x, y) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                            let m = [(on[0] + x * miss[0]) / to[0], (on[1] + y * miss[1]) / to[1]];
                            let t = m[1].atan2(m[0]);
                            let (from, a, b) = next.unwrap_or((t, 0.0, 0.0));
                            let turn = std::f64::consts::TAU;
                            let by = t - from - turn * ((t - from) / turn).round();
                            next = Some((from, a.min(by), b.max(by)));
                        }
                    }
                }
            }
            reach = next
                .filter(|_| !lost)
                .map(|(from, a, b)| (from + a, from + b));
        }
        out
    }

    /// A lower bound of the model, from the last stage to the first. What is off is bounded by
    /// `rough` tables, or by those made here if these are for the whole plane. `None` if the time is up,
    /// or if something is outside of a cone or too large.
    fn sweep(
        &self,
        model: &ModelRepr,
        (moves, frames, path): (&[Moves], &[Frame], &[[f64; 2]]),
        rough: Option<&[Table]>,
        directions: usize,
        (keep, deadline): (bool, Option<Instant>),
    ) -> Option<Swept> {
        let none = || Table {
            frame: Frame::units([1.0; 2]),
            steps: 1,
            values: vec![0.0; 8],
            largest: 0.0,
        };
        let mut table = none();
        let (mut tables, mut for_controls) = (Vec::new(), 0.0);
        let g = directions;
        let (mut before, mut here) = (vec![0.0; g + 1], vec![0.0; g + 1]);
        for (k, s) in self.stages.iter().enumerate().rev() {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return None;
            }
            let (moves, from) = (&moves[k], &frames[k].from);
            let (next, rough) = (&table.frame, rough.map_or(&table, |r| &r[k]));
            // A step in the coordinates here and there, and its rounding in the numbers themselves.
            let round = times(&sizes(&next.from), &sizes(&next.to));
            let steps: Vec<(Square, [f64; 2], Square)> = (moves.steps.iter())
                .map(|s| {
                    let on = times(&[s[0], s[1]], from);
                    let size = times(&sizes(&[s[0], s[1]]), &sizes(from));
                    let cost = [0, 1].map(|i| s[2][0] * from[0][i] + s[2][1] * from[1][i]);
                    (times(&next.to, &on), cost, times(&round, &size))
                })
                .collect();
            // At least `V` of what is off, for a unit of each coordinate.
            let least = |(ends, off): ([usize; 2], &[[f64; 2]; 3])| {
                [0, 1].map(|i| {
                    let miss =
                        |e: usize| off[e][0] * from[0][i].abs() + off[e][1] * from[1][i].abs();
                    let by = |e: usize| {
                        let round = ends.map(|n| steps[n].2[e][i]);
                        miss(e) + ROUND * round[0].max(round[1])
                    };
                    let (a, b) = (by(0), by(1));
                    let corners = [[a, b], [a, -b], [-a, b], [-a, -b]];
                    let values = corners.map(|c| {
                        let w = rough.frame.of(c);
                        rough.at(w) - ROUND * (w[0].abs() + w[1].abs()) * rough.largest
                    });
                    values.into_iter().fold(0.0, f64::min) - miss(2) * (1.0 + ROUND)
                })
            };
            let parts: Vec<([usize; 2], [f64; 2])> =
                (moves.parts()).map(|p| (p.0, least(p))).collect();
            // What rounding can take from a value for a direction of size 1.
            let largest = table.largest;
            let size = |(on, cost, _): &(Square, [f64; 2], Square)| {
                let of = |i: usize| (on[0][i].abs() + on[1][i].abs()) * largest + cost[i].abs();
                of(0).max(of(1))
            };
            // A number that is none would be passed over by `min`, so a sum that is no number ends it.
            let margin = ROUND * steps.iter().map(size).sum::<f64>();
            if !(margin.is_finite()
                && parts
                    .iter()
                    .all(|(_, c)| c[0].is_finite() && c[1].is_finite()))
            {
                return None;
            }
            let margin = ROUND * steps.iter().map(size).fold(0.0, f64::max);
            let value = |e: usize, w: [f64; 2]| {
                let (on, cost, _) = &steps[e];
                let of = |r: &[f64; 2]| r[0] * w[0] + r[1] * w[1];
                of(cost) + table.at([of(&on[0]), of(&on[1])])
            };
            let whole = |w: [f64; 2]| {
                let (a, b) = (w[0].abs(), w[1].abs());
                let mut best = (f64::INFINITY, 0.0);
                for &([i, j], c) in &parts {
                    let c = a * c[0] + b * c[1];
                    let v = value(i, w).min(value(j, w)) + c;
                    if v < best.0 {
                        best = (v, c);
                    }
                }
                (best.0 - margin * (a + b), best.1)
            };
            for_controls -= whole(frames[k].of(path[k])).1;
            let plane = s.handed() + usize::from(s.one) == 2;
            let quarters = if frames[k].cone { 1 } else { 4 };
            let mut values = vec![UNKNOWN; quarters * (g + 1)];
            for (q, best) in values.chunks_mut(g + 1).enumerate() {
                let signs = [1.0 - 2.0 * (q / 2) as f64, 1.0 - 2.0 * (q % 2) as f64];
                let at = |t: usize| t as f64 / g as f64;
                if !plane {
                    // One of the two signs may be impossible here and outside of the next cone.
                    let first = whole([signs[0], 0.0]).0;
                    if known(first) {
                        let all = best.iter_mut().enumerate();
                        all.for_each(|(t, v)| *v = first * (1.0 - at(t)));
                    }
                    continue;
                }
                best.fill(f64::INFINITY);
                let fill = |e: usize, into: &mut [f64]| {
                    for (t, v) in into.iter_mut().enumerate() {
                        *v = value(e, [signs[0] * (1.0 - at(t)), signs[1] * at(t)]);
                    }
                };
                for (n, &([i, j], c)) in parts.iter().enumerate() {
                    if n == 0 && i != j {
                        fill(i, &mut here);
                    }
                    std::mem::swap(&mut before, &mut here);
                    fill(j, &mut here);
                    let other = if i == j { &here } else { &before };
                    for (t, v) in best.iter_mut().enumerate() {
                        let least = other[t].min(here[t]) + ((1.0 - at(t)) * c[0] + at(t) * c[1]);
                        *v = v.min(least);
                    }
                }
                best.iter_mut().for_each(|v| *v -= margin);
            }
            if plane && !values.iter().all(|&v| known(v)) {
                return None;
            }
            let all = values.iter().filter(|&&v| known(v));
            let largest = all.fold(0.0f64, |a, v| a.max(v.abs()));
            let new = Table {
                frame: frames[k],
                steps: g,
                values,
                largest,
            };
            let old = std::mem::replace(&mut table, new);
            if keep {
                tables.push(old);
            }
        }
        tables.reverse();
        let constant = along(&model.arena, &self.constant, &None)?.v.0;
        let first = table.at(table.frame.of([1.0, 0.0]));
        known(first).then(|| Swept {
            bound: first + constant - ROUND * constant.abs(),
            for_controls,
            tables,
        })
    }

    /// The controls that are best by `tables`, and the states that come of them, on top of `x`.
    fn follow(
        &self,
        model: &ModelRepr,
        moves: &[Moves],
        tables: &[Table],
        x: &mut [f64],
    ) -> Option<()> {
        let mut m = [1.0, 0.0];
        for ((s, moves), table) in self.stages.iter().zip(moves).zip(tables) {
            let mut best: Option<(f64, usize, [f64; 2])> = None;
            for (e, step) in moves.steps.iter().enumerate() {
                let [a, b, cost] = step.map(|r| r[0] * m[0] + r[1] * m[1]);
                let v = cost + table.at(table.frame.of([a, b]));
                if best.is_none_or(|b| v < b.0) {
                    best = Some((v, e, [a, b]));
                }
            }
            let (_, e, on) = best?;
            let u = s.control.zip(moves.values[e]);
            let u: Control = u.map(|(j, u)| (j, Along::variable(u, u)));
            for (&j, z) in s.states.iter().zip(s.response(&model.arena, &u)?) {
                x[j] = z.iter().zip(m).map(|(z, m)| middle(z.v) * m).sum();
            }
            if let Some((j, u)) = u {
                x[j] = u.v.0;
            }
            m = on;
        }
        Some(())
    }
}

/// Solve `model` if it is such a chain; `None` if it is not. The bound may leave a gap, as where the
/// ends of a state hold the best point.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.stages || hooked || opts.max_nodes == 0 {
        return None;
    }
    let started = Instant::now();
    let share = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let deadline = share.and_then(|t| started.checked_add(t));
    let mut chain = Chain::of(model, deadline)?;
    let _part = within("a chain of stages");
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let point = |start: Option<Vec<f64>>, local: &mut PounceLocal| {
        let inner = SolveOptions {
            time_limit: share.map(|t| t.saturating_sub(started.elapsed())),
            start: start.or_else(|| opts.start.clone()),
            ..opts.clone()
        };
        first_point(model, &inner, local).ok()
    };
    let mut found = point(None, local)?;
    found.status = SolveStatus::Unresolved;
    let near_zero = |v: &VarInfo| 0f64.clamp(v.lb[0], v.ub[0]);
    let mut x: Vec<f64> =
        (found.x.clone()).unwrap_or_else(|| model.variables.iter().map(near_zero).collect());
    if found.x.is_some() && chain.held(model, &x) {
        // The controls that take whole numbers stay.
        let whole = |j: usize| model.variables[j].var_type != VarType::Continuous;
        let end = |j: usize, end: f64| if whole(j) { x[j] } else { end };
        let ends = |of: fn(&VarInfo) -> f64| -> Vec<f64> {
            (model.variables.iter().enumerate())
                .map(|(j, v)| end(j, of(v)))
                .collect()
        };
        let (lo, hi) = (ends(|v| v.lb[0]), ends(|v| v.ub[0]));
        let time = share.map_or(Duration::MAX, |t| t.saturating_sub(started.elapsed()));
        if let Some((_, run)) = local.recorded(&x, (&lo, &hi), time, None) {
            chain.price(model, &run.duals);
        }
    }
    let arena = &model.arena;
    let stages = chain.stages.len();
    let (mut directions, mut intervals) = (ROUGH.min(KEPT / stages), INTERVALS);
    let (mut bound, mut work) = (f64::NEG_INFINITY, 0u64);
    // For the whole plane, from the first round, with the units of that.
    let mut rough: Option<(Vec<Table>, Vec<[f64; 2]>)> = None;
    let mut moves = (0, Vec::new());
    // What was left of the gap in the last round, and by what it should be divided in this one.
    let mut before: Option<(f64, f64)> = None;
    let mut rounds = 0;
    loop {
        let quarters = if rough.is_none() { 4 } else { 1 };
        let places = quarters * (directions as u64 + 1) * stages as u64;
        work = work.saturating_add(places.saturating_mul(intervals as u64 + 1));
        let too_many = directions > FINEST || intervals.saturating_mul(stages) > MOVES;
        if too_many || work > WORK {
            break;
        }
        if moves.0 != intervals {
            let Some(new) = chain.moves(model, intervals, deadline) else {
                break;
            };
            moves = (intervals, new);
        }
        let path = chain.path(arena, &x)?;
        let (units, frames) = match &rough {
            None => {
                let units = chain.units(&path);
                let frames = units.iter().map(|&u| Frame::units(u)).collect();
                (units, frames)
            }
            Some((_, units)) => (units.clone(), chain.frames(&moves.1, &path, units)),
        };
        let keep = rough.is_none() || places <= KEPT as u64;
        let tables = rough.as_ref().map(|r| &r.0[..]);
        let all = (&moves.1[..], &frames[..], &path[..]);
        let Some(swept) = chain.sweep(model, all, tables, directions, (keep, deadline)) else {
            break;
        };
        rounds += 1;
        if !swept.bound.is_finite() {
            break;
        }
        bound = bound.max(swept.bound);
        let mut value = found.objective.map(|v| sign * v);
        let mut other = x.clone();
        let followed = keep
            && chain
                .follow(model, &moves.1, &swept.tables, &mut other)
                .is_some();
        let better =
            |v: f64| sign * arena.evaluate(model.objective, &other) < v - BETTER * gap(v, opts);
        if followed && value.is_none_or(better) {
            if let Some(new) = point(Some(other), local) {
                found.local_calls += new.local_calls;
                let own = new.objective.map(|v| sign * v);
                if own.is_some_and(|own| value.is_none_or(|v| own < v)) {
                    (found.x, found.objective, value) = (new.x, new.objective, own);
                    found.solutions += new.solutions;
                    x = found.x.clone()?;
                }
            }
        }
        let Some(value) = value else {
            break;
        };
        if let Some(log) = &opts.log {
            log.line(&format!(
                "{stages} stages, {directions} directions, {intervals} intervals: bound {:.9e}, best point {:.9e}",
                sign * swept.bound,
                sign * value
            ));
        }
        if crate::linear::gap_closed(value, bound.min(value), opts) {
            found.status = SolveStatus::Optimal;
            break;
        }
        // The errors are of the second order in both.
        let gap = gap(value, opts);
        let rest = value - swept.bound - swept.for_controls;
        let (controls, others) = (FOR_CONTROLS * gap, (1.0 - FOR_CONTROLS) * gap);
        let finer = |of: f64, to: f64| (of / (ENOUGH * to)).sqrt().ceil().clamp(2.0, 8.0);
        if before.is_some_and(|(b, by)| rest > others && rest > b / by.sqrt()) {
            break;
        }
        if swept.for_controls > controls {
            intervals *= finer(swept.for_controls, controls) as usize;
        }
        if rough.is_none() {
            rough = Some((swept.tables, units));
            directions = DIRECTIONS;
        } else if rest > others {
            let by = finer(rest, others);
            directions *= by as usize;
            before = Some((rest, by * by));
        } else {
            before = None;
        }
    }
    found.method = SolveMethod::Decomposition;
    let value = found.objective.map(|v| sign * v);
    // A point that misses a row by the tolerance can be a little better than all that do not.
    let bound = value.map_or(bound, |v| bound.min(v));
    found.bound = bound.is_finite().then_some(sign * bound);
    // The rounds are finer and finer tables for all of the box, and no branches.
    (found.root_bound, found.root_at) = (found.bound, Some(Instant::now()));
    found.nodes += rounds;
    Some(found)
}

/// The gap that closes the search at `value`.
fn gap(value: f64, opts: &SolveOptions) -> f64 {
    (opts.rel_gap * value.abs()).max(opts.abs_gap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole;
    use crate::{Expr, Model, Var};
    use ObjectiveSense::{Maximize, Minimize};

    struct Random(u64);

    impl Random {
        fn within(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 = (self.0)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * (self.0 >> 12) as f64 / (1u64 << 52) as f64
        }

        fn below(&mut self, n: usize) -> usize {
            (self.within(0.0, n as f64) as usize).min(n - 1)
        }
    }

    /// The rule of a step, and with it the place of the controls.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Rule {
        /// `z' = z + h A(u) z`
        Forward,
        /// `z' = z + h A(u') z'`
        Backward,
        /// `z' = z + h/2 (A(u) z + A(u') z')`
        Trapezoid,
        /// `z' = z + h A(u) (z + z') / 2`
        Midpoint,
    }

    const RULES: [Rule; 4] = [
        Rule::Forward,
        Rule::Backward,
        Rule::Trapezoid,
        Rule::Midpoint,
    ];

    /// A system of `d` states in `n` steps with random numbers, `z' = (A + u B) z`, and for one state
    /// a supply and a cost of the control. The variables and rows are in a random order.
    fn system(
        r: &mut Random,
        (d, n, rule): (usize, usize, Rule),
        control: VarType,
        (sense, top): (ObjectiveSense, f64),
    ) -> (Model, Vec<Var>) {
        let mut m = Model::new();
        let mut order: Vec<usize> = (0..(n + 1) * (d + 1)).collect();
        for k in (1..order.len()).rev() {
            order.swap(k, r.below(k + 1));
        }
        let begin: Vec<f64> = (0..d).map(|_| r.within(0.3, 1.0)).collect();
        let mut all: BTreeMap<usize, Var> = BTreeMap::new();
        for &v in &order {
            let (k, i) = (v / (d + 1), v % (d + 1));
            let (kind, lo, hi) = match i {
                _ if i == d && control == VarType::Continuous => (control, 0.0, 1.5),
                _ if i == d => (control, 0.0, 1.0),
                _ if k == 0 => (VarType::Continuous, begin[i], begin[i]),
                _ => (VarType::Continuous, f64::NEG_INFINITY, top),
            };
            all.insert(v, m.add_var(kind, lo, hi).unwrap());
        }
        let var = |k: usize, i: usize| all[&(k * (d + 1) + i)];
        let h = 1.5 / n as f64;
        let mut numbers = |lo: f64, hi: f64| [(); 4].map(|_| r.within(lo, hi));
        let (a, b) = (numbers(-1.0, 1.0), numbers(-3.0, 3.0));
        let [c, more, supply, price] = numbers(0.1, 1.0);
        let slope = |s: usize, c: usize, i: usize| -> Expr {
            let u = var(c, d);
            let of = |j: usize| (a[2 * i + j] + b[2 * i + j] * u) * var(s, j);
            (1..d).fold(of(0), |all, j| all + of(j)) + if d == 1 { supply } else { 0.0 }
        };
        let mut rows = Vec::new();
        for k in 0..n {
            for i in 0..d {
                let step = match rule {
                    Rule::Forward => slope(k, k, i),
                    Rule::Backward => slope(k + 1, k + 1, i),
                    Rule::Trapezoid => 0.5 * (slope(k, k, i) + slope(k + 1, k + 1, i)),
                    Rule::Midpoint => 0.5 * (slope(k, k, i) + slope(k + 1, k, i)),
                };
                rows.push(var(k + 1, i) - var(k, i) - h * step);
            }
        }
        while !rows.is_empty() {
            let row = rows.swap_remove(r.below(rows.len()));
            m.add_constraint(0.0, row, 0.0).unwrap();
        }
        let mut goal = c * var(n, 0) + 0.25;
        if d == 1 {
            let used = |k: usize| match rule {
                Rule::Backward => k + 1,
                _ => k,
            };
            for k in 0..n {
                goal = goal + h * price * var(used(k), d).pow(2.0);
            }
        } else {
            goal = goal - more * var(n, 1);
        }
        let sign = if sense == Minimize { 1.0 } else { -1.0 };
        m.set_objective(sense, sign * goal).unwrap();
        let vars = order.iter().map(|v| all[v]).collect();
        (m, vars)
    }

    fn made(
        r: &mut Random,
        kind: (usize, usize, Rule),
        control: VarType,
        of: (ObjectiveSense, f64),
    ) -> Model {
        system(r, kind, control, of).0
    }

    fn opts() -> SolveOptions {
        SolveOptions::default()
    }

    /// The point of these controls, by the chain.
    fn point(chain: &Chain, m: &ModelRepr, mut pick: impl FnMut(&VarInfo) -> f64) -> Vec<f64> {
        let mut x: Vec<f64> = (m.variables.iter())
            .map(|v| if v.lb[0] == v.ub[0] { v.lb[0] } else { 0.0 })
            .collect();
        for (k, s) in chain.stages.iter().enumerate() {
            let u = s.control.map(|j| (j, pick(&m.variables[j])));
            let u: Control = u.map(|(j, u)| (j, Along::variable(u, u)));
            let into = chain.path(&m.arena, &x).unwrap()[k];
            for (&j, z) in s.states.iter().zip(s.response(&m.arena, &u).unwrap()) {
                x[j] = z.iter().zip(into).map(|(z, m)| middle(z.v) * m).sum();
            }
            if let Some((j, u)) = u {
                x[j] = u.v.0;
            }
        }
        x
    }

    /// A sweep of the whole plane and one of the cones, at random points: what the chain says about
    /// these is what the model says, and no table is above the cost to come.
    fn check(chain: &Chain, m: &ModelRepr, r: &mut Random) -> (usize, usize) {
        let arena = &m.arena;
        let sign = if m.objective_sense == Minimize {
            1.0
        } else {
            -1.0
        };
        let mut pick = |v: &VarInfo| match v.var_type {
            VarType::Continuous => r
                .within(v.lb[0] - 0.3, v.ub[0] + 0.3)
                .clamp(v.lb[0], v.ub[0]),
            _ => r.within(v.lb[0], v.ub[0]).round(),
        };
        let points: Vec<Vec<f64>> = (0..40).map(|_| point(chain, m, &mut pick)).collect();
        let path = chain.path(arena, &points[0]).unwrap();
        let units = chain.units(&path);
        let mut checks = 0;
        let coarse = chain.moves(m, 5, None).unwrap();
        let frames: Vec<Frame> = units.iter().map(|&u| Frame::units(u)).collect();
        let all = (&coarse[..], &frames[..], &path[..]);
        let rough = chain.sweep(m, all, None, 40, (true, None)).unwrap();
        let fine = chain.moves(m, 33, None).unwrap();
        let cones = chain.frames(&fine, &path, &units);
        let narrow = cones.iter().filter(|f| f.cone).count();
        let all = (&fine[..], &cones[..], &path[..]);
        let fine = chain
            .sweep(m, all, Some(&rough.tables), 90, (true, None))
            .unwrap();
        for x in &points {
            for c in m
                .constraints
                .iter()
                .filter(|c| c.sense == ConstraintSense::Eq)
            {
                let miss = arena.evaluate(c.body, x) - c.rhs;
                assert!(miss.abs() < 1e-9, "a row misses by {miss:e}");
            }
            let value = sign * arena.evaluate(m.objective, x);
            let path = chain.path(arena, x).unwrap();
            let constant = along(arena, &chain.constant, &None).unwrap().v.0;
            let mut cost = value - constant;
            for (k, s) in chain.stages.iter().enumerate() {
                let one = chain.stages.get(k + 1).is_some_and(|n| n.one);
                let u = s.control.map(|j| (j, Along::variable(x[j], x[j])));
                let own = s.step(arena, &u, one).unwrap()[2].map(|v| middle(v.v));
                cost -= own[0] * path[k][0] + own[1] * path[k][1];
                let Some(next) = path.get(k + 1) else {
                    break;
                };
                for table in [&rough.tables[k], &fine.tables[k]] {
                    let v = table.at(table.frame.of(*next));
                    assert!(
                        v.is_finite() && v <= cost + 1e-9,
                        "stage {k}: {v} over {cost}"
                    );
                    checks += 1;
                }
            }
            assert!(
                cost.abs() < 1e-9,
                "the stages miss {cost:e} of the objective"
            );
            for bound in [rough.bound, fine.bound] {
                assert!(bound <= value + 1e-9, "{bound} over {value}");
            }
        }
        (checks, narrow)
    }

    #[test]
    fn no_table_is_above_the_cost_to_come() {
        let (mut r, mut checks, mut cones) = (Random(3), 0, 0);
        for (d, rule) in [1, 2].into_iter().flat_map(|d| RULES.map(|rule| (d, rule))) {
            for (sense, control) in [
                (Minimize, VarType::Continuous),
                (Maximize, VarType::Binary),
                (Maximize, VarType::Continuous),
            ] {
                let kind = (d, 7, rule);
                let m = whole(&made(&mut r, kind, control, (sense, f64::INFINITY)));
                let chain = Chain::of(&m, None).unwrap_or_else(|| panic!("no chain: {kind:?}"));
                let states: usize = chain.stages.iter().map(|s| s.states.len()).sum();
                assert_eq!((states, chain.left.len()), (7 * d, 0));
                let (of_tables, narrow) = check(&chain, &m, &mut r);
                checks += of_tables;
                cones += narrow;
            }
        }
        assert!(
            checks > 10_000 && cones > 100,
            "{checks} checks, {cones} cones"
        );
    }

    /// With switches the best of all controls is known.
    #[test]
    fn switches_give_the_listed_optimum() {
        let (mut r, mut closed) = (Random(8), 0);
        for (d, rule) in [1, 2].into_iter().flat_map(|d| RULES.map(|rule| (d, rule))) {
            let free = (Minimize, f64::INFINITY);
            let m = whole(&made(&mut r, (d, 6, rule), VarType::Binary, free));
            let chain = Chain::of(&m, None).unwrap();
            let mut best = f64::INFINITY;
            for all in 0..1usize << 7 {
                let mut k = 0;
                let x = point(&chain, &m, |_| {
                    k += 1;
                    (all >> (k - 1) & 1) as f64
                });
                best = best.min(m.arena.evaluate(m.objective, &x));
            }
            let mut local = PounceLocal::new(&m).unwrap();
            let s = solve(&m, &opts(), &mut local).unwrap();
            assert!(s.bound.unwrap() <= best + 1e-9);
            assert!(s.objective.unwrap() >= best - 1e-6);
            closed += usize::from(s.status == SolveStatus::Optimal);
        }
        assert_eq!(closed, 8);
    }

    #[test]
    fn a_choice_along_a_reactor_is_proven_best() {
        let (mut r, mut other) = (Random(14), 0);
        for (rule, sense) in [
            (Rule::Trapezoid, Minimize),
            (Rule::Midpoint, Maximize),
            (Rule::Forward, Minimize),
        ] {
            let kind = (2, 20, rule);
            let m = whole(&made(&mut r, kind, VarType::Continuous, (sense, 1e9)));
            let of = |stages: bool| {
                let mut o = SolveOptions {
                    max_nodes: 20,
                    ..opts()
                };
                o.extra.stages = stages;
                crate::solve(&m, &o).unwrap()
            };
            let (s, without) = (of(true), of(false));
            assert_eq!(s.status, SolveStatus::Optimal, "{rule:?}");
            assert_eq!(s.method, SolveMethod::Decomposition);
            assert!(s.root_bound == s.bound && s.root_at.is_some());
            let (a, b) = (s.objective.unwrap(), without.objective.unwrap());
            let sign = if sense == Minimize { 1.0 } else { -1.0 };
            assert!(sign * s.bound.unwrap() <= sign * b + 1e-9);
            assert!(sign * without.bound.unwrap_or(-sign * 1e300) <= sign * a + 1e-9);
            other += usize::from(without.status != SolveStatus::Optimal);
        }
        assert!(other > 0, "no test: the tree does it");
    }

    /// What is outside of a cone has no value, and that must not read as a choice less.
    #[test]
    fn a_cone_that_is_too_narrow_gives_no_bound() {
        let (mut r, mut refused) = (Random(8), 0);
        for rule in RULES {
            let m = whole(&made(
                &mut r,
                (2, 8, rule),
                VarType::Continuous,
                (Minimize, f64::INFINITY),
            ));
            let chain = Chain::of(&m, None).unwrap();
            let x = point(&chain, &m, |v| 0.5 * (v.lb[0] + v.ub[0]));
            let path = chain.path(&m.arena, &x).unwrap();
            let units = chain.units(&path);
            // One interval for each control: only the ends are looked up.
            for intervals in [1, 16] {
                let moves = chain.moves(&m, intervals, None).unwrap();
                let planes: Vec<Frame> = units.iter().map(|&u| Frame::units(u)).collect();
                let rough = chain
                    .sweep(&m, (&moves, &planes, &path), None, 100, (true, None))
                    .unwrap();
                let frames = chain.frames(&moves, &path, &units);
                let bound = |frames: &[Frame]| {
                    let all = (&moves[..], frames, &path[..]);
                    Some(
                        chain
                            .sweep(&m, all, Some(&rough.tables), 100, (false, None))?
                            .bound,
                    )
                };
                let fits = bound(&frames).unwrap();
                for k in (2..frames.len()).filter(|&k| frames[k].cone) {
                    let mut narrow = frames.clone();
                    let rays = frames[k].from.map(|r| {
                        let (a, b) = (r[0], r[1]);
                        [0.7 * a + 0.3 * b, 0.3 * a + 0.7 * b]
                    });
                    narrow[k] = Frame::between(rays, path[k]).unwrap();
                    match bound(&narrow) {
                        None => refused += 1,
                        Some(v) => assert!(v <= fits + 1e-3 * fits.abs(), "{v} for {fits}"),
                    }
                }
            }
        }
        assert!(refused > 20, "{refused}");
    }

    /// Whatever the prices of what the stages leave out, the bound is one.
    #[test]
    fn any_price_gives_a_bound() {
        let (mut r, mut priced, mut checks) = (Random(31), 0, 0);
        for (d, rule) in [1, 2].into_iter().flat_map(|d| RULES.map(|rule| (d, rule))) {
            let kind = (d, 6, rule);
            let (mut model, vars) = system(&mut r, kind, VarType::Continuous, (Minimize, 1.1));
            let sum = |of: &[usize]| {
                let mut all = of.iter().map(|&j| 1.0 * vars[j]);
                let first = all.next().unwrap();
                all.fold(first, |a, b| a + b)
            };
            let chain = Chain::of(&whole(&model), None).unwrap();
            let controls: Vec<usize> = chain.stages.iter().filter_map(|s| s.control).collect();
            let last = chain.stages.last().unwrap().states[0];
            // A budget, which reads every stage, and a row that only reads the last.
            model
                .add_constraint(f64::NEG_INFINITY, sum(&controls), 4.0)
                .unwrap();
            model
                .add_constraint(0.2, 1.0 * vars[last], f64::INFINITY)
                .unwrap();
            let m = whole(&model);
            let mut chain = Chain::of(&m, None).unwrap();
            let n = m.n_vars;
            let mut some = |n: usize| (0..n).map(|_| r.within(-0.1, 0.1)).collect::<Vec<_>>();
            let duals = Duals {
                rows: some(m.constraints.len()),
                lower: some(n),
                upper: some(n),
                barrier: None,
            };
            let before = chain.constant.len();
            assert_eq!(chain.left.len(), 2);
            chain.price(&m, &duals);
            priced += chain.constant.len() - before;
            let points: Vec<Vec<f64>> = (0..400)
                .map(|_| point(&chain, &m, |v| r.within(v.lb[0], v.ub[0])))
                .collect();
            let path = chain.path(&m.arena, &points[0]).unwrap();
            let units = chain.units(&path);
            let moves = chain.moves(&m, 20, None).unwrap();
            let frames: Vec<Frame> = units.iter().map(|&u| Frame::units(u)).collect();
            let all = (&moves[..], &frames[..], &path[..]);
            let bound = chain.sweep(&m, all, None, 60, (false, None)).unwrap().bound;
            let feasible = |x: &Vec<f64>| {
                let held = m.variables.iter().zip(x).all(|(v, x)| *x <= v.ub[0]);
                held && m.constraints.iter().all(|c| {
                    let v = m.arena.evaluate(c.body, x) - c.rhs;
                    match c.sense {
                        ConstraintSense::Le => v <= 0.0,
                        ConstraintSense::Ge => v >= 0.0,
                        ConstraintSense::Eq => v.abs() < 1e-9,
                    }
                })
            };
            for x in points.iter().filter(|x| feasible(x)) {
                let value = m.arena.evaluate(m.objective, x);
                assert!(bound <= value + 1e-9, "{kind:?}: {bound} over {value}");
                checks += 1;
            }
        }
        assert!(
            priced > 20 && checks > 200,
            "{priced} prices, {checks} checks"
        );
    }

    /// A harvest `u z` at the cost `q u^2` from what grows by `g z + s` up to `top`, and the worth of what
    /// is left. Without a price on `top` the bound is far off.
    #[test]
    fn what_holds_a_state_has_a_price() {
        let mut r = Random(77);
        for n in [6, 12, 25] {
            let (h, g, s, q) = (2.0 / n as f64, r.within(0.8, 1.5), 0.5, 0.1);
            let (top, left) = (r.within(0.8, 1.2), r.within(1.0, 2.0));
            let mut m = Model::new();
            let mut var = |lo: f64, hi: f64| m.add_var(VarType::Continuous, lo, hi).unwrap();
            let z: Vec<Var> = (0..=n)
                .map(|k| if k == 0 { var(0.5, 0.5) } else { var(0.0, top) })
                .collect();
            let u: Vec<Var> = (0..n).map(|_| var(0.0, 6.0)).collect();
            let mut goal = left * z[n];
            for k in 0..n {
                let grown = h * (g * z[k] - u[k] * z[k] + s);
                m.add_constraint(0.0, z[k + 1] - z[k] - grown, 0.0).unwrap();
                goal = goal + h * (u[k] * z[k] - q * u[k].pow(2.0));
            }
            m.set_objective(Maximize, goal).unwrap();
            let m = whole(&m);
            let found = solve(&m, &opts(), &mut PounceLocal::new(&m).unwrap()).unwrap();
            let (x, value) = (found.x.unwrap(), found.objective.unwrap());
            assert!(found.bound.unwrap() >= value);
            let chain = Chain::of(&m, None).unwrap();
            assert!(chain.held(&m, &x));
            let path = chain.path(&m.arena, &x).unwrap();
            let moves = chain.moves(&m, 200, None).unwrap();
            let frames: Vec<Frame> = (chain.units(&path).iter())
                .map(|&u| Frame::units(u))
                .collect();
            let all = (&moves[..], &frames[..], &path[..]);
            let without = chain.sweep(&m, all, None, 300, (false, None)).unwrap();
            // With few stages some of the gap is left.
            assert!(n == 6 || found.status == SolveStatus::Optimal, "{n} stages");
            let (with, without) = (found.bound.unwrap() - value, -without.bound - value);
            assert!(
                without > 1.0 && with < 0.1 * without,
                "{with} and {without}"
            );
        }
    }

    #[test]
    fn other_models_are_no_chains() {
        let mut r = Random(2);
        let free = (Minimize, f64::INFINITY);
        let of = |change: &dyn Fn(&mut Model, &[Var])| {
            let mut r = Random(4);
            let (mut m, vars) = system(&mut r, (1, 6, Rule::Forward), VarType::Continuous, free);
            change(&mut m, &vars);
            Chain::of(&whole(&m), None).is_some()
        };
        assert!(of(&|_, _| {}));
        let chain = {
            let mut r = Random(4);
            let m = made(&mut r, (1, 6, Rule::Forward), VarType::Continuous, free);
            Chain::of(&whole(&m), None).unwrap()
        };
        let state = |k: usize| chain.stages[k].states[0];
        let control = |k: usize| chain.stages[k].control.unwrap();
        // A square of a state, a state times one of another stage, two controls of one state.
        let (a, b, u, v) = (state(3), state(5), control(3), control(5));
        let goals: [&dyn Fn(&[Var]) -> Expr; 4] = [
            &|x| x[a].pow(2.0),
            &|x| x[a] * x[b],
            &|x| x[a] * x[v],
            &|x| x[u] * x[v] + x[u] * x[a],
        ];
        for (k, goal) in goals.iter().enumerate() {
            assert!(
                !of(&|m, x| m.set_objective(Minimize, goal(x)).unwrap()),
                "goal {k}"
            );
        }
        assert!(of(&|m, x| m.set_objective(Minimize, x[u] * x[a]).unwrap()));
        // Two stages, and three numbers between two stages.
        let short = made(&mut r, (1, 2, Rule::Forward), VarType::Continuous, free);
        assert!(Chain::of(&whole(&short), None).is_none());
    }
}
