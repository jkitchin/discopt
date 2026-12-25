//! A search from choice to choice of the cases of disjunctions (#2610): for a good point,
//! without a bound.
//!
//! The cases of a disjunction are taken as given in order. From a choice the search looks at
//! those one step away, in one disjunction or in several at once, goes to the best that is
//! better, and repeats that step while it helps. It ends where no step does, which
//! says nothing about choices it has not seen (Ovalle et al. 2025).
//!
//! A choice can also be the one that is 1 in each of some lists of 0/1 variables. The
//! disjunctions of the model are then a part of what is solved at each choice, and where the
//! variables name their cases, directly or by the model's logic, they are solved without big-M.
//!
//! After `discopt/gdp/algorithms/ldsda.py`. The start is the choice nearest to a point: the
//! caller's, or that of the model without the disjunctions. Where propagation refutes the
//! nearest case of a group the next one is taken, as a start without a value and without a
//! neighbour that has one ends the search.

use crate::benders::Run;
use crate::cases::{Choice, Refusal, Search};
use crate::{Model, ModelError, Outcome, Var};
use discopt_core::bnb::spatial_solve::{Solution, SolveMethod, SolveStatus};
use std::collections::HashMap;

/// A better value is one that is better by this much.
const GAIN: f64 = 1e-6;

/// A disjunction, a group in it, and one case up or down.
type Move = Vec<((usize, usize), bool)>;

/// What [`Model::solve_choice_search`] does in a step and at a choice.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChoiceOptions {
    /// A step may change several choices at once: up to `3^n` for `n` lists.
    pub together: bool,
    /// Take the first point the local solver finds at a choice. The global solve comes after
    /// it only where it finds none. That is faster and may miss the better choice.
    pub local: bool,
}

impl Model {
    /// Look for a good point by steps between neighbouring cases of the disjunctions
    /// ([`add_disjunction`](Self::add_disjunction)), each a global solve with the rows of the
    /// chosen cases only. It suits cases that have an order, such as sizes, numbers
    /// of units or places. A step changes one disjunction, or with `together` any number of
    /// them, which looks at up to `3^n` choices for `n` disjunctions.
    ///
    /// It starts from the cases nearest to the [start](Self::set_start), if that has a value for
    /// every variable. The outcome is that of [`solve_local`](Self::solve_local): there is
    /// no bound, and no claim that the point is the best or that there is none.
    pub fn solve_case_search(&self, together: bool) -> Result<Outcome, ModelError> {
        let how = ChoiceOptions {
            together,
            ..ChoiceOptions::default()
        };
        self.by_cases(|search, start| run(search, start, how))
    }

    /// [`solve_case_search`](Self::solve_case_search) over choices the caller names: each of
    /// `lists` has 0/1 variables in an order that means something, of which exactly one is 1.
    /// They may be [names](crate::Case::named) of cases or any others. Without lists it
    /// goes over the cases of the disjunctions.
    ///
    /// The start needs the values of these variables only.
    ///
    /// ```
    /// use discopt_solver::{ChoiceOptions, Model, ObjectiveSense, Var, VarType};
    ///
    /// // A place on a line of nine for a unit, by its cost there.
    /// let mut m = Model::new();
    /// let at: Vec<Var> = (0..9).map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap()).collect();
    /// let cost = at.iter().zip(0..).map(|(&z, k)| f64::from((k - 6) * (k - 6)) * z);
    /// m.set_objective(ObjectiveSense::Minimize, cost.sum::<discopt_solver::Expr>())?;
    /// m.set_start(&at.iter().map(|&z| (z, f64::from(u8::from(z == at[1])))).collect::<Vec<_>>())?;
    /// let s = m.solve_choice_search(&[at.clone()], &ChoiceOptions::default())?;
    /// assert_eq!((s.value(at[6])?, s.bound), (1.0, None));
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn solve_choice_search(
        &self,
        lists: &[Vec<Var>],
        how: &ChoiceOptions,
    ) -> Result<Outcome, ModelError> {
        let mut picks = Vec::with_capacity(lists.len());
        for list in lists {
            let own = list.iter().map(|&z| self.switch(z));
            let own = own.collect::<Result<Vec<usize>, _>>()?;
            if (1..own.len()).any(|k| own[..k].contains(&own[k])) {
                return Err(ModelError::Repeated);
            }
            picks.push(own);
        }
        let picks = (!picks.is_empty()).then_some(&picks[..]);
        self.by_picks(picks, |search, start| run(search, start, *how))
    }
}

/// Values of the choices seen so far, and the best point.
struct Seen<'a> {
    of: &'a Search<'a>,
    run: Run<'a>,
    local: bool,
    value: HashMap<Choice, f64>,
    best: Option<(f64, Vec<f64>)>,
}

impl Seen<'_> {
    /// The best value found with the cases `choice`, infinite without one.
    fn at(&mut self, choice: &Choice) -> Result<f64, Refusal> {
        if let Some(v) = self.value.get(choice) {
            return Ok(*v);
        }
        if self.run.over().is_some() {
            return Ok(f64::INFINITY);
        }
        let mut found = None;
        if !self.of.refuted(choice, &self.run) {
            if self.local {
                found = self.of.ask_local(choice, &self.run)?;
            }
            if found.is_none() {
                found = self.of.ask(choice, &mut self.run)?.point;
            }
        }
        let v = found.as_ref().map_or(f64::INFINITY, |p| p.0);
        if self.best.as_ref().map_or(f64::INFINITY, |b| b.0) > v {
            self.best = found;
        }
        self.value.insert(choice.clone(), v);
        Ok(v)
    }
}

/// The nearest case to `x` for one group after the other, of those that propagation does not
/// refute with the ones before.
fn first(search: &Search, x: &[f64], run: &Run) -> Choice {
    let mut choice = search.nothing();
    while let Some(&(e, g)) = search.open_groups(&choice).first() {
        let all = search.by_distance((e, g), x);
        let Some(&nearest) = all.first() else {
            break; // a group without cases stays open: no point is in it
        };
        let fits = |&k: &usize| {
            let mut with = choice.clone();
            with[e][g] = Some(k);
            !search.refuted(&with, run)
        };
        let k = all.into_iter().find(fits).unwrap_or(nearest);
        choice[e][g] = Some(k);
    }
    choice
}

fn run(search: &Search, start: Option<&[f64]>, how: ChoiceOptions) -> Result<Solution, Refusal> {
    let mut seen = Seen {
        of: search,
        run: Run::new(search.opts),
        local: how.local,
        value: HashMap::new(),
        best: None,
    };
    let near = match start {
        Some(x) => Some(x.to_vec()),
        None => {
            let point = search.ask(&search.nothing(), &mut seen.run)?.point;
            point.map(|p| p.1)
        }
    };
    let near = near.unwrap_or_else(|| {
        let ends = search.base.variables.iter().map(|v| (v.lb[0], v.ub[0]));
        ends.map(|(l, u)| 0f64.max(l).min(u)).collect()
    });
    let mut here = first(search, &near, &seen.run);
    if search.open_groups(&here).is_empty() {
        let mut value = seen.at(&here)?;
        'steps: loop {
            let mut best: Option<(f64, usize, Choice, Move)> = None;
            let groups = chosen(&here);
            let mut each = Steps::new(groups.len(), how.together);
            while let Some(step) = each.next() {
                if seen.run.over().is_some() {
                    break 'steps;
                }
                let of = groups.iter().zip(step).filter(|s| *s.1 != 0);
                let step: Move = of.map(|(&g, &s)| (g, s > 0)).collect();
                let Some(there) = moved(search, &here, &step, &near) else {
                    continue;
                };
                let v = seen.at(&there)?;
                let (least, size) = best.as_ref().map_or((value, 0), |b| (b.0, b.1));
                // Of two alike the farther one.
                let alike = best.is_some() && (v - least).abs() < GAIN && step.len() > size;
                if v < least - GAIN || alike {
                    best = Some((v, step.len(), there, step));
                }
            }
            let Some((v, _, there, step)) = best else {
                break;
            };
            (value, here) = (v, there);
            while let Some(there) = moved(search, &here, &step, &near) {
                let v = seen.at(&there)?;
                if v >= value - GAIN {
                    break;
                }
                (value, here) = (v, there);
            }
        }
    }
    let status = match (&seen.best, seen.run.over()) {
        (_, Some(why)) => why,
        (Some(_), None) => SolveStatus::Feasible,
        (None, None) => SolveStatus::Unresolved,
    };
    let bound = f64::NEG_INFINITY;
    Ok(Solution {
        method: SolveMethod::Local,
        ..seen.run.finish(search.base, status, bound, seen.best)
    })
}

/// The groups that have a case.
fn chosen(choice: &Choice) -> Vec<(usize, usize)> {
    let of = |(e, groups): (usize, &Vec<Option<usize>>)| {
        let with = (0..groups.len()).filter(|&g| groups[g].is_some());
        with.map(|g| (e, g)).collect::<Vec<_>>()
    };
    choice.iter().enumerate().flat_map(of).collect()
}

/// `choice` after `step`, with the cases nearest to `x` for the groups under the new ones.
/// `None` where there is no such case.
fn moved(search: &Search, choice: &Choice, step: &Move, x: &[f64]) -> Option<Choice> {
    let mut out = choice.clone();
    for &((e, g), up) in step {
        let groups = &search.eithers[e].groups;
        let members = &groups[g].members;
        let from = members.iter().position(|&k| Some(k) == out[e][g])?;
        let to = if up { from + 1 } else { from.checked_sub(1)? };
        out[e][g] = Some(*members.get(to)?);
        // A group comes after the one it is under.
        for h in 0..groups.len() {
            if groups[h].under.is_some_and(|k| !out[e].contains(&Some(k))) {
                out[e][h] = None;
            }
        }
    }
    let out = search.nearest(&out, x);
    search.open_groups(&out).is_empty().then_some(out)
}

/// The steps from a choice of `n` groups: one of them by 1, or any of them.
struct Steps {
    now: Vec<i8>,
    together: bool,
    count: usize,
}

impl Steps {
    fn new(n: usize, together: bool) -> Self {
        Steps {
            now: vec![if together { -1 } else { 0 }; n],
            together,
            count: 0,
        }
    }

    fn next(&mut self) -> Option<&[i8]> {
        let n = self.now.len();
        if !self.together {
            self.now.fill(0);
            let (g, up) = (self.count / 2, self.count % 2);
            *self.now.get_mut(g)? = if up == 0 { 1 } else { -1 };
        } else {
            // Counting in base 3, without the step that is none.
            loop {
                if self.count > 0 {
                    let last = self.now.iter().rposition(|&s| s < 1)?;
                    self.now[last] += 1;
                    self.now[last + 1..].fill(-1);
                }
                self.count += 1;
                if n > 0 && self.now.iter().any(|&s| s != 0) {
                    return Some(&self.now);
                }
                if n == 0 {
                    return None;
                }
            }
        }
        self.count += 1;
        Some(&self.now)
    }
}
