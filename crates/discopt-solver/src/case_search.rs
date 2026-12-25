//! A search from choice to choice of the cases of disjunctions (#2610): for a good point,
//! without a bound.
//!
//! The cases of a disjunction are taken as given in order. From a choice the search looks at
//! those one step away, in one disjunction or in several at once, goes to the best that is
//! better, and repeats that step while it helps. It ends where no step does, which
//! says nothing about choices it has not seen (Ovalle et al. 2025).
//!
//! After `discopt/gdp/algorithms/ldsda.py`. The start is the choice nearest to a point: the
//! caller's, or that of the model without the disjunctions.

use crate::benders::Run;
use crate::cases::{Choice, Refusal, Search};
use crate::{Model, ModelError, Outcome};
use discopt_core::bnb::spatial_solve::{Solution, SolveMethod, SolveStatus};
use std::collections::HashMap;

/// A better value is one that is better by this much.
const GAIN: f64 = 1e-6;

/// A disjunction, a group in it, and one case up or down.
type Move = Vec<((usize, usize), bool)>;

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
        self.by_cases(|search, start| run(search, start, together))
    }
}

/// Values of the choices seen so far, and the best point.
struct Seen<'a> {
    of: &'a Search<'a>,
    run: Run<'a>,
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
        let found = match self.of.refuted(choice, &self.run) {
            true => None,
            false => self.of.ask(choice, &mut self.run)?.point,
        };
        let v = found.as_ref().map_or(f64::INFINITY, |p| p.0);
        if self.best.as_ref().map_or(f64::INFINITY, |b| b.0) > v {
            self.best = found;
        }
        self.value.insert(choice.clone(), v);
        Ok(v)
    }
}

fn run(search: &Search, start: Option<&[f64]>, together: bool) -> Result<Solution, Refusal> {
    let mut seen = Seen {
        of: search,
        run: Run::new(search.opts),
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
    let mut here = search.nearest(&search.nothing(), &near);
    // A group without cases stays open: no point is in it.
    if search.open_groups(&here).is_empty() {
        let mut value = seen.at(&here)?;
        'steps: loop {
            let mut best: Option<(f64, usize, Choice, Move)> = None;
            let groups = chosen(&here);
            let mut each = Steps::new(groups.len(), together);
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
