//! Disjunctions by branch and bound over their cases (#2610).
//!
//! A node has chosen a case for some disjunctions, and its model has the rows of those
//! cases and leaves the other disjunctions out. That is a relaxation, solved globally, so
//! its bound holds for models that are not convex too (Lee and Grossmann 2000; Turkay and
//! Grossmann 1996 leave out the rows of cases that are not chosen as well). No row gets a
//! big-M, so no body needs a bound, and a function is never evaluated outside the case it
//! belongs to.
//!
//! Cases that propagation refutes are not solved, and a group with one case left has it.
//!
//! After `discopt/gdp/algorithms/lbb.py` (#1775). A search over all choices, as
//! `enumerate.py` does, is this one without its bounds.

use crate::benders::{near, sign, Run};
use crate::disjunct::Writing;
use crate::logic::{Group, Logic, LogicRow, Lowered, Writer, SWEEPS, SWEEP_TOL};
use crate::separate::CUT_TOL;
use discopt_core::bnb::spatial_build::BuildRefusal;
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::expr::ModelRepr;
use discopt_core::presolve::fbbt::{any_empty_beyond, fbbt_until, FEAS_TOL};
use std::collections::{HashSet, VecDeque};

/// The disjunctions of a model.
pub(crate) struct Either {
    pub(crate) alternatives: Vec<Vec<LogicRow>>,
    pub(crate) groups: Vec<Group>,
    pub(crate) how: Writing,
}

/// The chosen alternative per disjunction and group; `None` where none is, or where the
/// group is under an alternative that is not chosen.
pub(crate) type Choice = Vec<Vec<Option<usize>>>;

struct Node {
    bound: f64,
    choice: Choice,
}

/// What the methods that choose cases share.
pub(crate) struct Search<'a> {
    pub(crate) base: &'a ModelRepr,
    pub(crate) eithers: Vec<Either>,
    /// The indicators and sets, which every node has.
    pub(crate) others: Vec<Logic>,
    pub(crate) opts: &'a SolveOptions,
}

/// What a node's model says, in the sense of a minimisation.
pub(crate) struct Answer {
    pub(crate) status: SolveStatus,
    pub(crate) bound: f64,
    pub(crate) point: Option<(f64, Vec<f64>)>,
}

pub(crate) enum Refusal {
    NoFiniteBound(String),
    Model(BuildRefusal),
}

impl<'a> Search<'a> {
    pub(crate) fn new(base: &'a ModelRepr, logic: Vec<Logic>, opts: &'a SolveOptions) -> Self {
        let (mut eithers, mut others) = (Vec::new(), Vec::new());
        for item in logic {
            match item {
                Logic::Either {
                    alternatives,
                    groups,
                    how,
                    ..
                } => eithers.push(Either {
                    alternatives,
                    groups,
                    how,
                }),
                other => others.push(other),
            }
        }
        Search {
            base,
            eithers,
            others,
            opts,
        }
    }
}

/// The bound a node's answer gives. An infinite one says that nothing is there, which only
/// the status may say.
fn bound_said(status: SolveStatus, bound: Option<f64>) -> f64 {
    let believed = |b: &f64| b.is_finite() || status == SolveStatus::Infeasible;
    bound.filter(believed).unwrap_or(f64::NEG_INFINITY)
}

impl Search<'_> {
    pub(crate) fn run(&self) -> Result<Solution, Refusal> {
        let mut run = Run::new(self.opts);
        let mut open = Vec::new();
        open.extend(self.settled(self.nothing(), &run).map(|choice| Node {
            bound: f64::NEG_INFINITY,
            choice,
        }));
        let mut best: Option<(f64, Vec<f64>)> = None;
        // The least bound of a node that ended open and cannot be split.
        let mut rest = f64::INFINITY;
        let mut tried = HashSet::new();
        let mut status = SolveStatus::Infeasible;
        let value = |best: &Option<(f64, Vec<f64>)>| best.as_ref().map_or(f64::INFINITY, |b| b.0);
        // Last in, first out among equal bounds.
        while let Some(at) = (0..open.len())
            .min_by(|&a, &b| (open[a].bound.total_cmp(&open[b].bound)).then(b.cmp(&a)))
        {
            let node = open.swap_remove(at);
            let done = |bound: f64| {
                bound >= value(&best) || near(value(&best), bound.min(rest), self.opts)
            };
            if done(node.bound) {
                rest = rest.min(node.bound);
                break;
            }
            if let Some(why) = run.over() {
                (status, rest) = (why, rest.min(node.bound));
                break;
            }
            let found = self.ask(&node.choice, &mut run)?;
            if found.status == SolveStatus::Infeasible {
                continue;
            }
            let bound = found.bound.max(node.bound);
            let split = match &found.point {
                Some((v, x)) if found.status != SolveStatus::Unbounded => {
                    let split = self.worst(&node.choice, x);
                    if split.is_none() && *v < value(&best) {
                        best = Some((*v, x.clone()));
                    }
                    split
                }
                _ => self.open_groups(&node.choice).first().copied(),
            };
            let Some((e, g)) = split else {
                if found.status == SolveStatus::Unbounded {
                    let s = run.finish(self.base, found.status, bound, found.point);
                    return Ok(s);
                }
                rest = rest.min(bound);
                if !matches!(found.status, SolveStatus::Optimal) {
                    status = found.status;
                }
                continue;
            };
            // A first point: the cases nearest to this one.
            if let (None, Some((_, x))) = (&best, &found.point) {
                let whole = self.nearest(&node.choice, x);
                // A group without cases stays open, and no point is in it.
                if self.open_groups(&whole).is_empty() && tried.insert(whole.clone()) {
                    best = self.ask(&whole, &mut run)?.point;
                }
            }
            for &k in &self.eithers[e].groups[g].members {
                let mut choice = node.choice.clone();
                choice[e][g] = Some(k);
                let left = self.settled(choice, &run);
                open.extend(left.map(|choice| Node { bound, choice }));
            }
        }
        let bound = open.iter().fold(rest, |b, n| b.min(n.bound));
        if status == SolveStatus::Infeasible && (best.is_some() || bound < f64::INFINITY) {
            status = SolveStatus::Unresolved;
        }
        Ok(run.finish(self.base, status, bound, best))
    }

    /// No case for any group.
    pub(crate) fn nothing(&self) -> Choice {
        let none = |e: &Either| vec![None; e.groups.len()];
        self.eithers.iter().map(none).collect()
    }

    /// The model with the rows of the chosen cases.
    pub(crate) fn part(&self, choice: &Choice) -> ModelRepr {
        let mut w = Writer::new(self.base.clone());
        for (either, chosen) in self.eithers.iter().zip(choice) {
            for row in chosen
                .iter()
                .flatten()
                .flat_map(|&k| &either.alternatives[k])
            {
                w.whole_row(&row.terms, row.rest, row.lower, row.upper, "a case");
            }
        }
        w.model
    }

    /// Whether propagation alone shows that the chosen cases do not go together.
    pub(crate) fn refuted(&self, choice: &Choice, run: &Run) -> bool {
        let box_ = fbbt_until(&self.part(choice), SWEEPS, SWEEP_TOL, run.deadline);
        any_empty_beyond(&box_, FEAS_TOL)
    }

    /// `choice` with the case of each group that has only one left by [`Self::refuted`];
    /// `None` where a group has none left. After `gdp/propagate.py`.
    fn settled(&self, mut choice: Choice, run: &Run) -> Option<Choice> {
        let mut open = VecDeque::from(self.open_groups(&choice));
        while let Some((e, g)) = open.pop_front() {
            let mut left = Vec::new();
            for &k in &self.eithers[e].groups[g].members {
                choice[e][g] = Some(k);
                if !self.refuted(&choice, run) {
                    left.push(k);
                }
            }
            choice[e][g] = None;
            if let [k] = left[..] {
                choice[e][g] = Some(k);
                let more = self.open_groups(&choice).into_iter();
                let under =
                    |&(f, h): &(usize, usize)| f == e && self.eithers[f].groups[h].under == Some(k);
                open.extend(more.filter(under));
            } else if left.is_empty() {
                return None;
            }
        }
        Some(choice)
    }

    /// [`Self::part`], solved.
    pub(crate) fn ask(&self, choice: &Choice, run: &mut Run) -> Result<Answer, Refusal> {
        let lowered = Lowered::new(self.part(choice), self.others.clone(), run.deadline)
            .map_err(Refusal::NoFiniteBound)?;
        let s = run.solve(lowered.model()).map_err(Refusal::Model)?;
        let s = lowered.judge(s, self.opts, run.deadline);
        let sign = sign(self.base);
        Ok(Answer {
            status: s.status,
            bound: bound_said(s.status, s.bound.map(|b| sign * b)),
            point: s.objective.map(|v| sign * v).zip(s.x),
        })
    }

    /// The groups that need a case and have none, as disjunction and group.
    pub(crate) fn open_groups(&self, choice: &Choice) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (e, (either, chosen)) in self.eithers.iter().zip(choice).enumerate() {
            for (g, group) in either.groups.iter().enumerate() {
                let active = group.under.is_none_or(|k| chosen.contains(&Some(k)));
                if active && chosen[g].is_none() {
                    out.push((e, g));
                }
            }
        }
        out
    }

    /// The group whose cases `x` misses by the most; `None` when it is in a case of each.
    pub(crate) fn worst(&self, choice: &Choice, x: &[f64]) -> Option<(usize, usize)> {
        let missed = |&(e, g): &(usize, usize)| (self.group(e, g, x).0, (e, g));
        (self.open_groups(choice).iter().map(missed))
            .filter(|m| m.0 > CUT_TOL)
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|m| m.1)
    }

    /// `choice` with the case nearest to `x` in every open group.
    pub(crate) fn nearest(&self, choice: &Choice, x: &[f64]) -> Choice {
        let mut choice = choice.clone();
        loop {
            let open = self.open_groups(&choice);
            let mut some = false;
            for (e, g) in open {
                choice[e][g] = self.group(e, g, x).1;
                some |= choice[e][g].is_some();
            }
            if !some {
                return choice;
            }
        }
    }

    /// By how much `x` misses the nearest case of a group, relative to the sides, and
    /// which one that is. A group without cases is missed by any point.
    fn group(&self, e: usize, g: usize, x: &[f64]) -> (f64, Option<usize>) {
        let either = &self.eithers[e];
        let mut nearest = (f64::INFINITY, None);
        for &k in &either.groups[g].members {
            let rows = either.alternatives[k].iter().map(|r| self.off(r, x));
            let within = (either.groups.iter().enumerate())
                .filter(|(_, inner)| inner.under == Some(k))
                .map(|(inner, _)| self.group(e, inner, x).0);
            let off = rows.chain(within).fold(0.0, f64::max);
            if off < nearest.0 || nearest.1.is_none() {
                nearest = (off, Some(k));
            }
        }
        nearest
    }

    fn off(&self, row: &LogicRow, x: &[f64]) -> f64 {
        let linear: f64 = row.terms.iter().map(|&(j, a)| a * x[j]).sum();
        let v = linear + row.rest.map_or(0.0, |r| self.base.arena.evaluate(r, x));
        let by = |by: f64, side: f64| {
            if side.is_finite() {
                by / side.abs().max(1.0)
            } else {
                0.0
            }
        };
        match v.is_nan() {
            true => f64::INFINITY,
            false => by(row.lower - v, row.lower)
                .max(by(v - row.upper, row.upper))
                .max(0.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_infinite_bound_does_not_prune_an_open_node() {
        let (inf, open) = (f64::INFINITY, SolveStatus::Unresolved);
        assert_eq!(bound_said(open, Some(inf)), -inf);
        assert_eq!(bound_said(open, Some(f64::NAN)), -inf);
        assert_eq!(bound_said(open, None), -inf);
        assert_eq!(bound_said(open, Some(2.0)), 2.0);
        assert_eq!(bound_said(SolveStatus::Infeasible, Some(inf)), inf);
    }
}
