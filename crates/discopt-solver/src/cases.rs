//! Disjunctions by branch and bound over their cases (#2610).
//!
//! A node has chosen a case for some disjunctions, and its model has the rows of those
//! cases and leaves the other disjunctions out. That is a relaxation, solved globally, so
//! its bound holds for models that are not convex too (Lee and Grossmann 2000; Turkay and
//! Grossmann 1996 leave out the rows of cases that are not chosen as well). No row gets a
//! big-M, so no body needs a bound, and a function is never evaluated outside the case it
//! belongs to.
//!
//! After `discopt/gdp/algorithms/lbb.py` (#1775). A search over all choices, as
//! `enumerate.py` does, is this one without its bounds.

use crate::benders::{near, sign, Run};
use crate::logic::{Group, Logic, LogicRow, Lowered, Writer};
use crate::separate::CUT_TOL;
use discopt_core::bnb::spatial_build::BuildRefusal;
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::expr::ModelRepr;
use std::collections::HashSet;

/// The disjunctions of a model.
struct Either {
    alternatives: Vec<Vec<LogicRow>>,
    groups: Vec<Group>,
}

/// The chosen alternative per disjunction and group; `None` where none is, or where the
/// group is under an alternative that is not chosen.
type Choice = Vec<Vec<Option<usize>>>;

struct Node {
    bound: f64,
    choice: Choice,
}

struct Search<'a> {
    base: &'a ModelRepr,
    eithers: Vec<Either>,
    /// The indicators and sets, which every node has.
    others: Vec<Logic>,
    opts: &'a SolveOptions,
}

/// What a node's model says, in the sense of a minimisation.
struct Answer {
    status: SolveStatus,
    bound: f64,
    point: Option<(f64, Vec<f64>)>,
}

pub(crate) enum Refusal {
    NoFiniteBound(String),
    Model(BuildRefusal),
}

pub(crate) fn solve(
    base: &ModelRepr,
    logic: Vec<Logic>,
    opts: &SolveOptions,
) -> Result<Solution, Refusal> {
    let (mut eithers, mut others) = (Vec::new(), Vec::new());
    for item in logic {
        match item {
            Logic::Either {
                alternatives,
                groups,
                ..
            } => eithers.push(Either {
                alternatives,
                groups,
            }),
            other => others.push(other),
        }
    }
    let search = Search {
        base,
        eithers,
        others,
        opts,
    };
    search.run()
}

/// The bound a node's answer gives. An infinite one says that nothing is there, which only
/// the status may say.
fn bound_said(status: SolveStatus, bound: Option<f64>) -> f64 {
    let believed = |b: &f64| b.is_finite() || status == SolveStatus::Infeasible;
    bound.filter(believed).unwrap_or(f64::NEG_INFINITY)
}

impl Search<'_> {
    fn run(&self) -> Result<Solution, Refusal> {
        let mut run = Run::new(self.opts);
        let nothing: Choice = (self.eithers.iter())
            .map(|e| vec![None; e.groups.len()])
            .collect();
        let mut open = vec![Node {
            bound: f64::NEG_INFINITY,
            choice: nothing,
        }];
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
                open.push(Node { bound, choice });
            }
        }
        let bound = open.iter().fold(rest, |b, n| b.min(n.bound));
        if status == SolveStatus::Infeasible && (best.is_some() || bound < f64::INFINITY) {
            status = SolveStatus::Unresolved;
        }
        Ok(run.finish(self.base, status, bound, best))
    }

    /// The model with the rows of the chosen cases, solved.
    fn ask(&self, choice: &Choice, run: &mut Run) -> Result<Answer, Refusal> {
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
        let lowered = Lowered::new(w.model, self.others.clone(), run.deadline)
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
    fn open_groups(&self, choice: &Choice) -> Vec<(usize, usize)> {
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
    fn worst(&self, choice: &Choice, x: &[f64]) -> Option<(usize, usize)> {
        let missed = |&(e, g): &(usize, usize)| (self.group(e, g, x).0, (e, g));
        (self.open_groups(choice).iter().map(missed))
            .filter(|m| m.0 > CUT_TOL)
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|m| m.1)
    }

    /// `choice` with the case nearest to `x` in every open group.
    fn nearest(&self, choice: &Choice, x: &[f64]) -> Choice {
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
