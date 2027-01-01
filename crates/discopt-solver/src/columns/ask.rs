//! The cheapest point of a block: by a method of the caller ([`crate::PricingOracle`]), by a
//! dynamic program, or by a solve. What an oracle says is checked as far as it can be.

use super::{Column, Count, Node, Pricing, Run};
use crate::benders::lowered;
use crate::blocks::columns;
use crate::lots::factors;
use crate::pricing::{PricingAnswer, PricingBlock, PricingProblem, Restriction};
use crate::{knapsack, lots};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::SolveStatus;
use discopt_core::expr::{ConstraintSense, ModelRepr, VarType};
use std::collections::{BTreeMap, BTreeSet};

/// A claimed bound may be above the cost of a point by this, relative to their size: points
/// are allowed to miss a row by as much.
const CLAIM: f64 = 1e-6;

/// A proven bound of a block's cost, and a point; `None` for a block without a point.
type Cheapest = Option<(f64, Option<Vec<f64>>)>;

/// A pricing problem as an oracle sees it.
pub(super) struct Question {
    pub(super) lower: Vec<f64>,
    pub(super) upper: Vec<f64>,
    pub(super) cost: Vec<f64>,
    pub(super) restrictions: Vec<Restriction>,
    /// The most `cost` can be off by through its rounding.
    pub(super) loss: f64,
    /// The block with the node's bounds and rows, without costs.
    pub(super) plain: ModelRepr,
}

impl Question {
    pub(super) fn problem<'a>(&'a self, run: &Run) -> PricingProblem<'a> {
        PricingProblem {
            lower: &self.lower,
            upper: &self.upper,
            cost: &self.cost,
            restrictions: &self.restrictions,
            deadline: run.deadline,
        }
    }
}

fn claim(detail: String) -> BuildRefusal {
    BuildRefusal {
        kind: RefusalKind::Operator,
        detail,
    }
}

impl Pricing<'_> {
    /// Show each block that is the first of its kind to the oracles.
    pub(super) fn ask_oracles(&mut self) {
        self.pricers = self.split.blocks.iter().map(|_| None).collect();
        if self.how.options.oracles.is_empty() {
            return;
        }
        let model = self.model;
        let linking = self
            .split
            .coupling
            .iter()
            .flat_map(|r| &r.1)
            .map(|t| t.0 .1);
        let goals = self.split.blocks.iter().flat_map(|b| &b.goal).map(|t| t.1);
        let priced: BTreeSet<usize> = (linking.chain(goals))
            .filter_map(|id| columns(&model.arena, id))
            .flatten()
            .collect();
        for k in (0..self.split.blocks.len()).filter(|&k| self.same[k] == k) {
            let own = &self.split.blocks[k].own;
            // One that the model wrote itself has no handle.
            let vars = own
                .iter()
                .map(|&j| self.how.vars[j])
                .collect::<Option<Vec<_>>>();
            let Some(vars) = vars else { continue };
            let at: BTreeMap<usize, usize> = own.iter().enumerate().map(|(t, &j)| (j, t)).collect();
            let (mut rows, mut nonlinear) = (Vec::new(), 0);
            for &i in &self.split.blocks[k].rows {
                let c = &model.constraints[i];
                match factors(&model.arena, c.body) {
                    Some((terms, true)) => {
                        let (lo, hi) = match c.sense {
                            ConstraintSense::Le => (f64::NEG_INFINITY, c.rhs),
                            ConstraintSense::Ge => (c.rhs, f64::INFINITY),
                            ConstraintSense::Eq => (c.rhs, c.rhs),
                        };
                        let terms = terms.iter().map(|(j, f)| (at[j], f.0)).collect();
                        rows.push((lo, terms, hi));
                    }
                    _ => nonlinear += 1,
                }
            }
            let of = |j: &usize| &model.variables[*j];
            let block = PricingBlock {
                vars,
                lower: own.iter().map(|j| of(j).lb[0]).collect(),
                upper: own.iter().map(|j| of(j).ub[0]).collect(),
                integer: own
                    .iter()
                    .map(|j| of(j).var_type != VarType::Continuous)
                    .collect(),
                priced: own.iter().map(|j| priced.contains(j)).collect(),
                rows,
                nonlinear,
            };
            self.pricers[k] = self.how.options.oracles.iter().find_map(|o| o.read(&block));
        }
    }

    /// Block `k` at `node` under the multipliers `u` as an oracle sees it, `part` being its
    /// model. `None` if the costs are not linear, or their rounding has no limit.
    pub(super) fn question(
        &self,
        (k, part): (usize, &ModelRepr),
        node: &Node,
        u: &[f64],
    ) -> Option<Question> {
        let own = &self.split.blocks[k].own;
        let at: BTreeMap<usize, usize> = own.iter().enumerate().map(|(t, &j)| (j, t)).collect();
        let (goal, exact) = factors(&part.arena, part.objective)?;
        let (mut cost, mut loss) = (vec![0.0; own.len()], 0.0);
        for (&j, f) in goal.iter().filter(|t| *t.0 < own.len()) {
            cost[j] = f.0;
            if !exact {
                let v = &part.variables[j];
                let reach = v.lb[0].abs().max(v.ub[0].abs());
                loss += (f.2 + 3) as f64 * f64::EPSILON * f.1 * reach;
            }
        }
        if !loss.is_finite() || loss >= super::INF {
            return None;
        }
        let on = |i: usize| -> Vec<usize> {
            let of = self.split.coupling[i].1.iter().filter(|t| t.1 == Some(k));
            of.filter_map(|t| columns(&self.model.arena, t.0 .1))
                .flatten()
                .map(|j| at[&j])
                .collect()
        };
        let mut restrictions: Vec<Restriction> = (node.pairs.iter())
            .map(|&(i, j, both)| match both {
                true => Restriction::Together(on(i), on(j)),
                false => Restriction::Apart(on(i), on(j)),
            })
            .collect();
        let extra = node.extra.iter().zip(&u[self.split.coupling.len()..]);
        for (e, &u) in extra.filter(|e| *e.1 != 0.0) {
            match &e.count {
                Count::Triple(rows) => {
                    restrictions.push(Restriction::TwoOfThree(rows.map(on), u));
                }
                Count::Set(set) if set.kind == self.same[k] => {
                    restrictions.push(Restriction::Within(set.bounds.clone(), u));
                }
                // The others are in the costs.
                Count::Sum(_) | Count::Linear(_) | Count::Set(_) => {}
            }
        }
        let bounds = |side: fn(&discopt_core::expr::VarInfo) -> f64| {
            part.variables[..own.len()].iter().map(side).collect()
        };
        Some(Question {
            lower: bounds(|v| v.lb[0]),
            upper: bounds(|v| v.ub[0]),
            cost,
            restrictions,
            loss,
            plain: self.part(k, node, &vec![0.0; u.len()], true)?,
        })
    }

    /// `x` as a point of `plain`: itself, or with its integers and the rest that is best for
    /// `part`, the same block with costs. `Err` if that is not known.
    pub(super) fn settled(
        &self,
        x: Vec<f64>,
        (plain, part): (&ModelRepr, &ModelRepr),
        run: &mut Run,
    ) -> Result<Result<Option<Vec<f64>>, ()>, BuildRefusal> {
        let mut check = PointCheck::new(plain).map_err(|detail| BuildRefusal {
            kind: RefusalKind::Function,
            detail,
        })?;
        // On the bounds and whole, so that the node takes it for one of its own.
        let snapped = |mut x: Vec<f64>| {
            for (x, v) in x.iter_mut().zip(&plain.variables) {
                if v.var_type != VarType::Continuous {
                    *x = x.round();
                }
                *x = x.clamp(v.lb[0], v.ub[0]);
            }
            x.truncate(plain.n_vars);
            x
        };
        if let Ok(p) = check.check(&x) {
            return Ok(Ok(Some(snapped(p.x))));
        }
        if x.len() < plain.n_vars {
            return Ok(Ok(None));
        }
        let mut fixed = part.clone();
        for (v, x) in fixed.variables.iter_mut().zip(&x) {
            if v.var_type != VarType::Continuous {
                let x = x.round();
                if x.is_nan() || x < v.lb[0] || x > v.ub[0] {
                    return Ok(Ok(None));
                }
                (v.lb[0], v.ub[0]) = (x, x);
            }
        }
        let s = run.solve(&fixed)?;
        Ok(match (s.x, s.status) {
            (Some(x), _) => Ok(Some(snapped(x))),
            (None, SolveStatus::Infeasible) => Ok(None),
            _ => Err(()),
        })
    }

    /// The cost of `column` for block `k` with the rows of the master at `node` priced.
    pub(super) fn value(
        &self,
        column: &Column,
        k: usize,
        node: &Node,
        u: &[f64],
        violations: bool,
    ) -> [f64; 2] {
        let own = if violations { 0.0 } else { column.cost };
        let adds = self.adds(column, k, node);
        (adds.iter().zip(u)).fold([own, own.abs()], |[t, size], (a, u)| {
            [t + a * u, size + (a * u).abs()]
        })
    }

    /// The least cost of block `k` at `node`: a proven bound, and a point.
    pub(super) fn cheapest(
        &mut self,
        k: usize,
        node: &Node,
        u: &[f64],
        violations: bool,
        run: &mut Run,
    ) -> Result<Cheapest, BuildRefusal> {
        let Some(part) = self.part(k, node, u, violations) else {
            return Ok(None);
        };
        let first = self.same[k];
        if let Some(mut pricer) = self.pricers[first].take() {
            let question = self.question((k, &part), node, u);
            let answer = question
                .as_ref()
                .and_then(|q| pricer.price(&q.problem(run)));
            self.pricers[first] = Some(pricer);
            if let (Some(q), Some(answer)) = (question, answer) {
                run.nodes += 1; // for the node limit
                return self.weigh((k, &part), node, (u, violations), (&q, answer), run);
            }
        }
        self.by_crate(&part, run)
    }

    /// [`Self::cheapest`] without the oracles.
    fn by_crate(&self, part: &ModelRepr, run: &mut Run) -> Result<Cheapest, BuildRefusal> {
        Ok(match lots::price(part).or_else(|| knapsack::price(part)) {
            Some(found) => {
                run.nodes += 1; // for the node limit
                found.map(|(bound, x)| (bound, Some(x)))
            }
            None => {
                let s = run.solve(part)?;
                match s.status {
                    SolveStatus::Infeasible => None,
                    _ => Some((s.bound.unwrap_or(f64::NEG_INFINITY), s.x)),
                }
            }
        })
    }

    /// What of `answer` to `q` stands. A bound above the cost of a point is an error.
    fn weigh(
        &mut self,
        (k, part): (usize, &ModelRepr),
        node: &Node,
        (u, violations): (&[f64], bool),
        (q, answer): (&Question, PricingAnswer),
        run: &mut Run,
    ) -> Result<Cheapest, BuildRefusal> {
        let mut bound = answer.bound.unwrap_or(f64::NEG_INFINITY);
        if bound.is_nan() {
            return Err(claim("a pricing oracle gave NaN for a bound".into()));
        }
        let mut best: Option<(f64, Vec<f64>)> = None;
        let mut dropped = 0;
        for x in answer.points {
            let Ok(Some(x)) = self.settled(x, (&q.plain, part), run)? else {
                dropped += 1;
                continue;
            };
            let column = self.column(k, x);
            let [value, _] = self.value(&column, k, node, u, violations);
            if best.as_ref().is_none_or(|b| value < b.0) {
                best = Some((value, column.x.clone()));
            }
            self.add(column);
        }
        if let (Some(log), 1..) = (&run.opts.log, dropped) {
            log.line(&format!(
                "a pricing oracle gave {dropped} points that are none of its block"
            ));
        }
        let mut whole = None;
        if self.how.options.audit || best.is_none() && bound < f64::INFINITY {
            whole = Some(self.by_crate(part, run)?);
            if let Some(Some((_, Some(x)))) = &whole {
                let column = self.column(k, x.clone());
                self.add(column);
            }
        }
        // Everything known of this block, also what other rounds and the model's points gave.
        for c in self.columns.iter().filter(|c| c.kind == self.same[k]) {
            if self.inside(c, k, node) {
                let [value, size] = self.value(c, k, node, u, violations);
                if bound > value + CLAIM * size.max(1.0) {
                    return Err(claim(format!(
                        "a pricing oracle claims that no point costs less than {bound}, and \
                         one costs {value}"
                    )));
                }
            }
        }
        if bound == f64::INFINITY {
            return Ok(None);
        }
        bound = lowered(bound - q.loss, bound.abs());
        Ok(match (whole, best) {
            // No point of the oracle's to go on with.
            (Some(whole), None) => whole.map(|(b, x)| (b.max(bound), x)),
            (_, best) => Some((bound, best.map(|b| b.1))),
        })
    }

    /// Whether an oracle has a say.
    pub(super) fn asks(&self) -> bool {
        self.pricers.iter().any(Option::is_some)
    }

    /// Hold the parts of `x`, a point of the model, against what oracles will claim.
    pub(super) fn remember(&mut self, x: &[f64]) {
        for k in 0..self.split.blocks.len() {
            if self.pricers[self.same[k]].is_some() {
                let own = self.split.blocks[k].own.iter().map(|&j| x[j]).collect();
                let column = self.column(k, own);
                self.add(column);
            }
        }
    }
}
