//! A point by taking columns for good, one after the other, and fixing 0/1 variables one
//! value of which cannot be better than the best point.
//!
//! After `discopt/decomposition/dantzig_wolfe/heuristics.py` (diving with a second choice
//! early on, Sadykov et al. 2019) and `probing.py`. Probing here takes any block that is
//! priced without a search, not lot sizing only.

use super::{Low, Node, Pricing, Run, Weight, WHOLE};
use crate::{knapsack, lots};
use discopt_core::bnb::spatial_build::BuildRefusal;
use discopt_core::expr::VarType;

/// Dives from one node. The later ones take the second best column once, the `k`-th in its
/// step `k`.
const DIVES: usize = 4;

/// What [`Pricing::probe`] did to a node.
pub(super) enum Probed {
    /// This many variables are fixed.
    Fixed(usize),
    /// Neither value of one of them leaves anything better.
    Nothing,
}

impl Pricing<'_> {
    /// Points found from `weights`, the master's at `node`. They say nothing about bounds.
    pub(super) fn dive(
        &mut self,
        node: &Node,
        weights: &[Weight],
        cutoff: f64,
        run: &mut Run,
    ) -> Result<Vec<Vec<f64>>, BuildRefusal> {
        let mut out = Vec::new();
        for dive in 0..DIVES {
            let mut here = node.clone();
            let mut weights = weights.to_vec();
            let mut second = dive == 0;
            for step in 1.. {
                if run.over().is_some() {
                    return Ok(out);
                }
                let kinds = self.kinds(&here);
                let mut free: Vec<Weight> = (weights.iter().copied())
                    .filter(|w| self.is_free(kinds[w.1][0], &here))
                    .collect();
                if free.is_empty() {
                    let (mean, heavy) = self.mean(&here, &weights);
                    out.extend(self.rest_solved(&mean, run)?);
                    out.push(heavy);
                    break;
                }
                free.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
                let other = step == dive && free.len() > 1;
                second |= other;
                let (p, g, w) = free[usize::from(other)];
                // Whole weights at once.
                let count = ((w + WHOLE).floor() as usize).clamp(1, kinds[g].len());
                for &k in &kinds[g][..count] {
                    for (t, &j) in self.split.blocks[k].own.iter().enumerate() {
                        if self.model.variables[j].var_type != VarType::Continuous {
                            let x = self.columns[p].x[t];
                            here.lo.insert(j, x);
                            here.hi.insert(j, x);
                        }
                    }
                }
                let found = self.price(&mut here, cutoff, 0, run)?;
                match found.weights {
                    Some(next) if here.bound < cutoff => weights = next,
                    _ => break,
                }
            }
            if !second {
                break; // no step where there was another choice
            }
        }
        Ok(out)
    }

    /// Whether block `k` has an integer variable that `node` leaves a choice.
    fn is_free(&self, k: usize, node: &Node) -> bool {
        self.split.blocks[k].own.iter().any(|j| {
            let v = &self.model.variables[*j];
            let fixed = node
                .lo
                .get(j)
                .zip(node.hi.get(j))
                .is_some_and(|(l, h)| l == h);
            v.var_type != VarType::Continuous && !fixed && v.lb[0] < v.ub[0]
        })
    }

    /// The best point with the integers of `x`, if there is anything besides them.
    pub(super) fn rest_solved(
        &self,
        x: &[f64],
        run: &mut Run,
    ) -> Result<Option<Vec<f64>>, BuildRefusal> {
        let mut fixed = self.model.clone();
        for (j, v) in fixed.variables.iter_mut().enumerate() {
            if v.var_type != VarType::Continuous {
                let x = x[j].round().clamp(v.lb[0], v.ub[0]);
                (v.lb[0], v.ub[0]) = (x, x);
            }
        }
        match fixed.variables.iter().all(|v| v.lb[0] == v.ub[0]) {
            true => Ok(Some(fixed.variables.iter().map(|v| v.lb[0]).collect())),
            false => Ok(run.solve(&fixed)?.x),
        }
    }

    /// With `value = L(u)` at `node`, made of `lows`: where a block alone of its kind has to
    /// pay so much for one value of a 0/1 variable that the whole is at `cutoff` or above,
    /// the other value is fixed.
    pub(super) fn probe(
        &mut self,
        node: &mut Node,
        (value, lows): &(f64, Vec<Low>),
        cutoff: f64,
        run: &mut Run,
    ) -> Result<Probed, BuildRefusal> {
        let mut fixed = 0;
        for low in lows.iter().filter(|l| l.blocks.len() == 1) {
            let k = low.blocks[0];
            let Some(part) = self.part(k, node, &node.u, false) else {
                continue;
            };
            let quick = lots::price(&part).is_some() || knapsack::price(&part).is_some();
            if !quick && self.pricers[self.same[k]].is_none() {
                continue;
            }
            for t in 0..self.split.blocks[k].own.len() {
                let v = &part.variables[t];
                if v.var_type == VarType::Continuous || (v.lb[0], v.ub[0]) != (0.0, 1.0) {
                    continue;
                }
                let j = self.split.blocks[k].own[t];
                let mut out = [false; 2];
                for (one, out) in out.iter_mut().enumerate() {
                    let v = one as f64;
                    // The value of the cheapest point costs nothing more.
                    if low.x.as_ref().is_some_and(|x| x[t].round() == v) {
                        continue;
                    }
                    if run.over().is_some() {
                        return Ok(Probed::Fixed(fixed));
                    }
                    let mut here = node.clone();
                    here.lo.insert(j, v);
                    here.hi.insert(j, v);
                    let u = here.u.clone();
                    *out = match self.cheapest(k, &here, &u, false, run)? {
                        None => true,
                        Some((bound, _)) => {
                            let size = value.abs() + low.bound.abs() + bound.abs();
                            let whole = value - low.bound + bound - 1e-12 * size;
                            whole >= cutoff
                        }
                    };
                }
                match out {
                    [true, true] => return Ok(Probed::Nothing),
                    [false, false] => {}
                    [zero, _] => {
                        let v = f64::from(u8::from(zero));
                        node.lo.insert(j, v);
                        node.hi.insert(j, v);
                        fixed += 1;
                    }
                }
            }
        }
        Ok(Probed::Fixed(fixed))
    }
}
