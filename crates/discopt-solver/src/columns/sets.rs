//! Splitting on sets of bounds (Vanderbeck 2011): of the blocks that are the same, how many
//! have a point within a set of bounds is a whole number.
//!
//! Where weights are not whole there is always such a set, because any column can be told from
//! the others by finitely many bounds. So blocks that are the same need not be told apart as
//! long as all their variables are integer.
//!
//! After `discopt/decomposition/dantzig_wolfe/branching.py`.

use super::{Count, Extra, Node, Pricing, Weight, WHOLE};
use crate::blocks::Writer;
use discopt_core::expr::{ConstraintSense, ModelRepr, VarType};
use std::collections::VecDeque;

/// Sets that are looked at in one node.
const SETS: usize = 500;

/// Bounds on the integer variables of a kind of blocks, by place: at least (`true`) or at
/// most the value.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Within {
    /// The first block of the kind.
    pub(super) kind: usize,
    pub(super) bounds: Vec<(usize, bool, f64)>,
}

impl Within {
    pub(super) fn holds(&self, x: &[f64]) -> bool {
        (self.bounds.iter()).all(|&(t, up, v)| if up { x[t] > v - 0.5 } else { x[t] < v + 0.5 })
    }

    /// Add `u`, not 0, to the cost of the block with columns `own` where the bounds hold. The
    /// variables are integer and have finite bounds.
    pub(super) fn write(&self, w: &mut Writer, model: &ModelRepr, own: &[usize], u: f64) {
        let ends = |t: usize| {
            let v = &model.variables[own[t]];
            (v.lb[0].ceil(), v.ub[0].floor())
        };
        let z = w.variable(VarType::Binary, 0.0, 1.0);
        let cost = w.times(u, z);
        w.aim(cost);
        let mut all = vec![w.times(-1.0, z)];
        for &(t, up, v) in &self.bounds {
            let (lo, hi) = ends(t);
            let (sense, side, factor) = match (u < 0.0, up) {
                // Wanted: where it is 1 the bound has to hold.
                (true, true) => (ConstraintSense::Ge, lo, lo - v),
                (true, false) => (ConstraintSense::Le, hi, hi - v),
                // Unwanted: where the bound holds its mark has to be 1.
                (false, true) => (ConstraintSense::Le, v - 1.0, v - 1.0 - hi),
                (false, false) => (ConstraintSense::Ge, v + 1.0, v + 1.0 - lo),
            };
            let mark = match u < 0.0 {
                true => z,
                false => w.variable(VarType::Binary, 0.0, 1.0),
            };
            let x = w.times(1.0, w.at[&own[t]]);
            let m = w.times(factor, mark);
            w.row(vec![x, m], sense, side);
            all.push(w.times(1.0, mark));
        }
        if u > 0.0 {
            w.row(all, ConstraintSense::Le, self.bounds.len() as f64 - 1.0);
        }
    }
}

impl Pricing<'_> {
    /// The halves of `node` by how many blocks that are the same are within the fewest bounds
    /// for which `weights` gives no whole number.
    pub(super) fn bound_sets(&self, node: &Node, weights: &[Weight]) -> Option<[Node; 2]> {
        let mut kinds: Vec<usize> = (weights.iter()).map(|w| self.columns[w.0].kind).collect();
        kinds.sort_unstable();
        kinds.dedup();
        let part = |v: f64| (v - v.round()).abs();
        let mut open = VecDeque::new();
        for kind in kinds {
            if self.same.iter().filter(|s| **s == kind).count() > 1 {
                let of = weights.iter().filter(|w| self.columns[w.0].kind == kind);
                let of: Vec<(usize, f64)> = of.map(|w| (w.0, w.2)).collect();
                let bounds = Vec::new();
                open.push_back((Within { kind, bounds }, of));
            }
        }
        let mut seen = 0;
        while let Some((set, of)) = open.pop_front() {
            let own = &self.split.blocks[set.kind].own;
            // Of all bounds more, the one that is farthest from whole, or else splits best.
            let mut best: Option<(bool, f64, (usize, f64))> = None;
            for (t, &j) in own.iter().enumerate() {
                let v = &self.model.variables[j];
                if v.var_type == VarType::Continuous || v.ub[0] - v.lb[0] >= 1e6 {
                    continue;
                }
                let mut at: Vec<f64> = of.iter().map(|c| self.columns[c.0].x[t].round()).collect();
                at.sort_by(f64::total_cmp);
                at.dedup();
                for &v in at.iter().skip(1) {
                    seen += 1;
                    let above = of.iter().filter(|c| self.columns[c.0].x[t] > v - 0.5);
                    let sum: f64 = above.map(|c| c.1).sum();
                    let all: f64 = of.iter().map(|c| c.1).sum();
                    let cut = part(sum) > WHOLE;
                    let score = if cut { part(sum) } else { sum.min(all - sum) };
                    if best.is_none_or(|b| (cut, score) > (b.0, b.1)) {
                        best = Some((cut, score, (t, v)));
                    }
                }
            }
            let Some((cut, _, (t, v))) = best else {
                continue;
            };
            let halves = [(t, true, v), (t, false, v - 1.0)].map(|b| {
                let mut set = set.clone();
                set.bounds.push(b);
                let own = |c: &&(usize, f64)| set.holds(&self.columns[c.0].x);
                let of: Vec<(usize, f64)> = of.iter().filter(own).copied().collect();
                (set, of)
            });
            if !cut {
                if seen < SETS {
                    open.extend(halves);
                }
                continue;
            }
            let [(set, of), _] = halves;
            let v: f64 = of.iter().map(|c| c.1).sum();
            let known = |e: &Extra| matches!(&e.count, Count::Set(s) if *s == set);
            // Both sides at once would leave nothing to split.
            if node.extra.iter().filter(|e| known(e)).count() > 1 {
                continue;
            }
            return Some([false, true].map(|up| {
                let mut child = node.clone();
                let (sense, at) = match up {
                    true => (ConstraintSense::Ge, v.floor() + 1.0),
                    false => (ConstraintSense::Le, v.floor()),
                };
                child.extra.push(Extra {
                    count: Count::Set(set.clone()),
                    side: (sense, at),
                });
                child.u.push(0.0);
                child
            }));
        }
        None
    }
}
