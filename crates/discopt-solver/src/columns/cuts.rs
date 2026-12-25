//! Cuts from the coupling rows and their integers: mixed-integer rounding and covers by the
//! separators of the MILP engine, and cliques of 0/1 variables that exclude each other. The
//! blocks know nothing of these rows, so what they hold is new to the master.
//!
//! A cut stays valid when blocks that are the same change places, as every coupling row does
//! too, and so does the mean over all such changes. That mean is what is added: with it these
//! blocks stay the same.
//!
//! After `discopt/decomposition/dantzig_wolfe/cuts.py`.

use super::{Count, Extra, Node, Pricing, Weight, CUTS, INF};
use crate::lots::factors;
use discopt_core::expr::{ConstraintSense, VarType};
use discopt_core::lp::cmir::separate_cmir_csc;
use discopt_core::lp::cover::separate_cover_csc;
use discopt_core::lp::simplex::SparseCols;
use std::collections::BTreeMap;

/// Least violation relative to the norm of a cut.
const VIOLATED: f64 = 1e-4;
/// What a side gives way, relative to all that is added up in the row.
const MARGIN: f64 = 1e-9;
/// Rows that are added up to one, and cuts that are looked at.
const AGGREGATED: usize = 6;
const LOOKED_AT: usize = 200;
/// Variables a clique is looked for among.
const CLIQUE: usize = 300;

/// `sum a x >= b` over the columns of the model.
type Cut = (BTreeMap<usize, f64>, f64);

/// A coupling row as `sum a x <= b`, or with `true` `= b`.
type Row = (Vec<(usize, f64)>, f64, bool);

impl Pricing<'_> {
    /// Cuts that the mean of `weights` breaks, the farthest first.
    pub(super) fn row_cuts(&self, node: &Node, weights: &[Weight]) -> Vec<Extra> {
        let rows = self.linear_rows();
        let mean = self.even(node, weights);
        let mut found = self.rounded(&rows, &mean);
        found.extend(self.cliques(&rows, &mean));
        let mut out: Vec<(f64, Cut)> = Vec::new();
        for cut in found {
            let Some((of, side)) = self.averaged(cut) else {
                continue;
            };
            let norm = of.values().map(|a| a * a).sum::<f64>().sqrt();
            let sum: f64 = of.iter().map(|(&j, a)| a * mean[j]).sum();
            let broken = (side - sum) / norm;
            let known = |c: &BTreeMap<usize, f64>, b: f64| *c == of && b >= side;
            let old = node.extra.iter().any(|e| match &e.count {
                Count::Linear(c) => known(c, e.side.1),
                _ => false,
            });
            if broken > VIOLATED && !old && !out.iter().any(|c| known(&c.1 .0, c.1 .1)) {
                out.push((broken, (of, side)));
            }
        }
        out.sort_by(|a, b| b.0.total_cmp(&a.0));
        out.truncate(CUTS);
        (out.into_iter())
            .map(|(_, (of, side))| Extra {
                count: Count::Linear(of),
                side: (ConstraintSense::Ge, side),
            })
            .collect()
    }

    fn linear_rows(&self) -> Vec<Row> {
        let mut rows = Vec::new();
        for (i, _) in &self.split.coupling {
            let c = &self.model.constraints[*i];
            let Some((terms, true)) = factors(&self.model.arena, c.body) else {
                continue;
            };
            let sign = if c.sense == ConstraintSense::Ge {
                -1.0
            } else {
                1.0
            };
            let terms: Vec<(usize, f64)> = (terms.iter()).map(|(&j, f)| (j, sign * f.0)).collect();
            if c.rhs.abs() < INF && !terms.is_empty() {
                rows.push((terms, sign * c.rhs, c.sense == ConstraintSense::Eq));
            }
        }
        rows
    }

    /// The mean of the columns, the same for all blocks that are the same.
    fn even(&self, node: &Node, weights: &[Weight]) -> Vec<f64> {
        let mut out = vec![0.0; self.model.n_vars];
        for (g, blocks) in self.kinds(node).iter().enumerate() {
            for &(p, _, w) in weights.iter().filter(|w| w.1 == g) {
                for &k in blocks {
                    let own = self.split.blocks[k].own.iter().zip(&self.columns[p].x);
                    own.for_each(|(&j, x)| out[j] += w / blocks.len() as f64 * x);
                }
            }
        }
        out
    }

    fn reach(&self, j: usize) -> (f64, f64) {
        let v = &self.model.variables[j];
        match v.var_type {
            VarType::Continuous => (v.lb[0], v.ub[0]),
            _ => (v.lb[0].ceil(), v.ub[0].floor()),
        }
    }

    fn whole(&self, j: usize) -> bool {
        self.model.variables[j].var_type != VarType::Continuous
    }

    /// Rounding cuts and covers of `rows` at `mean`.
    fn rounded(&self, rows: &[Row], mean: &[f64]) -> Vec<Cut> {
        let mut columns: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
        for (r, row) in rows.iter().enumerate() {
            for &(j, a) in &row.0 {
                columns.entry(j).or_default().push((r, a));
            }
        }
        let of: Vec<usize> = columns.keys().copied().collect();
        let (ns, m) = (of.len(), rows.len());
        let n = ns + m;
        let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
        let slacks = (0..m).map(|r| vec![(r, 1.0)]);
        for column in columns.into_values().chain(slacks) {
            idx.extend(column.iter().map(|t| t.0));
            val.extend(column.iter().map(|t| t.1));
            ptr.push(idx.len());
        }
        let clip = |v: f64| v.clamp(-INF, INF);
        let mut l: Vec<f64> = of.iter().map(|&j| clip(self.reach(j).0)).collect();
        let mut u: Vec<f64> = of.iter().map(|&j| clip(self.reach(j).1)).collect();
        let mut x: Vec<f64> = (of.iter().enumerate())
            .map(|(k, &j)| mean[j].clamp(l[k], u[k]))
            .collect();
        let mut whole: Vec<bool> = of.iter().map(|&j| self.whole(j)).collect();
        for (terms, side, equal) in rows {
            let sum: f64 = terms.iter().map(|&(j, a)| a * mean[j]).sum();
            let most = if *equal { 0.0 } else { INF };
            l.push(0.0);
            u.push(most);
            x.push((side - sum).clamp(0.0, most));
            whole.push(false);
        }
        let b: Vec<f64> = rows.iter().map(|r| r.1).collect();
        let a = SparseCols::from_csc(ptr, idx, val);
        let mut found = separate_cmir_csc(
            &a, n, m, &l, &u, &b, &x, &whole, m, AGGREGATED, LOOKED_AT, 1e-9, None,
        );
        found.extend(separate_cover_csc(
            &a, n, m, &l, &u, &b, &x, ns, &whole, m, 1e-9,
        ));
        let mut out = Vec::new();
        for cut in found {
            let mut sum: BTreeMap<usize, f64> = BTreeMap::new();
            let mut size: BTreeMap<usize, f64> = BTreeMap::new();
            let (mut side, mut rounding) = (cut.rhs, cut.rhs.abs());
            let mut add = |j: usize, a: f64| {
                *sum.entry(j).or_insert(0.0) += a;
                *size.entry(j).or_insert(0.0) += a.abs();
            };
            for (k, &a) in cut.coeffs.iter().enumerate().filter(|c| *c.1 != 0.0) {
                if k < ns {
                    add(of[k], a);
                    continue;
                }
                let (terms, b, _) = &rows[k - ns];
                terms.iter().for_each(|&(j, v)| add(j, -a * v));
                side -= a * b;
                rounding += (a * b).abs();
            }
            // Every sum over the box is off by its size times a few units.
            for (&j, s) in &size {
                let (lo, hi) = self.reach(j);
                rounding += s * lo.abs().max(hi.abs());
            }
            if rounding < 1e12 {
                out.push((sum, side - MARGIN * rounding.max(1.0)));
            }
        }
        out
    }

    /// Cliques of 0/1 variables no two of which fit in one of `rows`, grown from the largest
    /// value on, that hold more than 1 in `mean`.
    fn cliques(&self, rows: &[Row], mean: &[f64]) -> Vec<Cut> {
        let binary = |j: usize| self.whole(j) && self.reach(j) == (0.0, 1.0);
        let mut near: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (terms, side, equal) in rows {
            for sign in [1.0, -1.0].into_iter().take(1 + usize::from(*equal)) {
                let least: f64 = (terms.iter())
                    .map(|&(j, a)| {
                        let (lo, hi) = self.reach(j);
                        (sign * a * lo).min(sign * a * hi)
                    })
                    .sum();
                let room = sign * side - least;
                let mut on: Vec<(f64, usize)> = (terms.iter())
                    .map(|&(j, a)| (sign * a, j))
                    .filter(|&(a, j)| a > 0.0 && binary(j) && mean[j] > 1e-6)
                    .collect();
                on.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                on.truncate(CLIQUE);
                let apart = |a: f64| a > room + 1e-6 * room.abs().max(1.0);
                for (t, &(a, i)) in on.iter().enumerate() {
                    for &(b, j) in on[t + 1..].iter().take_while(|o| apart(a + o.0)) {
                        debug_assert!(b <= a);
                        near.entry(i).or_default().push(j);
                        near.entry(j).or_default().push(i);
                    }
                }
            }
        }
        for v in near.values_mut() {
            v.sort_unstable();
            v.dedup();
        }
        let mut order: Vec<usize> = near.keys().copied().collect();
        order.sort_by(|&a, &b| mean[b].total_cmp(&mean[a]).then(a.cmp(&b)));
        let mut out = Vec::new();
        for &start in &order {
            let mut clique = vec![start];
            for &j in order.iter().filter(|&&j| j != start) {
                if clique.iter().all(|i| near[i].binary_search(&j).is_ok()) {
                    clique.push(j);
                }
            }
            if clique.iter().map(|&j| mean[j]).sum::<f64>() > 1.0 + VIOLATED {
                out.push((clique.iter().map(|&j| (j, -1.0)).collect(), -1.0));
            }
        }
        out
    }

    /// The mean of `cut` over all changes of places of blocks that are the same, without
    /// factors that are nothing. `None` if a side that is open leaves none.
    fn averaged(&self, (of, mut side): Cut) -> Option<Cut> {
        let mut sums: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        let mut place: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        let mut copies: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (k, block) in self.split.blocks.iter().enumerate() {
            copies.entry(self.same[k]).or_default().push(k);
            for (t, &j) in block.own.iter().enumerate() {
                place.insert(j, (self.same[k], t));
            }
        }
        for (j, a) in &of {
            *sums.entry(*place.get(j)?).or_insert(0.0) += a;
        }
        let largest = of.values().fold(0.0f64, |t, a| t.max(a.abs()));
        let mut out = BTreeMap::new();
        let mut size = side.abs();
        for ((kind, t), a) in sums {
            let blocks = &copies[&kind];
            let a = a / blocks.len() as f64;
            for &k in blocks {
                let j = self.split.blocks[k].own[t];
                let (lo, hi) = self.reach(j);
                let far = lo.abs().max(hi.abs());
                if a != 0.0 && far >= 1e12 {
                    return None;
                }
                size += a.abs() * far;
                if a.abs() < 1e-9 * largest {
                    side -= (a * lo).max(a * hi);
                } else {
                    out.insert(j, a);
                }
            }
        }
        (!out.is_empty()).then(|| (out, side - MARGIN * size.max(1.0)))
    }
}
