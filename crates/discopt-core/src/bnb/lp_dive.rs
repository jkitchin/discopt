//! A dive through the relaxation's linear programs for a first point (#2491, #2953).
//!
//! Depth first from the tightened root box. At every node the box is propagated, and the
//! relaxation is built on it and solved from the basis of the node above. Then come three
//! children, the last of them first:
//!
//! 1. the most fractional integer on the side away from the relaxation's value,
//! 2. the same on the near side,
//! 3. all integers that are whole in the relaxation held there.
//!
//! Where no integer is fractional, a short search over the products tries to refute the
//! assignment ([`Dive::refute`]), and one that survives is completed by a local solve. If that
//! fails, the rest of the box stays in the search: `x_j` below its value, above it, and at it
//! with the other integers free. After [`JUMP`] nodes the search goes on from the oldest open
//! node, as an early mistake is not undone by one of the last decisions.
//!
//! No bound comes from it: a node without an answer in time is only not looked at.
//!
//! After `discopt/_lp_dive.py`, which took its idea from what SCIP does on the `gastrans582`
//! models of MINLPLib.

use crate::bnb::spatial_kernel::{
    kernel_node_fallback_factor, solve_spatial_node_blocks, SpatialKernelSpec,
};
use crate::bnb::spatial_propagate::propagate_spec_fixpoint;
use crate::bnb::spatial_tree::{spatial_branch_pick, SpatialTreeConfig};
use crate::clock::Instant;
use crate::lp::basis::Basis;
use crate::lp::simplex::farkas_exact::ExactFarkasNotNeeded;
use crate::lp::simplex::{LpStatus, SimplexOptions};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

/// Nodes with a linear program from one start.
const JUMP: usize = 50;
/// Rounds of propagation at a node.
const ROUNDS: usize = 10;
/// How far from a whole number a value is fractional.
const WHOLE: f64 = 1e-6;
/// Most time of one linear program. Most take 10 ms where 7,000 rows are; one that has not
/// ended by now is in numerical trouble.
const LP_MAX: Duration = Duration::from_millis(500);
/// Memory for the open nodes.
const BYTES: usize = 256 << 20;
/// Nodes to refute one assignment in, and how far a term may be from its relaxation for the
/// relaxation's point to be one of the model.
const REFUTE: usize = 60;
const TIGHT: f64 = 1e-6;

/// A basis, and where the blocks of rows of its linear program began.
type Start = Option<Arc<(Basis, Vec<usize>)>>;

struct Node {
    lo: Vec<f64>,
    hi: Vec<f64>,
    basis: Start,
}

/// What the relaxation says of a box.
enum Said {
    /// Nothing is left of it, and whether that took an LP.
    Empty(bool),
    Nothing,
    At(Vec<f64>, Start),
}

/// What a dive did.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Dived {
    pub(super) nodes: usize,
    pub(super) empty: usize,
    pub(super) given_up: usize,
    pub(super) jumps: usize,
    pub(super) assignments: usize,
    pub(super) refuted: usize,
    pub(super) refute_nodes: usize,
}

/// The search, which can go on where it stopped.
pub(super) struct LpDive {
    spec: SpatialKernelSpec,
    lp: SimplexOptions,
    ints: Vec<usize>,
    open: VecDeque<Node>,
    /// Nodes since the last start from the oldest one.
    since: usize,
    stop: Instant,
    pub(super) did: Dived,
}

impl LpDive {
    pub(super) fn new(spec: SpatialKernelSpec, lp: &SimplexOptions) -> Self {
        // No proof is asked of these LPs, and with a cost of zero, as in a model of
        // feasibility, each would stall before its costs are perturbed.
        let lp = SimplexOptions {
            dual_perturb_first: true,
            node_fallback_factor: kernel_node_fallback_factor(),
            ..lp.clone()
        };
        let top = Node {
            lo: spec.global_lo.clone(),
            hi: spec.global_hi.clone(),
            basis: None,
        };
        LpDive {
            ints: (0..spec.n_cols).filter(|&j| spec.integrality[j]).collect(),
            spec,
            lp,
            open: VecDeque::from([top]),
            since: 0,
            stop: Instant::now(),
            did: Dived::default(),
        }
    }

    /// Whether there is nothing left to look at, or no room for more.
    pub(super) fn ended(&self) -> bool {
        self.open.is_empty() || self.open.len() >= BYTES / (16 * self.spec.n_cols.max(1))
    }

    /// Propagates the box of `node`, and solves the relaxation on what is left of it.
    fn look(&self, node: &mut Node) -> Said {
        if !propagate_spec_fixpoint(&self.spec, &mut node.lo, &mut node.hi, None, ROUNDS) {
            return Said::Empty(false);
        }
        let own = SimplexOptions {
            deadline: Some(self.stop.min(Instant::now() + LP_MAX)),
            ..self.lp.clone()
        };
        let warm = (node.basis.as_deref()).map(|(b, rows)| (b, Some(&rows[..])));
        let (lo, hi) = (&node.lo, &node.hi);
        let r = solve_spatial_node_blocks(&self.spec, lo, hi, false, &own, warm, &[], true, false);
        match r.status {
            LpStatus::Optimal => Said::At(r.x, Some(Arc::new((r.basis, r.blocks)))),
            LpStatus::Infeasible => Said::Empty(true),
            _ => Said::Nothing,
        }
    }

    /// `None` if `node`'s box is proved to hold no point of the model, by a short search that
    /// halves it at the product that is furthest off; else a point to start from.
    fn refute(&mut self, node: Node, x: &[f64]) -> Option<Vec<f64>> {
        let width: Vec<f64> = (self.spec.global_lo.iter())
            .zip(&self.spec.global_hi)
            .map(|(l, u)| (u - l).max(1e-12))
            .collect();
        let config = SpatialTreeConfig::default();
        let mut open = vec![node];
        let mut left = REFUTE;
        while let Some(mut node) = open.pop() {
            if left == 0 || crate::clock::past(self.stop) {
                return Some(x.to_vec());
            }
            left -= 1;
            self.did.refute_nodes += 1;
            let (y, basis) = match self.look(&mut node) {
                Said::Empty(_) => continue,
                Said::Nothing => return Some(x.to_vec()),
                Said::At(y, basis) => (y, basis),
            };
            let (gap, pick) =
                spatial_branch_pick(&self.spec, &y, &node.lo, &node.hi, &width, &config);
            if gap <= TIGHT {
                return Some(y);
            }
            let Some((j, _)) = pick else {
                return Some(y);
            };
            let at = 0.5 * (node.lo[j] + node.hi[j]);
            let (mut above, mut below) = (node.lo.clone(), node.hi.clone());
            (above[j], below[j]) = (at, at);
            open.push(Node {
                lo: above,
                hi: node.hi,
                basis: basis.clone(),
            });
            open.push(Node {
                lo: node.lo,
                hi: below,
                basis,
            });
        }
        None
    }

    /// Goes on until `stop`, or until an assignment is completed: the value that `complete`
    /// gives for it. It is handed a point with whole integers.
    pub(super) fn run(
        &mut self,
        stop: Instant,
        mut complete: impl FnMut(&[f64]) -> Option<f64>,
    ) -> Option<f64> {
        let _no_exact = ExactFarkasNotNeeded::enter();
        self.stop = stop;
        while !crate::clock::past(stop) && !self.ended() {
            let next = if self.since >= JUMP && self.open.len() > 1 {
                (self.since, self.did.jumps) = (0, self.did.jumps + 1);
                self.open.pop_front()
            } else {
                self.open.pop_back()
            };
            let mut node = next?;
            (self.did.nodes, self.since) = (self.did.nodes + 1, self.since + 1);
            let (x, basis) = match self.look(&mut node) {
                Said::At(x, basis) => (x, basis),
                Said::Empty(by_lp) => {
                    self.did.empty += 1;
                    self.since -= usize::from(!by_lp);
                    continue;
                }
                Said::Nothing if crate::clock::past(stop) => {
                    self.open.push_back(node); // for the next time
                    break;
                }
                Said::Nothing => {
                    self.did.given_up += 1;
                    continue;
                }
            };
            let Node { lo, hi, .. } = node;
            let free: Vec<usize> = (self.ints.iter().copied())
                .filter(|&j| hi[j] - lo[j] > 0.5)
                .collect();
            let part = |j: usize| (x[j] - x[j].round()).abs();
            let odd = (free.iter().copied())
                .filter(|&j| part(j) > WHOLE)
                .reduce(|a, b| if part(b) > part(a) { b } else { a });
            if let Some(j) = odd {
                self.split(j, &x, (lo, hi), &free, basis);
                continue;
            }
            self.did.assignments += 1;
            let v = self.whole(&x, &lo, &hi);
            let mut at = Node {
                lo: lo.clone(),
                hi: hi.clone(),
                basis: basis.clone(),
            };
            for &j in &self.ints {
                (at.lo[j], at.hi[j]) = (v[j], v[j]);
            }
            match self.refute(at, &v) {
                None => self.did.refuted += 1,
                Some(y) => {
                    let found = complete(&self.whole(&y, &lo, &hi));
                    if found.is_some() {
                        return found;
                    }
                }
            }
            self.others(&v, (lo, hi), &free, basis);
        }
        None
    }

    /// `x` with its integers whole, in `lo..hi`.
    fn whole(&self, x: &[f64], lo: &[f64], hi: &[f64]) -> Vec<f64> {
        let mut x = x[..self.spec.n_cols].to_vec();
        for &j in &self.ints {
            x[j] = x[j].round().clamp(lo[j], hi[j]);
        }
        x
    }

    /// The children of a node with `x_j` fractional, the one to look at first last.
    fn split(
        &mut self,
        j: usize,
        x: &[f64],
        (mut lo, mut hi): (Vec<f64>, Vec<f64>),
        free: &[usize],
        basis: Start,
    ) {
        let (mut above, mut below) = (lo.clone(), hi.clone());
        (above[j], below[j]) = (x[j].ceil(), x[j].floor());
        let (down, up) = ((lo.clone(), below), (above, hi.clone()));
        let nearer_down = x[j] - x[j].floor() < 0.5;
        let (near, far) = if nearer_down { (down, up) } else { (up, down) };
        self.push(far, &basis);
        self.push(near, &basis);
        let mut any = false;
        for &k in free {
            if (x[k] - x[k].round()).abs() <= WHOLE {
                (lo[k], hi[k], any) = (x[k].round(), x[k].round(), true);
            }
        }
        if any {
            self.push((lo, hi), &basis);
        }
    }

    /// The box `lo..hi` without the assignment `v`, which was no use.
    fn others(
        &mut self,
        v: &[f64],
        (mut lo, hi): (Vec<f64>, Vec<f64>),
        free: &[usize],
        basis: Start,
    ) {
        let Some(&j) = free.first() else {
            return;
        };
        let (mut at_lo, mut at_hi) = (lo.clone(), hi.clone());
        (at_lo[j], at_hi[j]) = (v[j], v[j]);
        self.push((at_lo, at_hi), &basis);
        if lo[j] < v[j] {
            let mut below = hi.clone();
            below[j] = v[j] - 1.0;
            self.push((lo.clone(), below), &basis);
        }
        if hi[j] > v[j] {
            lo[j] = v[j] + 1.0;
            self.push((lo, hi), &basis);
        }
    }

    fn push(&mut self, (lo, hi): (Vec<f64>, Vec<f64>), basis: &Start) {
        let basis = basis.clone();
        self.open.push_back(Node { lo, hi, basis });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::spatial_kernel::{EnvTerm, FixedRow};
    use std::time::Duration;

    /// Whole `x, y` in `0..=sum` with `x + y = sum` and `x y = product`, and no objective.
    fn product_of(sum: f64, product: f64) -> SpatialKernelSpec {
        let row = |sign: f64| FixedRow {
            cols: vec![0, 1],
            coeffs: vec![sign, sign],
            rhs: sign * sum,
        };
        SpatialKernelSpec {
            complements: vec![],
            zeros: vec![],
            n_cols: 3,
            n_orig: 2,
            c: vec![0.0; 3],
            integrality: vec![true, true, false],
            global_lo: vec![0.0, 0.0, product],
            global_hi: vec![sum, sum, product],
            fixed_rows: vec![row(1.0), row(-1.0)],
            terms: vec![EnvTerm::Bilinear { i: 0, j: 1, w: 2 }],
            norm_terms: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    fn dive(spec: &SpatialKernelSpec) -> (Option<f64>, Dived, Vec<Vec<f64>>) {
        let mut asked = Vec::new();
        let stop = Instant::now() + Duration::from_secs(20);
        let mut dive = LpDive::new(spec.clone(), &SimplexOptions::default());
        let found = dive.run(stop, |x| {
            asked.push(x.to_vec());
            (x[0] + x[1] == spec.fixed_rows[0].rhs && x[0] * x[1] == spec.global_lo[2])
                .then_some(0.0)
        });
        let did = dive.did;
        assert!(!crate::clock::past(stop), "{did:?}");
        (found, did, asked)
    }

    /// The first assignment that is completed ends it, and the point handed on is whole.
    #[test]
    fn finds_an_assignment_the_products_allow_2953() {
        for (sum, product, roots) in [
            (12.0, 35.0, [5.0, 7.0]),
            (2000.0, 999_951.0, [993.0, 1007.0]),
        ] {
            let (found, did, asked) = dive(&product_of(sum, product));
            assert_eq!(found, Some(0.0), "{did:?}");
            let last = asked.last().expect("it was asked");
            assert!(
                roots.contains(&last[0]) && roots.contains(&last[1]),
                "{last:?}"
            );
            assert!(did.nodes > 0 && did.assignments > did.refuted, "{did:?}");
        }
    }

    /// Without a point the search ends, as every part of a box that failed is smaller than
    /// it, and nothing false comes from it.
    #[test]
    fn ends_where_no_assignment_can_be_completed_2953() {
        let mut nodes = 0;
        for (sum, product) in [(12.0, 34.0), (2000.0, 999_950.0)] {
            let (found, did, asked) = dive(&product_of(sum, product));
            assert_eq!(found, None, "{did:?} {asked:?}");
            nodes += did.nodes;
        }
        assert!(nodes > 3, "{nodes}");
    }

    /// An assignment that the relaxation allows and the products do not is refuted by halving
    /// the box, without a call of the local solver.
    #[test]
    fn an_assignment_no_point_completes_is_refuted_2953() {
        // x + y = 2.5 and x y = 1.5626, which is above the greatest product of such two, 1.5625,
        // by so little that propagation takes many rounds to empty the box.
        let row = |sign: f64| FixedRow {
            cols: vec![1, 2],
            coeffs: vec![sign, sign],
            rhs: sign * 2.5,
        };
        let spec = SpatialKernelSpec {
            n_cols: 4,
            n_orig: 3,
            c: vec![0.0; 4],
            integrality: vec![true, false, false, false],
            global_lo: vec![0.0, 0.0, 0.0, 1.5626],
            global_hi: vec![1.0, 2.0, 2.0, 1.5626],
            fixed_rows: vec![row(1.0), row(-1.0)],
            terms: vec![EnvTerm::Bilinear { i: 1, j: 2, w: 3 }],
            ..product_of(0.0, 0.0)
        };
        let stop = Instant::now() + Duration::from_secs(20);
        let mut calls = 0;
        let mut dive = LpDive::new(spec, &SimplexOptions::default());
        let found = dive.run(stop, |_| {
            calls += 1;
            None
        });
        let did = dive.did;
        assert_eq!((found, calls), (None, 0), "{did:?}");
        assert!(did.refuted > 0 && did.refute_nodes > did.refuted, "{did:?}");
    }
}
