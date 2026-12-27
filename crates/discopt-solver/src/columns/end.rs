//! Ending a node without splitting it: by a choice among all points of the blocks that may
//! still matter (Baldacci, Christofides and Mingozzi 2008), or by a solve of the whole model.
//!
//! In a solution better than `z` no block costs more than its share in `L(u)` and
//! `z - L(u)`, since all others cost their share at least. If all points of the blocks up to
//! that are there, the best choice among them is the best solution, or there is none better
//! than `z`. Without a good point `z` is a guess, which holds as a bound if nothing is found.
//!
//! After `discopt/decomposition/dantzig_wolfe/enumeration.py` and `handover.py`.

use super::{Low, Node, Pricing, Run};
use discopt_core::bnb::spatial_build::BuildRefusal;
use discopt_core::bnb::spatial_solve::{SolveOptions, SolveStatus};
use discopt_core::clock::Instant;

/// The first guess of the gap, relative to the value, and how often it is doubled.
const GUESS: f64 = 0.005;
const GUESSES: i32 = 8;

impl Pricing<'_> {
    /// A bound of `node`, with `value = L(u)` there made of `lows`, and points.
    pub(super) fn end(
        &mut self,
        node: &Node,
        (value, lows): &(f64, Vec<Low>),
        cutoff: f64,
        run: &mut Run,
    ) -> Result<(f64, Vec<Vec<f64>>), BuildRefusal> {
        let mut out = (f64::NEG_INFINITY, Vec::new());
        for guess in 0..GUESSES {
            let z = cutoff.min(value + GUESS * f64::from(1 << guess) * value.abs().max(1.0));
            let Some(points) = self.listed(node, lows, z - value, run)? else {
                break;
            };
            let (bound, x) = self.choice(node, &points, run)?;
            if bound.is_nan() {
                break;
            }
            let found = x.is_some();
            out.0 = out.0.max(bound.min(z));
            out.1.extend(x);
            if z >= cutoff || found && bound < z || run.over().is_some() {
                break;
            }
        }
        Ok(out)
    }

    /// All points of each block that cost at most `room` more than the cheapest, or `None`.
    fn listed(
        &mut self,
        node: &Node,
        lows: &[Low],
        room: f64,
        run: &mut Run,
    ) -> Result<Option<Vec<super::Column>>, BuildRefusal> {
        let mut out = Vec::new();
        for low in lows {
            let k = low.blocks[0];
            let first = self.same[k];
            let read = |t: &super::Placed| t.1 == Some(k);
            let block = &self.split.blocks[k];
            let free =
                block.goal.is_empty() && !self.split.coupling.iter().any(|r| r.1.iter().any(read));
            if let (true, Some(x)) = (free, &low.x) {
                // One point is as good as another.
                out.push(self.column(k, x.clone()));
                continue;
            }
            let Some(part) = self.part(k, node, &node.u, false) else {
                return Ok(None);
            };
            let Some(q) = self.question((k, &part), node, &node.u) else {
                return Ok(None);
            };
            let left = self.how.options.enumerate.saturating_sub(out.len());
            let size = low.bound.abs() + room;
            let limit = low.bound + room + q.loss + 1e-9 * size.max(1.0);
            let pricer = self.pricers[first].as_mut();
            let Some(points) = pricer.and_then(|p| p.list(&q.problem(run), limit, left)) else {
                return Ok(None);
            };
            if points.len() > left {
                return Ok(None);
            }
            for x in points {
                match self.settled(x, (&q.plain, &part), run)? {
                    Ok(Some(x)) => out.push(self.column(k, x)),
                    Ok(None) => {}
                    Err(()) => return Ok(None),
                }
            }
        }
        Ok(Some(out))
    }

    /// Solve the whole model, from the point `start`: a bound and a point.
    pub(super) fn hand_over(
        &self,
        start: Option<Vec<f64>>,
        run: &mut Run,
    ) -> Result<(f64, Option<Vec<f64>>), BuildRefusal> {
        let left = run.opts.max_nodes - run.nodes.min(run.opts.max_nodes);
        let opts = SolveOptions {
            time_limit: (run.deadline).map(|d| d.saturating_duration_since(Instant::now())),
            max_nodes: left.min(self.how.options.hand_over),
            start,
            log: None,
            ..run.opts.clone()
        };
        let s = crate::solve(self.model, &opts)?;
        run.nodes += s.nodes;
        let bound = match (s.status, s.bound) {
            (SolveStatus::Infeasible, _) => f64::INFINITY,
            (_, Some(b)) => crate::benders::sign(self.model) * b,
            _ => f64::NEG_INFINITY,
        };
        Ok((bound, s.x))
    }
}
