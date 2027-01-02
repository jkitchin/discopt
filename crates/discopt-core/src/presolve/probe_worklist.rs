//! Worklist propagation for root probing (#2507, `DISCOPT_PROBE_WORKLIST`).
//!
//! The historical probe ([`super::probing`]) fixes one binary and runs up to five
//! whole-model FBBT sweeps from the probing box, twice per binary. On a model
//! with `m` rows and `b` binaries that is up to `10 * b * m` row visits, almost
//! all of them on rows the fixed binary cannot reach: measured on the 860
//! MINLPLib instances whose presolve finishes, probing was 88% of presolve and
//! 545 instances got no tightening from it at all.
//!
//! This module does the same propagation from a *fixed point* instead:
//!
//! 1. Once per probing pass, propagate the probing box over a FIFO worklist of
//!    every row until no bound moves by more than the tolerance (or the visit cap
//!    is hit). Call the result `B*`. Every tightening is an ordinary FBBT
//!    tightening of the probing box, so `B*` contains every feasible point of it.
//! 2. Per probe, copy `B*`, fix the binary, and queue only the rows that mention
//!    it. A row is re-queued only when one of its variables moves. Rows the
//!    fixing never reaches are not visited.
//!
//! This is not bound-neutral: the sweep probe stops after five sweeps while this
//! one runs to the worklist fixed point, and the two visit rows in a different
//! order. The fixed point of monotone interval contractors is contained in any
//! finite number of sweeps' result, so in exact arithmetic it can only be at least
//! as tight; the visit cap and the tolerance make that a hypothesis to measure,
//! not a guarantee. Hence the flag and its §5 panel, which it passed (default ON;
//! `DISCOPT_PROBE_WORKLIST=0` opts out).
//!
//! Per-row work matches [`super::fbbt::fbbt_from_until`]: forward, feasibility
//! check (against [`FEAS_TOL`]), backward, then, when the sign-domain flag is on,
//! the #1979 function-domain imposition for rows (and the objective) that hold a
//! function with a domain; integer and binary bounds are snapped to integrality
//! after each change.

use crate::clock::Instant;
use std::collections::VecDeque;

use super::fbbt::{
    any_formally_inverted, backward_propagate_counted, drop_unconfirmed_integer_cuts,
    fbbt_sign_domain_enabled, forward_propagate_counted, has_function_domain,
    impose_function_domains_counted, reduce_count_table, row_missed, row_output_bound, rows_refute,
    snap_integral_interval, FwdScratch, Growth, Interval, FEAS_TOL,
};
use super::fbbt_fp::collect_variable_indices;
use crate::expr::{ExprId, ModelRepr, VarType};

/// How often (in row visits) the propagation polls its deadline.
const DEADLINE_POLL_STRIDE: usize = 64;

/// Whether root probing uses worklist propagation (`DISCOPT_PROBE_WORKLIST`).
/// Default ON since its §5 panel (#2507, recorded in
/// `docs/dev/flag-retirement-audit.md`); `0`/`false`/`off`/`no` restores the
/// historical five-sweep probe, which stays intact as the opt-out.
pub fn probe_worklist_enabled() -> bool {
    match std::env::var("DISCOPT_PROBE_WORKLIST") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
    }
}

/// How a propagation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropEnd {
    /// The queue drained.
    FixedPoint,
    /// The visit cap was reached first. The bounds are still valid.
    Capped,
    /// The deadline passed first. The bounds are still valid.
    Deadline,
    /// A row or a variable became empty beyond [`FEAS_TOL`]; every bound has been
    /// set to the empty interval.
    Infeasible,
}

/// Structure shared by every propagation of one probing pass.
pub struct WorklistCtx<'m> {
    model: &'m ModelRepr,
    /// Row index -> distinct variable blocks it mentions. Row `m` (when present)
    /// is the objective's function-domain pseudo-row.
    row_vars: Vec<Vec<usize>>,
    /// Variable block -> rows that mention it.
    watchers: Vec<Vec<usize>>,
    /// Whether a row holds a function with a domain (and the flag is on).
    row_domain: Vec<bool>,
    counts: Vec<Option<usize>>,
    scratch: FwdScratch,
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
    snapshot: Vec<(usize, Interval)>,
    /// The cuts of the current propagation.
    growth: Growth,
    /// Whether an exact row missed in all of a box of the current propagation ([`row_missed`]).
    missed: bool,
    /// How far each row is widened for backward propagation (#2538); `0.0` is
    /// the exact row. See [`super::fbbt::row_output_bound`] and
    /// [`Self::propagate_from_var_confirmed`].
    relax: f64,
    /// Row visits per propagation before it stops (`Capped`).
    pub max_visits: usize,
    /// A bound change larger than this re-queues the variable's rows.
    pub tol: f64,
    /// Total row visits over the context's lifetime (diagnostics).
    pub visits: u64,
}

impl<'m> WorklistCtx<'m> {
    /// Build the row/variable incidence once. `max_visits` caps each propagation.
    pub fn new(model: &'m ModelRepr, max_visits: usize, tol: f64) -> Self {
        let n_vars = model.variables.len();
        let sign_on = fbbt_sign_domain_enabled();
        let mut row_vars = Vec::with_capacity(model.constraints.len() + 1);
        let mut row_domain = Vec::with_capacity(model.constraints.len() + 1);
        let mut roots: Vec<ExprId> = model.constraints.iter().map(|c| c.body).collect();
        let obj_domain = sign_on && has_function_domain(&model.arena, model.objective);
        if obj_domain {
            roots.push(model.objective);
        }
        let mut watchers: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
        for (r, &root) in roots.iter().enumerate() {
            let mut vs = Vec::new();
            collect_variable_indices(&model.arena, root, &mut vs);
            vs.sort_unstable();
            vs.dedup();
            vs.retain(|&v| v < n_vars);
            for &v in &vs {
                watchers[v].push(r);
            }
            row_vars.push(vs);
            row_domain.push(sign_on && has_function_domain(&model.arena, root));
        }
        let n_rows = roots.len();
        Self {
            model,
            row_vars,
            watchers,
            row_domain,
            counts: reduce_count_table(&model.arena),
            scratch: FwdScratch::new(),
            queue: VecDeque::with_capacity(n_rows),
            in_queue: vec![false; n_rows],
            snapshot: Vec::new(),
            growth: Growth::default(),
            missed: false,
            relax: 0.0,
            max_visits,
            tol,
            visits: 0,
        }
    }

    /// Number of worklist rows (constraints, plus the objective pseudo-row when
    /// the objective holds a function with a domain).
    pub fn n_rows(&self) -> usize {
        self.row_vars.len()
    }

    /// Propagate `bounds` in place starting from every row.
    pub fn propagate_all(&mut self, bounds: &mut [Interval], deadline: Option<Instant>) -> PropEnd {
        self.clear_queue();
        for r in 0..self.n_rows() {
            self.push(r);
        }
        self.run(bounds, deadline)
    }

    /// Propagate `bounds` in place starting from the rows that mention `var`.
    pub fn propagate_from_var(
        &mut self,
        bounds: &mut [Interval],
        var: usize,
        deadline: Option<Instant>,
    ) -> PropEnd {
        self.clear_queue();
        if let Some(rows) = self.watchers.get(var) {
            for k in 0..rows.len() {
                let r = self.watchers[var][k];
                self.push(r);
            }
        }
        self.run(bounds, deadline)
    }

    /// [`Self::propagate_all`], with an `Infeasible` verdict (or a capped box
    /// the rows refute, see `suspect`) confirmed against the tolerance-relaxed
    /// rows (#2538).
    ///
    /// `bounds` must hold the box the propagation starts from. When the exact
    /// rows empty it, it is propagated again from `start` with every row widened
    /// by [`FEAS_TOL`]; the verdict stands only if that also ends `Infeasible`.
    /// Otherwise `bounds` holds the relaxed result, a valid enclosure of every
    /// tolerance-feasible point of `start`. Why: the emptiness test allows
    /// `FEAS_TOL` but backward propagation against the exact rhs does not, and
    /// across rows that cut compounds until a model whose only feasible points
    /// are within tolerance is declared empty (see
    /// `fbbt::fbbt_sweeps_confirmed`).
    pub fn propagate_all_confirmed(
        &mut self,
        start: &[Interval],
        bounds: &mut [Interval],
        deadline: Option<Instant>,
    ) -> PropEnd {
        bounds.copy_from_slice(start);
        let end = self.propagate_all(bounds, deadline);
        if !self.suspect(end, start, bounds) {
            return end;
        }
        bounds.copy_from_slice(start);
        self.relax = FEAS_TOL;
        let end = self.propagate_all(bounds, deadline);
        self.relax = 0.0;
        end
    }

    /// [`Self::propagate_from_var`], with an `Infeasible` verdict confirmed as in
    /// [`Self::propagate_all_confirmed`]: on a refutation, `bounds` is reset to
    /// `start` and propagated again from `var`'s rows against the
    /// tolerance-relaxed rows.
    pub fn propagate_from_var_confirmed(
        &mut self,
        start: &[Interval],
        bounds: &mut [Interval],
        var: usize,
        deadline: Option<Instant>,
    ) -> PropEnd {
        bounds.copy_from_slice(start);
        let end = self.propagate_from_var(bounds, var, deadline);
        if !self.suspect(end, start, bounds) {
            return end;
        }
        bounds.copy_from_slice(start);
        self.relax = FEAS_TOL;
        let end = self.propagate_from_var(bounds, var, deadline);
        self.relax = 0.0;
        end
    }

    /// Whether a strict propagation's result needs the relaxed re-run (#2538):
    /// a refutation, a box with a formally inverted interval (see
    /// [`any_formally_inverted`]) or with a bound that grew out of a cut within the
    /// tolerance ([`Growth`]), one where a row misses by less than it everywhere
    /// ([`row_missed`]), or a capped run whose box the rows refute
    /// (its last cuts were never checked, see
    /// [`rows_refute`]). A drained queue is otherwise consistent: every row on
    /// a moved variable, this one included, was re-checked after the move. Past the deadline
    /// there is no time for one: a box that grew so goes back to `start`.
    fn suspect(&self, end: PropEnd, start: &[Interval], bounds: &mut [Interval]) -> bool {
        let grown = end != PropEnd::Infeasible && (self.missed || self.growth.any(bounds));
        match end {
            PropEnd::Infeasible => true,
            PropEnd::Capped => {
                grown
                    || any_formally_inverted(bounds)
                    || rows_refute(self.model, bounds, &self.counts)
            }
            PropEnd::FixedPoint => grown || any_formally_inverted(bounds),
            PropEnd::Deadline => {
                if grown {
                    bounds.copy_from_slice(start);
                }
                false
            }
        }
    }

    fn clear_queue(&mut self) {
        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
        }
    }

    fn push(&mut self, r: usize) {
        if !self.in_queue[r] {
            self.in_queue[r] = true;
            self.queue.push_back(r);
        }
    }

    fn run(&mut self, bounds: &mut [Interval], deadline: Option<Instant>) -> PropEnd {
        let model = self.model;
        (self.growth, self.missed) = (Growth::default(), false);
        let n_constr = model.constraints.len();
        let mut visits = 0usize;
        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
            if visits >= self.max_visits {
                self.clear_queue();
                return PropEnd::Capped;
            }
            if visits.is_multiple_of(DEADLINE_POLL_STRIDE) && crate::clock::over(deadline) {
                self.clear_queue();
                return PropEnd::Deadline;
            }
            visits += 1;
            self.visits += 1;

            self.snapshot.clear();
            for &v in &self.row_vars[r] {
                self.snapshot.push((v, bounds[v]));
            }

            if r < n_constr {
                let c = &model.constraints[r];
                let nb = forward_propagate_counted(
                    &model.arena,
                    c.body,
                    bounds,
                    &mut self.scratch,
                    &self.counts,
                );
                let out = row_output_bound(c.sense, c.rhs, 0.0);
                let body = nb[c.body.0];
                if body.intersect(&out).is_empty_beyond(FEAS_TOL) {
                    return self.fail(bounds);
                }
                self.missed |= self.relax == 0.0 && row_missed(&body, &out);
                // #2538: backward against the row widened by `relax` (exact at 0).
                let target = if self.relax == 0.0 {
                    out
                } else {
                    row_output_bound(c.sense, c.rhs, self.relax)
                };
                backward_propagate_counted(&model.arena, c.body, target, nb, bounds, &self.counts);
                if self.relax == 0.0 {
                    drop_unconfirmed_integer_cuts(
                        model,
                        c,
                        &self.snapshot,
                        bounds,
                        &mut self.scratch,
                        &self.counts,
                    );
                }
                if self.row_domain[r] {
                    let nb = forward_propagate_counted(
                        &model.arena,
                        c.body,
                        bounds,
                        &mut self.scratch,
                        &self.counts,
                    );
                    impose_function_domains_counted(&model.arena, c.body, nb, bounds, &self.counts);
                }
            } else {
                // Objective pseudo-row: function domains only.
                let root = model.objective;
                let nb = forward_propagate_counted(
                    &model.arena,
                    root,
                    bounds,
                    &mut self.scratch,
                    &self.counts,
                );
                impose_function_domains_counted(&model.arena, root, nb, bounds, &self.counts);
            }

            for k in 0..self.snapshot.len() {
                let (v, prev) = self.snapshot[k];
                if model.variables[v].var_type != VarType::Continuous {
                    bounds[v] = snap_integral_interval(bounds[v]);
                }
                let cur = bounds[v];
                if cur.is_empty_beyond(FEAS_TOL) {
                    return self.fail(bounds);
                }
                // Every row on `v` is re-queued, this one included: one backward
                // walk is not idempotent (it tightens each operand from the forward
                // pass it started with, so a second walk over the tightened box can
                // tighten again). Skipping the row itself left ex1263's x12..x15 at
                // 4.066 where the sweep probe, which revisits every row, reached 4.
                self.growth.see(v, &prev, &cur);
                if moved(prev.lo, cur.lo, self.tol) || moved(prev.hi, cur.hi, self.tol) {
                    for j in 0..self.watchers[v].len() {
                        let rr = self.watchers[v][j];
                        self.push(rr);
                    }
                }
            }
        }
        PropEnd::FixedPoint
    }

    fn fail(&mut self, bounds: &mut [Interval]) -> PropEnd {
        self.clear_queue();
        for b in bounds.iter_mut() {
            *b = Interval::empty();
        }
        PropEnd::Infeasible
    }
}

/// Whether an endpoint moved by more than `tol` (an infinite endpoint becoming
/// finite counts as a move; two equal infinities do not).
fn moved(prev: f64, cur: f64, tol: f64) -> bool {
    if prev == cur {
        return false;
    }
    let d = (cur - prev).abs();
    d.is_nan() || d > tol
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{
        BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprNode, ModelRepr, ObjectiveSense,
        VarInfo,
    };

    #[test]
    fn moved_handles_infinities() {
        assert!(!moved(f64::INFINITY, f64::INFINITY, 1e-8));
        assert!(moved(f64::INFINITY, 5.0, 1e-8));
        assert!(!moved(1.0, 1.0 + 1e-10, 1e-8));
        assert!(moved(1.0, 1.0 + 1e-6, 1e-8));
    }

    /// `x - y >= 0`, `z - x >= 0`, `w <= 0.5`: fixing `y = 1` reaches `z` only
    /// through `x`, so the worklist must re-queue the second row; the row on the
    /// unrelated `w` is never visited.
    #[test]
    fn propagation_follows_the_chain_and_skips_unrelated_rows() {
        let mut arena = ExprArena::new();
        let mut variables = Vec::new();
        let mut var = |arena: &mut ExprArena, name: &str, ty: VarType| {
            let idx = variables.len();
            variables.push(VarInfo {
                name: name.into(),
                var_type: ty,
                offset: idx,
                size: 1,
                shape: vec![],
                lb: vec![0.0],
                ub: vec![1.0],
            });
            arena.add(ExprNode::Variable {
                name: name.into(),
                index: idx,
                size: 1,
                shape: vec![],
            })
        };
        let y = var(&mut arena, "y", VarType::Binary);
        let x = var(&mut arena, "x", VarType::Continuous);
        let z = var(&mut arena, "z", VarType::Continuous);
        let w = var(&mut arena, "w", VarType::Continuous);
        let xy = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: x,
            right: y,
        });
        let zx = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: z,
            right: x,
        });
        let row = |body, sense, rhs| ConstraintRepr {
            body,
            sense,
            rhs,
            name: None,
        };
        let n_vars = variables.len();
        let m = ModelRepr {
            arena,
            objective: w,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                row(xy, ConstraintSense::Ge, 0.0),
                row(zx, ConstraintSense::Ge, 0.0),
                row(w, ConstraintSense::Le, 0.5),
            ],
            variables,
            n_vars,
        };

        let mut ctx = WorklistCtx::new(&m, 1000, 1e-8);
        let mut b = vec![Interval::new(0.0, 1.0); 4];
        assert_eq!(ctx.propagate_all(&mut b, None), PropEnd::FixedPoint);
        assert_eq!(b[3].hi, 0.5);
        let visits_base = ctx.visits;

        b[0] = Interval::point(1.0);
        assert_eq!(ctx.propagate_from_var(&mut b, 0, None), PropEnd::FixedPoint);
        assert_eq!(b[1].lo, 1.0);
        assert_eq!(b[2].lo, 1.0);
        // Row 0 (via y), row 1 (via x), each once more for its own change;
        // row 2 on w never runs.
        assert_eq!(ctx.visits - visits_base, 4);
    }

    /// The cap stops a propagation and reports it.
    #[test]
    fn cap_is_reported() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let m = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                ConstraintRepr {
                    body: x,
                    sense: ConstraintSense::Le,
                    rhs: 0.5,
                    name: None,
                },
                ConstraintRepr {
                    body: x,
                    sense: ConstraintSense::Ge,
                    rhs: 0.25,
                    name: None,
                },
            ],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![0.0],
                ub: vec![1.0],
            }],
            n_vars: 1,
        };
        let mut ctx = WorklistCtx::new(&m, 1, 1e-8);
        let mut b = vec![Interval::new(0.0, 1.0)];
        assert_eq!(ctx.propagate_all(&mut b, None), PropEnd::Capped);
        assert_eq!(b[0].hi, 0.5);
    }
}
