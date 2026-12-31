//! Tighten the box of a spatial search before it starts (#2610).
//!
//! With a feasible value `U` in hand only the points with `f(x) <= U` matter, and that
//! set is often bounded where the feasible set is not. Every step here removes only points
//! that are infeasible or have `f(x) > U`. A search of what is left that proves the bound
//! `b` therefore proves `min(b, U)` on the box it began with, and that is what a tree
//! holding `U` as its incumbent reports.
//!
//! * Bound propagation with `f(x) <= U` as a row.
//! * An open side is cut at `C` when the part beyond `C` has nothing to offer: the
//!   separable minorant of the objective is above `U` there, propagation empties it, or
//!   the relaxation over it is infeasible or bounded above `U`
//!   (`discopt/_relax/sublevel_box.py`, `clamp_slabs.py`).
//! * Optimality-based bound tightening: the least and the greatest value of each variable
//!   of a nonlinear term over the relaxation with `f(x) <= U` as a row (Quesada &
//!   Grossmann 1993; Zamora & Grossmann 1999). A side is taken from the
//!   Neumaier-Shcherbina bound of the probe, never from its vertex.

use crate::bnb::obbt_sweep::certified_probe;
use crate::bnb::spatial_kernel::{
    assemble_node_lp_with_cuts, solve_spatial_node_tol, EnvTerm, FixedRow, SpatialKernelSpec,
};
use crate::bnb::spatial_propagate::propagate_spec_fixpoint;
use crate::clock::Instant;
use crate::lp::simplex::persistent::PersistentLp;
use crate::lp::simplex::{LpStatus, SimplexOptions};

/// The LP layer's infinity.
const LP_INF: f64 = 1e20;
/// Rounds of propagation per call.
const PROPAGATION_ROUNDS: usize = 20;
/// Where a side is tried to be cut with one relaxation LP each, relative to the closed end
/// or 0. Any place is valid; the values are `sublevel_box._SLAB_STEPS`.
const TAIL_STEPS: [f64; 2] = [1e3, 1e5];
/// Most open sides asked, and most such LPs.
const MAX_OPEN_SIDES: usize = 64;
const MAX_TAIL_LPS: usize = 48;
/// Sweeps over the variables. Another is worth it only when the last one took off this
/// share of the widths on average, and while each does they can gain speed: on `ex7_2_1` the
/// first four took 30, 31, 42 and 47%, and the model is proved without a branch after 14
/// (0.13 s). It took 4 at most before (performance-plan section 300). The time ends them.
const MAX_SWEEPS: usize = 50;
const WORTH: f64 = 0.1;

/// `DISCOPT_SPATIAL_ROOT_TIGHTEN`: run [`tighten_root`] before the search. Default ON
/// (performance-plan section 259); `0` opts out, for a comparison. Only the Rust solver
/// reads it: `Model.solve()` tightens the root itself.
pub(super) fn root_tighten_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_SPATIAL_ROOT_TIGHTEN") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" => true,
            "0" => false,
            other => panic!("DISCOPT_SPATIAL_ROOT_TIGHTEN={other:?} is not recognized (0|1)"),
        },
    })
}

/// A sweep ends after this many probes in a row that moved no bound by [`GAIN`] of its
/// width, or after this part of all: on a model where the relaxation holds nothing, more of
/// them find nothing. (The sides near a point come first, and those are the ones that gain
/// least.)
const IDLE_PROBES: usize = 12;
const IDLE_SHARE: usize = 4;
const GAIN: f64 = 0.01;

/// What [`tighten_root`] did.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tightening {
    /// Open sides that were closed.
    pub closed: usize,
    /// Bounds that moved by more than a thousandth of the width.
    pub moved: usize,
    /// Linear programs solved.
    pub lps: usize,
}

/// Variables of the model that a nonlinear term reads.
pub(super) fn nonlinear_columns(spec: &SpatialKernelSpec) -> Vec<usize> {
    let mut reads = vec![false; spec.n_cols];
    for t in &spec.terms {
        match *t {
            EnvTerm::Bilinear { i, j, .. } => (reads[i], reads[j]) = (true, true),
            EnvTerm::Monomial { i: j, .. }
            | EnvTerm::AffineSquare { j, .. }
            | EnvTerm::Sqrt { x: j, .. }
            | EnvTerm::AffinePow { x: j, .. }
            | EnvTerm::AffineAbs { x: j, .. } => reads[j] = true,
        }
    }
    let forms = (spec.blf_terms.iter().flat_map(|t| [&t.a_cols, &t.b_cols]))
        .chain(spec.uni_terms.iter().map(|t| &t.cols))
        .chain(
            spec.norm_terms
                .iter()
                .flat_map(|t| t.forms.iter().map(|f| &f.0)),
        );
    for cols in forms {
        cols.iter().for_each(|&j| reads[j] = true);
    }
    (0..spec.n_orig).filter(|&j| reads[j]).collect()
}

struct Work<'a> {
    spec: &'a SpatialKernelSpec,
    cutoff: Option<f64>,
    /// `f(x) <= cutoff`.
    cuts: Vec<FixedRow>,
    lp: SimplexOptions,
    deadline: Option<Instant>,
    /// The work it may take ([`crate::work::lu_tally`] from `tally`), the count that stands
    /// in for the time under `clock::determine`.
    work: Option<u64>,
    tally: u64,
    done: Tightening,
    tail_lps: usize,
    /// A probe's LP broke down, which ends the tightening. MINLPLib oil2 has one at its 240th
    /// (entries up to 6.5e15; two methods of HiGHS end at -1.18 and at -2.19): solved afresh it
    /// took all the time that was left, 5 s of a limit of 60, and with the box that later
    /// probes made the LPs of the first node took 6 s and not 1 (#3006). Of 37 breakdowns on 44
    /// other models 27 were repaired from the last basis and 6 ran out of time. The other 4
    /// were solved afresh, and moved no bound.
    broken: bool,
}

type Bounds = (Vec<f64>, Vec<f64>);

impl Work<'_> {
    fn late(&self) -> bool {
        let spent = || crate::work::lu_tally().wrapping_sub(self.tally);
        crate::clock::over(self.deadline) || self.work.is_some_and(|w| spent() >= w)
    }

    /// Propagate; `false` when nothing is left.
    fn propagate(&self, b: &mut Bounds) -> bool {
        propagate_spec_fixpoint(
            self.spec,
            &mut b.0,
            &mut b.1,
            self.cutoff,
            PROPAGATION_ROUNDS,
        ) && b.0.iter().zip(&b.1).all(|(l, u)| l <= u)
    }

    /// `b` with column `j` held to what lies beyond `step` on its open side.
    fn tail(b: &Bounds, j: usize, upper: bool, step: f64) -> (f64, Bounds) {
        let mut out = b.clone();
        let c = if upper {
            let from = if b.0[j] > -LP_INF { b.0[j] } else { 0.0 };
            out.0[j] = (from + step).max(step);
            out.0[j]
        } else {
            let from = if b.1[j] < LP_INF { b.1[j] } else { 0.0 };
            out.1[j] = (from - step).min(-step);
            out.1[j]
        };
        (c, out)
    }

    /// Where the open side of column `j` can be cut.
    fn cut(&mut self, b: &Bounds, j: usize, upper: bool) -> Option<f64> {
        if let (Some(floor), Some(cutoff)) = (&self.spec.obj_floor, self.cutoff) {
            let at = (0..=40)
                .map(|k| Self::tail(b, j, upper, 2f64.powi(k)))
                .find(|(_, t)| floor.bound(&t.0, &t.1) > cutoff);
            if let Some((c, _)) = at {
                return Some(c);
            }
        }
        for step in TAIL_STEPS {
            if self.tail_lps >= MAX_TAIL_LPS || self.late() {
                return None;
            }
            let (c, mut t) = Self::tail(b, j, upper, step);
            if !self.propagate(&mut t) {
                return Some(c);
            }
            let node = solve_spatial_node_tol(
                self.spec, &t.0, &t.1, false, &self.lp, None, &self.cuts, true, true,
            );
            self.tail_lps += 1;
            self.done.lps += node.n_lp_solves;
            let beaten = self.cutoff.is_some_and(|u| node.bound > u);
            if node.status == LpStatus::Infeasible || beaten {
                return Some(c);
            }
        }
        None
    }

    /// Cut the open sides of the model's variables, the ones in nonlinear terms first.
    fn close(&mut self, b: &mut Bounds, first: &[usize]) -> bool {
        let mut order = first.to_vec();
        order.extend((0..self.spec.n_orig).filter(|j| first.binary_search(j).is_err()));
        let sides = |b: &Bounds| {
            let mut s = Vec::new();
            for &j in &order {
                if b.0[j] <= -LP_INF {
                    s.push((j, false));
                }
                if b.1[j] >= LP_INF {
                    s.push((j, true));
                }
            }
            s
        };
        // One side closed can make another provable, so ask again while that happens.
        loop {
            let open = sides(b);
            if open.is_empty() || open.len() > MAX_OPEN_SIDES {
                return true;
            }
            let mut any = false;
            for (j, upper) in open {
                if self.late() {
                    return true;
                }
                let still = if upper {
                    b.1[j] >= LP_INF
                } else {
                    b.0[j] <= -LP_INF
                };
                if !still {
                    continue;
                }
                let Some(c) = self.cut(b, j, upper) else {
                    continue;
                };
                if upper {
                    b.1[j] = c;
                } else {
                    b.0[j] = c;
                }
                any = true;
                if !self.propagate(b) {
                    return false;
                }
            }
            if !any {
                return true;
            }
        }
    }

    /// One sweep of probes. `Some(share)` is the mean share of the widths it took off;
    /// `None` when nothing is left.
    ///
    /// The probes differ in their cost alone, so one factorization serves them all
    /// ([`PersistentLp`]), and the next is the open side nearest the last point (Gleixner et
    /// al. 2017), whose optimum is then a few pivots away.
    fn sweep(&mut self, b: &mut Bounds, columns: &[usize]) -> Option<f64> {
        let lp = assemble_node_lp_with_cuts(self.spec, &b.0, &b.1, &self.cuts);
        let mut kept = PersistentLp::new(lp.sp.clone(), lp.m, lp.n_total, &lp.b, &lp.l, &lp.u);
        let mut c = vec![0.0; lp.n_total];
        let first = kept.solve(&c, &self.lp);
        self.done.lps += 1;
        if first.status != LpStatus::Optimal {
            return Some(0.0);
        }
        let before = b.clone();
        let width = |j: usize| lp.u[j] - lp.l[j];
        // A bound inside (0, 1) does little for a binary that branching does not.
        let binary = |j: usize| self.spec.integrality[j] && width(j) <= 1.0;
        let thin = |j: usize| width(j) <= 1e-6 * lp.l[j].abs().max(lp.u[j].abs()).max(1.0);
        let mut sides: Vec<(usize, f64)> = (columns.iter())
            .filter(|&&j| !binary(j) && !thin(j))
            .flat_map(|&j| [(j, 1.0), (j, -1.0)])
            .collect();
        // How much of the width lies between a point and a side: a probe cannot pass it.
        let room = |x: &[f64], (j, sign): (usize, f64)| match sign > 0.0 {
            true => (x[j] - lp.l[j]) / width(j),
            false => (lp.u[j] - x[j]) / width(j),
        };
        let most_idle = IDLE_PROBES.max(sides.len() / IDLE_SHARE);
        let mut x = first.x;
        let mut idle = 0;
        loop {
            sides.retain(|&s| room(&x, s) > 1e-3);
            let nearest =
                (0..sides.len()).min_by(|&p, &q| room(&x, sides[p]).total_cmp(&room(&x, sides[q])));
            let go_on = idle < most_idle && !self.broken && !self.late();
            let Some(p) = nearest.filter(|_| go_on) else {
                break;
            };
            let (j, sign) = sides.swap_remove(p);
            c[j] = sign;
            let sol = match kept.basis() {
                Some(_) => kept.solve_from_kept(&c, &self.lp),
                None => Some(kept.solve(&c, &self.lp)),
            };
            let Some(sol) = sol else {
                (c[j], self.broken) = (0.0, true);
                self.done.lps += 1;
                continue;
            };
            let (safe, extra) = certified_probe(
                &sol, &lp.sp, &c, lp.m, lp.n_total, &lp.b, &lp.l, &lp.u, &self.lp,
            );
            c[j] = 0.0;
            self.done.lps += 1 + extra;
            let was = b.1[j] - b.0[j];
            match safe {
                Some(v) if sign > 0.0 => b.0[j] = b.0[j].max(v),
                Some(v) => b.1[j] = b.1[j].min(-v),
                None => {}
            }
            idle = if b.1[j] - b.0[j] < (1.0 - GAIN) * was {
                0
            } else {
                idle + 1
            };
            if b.0[j] > b.1[j] {
                // Rounding can cross the two by a hair; more would be a proof that
                // nothing is left, which the tree finds for itself.
                (b.0[j], b.1[j]) = (before.0[j], before.1[j]);
            }
            if sol.status == LpStatus::Optimal {
                x = sol.x;
            }
        }
        if !self.propagate(b) {
            return None;
        }
        let share = |j: usize| {
            let (old, new) = (before.1[j] - before.0[j], b.1[j] - b.0[j]);
            if old > 0.0 {
                1.0 - (new / old).clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        Some(columns.iter().map(|&j| share(j)).sum::<f64>() / columns.len().max(1) as f64)
    }
}

/// A box for the model's variables that holds every feasible point of `spec`'s box with a
/// value of at most `cutoff` (in the kernel's units; `None` for every feasible point), and
/// what it took. `None` when nothing was gained, or nothing is left: with a cutoff that a
/// real point attains, the tree then ends at its root.
pub fn tighten_root(
    spec: &SpatialKernelSpec,
    cutoff: Option<f64>,
    lp: &SimplexOptions,
    deadline: Option<Instant>,
) -> Option<(Vec<f64>, Vec<f64>, Tightening)> {
    tighten_root_within(spec, cutoff, lp, deadline, None)
}

/// [`tighten_root`] that also ends once it has done `work` units of the LU's work
/// ([`crate::work::lu_tally`]): under `clock::determine` that count stands in for the share
/// of the time, which a sweep of probes on a large model takes all of.
pub fn tighten_root_within(
    spec: &SpatialKernelSpec,
    cutoff: Option<f64>,
    lp: &SimplexOptions,
    deadline: Option<Instant>,
    work: Option<u64>,
) -> Option<(Vec<f64>, Vec<f64>, Tightening)> {
    let columns = nonlinear_columns(spec);
    let cost = || (0..spec.n_cols).filter(|&j| spec.c[j] != 0.0);
    let mut work = Work {
        spec,
        cutoff,
        cuts: (cutoff.filter(|_| cost().next().is_some()).iter())
            .map(|&rhs| FixedRow {
                cols: cost().collect(),
                coeffs: cost().map(|j| spec.c[j]).collect(),
                rhs,
            })
            .collect(),
        lp: SimplexOptions {
            deadline,
            ..lp.clone()
        },
        deadline,
        work,
        tally: crate::work::lu_tally(),
        done: Tightening::default(),
        tail_lps: 0,
        broken: false,
    };
    let start = (spec.global_lo.clone(), spec.global_hi.clone());
    let mut b = start.clone();
    if !work.propagate(&mut b) || !work.close(&mut b, &columns) {
        return None;
    }
    for _ in 0..MAX_SWEEPS {
        if work.broken || work.late() {
            break;
        }
        if work.sweep(&mut b, &columns)? < WORTH {
            break;
        }
        if !work.close(&mut b, &columns) {
            return None;
        }
    }
    for j in 0..spec.n_orig {
        let ends = [(start.0[j], b.0[j]), (start.1[j], b.1[j])];
        for (old, new) in ends {
            if old.abs() >= LP_INF {
                work.done.closed += usize::from(new.abs() < LP_INF);
            } else {
                let width = (start.1[j] - start.0[j]).min(LP_INF);
                work.done.moved += usize::from((new - old).abs() > 1e-3 * width);
            }
        }
    }
    let open = |v: f64| {
        if v.abs() >= LP_INF {
            v.signum() * f64::INFINITY
        } else {
            v
        }
    };
    let ends = |v: &[f64]| {
        v[..spec.n_orig]
            .iter()
            .map(|&v| open(v))
            .collect::<Vec<_>>()
    };
    (work.done.closed + work.done.moved > 0).then(|| (ends(&b.0), ends(&b.1), work.done))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::spatial_build::build_spatial_spec;
    use crate::expr::*;

    /// `x^4 - 3 x^2 + x y + y^2 + (z - x)^2`, and `x + y + z >= -1` as its row.
    fn model(open: bool) -> ModelRepr {
        let mut a = ExprArena::new();
        let v: Vec<ExprId> = (0..3)
            .map(|index| {
                a.add(ExprNode::Variable {
                    name: format!("x{index}"),
                    index,
                    size: 1,
                    shape: vec![],
                })
            })
            .collect();
        let mut op = |op, left, right| a.add(ExprNode::BinaryOp { op, left, right });
        let (xy, zx) = (op(BinOp::Mul, v[0], v[1]), op(BinOp::Sub, v[2], v[0]));
        let (x_y, m3) = (op(BinOp::Add, v[0], v[1]), a.add(ExprNode::Constant(-3.0)));
        let (two, four) = (
            a.add(ExprNode::Constant(2.0)),
            a.add(ExprNode::Constant(4.0)),
        );
        let mut op = |op, left, right| a.add(ExprNode::BinaryOp { op, left, right });
        let (x4, x2) = (op(BinOp::Pow, v[0], four), op(BinOp::Pow, v[0], two));
        let (y2, d2) = (op(BinOp::Pow, v[1], two), op(BinOp::Pow, zx, two));
        let x2 = op(BinOp::Mul, m3, x2);
        let mut objective = x4;
        for t in [x2, xy, y2, d2] {
            objective = op(BinOp::Add, objective, t);
        }
        let body = op(BinOp::Add, x_y, v[2]);
        let end = if open { f64::INFINITY } else { 10.0 };
        ModelRepr {
            arena: a,
            objective,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Ge,
                rhs: -1.0,
                name: None,
            }],
            variables: (0..3)
                .map(|i| VarInfo {
                    name: format!("x{i}"),
                    var_type: VarType::Continuous,
                    offset: i,
                    size: 1,
                    shape: vec![],
                    lb: vec![-end],
                    ub: vec![end],
                })
                .collect(),
            n_vars: 3,
        }
    }

    /// A probe that no solve from the last basis decides is the last one, and is not solved
    /// afresh (#3006).
    #[test]
    fn a_probe_that_breaks_down_ends_the_tightening_3006() {
        let (_, _, spec) = held_by_rows();
        let columns = nonlinear_columns(&spec);
        // One pivot is enough for the first LP and for no probe that moves.
        for (pivots, broken, lps) in [(1, true, 2), (100_000, false, 81)] {
            let mut work = Work {
                spec: &spec,
                cutoff: None,
                cuts: vec![],
                lp: SimplexOptions {
                    max_iter: pivots,
                    ..Default::default()
                },
                deadline: None,
                work: None,
                tally: 0,
                done: Tightening::default(),
                tail_lps: 0,
                broken: false,
            };
            let mut b = (spec.global_lo.clone(), spec.global_hi.clone());
            work.sweep(&mut b, &columns).expect("a box");
            assert_eq!((work.broken, work.done.lps), (broken, lps));
            assert!(broken || b.1 != spec.global_hi);
        }
    }

    /// Every feasible point at least as good as the cutoff stays in the box, and the box
    /// is much smaller than the one it began with.
    #[test]
    fn no_point_as_good_as_the_cutoff_is_lost() {
        let mut kept = 0;
        for (open, at) in [
            (true, [1.2, 0.0, 1.0]),
            (false, [1.2, -0.5, 1.2]),
            (true, [3.0; 3]),
        ] {
            let m = model(open);
            let ends = |f: fn(&VarInfo) -> f64| m.variables.iter().map(f).collect::<Vec<_>>();
            let b = build_spatial_spec(&m, &ends(|v| v.lb[0]), &ends(|v| v.ub[0]), None).unwrap();
            let cutoff = m.evaluate_objective(&at);
            let lp = SimplexOptions::default();
            let (lo, hi, did) =
                tighten_root(&b.spec, Some(cutoff - b.offset), &lp, None).expect("a gain");
            assert!(did.lps > 0);
            assert_eq!(did.closed, if open { 6 } else { 0 }, "{lo:?} {hi:?}");
            let width = |j: usize| hi[j] - lo[j];
            assert!(if open {
                (0..3).all(|j| width(j) < 60.0)
            } else {
                width(0) < 16.0
            });
            // A grid of steps of 0.1 over [-6, 6]^3.
            for k in 0..121 * 121 * 121 {
                let x = [k % 121, k / 121 % 121, k / 14641].map(|i| 0.1 * f64::from(i) - 6.0);
                if x[0] + x[1] + x[2] >= -1.0 && m.evaluate_objective(&x) <= cutoff {
                    assert!((0..3).all(|j| lo[j] <= x[j] && x[j] <= hi[j]), "{x:?}");
                    kept += 1;
                }
            }
        }
        assert!(kept > 1000, "{kept}");
    }

    /// `2 x - x^2 + 4 y - y^2` over the triangle `x, y >= 0`, `x - 4 y >= -8`, `3 x - y <= 9`
    /// (#2925). A poor point bounds nothing, the rows bound both variables, and the
    /// probes that find so end on a basis whose dual proves nothing for the rounding in it.
    #[test]
    fn rows_that_bound_an_open_variable_close_it_without_help_of_the_cutoff() {
        let mut a = ExprArena::new();
        let [x, y] = [0, 1].map(|index| {
            a.add(ExprNode::Variable {
                name: format!("x{index}"),
                index,
                size: 1,
                shape: vec![],
            })
        });
        let [one, two, three, four] = [1.0, 2.0, 3.0, 4.0].map(|v| a.add(ExprNode::Constant(v)));
        let mut op = |op, left, right| a.add(ExprNode::BinaryOp { op, left, right });
        let (x2, y2) = (op(BinOp::Pow, x, two), op(BinOp::Pow, y, two));
        let (tx, fy) = (op(BinOp::Mul, two, x), op(BinOp::Mul, four, y));
        let (a1, a2) = (op(BinOp::Sub, tx, x2), op(BinOp::Sub, fy, y2));
        let objective = op(BinOp::Add, a1, a2);
        let left = op(BinOp::Sub, x, fy);
        let (x3, y1) = (op(BinOp::Mul, three, x), op(BinOp::Mul, one, y));
        let right = op(BinOp::Sub, x3, y1);
        let row = |body, sense, rhs| ConstraintRepr {
            body,
            sense,
            rhs,
            name: None,
        };
        let m = ModelRepr {
            arena: a,
            objective,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                row(left, ConstraintSense::Ge, -8.0),
                row(right, ConstraintSense::Le, 9.0),
            ],
            variables: (0..2)
                .map(|i| VarInfo {
                    name: format!("x{i}"),
                    var_type: VarType::Continuous,
                    offset: i,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![f64::INFINITY],
                })
                .collect(),
            n_vars: 2,
        };
        let b = build_spatial_spec(&m, &[0.0; 2], &[f64::INFINITY; 2], None).unwrap();
        for cutoff in [None, Some(5e-9), Some(0.0)] {
            let lp = SimplexOptions::default();
            let (lo, hi, did) = tighten_root(&b.spec, cutoff, &lp, None).expect("a gain");
            assert_eq!(did.closed, 2);
            assert!(hi[0] < 4.001 && hi[1] < 3.001, "{hi:?}");
            // The corner (4, 3) is the optimum.
            assert!(lo[0] <= 4.0 && 4.0 <= hi[0] && lo[1] <= 3.0 && 3.0 <= hi[1]);
        }
    }

    /// Without a point there is no cutoff, and nothing proves an end of a free variable.
    #[test]
    fn without_a_point_an_open_side_stays_open() {
        let m = model(true);
        let open = [f64::INFINITY; 3];
        let b = build_spatial_spec(&m, &open.map(|v| -v), &open, None).unwrap();
        let lp = SimplexOptions::default();
        let got = tighten_root(&b.spec, None, &lp, None);
        assert!(got.is_none_or(|(_, hi, _)| hi[0].is_infinite()));
    }

    /// Twenty squared variables that nothing holds come first, then sixty that the rows
    /// `y + t <= 1`, `y <= t` hold to a half, which propagation does not see. The sweep once
    /// ended after a dozen probes without a gain and left all sixty (#2953).
    #[test]
    fn a_sweep_goes_on_past_the_columns_that_nothing_holds_2953() {
        let (free, n, spec) = held_by_rows();
        let (lo, hi, did) =
            tighten_root(&spec, None, &SimplexOptions::default(), None).expect("a gain");
        assert!(did.lps > free, "{did:?}");
        for j in 0..n {
            let most = if j < free { 1.0 } else { 0.5 };
            assert!(
                lo[j] == 0.0 && (hi[j] - most).abs() < 1e-6,
                "{j}: {}",
                hi[j]
            );
        }
        // Valid: 0.5 itself is a point of each.
        assert!((free..n).all(|j| hi[j] >= 0.5), "{hi:?}");
    }

    /// A cap on the work ends the sweeps as the time does (#2972): with none left no probe
    /// is solved, and with more than they take the bounds are those without one.
    #[test]
    fn a_cap_on_the_work_ends_the_sweeps() {
        let (_, _, spec) = held_by_rows();
        let lp = SimplexOptions::default();
        let (lo, hi, did) = tighten_root(&spec, None, &lp, None).expect("a gain");
        let none = tighten_root_within(&spec, None, &lp, None, Some(0));
        assert!(none.is_none_or(|(_, _, d)| d.lps < did.lps), "{did:?}");
        let (l, h, d) =
            tighten_root_within(&spec, None, &lp, None, Some(u64::MAX)).expect("a gain");
        assert_eq!((l, h, d.lps), (lo, hi, did.lps));
    }

    /// The model of the tests above: `free` squared variables that nothing holds, then
    /// sixty that the rows hold to a half; and how many in all.
    fn held_by_rows() -> (usize, usize, SpatialKernelSpec) {
        let (free, held) = (20, 60);
        let n = free + held;
        let (t, w) = (n, n + 1);
        let row = |cols: Vec<usize>, coeffs: Vec<f64>, rhs| FixedRow { cols, coeffs, rhs };
        let n_cols = w + n;
        let spec = SpatialKernelSpec {
            complements: vec![],
            zeros: vec![],
            n_cols,
            n_orig: w,
            c: (0..n_cols).map(|j| f64::from(u8::from(j >= w))).collect(),
            integrality: vec![false; n_cols],
            global_lo: vec![0.0; n_cols],
            global_hi: vec![1.0; n_cols],
            fixed_rows: (free..n)
                .flat_map(|j| {
                    [
                        row(vec![j, t], vec![1.0, 1.0], 1.0),
                        row(vec![j, t], vec![1.0, -1.0], 0.0),
                    ]
                })
                .collect(),
            terms: (0..n)
                .map(|i| EnvTerm::Monomial {
                    i,
                    s: w + i,
                    p: 2,
                    hold_big: false,
                })
                .collect(),
            norm_terms: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        (free, n, spec)
    }
}
