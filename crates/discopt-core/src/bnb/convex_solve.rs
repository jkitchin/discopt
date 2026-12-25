//! Solve a convex MINLP with a MILP and tangent cuts (#2610).
//!
//! The method is single-tree LP/NLP branch and bound (Quesada & Grossmann 1992), the
//! `lp_nlp_bb` route of `Model.solve()`. A model [`ConvexModel`] proves convex becomes a
//! MILP over its linear rows and tangents of its nonlinear terms. Where the MILP finds an
//! integer point that the model rejects, the point is cut off, and the NLP with those
//! integers fixed gives a feasible point and the tangents that settle the assignment.
//! Fractional nodes are cut too.
//!
//! Every tangent holds on the whole box, so the MILP's bound is a bound for the model
//! whatever the NLP solver returns, and every point is judged by [`PointCheck`].

use crate::bnb::convex_model::{ConvexModel, Scratch, Tangent};
use crate::bnb::hull_cuts::{HullRow, Hulls};
use crate::bnb::milp_driver::{
    solve_milp_node_hooked, MilpDebugControl, MilpDebugHook, MilpDebugState, MilpLazyHook,
    MilpLazyVerdict, MilpNodeHook, MilpNodeVerdict, MilpOptions, MilpStatus,
};
use crate::bnb::point_check::PointCheck;
use crate::bnb::spatial_build::{BuildRefusal, RefusalKind};
use crate::bnb::spatial_solve::{
    box_centre, check_nesting, root_box, LocalSearch, LocalSolver, Monitor, Points, Solution,
    SolveMethod, SolveOptions, SolveStatus,
};
use crate::expr::ModelRepr;
use crate::lp::gomory::GomoryCut;
use crate::lp::simplex::sparse::SparseCols;
use crate::lp::simplex::SimplexOptions;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// "No bound" in the LP layer.
const INF: f64 = 1e20;
/// Tangent rounds on the LP relaxation before the tree, and their share of the time.
const ROOT_ROUNDS: usize = 50;
const ROOT_SHARE: f64 = 0.1;
/// Rows of the hulls end after this many rounds of them that raised the relaxation's value
/// by less than this (relative): the model implies them already (§240).
const HULL_IDLE: usize = 2;
const HULL_GAIN: f64 = 1e-3;
/// Tangent rounds per fractional node, and their cap for the whole tree (#1141).
const NODE_ROUNDS: usize = 2;
const NODE_CUTS: usize = 500;
const NODE_CUTS_PER_ATOM: usize = 8;
/// A term may exceed its column by this much (relative) at an integer point before it is
/// cut, and at a fractional one.
const VIOLATION: f64 = 1e-7;
const NODE_VIOLATION: f64 = 1e-4;
/// Wall-clock cap of one NLP.
const NLP_MAX: Duration = Duration::from_secs(10);
/// Where a term has no finite slope, the tangent is taken this far towards a point
/// where it has one.
const INWARD: [f64; 5] = [1e-6, 1e-4, 1e-2, 0.1, 0.5];

/// Whether [`solve_convex`] takes `model`.
pub fn is_convex(model: &ModelRepr, deadline: Option<Instant>) -> bool {
    check_nesting(model).is_ok()
        && root_box(model, deadline).is_some_and(|(lo, hi)| {
            matches!(ConvexModel::prove(model, &lo, &hi, deadline), Ok(Some(_)))
        })
}

/// Solve `model` if it is proven convex; `Ok(None)` if it is not, or if it is linear.
///
/// The statuses mean what they mean for [`crate::bnb::spatial_solve::solve_spatial_with`];
/// `Unresolved` leaves the model to another method, with a valid bound.
pub fn solve_convex<'a>(
    model: &'a ModelRepr,
    opts: &SolveOptions,
    local: Option<&'a mut (dyn LocalSolver + Send + 'a)>,
) -> Result<Option<Solution>, BuildRefusal> {
    let deadline = opts.time_limit.map(|t| Instant::now() + t);
    check_nesting(model)?;
    let Some((lo, hi)) = root_box(model, deadline) else {
        return Ok(None); // the caller's own method proves it infeasible
    };
    let Some(convex) = ConvexModel::prove(model, &lo, &hi, deadline)? else {
        return Ok(None);
    };
    let refusal = |kind, detail| BuildRefusal { kind, detail };
    let mut check =
        PointCheck::new(model).map_err(|detail| refusal(RefusalKind::Function, detail))?;
    let mut start = opts.start.as_deref();
    if start.is_some_and(|s| s.len() != model.n_vars) {
        let detail = "the start has not one value per variable".into();
        return Err(refusal(RefusalKind::BadBox, detail));
    }
    let given = start.and_then(|s| check.check(s).ok());
    if given.is_some() {
        start = None;
    }
    let mut points = Points {
        check,
        count: usize::from(given.is_some()),
        best: given,
        sign: convex.sign,
        offset: 0.0,
    };
    let mut local = local;
    let (mut calls, mut improvements) = (0, 0);
    let mut centre = None;
    if let Some(solver) = local.as_deref_mut() {
        let mut search = LocalSearch::new(model, solver, (lo.clone(), hi.clone()), deadline);
        search.open(start, &mut points);
        (calls, improvements) = (search.calls, search.improvements);
        centre = search.relaxed;
    }
    let centre = centre.or_else(|| points.best.as_ref().map(|b| b.x.clone()));
    let master = Master {
        convex: &convex,
        close: (opts.abs_gap, opts.rel_gap),
        deadline,
        monitor: Mutex::new(Monitor::new(opts)),
        interrupted: AtomicBool::new(false),
        root_rounds: AtomicUsize::new(0),
        hulls: Hulls::find(&convex.rows, &convex.lo, &convex.hi, &convex.integer),
        state: Mutex::new(State {
            points,
            local,
            work: Scratch::default(),
            offer: None,
            solved: HashSet::new(),
            interior: centre.unwrap_or_else(|| box_centre(&lo, &hi)),
            cuts: Vec::new(),
            hull_rows: Vec::new(),
            hull_last: None,
            hull_idle: 0,
            hull_raised: false,
            known: HashMap::new(),
            calls,
            improvements,
            rejected: 0,
        }),
    };
    Ok(Some(master.run(opts)))
}

/// A cut's atom, columns and rounded slopes.
type CutKey = (usize, Vec<(usize, i64)>);

struct State<'a> {
    /// Judges every point on the model and keeps the best, in the MILP's units.
    points: Points<'a>,
    local: Option<&'a mut (dyn LocalSolver + Send + 'a)>,
    work: Scratch,
    /// The best point over the MILP's columns, once.
    offer: Option<Vec<f64>>,
    /// Assignments whose NLP was solved.
    solved: HashSet<Vec<i64>>,
    /// A point where the terms are smooth, for [`INWARD`].
    interior: Vec<f64>,
    /// Every cut found, by atom; and what identifies it.
    cuts: Vec<(usize, Tangent)>,
    /// Rows of the hulls of the "pick one" blocks.
    hull_rows: Vec<HullRow>,
    /// The relaxation's value before the last round of them, and how many rounds in a row
    /// did not raise it; whether any did.
    hull_last: Option<f64>,
    hull_idle: usize,
    hull_raised: bool,
    known: HashMap<CutKey, Vec<f64>>,
    calls: usize,
    improvements: usize,
    rejected: usize,
}

struct Master<'c, 'a> {
    convex: &'c ConvexModel,
    close: (f64, f64),
    deadline: Option<Instant>,
    monitor: Mutex<Monitor>,
    interrupted: AtomicBool,
    /// Rounds left in the LP relaxation; 0 in the tree.
    root_rounds: AtomicUsize,
    hulls: Hulls,
    state: Mutex<State<'a>>,
}

impl State<'_> {
    /// Keep a tangent for the next tree unless an equal one is there.
    fn keep(&mut self, k: usize, cut: &Tangent) -> bool {
        let size = cut.slopes.iter().fold(1e-3, |m: f64, s| m.max(s.1.abs()));
        let near = |v: f64| (v / size * 1e7).round() as i64;
        let key = (k, cut.slopes.iter().map(|&(j, c)| (j, near(c))).collect());
        let seen = self.known.entry(key).or_default();
        let tol = 1e-8 * cut.constant.abs().max(1.0);
        if seen.iter().any(|&c| (c - cut.constant).abs() <= tol) {
            return false;
        }
        seen.push(cut.constant);
        self.cuts.push((k, cut.clone()));
        true
    }
}

impl<'a> Master<'_, 'a> {
    fn lock(&self) -> MutexGuard<'_, State<'a>> {
        self.state.lock().expect("a tangent separator panicked")
    }

    fn left(&self) -> Duration {
        self.deadline.map_or(Duration::MAX, |d| {
            d.saturating_duration_since(Instant::now())
        })
    }

    /// `t - slopes x >= constant`.
    fn row(&self, k: usize, cut: &Tangent) -> GomoryCut {
        let mut coeffs = vec![0.0; self.convex.lo.len()];
        for &(j, c) in &cut.slopes {
            coeffs[j] = -c;
        }
        coeffs[self.convex.n_vars + k] = 1.0;
        GomoryCut {
            coeffs,
            rhs: cut.constant,
        }
    }

    fn keep_rows(&self, st: &mut State, cuts: &[(usize, Tangent)]) -> Vec<GomoryCut> {
        cuts.iter()
            .map(|(k, cut)| {
                st.keep(*k, cut);
                self.row(*k, cut)
            })
            .collect()
    }

    /// Tangents that cut `x`, one for every term above its column by more than `tol`.
    /// The flag says that a term stays violated, or undefined, with no cut.
    fn separate_at(&self, st: &mut State, x: &[f64], tol: f64) -> (Vec<(usize, Tangent)>, bool) {
        let n = self.convex.n_vars;
        let mut out = Vec::new();
        let mut stuck = false;
        for k in 0..self.convex.n_atoms() {
            let t = x[n + k];
            let short = |cut: &Tangent| {
                cut.constant + cut.slopes.iter().map(|&(j, c)| c * x[j]).sum::<f64>() - t
            };
            let value = self.convex.value(k, &x[..n], &mut st.work);
            let need = tol * value.unwrap_or(t).abs().max(1.0);
            if value.is_some_and(|v| v - t <= need) {
                continue;
            }
            let mut cut = self.convex.tangent(k, &x[..n], &mut st.work);
            if cut.as_ref().is_none_or(|c| short(c) <= 0.5 * need) {
                let mut best = 0.5 * need;
                cut = None;
                for step in INWARD {
                    let y: Vec<f64> = (x.iter().zip(&st.interior))
                        .map(|(&a, &b)| a + step * (b - a))
                        .collect();
                    if let Some(c) = self.convex.tangent(k, &y, &mut st.work) {
                        if short(&c) > best {
                            best = short(&c);
                            cut = Some(c);
                        }
                    }
                }
            }
            match cut {
                Some(c) => out.push((k, c)),
                None => stuck = true,
            }
        }
        (out, stuck)
    }

    /// Tangents of every term at `x` that are not known yet.
    fn tangents(&self, st: &mut State, x: &[f64]) -> Vec<(usize, Tangent)> {
        let mut out = Vec::new();
        for k in 0..self.convex.n_atoms() {
            if let Some(cut) = self.convex.tangent(k, x, &mut st.work) {
                if st.keep(k, &cut) {
                    out.push((k, cut));
                }
            }
        }
        out
    }

    /// `x` with every term's column at its value.
    fn lifted(&self, st: &mut State, x: &[f64]) -> Option<Vec<f64>> {
        let mut out = x.to_vec();
        for k in 0..self.convex.n_atoms() {
            let v = self.convex.value(k, x, &mut st.work)?;
            let at = self.convex.n_vars + k;
            out.push(v.clamp(self.convex.lo[at], self.convex.hi[at]));
        }
        Some(out)
    }

    /// Judge a point; keep and offer it when it is the best one. Returns its value.
    fn offer(&self, st: &mut State, x: &[f64]) -> Option<f64> {
        let before = st.points.value();
        let value = st.points.offer(x)?;
        if st.points.value() != before {
            st.offer = self.lifted_best(st);
        }
        Some(value)
    }

    fn lifted_best(&self, st: &mut State) -> Option<Vec<f64>> {
        let best = st.points.best.as_ref()?.x.clone();
        self.lifted(st, &best)
    }

    /// Solve the NLP with the integers fixed at `x`.
    fn fixed_nlp(&self, st: &mut State, x: &[f64]) -> Option<Vec<f64>> {
        let n = self.convex.n_vars;
        let time = self.left().min(NLP_MAX);
        if time.is_zero() {
            return None;
        }
        let (mut lo, mut hi) = (self.convex.lo[..n].to_vec(), self.convex.hi[..n].to_vec());
        let mut x0 = x[..n].to_vec();
        for &j in &self.convex.integer {
            let v = x[j].round().clamp(lo[j], hi[j]);
            (lo[j], hi[j], x0[j]) = (v, v, v);
        }
        let y = st.local.as_mut()?.solve(&x0, &lo, &hi, time);
        st.calls += 1;
        y.filter(|y| y.iter().all(|v| v.is_finite()))
    }

    /// Is `value` within the gap of `bound`?
    fn closed(&self, value: f64, bound: f64) -> bool {
        value - bound <= self.close.0.max(self.close.1 * value.abs())
    }

    fn run(&self, opts: &SolveOptions) -> Solution {
        self.root(opts);
        let res = self.tree(opts, false);
        let mut st = self.lock();
        let value = st.points.value();
        let bound = res.bound;
        let status = if value.is_some_and(|v| bound.is_finite() && self.closed(v, bound)) {
            SolveStatus::Optimal
        } else if res.status == MilpStatus::Infeasible && value.is_none() {
            SolveStatus::Infeasible
        } else if self.interrupted.load(Ordering::Relaxed) {
            SolveStatus::Interrupted
        } else if self.left().is_zero() {
            SolveStatus::TimeLimit
        } else if res.nodes >= opts.max_nodes {
            SolveStatus::NodeLimit
        } else {
            SolveStatus::Unresolved
        };
        let known = res.status != MilpStatus::Infeasible && bound.is_finite();
        let best = st.points.best.take();
        // Within the tolerances of the check a point can beat the bound.
        let bound = value.map_or(bound, |v| v.min(bound));
        Solution {
            method: SolveMethod::Convex,
            status,
            objective: best.as_ref().map(|b| b.objective),
            x: best.map(|b| b.x),
            bound: known.then_some(self.convex.sign * bound),
            nodes: res.nodes,
            rejected_points: st.rejected,
            local_calls: st.calls,
            local_improvements: st.improvements,
            local_iterations: st.local.as_ref().map_or(0, |l| l.iterations()),
            solutions: st.points.count,
        }
    }

    /// Cut the LP relaxation until its point satisfies every term, and keep the cuts
    /// that hold its bound up.
    fn root(&self, opts: &SolveOptions) {
        {
            let mut st = self.lock();
            let best = st.points.best.as_ref().map(|b| b.x.clone());
            for x in [Some(st.interior.clone()), best].into_iter().flatten() {
                self.tangents(&mut st, &x);
            }
        }
        self.root_rounds.store(ROOT_ROUNDS, Ordering::Relaxed);
        let res = self.tree(opts, true);
        self.root_rounds.store(0, Ordering::Relaxed);
        if !(res.obj.is_finite() && res.x.len() >= self.convex.lo.len()) {
            return;
        }
        let mut st = self.lock();
        let n = self.convex.n_vars;
        let binds = |(k, cut): &(usize, Tangent)| {
            let slack = res.x[n + k] - cut.constant;
            let slack = slack - cut.slopes.iter().map(|&(j, c)| c * res.x[j]).sum::<f64>();
            slack <= 1e-6 * res.x[n + k].abs().max(1.0)
        };
        let cuts: Vec<_> = std::mem::take(&mut st.cuts)
            .into_iter()
            .filter(binds)
            .collect();
        if !st.hull_raised {
            st.hull_rows.clear();
        }
        st.hull_rows.retain(|row| {
            let size = (row.terms.iter()).fold(1.0f64, |m, &(j, a)| m.max((a * res.x[j]).abs()));
            let slack = row.rhs - row.terms.iter().map(|&(j, a)| a * res.x[j]).sum::<f64>();
            slack <= 1e-6 * size
        });
        st.known.clear();
        for (k, cut) in &cuts {
            st.keep(*k, cut);
        }
    }

    /// The MILP over the linear rows and every cut found so far, or its `relaxation`.
    fn tree(&self, opts: &SolveOptions, relaxation: bool) -> crate::bnb::milp_driver::MilpResult {
        let c = self.convex;
        let n_struct = c.lo.len();
        let (cuts, hulls, seed) = {
            let mut st = self.lock();
            let seed = self.lifted_best(&mut st).filter(|_| !relaxation);
            st.offer = None;
            (st.cuts.clone(), st.hull_rows.clone(), seed)
        };
        // Working form `A z = b`, one slack per inequality.
        let m = c.rows.len() + cuts.len() + hulls.len();
        let given = c.rows.iter().filter(|r| !r.eq).count();
        let slacks = given + cuts.len() + hulls.len();
        let n = n_struct + slacks;
        let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut b = Vec::with_capacity(m);
        let mut slack = n_struct;
        for (i, row) in c.rows.iter().enumerate() {
            for &(j, a) in &row.terms {
                cols[j].push((i, a));
            }
            b.push(row.rhs);
            if !row.eq {
                cols[slack].push((i, 1.0));
                slack += 1;
            }
        }
        for (i, (k, cut)) in cuts.iter().enumerate() {
            let i = c.rows.len() + i;
            for &(j, a) in &cut.slopes {
                cols[j].push((i, a));
            }
            cols[c.n_vars + k].push((i, -1.0));
            cols[slack].push((i, 1.0));
            slack += 1;
            b.push(-cut.constant);
        }
        for row in &hulls {
            for &(j, a) in &row.terms {
                cols[j].push((b.len(), a));
            }
            cols[slack].push((b.len(), 1.0));
            slack += 1;
            b.push(row.rhs);
        }
        let mut col_ptr = vec![0];
        let (mut row_idx, mut vals) = (Vec::new(), Vec::new());
        for col in &cols {
            for &(i, a) in col {
                row_idx.push(i);
                vals.push(a);
            }
            col_ptr.push(row_idx.len());
        }
        let mut cost = vec![0.0; n];
        for &(j, a) in &c.cost {
            cost[j] += a;
        }
        let (mut l, mut u) = (vec![0.0; n], vec![INF; n]);
        for j in 0..n_struct {
            l[j] = c.lo[j].max(-INF);
            u[j] = c.hi[j].min(INF);
        }
        let share = if relaxation { ROOT_SHARE } else { 1.0 };
        let time = self.deadline.map(|_| share * self.left().as_secs_f64());
        let cut_rows = (0..m).map(|i| i >= c.rows.len()).collect();
        let mut options = milp_options(n_struct, opts, time, seed, cut_rows);
        if relaxation {
            options.heuristics = false;
        } else {
            options.integer_cols = c.integer.clone();
            options.node_hook_rounds = NODE_ROUNDS;
            options.node_hook_cut_cap = NODE_CUTS.max(NODE_CUTS_PER_ATOM * c.n_atoms());
        }
        let watched = !self
            .monitor
            .lock()
            .expect("the log callback panicked")
            .is_idle();
        let watch = (watched && !relaxation).then_some(self as &dyn MilpDebugHook);
        solve_milp_node_hooked(
            SparseCols::from_csc(col_ptr, row_idx, vals),
            m,
            n,
            &cost,
            &l,
            &u,
            &b,
            c.offset,
            &options,
            watch,
            Some(self),
            (!relaxation).then_some(self as &dyn MilpNodeHook),
        )
    }
}

impl MilpDebugHook for Master<'_, '_> {
    fn checkpoint(&self, s: &MilpDebugState<'_>) -> MilpDebugControl {
        let own = |v: f64| self.convex.sign * v;
        let mut monitor = self.monitor.lock().expect("the log callback panicked");
        if monitor.step(
            s.total_nodes,
            s.open_nodes,
            own(s.bound),
            s.incumbent.map(own),
        ) {
            self.interrupted.store(true, Ordering::Relaxed);
            return MilpDebugControl::Stop;
        }
        MilpDebugControl::Continue
    }
}

impl MilpLazyHook for Master<'_, '_> {
    fn separate(&self, x: &[f64]) -> MilpLazyVerdict {
        let c = self.convex;
        let st = &mut *self.lock();
        let rounds = self.root_rounds.load(Ordering::Relaxed);
        if rounds > 0 {
            let (cuts, _) = self.separate_at(st, x, NODE_VIOLATION);
            if rounds == 1 {
                return MilpLazyVerdict::Accept;
            }
            self.root_rounds.store(rounds - 1, Ordering::Relaxed);
            let mut rows = self.keep_rows(st, &cuts);
            // While the tangents still move the point its place in a block says little.
            let value = c.cost.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
            if let Some(last) = st.hull_last.take() {
                let gain = value - last > HULL_GAIN * value.abs().max(1.0);
                st.hull_idle = if gain { 0 } else { st.hull_idle + 1 };
                st.hull_raised |= gain;
            }
            if cuts.len() * 4 <= c.n_atoms() && st.hull_idle < HULL_IDLE {
                let before = st.hull_rows.len();
                for row in self.hulls.separate(x, self.deadline) {
                    let mut coeffs = vec![0.0; c.lo.len()];
                    row.terms.iter().for_each(|&(j, a)| coeffs[j] = -a);
                    let rhs = -row.rhs;
                    rows.push(GomoryCut { coeffs, rhs });
                    st.hull_rows.push(row);
                }
                if st.hull_rows.len() > before {
                    st.hull_last = Some(value);
                }
            }
            if rows.is_empty() {
                return MilpLazyVerdict::Accept;
            }
            return MilpLazyVerdict::Reject(rows);
        }
        let claimed = c.offset + c.cost.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
        if let Some(value) = self.offer(st, &x[..c.n_vars]) {
            if value - claimed <= 0.1 * self.close.0.max(self.close.1 * value.abs()) {
                return MilpLazyVerdict::Accept;
            }
        } else {
            st.rejected += 1;
        }
        let (mut cuts, stuck) = self.separate_at(st, x, VIOLATION);
        for (k, cut) in &cuts {
            st.keep(*k, cut);
        }
        let at: Vec<i64> = c.integer.iter().map(|&j| x[j].round() as i64).collect();
        if st.solved.insert(at) {
            if let Some(y) = self.fixed_nlp(st, x) {
                let before = st.points.value();
                self.offer(st, &y);
                if st.points.value() != before {
                    st.improvements += 1;
                }
                let more = self.tangents(st, &y);
                // Rows that do not cut `x` ride along with one that does.
                if !cuts.is_empty() {
                    cuts.extend(more);
                }
            }
        }
        if cuts.is_empty() {
            // No term is above its column: the rest is rounding, and accepting the point
            // only stops the search below its value. An undefined term is not that.
            // That holds for a point the check refused as well: it is never reported, and
            // the bound stays valid because the master is a relaxation.
            return if stuck {
                MilpLazyVerdict::Failed
            } else {
                MilpLazyVerdict::Accept
            };
        }
        MilpLazyVerdict::Reject(cuts.iter().map(|(k, cut)| self.row(*k, cut)).collect())
    }

    fn incumbent_candidate(&self) -> Option<Vec<f64>> {
        self.lock().offer.take()
    }
}

impl MilpNodeHook for Master<'_, '_> {
    fn separate_node(&self, x: &[f64]) -> MilpNodeVerdict {
        let st = &mut *self.lock();
        let (cuts, _) = self.separate_at(st, x, NODE_VIOLATION);
        if cuts.is_empty() {
            return MilpNodeVerdict::None;
        }
        MilpNodeVerdict::Cuts(self.keep_rows(st, &cuts))
    }
}

/// The options `solve_milp_with_lazy_cuts` gives the outer-approximation master.
fn milp_options(
    n_struct: usize,
    opts: &SolveOptions,
    time_limit_s: Option<f64>,
    initial_incumbent: Option<Vec<f64>>,
    cut_rows: Vec<bool>,
) -> MilpOptions {
    MilpOptions {
        n_struct,
        integer_cols: Vec::new(),
        implied_int_cols: Vec::new(),
        max_stall_nodes: 0,
        max_leaves: 0,
        max_improving_sols: 0,
        incumbent_pool: 0,
        max_work: None,
        max_nodes: opts.max_nodes,
        max_open_nodes: None,
        time_limit_s,
        stall_time_s: None,
        selection: crate::bnb::pool::SelectionStrategy::BestFirst,
        branch_rule: crate::bnb::branching::BranchRule::Reliability,
        rel_gap_max_abs: true, // relative to the value, however small, as `closed`
        gap_obj_offset: 0.0,
        bound_hook: None,
        bound_hook_every: 1,
        orbitopes: None,
        symmetry: None,
        extend_no_incumbent_s: None,
        // The model's value may lie a little above the MILP's at the same point.
        gap_tol: 0.8 * opts.rel_gap,
        abs_gap_tol: Some(0.8 * opts.abs_gap),
        root_cuts: 500,
        cut_rounds: 50,
        restart_rounds: None,
        gmi_cuts: true,
        cmir_cuts: true,
        cut_select: true,
        node_cuts: false,
        max_pool_cuts: 128,
        heuristics: true,
        presolve: true,
        strong_branch: true,
        node_propagation: true,
        reduced_cost_fixing: true,
        sb_max_cands: 6,
        sb_node_budget: 48,
        initial_incumbent,
        objective_cutoff: None,
        node_hook_rounds: 0,
        node_hook_cut_cap: 0,
        root_cut_time_s: Some(time_limit_s.map_or(15.0, |t| (0.25 * t).clamp(0.5, 15.0))),
        root_cut_noinc_time_s: None,
        root_cut_prune: true,
        relaxable_rows: Some(cut_rows),
        caller_rechecks_points: false,
        presolve_infeasible_claim: false,
        batched_search: false,
        tree_threads: 1,
        simplex: SimplexOptions {
            tol: 1e-9,
            warm_stall_guard: true,
            // Devex: the vertices steepest edge ends at cost more NLPs (#2415).
            dual_dse: false,
            ..SimplexOptions::default()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ConstraintSense, ObjectiveSense};
    use crate::nl_parser::parse_nl_file;

    fn load(name: &str) -> ModelRepr {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        parse_nl_file(&format!("{dir}/{name}.nl")).unwrap()
    }

    fn solve(m: &ModelRepr) -> Solution {
        let opts = SolveOptions {
            max_nodes: 100_000,
            ..SolveOptions::default()
        };
        solve_convex(m, &opts, None).unwrap().expect("convex")
    }

    /// `minlplib.solu` optima, from tangents alone: there is no NLP solver here.
    #[test]
    fn known_optima_are_certified_without_an_nlp_solver() {
        for (name, optimum) in [
            ("syn05hfsg", 837.7324009),
            ("m3", 37.8),
            ("flay02m", 37.94733192),
            ("gbd", 2.2),
            ("st_miqp2", 2.0),
            ("st_testgr3", -20.59),
        ] {
            let m = load(name);
            let s = solve(&m);
            assert_eq!(s.status, SolveStatus::Optimal, "{name} {s:?}");
            assert_eq!(s.method, SolveMethod::Convex);
            let tol = 2e-4 * f64::max(1.0, f64::abs(optimum));
            for v in [s.objective, s.bound] {
                assert!((v.unwrap() - optimum).abs() <= tol, "{name} {s:?}");
            }
            let x = s.x.unwrap();
            assert_eq!(PointCheck::new(&m).unwrap().check(&x).unwrap().x, x);
        }
    }

    #[test]
    fn an_infeasible_model_is_proven_so() {
        // Its cost, held below the optimum.
        let mut m = load("flay02m");
        m.constraints.push(crate::expr::ConstraintRepr {
            body: m.objective,
            sense: ConstraintSense::Le,
            rhs: 37.9,
            name: None,
        });
        let s = solve(&m);
        assert_eq!(s.status, SolveStatus::Infeasible, "{s:?}");
        assert!(s.x.is_none() && s.bound.is_none());
    }

    #[test]
    fn a_nonconvex_or_linear_model_is_left_alone() {
        let opts = SolveOptions::default();
        assert!(solve_convex(&load("nvs13"), &opts, None).unwrap().is_none());
        // Turned round, a strictly convex objective is concave.
        let mut m = load("st_miqp2");
        m.objective_sense = match m.objective_sense {
            ObjectiveSense::Minimize => ObjectiveSense::Maximize,
            ObjectiveSense::Maximize => ObjectiveSense::Minimize,
        };
        assert!(solve_convex(&m, &opts, None).unwrap().is_none());
    }

    #[test]
    fn a_stopped_solve_still_reports_a_valid_bound() {
        let m = load("clay0303hfsg");
        let opts = SolveOptions {
            max_nodes: 3,
            ..SolveOptions::default()
        };
        let s = solve_convex(&m, &opts, None).unwrap().unwrap();
        assert_eq!(s.status, SolveStatus::NodeLimit, "{s:?}");
        assert!(s.bound.unwrap() <= 26669.1095700 * (1.0 + 1e-9));
    }

    #[test]
    fn a_start_is_the_first_point_and_a_flag_stops_the_solve() {
        let m = load("flay02m");
        let best = solve(&m).x.unwrap();
        let run = |opts: SolveOptions| solve_convex(&m, &opts, None);
        let s = run(SolveOptions {
            start: Some(best.clone()),
            max_nodes: 0,
            ..SolveOptions::default()
        });
        assert_eq!(s.unwrap().unwrap().x, Some(best));
        assert!(run(SolveOptions {
            start: Some(vec![0.0]),
            ..SolveOptions::default()
        })
        .is_err());
        let s = run(SolveOptions {
            interrupt: Some(std::sync::Arc::new(AtomicBool::new(true))),
            ..SolveOptions::default()
        });
        let s = s.unwrap().unwrap();
        assert_eq!(s.status, SolveStatus::Interrupted, "{s:?}");
        assert!(s.bound.is_none_or(|b| b <= 37.9474));
    }
}
