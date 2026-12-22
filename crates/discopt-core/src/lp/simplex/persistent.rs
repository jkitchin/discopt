//! An LP kept between solves that differ only in the objective (#2676) or in columns
//! added at the end (#2793, column generation's restricted master).
//!
//! The LP dive's OBBT (`discopt._lp_dive.obbt_round`) minimizes and maximizes hundreds
//! of columns over one feasible set. Through the stateless entry
//! ([`super::solve_lp_warm_csc`]) each of those solves copied and equilibrated the
//! matrix and factorized the start basis twice: once for the dual, which refuses a basis
//! that the new cost made dual infeasible, and once for the primal that then solves it.
//! [`PersistentLp`] equilibrates once and keeps the primal simplex with its basis, its
//! factorization and its row copy. A cost change leaves the basis primal feasible, so the
//! next solve is phase 2 from where the last one stopped.
//!
//! The first solve, and any the kept state cannot decide, takes the general route:
//! a warm solve from the start basis, then the cold dual (the MILP engine's cold route).
//! It never falls to the two-phase cold primal while a cold dual can decide the LP. On
//! the gastrans582 dive, a parent basis that the child's envelope coefficients made
//! singular went to that primal, which ran past the dive's 2 s node cap on LPs the cold
//! dual decides in 0.03-0.2 s.
//!
//! A start taken from *another* LP ([`PersistentLp::set_basis`],
//! [`PersistentLp::set_start_statuses`]: a dive's parent node) is given to the dual, not to
//! the kept-factorization primal, since a changed box leaves it primal infeasible. When it
//! is singular or does not have `m` basic columns, it is completed with logicals first
//! ([`super::hfactor_lu::complete_basis`], #2796): most of the parent's basis still holds,
//! and the cold solve that the refusal cost took 2,500 pivots where the parent's basis
//! needs about 15 (gastrans582).
//!
//! **Contract: an `Infeasible` verdict here is not for certificates.** Solves skip the
//! exact-arithmetic Farkas rung ([`ExactFarkasNotNeeded`]), whose basis solve does not
//! poll the deadline (5.8 s measured under a 1 s limit). A verdict still needs a ray that
//! passes the float check, so what is lost is only an infeasibility that rung alone could
//! prove, which comes back `Numerical`. Use it where the LP steers a heuristic. An
//! `Optimal` passes the audit on the original data, as from every other entry.
//!
//! **A near point** ([`PersistentLp::ended_near`]). Bound propagation leaves boxes that are
//! consistent only to rounding: on the gastrans582 dive, node LPs with 3,000 fixed columns
//! were infeasible by 1e-10 and feasible with every bound moved by 1e-9. The cold dual ends
//! such an LP on one equality row 5e-7 (scaled) off that no column can repair, which is
//! above the noise level the engine tolerates, and the cold primal then ran to the node cap
//! without a verdict. Here that row is tolerated up to [`NEAR_ROW_TOL`]. The point it leads
//! to can miss the audit (by 3e-13 in the case above), so it is not `Optimal`: the status
//! stays `Numerical`, with the point and its basis, for a caller that only steers by it.

use super::dual::milp_lp_members;
use super::farkas_exact::ExactFarkasNotNeeded;
use super::hfactor_lu::complete_basis;
use super::primal::{point_passes_original_audit, Simplex, AUDIT_FEAS};
use super::scaled_problem::cold_dual_csc_unchecked;
use super::{
    dual, lp_presolve, solve_lp_warm_csc, LpSolve, LpStatus, ScaledProblem, SimplexOptions,
    SparseCols,
};
use crate::lp::basis::{Basis, AT_LOWER, AT_UPPER, BASIC};

/// The engine's infinity.
const INF: f64 = 1e20;

/// The leaving-row violation the cold dual tolerates here
/// ([`SimplexOptions::dual_noise_row_tol`]): the audit's tolerance.
const NEAR_ROW_TOL: f64 = AUDIT_FEAS;
/// How far a near point may miss the audit: this many times its tolerance.
const NEAR_AUDIT_FACTOR: f64 = 10.0;

/// `min cᵀx, A x = b, l <= x <= u`, re-solved for a sequence of `c`. See the module
/// documentation.
pub struct PersistentLp {
    m: usize,
    n: usize,
    prob: ScaledProblem,
    b: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    /// The primal simplex at the last optimum (solve coordinates).
    live: Option<Simplex<'static>>,
    /// The last optimal basis, when it is a full basis of real columns.
    basis: Option<Basis>,
    /// The last solve ended on a near point; see [`PersistentLp::ended_near`].
    near: bool,
    /// `basis` was set by the caller, not left by a solve of this LP.
    foreign: bool,
    live_solves: usize,
    general_solves: usize,
}

/// Why [`PersistentLp::add_cols`] refused the columns. Nothing was changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddColsError {
    /// Lengths do not match, or a row index is out of range.
    Shape,
    /// A column (its position in the batch) has neither bound at zero, so it cannot
    /// enter nonbasic without moving the basic variables.
    NoZeroBound(usize),
}

/// Where the general route starts; see [`PersistentLp::solve_live`].
enum Start {
    Kept,
    Ended(Basis),
}

fn past(opts: &SimplexOptions) -> bool {
    opts.deadline
        .is_some_and(|d| std::time::Instant::now() >= d)
}

fn decided(s: LpStatus) -> bool {
    matches!(
        s,
        LpStatus::Optimal | LpStatus::Infeasible | LpStatus::Unbounded
    )
}

impl PersistentLp {
    /// Take the LP and equilibrate it. Panics when a length does not match `m`/`n`.
    pub fn new(a: SparseCols, m: usize, n: usize, b: &[f64], l: &[f64], u: &[f64]) -> Self {
        assert!(b.len() == m && l.len() == n && u.len() == n && a.ncols() == n);
        PersistentLp {
            m,
            n,
            prob: ScaledProblem::new(a, m, n, &vec![0.0; n], b),
            b: b.to_vec(),
            l: l.to_vec(),
            u: u.to_vec(),
            live: None,
            basis: None,
            near: false,
            foreign: false,
            live_solves: 0,
            general_solves: 0,
        }
    }

    /// Append columns after the existing ones. Each enters nonbasic at a zero bound, so
    /// the last optimal point stays feasible: the kept basis and its factorization carry
    /// over and the next [`Self::solve`] (whose `c` covers the new columns too) is a warm
    /// primal phase 2, as HiGHS's `addCols` gives. When the new entries make the matrix
    /// ill-scaled for the first time, it is equilibrated and only the basis is kept.
    pub fn add_cols(
        &mut self,
        more: &SparseCols,
        l: &[f64],
        u: &[f64],
    ) -> Result<(), AddColsError> {
        let k = more.ncols();
        if l.len() != k || u.len() != k || more.raw().1.iter().any(|&i| i >= self.m) {
            return Err(AddColsError::Shape);
        }
        let mut at = Vec::with_capacity(k);
        for j in 0..k {
            at.push(if l[j] == 0.0 && u[j] >= 0.0 {
                AT_LOWER
            } else if u[j] == 0.0 && l[j] <= 0.0 {
                AT_UPPER
            } else {
                return Err(AddColsError::NoZeroBound(j));
            });
        }
        let n0 = self.n;
        let same_scale = self.prob.append_cols(more);
        self.n += k;
        self.l.extend_from_slice(l);
        self.u.extend_from_slice(u);
        if let Some(b) = &mut self.basis {
            b.col_status.extend_from_slice(&at);
        }
        if !same_scale {
            self.live = None;
        } else if let Some(live) = &mut self.live {
            let (ls, us) = self.prob.solve_bounds(&self.l, &self.u);
            let a = self.prob.solve_matrix();
            let (cp, ri, v) = a.raw();
            let from = cp[n0];
            let fresh = SparseCols::from_csc(
                cp[n0..].iter().map(|p| p - from).collect(),
                ri[from..].to_vec(),
                v[from..].to_vec(),
            );
            live.append_cols(&fresh, &ls[n0..], &us[n0..], &at);
        }
        Ok(())
    }

    /// Start the next solve from `start` instead of the last optimal basis.
    pub fn set_basis(&mut self, start: Basis) {
        self.live = None;
        self.basis = Some(start);
        self.foreign = true;
    }

    /// Start the next solve from column statuses alone (length `n`), typically those of
    /// an LP with some rows more or fewer. Any number of columns may be marked basic; a
    /// set that is not `m` columns is completed to a basis here. `false`, and nothing
    /// changes, when it cannot be.
    pub fn set_start_statuses(&mut self, col_status: &[i8]) -> bool {
        if col_status.len() != self.n {
            return false;
        }
        let start = Basis {
            dse: None,
            col_status: col_status.to_vec(),
            basic_vars: (0..self.n).filter(|&j| col_status[j] == BASIC).collect(),
        };
        let start = if start.basic_vars.len() == self.m {
            Some(self.on_finite_bounds(start))
        } else {
            self.completed(&start)
        };
        start.map(|s| self.set_basis(s)).is_some()
    }

    /// `start` with every nonbasic column on a finite bound where it has one.
    fn on_finite_bounds(&self, mut start: Basis) -> Basis {
        for (j, s) in start.col_status.iter_mut().enumerate() {
            let (lo, hi) = (self.l[j] > -INF, self.u[j] < INF);
            if *s != BASIC && !(if *s == AT_UPPER { hi } else { lo }) {
                *s = if hi { AT_UPPER } else { AT_LOWER };
            }
        }
        start
    }

    /// `start` made a nonsingular basis: its dependent columns leave to a bound, and a
    /// logical (a column with one entry) enters on every row left without a pivot.
    /// `None` when a row that needs a logical has none outside the basis.
    fn completed(&self, start: &Basis) -> Option<Basis> {
        // The equilibrated matrix: the one the solve will factorize.
        let sp = self.prob.solve_matrix();
        let done = complete_basis(
            self.m,
            start.basic_vars.iter().map(|&j| {
                let (rows, vals) = sp.col(j);
                rows.iter().copied().zip(vals.iter().copied())
            }),
        )?;
        crate::profile::incr(crate::profile::Ctr::WarmBasisCompletions);
        let mut col_status = start.col_status.clone();
        for &k in &done.dropped {
            col_status[start.basic_vars[k]] = AT_LOWER;
        }
        if !done.rows.is_empty() {
            let mut logical = vec![usize::MAX; self.m];
            for j in (0..self.n).filter(|&j| col_status[j] != BASIC) {
                if let ([r], [v]) = sp.col(j) {
                    if *v != 0.0 {
                        logical[*r] = j;
                    }
                }
            }
            for &r in &done.rows {
                *col_status.get_mut(logical[r])? = BASIC;
            }
        }
        let basic_vars = (0..self.n).filter(|&j| col_status[j] == BASIC).collect();
        Some(self.on_finite_bounds(Basis {
            dse: None,
            col_status,
            basic_vars,
        }))
    }

    /// The basis the next solve starts from.
    pub fn basis(&self) -> Option<&Basis> {
        self.basis.as_ref()
    }

    /// Whether the last solve, whose status is `Numerical`, returned a point that misses
    /// the original LP's rows and bounds by at most [`NEAR_AUDIT_FACTOR`] times the audit's
    /// tolerance. Such a point proves nothing: not feasibility, not a bound.
    pub fn ended_near(&self) -> bool {
        self.near
    }

    /// `(solves decided from the kept factorization, solves by the general route)`.
    pub fn counts(&self) -> (usize, usize) {
        (self.live_solves, self.general_solves)
    }

    /// Solve for the costs `c` (length `n`). The result is in original coordinates.
    pub fn solve(&mut self, c: &[f64], opts: &SimplexOptions) -> LpSolve {
        self.prob.set_c(c);
        self.near = false;
        let mut start = Start::Kept;
        if !std::mem::take(&mut self.foreign) {
            if let Some(sol) = self.solve_live(c, opts, &mut start) {
                return sol;
            }
        }
        self.general_solves += 1;
        let sol = self.solve_general(c, opts, start);
        self.near = sol.status == LpStatus::Numerical && self.is_near(&sol.x);
        if (self.near || sol.status == LpStatus::Optimal) && sol.basis.basic_vars.len() == self.m {
            self.basis = Some(sol.basis.clone());
        }
        sol
    }

    /// The solve from the kept factorization; `None` hands the LP to the general route.
    /// `start` is then where that route begins: the kept basis when no solver could be
    /// built on it, and the basis phase 2 ended on when it broke down.
    ///
    /// Nearly every breakdown measured (gastrans582 OBBT: 6 of 8 in 80 solves) is an
    /// optimum whose basic values had drifted past a bound, so the audit refused it. Its
    /// prices are optimal, so the dual simplex repairs it in a few pivots, as HiGHS's
    /// primal cleanup does. The basis this solve started from is the wrong place: the
    /// dual broke down there too, 3.9 s against 0.13 s for the cold dual.
    fn solve_live(
        &mut self,
        c: &[f64],
        opts: &SimplexOptions,
        start: &mut Start,
    ) -> Option<LpSolve> {
        let mut live = match self.live.take() {
            Some(s) => s,
            None => {
                let (ls, us) = self.prob.solve_bounds(&self.l, &self.u);
                Simplex::new_live(
                    self.prob.solve_matrix().clone(),
                    self.m,
                    self.n,
                    &ls,
                    &us,
                    self.prob.solve_b(),
                    self.basis.as_ref()?,
                    opts,
                )?
            }
        };
        let sol = self.to_original(live.resolve(self.prob.solve_c(), opts), c);
        match sol.status {
            LpStatus::Optimal if self.passes_audit(&sol) => {
                if sol.basis.basic_vars.len() == self.m {
                    self.basis = Some(sol.basis.clone());
                }
                self.live = Some(live);
                self.live_solves += 1;
                Some(sol)
            }
            // Out of time: the general route would only start over.
            LpStatus::IterLimit if past(opts) => Some(sol),
            _ => {
                *start = Start::Ended(sol.basis);
                None
            }
        }
    }

    fn solve_general(&self, c: &[f64], opts: &SimplexOptions, start: Start) -> LpSolve {
        let _steering_only = ExactFarkasNotNeeded::enter();
        let mut o = opts.clone();
        milp_lp_members(&mut o);
        let start = match start {
            Start::Kept => self.basis.clone(),
            Start::Ended(b) => (b.basic_vars.len() == self.m).then_some(b),
        };
        if let Some(start) = start {
            if let Some(sol) = self.solve_warm(c, &start, &o) {
                return sol;
            }
            if past(opts) {
                return self.out_of_time();
            }
            // Refused as a basis, or the solve from it broke down: once more from its
            // completion, when that is a different basis (it was singular).
            if let Some(done) = self
                .completed(&start)
                .filter(|d| d.col_status != start.col_status)
            {
                if let Some(sol) = self.solve_warm(c, &done, &o) {
                    return sol;
                }
                if past(opts) {
                    return self.out_of_time();
                }
            }
        }
        let a = self.prob.original_matrix();
        let (m, n) = (self.m, self.n);
        if lp_presolve::lp_presolve_enabled() {
            if let Some((sol, _)) =
                lp_presolve::solve_equality_presolved(a, m, n, c, &self.l, &self.u, &self.b, &o, &o)
            {
                return sol;
            }
        }
        o.dual_noise_row_tol = NEAR_ROW_TOL;
        let (mut sol, accepted) =
            cold_dual_csc_unchecked(a, m, n, c, &self.l, &self.u, &self.b, &o);
        if accepted {
            return sol;
        }
        if sol.status == LpStatus::Optimal && self.is_near(&sol.x) {
            sol.status = LpStatus::Numerical;
            return sol;
        }
        if past(opts) {
            return self.out_of_time();
        }
        solve_lp_warm_csc(a.clone(), m, n, c, &self.l, &self.u, &self.b, None, opts)
    }

    /// The warm solve from `start`, `None` when it decides nothing.
    fn solve_warm(&self, c: &[f64], start: &Basis, o: &SimplexOptions) -> Option<LpSolve> {
        // A breakdown is re-solved by the cold dual, not by the cold primal in here.
        let _own_cold_route = dual::NoColdFallback::enter();
        // Devex, not exact steepest-edge start weights: those are one BTRAN per row, half
        // of a gastrans582 node solve (11 of 22 ms, 15,000 rows), to price the 15 or so
        // pivots a warm start needs (#2796).
        let mut o = o.clone();
        o.dual_dse_exact_start = false;
        let (ls, us) = self.prob.solve_bounds(&self.l, &self.u);
        let sol = dual::solve_lp_warm_or_none(
            self.prob.solve_matrix(),
            self.m,
            self.n,
            self.prob.solve_c(),
            &ls,
            &us,
            self.prob.solve_b(),
            start,
            &o,
        )?;
        let sol = self.to_original(sol, c);
        let ok =
            decided(sol.status) && (sol.status != LpStatus::Optimal || self.passes_audit(&sol));
        ok.then_some(sol)
    }

    fn passes_audit(&self, sol: &LpSolve) -> bool {
        point_passes_original_audit(
            &sol.x,
            self.prob.original_matrix(),
            self.m,
            self.n,
            &self.b,
            &self.l,
            &self.u,
        )
    }

    /// Every bound and row of the original LP within `NEAR_AUDIT_FACTOR` audit
    /// tolerances at `x` (absolute, relative above 1).
    fn is_near(&self, x: &[f64]) -> bool {
        const INF: f64 = 1e20;
        let tol = NEAR_AUDIT_FACTOR * AUDIT_FEAS;
        if x.len() != self.n || !x.iter().all(|v| v.is_finite()) {
            return false;
        }
        let in_box = x
            .iter()
            .zip(self.l.iter().zip(&self.u))
            .all(|(&x, (&l, &u))| {
                (l <= -INF || x >= l - tol * (1.0 + l.abs()))
                    && (u >= INF || x <= u + tol * (1.0 + u.abs()))
            });
        if !in_box {
            return false;
        }
        let mut res: Vec<f64> = self.b.iter().map(|b| -b).collect();
        for (j, &xj) in x.iter().enumerate() {
            let (rows, vals) = self.prob.original_matrix().col(j);
            for (&i, &v) in rows.iter().zip(vals) {
                res[i] += v * xj;
            }
        }
        res.iter()
            .zip(&self.b)
            .all(|(r, b)| r.abs() <= tol * (1.0 + b.abs()))
    }

    fn to_original(&self, mut sol: LpSolve, c: &[f64]) -> LpSolve {
        if let Some(s) = self.prob.scaling() {
            s.unscale_x(&mut sol.x);
            s.unscale_dual(&mut sol.dual);
            s.unscale_ray(&mut sol.ray);
        }
        if sol.status == LpStatus::Optimal {
            sol.obj = sol.x.iter().zip(c).map(|(x, c)| x * c).sum();
        }
        sol
    }

    fn out_of_time(&self) -> LpSolve {
        LpSolve {
            status: LpStatus::IterLimit,
            x: vec![0.0; self.n],
            obj: 0.0,
            basis: Basis {
                col_status: Vec::new(),
                basic_vars: Vec::new(),
                dse: None,
            },
            iters: 0,
            dual: Vec::new(),
            ray: Vec::new(),
            obj_bound_exit: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// `lo <= A x <= hi` as `A x - s = 0`, `lo <= s <= hi`, with
    /// deterministic data around a known feasible point; row `i` is scaled by `rs(i)`.
    struct Lp {
        a: SparseCols,
        m: usize,
        n: usize,
        b: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
    }

    fn build(m: usize, ns: usize, rs: impl Fn(usize) -> f64) -> Lp {
        let mut seed = 0x2676_u64;
        let mut rnd = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        let (mut cp, mut ri, mut v) = (vec![0usize], Vec::new(), Vec::new());
        let mut act = vec![0.0; m];
        for _ in 0..ns {
            let x0 = 2.0 * rnd();
            for (i, act) in act.iter_mut().enumerate() {
                if rnd() < 0.2 {
                    let e = (6.0 * rnd() - 3.0) * rs(i);
                    ri.push(i);
                    v.push(e);
                    *act += e * x0;
                }
            }
            cp.push(ri.len());
        }
        let (mut l, mut u) = (vec![0.0; ns], vec![4.0; ns]);
        for (i, act) in act.iter().enumerate() {
            ri.push(i);
            v.push(-1.0);
            cp.push(ri.len());
            l.push(act - rs(i) * rnd());
            u.push(act + rs(i) * rnd());
        }
        Lp {
            a: SparseCols::from_csc(cp, ri, v),
            m,
            n: ns + m,
            b: vec![0.0; m],
            l,
            u,
        }
    }

    fn handle(p: &Lp) -> PersistentLp {
        PersistentLp::new(p.a.clone(), p.m, p.n, &p.b, &p.l, &p.u)
    }

    fn sweep(p: &Lp, ns: usize) {
        let opts = SimplexOptions::default();
        let mut h = handle(p);
        for k in 0..2 * ns {
            let mut c = vec![0.0; p.n];
            c[k % ns] = if k % 2 == 0 { 1.0 } else { -1.0 };
            c[(3 * k + 1) % ns] += 0.5;
            let got = h.solve(&c, &opts);
            let want = solve_lp_warm_csc(p.a.clone(), p.m, p.n, &c, &p.l, &p.u, &p.b, None, &opts);
            assert_eq!(want.status, LpStatus::Optimal);
            assert_eq!(got.status, LpStatus::Optimal, "cost {k}");
            assert!((got.obj - want.obj).abs() <= 1e-7 * (1.0 + want.obj.abs()));
            assert!(point_passes_original_audit(
                &got.x, &p.a, p.m, p.n, &p.b, &p.l, &p.u
            ));
        }
        let (live, general) = h.counts();
        assert_eq!(live + general, 2 * ns);
        assert!(general <= 2, "{general} solves left the kept factorization");
    }

    #[test]
    fn cost_sweep_equals_fresh_solves_2676() {
        sweep(&build(25, 40, |_| 1.0), 40);
    }

    #[test]
    fn cost_sweep_on_a_scaled_matrix_2676() {
        let p = build(25, 40, |i| if i % 3 == 0 { 1e5 } else { 1e-2 });
        assert!(handle(&p).prob.scaling().is_some(), "the case must scale");
        sweep(&p, 40);
    }

    /// Column generation's use: columns arrive in batches between solves. Every solve
    /// must equal a solve of the grown LP from scratch, and only the first may leave the
    /// kept factorization.
    fn grow(p: &Lp, ns: usize, first: usize, batch: usize, want_scaled: bool) {
        let opts = SimplexOptions::default();
        let (cp, ri, v) = p.a.raw();
        let cols = |js: &[usize]| {
            let (mut c, mut r, mut x) = (vec![0usize], Vec::new(), Vec::new());
            for &j in js {
                r.extend_from_slice(&ri[cp[j]..cp[j + 1]]);
                x.extend_from_slice(&v[cp[j]..cp[j + 1]]);
                c.push(r.len());
            }
            SparseCols::from_csc(c, r, x)
        };
        let at = |b: &[f64], js: &[usize]| js.iter().map(|&j| b[j]).collect::<Vec<_>>();
        let cost: Vec<f64> = (0..p.n)
            .map(|j| {
                if j < ns {
                    ((7 * j) % 11) as f64 - 7.0
                } else {
                    0.0
                }
            })
            .collect();
        // Logicals first, then `first` structurals; the rest arrive in batches.
        let mut order: Vec<usize> = (ns..p.n).chain(0..first).collect();
        let mut h = PersistentLp::new(
            cols(&order),
            p.m,
            order.len(),
            &p.b,
            &at(&p.l, &order),
            &at(&p.u, &order),
        );
        let (mut solves, mut improved, mut last) = (0, 0, f64::INFINITY);
        let mut next = first;
        loop {
            let c = at(&cost, &order);
            let got = h.solve(&c, &opts);
            solves += 1;
            let want = solve_lp_warm_csc(
                cols(&order),
                p.m,
                order.len(),
                &c,
                &at(&p.l, &order),
                &at(&p.u, &order),
                &p.b,
                None,
                &opts,
            );
            assert_eq!(want.status, LpStatus::Optimal);
            assert_eq!(got.status, LpStatus::Optimal, "{} columns", order.len());
            assert!((got.obj - want.obj).abs() <= 1e-7 * (1.0 + want.obj.abs()));
            assert_eq!(got.x.len(), order.len());
            improved += usize::from(got.obj < last - 1e-9);
            last = got.obj;
            if next == ns {
                break;
            }
            let more: Vec<usize> = (next..(next + batch).min(ns)).collect();
            next += more.len();
            h.add_cols(&cols(&more), &at(&p.l, &more), &at(&p.u, &more))
                .unwrap();
            order.extend(more);
        }
        assert_eq!(h.prob.scaling().is_some(), want_scaled);
        let (live, general) = h.counts();
        assert_eq!(live + general, solves);
        assert!(improved >= 3, "the added columns must matter: {improved}");
        assert!(general <= 2, "{general} of {solves} solves were not warm");
    }

    /// `x = 0` feasible, so the LP over any subset of the columns is feasible.
    fn growable(rs: impl Fn(usize) -> f64) -> Lp {
        let mut p = build(20, 60, &rs);
        for i in 0..20 {
            p.l[60 + i] = -4.0 * rs(i);
            p.u[60 + i] = 5.0 * rs(i);
        }
        p
    }

    #[test]
    fn added_columns_equal_a_solve_from_scratch_2793() {
        grow(&growable(|_| 1.0), 60, 5, 6, false);
    }

    #[test]
    fn added_columns_on_a_scaled_matrix_2793() {
        grow(
            &growable(|i| if i % 3 == 0 { 1e5 } else { 1e-2 }),
            60,
            20,
            5,
            true,
        );
    }

    #[test]
    fn a_column_that_makes_the_matrix_ill_scaled_2793() {
        // max x0 + 2e9 x1 with x0 + 1e9 x1 <= 4: x1 = 4e-9, objective 8.
        let a = SparseCols::from_csc(vec![0, 1, 2], vec![0, 0], vec![1.0, 1.0]);
        let mut h = PersistentLp::new(a, 1, 2, &[4.0], &[0.0, 0.0], &[1e20, 3.0]);
        let o = SimplexOptions::default();
        assert!((h.solve(&[0.0, -1.0], &o).obj + 3.0).abs() < 1e-9);
        let more = SparseCols::from_csc(vec![0, 1], vec![0], vec![1e9]);
        h.add_cols(&more, &[0.0], &[1e20]).unwrap();
        assert!(h.prob.scaling().is_some(), "the case must rescale");
        let s = h.solve(&[0.0, -1.0, -2e9], &o);
        assert_eq!(s.status, LpStatus::Optimal);
        assert!((s.obj + 8.0).abs() < 1e-7, "{}", s.obj);
    }

    #[test]
    fn columns_that_cannot_enter_at_zero_are_refused_2793() {
        let p = build(5, 8, |_| 1.0);
        let mut h = handle(&p);
        let col = || SparseCols::from_csc(vec![0, 1], vec![0], vec![1.0]);
        let inf = 1e20;
        assert_eq!(
            h.add_cols(&col(), &[-inf], &[inf]),
            Err(AddColsError::NoZeroBound(0))
        );
        assert_eq!(
            h.add_cols(&col(), &[1.0], &[2.0]),
            Err(AddColsError::NoZeroBound(0))
        );
        let bad = SparseCols::from_csc(vec![0, 1], vec![5], vec![1.0]);
        assert_eq!(h.add_cols(&bad, &[0.0], &[1.0]), Err(AddColsError::Shape));
        assert_eq!(h.add_cols(&col(), &[], &[]), Err(AddColsError::Shape));
        let c = vec![1.0; p.n];
        assert_eq!(
            h.solve(&c, &SimplexOptions::default()).status,
            LpStatus::Optimal
        );
        // Nonbasic at the upper bound is the other way in.
        h.add_cols(&col(), &[-inf], &[0.0]).unwrap();
        let mut c = vec![1.0; p.n];
        c.push(0.0);
        assert_eq!(
            h.solve(&c, &SimplexOptions::default()).status,
            LpStatus::Optimal
        );
        assert_eq!(h.counts().1, 1);
    }

    #[test]
    fn a_singular_start_basis_still_reaches_the_optimum_2676() {
        // Columns 0 and 1 are parallel, so the basis {0, 1} is singular.
        let a = SparseCols::from_csc(
            vec![0, 2, 4, 5, 6],
            vec![0, 1, 0, 1, 0, 1],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        );
        let (l, u) = (vec![0.0; 4], vec![5.0, 5.0, 1e20, 1e20]);
        let mut h = PersistentLp::new(a, 2, 4, &[3.0, 5.0], &l, &u);
        h.set_basis(Basis {
            col_status: vec![1, 1, 0, 0],
            basic_vars: vec![0, 1],
            dse: None,
        });
        let s = h.solve(&[-1.0, -1.0, 0.0, 0.0], &SimplexOptions::default());
        assert_eq!(s.status, LpStatus::Optimal);
        assert!((s.obj + 3.0).abs() <= 1e-9);
    }

    /// `p` restricted to the rows `keep` (structural columns first, then those rows'
    /// logicals).
    fn with_rows(p: &Lp, ns: usize, keep: &[usize]) -> Lp {
        let mut new = vec![usize::MAX; p.m];
        keep.iter().enumerate().for_each(|(k, &r)| new[r] = k);
        let (mut cp, mut ri, mut v) = (vec![0usize], Vec::new(), Vec::new());
        let cols: Vec<usize> = (0..ns).chain(keep.iter().map(|r| ns + r)).collect();
        for &j in &cols {
            let (rows, vals) = p.a.col(j);
            for (&r, &x) in rows.iter().zip(vals).filter(|(&r, _)| new[r] != usize::MAX) {
                ri.push(new[r]);
                v.push(x);
            }
            cp.push(ri.len());
        }
        Lp {
            a: SparseCols::from_csc(cp, ri, v),
            m: keep.len(),
            n: cols.len(),
            b: keep.iter().map(|&r| p.b[r]).collect(),
            l: cols.iter().map(|&j| p.l[j]).collect(),
            u: cols.iter().map(|&j| p.u[j]).collect(),
        }
    }

    /// Solve `child` for the costs `c` from `status`, by the warm route only, and check
    /// it against a fresh solve; the completions counted.
    fn from_statuses(child: &Lp, status: &[i8], c: &[f64]) -> u64 {
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let opts = SimplexOptions::default();
        let want = solve_lp_warm_csc(
            child.a.clone(),
            child.m,
            child.n,
            c,
            &child.l,
            &child.u,
            &child.b,
            None,
            &opts,
        );
        reset();
        set_enabled(true);
        let mut h = handle(child);
        assert!(h.set_start_statuses(status));
        let got = h.solve(c, &opts);
        let (done, cold) = (
            counter(Ctr::WarmBasisCompletions),
            counter(Ctr::ColdDualAttempts),
        );
        set_enabled(false);
        assert_eq!(cold, 0, "the start was given up for a cold solve");
        assert_eq!(
            (got.status, want.status),
            (LpStatus::Optimal, LpStatus::Optimal)
        );
        assert!((got.obj - want.obj).abs() <= 1e-7 * (1.0 + want.obj.abs()));
        done
    }

    #[test]
    fn a_start_from_an_lp_with_other_rows_is_completed_2796() {
        let _guard = crate::profile::test_guard();
        let ns = 40;
        let full = build(25, ns, |_| 1.0);
        let cost = |n: usize| -> Vec<f64> {
            let mut c = vec![0.0; n];
            (0..ns).for_each(|j| c[j] = ((7 * j) % 11) as f64 - 5.0);
            c
        };
        let s = handle(&full).solve(&cost(full.n), &SimplexOptions::default());
        assert_eq!(s.status, LpStatus::Optimal);
        let st = &s.basis.col_status;
        let tight: Vec<usize> = (0..full.m).filter(|r| st[ns + r] != BASIC).collect();
        assert!(tight.len() >= 3, "the case needs tight rows");

        // Three tight rows gone: three basic columns too many.
        let keep: Vec<usize> = (0..full.m).filter(|r| !tight[..3].contains(r)).collect();
        let small = with_rows(&full, ns, &keep);
        let mut status = st[..ns].to_vec();
        status.extend(keep.iter().map(|r| st[ns + r]));
        assert_eq!(from_statuses(&small, &status, &cost(small.n)), 1);

        // The same rows back, their logicals marked nonbasic: too few basic columns.
        let s = handle(&small).solve(&cost(small.n), &SimplexOptions::default());
        let mut status = s.basis.col_status[..ns].to_vec();
        status.resize(full.n, AT_LOWER);
        for (k, r) in keep.iter().enumerate() {
            status[ns + r] = s.basis.col_status[ns + k];
        }
        assert_eq!(from_statuses(&full, &status, &cost(full.n)), 1);

        // As the dive does it, new logicals basic: a basis, nothing to complete.
        (0..3).for_each(|k| status[ns + tight[k]] = BASIC);
        assert_eq!(from_statuses(&full, &status, &cost(full.n)), 0);

        assert!(!handle(&full).set_start_statuses(&status[1..]));
    }

    #[test]
    fn a_singular_start_is_completed_not_dropped_2796() {
        let _guard = crate::profile::test_guard();
        let ns = 40;
        let mut p = build(25, ns, |_| 1.0);
        // Column 1 a copy of column 0, both basic.
        let (cp, ri, v) = p.a.raw();
        let (r0, v0) = (ri[..cp[1]].to_vec(), v[..cp[1]].to_vec());
        let mut cols: Vec<(Vec<usize>, Vec<f64>)> = (0..p.n)
            .map(|j| (ri[cp[j]..cp[j + 1]].to_vec(), v[cp[j]..cp[j + 1]].to_vec()))
            .collect();
        cols[1] = (r0, v0);
        let mut cp = vec![0];
        cols.iter()
            .for_each(|c| cp.push(cp[cp.len() - 1] + c.0.len()));
        p.a = SparseCols::from_csc(
            cp,
            cols.iter().flat_map(|c| c.0.clone()).collect(),
            cols.iter().flat_map(|c| c.1.clone()).collect(),
        );
        (0..p.m).for_each(|r| {
            // Column 1 moved, so give every row room for the point it had.
            p.l[ns + r] -= 10.0;
            p.u[ns + r] += 10.0;
        });
        let mut status = vec![AT_LOWER; p.n];
        status[0] = BASIC;
        status[1] = BASIC;
        (2..p.m).for_each(|r| status[ns + r] = BASIC);
        let mut c = vec![0.0; p.n];
        (0..ns).for_each(|j| c[j] = ((7 * j) % 11) as f64 - 5.0);
        assert_eq!(from_statuses(&p, &status, &c), 1);
    }

    #[test]
    fn a_basis_past_its_bounds_is_repaired_by_the_dual_2676() {
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let _guard = crate::profile::test_guard();
        // min x0 + 2 x1, x0 + x1 = 3, x0 <= 2: the basis {x0} has optimal prices
        // (x1's reduced cost is 1) and x0 = 3, past its bound, which is the state
        // drift leaves phase 2 in.
        let a = SparseCols::from_csc(vec![0, 1, 2], vec![0, 0], vec![1.0, 1.0]);
        let mut h = PersistentLp::new(a, 1, 2, &[3.0], &[0.0, 0.0], &[2.0, 5.0]);
        let c = [1.0, 2.0];
        h.prob.set_c(&c);
        let ended = Start::Ended(Basis {
            col_status: vec![1, 0],
            basic_vars: vec![0],
            dse: None,
        });
        reset();
        set_enabled(true);
        let s = h.solve_general(&c, &SimplexOptions::default(), ended);
        let (pivots, cold) = (counter(Ctr::DualPivots), counter(Ctr::ColdDualAttempts));
        set_enabled(false);
        assert_eq!(s.status, LpStatus::Optimal);
        assert!((s.obj - 4.0).abs() <= 1e-9);
        assert!(
            pivots >= 1 && cold == 0,
            "{pivots} dual pivots, {cold} cold solves"
        );
    }

    #[test]
    fn infeasible_and_past_deadline_2676() {
        let mut p = build(25, 40, |_| 1.0);
        let c = vec![1.0; p.n];
        let late = SimplexOptions {
            deadline: Some(Instant::now() - Duration::from_millis(1)),
            ..SimplexOptions::default()
        };
        let mut h = handle(&p);
        assert_eq!(h.solve(&c, &late).status, LpStatus::IterLimit);
        assert_eq!(
            h.solve(&c, &SimplexOptions::default()).status,
            LpStatus::Optimal,
            "usable after a timeout"
        );
        p.l[40] = 1e6; // row 0's activity cannot reach this
        p.u[40] = 2e6;
        let s = handle(&p).solve(&c, &SimplexOptions::default());
        assert_eq!(s.status, LpStatus::Infeasible);
    }

    /// Three rows `a_i x_i - b_i x_{i+1} = 0` with both ends fixed `d` apart from what the
    /// rows allow. Inexact coefficients over columns as wide as 1e10 drown the Farkas
    /// margin in rounding, so no verdict is provable.
    fn inconsistent_chain(d: f64) -> PersistentLp {
        let (a, b) = (
            [4.0 / 3.0, 8.0 / 7.0, 9.0 / 7.0],
            [8.0 / 7.0, 14.0 / 11.0, 5.0 / 3.0],
        );
        let ratio: f64 = a.iter().zip(&b).map(|(a, b)| a / b).product();
        let (mut cp, mut ri, mut v) = (vec![0usize], Vec::new(), Vec::new());
        for j in 0..4 {
            if j > 0 {
                ri.push(j - 1);
                v.push(-b[j - 1]);
            }
            if j < 3 {
                ri.push(j);
                v.push(a[j]);
            }
            cp.push(ri.len());
        }
        for i in 0..3 {
            ri.push(i);
            v.push(1.0);
            cp.push(ri.len());
        }
        let w = 1e10;
        let end = ratio + d;
        let l = [1.0, -w, -w, end, 0.0, 0.0, 0.0];
        let u = [1.0, w, w, end, 0.0, 0.0, 0.0];
        PersistentLp::new(SparseCols::from_csc(cp, ri, v), 3, 7, &[0.0; 3], &l, &u)
    }

    #[test]
    fn a_point_that_misses_the_audit_by_rounding_is_near_not_optimal_2676() {
        let opts = SimplexOptions::default();
        let mut h = inconsistent_chain(3e-6);
        let s = h.solve(&[0.0; 7], &opts);
        assert_eq!(s.status, LpStatus::Numerical, "never a verdict");
        assert!(h.ended_near() && !h.passes_audit(&s));

        for (d, status) in [
            (3e-7, LpStatus::Optimal),
            (8e-6, LpStatus::Numerical),
            (1e-4, LpStatus::Infeasible),
        ] {
            let mut h = inconsistent_chain(d);
            let s = h.solve(&[0.0; 7], &opts);
            assert_eq!(s.status, status, "d = {d}");
            assert!(!h.ended_near(), "d = {d}");
        }
    }

    #[test]
    fn near_covers_bounds_rows_and_non_finite_points_2676() {
        // x0 + x1 = 0, x0 in [0, 1], x1 unbounded.
        let a = SparseCols::from_csc(vec![0, 1, 2], vec![0, 0], vec![1.0, 1.0]);
        let h = PersistentLp::new(a, 1, 2, &[0.0], &[0.0, -1e20], &[1.0, 1e20]);
        assert!(h.is_near(&[0.5, -0.5]));
        assert!(
            h.is_near(&[-9e-6, 9e-6]) && !h.is_near(&[-2e-5, 2e-5]),
            "bound"
        );
        assert!(
            h.is_near(&[0.5, -0.500009]) && !h.is_near(&[0.5, -0.50002]),
            "row"
        );
        assert!(!h.is_near(&[f64::NAN, 0.0]) && !h.is_near(&[0.0]));
    }
}
