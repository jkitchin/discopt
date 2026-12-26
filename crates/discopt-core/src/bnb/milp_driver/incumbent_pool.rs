//! #2770: the incumbents a top-level MILP solve adopted
//! ([`MilpOptions::incumbent_pool`](super::MilpOptions::incumbent_pool)).
//!
//! A caller that solves an auxiliary MILP whose rows are a *relaxation* of its real
//! problem (the L1-nearest-point MILP of `linear_rounding`, over the model's linear
//! rows only) cannot use the MILP's optimum alone: a closer point can violate a row the
//! MILP does not see, while an earlier, worse incumbent satisfies it. Measured on
//! pedigree_ex1058: the starting incumbent satisfies the model's quadratic row, every
//! later one violates it, so the heuristic found a point only when the MILP's time limit
//! stopped it early. The pool hands back every incumbent so the caller can check each.
//!
//! What is recorded. Every strictly improving incumbent the top-level search adopts:
//! the batched search's ([`crate::bnb::tree_manager::TreeManager`]'s incumbent writes,
//! pre-root heuristics included) and the HiGHS-design search's (`accept`, its starting
//! incumbent included). Heuristic sub-MIPs and other nested driver calls record
//! nothing; the parent records their point when it adopts it.
//!
//! Column space. The searches run in the space of the problem they are given: the
//! caller's, or a MILP presolve's reduced problem (and, under HiGHS restarts, a
//! presolve of that). Each presolve opens a frame ([`Frame`]); when its search returns,
//! the frame's points are postsolved with the same `Presolved::postsolve` the final
//! incumbent goes through, verified on the presolve's input rows with the same
//! relative check (`row_form_feasible`, `PRESOLVE_VERIFY_TOL`), and handed to the
//! enclosing frame. A point that fails is dropped and counted, never repaired (the
//! fixed-integer repair LP the final incumbent may get is not run per pool entry).
//! The outermost frame is the caller's structural columns.
//!
//! Finishing ([`PoolArm::finish`]): the objectives are recomputed on the caller's
//! costs as the driver recomputes the final one, the sequence is filtered to strict
//! decrease, and the returned incumbent is made the last entry (entries not worse than
//! it, or equal to it, are dropped first), so the pool and the result never disagree.
//!
//! Bound-neutral by construction: recording only copies points the search already
//! holds. With the option at 0 nothing is armed and every record site is one
//! thread-local test.

use std::cell::RefCell;

use super::{in_sub_mip, INFEAS_SENTINEL, MILP_DEPTH};

/// One column space's adopted incumbents: `(x[..ns], value)` in adoption order.
struct Frame {
    ns: usize,
    entries: Vec<(Vec<f64>, f64)>,
}

struct State {
    cap: usize,
    frames: Vec<Frame>,
    /// Nested scopes whose searches must not record ([`Suspend`]).
    suspended: u32,
    /// Points dropped by a frame's verification.
    dropped: usize,
}

thread_local! {
    static POOL: RefCell<Option<State>> = const { RefCell::new(None) };
    /// Points handed up by closed presolve frames on this thread (the tests' proof
    /// that the postsolve path ran, CLAUDE.md §6).
    #[cfg(test)]
    static MAPPED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Append `(x, v)` to `f` when it improves strictly on the frame's last entry and is a
/// different point; past `cap` entries the last one is replaced, so the frame keeps
/// the first `cap - 1` points and the latest.
fn push_capped(f: &mut Frame, cap: usize, x: Vec<f64>, v: f64) {
    if let Some((lx, lv)) = f.entries.last() {
        if v.partial_cmp(lv) != Some(std::cmp::Ordering::Less) || *lx == x {
            return;
        }
    }
    if f.entries.len() < cap {
        f.entries.push((x, v));
    } else if let Some(last) = f.entries.last_mut() {
        *last = (x, v);
    }
}

/// Whether the calling search is the one the pool records: the top-level search of
/// an armed solve (driver depth 1, not a heuristic sub-MIP, not suspended).
fn recording(st: &State) -> bool {
    st.suspended == 0 && !in_sub_mip() && MILP_DEPTH.with(|d| d.get()) == 1
}

/// Record an incumbent the calling search adopted, `x` in its own column space (at
/// least the current frame's `ns` columns; the rest are slacks and are dropped).
/// A no-op unless a pool is armed and the caller is the top-level search.
pub(crate) fn record(x: &[f64], v: f64) {
    POOL.with(|p| {
        let mut p = p.borrow_mut();
        let Some(st) = p.as_mut() else { return };
        if !recording(st) || !(v.is_finite() && v < INFEAS_SENTINEL - 1.0) {
            return;
        }
        let cap = st.cap;
        let f = st
            .frames
            .last_mut()
            .expect("incumbent pool: armed with no frame");
        assert!(
            x.len() >= f.ns,
            "incumbent pool: a {}-column point recorded in a {}-column frame",
            x.len(),
            f.ns
        );
        push_capped(f, cap, x[..f.ns].to_vec(), v);
    });
}

/// Whether a pool is armed on this thread.
pub(super) fn armed() -> bool {
    POOL.with(|p| p.borrow().is_some())
}

/// Arms the pool for one top-level solve and disarms it on drop (every early return
/// and an unwinding panic included).
pub(super) struct PoolArm {
    _priv: (),
}

impl PoolArm {
    /// Arm a pool of at most `cap` points over the caller's `ns` structural columns.
    /// `None` when `cap == 0`, or when this is not a top-level solve, or a pool is
    /// already armed (an enclosing solve owns it).
    pub(super) fn arm(cap: usize, ns: usize) -> Option<Self> {
        if cap == 0 || in_sub_mip() || MILP_DEPTH.with(|d| d.get()) != 0 || armed() {
            return None;
        }
        POOL.with(|p| {
            *p.borrow_mut() = Some(State {
                cap,
                frames: vec![Frame {
                    ns,
                    entries: Vec::new(),
                }],
                suspended: 0,
                dropped: 0,
            })
        });
        Some(PoolArm { _priv: () })
    }

    /// Disarm and return the pool for a solve that returned `result` (its `x` and
    /// reported objective, `None` without an incumbent), and the dropped count.
    /// Objectives are recomputed as `c[..ns] . x + obj_const` when the slack columns
    /// carry no cost (the driver's own rule for the value it reports), else the
    /// recorded value is kept.
    pub(super) fn finish(
        self,
        c: &[f64],
        ns: usize,
        obj_const: f64,
        result: Option<(&[f64], f64)>,
    ) -> (Vec<(Vec<f64>, f64)>, usize) {
        let st = POOL
            .with(|p| p.borrow_mut().take())
            .expect("incumbent pool: disarmed before finish");
        assert_eq!(
            st.frames.len(),
            1,
            "incumbent pool: a presolve frame was left open"
        );
        let cap = st.cap;
        let frame = st.frames.into_iter().next().expect("one frame");
        assert_eq!(frame.ns, ns, "incumbent pool: frame over the wrong columns");
        let recompute = c.len() >= ns && c[ns..].iter().all(|&v| v == 0.0);
        let value = |x: &[f64], v: f64| {
            if recompute {
                x.iter().zip(&c[..ns]).map(|(a, b)| a * b).sum::<f64>() + obj_const
            } else {
                v
            }
        };
        let mut out = Frame {
            ns,
            entries: Vec::new(),
        };
        for (x, v) in frame.entries {
            let v = value(&x, v);
            // Strict decrease only, without the cap's replacement (the frame already
            // applied it): a recomputed value can tie or reorder.
            if out
                .entries
                .last()
                .is_none_or(|(lx, lv)| v < *lv && *lx != x)
            {
                out.entries.push((x, v));
            }
        }
        // No incumbent returned (an unbounded verdict reports no point): no pool, so
        // the pool never holds a point the result does not stand behind.
        let Some((rx, robj)) = result else {
            return (Vec::new(), st.dropped);
        };
        {
            let rx = &rx[..ns.min(rx.len())];
            let close = |x: &[f64]| {
                x.len() == rx.len()
                    && x.iter()
                        .zip(rx)
                        .all(|(a, b)| (a - b).abs() <= 1e-9 * (1.0 + b.abs()))
            };
            out.entries.retain(|(x, v)| *v > robj && !close(x));
            push_capped(&mut out, cap, rx.to_vec(), robj);
            debug_assert!(out.entries.last().is_some_and(|(x, _)| x == rx));
        }
        (out.entries, st.dropped)
    }
}

impl Drop for PoolArm {
    fn drop(&mut self) {
        POOL.with(|p| *p.borrow_mut() = None);
    }
}

/// A presolve's frame: opened before its reduced search, closed after it with the
/// points mapped back to the presolve's input columns ([`Self::close`]).
pub(super) struct PresolveFrame {
    open: bool,
}

impl PresolveFrame {
    /// Open a frame over the reduced problem's `k` structural columns. Inert (and
    /// `close` returns nothing) when no pool is armed, or when this presolve is not
    /// on the top-level solve's path (a heuristic sub-MIP's).
    pub(super) fn open(k: usize) -> Self {
        let open = POOL.with(|p| {
            let mut p = p.borrow_mut();
            let Some(st) = p.as_mut() else { return false };
            if st.suspended > 0 || in_sub_mip() || MILP_DEPTH.with(|d| d.get()) != 0 {
                return false;
            }
            st.frames.push(Frame {
                ns: k,
                entries: Vec::new(),
            });
            true
        });
        PresolveFrame { open }
    }

    /// Close the frame: each point is mapped by `map` (postsolve) and kept when
    /// `verify` accepts the mapped point; kept points are handed to the enclosing
    /// frame in order, under its strict-improvement rule.
    pub(super) fn close(
        mut self,
        map: impl Fn(&[f64]) -> Vec<f64>,
        verify: impl Fn(&[f64]) -> bool,
    ) {
        if !self.open {
            return;
        }
        self.open = false;
        let entries = POOL.with(|p| {
            let mut p = p.borrow_mut();
            let st = p.as_mut().expect("incumbent pool: disarmed inside a frame");
            st.frames
                .pop()
                .expect("incumbent pool: frame stack")
                .entries
        });
        // Map and verify outside the borrow: neither touches the pool, but keep the
        // borrow short regardless.
        #[cfg(test)]
        MAPPED.with(|c| c.set(c.get() + entries.len()));
        let mut kept = Vec::with_capacity(entries.len());
        let mut dropped = 0usize;
        for (x, v) in entries {
            let y = map(&x);
            if verify(&y) {
                kept.push((y, v));
            } else {
                dropped += 1;
            }
        }
        POOL.with(|p| {
            let mut p = p.borrow_mut();
            let st = p.as_mut().expect("incumbent pool: disarmed inside a frame");
            st.dropped += dropped;
            let cap = st.cap;
            let parent = st
                .frames
                .last_mut()
                .expect("incumbent pool: no parent frame");
            for (y, v) in kept {
                assert!(
                    y.len() >= parent.ns,
                    "incumbent pool: postsolved point shorter than its frame"
                );
                let y = y[..parent.ns].to_vec();
                push_capped(parent, cap, y, v);
            }
        });
    }
}

impl Drop for PresolveFrame {
    /// A frame not closed (an early return, or a panic) is discarded: its points are
    /// in a column space no enclosing frame can read.
    fn drop(&mut self) {
        if self.open {
            POOL.with(|p| {
                if let Some(st) = p.borrow_mut().as_mut() {
                    st.frames.pop();
                }
            });
        }
    }
}

/// Suspends recording for a driver call on the top-level path that is not the
/// caller's search (the zero-objective feasibility search of `settle_unbounded`).
pub(super) struct Suspend;

impl Suspend {
    pub(super) fn enter() -> Self {
        POOL.with(|p| {
            if let Some(st) = p.borrow_mut().as_mut() {
                st.suspended += 1;
            }
        });
        Suspend
    }
}

impl Drop for Suspend {
    fn drop(&mut self) {
        POOL.with(|p| {
            if let Some(st) = p.borrow_mut().as_mut() {
                st.suspended = st.suspended.saturating_sub(1);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::{solve_milp_hooked, MilpOptions, MilpResult, MilpStatus, INF};
    use crate::bnb::pool::SelectionStrategy;
    use crate::lp::simplex::sparse::SparseCols;
    use crate::lp::simplex::SimplexOptions;

    /// A 4-row, 24-column 0-1 multi-knapsack `min -v x s.t. W x + s = cap, s >= 0`,
    /// from a fixed LCG, in the driver's working form (one slack per row).
    struct Knap {
        csc: SparseCols,
        w: Vec<Vec<f64>>,
        cap: Vec<f64>,
        c: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
        m: usize,
        n: usize,
        ns: usize,
    }

    /// `fix`: column 0 fixed at 1 (`l = u = 1`), a reduction MILP presolve makes, so
    /// a presolved solve's points come back through postsolve.
    fn knap(fix: bool) -> Knap {
        let (ns, m) = (24usize, 4usize);
        let mut s: u64 = 0x2770_2770;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % 1000) as f64 / 1000.0
        };
        let w: Vec<Vec<f64>> = (0..m)
            .map(|_| (0..ns).map(|_| (5.0 + 20.0 * next()).round()).collect())
            .collect();
        let v: Vec<f64> = (0..ns).map(|j| w[0][j] + (10.0 * next()).round()).collect();
        let cap: Vec<f64> = w
            .iter()
            .map(|r| (0.35 * r.iter().sum::<f64>()).round())
            .collect();
        let n = ns + m;
        let (mut cp, mut ri, mut rv) = (vec![0usize], Vec::new(), Vec::new());
        for j in 0..ns {
            for (i, row) in w.iter().enumerate() {
                ri.push(i);
                rv.push(row[j]);
            }
            cp.push(ri.len());
        }
        for i in 0..m {
            ri.push(i);
            rv.push(1.0);
            cp.push(ri.len());
        }
        let mut c: Vec<f64> = v.iter().map(|x| -x).collect();
        c.resize(n, 0.0);
        let mut l = vec![0.0; n];
        if fix {
            l[0] = 1.0;
        }
        let mut u = vec![1.0; ns];
        u.resize(n, INF);
        Knap {
            csc: SparseCols::from_csc(cp, ri, rv),
            w,
            cap,
            c,
            l,
            u,
            m,
            n,
            ns,
        }
    }

    fn opts(k: &Knap, pool: usize) -> MilpOptions {
        MilpOptions {
            n_struct: k.ns,
            integer_cols: (0..k.ns).collect(),
            implied_int_cols: Vec::new(),
            max_stall_nodes: 0,
            max_leaves: 0,
            max_improving_sols: 0,
            incumbent_pool: pool,
            max_work: None,
            max_nodes: 100_000,
            max_open_nodes: None,
            time_limit_s: None,
            stall_time_s: None,
            selection: SelectionStrategy::BestFirst,
            branch_rule: crate::bnb::branching::BranchRule::Reliability,
            rel_gap_max_abs: false,
            gap_obj_offset: 0.0,
            bound_hook: None,
            bound_hook_every: 1,
            orbitopes: None,
            symmetry: None,
            convex_terms: None,
            extend_no_incumbent_s: None,
            gap_tol: 1e-9,
            abs_gap_tol: None,
            root_cuts: 16,
            cut_rounds: 3,
            restart_rounds: None,
            gmi_cuts: true,
            cmir_cuts: false,
            cut_select: true,
            node_cuts: true,
            max_pool_cuts: 500,
            heuristics: true,
            presolve: true,
            strong_branch: true,
            node_propagation: true,
            reduced_cost_fixing: true,
            sb_max_cands: 8,
            sb_node_budget: 1024,
            initial_incumbent: None,
            objective_cutoff: None,
            node_hook_rounds: 0,
            node_hook_cut_cap: 0,
            root_cut_time_s: None,
            root_cut_noinc_time_s: None,
            relaxable_rows: None,
            caller_rechecks_points: false,
            presolve_infeasible_claim: false,
            batched_search: false,
            tree_threads: 1,
            root_cut_prune: true,
            simplex: SimplexOptions::default(),
        }
    }

    fn solve(k: &Knap, o: &MilpOptions) -> MilpResult {
        solve_milp_hooked(
            k.csc.clone(),
            k.m,
            k.n,
            &k.c,
            &k.l,
            &k.u,
            &k.cap,
            0.0,
            o,
            None,
        )
    }

    /// Checks every pool invariant against the caller's problem and returns the number
    /// of assertions made (CLAUDE.md §6).
    fn check_pool(k: &Knap, res: &MilpResult) -> usize {
        let mut checks = 0;
        let pool = &res.incumbent_pool;
        assert!(
            !pool.is_empty(),
            "an incumbent was returned but the pool is empty"
        );
        for (i, (x, v)) in pool.iter().enumerate() {
            assert_eq!(
                x.len(),
                k.ns,
                "entry {i} is not over the structural columns"
            );
            for (j, &xj) in x.iter().enumerate() {
                assert!(
                    xj >= k.l[j] - 1e-9 && xj <= k.u[j] + 1e-9,
                    "entry {i} col {j} out of box"
                );
                assert!(
                    (xj - xj.round()).abs() <= 1e-6,
                    "entry {i} col {j} fractional"
                );
                checks += 2;
            }
            for (r, row) in k.w.iter().enumerate() {
                let act: f64 = row.iter().zip(x).map(|(a, b)| a * b).sum();
                assert!(act <= k.cap[r] + 1e-6, "entry {i} violates row {r}: {act}");
                checks += 1;
            }
            let cv: f64 = k.c[..k.ns].iter().zip(x).map(|(a, b)| a * b).sum();
            assert!(
                (cv - v).abs() <= 1e-9 * (1.0 + v.abs()),
                "entry {i} misvalued"
            );
            checks += 1;
            if i > 0 {
                assert!(
                    *v < pool[i - 1].1,
                    "objectives not strictly decreasing at {i}"
                );
                checks += 1;
            }
        }
        let (lx, lv) = pool.last().unwrap();
        assert_eq!(lx, &res.x, "the last pool entry is not the returned point");
        assert_eq!(
            *lv, res.obj,
            "the last pool entry is not the returned value"
        );
        checks + 2
    }

    /// Pool off is the solve as it was, and pool on changes nothing but the pool
    /// (bound-neutral: status, point, value, bound, nodes and iterations bit-identical).
    /// Pool on: every entry is feasible for the caller's rows, box and integrality,
    /// values strictly decrease, and the last is the returned point. Over presolve on
    /// and off and with the heuristics on and off.
    #[test]
    fn pool_is_bound_neutral_and_feasible_2770() {
        let k = knap(true);
        let mut checks = 0;
        let mut multi = 0;
        for presolve in [true, false] {
            for heuristics in [true, false] {
                let mut off = opts(&k, 0);
                off.presolve = presolve;
                off.heuristics = heuristics;
                let mut on = off.clone();
                on.incumbent_pool = 64;
                let r0 = solve(&k, &off);
                let mapped0 = super::MAPPED.with(|c| c.get());
                let r1 = solve(&k, &on);
                let mapped = super::MAPPED.with(|c| c.get()) - mapped0;
                eprintln!(
                    "presolve={presolve} heuristics={heuristics}: pool {} (dropped {}), \
                     {mapped} postsolved, nodes {}",
                    r1.incumbent_pool.len(),
                    r1.incumbent_pool_dropped,
                    r1.nodes
                );
                if presolve {
                    // MILP presolve reduces this model, so the search's points reach
                    // the caller's space through a presolve frame.
                    assert!(mapped > 0, "no point went through postsolve");
                    checks += 1;
                } else {
                    assert_eq!(mapped, 0);
                }
                assert!(r0.incumbent_pool.is_empty() && r0.incumbent_pool_dropped == 0);
                assert_eq!(r0.status, MilpStatus::Optimal);
                assert_eq!(r0.status, r1.status);
                assert_eq!(r0.x, r1.x);
                assert_eq!(r0.obj.to_bits(), r1.obj.to_bits());
                assert_eq!(r0.bound.to_bits(), r1.bound.to_bits());
                assert_eq!(r0.nodes, r1.nodes);
                assert_eq!(r0.lp_iters, r1.lp_iters);
                checks += 7 + check_pool(&k, &r1);
                if r1.incumbent_pool.len() >= 2 {
                    multi += 1;
                }
            }
        }
        assert!(
            multi > 0,
            "no configuration adopted two incumbents: the test is vacuous"
        );
        eprintln!("pool_is_bound_neutral_and_feasible_2770: {checks} checks, {multi} multi");
        assert!(checks > 0);
    }

    /// The driver's starting incumbent is the pool's first entry: a seeded `x = 0`
    /// (feasible, value 0) is adopted before the search and recorded, then improved.
    /// With a cap of 2 the pool keeps that first point and the last.
    #[test]
    fn pool_starts_with_the_starting_incumbent_2770() {
        let k = knap(false);
        let mut checks = 0;
        for cap in [64usize, 2] {
            let mut o = opts(&k, cap);
            o.initial_incumbent = Some(vec![0.0; k.ns]);
            let r = solve(&k, &o);
            assert_eq!(r.status, MilpStatus::Optimal);
            checks += check_pool(&k, &r);
            let (x0, v0) = &r.incumbent_pool[0];
            assert!(x0.iter().all(|&v| v == 0.0), "first entry is not the seed");
            assert_eq!(*v0, 0.0);
            assert!(r.incumbent_pool.len() >= 2 && r.incumbent_pool.len() <= cap);
            checks += 3;
        }
        // Cap 1: only the returned point.
        let mut o = opts(&k, 1);
        o.initial_incumbent = Some(vec![0.0; k.ns]);
        let r = solve(&k, &o);
        assert_eq!(r.incumbent_pool.len(), 1);
        checks += 1 + check_pool(&k, &r);
        eprintln!("pool_starts_with_the_starting_incumbent_2770: {checks} checks");
        assert!(checks > 0);
    }

    /// The push rule: strict improvement only, a repeated point is not re-recorded,
    /// and past the cap the last slot is replaced (first `cap - 1` kept).
    #[test]
    fn push_capped_keeps_first_and_last_2770() {
        let mut f = super::Frame {
            ns: 1,
            entries: Vec::new(),
        };
        for (x, v) in [
            (5.0, 5.0),
            (4.0, 5.0),
            (4.0, 4.0),
            (4.0, 3.0),
            (3.0, 2.0),
            (2.0, 1.0),
        ] {
            super::push_capped(&mut f, 3, vec![x], v);
        }
        let got: Vec<(f64, f64)> = f.entries.iter().map(|(x, v)| (x[0], *v)).collect();
        assert_eq!(got, vec![(5.0, 5.0), (4.0, 4.0), (2.0, 1.0)]);
    }
}
