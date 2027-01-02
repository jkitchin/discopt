//! Solve a nonconvex MINLP to a global certificate with no Python (#2610).
//!
//! [`solve_spatial`] is the whole chain: tighten the declared box (FBBT), build the
//! kernel's input ([`build_spatial_spec`]), tighten the box again with the best known
//! point ([`tighten_root`]), search it ([`solve_spatial_tree_watched`]) and judge every point the search wants to
//! adopt on the model itself ([`PointCheck`]). It covers what the builder covers
//! (products, quotients, powers, the functions of `MathFunc`) and refuses the rest by name.
//!
//! Feasible points come from the search's own LPs and, in [`solve_spatial_with`],
//! from a [`LocalSolver`] started at them (the `discopt-solver` crate supplies
//! POUNCE). A run may still end with a valid bound and no point. None of the Python
//! reformulations are here.
//!
//! What a status promises. `Optimal`: `x` passes the check and no feasible point is
//! better than `bound`, which is within the gap of `objective`. `Infeasible`: the
//! search proved every region empty. Every other status still reports a valid
//! `bound`, and an `x` that passed the check if there is one.

use crate::bnb::complement::{self, Pair};
use crate::bnb::feas_jump::feasibility_jump_rows;
use crate::bnb::lp_dive::LpDive;
use crate::bnb::neighborhoods;
use crate::bnb::nonconvex_pump::nonconvex_pump;
use crate::bnb::obj_floor::box_floor;
use crate::bnb::point_check::{
    declared_bounds, operands, CheckedPoint, Completion, PointCheck, Region,
};
use crate::bnb::pump::pump;
use crate::bnb::root_cuts;
use crate::bnb::root_tighten::{root_tighten_enabled, tighten_root_within};
use crate::bnb::search_memory::{KeptTree, Record, SearchMemory, Shape};
use crate::bnb::spatial_build::{
    build_spatial_spec, domain_box, var_leaf, BuildRefusal, RefusalKind,
};
use crate::bnb::spatial_kernel::{attach_form_row_ranges, solve_spatial_node, SpatialKernelSpec};
use crate::bnb::spatial_tree::{
    gap_closed, solve_spatial_tree_recorded, solve_spatial_tree_watched, FloorHook, FloorHookReply,
    IncumbentPrice, Known, LnsHook, LnsHookCall, PlungeRule, PrimalHook, RegionFn,
    SpatialTreeConfig, TreeProgress, TreeStatus, WatchFn, NO_SIDE,
};
use crate::bnb::{flows, poly_cuts, relaxation_milp, sides, slp};
use crate::caller_cuts::Asking;
use crate::clock::{budget, is_deterministic, stage_end, Instant};
use crate::debug::{self, within};
use crate::expr::{ConstraintSense, ExprId, ModelRepr, ObjectiveSense, VarType};
use crate::lp::simplex::dual::{kernel_dse_exact_start, kernel_perturb_first_default};
use crate::lp::simplex::{LpStatus, SimplexOptions};
use crate::presolve::extract_linear_rows;
use crate::presolve::fbbt::{
    any_empty_beyond, fbbt_from_until, fbbt_until, nodes_visited, Interval,
};
use crate::presolve::nl_dive::{nl_dive, NlDiveOptions};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// The infinity of the LP.
const LP_INF: f64 = 1e20;

/// FBBT sweeps and convergence tolerance for the root box.
const FBBT_SWEEPS: usize = 20;
const FBBT_TOL: f64 = 1e-8;
/// A box FBBT leaves crossed by no more than this (relative) is rounding, not a
/// proof that the model is infeasible.
const CROSSED_TOL: f64 = 1e-6;
/// Memory the open nodes may hold (`DISCOPT_FRONTIER_MEMORY_MB`'s default).
const FRONTIER_BYTES: usize = 2048 << 20;

/// Most work of one [`LocalSolver`] call, and most time, where the work is not what it is
/// taken for. A call has `LOCAL_ITERATIONS_LEAST` even if they are more work than that: of
/// 2763 calls that found a point, 69% needed no more, and one that ends before it can find any
/// is lost (#2928).
const LOCAL_CALL_WORK: u64 = 3 * SECOND / 2;
const LOCAL_CALL_MAX: Duration = Duration::from_secs(3);
const LOCAL_ITERATIONS_LEAST: usize = 50;
/// Most time the root tightening may take.
const TIGHTEN_MAX: Duration = Duration::from_secs(20);
/// Calls that may improve nothing before they are rationed, enough for the ones before the
/// search and one in it, and their share of all work after that (#2827). The same in time, for
/// the same reason as above.
const LOCAL_FREE_CALLS: u64 = 2;
/// Most halvings of the free work of calls that find no better point.
const MOST_HALVINGS: u32 = 5;
/// How near the best value a local optimum is taken for the same one, relative.
const SAME_VALUE: f64 = 1e-6;
const LOCAL_SHARE: f64 = 0.1;
const LOCAL_FREE: Duration = Duration::from_secs(4);
const LOCAL_TIME_SHARE: f64 = 0.27;
/// Iterations of one call. Of 275 calls on 74 models, the 22 that went on past this took 62%
/// of the time and none gave a better point (#2928). One that needs them all gives the next
/// ones twice as many, up to `LOCAL_ITERATIONS_MAX`.
const LOCAL_ITERATIONS: usize = 300;
const LOCAL_ITERATIONS_MAX: usize = 2400;
/// Work is counted in the entries the factorizations of the LPs touch, with this much for a
/// node and for an iteration of the local solver, and `*_SIZE` more per node of the model's
/// expressions. A second had about so much on 46 models, by a factor of 0.3 to 1.7, and an
/// iteration on 55, the middle one by 1.1. Where the clock shared out the time, the same solve
/// ended with another point each time, and one with a longer time limit with a worse one (#2928).
const SECOND: u64 = 100_000_000;
const NODE: u64 = 30_000;
const NODE_SIZE: u64 = 75;
const ITERATION: u64 = 20_000;
const ITERATION_SIZE: u64 = 100;
/// Work of fixing the integers for one local solve, the propagation sweeps after each batch of
/// them, and what these are per node of an expression they evaluate, and per node of the model
/// for each batch: 170 ns on the 18 of 75 models where it takes longest, by a factor of 0.7 to
/// 1.6. By the clock, a machine that stood still for half a second lost the point.
const FIX_WORK: u64 = SECOND;
const FIX_SWEEPS: usize = 3;
const FIX_NODE: u64 = 17;
/// Time, and share of the time limit, to look for a first point where the search has
/// none after `HUNT_AFTER` of its time, or `HUNT_AT` if that is sooner. Looking before
/// the search costs the models that find one in it (§261).
const HUNT_AFTER: f64 = 0.25;
const HUNT_AT: Duration = Duration::from_secs(10);
const HUNT_MAX: Duration = Duration::from_secs(10);

const HUNT_SHARE: f64 = 0.15;
/// Share of the time, `HUNT_MAX` at most, in which the first local solve goes on before the
/// search where it was stopped without a point. The bounds are tightened with a point, so one
/// before the search is worth more: with this share a pooling model ended at 5,430 where the
/// later looks alone gave 4,242 (#2981).
const FIRST_SHARE: f64 = 0.1;
/// And of [`LocalSearch::by_sides`], before that. The second is for its first point: on the
/// largest pooling models that is one linear program of 2 s, with half of 30 s left.
const SIDES_SHARE: f64 = 0.2;
const SIDES_FIRST: f64 = 0.4;
/// Where the first local solve has a point, it has as long as that one took, at least this.
const SIDES_LEAST: Duration = Duration::from_millis(50);
/// How long it goes on during the search, against the time since the last look for a point. Of
/// nine large pooling models the same two had a point after 60 s with 1 as with this; the bounds
/// were up to 0.4% looser than without any of it, and up to 0.2% with this.
const TURN_SHARE: f64 = 0.5;
/// Part of the time left after it that the dive through the relaxation's linear programs has
/// ([`LocalSearch::dive_relaxation`]).
const DIVE_SHARE: f64 = 0.7;
/// The second look, where the first and the search found none: when, in shares of the time
/// limit, and its share of the time that is left then. Without a time limit there is none.
const HUNT_AGAIN: f64 = 0.5;
const HUNT_AGAIN_SHARE: f64 = 0.7;
/// The MILP of the relaxation comes when the first look does. Its time: at most this share of
/// what is left, and this many times what is gone, so that no model that the tree nearly has
/// waits long for it. If that was too little, it is tried again after this many times as much
/// of the tree.
const MILP_SHARE: f64 = 0.25;
const MILP_GONE: f64 = 2.0;
const MILP_REST: f64 = 4.0;
/// The time for points near those of the MILP, as a share of its own, and the least.
const MILP_NEAR: f64 = 0.5;
const MILP_NEAR_MIN: Duration = Duration::from_secs(1);
/// Work, nodes and most time of one search near the best point.
const NEAR_WORK: u64 = SECOND;
const NEAR_NODES: usize = 200;
const NEAR_MAX: Duration = Duration::from_secs(5);
/// The share of the work for all of them, which each one that finds nothing better halves.
/// The clock only ends them past `NEAR_TIME` of the time, where the work is not what it is
/// taken for.
const NEAR_SHARE: f64 = 0.1;
const NEAR_TIME: f64 = 0.4;
/// Nodes from one time this is looked at to the next, besides those where a local solve found
/// nothing: they are the 1st, 2nd, 4th, 8th and so on.
const NEAR_EVERY: usize = 25;
/// Least time, or work, before the first, and least share of the integers one of them fixes.
const NEAR_AFTER: Duration = Duration::from_secs(1);
const NEAR_AFTER_WORK: u64 = SECOND / 2;
const NEAR_FIXED: f64 = 0.3;
/// Share of the integers fixed where the relaxation does not say which.
const NEAR_RANDOM: f64 = 0.6;
/// Boxes of a dive given to the local solver, as `heuristics.nl_dive` does.
const DIVE_LEAVES: usize = 8;
/// Kinds of parts of the box near the best point, and how many points are compared.
const NEAR_KINDS: usize = 6;
const NEAR_LAST: usize = 3;
/// Half the width a variable of a cover is left, relative: held at one value, rounding in
/// the propagation refutes values that are feasible (`_FIX_REL_WIDTH`, #2492).
const COVER_WIDTH: f64 = 1e-7;
/// Most assignments of the integers that are all tried.
const ASSIGNMENTS: usize = 64;
/// What moving a point onto its rows may cost, relative, for it to count as it is where a
/// smaller gap is asked for: the absolute gap of the default.
const MOVE_COST: f64 = 1e-6;
/// The largest miss of a term or a row, relative, of a point that is nearly feasible
/// (`_NATIVE_HOOK_NEAR_TOL`, #2894).
const NEAR_TOL: f64 = 1e-2;
/// How far from the nearer side of a complementarity row a local solve may end without a
/// second one on that side: well inside the tolerance the row is judged with.
const PAIR_TOL: f64 = 1e-7;
/// The room the complementarity rows of a model have in one local solve after another, each
/// from the point of the one before (Scholtes 2001). Without room `x_i x_j <= 0` has no
/// interior, and an interior-point solver ends anywhere in it (§287). The last is the model as
/// it is, from the start: it finds points where the others, too close together, do not.
const PAIR_ROOM: [f64; 5] = [1e-2, 1e-4, 1e-6, 1e-8, 0.0];
/// How many of them come before the first solve on the sides of the rows. Later ones follow
/// only where that one did not converge.
const PAIR_ROOM_ONLY: usize = 1;
/// The first of them where the rows that are clear, whose smaller column is at most the share
/// `PAIR_CLEAR` of the other, keep that side: which one is right for a row that is not depends
/// on the others. On `pack-comp1c-8` of MacMPEC no solve on all sides converged, and with 43 of
/// the 49 rows fixed the point was exact.
const PAIR_ROOM_CLEAR: usize = 3;
const PAIR_CLEAR: f64 = 0.1;
/// The least iterations of each of these solves: one of 700 to 3,900 columns that is stopped
/// at `LOCAL_ITERATIONS_LEAST` ends too far away for the next.
const PAIR_ITERATIONS_LEAST: usize = 200;
/// How far from 0 a start of the caller's is at most where it leaves a column of such a model
/// open: propagation gives some of them ends like 3e20, whose middle is no start.
const PAIR_REACH: f64 = 10.0;
/// The most time one call may have for all its solves, and half of what is left.
const PAIR_CALL_MAX: Duration = Duration::from_secs(60);
/// The gap above which the search plunges, and the share of it a child may have used:
/// `_KERNEL_PLUNGE_KWARGS` (#2892).
const PLUNGE_GAP: f64 = 1e-3;
const PLUNGE_QUOT: f64 = 0.25;
/// Local solves of a continuous model from points spread over its box.
const MAX_STARTS: usize = 20;
/// The iterations and the work of them before the search, where the middle of the box led to
/// no point, and their share of the time.
const FEW_STARTS_ITERATIONS: usize = 300;
const FEW_STARTS_WORK: u64 = SECOND / 2;
const FEW_STARTS_SHARE: f64 = 0.1;

/// How long one call of a [`LocalSolver`] may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Effort {
    /// By the clock, about.
    pub time: Duration,
    /// In iterations, `None` for the solver's own limit.
    pub iterations: Option<usize>,
}

impl Effort {
    /// What is left of it for the next of the solves that began at `begun`.
    fn since(self, begun: Instant) -> Self {
        Effort {
            time: self.time.saturating_sub(begun.elapsed()),
            ..self
        }
    }
}

/// `DISCOPT_SIDES_BESIDE_POINT` (default ON, `=0` opts out): [`LocalSearch::by_sides`] also where
/// the first local solve has a point. Of 450 random pooling models 36 took more than one node,
/// and now 17 (performance-plan section 304).
fn sides_beside_point_enabled() -> bool {
    match std::env::var("DISCOPT_SIDES_BESIDE_POINT") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
    }
}

impl From<Duration> for Effort {
    fn from(time: Duration) -> Self {
        Effort {
            time,
            iterations: None,
        }
    }
}

/// Where a [`LocalSolver`] stood when the end of its [`Effort`] stopped it, to go on from.
#[derive(Clone, Debug, PartialEq)]
pub struct Paused {
    /// The point.
    pub x: Vec<f64>,
    /// The multipliers of the constraints there, as the solver counts them.
    pub rows: Vec<f64>,
    /// Those of the lower bounds of the variables.
    pub lower: Vec<f64>,
    /// Those of the upper bounds.
    pub upper: Vec<f64>,
    /// The barrier parameter.
    pub barrier: f64,
}

/// Finds a feasible point near a start.
///
/// The answer is not trusted: [`solve_spatial_with`] checks it on the model and drops
/// it when it fails, so any point is a valid answer.
pub trait LocalSolver {
    /// Minimise the model's objective (in its own sense) over its constraints and the
    /// box `lo <= x <= hi`, from `x0` inside it, with that much `effort`. Integer variables
    /// come fixed, `lo == hi`, except in calls made before the search, whose answer
    /// only says where to fix them. An absent bound is infinite.
    fn solve(&mut self, x0: &[f64], lo: &[f64], hi: &[f64], effort: Effort) -> Option<Vec<f64>>;

    /// [`Self::solve`] from a point that nearly satisfies the constraints, whose nearest
    /// solution is wanted and not another one far away.
    fn solve_near(
        &mut self,
        x0: &[f64],
        lo: &[f64],
        hi: &[f64],
        effort: Effort,
    ) -> Option<Vec<f64>> {
        self.solve(x0, lo, hi, effort)
    }

    /// [`Self::solve`] with `room` in each complementarity row `min(x_i, x_j) = 0`: its columns
    /// only need `x_i x_j <= room`. Its answer is a start for the next call. A solver that has
    /// no way to say so solves the model as it is, as here.
    fn solve_with_room(
        &mut self,
        x0: &[f64],
        (lo, hi): (&[f64], &[f64]),
        _room: f64,
        effort: Effort,
    ) -> Option<Vec<f64>> {
        self.solve(x0, lo, hi, effort)
    }

    /// The point of the constraints of `model`, the one this solver is for, and of the box
    /// whose variables `at` are nearest to `to`, by the sum of the squares. Its answer only
    /// steers a search. `None`, as here, where there is none.
    fn nearest(
        &mut self,
        _model: &ModelRepr,
        _x0: &[f64],
        _to: (&[usize], &[f64]),
        _box: (&[f64], &[f64]),
        _effort: Effort,
    ) -> Option<Vec<f64>> {
        None
    }

    /// Where the last call stood if the end of its effort stopped it; `None` where it ended by
    /// itself, and where the solver cannot go on from there, as here.
    fn paused(&mut self) -> Option<Paused> {
        None
    }

    /// Go on with a call that was [`Self::paused`], in the same box, as if it had not been
    /// stopped. Its answer is one of [`Self::solve`].
    fn resume(
        &mut self,
        from: &Paused,
        lo: &[f64],
        hi: &[f64],
        effort: Effort,
    ) -> Option<Vec<f64>> {
        self.solve(&from.x, lo, hi, effort)
    }

    /// Iterations of all calls so far.
    fn iterations(&self) -> usize {
        0
    }

    /// The change of the objective, as it is minimised, per unit of each variable's bounds
    /// at the solution of the last call; `None` where it did not converge. They only
    /// steer a search.
    fn reduced_costs(&mut self) -> Option<Vec<f64>> {
        None
    }

    /// The multipliers of the constraints there, for `minimise f + sum multiplier * body`;
    /// `None` as for [`Self::reduced_costs`], and after it.
    fn multipliers(&mut self) -> Option<Vec<f64>> {
        None
    }

    /// The second derivatives of the Lagrangian at the solution of the last call, each pair
    /// of variables once; `None` where that did not converge, and after
    /// [`Self::reduced_costs`]. They only steer a search.
    fn curvature(&mut self) -> Option<Vec<(usize, usize, f64)>> {
        None
    }
}

type Teller = dyn Fn(&Standing) + Send + Sync;

/// Receives the log, one line per call, without a line end.
#[derive(Clone)]
pub struct Log {
    lines: Arc<dyn Fn(&str) + Send + Sync>,
    standing: Option<Arc<Teller>>,
}

/// Where a search stands, in the model's own objective.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Standing {
    /// Nodes taken up.
    pub nodes: usize,
    /// Nodes that wait.
    pub open: usize,
    /// No point is better than this. Infinite where nothing is proved.
    pub bound: f64,
    /// The best value so far.
    pub best: Option<f64>,
}

impl Log {
    /// Send every line to `f`.
    pub fn new(f: impl Fn(&str) + Send + Sync + 'static) -> Self {
        Log {
            lines: Arc::new(f),
            standing: None,
        }
    }

    /// Send where a search stands to `f`, at every node, instead of a line now and then.
    pub fn with_standing(mut self, f: impl Fn(&Standing) + Send + Sync + 'static) -> Self {
        self.standing = Some(Arc::new(f));
        self
    }

    /// Write one line.
    pub fn line(&self, text: &str) {
        (self.lines)(text)
    }
}

impl fmt::Debug for Log {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Log")
    }
}

/// The caller's own way to a feasible point, asked once by the spatial search, late and
/// only while it has none.
#[derive(Clone)]
pub struct PointFinder(Arc<Finds>);

type Finds = dyn Fn() -> Option<Vec<f64>> + Send + Sync;

impl PointFinder {
    /// Ask `f`. It ends by itself. Its point has one value per scalar variable; it counts
    /// if the model accepts it.
    pub fn new(f: impl Fn() -> Option<Vec<f64>> + Send + Sync + 'static) -> Self {
        PointFinder(Arc::new(f))
    }

    /// Its point.
    pub fn ask(&self) -> Option<Vec<f64>> {
        (self.0)()
    }

    /// The finder for a model whose points are `to` of this one's.
    pub fn then(&self, to: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static) -> Self {
        let own = self.clone();
        PointFinder::new(move || own.ask().map(|x| to(&x)))
    }
}

/// Whether the objective has no end, asked by the spatial search where it has no bound: at its
/// root and, [`When::Late`], after its first nodes. On a yes the search ends,
/// [`SolveStatus::Unresolved`], and who gave this has the answer.
#[derive(Clone)]
pub struct AskedForEnd(Arc<Asks>);

type Asks = dyn Fn(When) -> bool + Send + Sync;

/// When the search asks [`SolveOptions::no_end`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum When {
    /// The relaxation has no bound on the whole box. It may have one after a few splits.
    Root,
    /// It has none after the first nodes either.
    Late,
}

impl AskedForEnd {
    /// Ask `f`. It ends by itself.
    pub fn new(f: impl Fn(When) -> bool + Send + Sync + 'static) -> Self {
        AskedForEnd(Arc::new(f))
    }

    /// Its answer.
    pub fn ask(&self, when: When) -> bool {
        (self.0)(when)
    }
}

impl fmt::Debug for AskedForEnd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AskedForEnd")
    }
}

impl fmt::Debug for PointFinder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PointFinder")
    }
}

/// What a [`PointJudge`] says of a point.
#[derive(Clone, Debug)]
pub enum PointVerdict {
    /// It is one.
    Keep,
    /// It is none, and no row says so.
    Refuse,
    /// It breaks a row `a x >= b` that every solution keeps, one of these.
    Breaks(Vec<(Vec<(usize, f64)>, f64)>),
}

/// The caller's word on every point that the model accepts, before it counts (#2610). The bound
/// is then one of the points that are left. Only the linear and the spatial search ask, and of
/// the ways around them that the solver crate knows only those that keep every solution.
#[derive(Clone)]
pub struct PointJudge {
    whole: bool,
    says: Arc<Says>,
}

type Says = dyn Fn(&[f64], Option<f64>) -> PointVerdict + Send + Sync;

impl PointJudge {
    /// Ask `f`, with the values of the variables and of any columns a rewriting put after them,
    /// and the objective there if it is known. `whole`: the integer variables are all that `f`
    /// looks at, as there are no others.
    pub fn new(
        whole: bool,
        f: impl Fn(&[f64], Option<f64>) -> PointVerdict + Send + Sync + 'static,
    ) -> Self {
        PointJudge {
            whole,
            says: Arc::new(f),
        }
    }

    /// What is said of `x`, where the objective is `value`.
    pub fn ask(&self, x: &[f64], value: Option<f64>) -> PointVerdict {
        (self.says)(x, value)
    }

    /// Whether `x` counts.
    pub fn keeps(&self, x: &[f64], value: Option<f64>) -> bool {
        matches!(self.ask(x, value), PointVerdict::Keep)
    }

    /// Whether what is said of a point holds for all with its values of the integers.
    pub fn is_whole(&self) -> bool {
        self.whole
    }
}

impl fmt::Debug for PointJudge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PointJudge")
    }
}

/// Watches one search for its caller: logs its progress and answers whether to stop.
/// Lines come at nodes 1, 2, 4, 8, ... and at every new best objective, all in the
/// model's own objective.
pub struct Monitor {
    log: Option<Log>,
    interrupt: Option<Arc<AtomicBool>>,
    next: usize,
    best: Option<f64>,
}

impl Monitor {
    /// The monitor `opts` asks for.
    pub fn new(opts: &SolveOptions) -> Self {
        Monitor {
            log: opts.log.clone(),
            interrupt: opts.interrupt.clone(),
            next: 1,
            best: None,
        }
    }

    /// Whether there is anything to watch for.
    pub fn is_idle(&self) -> bool {
        self.log.is_none() && self.interrupt.is_none()
    }

    /// Report where the search stands; `true` when the caller asked it to stop.
    pub fn step(&mut self, nodes: usize, open: usize, bound: f64, best: Option<f64>) -> bool {
        if let Some(log) = &self.log {
            if let Some(standing) = &log.standing {
                standing(&Standing {
                    nodes,
                    open,
                    bound,
                    best,
                });
            } else if best != self.best || nodes >= self.next {
                let best = best.map_or("-".into(), |v| format!("{v:.9e}"));
                log.line(&format!(
                    "node {nodes} open {open} bound {bound:.9e} best {best}"
                ));
                self.next = (nodes + 1).next_power_of_two();
            }
            self.best = best;
        }
        interrupted(&self.interrupt)
    }
}

fn interrupted(flag: &Option<Arc<AtomicBool>>) -> bool {
    flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
}

/// When a solve first had a point. A caller that wants to know keeps a clone of what it puts
/// in [`SolveOptions::first_point`].
///
/// The searches of a rewritten model note their points too, so an answer without a point says
/// that none of them was one of the caller's. A linear search reports from time to time, and
/// its first point may be a little older than this says.
#[derive(Clone, Debug, Default)]
pub struct FirstPoint(Arc<OnceLock<Instant>>);

impl FirstPoint {
    /// There is a point now.
    pub fn note(&self) {
        self.0.get_or_init(Instant::now);
    }

    /// When there first was one.
    pub fn at(&self) -> Option<Instant> {
        self.0.get().copied()
    }
}

/// Limits, tolerances and inputs of [`solve_spatial`].
#[derive(Clone, Debug)]
pub struct SolveOptions {
    /// Wall-clock limit for the whole call.
    pub time_limit: Option<Duration>,
    /// Relative optimality gap.
    pub rel_gap: f64,
    /// Absolute optimality gap; closing either one is enough.
    pub abs_gap: f64,
    /// Node limit.
    pub max_nodes: usize,
    /// Threads of the tree search of a linear model and of the MILPs a convex one is solved
    /// by, 0 for one per CPU and at most four.
    /// The search is the same on every run with one number and differs between two.
    /// Every other search is serial and does not read this.
    pub threads: usize,
    /// Keep all of the solve on one thread (#3029): every tree is searched by one, whatever
    /// `threads` says, and no factorization of the local solver starts a thread pool. The
    /// factors have the same bits either way, so beside `threads = 1` this changes the time and
    /// the memory of a solve and not its path.
    pub one_thread: bool,
    /// A point to start from, one value per scalar variable, NaN where none is given.
    /// A complete one the model accepts is the first incumbent. Any other only says
    /// where the local solver starts, with the given integers fixed. It is a hint: no
    /// answer rests on it.
    pub start: Option<Vec<f64>>,
    /// Where the spatial search asks for a point when it finds none itself.
    pub finder: Option<PointFinder>,
    /// Asked by the spatial search when it finds no bound.
    pub no_end: Option<AskedForEnd>,
    /// Asked about every point before it counts.
    pub judge: Option<PointJudge>,
    /// Told of the first point.
    pub first_point: Option<FirstPoint>,
    /// Setting this to `true` ends the search at its next node with
    /// [`SolveStatus::Interrupted`].
    pub interrupt: Option<Arc<AtomicBool>>,
    /// Receives the progress of the search.
    pub log: Option<Log>,
    /// Options of the local NLP solver, by its own names. This crate has none, and
    /// leaves them to the [`LocalSolver`]'s owner.
    pub local_options: Vec<(String, String)>,
    /// `time_limit` ends one of several tries and is not the caller's, who gave none: the
    /// spatial search then does not weigh its work against the time left. nvs13 had 15 or
    /// 17 nodes by how fast the machine was that moment.
    /// With a limit of the caller's it does, so its nodes can depend on the machine.
    pub trial: bool,
    /// `solve(deterministic=True)`: the search is a function of the model and these options,
    /// not of how fast the machine is. Every budget of a stage that a share of the time or a
    /// number of seconds would set ends on a count of work instead ([`crate::clock::budget`]);
    /// `time_limit` still ends the whole search on the clock, and only a search it ends can
    /// differ from another. Searches are serial under it.
    pub deterministic: bool,
    /// Rows of the model stand for a condition where an integer switches them on, and points
    /// are judged by the condition ([`PointCheck::switched`]).
    pub switched: bool,
    /// A point counts where the steps onto its rows bring it although they still gain
    /// ([`PointCheck::on_the_way`]). For a search after one that ended on a point whose value
    /// the move takes away (#2999).
    pub on_the_way: bool,
    /// Columns that others determine. The spatial search judges its points with these at the
    /// values that this gives them. For [`Self::start`] and [`Self::finder`] too.
    pub completion: Option<Completion>,
    /// Another method takes the model if this one refuses it, as in `Model.solve()` of the
    /// Python package. The spatial search then refuses a model with a term past the infinity
    /// of the LP, `1 / (1e-30 (1 + x^2))`, whose bound does not move however long it runs.
    pub others_follow: bool,
    /// Methods that are off by default.
    pub extra: Extra,
    /// What the last solve left for this one, and where this one leaves its own. `None`
    /// keeps nothing.
    pub memory: Option<SearchMemory>,
}

/// Methods that change the search of a nonlinear model for better or worse (#2610). What is
/// proved holds with any of them; `docs/dev/rust-crate-gap-analysis.md` has what was
/// measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extra {
    /// Bounds from whole rows before the search ([`crate::bnb::pattern_bounds`]).
    pub pattern_bounds: bool,
    /// The same bounds, only for a model of the spatial search that propagation leaves with
    /// an open side, and only if they close one. On by default (#2925): without them
    /// `ex8_5_1` to `ex8_5_6` of MINLPLib have no bound at any node
    /// (`docs/dev/performance-plan.md`, section 274). Read by the solver crate.
    pub open_sides: bool,
    /// Proofs of convexity by the Hessian and for rows that are convex as sets
    /// ([`crate::bnb::curvature`]).
    pub curvature: bool,
    /// Tangents of the parts of a function of a sum, in the convex method. On by default: it
    /// proves 24 instead of 13 of the 24 `cvxnonsep` models of MINLPLib in 20 s, and did no
    /// harm elsewhere (`docs/dev/rust-crate-gap-analysis.md`, section 5).
    pub split: bool,
    /// Tangents of convex rows and cuts from slices of a variable, before the spatial tree.
    pub root_cuts: bool,
    /// Signomial programs in the logarithms of their variables. Read by the solver crate.
    pub log_space: bool,
    /// A local search wherever the relaxation's point is nearly feasible and better than the
    /// best known, from there ([`SpatialTreeConfig::hook_near_tol`], #2894), and that point
    /// itself where the model accepts it. Without it the spatial tree searches at nodes 1, 2,
    /// 4, 8, ... alone. On by default, as in the search this one replaced (#2925).
    pub near_points: bool,
    /// One child of a node is searched next while the gap is wide ([`PlungeRule`], #2892). Off
    /// by default: it finds better points on some models, but the bound at the limit is worse on
    /// more, and `lip` of MINLPLib loses its proof at 10 s (`docs/dev/performance-plan.md`,
    /// section 274).
    pub plunge: bool,
    /// The search has a smaller model, with what follows from rows and bounds put in
    /// ([`crate::presolve::shrink`], #2953). Read by the solver crate.
    pub shrink: bool,
    /// Where a model with integers has no point after the first look for one, a dive through
    /// the relaxation's linear programs ([`crate::bnb::lp_dive`], #2953).
    pub lp_dive: bool,
    /// The relaxation with its integers as a MILP, during the search, for its bound and for
    /// points near its own ([`crate::bnb::relaxation_milp`], #2894, #2953).
    pub relaxation_milp: bool,
    /// A nonconvex model whose objective and rows grow with a power of a factor on its
    /// variables is solved on the faces of its box (`docs/dev/performance-plan.md`, section
    /// 311). Read by the solver crate.
    pub faces: bool,
    /// A quadratic model that is given in polar coordinates, or has parts that 0/1 variables
    /// switch on, is tried with semidefinite relaxations, and a continuous one that is not solved soon
    /// with one (`docs/dev/performance/3053-relaxation-amid.md`, `docs/dev/performance-plan.md`,
    /// section 312). Read by the solver crate.
    pub semidefinite: bool,
    /// A model with equations that only one side of is convex, the side that the objective
    /// presses on, is tried with a bound from the multipliers of its best point
    /// (`docs/dev/performance-plan.md`, section 315). Read by the solver crate.
    pub one_sided: bool,
    /// A continuous model in which one variable only sets the scale of others, such as a time step,
    /// is tried without it, with a bound from the multipliers of its best point
    /// (`docs/dev/performance/3042-time-step.md`). Read by the solver crate.
    pub timestep: bool,
    /// A model that is a chain of stages with linear states for given controls, one control each and
    /// few numbers between two stages, gets its bound by dynamic programming
    /// (`docs/dev/performance/3042-stages.md`). Read by the solver crate.
    pub stages: bool,
    /// Positive variables that stand in products with each other get ends for their ratios too, and from
    /// these narrower ends of their own (`docs/dev/performance/3042-ratios.md`). Read by the
    /// solver crate.
    pub ratios: bool,
    /// A continuous quadratic model in which no product joins more than two variables is tried with
    /// one local solve and the exact least value of its Lagrangian
    /// (`docs/dev/performance/3049-pairs.md`). Read by the solver crate.
    pub pairs: bool,
    /// A model whose cost weighs a running sum by what one row adds up, such as the height of a
    /// chain by its length, gets its bound from a table over one number
    /// (`docs/dev/performance/3049-running-sums.md`). Read by the solver crate.
    pub running_sums: bool,
    /// A continuous model of at most 400 variables is tried with one local solve and a matrix that
    /// shows whether any point of the box can be better
    /// (`docs/dev/performance/3049-second-order.md`). Read by the solver crate.
    pub second_order: bool,
    /// Write the concentrations of a mixing network as shares of its supplies. Read by the solver
    /// crate. Off: it is being measured.
    pub mixing: bool,
    /// Look for points by LPs where the products of a model have two sides. Read by the solver
    /// crate. Off: it is being measured.
    pub two_sided: bool,
    /// Bound points on a sphere that keep apart or repel each other by a polynomial that is positive
    /// on it (`docs/dev/performance/3053-sphere.md`). Read by the solver crate.
    pub sphere: bool,
    /// Bound a network of stirred tanks by the best that a row of as many could make
    /// (`docs/dev/performance/3053-tanks.md`). Read by the solver crate.
    pub tanks: bool,
    /// A model in few variables with many terms in a row by a tree that bounds each row by its
    /// Taylor polynomial (`docs/dev/performance/3053-whole-rows.md`). Read by the solver crate.
    pub whole_rows: bool,
    /// Facilities whose distance is a sum over the coordinates are on the grid of its kinks, which
    /// leaves a linear program in integers (`docs/dev/performance/3053-places.md`). Read by the solver crate.
    pub places: bool,
    /// A model of sums of functions of one variable in layers, with few inputs, such as a trained network of
    /// splines, by a tree over the inputs (`docs/dev/performance/3053-layers.md`). Read by the solver crate.
    pub layers: bool,
    /// An order of things whose cost depends on what lies between what, such as a layout in one row, by one
    /// small semidefinite matrix for each thing (`docs/dev/performance/3053-orders.md`). Read by the solver crate.
    pub orders: bool,
    /// Quadratic functions of 0/1 variables that meet only near ones, by overlapping strips of the
    /// graph that are solved exactly (`docs/dev/performance/3053-strips.md`). Read by the solver crate.
    pub strips: bool,
    /// Quadratic assignment: things that each get a place of their own, by one small assignment problem for
    /// each choice (`docs/dev/performance/3053-assignments.md`). Read by the solver crate.
    pub assignments: bool,
    /// Nonlinear parts in whole numbers that meet only in sums, such as cutting patterns and how often each
    /// is run, by the list of their points (`docs/dev/performance/3053-lists.md`). Read by the solver crate.
    pub lists: bool,
    /// Facilities to open and customers who share out what they want among them at a cost that is a square, by
    /// a tree over the facilities alone (`docs/dev/performance/3053-facilities.md`). Read by the solver crate.
    pub facilities: bool,
    /// A dense convex square part as a sum of squares with a column each, in a model with integers
    /// (`docs/dev/performance/3053-dense-squares.md`). Read by the solver crate.
    pub dense_squares: bool,
}

impl Default for Extra {
    fn default() -> Self {
        Extra {
            pattern_bounds: false,
            open_sides: true,
            curvature: false,
            split: true,
            root_cuts: false,
            log_space: false,
            near_points: true,
            plunge: false,
            shrink: true,
            lp_dive: true,
            relaxation_milp: true,
            faces: true,
            semidefinite: true,
            one_sided: true,
            timestep: true,
            stages: true,
            ratios: true,
            pairs: true,
            running_sums: true,
            second_order: true,
            mixing: false,
            two_sided: false,
            sphere: true,
            tanks: true,
            whole_rows: true,
            places: true,
            layers: true,
            orders: true,
            strips: true,
            assignments: true,
            lists: true,
            facilities: true,
            dense_squares: true,
        }
    }
}

impl Extra {
    /// The names of the methods, as options of the solver crate.
    pub const NAMES: [&'static str; 33] = [
        "pattern_bounds",
        "open_sides",
        "curvature",
        "split_terms",
        "root_cuts",
        "log_space",
        "near_points",
        "plunge",
        "shrink",
        "lp_dive",
        "relaxation_milp",
        "faces",
        "semidefinite",
        "one_sided",
        "timestep",
        "stages",
        "ratios",
        "pairs",
        "running_sums",
        "second_order",
        "mixing",
        "two_sided",
        "sphere",
        "tanks",
        "whole_rows",
        "places",
        "layers",
        "orders",
        "strips",
        "assignments",
        "lists",
        "facilities",
        "dense_squares",
    ];

    /// The switch of the method called `name`.
    pub fn switch(&mut self, name: &str) -> Option<&mut bool> {
        match name {
            "pattern_bounds" => Some(&mut self.pattern_bounds),
            "open_sides" => Some(&mut self.open_sides),
            "curvature" => Some(&mut self.curvature),
            "split_terms" => Some(&mut self.split),
            "root_cuts" => Some(&mut self.root_cuts),
            "log_space" => Some(&mut self.log_space),
            "near_points" => Some(&mut self.near_points),
            "plunge" => Some(&mut self.plunge),
            "shrink" => Some(&mut self.shrink),
            "lp_dive" => Some(&mut self.lp_dive),
            "relaxation_milp" => Some(&mut self.relaxation_milp),
            "faces" => Some(&mut self.faces),
            "semidefinite" => Some(&mut self.semidefinite),
            "one_sided" => Some(&mut self.one_sided),
            "timestep" => Some(&mut self.timestep),
            "stages" => Some(&mut self.stages),
            "ratios" => Some(&mut self.ratios),
            "pairs" => Some(&mut self.pairs),
            "running_sums" => Some(&mut self.running_sums),
            "second_order" => Some(&mut self.second_order),
            "mixing" => Some(&mut self.mixing),
            "two_sided" => Some(&mut self.two_sided),
            "sphere" => Some(&mut self.sphere),
            "tanks" => Some(&mut self.tanks),
            "whole_rows" => Some(&mut self.whole_rows),
            "places" => Some(&mut self.places),
            "layers" => Some(&mut self.layers),
            "orders" => Some(&mut self.orders),
            "strips" => Some(&mut self.strips),
            "assignments" => Some(&mut self.assignments),
            "lists" => Some(&mut self.lists),
            "facilities" => Some(&mut self.facilities),
            "dense_squares" => Some(&mut self.dense_squares),
            _ => None,
        }
    }
}

/// Most threads taken when the caller names no number.
const AUTO_THREADS: usize = 4;

impl SolveOptions {
    /// What holds on this thread, and on those it starts, during a solve with these options:
    /// [`crate::clock::determine`] and [`crate::parallel::one_thread`].
    pub fn scope(&self) -> (crate::clock::Determined, crate::parallel::OneThread) {
        (
            crate::clock::determine(self.deterministic, self.time_limit),
            crate::parallel::one_thread(self.one_thread),
        )
    }

    /// The number that [`Self::threads`] stands for here.
    pub fn tree_threads(&self) -> usize {
        if self.one_thread || crate::parallel::is_one_thread() {
            return 1;
        }
        if self.deterministic || crate::clock::is_deterministic() {
            return 1; // the order of a parallel tree depends on the machine
        }
        match self.threads {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get().min(AUTO_THREADS)),
            n => n,
        }
    }
}

impl Default for SolveOptions {
    fn default() -> Self {
        SolveOptions {
            time_limit: None,
            rel_gap: 1e-4,
            abs_gap: 1e-6,
            max_nodes: usize::MAX,
            threads: 0,
            one_thread: false,
            start: None,
            finder: None,
            no_end: None,
            judge: None,
            first_point: None,
            interrupt: None,
            log: None,
            local_options: Vec::new(),
            trial: false,
            deterministic: false,
            switched: false,
            on_the_way: false,
            completion: None,
            others_follow: false,
            extra: Extra::default(),
            memory: None,
        }
    }
}

/// How a solve ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveStatus {
    /// `x` is feasible and within the gap of the global optimum.
    Optimal,
    /// The model has no feasible point.
    Infeasible,
    /// The objective improves without end: `x` is feasible and an exactly verified
    /// ray leads from it. The search for nonlinear models never claims this.
    Unbounded,
    /// An exactly verified ray would improve the objective without end from any
    /// feasible point, but none was found. Only for linear models too.
    InfeasibleOrUnbounded,
    /// The time limit came first.
    TimeLimit,
    /// The node or open-node limit came first.
    NodeLimit,
    /// The caller's interrupt flag came first.
    Interrupted,
    /// The search ran out of regions it could split without closing the gap, or its point is
    /// worth more than any bound it could prove.
    Unresolved,
    /// A point from a local search alone ([`first_point`]); nothing is claimed about others.
    Feasible,
}

impl SolveStatus {
    /// A stable identifier for reports.
    pub fn name(self) -> &'static str {
        match self {
            SolveStatus::Optimal => "optimal",
            SolveStatus::Infeasible => "infeasible",
            SolveStatus::Unbounded => "unbounded",
            SolveStatus::InfeasibleOrUnbounded => "infeasible_or_unbounded",
            SolveStatus::TimeLimit => "time_limit",
            SolveStatus::NodeLimit => "node_limit",
            SolveStatus::Interrupted => "interrupted",
            SolveStatus::Unresolved => "unresolved",
            SolveStatus::Feasible => "feasible",
        }
    }
}

/// Which algorithm gave an answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveMethod {
    /// The MILP engine, for a linear model (the `discopt-solver` crate).
    Linear,
    /// Spatial branch and bound, for any model.
    Spatial,
    /// A MILP with tangent cuts, for a model proven convex
    /// ([`crate::bnb::convex_solve`]).
    Convex,
    /// A [`LocalSolver`] alone ([`first_point`]).
    Local,
    /// Elimination or fixing signs, for a polynomial over 0/1 variables without constraints
    /// (the `discopt-solver` crate).
    Boolean,
    /// DIRECT, which evaluates points only (the `discopt-solver` crate).
    Direct,
    /// A search with a function fitted to the points so far (the `discopt-solver` crate).
    Surrogate,
    /// Benders or Dantzig-Wolfe decomposition (the `discopt-solver` crate).
    Decomposition,
    /// MILPs over ever finer pieces of the nonlinear terms (the `discopt-solver` crate).
    Pieces,
    /// None: what an earlier solve proved still holds (the `discopt-solver` crate).
    Kept,
    /// The multipliers of a relaxation and a local solve (the `discopt-solver` crate).
    Relaxation,
}

impl SolveMethod {
    /// A stable identifier for reports.
    pub fn name(self) -> &'static str {
        match self {
            SolveMethod::Linear => "linear",
            SolveMethod::Spatial => "spatial",
            SolveMethod::Convex => "convex",
            SolveMethod::Local => "local",
            SolveMethod::Boolean => "boolean",
            SolveMethod::Direct => "direct",
            SolveMethod::Surrogate => "surrogate",
            SolveMethod::Decomposition => "decomposition",
            SolveMethod::Pieces => "pieces",
            SolveMethod::Kept => "kept",
            SolveMethod::Relaxation => "relaxation",
        }
    }
}

/// The answer of [`solve_spatial`], in the model's own objective.
#[derive(Clone, Debug)]
pub struct Solution {
    /// The algorithm that ended the solve.
    pub method: SolveMethod,
    /// How the solve ended.
    pub status: SolveStatus,
    /// The best point found, integers rounded; it passed [`PointCheck`].
    pub x: Option<Vec<f64>>,
    /// The model's objective at `x`.
    pub objective: Option<f64>,
    /// No feasible point is better than this. `None` when nothing is known.
    pub bound: Option<f64>,
    /// Nodes processed.
    pub nodes: usize,
    /// Points the search offered that fail the model's own constraints.
    pub rejected_points: usize,
    /// Calls made to the [`LocalSolver`], and how many of them gave a better point.
    pub local_calls: usize,
    /// See [`Self::local_calls`].
    pub local_improvements: usize,
    /// Iterations of the [`LocalSolver`] in all its calls.
    pub local_iterations: usize,
    /// Points that passed the check and were the best so far, a start among them. The
    /// MILP engine keeps its own, and only what it ends with counts here.
    pub solutions: usize,
    /// The bound before the first branch, where the method keeps it.
    pub root_bound: Option<f64>,
    /// When `root_bound` was known. Read it by [`Self::root_time`]: what withdraws the bound
    /// leaves this.
    pub root_at: Option<Instant>,
    /// How the MILP engine proved that a linear model has no point: `"presolve"`, `"root"`
    /// or `"tree_exhausted"`.
    pub infeasible_how: Option<&'static str>,
    /// A method that called the model infeasible, against a point that passed [`PointCheck`].
    /// The answer is withdrawn. Unless the point only passes by a tolerance, the proof was wrong.
    pub refuted: Option<SolveMethod>,
    /// #1296: the spatial search accepted a point whose value lies below a bound it proved for
    /// a region that holds the point, so one of its bounds was wrong. It proves nothing then:
    /// `status` is no better than a point's, and `bound` and `root_bound` are `None`.
    pub bound_contradicted: bool,
    /// What a reader of `status` should know beside it, in a sentence.
    pub warning: Option<&'static str>,
}

impl Solution {
    /// The time from `began` until [`Self::root_bound`] was known, `None` without one.
    pub fn root_time(&self, began: Instant) -> Option<Duration> {
        self.root_bound
            .and(self.root_at)
            .map(|at| at.duration_since(began))
    }
}

/// How often the box of one refused choice of the integers is split in a row, and how many
/// nodes that choice gets in all. On models of MINLPLib, with callers who look at the integers
/// and with callers who look at the others, 4 splits without the second limit ran into the
/// time in 15 of 23 cases. 100 nodes found no better points than 30, and one split found
/// worse ones than two.
const REFUSED_SPLITS: usize = 2;
const REFUSED_NODES: usize = 30;

/// A [`PointJudge`] and the points it refused.
///
/// Where a refused point is as good as the bound of a box, the bound says no more: only a
/// solution elsewhere in the box can. What the caller has against a point is often in its
/// integers, and then no split of the other columns ends. So the integers are split first,
/// until the box is of that point's integers alone, and such boxes get a few nodes. Then they
/// are closed with the bound they have.
pub(super) struct Judged {
    judge: PointJudge,
    /// The points with their internal values, the best one first.
    refused: Vec<(f64, Vec<f64>)>,
    /// By the integers of a refused point.
    choices: HashMap<Vec<i64>, Refused>,
    /// The least bound that a box was closed with. The search proves no more than that.
    closed_at: f64,
}

/// What was done for one choice of the integers.
#[derive(Default)]
struct Refused {
    nodes: usize,
    /// The boxes that were split.
    split: Vec<Vec<(f64, f64)>>,
}

impl Judged {
    pub(super) fn new(judge: PointJudge) -> Self {
        Judged {
            judge,
            refused: Vec::new(),
            choices: HashMap::new(),
            closed_at: f64::INFINITY,
        }
    }

    fn refused(&mut self, value: f64, x: Vec<f64>) {
        let from = self.refused.partition_point(|p| p.0 < value);
        let same = self.refused[from..].iter().take_while(|p| p.0 == value);
        if !same.into_iter().any(|p| p.1 == x) {
            self.refused.insert(from, (value, x));
        }
    }

    /// What to do with the box `ends`, whose bound is `bound`.
    fn known(
        &mut self,
        ends: &[(f64, f64)],
        is_int: &[bool],
        bound: f64,
        config: &SpatialTreeConfig,
    ) -> Option<Known> {
        if self.judge.is_whole() || self.refused.is_empty() {
            return None; // where all are integers, the box of one point is found to be empty
        }
        let integers = || (0..ends.len()).filter(|&j| is_int[j]);
        let free = integers().find(|&j| ends[j].0 < ends[j].1);
        let key: Vec<i64> = integers().map(|j| ends[j].0 as i64).collect();
        if let (None, Some(choice)) = (free, self.choices.get_mut(&key)) {
            choice.nodes += 1;
            if choice.nodes > REFUSED_NODES && bound >= self.closed_at {
                return Some(Known::Enough);
            }
        }

        // The refused points of the box that are as good as its bound.
        let below = |p: &(f64, Vec<f64>)| p.0 < bound && !gap_closed(p.0, bound, config);
        let from = self.refused.partition_point(below);
        let inside = |x: &[f64]| x.iter().zip(ends).all(|(x, e)| e.0 <= *x && *x <= e.1);
        let (_, x) = self.refused[from..]
            .iter()
            .take_while(|p| p.0 <= bound || gap_closed(bound, p.0, config))
            .find(|p| inside(&p.1))?;
        if let Some(j) = free {
            let side = if x[j] < ends[j].1 { 0.5 } else { -0.5 };
            return Some(Known::Split(j, x[j] + side));
        }
        let choice = self.choices.entry(key).or_default();
        let around = |b: &&Vec<(f64, f64)>| {
            let mut both = b.iter().zip(ends);
            both.all(|(b, e)| b.0 <= e.0 && e.1 <= b.1)
        };
        if choice.split.iter().filter(around).count() >= REFUSED_SPLITS {
            self.closed_at = self.closed_at.min(bound);
            return Some(Known::Enough);
        }
        choice.split.push(ends.to_vec());
        None
    }
}

/// How well a tidy point keeps the rows and bounds: a tenth of what is allowed.
const TIDY: f64 = 1e-7;

/// Judges every point on the model itself and keeps the best one.
pub(super) struct Points<'a> {
    pub(super) check: PointCheck<'a>,
    pub(super) best: Option<CheckedPoint>,
    /// The best that keeps every row and bound to [`TIDY`].
    pub(super) tidy: Option<CheckedPoint>,
    /// How many points have been `best`.
    pub(super) count: usize,
    /// `internal = sign * objective - offset`, the kernel's minimise units.
    pub(super) sign: f64,
    pub(super) offset: f64,
    /// Asked about a point before it is `best`.
    pub(super) judge: Option<Judged>,
    /// Told when there is a first one.
    pub(super) first: Option<FirstPoint>,
    /// The gap that ends the search, relative and absolute.
    pub(super) gap: (f64, f64),
}

impl Points<'_> {
    /// Say that there is a point, if there is one.
    pub(super) fn note(&self) {
        let Some(best) = &self.best else { return };
        if let Some(first) = &self.first {
            first.note();
        }
        debug::found(best.objective, &best.x);
    }

    /// The internal value of the best point.
    pub(super) fn value(&self) -> Option<f64> {
        let best = self.best.as_ref()?;
        Some(self.sign * best.objective - self.offset)
    }

    /// The internal value of `x` if the model accepts it, which is not kept.
    fn value_of(&mut self, x: &[f64]) -> Option<f64> {
        let p = self.check.check(x).ok()?;
        Some(self.sign * p.objective - self.offset)
    }

    /// The internal value of `x` if the model accepts it, and it is kept if it is the best.
    /// A point that would be is first moved onto the rows it misses within the tolerance
    /// ([`PointCheck::cleaned`]), and counts with the value it has there. Where that does not
    /// succeed it counts as it is.
    ///
    /// So it does too where a gap below the tolerance is asked for and the move costs more
    /// than the gap and less than the tolerance: the tree keeps its rows to a tolerance as
    /// well, and its bound would not come that near.
    pub(super) fn offer(&mut self, x: &[f64]) -> Option<f64> {
        self.offer_checked(x, false)
    }

    /// [`Self::offer`], but not of a point that would count as it is and could be moved. It is
    /// better than any point that keeps the rows, so nothing found beside it would replace it.
    fn offer_moved(&mut self, x: &[f64]) -> Option<f64> {
        self.offer_checked(x, true)
    }

    fn offer_checked(&mut self, x: &[f64], moved: bool) -> Option<f64> {
        let mut p = self.check.check(x).ok()?;
        let sign = self.sign;
        let best = self.best.as_ref().map(|b| sign * b.objective);
        let better = |p: &CheckedPoint| best.is_none_or(|b| sign * p.objective < b);
        if better(&p) {
            if let Some(clean) = self.check.cleaned(&p) {
                if self.judge.is_none() {
                    self.note_tidy(&clean);
                }
                let size = p.objective.abs();
                let gap = self.gap.1.max(self.gap.0 * size);
                let cost = sign * (clean.objective - p.objective);
                if cost <= gap || cost > MOVE_COST * size.max(1.0) {
                    p = clean;
                } else if moved {
                    return None;
                }
            }
        }
        if better(&p) {
            if let Some(judge) = &mut self.judge {
                if !judge.judge.keeps(&p.x, Some(p.objective)) {
                    judge.refused(sign * p.objective - self.offset, p.x);
                    return None;
                }
            }
        }
        // One that is not the best was not asked about.
        if self.judge.is_none() || better(&p) {
            self.note_tidy(&p);
        }
        let value = sign * p.objective - self.offset;
        if better(&p) {
            self.best = Some(p);
            self.count += 1;
            self.note();
        }
        Some(value)
    }

    /// Keep `p` as the tidy point if it is one and the best of them.
    fn note_tidy(&mut self, p: &CheckedPoint) {
        let worse = |b: &CheckedPoint| self.sign * p.objective < self.sign * b.objective;
        if p.excess <= TIDY && self.tidy.as_ref().is_none_or(worse) {
            self.tidy = Some(p.clone());
        }
    }

    /// Put the tidy point in the place of a better one that owes its lead to a tolerance, if
    /// `closed` holds for its internal value: both are optimal then.
    pub(super) fn settle(&mut self, closed: impl Fn(f64) -> bool) {
        let held = self.best.as_ref().is_some_and(|b| b.excess > TIDY);
        let value = |p: &CheckedPoint| self.sign * p.objective - self.offset;
        if held && self.tidy.as_ref().is_some_and(|p| closed(value(p))) {
            self.best = self.tidy.take();
        }
    }
}

/// A local solve that the end of its effort stopped, in the box `lo..hi`.
struct Unfinished {
    at: Paused,
    lo: Vec<f64>,
    hi: Vec<f64>,
    /// How many it has had.
    iterations: usize,
}

/// Decides when the [`LocalSolver`] runs and from where.
pub(super) struct LocalSearch<'a, S: LocalSolver + ?Sized = dyn LocalSolver + 'a> {
    model: &'a ModelRepr,
    pub(super) solver: &'a mut S,
    lo: Vec<f64>,
    hi: Vec<f64>,
    integer: Vec<bool>,
    /// [`complement::pairs`] of the model.
    pairs: Vec<Pair>,
    /// Whether a local solve goes [`Self::through_room`]: before the search. It forgets the
    /// point it starts from, so in the search every node would give the same one.
    room: bool,
    deadline: Option<Instant>,
    started: Instant,
    /// The caller's time limit under [`crate::clock::determine`], whose shares then follow from
    /// it rather than from when this began.
    pub(super) limit: Option<Duration>,
    /// Time in all calls, and time and work in those since the last that improved.
    spent: Duration,
    fruitless: Duration,
    fruitless_work: u64,
    /// Calls since the last better point that came back to the best value there is.
    repeats: u32,
    /// Iterations of the next call.
    iterations: usize,
    /// Nodes of the search so far, and of all searches in parts of the box.
    nodes: usize,
    part_nodes: usize,
    /// The thread's tally of factorizations when this began, and the size of the model.
    tally: u64,
    size: u64,
    pub(super) calls: usize,
    pub(super) improvements: usize,
    /// The point [`Self::first_point`] found with the integers free.
    pub(super) relaxed: Option<Vec<f64>>,
    /// Whether [`Self::hunt`] has run.
    hunted: bool,
    /// The solve that [`Self::go_on`] goes on with, the starts of [`Self::many_starts`] so
    /// far, and when the last look for a point ended.
    unfinished: Option<Unfinished>,
    starts: usize,
    looked: (Instant, u64),
    /// [`Extra::near_points`].
    near_points: bool,
    /// [`Self::hunt_again`] too.
    hunted_again: bool,
    /// Asked at the end of it.
    pub(super) finder: Option<PointFinder>,
    /// Time and work in [`Self::near_best`], its calls since the last better point, and the
    /// state of its random choices (one seed for every search).
    near: Duration,
    near_work: u64,
    near_failed: u32,
    random: u64,
    /// The next kind of part of the box to search, the last few best points, and the
    /// variables that leave a linear model when fixed, once asked for.
    part: usize,
    last: Vec<Vec<f64>>,
    cover: Option<Vec<usize>>,
    /// The assignments of the integers left to try, once asked for.
    assignments: Option<Vec<Vec<f64>>>,
    /// The dive through the relaxation's linear programs, while it has something left to do.
    relaxation: Option<(LpDive, Option<Log>)>,
    /// The MILP of the relaxation is to come, and the first look during the search after it.
    after_milp: bool,
}

/// The values to hold a variable at that is `v` in the relaxation, the best first: `v`, the
/// other one an integer may be rounded to, and the ends of `lo..hi`.
fn cover_values(v: f64, (lo, hi): (f64, f64), integer: bool) -> Vec<f64> {
    let v = v.clamp(lo, hi);
    let near = match integer {
        true if v.round() > v => [v.round(), v.floor()],
        true => [v.round(), v.ceil()],
        false => [v, v],
    };
    let mut out = Vec::new();
    for v in near.into_iter().chain([lo, hi]) {
        if v.is_finite() && lo <= v && v <= hi && !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// The next random number in `0..1`.
fn draw(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

impl<'a, S: LocalSolver + ?Sized> LocalSearch<'a, S> {
    pub(super) fn new(
        model: &'a ModelRepr,
        solver: &'a mut S,
        (lo, hi): (Vec<f64>, Vec<f64>),
        deadline: Option<Instant>,
    ) -> Self {
        let integer = |v: &crate::expr::VarInfo| v.var_type != VarType::Continuous;
        LocalSearch {
            model,
            solver,
            lo,
            hi,
            integer: (model.variables.iter())
                .flat_map(|v| std::iter::repeat_n(integer(v), v.size))
                .collect(),
            pairs: complement::pairs(model),
            room: false,
            deadline,
            started: Instant::now(),
            limit: None,
            spent: Duration::ZERO,
            fruitless: Duration::ZERO,
            fruitless_work: 0,
            repeats: 0,
            iterations: LOCAL_ITERATIONS,
            nodes: 0,
            part_nodes: 0,
            tally: crate::work::lu_tally(),
            size: model.arena.len() as u64,
            calls: 0,
            improvements: 0,
            relaxed: None,
            hunted: false,
            unfinished: None,
            starts: 0,
            looked: (Instant::now(), 0),
            near_points: false,
            hunted_again: false,
            finder: None,
            near: Duration::ZERO,
            near_work: 0,
            near_failed: 0,
            random: 0x9e37_79b9_7f4a_7c15,
            part: 0,
            last: Vec::new(),
            cover: None,
            assignments: None,
            relaxation: None,
            after_milp: false,
        }
    }

    /// Before the search: from the caller's `start`, if the model did not accept it as
    /// it is, and from the middle of the box. Returns the better internal value.
    /// `spec` is the lifted model, for the first points that come from linear programs.
    pub(super) fn open(
        &mut self,
        start: Option<&[f64]>,
        spec: Option<&SpatialKernelSpec>,
        points: &mut Points,
    ) -> Option<f64> {
        let quick = self.quick_point(start, points);
        self.room = !self.pairs.is_empty();
        let given = start.and_then(|s| self.complete_start(s, points));
        let first = self.first_point(spec, points);
        self.room = false;
        [quick, given, first].into_iter().flatten().reduce(f64::min)
    }

    /// During the search: [`Self::improve_near`] `x`; if that finds nothing, a search near the
    /// best point, or once, if there is still none after a share of the time, [`Self::hunt`].
    fn during(
        &mut self,
        x: &[f64],
        incumbent: Option<f64>,
        points: &mut Points,
    ) -> Option<(f64, Vec<f64>)> {
        let found = self
            .beside_best(x, points)
            .or_else(|| self.improve_near(x, self.near_points, incumbent, points));
        if found.is_some() {
            return found;
        }
        if points.best.is_some() {
            return self.near_node(x, incumbent?, points);
        }
        if self.hunted {
            match self.unfinished {
                Some(_) => self.next_turn(points)?,
                None => self.hunt_again(points)?,
            };
            let best = points.best.as_ref()?;
            return Some((points.value()?, best.x.clone()));
        }
        let wait = self
            .whole()
            .map_or(HUNT_AT, |whole| HUNT_AT.min(whole.mul_f64(HUNT_AFTER)));
        if self.after_milp || self.elapsed() < wait {
            return None;
        }
        self.hunt(points)?;
        let best = points.best.as_ref()?;
        Some((points.value()?, best.x.clone()))
    }

    /// The best point with the variables that have both bounds as in `x`, a point of a node's
    /// relaxation, if that is better, and what a local solve makes of it.
    ///
    /// Of a variable without one of its bounds `x` may say nothing: `x e^x` is a column of the
    /// relaxation that no row ties to `x`, so there `x` is any number. A local solve from
    /// `x = -3e7` ended at once, and the optimum of `x e^x + cos y` was found after 23 nodes.
    fn beside_best(&mut self, x: &[f64], points: &mut Points) -> Option<(f64, Vec<f64>)> {
        let before = points.value()?;
        let mut mixed = points.best.as_ref()?.x.clone();
        let closed = |j: usize| self.lo[j].is_finite() && self.hi[j].is_finite();
        let (closed, open): (Vec<usize>, Vec<usize>) = (0..mixed.len()).partition(|&j| closed(j));
        if open.is_empty() || closed.iter().all(|&j| mixed[j] == x[j]) {
            return None;
        }
        closed.into_iter().for_each(|j| mixed[j] = x[j]);
        let value = points.offer(&mixed)?;
        if value >= before - 1e-12 {
            return None;
        }
        let better = self.improve_near(&mixed, self.near_points, Some(value), points);
        better.or_else(|| Some((points.value()?, points.best.as_ref()?.x.clone())))
    }

    /// The time since this began: under [`crate::clock::determine`], the time its work would
    /// take at [`SECOND`] units a second, so that what it decides by it is the same on every
    /// run.
    pub(super) fn elapsed(&self) -> Duration {
        self.elapsed_at(Instant::now())
    }

    /// [`Self::elapsed`] as of `now`, which only the clock reads.
    fn elapsed_at(&self, now: Instant) -> Duration {
        match is_deterministic() {
            true => work_time(self.work()),
            false => now - self.started,
        }
    }

    /// Now, and the work so far, for [`Self::since`].
    fn mark(&self) -> (Instant, u64) {
        self.mark_at(Instant::now())
    }

    /// `now`, and the work so far, for [`Self::since`].
    pub(super) fn mark_at(&self, now: Instant) -> (Instant, u64) {
        (now, self.work())
    }

    /// The time since `mark`, in the units of [`Self::elapsed`].
    pub(super) fn since(&self, (at, work): (Instant, u64)) -> Duration {
        match is_deterministic() {
            true => work_time(self.work().saturating_sub(work)),
            false => at.elapsed(),
        }
    }

    /// The caller's whole time: its limit under `determine`, else from when this began to
    /// the deadline.
    fn whole(&self) -> Option<Duration> {
        match is_deterministic() {
            true => self.limit,
            false => (self.deadline).map(|d| d.saturating_duration_since(self.started)),
        }
    }

    /// The work so far.
    fn work(&self) -> u64 {
        let nodes = (self.nodes + self.part_nodes) as u64;
        let iterations = self.solver.iterations() as u64;
        crate::work::lu_tally().wrapping_sub(self.tally)
            + nodes * node_work(self.size)
            + iterations * self.iteration()
    }

    /// During the search, at one of its nodes with the point `x`: [`Self::near_best`], when
    /// its share of the work has room for another.
    fn near_node(
        &mut self,
        x: &[f64],
        incumbent: f64,
        points: &mut Points,
    ) -> Option<(f64, Vec<f64>)> {
        let share = NEAR_SHARE / f64::from(1u32 << self.near_failed.min(5));
        let work = self.work();
        if work < NEAR_AFTER_WORK
            || self.near_work as f64 > share * work as f64
            || self.near > self.elapsed().mul_f64(NEAR_TIME)
        {
            return None;
        }
        self.near_best(x, incumbent, points)
    }

    /// When a search near the best point may start now, its end. All of them have `share` of
    /// the time.
    pub(super) fn near_turn(&self, share: f64) -> Option<Instant> {
        let begun = Instant::now();
        let elapsed = self.elapsed_at(begun);
        let turn = share / f64::from(1u32 << self.near_failed.min(5));
        if elapsed < NEAR_AFTER || self.near > elapsed.mul_f64(turn) {
            return None;
        }
        let left = (self.deadline).map_or(NEAR_MAX, |d| d.saturating_duration_since(begun));
        Some(stage_end(begun + NEAR_MAX.min(left.mul_f64(share))))
    }

    /// Account for a search near the best point that took `took`.
    pub(super) fn near_done(&mut self, took: Duration, better: bool) {
        self.near += took;
        if better {
            self.near_failed = 0;
            self.improvements += 1;
        } else {
            self.near_failed += 1;
            self.part += 1;
        }
    }

    /// A random number in `0..1`.
    fn unit(&mut self) -> f64 {
        draw(&mut self.random)
    }

    /// Search near the best point. With integers: those where it
    /// agrees with the relaxation's `x` are fixed (RINS, Danna et al. 2005), or a random
    /// part of them where too few agree or that found nothing, and the rest is searched
    /// with a few nodes. Without: a local solve from a random point.
    fn near_best(
        &mut self,
        x: &[f64],
        incumbent: f64,
        points: &mut Points,
    ) -> Option<(f64, Vec<f64>)> {
        let begun = self.mark();
        let (spent, before) = (self.spent, self.work());
        let end =
            stage_end((self.deadline).map_or(begun.0 + NEAR_MAX, |d| d.min(begun.0 + NEAR_MAX)));
        let better = if !self.assignments(x).is_empty() {
            self.enumerate(x, end, NEAR_WORK, points)
        } else if self.integer.contains(&true) {
            self.sub_search(x, incumbent, end, points)
        } else {
            let from = self.anywhere(self.near_failed as usize);
            let (lo, hi) = (self.lo.clone(), self.hi.clone());
            self.try_from(&from, (&lo, &hi), end, points)
        };
        let took = self.since(begun);
        self.spent = spent + took;
        let better = better.is_some_and(|v| v < incumbent);
        self.near_work += self.work().saturating_sub(before);
        self.near_done(took, better);
        if !better {
            return None;
        }
        Some((points.value()?, points.best.as_ref()?.x.clone()))
    }

    /// The box with some integers fixed at `best`, or near it or `x`: the kinds of
    /// [`neighborhoods`] in turn, the next one after each search that found nothing.
    /// `None` if propagation empties it.
    pub(super) fn near_box(
        &mut self,
        x: &[f64],
        best: &[f64],
        end: Instant,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let open = self.unfixed();
        if self.last.last().is_none_or(|l| l != best) {
            self.last.push(best.to_vec());
            let old = self.last.len().saturating_sub(NEAR_LAST);
            self.last.drain(..old);
        }
        let at_best = |j: usize| (j, best[j], best[j]);
        let part = match self.part % NEAR_KINDS {
            0 => (open.iter().copied())
                .filter(|&j| (x[j] - best[j]).abs() < 0.1)
                .map(at_best)
                .collect(),
            2 => neighborhoods::around(best, &open, 1.0),
            3 => neighborhoods::crossover(&self.last, &open),
            4 => neighborhoods::rens(x, &open),
            5 => self.cover(end).iter().map(|&j| at_best(j)).collect(),
            _ => Vec::new(),
        };
        // Too much left, or nothing: a random part instead.
        let fixed = part.iter().filter(|p| p.1 == p.2).count();
        let narrow = part.iter().any(|p| p.1 < p.2);
        let few = (fixed as f64) < NEAR_FIXED * open.len() as f64;
        let part = if (few && !narrow) || (fixed == open.len() && self.part % NEAR_KINDS != 5) {
            let mut part = open;
            part.retain(|_| self.unit() < NEAR_RANDOM);
            part.into_iter().map(at_best).collect()
        } else {
            part
        };
        self.within(part, end)
    }

    /// The box with a part of it, propagated.
    fn within(&self, part: neighborhoods::Part, end: Instant) -> Option<(Vec<f64>, Vec<f64>)> {
        self.shrink(&(self.lo.clone(), self.hi.clone()), part, end)
    }

    /// `lo..hi` with a part of it, propagated.
    fn shrink(
        &self,
        (lo, hi): &(Vec<f64>, Vec<f64>),
        part: neighborhoods::Part,
        end: Instant,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        if self.model.variables.len() != self.lo.len() {
            return None; // propagation works on whole variables
        }
        let mut at: Vec<Interval> = (lo.iter().zip(hi))
            .map(|(&l, &u)| Interval::new(l, u))
            .collect();
        for (j, l, u) in part {
            at[j] = Interval::new(l.max(at[j].lo), u.min(at[j].hi));
            if at[j].lo > at[j].hi {
                return None;
            }
        }
        let at = fbbt_from_until(self.model, at, FBBT_SWEEPS, FBBT_TOL, Some(end));
        if any_empty_beyond(&at, 0.0) {
            return None;
        }
        Some(at.iter().map(|i| (i.lo, i.hi)).unzip())
    }

    /// The variables of [`neighborhoods::cover`], none if it is most of the model.
    fn cover(&mut self, until: Instant) -> &[usize] {
        if self.cover.is_none() {
            let fixed = |j: usize| self.lo[j] == self.hi[j];
            let open = (0..self.lo.len()).filter(|&j| !fixed(j)).count();
            let set = neighborhoods::cover(self.model, &fixed, until).unwrap_or_default();
            self.cover = Some(if 2 * set.len() > open {
                Vec::new()
            } else {
                set
            });
        }
        self.cover.as_deref().unwrap_or_default()
    }

    /// A short tree search near the best point.
    fn sub_search(
        &mut self,
        x: &[f64],
        incumbent: f64,
        end: Instant,
        points: &mut Points,
    ) -> Option<f64> {
        let best = points.best.as_ref()?.x.clone();
        let part = self.near_box(x, &best, end)?;
        self.search_in(part, Some(incumbent), end, points)
    }

    /// A short tree search in `lo..hi`.
    fn search_in(
        &mut self,
        (lo, hi): (Vec<f64>, Vec<f64>),
        incumbent: Option<f64>,
        end: Instant,
        points: &mut Points,
    ) -> Option<f64> {
        let mut build = build_spatial_spec(self.model, &lo, &hi, Some(end)).ok()?;
        if (build.sense_sign, build.offset) != (points.sign, points.offset) {
            return None;
        }
        attach_form_row_ranges(&mut build.spec);
        let config = SpatialTreeConfig {
            deadline: Some(end),
            max_nodes: NEAR_NODES,
            mip_cut_rounds_root: 0, // they would prove nothing here
            spatial_reliability: 0, // nor would a better order of the splits
            initial_incumbent: incumbent,
            obj_offset: build.offset,
            ..default_tree_config(&build.spec)
        };
        let mut found = None;
        let points = RefCell::new(points);
        let mut price = |x: &[f64], _lp: f64| match points.borrow_mut().offer(x) {
            Some(value) => {
                found = Some(found.map_or(value, |f: f64| f.min(value)));
                IncumbentPrice::Value(value)
            }
            None => IncumbentPrice::Reject,
        };
        // Its integers fixed near a node's point, as in the search itself.
        let mut hooked = None;
        let (before, nodes) = (self.work(), self.part_nodes);
        // Its local solves have its own work, not what those of the search left of theirs.
        let ration = std::mem::take(&mut self.fruitless);
        let ration = (ration, std::mem::take(&mut self.fruitless_work));
        let search = RefCell::new(self);
        let mut hook = |x: &[f64], incumbent: Option<f64>| {
            let search = &mut *search.borrow_mut();
            let near = search.near_points;
            let better = search.improve_near(x, near, incumbent, &mut points.borrow_mut())?;
            hooked = Some(better.0);
            Some(better)
        };
        let mut watch = |p: &TreeProgress| {
            let search = &mut *search.borrow_mut();
            search.part_nodes = nodes + p.node_count;
            search.work().saturating_sub(before) >= NEAR_WORK
        };
        solve_spatial_tree_watched(
            &build.spec,
            &config,
            &lp_options(),
            Some(&mut hook as &mut PrimalHook),
            Some(&mut price),
            Some(&mut watch as &mut WatchFn),
        );
        let search = search.into_inner();
        (search.fruitless, search.fruitless_work) = ration;
        [found, hooked].into_iter().flatten().reduce(f64::min)
    }

    /// The work that goes in this much time, for what the clock ends otherwise.
    fn work_in(&self, time: Duration) -> u64 {
        match is_deterministic() {
            true => (time.as_secs_f64() * SECOND as f64) as u64,
            false => u64::MAX,
        }
    }

    /// Go on with the local solve that is [`Self::unfinished`] until it ends by itself, or `end`,
    /// or for this much work. The value of the best point it gives.
    fn go_on(&mut self, end: Instant, work: u64, points: &mut Points) -> Option<f64> {
        let (before, mut best) = (self.work(), None);
        while let Some(solve) = self.unfinished.take() {
            let time = end.saturating_duration_since(Instant::now());
            let past = crate::clock::past(end) || time.is_zero();
            if past || self.work().saturating_sub(before) >= work {
                self.unfinished = Some(solve);
                break;
            }
            let rest = LOCAL_ITERATIONS_MAX - solve.iterations;
            let effort = Effort {
                time: budget(time.min(LOCAL_CALL_MAX)),
                iterations: Some(rest.min(self.most_iterations())),
            };
            let had = self.solver.iterations();
            let x = (self.solver).resume(&solve.at, &solve.lo, &solve.hi, effort);
            self.calls += 1;
            let value = x.and_then(|x| points.offer(&x));
            best = [best, value].into_iter().flatten().reduce(f64::min);
            let iterations = solve.iterations + self.solver.iterations().saturating_sub(had);
            let more = solve.iterations < iterations && iterations < LOCAL_ITERATIONS_MAX;
            self.unfinished = self.solver.paused().filter(|_| more).map(|at| Unfinished {
                at,
                iterations,
                ..solve
            });
        }
        best
    }

    /// Before the search: look for a point by linear programs, where the products of the model
    /// have two sides ([`sides::search`]), for at most `most`.
    ///
    /// With `best`, the value of the point there is, this is for another local optimum. A point
    /// that is not [`sides::better_than`] it is the same one, less accurate: it ends where a
    /// linear program does, on rows with a tolerance. So it is not kept.
    fn by_sides(
        &mut self,
        spec: &SpatialKernelSpec,
        most: Duration,
        best: Option<f64>,
        points: &mut Points,
    ) -> Option<f64> {
        let mark = self.mark();
        let left = (self.whole()).map(|whole| whole.saturating_sub(self.elapsed_at(mark.0)));
        let share = |s: f64| left.map_or(most, |left| most.min(left.mul_f64(s)));
        let time = share(SIDES_SHARE);
        let ends = [share(SIDES_FIRST), time].map(|t| stage_end(mark.0 + t));
        let over = || crate::clock::past(ends[1]) || self.since(mark) >= time;
        let n = self.lo.len();
        let below = best.map_or(f64::INFINITY, sides::better_than);
        let mut judge = |x: &[f64]| {
            let value = points.value_of(&x[..n])?;
            match value < below {
                true => points.offer(&x[..n]),
                false => Some(value),
            }
        };
        let found = sides::search(spec, &lp_options(), ends, best, &over, &mut judge);
        let found = found.filter(|&v| v < below);
        self.spent += self.since(mark);
        self.improvements += usize::from(found.is_some());
        found
    }

    /// Before the search: the first local solve was stopped without a point, so go on with it.
    fn first_turn(&mut self, points: &mut Points) -> Option<f64> {
        self.unfinished.as_ref()?;
        let mark = self.mark();
        let left = (self.whole()).map(|whole| whole.saturating_sub(self.elapsed_at(mark.0)));
        let time = left.map_or(HUNT_MAX, |left| HUNT_MAX.min(left.mul_f64(FIRST_SHARE)));
        let found = self.go_on(stage_end(mark.0 + time), self.work_in(time), points);
        // Like the later looks, it does not count against the calls during the search.
        self.spent += self.since(mark);
        self.improvements += usize::from(found.is_some());
        found
    }

    /// How long a solve that was stopped goes on now.
    fn turn(&self) -> Duration {
        self.since(self.looked).mul_f64(TURN_SHARE)
    }

    /// There is no point yet, and a local solve that was stopped: go on with it for one
    /// [`Self::turn`], and from other starts if it ends without one.
    fn next_turn(&mut self, points: &mut Points) -> Option<f64> {
        let (mark, time) = (self.mark(), self.turn());
        let end = stage_end(mark.0 + time);
        let end = self.deadline.map_or(end, |d| end.min(d));
        let found = self.many_starts(end, self.work_in(time), points);
        self.spent += self.since(mark);
        self.improvements += usize::from(found.is_some());
        self.looked = self.mark();
        found
    }

    /// The local solves from the middle of the box and near the points of the search gave
    /// nothing: look further, for a share of the time. Ends at the first point.
    pub(super) fn hunt(&mut self, points: &mut Points) -> Option<f64> {
        self.hunted = true;
        let mark = self.mark();
        let begun = mark.0;
        let left = (self.whole()).map(|whole| whole.saturating_sub(self.elapsed_at(begun)));
        let time = left.map_or(HUNT_MAX, |left| HUNT_MAX.min(left.mul_f64(HUNT_SHARE)));
        // One that was stopped has a turn of its own length here, as it has later.
        let turn = self.turn().min(left.unwrap_or(HUNT_MAX)).min(HUNT_MAX);
        let time = match self.unfinished {
            Some(_) => time.max(turn),
            None => time,
        };
        // Under `determine` each step ends on its own count of rounds, starts or leaves.
        let at = |share: f64| stage_end(begun + time.mul_f64(share));
        let found = if self.integer.contains(&true) {
            // All values if they are few, values the linear rows allow, then values
            // propagation through all rows does, each with a share of the time. The others
            // have what is left: before the dive they cost more points than they found.
            let (jump, dive, pump, steps, end) = (at(0.2), at(0.5), at(0.7), at(0.8), at(1.0));
            let x = (self.relaxed.clone()).unwrap_or_else(|| box_centre(&self.lo, &self.hi));
            self.enumerate(&x, jump, u64::MAX, points)
                .or_else(|| self.jump(jump, end, points))
                .or_else(|| self.dive(dive, end, points))
                .or_else(|| self.pump(pump, end, points))
                .or_else(|| self.descend(steps, end, points))
                .or_else(|| self.undercover(end, points))
        } else {
            // Another start first: also where it is stopped it can end at a point.
            let end = at(1.0);
            self.next_start(end, points)
                .or_else(|| self.many_starts(end, self.work_in(time), points))
        };
        let found = found.or_else(|| {
            // It ends on a share of the time and on nothing else, so under `determine` it
            // is left out, as the MILP of the relaxation is.
            if is_deterministic() {
                return None;
            }
            let begun = Instant::now();
            let left = self.deadline?.saturating_duration_since(begun);
            self.dive_relaxation(begun + left.mul_f64(DIVE_SHARE), points)
        });
        let found = found.or_else(|| {
            let x = self.finder.as_ref()?.ask()?;
            (x.len() == self.lo.len()).then(|| points.offer(&x))?
        });
        // What it costs does not count against the calls during the search.
        self.spent += self.since(mark);
        self.improvements += usize::from(found.is_some());
        self.looked = self.mark();
        found
    }

    /// Half of the time is gone without a point: look once more, now for most of the rest.
    /// The pumps begin, which the dive of the first look often left no time.
    fn hunt_again(&mut self, points: &mut Points) -> Option<f64> {
        let (mark, end) = (self.mark(), self.deadline?);
        let begun = mark.0;
        let whole = self.whole()?;
        if self.hunted_again
            || !self.integer.contains(&true)
            || self.elapsed_at(begun) < whole.mul_f64(HUNT_AGAIN)
        {
            return None;
        }
        self.hunted_again = true;
        self.unit(); // not the choices of the first look
        let time = (end.saturating_duration_since(begun)).mul_f64(HUNT_AGAIN_SHARE);
        let (first, second) = (time.mul_f64(0.5), time.mul_f64(0.9));
        let (first, second) = (stage_end(begun + first), stage_end(begun + second));
        let end = stage_end(begun + time);
        let found = self
            .pump(first, first, points)
            .or_else(|| self.nonconvex_pump(second, end, points))
            .or_else(|| self.undercover(end, points))
            .or_else(|| self.dive(end, end, points));
        self.spent += self.since(mark);
        self.improvements += usize::from(found.is_some());
        found
    }

    /// A local solve inside `lo..hi` from `x0` that ends by `end`; the point's value if
    /// the model accepts it.
    fn try_from(
        &mut self,
        x0: &[f64],
        (lo, hi): (&[f64], &[f64]),
        end: Instant,
        points: &mut Points,
    ) -> Option<f64> {
        let mut effort = self.effort(Instant::now())?;
        effort.time = effort
            .time
            .min(end.saturating_duration_since(Instant::now()));
        if effort.time.is_zero() {
            return None;
        }
        self.calls += 1;
        let found = self.local((x0, lo, hi), effort, false);
        points.offer(&found?)
    }

    /// Feasibility jump on the linear rows, and a local solve with its integers.
    fn jump(&mut self, stop: Instant, end: Instant, points: &mut Points) -> Option<f64> {
        let n = self.lo.len();
        if self.model.variables.len() != n {
            return None; // the rows name blocks, not entries
        }
        let rows = extract_linear_rows(self.model);
        let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
        let (mut below, mut above) = (Vec::new(), Vec::new());
        for row in rows.iter().filter(|r| !r.coeffs.is_empty()) {
            idx.extend(&row.var_indices);
            val.extend(&row.coeffs);
            ptr.push(idx.len());
            let (l, u) = match row.sense {
                ConstraintSense::Le => (f64::NEG_INFINITY, row.rhs),
                ConstraintSense::Ge => (row.rhs, f64::INFINITY),
                ConstraintSense::Eq => (row.rhs, row.rhs),
            };
            below.push(l);
            above.push(u);
        }
        if below.is_empty() {
            return None;
        }
        let whole = |v: f64, to: fn(f64) -> f64, int: bool| if int { to(v) } else { v };
        let ends = |v: &[f64], room: f64, to: fn(f64) -> f64| -> Vec<f64> {
            (v.iter().zip(&self.integer))
                .map(|(&v, &int)| whole(v + if int { room } else { 0.0 }, to, int))
                .collect()
        };
        let (lo, hi) = (
            ends(&self.lo, -CROSSED_TOL, f64::ceil),
            ends(&self.hi, CROSSED_TOL, f64::floor),
        );
        let start = self.relaxed.as_ref().map(|x| {
            (0..n)
                .map(|j| whole(x[j], f64::round, self.integer[j]).clamp(lo[j], hi[j]))
                .collect::<Vec<f64>>()
        });
        let cost = vec![0.0; n];
        let starts = start.into_iter().map(Some).chain([None]);
        for start in starts {
            let jumped = feasibility_jump_rows(
                &ptr,
                &idx,
                &val,
                &below,
                &above,
                &lo,
                &hi,
                &cost,
                &self.integer,
                start.as_deref(),
                Some(stop),
            );
            let Some((x, _)) = jumped else { continue };
            let fixed = self.fix_integers(&x, end)?;
            let (mut l, mut u) = (self.lo.clone(), self.hi.clone());
            for j in (0..n).filter(|&j| self.integer[j]) {
                (l[j], u[j]) = (fixed[j], fixed[j]);
            }
            if let Some(v) = self.try_from(&fixed, (&l, &u), end, points) {
                return Some(v);
            }
        }
        None
    }

    /// The integers that are not fixed.
    fn unfixed(&self) -> Vec<usize> {
        let free = |j: &usize| self.integer[*j] && self.lo[*j] < self.hi[*j];
        (0..self.lo.len()).filter(free).collect()
    }

    /// Goes on with the dive through the relaxation's linear programs ([`LpDive`]) until `end`.
    fn dive_relaxation(&mut self, end: Instant, points: &mut Points) -> Option<f64> {
        let (mut dive, log) = self.relaxation.take()?;
        let found = dive.run(end, |x| {
            // The assignment, and the relaxation's point to start from.
            let whole = (0..self.lo.len()).filter(|&j| self.integer[j]);
            let (l, u) = self.within(whole.map(|j| (j, x[j], x[j])).collect(), end)?;
            let x: Vec<f64> = (0..l.len()).map(|j| x[j].clamp(l[j], u[j])).collect();
            self.try_from(&x, (&l, &u), end, points)
        });
        if let Some(log) = &log {
            let (did, end) = (&dive.did, if found.is_some() { "a" } else { "no" });
            log.line(&format!(
                "dive of the relaxation: {} nodes, {} assignments, {} refuted, {end} point",
                did.nodes, did.assignments, did.refuted
            ));
        }
        self.relaxation = Some((dive, log)).filter(|(d, _)| found.is_none() && !d.ended());
        found
    }

    /// `x` with its integers, which are whole: as it is, or by a local solve for the rest.
    fn complete(&mut self, x: &[f64], end: Instant, points: &mut Points) -> Option<f64> {
        if self.integer.iter().all(|&i| i) {
            return points.offer(x);
        }
        let mut x = x.to_vec();
        let (mut l, mut u) = (self.lo.clone(), self.hi.clone());
        for j in 0..x.len() {
            if self.integer[j] {
                (l[j], u[j]) = (x[j], x[j]);
            }
            x[j] = x[j].clamp(l[j], u[j]);
        }
        self.try_from(&x, (&l, &u), end, points)
    }

    /// Integers the rows themselves allow, by [`neighborhoods::descend`], and a local
    /// solve with them.
    fn descend(&mut self, stop: Instant, end: Instant, points: &mut Points) -> Option<f64> {
        if self.model.variables.len() != self.lo.len() {
            return None;
        }
        let x = (self.relaxed.clone()).unwrap_or_else(|| box_centre(&self.lo, &self.hi));
        let open = self.unfixed();
        let (model, lo, hi) = (self.model, self.lo.clone(), self.hi.clone());
        let mut random = self.random;
        let mut judge = |x: &[f64]| self.complete(x, end, points);
        let (ends, mut unit) = ((&lo[..], &hi[..]), || draw(&mut random));
        neighborhoods::descend(model, &x, &open, ends, &mut unit, stop, &mut judge)
    }

    /// Integers of the relaxation, by [`pump`], and a local solve with them.
    fn pump(&mut self, stop: Instant, end: Instant, points: &mut Points) -> Option<f64> {
        let spec = build_spatial_spec(self.model, &self.lo, &self.hi, Some(stop));
        let (spec, open) = (spec.ok()?.spec, self.unfixed());
        let mut random = self.random;
        let mut judge = |x: &[f64]| self.complete(x, end, points);
        pump(&spec, &open, &mut || draw(&mut random), stop, &mut judge)
    }

    /// Integers of the relaxation near the model's rows, by [`nonconvex_pump`], and a local
    /// solve with them.
    fn nonconvex_pump(&mut self, stop: Instant, end: Instant, points: &mut Points) -> Option<f64> {
        let spec = build_spatial_spec(self.model, &self.lo, &self.hi, Some(stop));
        let (spec, open) = (spec.ok()?.spec, self.unfixed());
        let x = (self.relaxed.clone()).unwrap_or_else(|| box_centre(&self.lo, &self.hi));
        let mut random = self.random;
        // Both use the local solver, one after the other.
        let search = RefCell::new(self);
        let mut judge = |y: &[f64]| search.borrow_mut().complete(y, end, points);
        let mut nearest = |y: &[f64]| {
            let s = &mut **search.borrow_mut();
            let mut effort = s.effort(Instant::now())?;
            effort.time = (effort.time).min(stop.saturating_duration_since(Instant::now()));
            let to: Vec<f64> = open.iter().map(|&j| y[j]).collect();
            s.calls += 1;
            (s.solver).nearest(s.model, y, (&open, &to), (&s.lo, &s.hi), effort)
        };
        let mut unit = || draw(&mut random);
        nonconvex_pump(&spec, &open, &x, &mut unit, stop, &mut nearest, &mut judge)
    }

    /// The assignments left to try, none if there are too many.
    fn assignments(&mut self, x: &[f64]) -> &mut Vec<Vec<f64>> {
        let (open, ends) = (self.unfixed(), (&self.lo[..], &self.hi[..]));
        let all = || match open.is_empty() {
            true => Vec::new(),
            false => neighborhoods::assignments(x, &open, ends, ASSIGNMENTS),
        };
        self.assignments.get_or_insert_with(all)
    }

    /// A local solve in what propagation leaves of the box for each assignment, the nearest
    /// to `x` first, until `end` or for this much work. The least value of a point.
    fn enumerate(
        &mut self,
        x: &[f64],
        end: Instant,
        work: u64,
        points: &mut Points,
    ) -> Option<f64> {
        let open = self.unfixed();
        let mut best = None;
        let before = self.work();
        while !crate::clock::past(end) && self.work().saturating_sub(before) < work {
            let Some(values) = self.assignments(x).pop() else {
                break;
            };
            let part = open.iter().zip(values).map(|(&j, v)| (j, v, v)).collect();
            let Some((lo, hi)) = self.within(part, end) else {
                continue;
            };
            // The middle rather than `x`, which suits the integers it comes from.
            let x0 = box_centre(&lo, &hi);
            let found = match self.integer.iter().all(|&i| i) {
                true => points.offer(&x0),
                false => self.try_from(&x0, (&lo, &hi), end, points),
            };
            best = found.map_or(best, |v| Some(best.map_or(v, |b: f64| b.min(v))));
        }
        best
    }

    /// Fix what makes the model nonlinear near the point without integrality, and search
    /// the linear rest (undercover, Berthold and Gleixner 2014).
    fn undercover(&mut self, end: Instant, points: &mut Points) -> Option<f64> {
        let mut cover = self.cover(end).to_vec();
        let x = self.relaxed.clone()?;
        if cover.is_empty() {
            return None;
        }
        cover.sort_by_key(|&j| (!self.integer[j], j));
        let part = self.fix_near(cover, &x, end)?;
        self.search_in(part, points.value(), end, points)
    }

    /// The box with each variable of `set` held at its value in `x`, or near it where the
    /// others do not allow that: all of them at once, and in two halves after each other
    /// what propagation refutes, down to one variable, which then tries its other values
    /// (`fix_and_propagate_batched` in `_relax/undercover.py`). `None` if all of them fail.
    fn fix_near(&self, set: Vec<usize>, x: &[f64], end: Instant) -> Option<(Vec<f64>, Vec<f64>)> {
        let mut within = self.within(neighborhoods::Part::new(), end)?;
        let mut blocks = vec![set];
        while let Some(mut block) = blocks.pop() {
            if crate::clock::past(end) {
                return None;
            }
            block.retain(|&j| within.0[j] < within.1[j]);
            if block.is_empty() {
                continue;
            }
            let held = |j: usize, v: f64| {
                if self.integer[j] {
                    return (j, v, v);
                }
                let room = COVER_WIDTH * v.abs().max(1.0);
                (j, v - room, v + room)
            };
            let values = |j| cover_values(x[j], (within.0[j], within.1[j]), self.integer[j]);
            let first = block.iter().map(|&j| Some(held(j, *values(j).first()?)));
            let first: Option<neighborhoods::Part> = first.collect();
            if let Some(w) = first.and_then(|part| self.shrink(&within, part, end)) {
                within = w;
            } else if let [j] = block[..] {
                let others = values(j).into_iter().skip(1);
                within = { others }.find_map(|v| self.shrink(&within, vec![held(j, v)], end))?;
            } else {
                let rest = block.split_off(block.len() / 2);
                blocks.extend([rest, block]);
            }
        }
        Some(within)
    }

    /// The dive of [`nl_dive`] and a local solve in each box it returns.
    fn dive(&mut self, stop: Instant, end: Instant, points: &mut Points) -> Option<f64> {
        if self.model.variables.len() != self.lo.len() {
            return None;
        }
        let seed = (self.lo.iter().zip(&self.hi))
            .map(|(&l, &u)| Interval::new(l, u))
            .collect();
        let opts = NlDiveOptions {
            deadline: Some(stop),
            max_leaves: DIVE_LEAVES,
            max_row_visits: 100_000,
            ..NlDiveOptions::default()
        };
        let (leaves, _) = nl_dive(self.model, seed, None, &opts);
        for leaf in leaves {
            let within = |j: usize, v: f64| v.clamp(self.lo[j], self.hi[j]);
            let ends = |j: usize| {
                let (l, u) = (within(j, leaf[j].lo), within(j, leaf[j].hi));
                match self.integer[j] {
                    true => (l.round(), l.round()),
                    // Propagation reaches a little past a row's end; the local solver
                    // gets the box as declared where the two cross.
                    false if l > u => (self.lo[j], self.hi[j]),
                    false => (l, u),
                }
            };
            let (l, u): (Vec<f64>, Vec<f64>) = (0..leaf.len()).map(ends).unzip();
            let x0 = box_centre(&l, &u);
            if let Some(v) = self.try_from(&x0, (&l, &u), end, points) {
                return Some(v);
            }
        }
        None
    }

    /// Local solves from points spread over the box, where it is open near 0, one after the end
    /// of the other: one that was stopped is gone on with, for this much work in all.
    ///
    /// A large model has fewer iterations for a call than a solve takes. Then a new start each
    /// time, stopped as well, found nothing in any time: 61 iterations a call on a pooling model
    /// that takes 400 to 500 (#2981).
    fn many_starts(&mut self, end: Instant, work: u64, points: &mut Points) -> Option<f64> {
        let before = self.work();
        loop {
            let rest = work.saturating_sub(self.work().saturating_sub(before));
            let found = self.go_on(end, rest, points);
            let stop = found.is_some() || self.unfinished.is_some();
            if stop || self.starts >= MAX_STARTS || crate::clock::past(end) {
                return found;
            }
            if let Some(v) = self.next_start(end, points) {
                return Some(v);
            }
        }
    }

    /// One of them, for one call.
    fn next_start(&mut self, end: Instant, points: &mut Points) -> Option<f64> {
        let (lo, hi) = (self.lo.clone(), self.hi.clone());
        let x0 = self.anywhere(self.starts);
        self.starts += 1;
        self.try_from(&x0, (&lo, &hi), end, points)
    }

    /// Local solves from points spread over the box with the variables that `lo..hi` fixes held
    /// there, for `work` iterations.
    fn starts_within(
        &mut self,
        (lo, hi): (&[f64], &[f64]),
        end: Instant,
        work: usize,
        points: &mut Points,
    ) -> Option<f64> {
        let before = self.solver.iterations();
        for k in 0..MAX_STARTS {
            if crate::clock::past(end) || self.solver.iterations().saturating_sub(before) >= work {
                return None;
            }
            let mut x0 = self.anywhere(k);
            for (x, (&l, &h)) in x0.iter_mut().zip(lo.iter().zip(hi)) {
                *x = x.clamp(l, h);
            }
            if let Some(v) = self.try_from(&x0, (lo, hi), end, points) {
                return Some(v);
            }
        }
        None
    }

    /// The `k`-th random point of the box. Open ends reach 1, 10, 100 and 1000 in turn.
    fn anywhere(&mut self, k: usize) -> Vec<f64> {
        let reach = 10f64.powi((k % 4) as i32);
        (0..self.lo.len())
            .map(|j| {
                let near = 0f64.clamp(self.lo[j], self.hi[j]);
                let (l, u) = (self.lo[j].max(near - reach), self.hi[j].min(near + reach));
                l + self.unit() * (u - l)
            })
            .collect()
    }

    /// The middle of the box, or where the model has complementarity rows that of its part
    /// within `reach` of 0. At 0 all of them hold.
    fn middle(&self, reach: f64) -> Vec<f64> {
        if self.pairs.is_empty() {
            return box_centre(&self.lo, &self.hi);
        }
        let near = |v: f64, (l, u): (f64, f64)| v.max(l).min(u);
        (self.lo.iter().zip(&self.hi))
            .map(|(&l, &u)| 0.5 * near(-reach, (l, u)) + 0.5 * near(reach, (l, u)))
            .collect()
    }

    /// Before the search: solve with the integers free, then from that point.
    fn first_point(
        &mut self,
        spec: Option<&SpatialKernelSpec>,
        points: &mut Points,
    ) -> Option<f64> {
        let x0 = self.middle(0.0);
        if !self.integer.contains(&true) {
            let mark = self.mark();
            let found = self.improve_near(&x0, false, None, points).map(|(v, _)| v);
            if let (Some(v), Some(spec), true) = (found, spec, sides_beside_point_enabled()) {
                // It is one local optimum of several, and the box is tightened with its value.
                let most = self.since(mark).max(SIDES_LEAST).min(HUNT_MAX);
                return self.by_sides(spec, most, Some(v), points).or(Some(v));
            }
            let found = found.or_else(|| {
                self.room = false;
                let (lo, hi) = (self.lo.clone(), self.hi.clone());
                let end = self.few_starts_end();
                self.starts_within((&lo, &hi), end, self.few_starts(), points)
            });
            // These are short, and where one of them has a point the search can begin.
            return (found.or_else(|| self.by_sides(spec?, HUNT_MAX, None, points)))
                .or_else(|| self.first_turn(points));
        }
        let now = self.mark();
        let before = self.work();
        // Where the integers are fixed follows from this one, so it goes on past the
        // iterations that others stop at.
        let effort = Effort {
            iterations: Some(self.most_iterations()),
            ..self.effort(now.0)?
        };
        let (lo, hi) = (self.lo.clone(), self.hi.clone());
        let x = self.local((&x0, &lo, &hi), effort, false);
        self.calls += 1;
        self.charge(now, before, false);
        self.relaxed = x.filter(|x| x.iter().all(|v| v.is_finite()));
        let near = self.relaxed.clone();
        let found = near
            .as_ref()
            .and_then(|x| self.improve_near(x, false, None, points));
        if let Some((v, _)) = found {
            return Some(v);
        }
        self.room = false;
        let end = self.few_starts_end();
        let fixed = self.fix_integers(&near.unwrap_or(x0), end)?;
        let (mut lo, mut hi) = (self.lo.clone(), self.hi.clone());
        for j in (0..fixed.len()).filter(|&j| self.integer[j]) {
            (lo[j], hi[j]) = (fixed[j], fixed[j]);
        }
        self.starts_within((&lo, &hi), end, self.few_starts(), points)
    }

    /// The value of a point by a short solve of a model with complementarity rows as it is:
    /// from the caller's `start`, and if that has none from the middle of the box. Solves with
    /// room in the rows end at better points, but take so much longer that a model of 100
    /// columns had none after 10 s (§287). What these take is not held against those.
    fn quick_point(&mut self, start: Option<&[f64]>, points: &mut Points) -> Option<f64> {
        if self.pairs.is_empty() || self.integer.contains(&true) {
            return None;
        }
        let (lo, hi) = (self.lo.clone(), self.hi.clone());
        let centre = box_centre(&lo, &hi);
        let given = start.map(|s| -> Vec<f64> {
            (0..centre.len())
                .map(|j| match s[j].is_finite() {
                    true => s[j].clamp(lo[j], hi[j]),
                    false => centre[j],
                })
                .collect()
        });
        for x0 in given.iter().chain([&centre]) {
            let now = Instant::now();
            // Its iterations end it: 50 of 1,955 columns and as many on the sides take 4 s.
            let time = budget(self.pair_call_max(now));
            let effort = Effort {
                time,
                ..self.effort(now)?
            };
            let found = self.local((x0, &lo, &hi), effort, false);
            self.calls += 1;
            self.spent += now.elapsed();
            if let Some(v) = found.and_then(|x| points.offer(&x)) {
                self.improvements += 1;
                return Some(v);
            }
        }
        None
    }

    /// The end of the starts made before the search. The box is tightened with their
    /// point, so one now is worth more than one the search finds later.
    fn few_starts_end(&self) -> Instant {
        let now = Instant::now();
        let time = self.deadline.map_or(LOCAL_CALL_MAX, |d| {
            let left = d.saturating_duration_since(now);
            LOCAL_CALL_MAX.min(left.mul_f64(FEW_STARTS_SHARE))
        });
        stage_end(now + time)
    }

    /// Their iterations.
    fn few_starts(&self) -> usize {
        FEW_STARTS_ITERATIONS.min((FEW_STARTS_WORK / self.iteration()) as usize)
    }

    /// Before the search: complete the caller's `start`, NaN where it says nothing.
    /// Its integers are fixed; missing ones come from a solve that leaves them free.
    fn complete_start(&mut self, start: &[f64], points: &mut Points) -> Option<f64> {
        let (mut lo, mut hi) = (self.lo.clone(), self.hi.clone());
        let mut x = self.middle(PAIR_REACH);
        for j in (0..x.len()).filter(|&j| start[j].is_finite()) {
            let v = if self.integer[j] {
                start[j].round()
            } else {
                start[j]
            };
            x[j] = v.clamp(lo[j], hi[j]);
            if self.integer[j] {
                (lo[j], hi[j]) = (x[j], x[j]);
            }
        }
        if (0..x.len()).any(|j| self.integer[j] && !start[j].is_finite()) {
            let (now, before) = (self.mark(), self.work());
            let effort = self.effort(now.0)?;
            let found = self.local((&x, &lo, &hi), effort, false);
            self.calls += 1;
            self.charge(now, before, false);
            let found = found.filter(|y| y.iter().all(|v| v.is_finite()))?;
            for j in 0..x.len() {
                x[j] = found[j].clamp(lo[j], hi[j]);
            }
        }
        self.improve_near(&x, false, None, points).map(|(v, _)| v)
    }

    /// One call of the solver from `x0` inside `lo..hi`, `near` as [`LocalSolver::solve_near`].
    fn local(
        &mut self,
        (x0, lo, hi): (&[f64], &[f64], &[f64]),
        effort: Effort,
        near: bool,
    ) -> Option<Vec<f64>> {
        let before = self.solver.iterations();
        let found = match self.room && !near {
            true => self.through_room((x0, lo, hi), effort),
            false => self.without_room((x0, lo, hi), effort, near),
        };
        let calls = self.solves() as usize;
        let iterations = self.solver.iterations().saturating_sub(before);
        if iterations >= calls * self.iterations {
            self.iterations = (2 * self.iterations).min(LOCAL_ITERATIONS_MAX);
        }
        // Of a model with integers or complementarity rows it is one assignment of many.
        let whole = self.pairs.is_empty() && !self.integer.contains(&true);
        if whole && self.unfinished.is_none() && iterations < LOCAL_ITERATIONS_MAX {
            self.unfinished = self.solver.paused().map(|at| Unfinished {
                at,
                lo: lo.to_vec(),
                hi: hi.to_vec(),
                iterations,
            });
        }
        found
    }

    /// [`Self::local`] of the model as it is, whose complementarity rows are `x_i x_j <= 0`,
    /// and then on the sides of these rows that it ends near.
    fn without_room(
        &mut self,
        (x0, lo, hi): (&[f64], &[f64], &[f64]),
        effort: Effort,
        near: bool,
    ) -> Option<Vec<f64>> {
        let begun = Instant::now();
        let found = match near {
            true => self.solver.solve_near(x0, lo, hi, effort),
            false => self.solver.solve(x0, lo, hi, effort),
        };
        let (at, rest) = (found.as_deref().unwrap_or(x0), effort.since(begun));
        self.on_sides(at, (lo, hi), rest).flatten().or(found)
    }

    /// [`Self::local`] of a model with complementarity rows: with less and less room in them
    /// ([`PAIR_ROOM`]), until a solve on the sides they end near converges. With much room both
    /// columns of a row can be near 0, and the smaller one can be the wrong one to fix.
    fn through_room(
        &mut self,
        (x0, lo, hi): (&[f64], &[f64], &[f64]),
        effort: Effort,
    ) -> Option<Vec<f64>> {
        let begun = Instant::now();
        let (mut at, mut found) = (x0.to_vec(), None);
        for (k, &room) in PAIR_ROOM.iter().enumerate() {
            // No solve takes more time than it leaves to those after it.
            let half = || {
                let rest = effort.since(begun);
                // Under `determine` the iterations end each one, not half of the time.
                let time = budget(rest.time / 2);
                Effort { time, ..rest }
            };
            let mut clear = None;
            if room == 0.0 {
                at = x0.to_vec();
            } else if k >= PAIR_ROOM_CLEAR {
                // The rows whose side is clear by now keep it, which settles the others.
                clear = self.sides_near(&at, (lo, hi), PAIR_CLEAR);
            }
            let hi = clear.as_deref().unwrap_or(hi);
            let x = match room > 0.0 {
                true => (self.solver).solve_with_room(&at, (lo, hi), room, half()),
                false => self.solver.solve(&at, lo, hi, half()),
            };
            if let Some(x) = x.filter(|x| x.iter().all(|v| v.is_finite())) {
                at = x;
            }
            if k < PAIR_ROOM_ONLY {
                continue;
            }
            let converged = self.solver.multipliers().is_some();
            self.solver.reduced_costs(); // those of the call above
            match self.on_sides(&at, (lo, hi), half()) {
                Some(x) => found = x.or(found),
                None if converged => return Some(at),
                // One that was stopped can meet these rows and miss others.
                None => found = Some(at.clone()),
            }
            if self.solver.multipliers().is_some() {
                break;
            }
        }
        found.or(Some(at))
    }

    /// The answer of a solve from `x` with the smaller column of each complementarity row at 0:
    /// there the row is exact, and the model one that keeps a constraint qualification if it
    /// has one. `None` where [`Self::sides_near`] is.
    fn on_sides(
        &mut self,
        x: &[f64],
        (lo, hi): (&[f64], &[f64]),
        effort: Effort,
    ) -> Option<Option<Vec<f64>>> {
        let hi = self.sides_near(x, (lo, hi), 1.0)?;
        let start: Vec<f64> = x.iter().zip(&hi).map(|(x, h)| x.min(*h)).collect();
        Some(self.solver.solve(&start, lo, &hi, effort))
    }

    /// `hi` with the smaller column of each complementarity row at 0, if it is no more than
    /// `share` of the other, where `x` misses one of them; `None` where it misses none, or a
    /// column cannot be 0.
    fn sides_near(&self, x: &[f64], (lo, hi): (&[f64], &[f64]), share: f64) -> Option<Vec<f64>> {
        let miss = |p: &Pair| x[p.i].min(x[p.j]);
        if !self.pairs.iter().any(|p| miss(p) > PAIR_TOL) {
            return None;
        }
        let mut out = hi.to_vec();
        for p in &self.pairs {
            if out[p.i] <= 0.0 || out[p.j] <= 0.0 {
                continue; // by an earlier row, or by the box
            }
            let first = lo[p.j] > 0.0 || (lo[p.i] <= 0.0 && x[p.i] <= x[p.j]);
            let (k, other) = if first { (p.i, p.j) } else { (p.j, p.i) };
            if lo[k] > 0.0 {
                return None;
            }
            if lo[other] <= 0.0 && x[k] > share * x[other] {
                continue;
            }
            out[k] = 0.0;
        }
        Some(out)
    }

    /// What one call may take, if there is any time left.
    fn effort(&self, now: Instant) -> Option<Effort> {
        let left = (self.deadline).map_or(Duration::MAX, |d| d.saturating_duration_since(now));
        let most = match self.room {
            true => self.pair_call_max(now),
            false => LOCAL_CALL_MAX,
        };
        (!left.is_zero()).then_some(Effort {
            // Under `determine` the iterations below are the call's work.
            time: budget(left.min(most)),
            iterations: Some(self.iterations.min(self.most_iterations())),
        })
    }

    /// The most time of a call before the search of a model with complementarity rows.
    fn pair_call_max(&self, now: Instant) -> Duration {
        let left = (self.deadline).map_or(Duration::MAX, |d| d.saturating_duration_since(now));
        (left / 2).clamp(LOCAL_CALL_MAX, PAIR_CALL_MAX).min(left)
    }

    /// The iterations [`LOCAL_CALL_WORK`] has room for.
    fn most_iterations(&self) -> usize {
        ((LOCAL_CALL_WORK / self.iteration()) as usize).max(self.least_iterations())
    }

    fn least_iterations(&self) -> usize {
        match self.room {
            true => PAIR_ITERATIONS_LEAST,
            false => LOCAL_ITERATIONS_LEAST,
        }
    }

    /// The solves of one call that ends with the first sides it tries.
    fn solves(&self) -> u64 {
        match self.room {
            true => PAIR_ROOM_ONLY as u64 + 2,
            false => 1,
        }
    }

    /// The work of [`LOCAL_FREE_CALLS`].
    fn free_work(&self) -> u64 {
        let least = self.solves() * self.least_iterations() as u64 * self.iteration();
        LOCAL_FREE_CALLS * LOCAL_CALL_WORK.max(least)
    }

    /// The work of an iteration of the local solver.
    fn iteration(&self) -> u64 {
        ITERATION + ITERATION_SIZE * self.size
    }

    /// Account for a call that began at `since`, when the work was `before`.
    fn charge(&mut self, since: (Instant, u64), before: u64, improved: bool) {
        let took = self.since(since);
        self.spent += took;
        if improved {
            self.improvements += 1;
            (self.fruitless, self.fruitless_work) = (Duration::ZERO, 0);
            self.repeats = 0;
        } else {
            self.fruitless += took;
            self.fruitless_work += self.work().saturating_sub(before);
        }
    }

    /// Fix every integer near `x`, the ones closest to an integer first, letting each
    /// batch's bound propagation move the rest. A batch that empties the box is undone
    /// and halved; a single integer that does is tried on its other side. `None` when
    /// both sides fail, or [`FIX_WORK`] or the time is up.
    fn fix_integers(&self, x: &[f64], deadline: Instant) -> Option<Vec<f64>> {
        let vars = &self.model.variables;
        // Propagation works on whole variables; `.nl` models have one entry each.
        let block: Vec<usize> = (vars.iter().enumerate())
            .flat_map(|(b, v)| std::iter::repeat_n(b, v.size))
            .collect();
        let mut at: Vec<Interval> = vars
            .iter()
            .map(|v| {
                let r = v.offset..v.offset + v.size;
                Interval::new(
                    self.lo[r.clone()]
                        .iter()
                        .copied()
                        .fold(f64::INFINITY, f64::min),
                    self.hi[r].iter().copied().fold(f64::NEG_INFINITY, f64::max),
                )
            })
            .collect();
        let mut out: Vec<f64> = (0..x.len())
            .map(|j| x[j].clamp(self.lo[j], self.hi[j]))
            .collect();
        let mut order: Vec<usize> = (0..x.len()).filter(|&j| self.integer[j]).collect();
        let off = |j: usize| (x[j] - x[j].round()).abs();
        order.sort_by(|&a, &b| off(a).total_cmp(&off(b)));
        let single = |j: usize| vars[block[j]].size == 1;
        let value = |j: usize, at: &[Interval]| {
            let (mut l, mut u) = (self.lo[j], self.hi[j]);
            if single(j) {
                (l, u) = (l.max(at[block[j]].lo), u.min(at[block[j]].hi));
            }
            // Propagated ends carry rounding, so an integer end is kept.
            let (l, u) = ((l - 1e-6).ceil(), (u + 1e-6).floor());
            (l <= u).then(|| x[j].round().clamp(l, u))
        };
        let propagate = |mut to: Vec<Interval>, fixed: &[(usize, f64)]| {
            for &(j, v) in fixed.iter().filter(|(j, _)| single(*j)) {
                to[block[j]] = Interval::new(v, v);
            }
            let to = fbbt_from_until(self.model, to, FIX_SWEEPS, FBBT_TOL, Some(deadline));
            (!any_empty_beyond(&to, CROSSED_TOL)).then_some(to)
        };
        let (mut done, mut size) = (0, order.len());
        let (before, mut nodes) = (nodes_visited(), 0);
        while done < order.len() {
            let seen = nodes_visited().wrapping_sub(before) + nodes;
            if seen * FIX_NODE >= FIX_WORK || crate::clock::past(deadline) {
                return None;
            }
            nodes += self.size;
            let batch = &order[done..(done + size).min(order.len())];
            let fixed: Option<Vec<(usize, f64)>> =
                batch.iter().map(|&j| Some((j, value(j, &at)?))).collect();
            let mut fixed = fixed?;
            let mut next = propagate(at.clone(), &fixed);
            if next.is_none() && batch.len() == 1 {
                let (j, v) = fixed[0];
                let other = if x[j] > v { v + 1.0 } else { v - 1.0 };
                if other < self.lo[j] || other > self.hi[j] {
                    return None;
                }
                fixed[0].1 = other;
                next = propagate(at.clone(), &fixed);
                next.as_ref()?;
            }
            let Some(next) = next else {
                size = batch.len().div_ceil(2);
                continue;
            };
            at = next;
            done += batch.len();
            size *= 2;
            for (j, v) in fixed {
                out[j] = v;
            }
        }
        for j in (0..x.len()).filter(|&j| !self.integer[j] && single(j)) {
            let Interval { lo, hi } = at[block[j]];
            out[j] = out[j].max(lo).min(hi).clamp(self.lo[j], self.hi[j]);
        }
        Some(out)
    }

    /// Fix the integers near `x` and solve for the rest. Returns the internal value
    /// and the point when it beats `incumbent`.
    ///
    /// `of_a_node`: `x` is a point of a node's relaxation, whose value bounds what is there.
    /// If it nearly keeps the rows it is taken as it is, and the local solve starts beside its
    /// constraints. Not from the middle of the box, which can keep them as well and is far
    /// from any optimum: there a small barrier ended 1e-4 short of `x + 2^53 y^2 + 1 - 2^53`.
    fn improve_near(
        &mut self,
        x: &[f64],
        of_a_node: bool,
        incumbent: Option<f64>,
        points: &mut Points,
    ) -> Option<(f64, Vec<f64>)> {
        let x = &x[..self.lo.len()];
        if !x.iter().all(|v| v.is_finite()) {
            return None;
        }
        let (now, before) = (self.mark(), self.work());
        let searched = self.elapsed_at(now.0).saturating_sub(self.spent);
        // Each call that ends at the best value again makes it likelier that it is the optimum.
        let free = self.free_work() as f64 / f64::from(1u32 << self.repeats.min(MOST_HALVINGS));
        if self.fruitless > LOCAL_FREE + searched.mul_f64(LOCAL_TIME_SHARE)
            || self.fruitless_work as f64 > free + LOCAL_SHARE * before as f64
        {
            return None;
        }
        let effort = self.effort(now.0)?;
        let near = of_a_node && points.check.miss(x) <= NEAR_TOL;
        let beats = |v: f64, best: Option<f64>| best.is_none_or(|b| v < b - 1e-12);
        let mut taken: Option<(f64, Vec<f64>)> = None;
        if near {
            // The point as it is, its integers rounded. It ends the search where the gap is
            // closed, so the local solve still follows: it is the least value beside it.
            // The best point can be one that was found before it, so its value goes with it.
            if points.offer_moved(x).is_some_and(|v| beats(v, incumbent)) {
                taken = Some((points.value()?, points.best.as_ref()?.x.clone()));
            }
        }
        if taken.is_some() && self.integer.iter().all(|&i| i) {
            self.charge(now, before, true);
            return taken;
        }
        let from = taken.as_ref().map_or(x, |(_, x)| x);
        let end = stage_end(now.0 + effort.time.min(LOCAL_CALL_MAX));
        let Some(x0) = self.fix_integers(from, end) else {
            self.charge(now, before, taken.is_some());
            return taken;
        };
        let (mut lo, mut hi) = (self.lo.clone(), self.hi.clone());
        for j in (0..x0.len()).filter(|&j| self.integer[j]) {
            (lo[j], hi[j]) = (x0[j], x0[j]);
        }
        self.calls += 1;
        let cap = self.iterations;
        let found = self.local((&x0, &lo, &hi), effort, near);
        if incumbent.is_some() {
            // Longer calls are for a first point.
            self.iterations = cap;
        }
        let best = taken.as_ref().map(|t| t.0).or(incumbent);
        let better = found.and_then(|y| {
            let value = points.offer(&y)?;
            if best.is_some_and(|b| (value - b).abs() <= SAME_VALUE * b.abs().max(1.0)) {
                self.repeats += 1;
            }
            beats(value, best).then_some((value, y))
        });
        let better = better.or(taken);
        self.charge(now, before, better.is_some());
        better
    }
}

fn lp_options() -> SimplexOptions {
    SimplexOptions {
        warm_flip_boxed: true,
        dual_perturb_first: kernel_perturb_first_default(),
        dual_dse_exact_start: kernel_dse_exact_start(),
        ..SimplexOptions::default()
    }
}

/// Time the root tightening may take: a tenth of what is left. Under
/// [`crate::clock::determine`] it ends on its own sweeps.
fn tightening_time(deadline: Option<Instant>) -> Duration {
    budget(deadline.map_or(TIGHTEN_MAX, |d| {
        (d.saturating_duration_since(Instant::now()) / 10).min(TIGHTEN_MAX)
    }))
}

/// Under `determine`, the work the root's tightening may take in place of
/// [`tightening_time`]: its share of the caller's limit at [`SECOND`] units a second.
/// Measured on pooling_foulds4stp, whose sweeps without it took 21 s of a 60 s limit
/// (6 s with the share): 1.2e8 units of the LU's work a second.
fn tightening_work() -> u64 {
    let time = crate::clock::limit().map_or(TIGHTEN_MAX, |l| (l / 10).min(TIGHTEN_MAX));
    (time.as_secs_f64() * SECOND as f64) as u64
}

/// The work of a node of a model whose expressions have `size` nodes, apart from the
/// factorizations of its LPs ([`crate::work::lu_tally`]).
pub fn node_work(size: u64) -> u64 {
    NODE + NODE_SIZE * size
}

/// The time `work` would take at [`SECOND`] units a second.
pub fn work_time(work: u64) -> Duration {
    Duration::from_nanos(work.saturating_mul(1_000_000_000 / SECOND))
}

/// `DISCOPT_UNI_WIDTH_SHARE`: [`SpatialTreeConfig::uni_width_share`] of the search. Default ON; `0` opts
/// out, for a comparison (performance-plan section 300).
fn uni_width_share_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_UNI_WIDTH_SHARE") {
        Err(_) => true,
        Ok(v) => super::spatial_build::not_zero("DISCOPT_UNI_WIDTH_SHARE", &v),
    })
}

/// `DISCOPT_SPATIAL_STRONG_BRANCH`: [`SpatialTreeConfig::spatial_reliability`] of the search is 1.
/// Default ON; `0` opts out, for a comparison (performance-plan section 318).
fn spatial_strong_branch_enabled() -> bool {
    match std::env::var("DISCOPT_SPATIAL_STRONG_BRANCH") {
        Err(_) => true,
        Ok(v) => super::spatial_build::not_zero("DISCOPT_SPATIAL_STRONG_BRANCH", &v),
    }
}

/// Rounds of tangent cuts on the Euclidean norms per node.
pub const NORM_CUT_ROUNDS: usize = 5;

/// The search options `Model.solve()` ships, less those that need a Python callback.
pub fn default_tree_config(spec: &SpatialKernelSpec) -> SpatialTreeConfig {
    let n_terms = spec.terms.len() + spec.uni_terms.len();
    let per_node = 9 * spec.n_cols + 3 * (spec.fixed_rows.len() + 4 * n_terms) + 256;
    SpatialTreeConfig {
        max_open_nodes: (FRONTIER_BYTES / per_node).max(1000),
        pseudocost_branching: true,
        pseudocost_reliability: 1,
        inference_weight: 0.3,
        strong_branch_warm: true,
        warm_start_children: true,
        cut_rounds_root: 30,
        cut_rounds_node: 3,
        cut_split_forms: true,
        uni_cut_rounds_root: 300,
        uni_cut_rounds_node: 3,
        minor_cut_rounds_root: 60,
        mip_cut_rounds_root: 40,
        int_fix_probe: true,
        spatial_score: true,
        uni_width_share: uni_width_share_enabled(),
        spatial_pscost_weight: 0.9,
        spatial_reliability: usize::from(spatial_strong_branch_enabled()),
        spatial_midpull: 0.75,
        no_side: NO_SIDE,
        undecided_unpropagated_retry: true,
        node_lp_slack_retry: true,
        held_width_share: true,
        blf_width_share: true,
        form_row_range: true,
        norm_cut_rounds: if spec.norm_terms.is_empty() {
            0
        } else {
            NORM_CUT_ROUNDS
        },
        dual_proof_propagation: true,
        ..SpatialTreeConfig::default()
    }
}

/// The middle of a box, 1 inside the finite end of a side that is open.
pub fn box_centre(lo: &[f64], hi: &[f64]) -> Vec<f64> {
    (lo.iter().zip(hi))
        .map(|(&l, &u)| match (l.is_finite(), u.is_finite()) {
            (true, true) => 0.5 * l + 0.5 * u,
            (true, false) => l + 1.0,
            (false, true) => u - 1.0,
            (false, false) => 0.0,
        })
        .collect()
}

/// Nesting past which a nonlinear model is refused, because bound propagation and the
/// local solver recurse: 1,000 levels overflow the 2 MB stack of a native thread in a
/// debug build, 5,000 the 1 MB of a `wasm32-wasip1` module. MINLPLib stays below 50.
const MAX_NESTING: usize = 500;

/// Refuse a model whose expressions are nested so deeply that solving it could
/// overflow the stack. A sum counts once however many terms it has if it is one
/// `SumOver`; a chain of binary additions counts each.
pub fn check_nesting(model: &ModelRepr) -> Result<(), BuildRefusal> {
    // The arena stores operands before their operators, so this needs no recursion.
    let mut depth = vec![0usize; model.arena.len()];
    for k in 0..depth.len() {
        let node = model.arena.get(ExprId(k));
        if var_leaf(model, node).is_some() {
            continue;
        }
        // What has no operands here is refused by `PointCheck` under its own name.
        for ch in operands(node).unwrap_or_default() {
            depth[k] = depth[k].max(depth.get(ch.0).map_or(0, |d| d + 1));
        }
        if depth[k] > MAX_NESTING {
            return Err(BuildRefusal {
                kind: RefusalKind::TooDeep,
                detail: format!("expressions nested more than {MAX_NESTING} deep"),
            });
        }
    }
    Ok(())
}

/// The declared box tightened by FBBT, or `None` when it proves the model
/// infeasible.
pub fn root_box(model: &ModelRepr, deadline: Option<Instant>) -> Option<(Vec<f64>, Vec<f64>)> {
    let tight = fbbt_until(model, FBBT_SWEEPS, FBBT_TOL, deadline);
    let (mut lo, mut hi) = (vec![0.0; model.n_vars], vec![0.0; model.n_vars]);
    for (v, t) in model.variables.iter().zip(&tight) {
        for k in 0..v.size {
            let (l, u) = declared_bounds(v, k);
            let (l, u) = (l.max(t.lo), u.min(t.hi));
            // FBBT writes an empty interval as `[inf, -inf]`, where a relative test
            // compares inf with inf.
            let far = l > u && (l.is_infinite() || u.is_infinite());
            if far || l > u + CROSSED_TOL * l.abs().max(u.abs()).max(1.0) {
                return None;
            }
            (lo[v.offset + k], hi[v.offset + k]) = (l.min(u), l.max(u));
        }
    }
    let before = (lo.clone(), hi.clone());
    domain_box(model, &mut lo, &mut hi);
    for j in 0..lo.len() {
        let (l, u) = (lo[j], hi[j]);
        if l > u + CROSSED_TOL * l.abs().max(u.abs()).max(1.0) {
            return None;
        }
        if l > u {
            (lo[j], hi[j]) = (before.0[j], before.1[j]);
        }
    }
    // `x^2 + 2 x + 3 <= 0` has no point, and each sweep only moves the upper end of `x` further
    // out. An end past the infinity of the LP is none that the LP can hold: the declared one
    // stays.
    for v in &model.variables {
        for k in 0..v.size {
            let (l, u) = declared_bounds(v, k);
            let j = v.offset + k;
            if lo[j] >= LP_INF && l < LP_INF {
                lo[j] = l;
            }
            if hi[j] <= -LP_INF && u > -LP_INF {
                hi[j] = u;
            }
        }
    }
    Some((lo, hi))
}

/// Solve `model` to global optimality, or refuse it by name.
pub fn solve_spatial(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    solve_spatial_with(model, opts, None)
}

/// One good point by `local` alone, from `opts.start` and from the middle of the box:
/// [`SolveStatus::Feasible`] with a point, [`SolveStatus::Unresolved`] without.
pub fn first_point(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut dyn LocalSolver,
) -> Result<Solution, BuildRefusal> {
    let _scope = opts.scope();
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    check_nesting(model)?;
    let mut check = PointCheck::new(model)
        .map_err(|detail| BuildRefusal {
            kind: RefusalKind::Function,
            detail,
        })?
        .switched(opts.switched)
        .completed(opts.completion.clone());
    let start = opts.start.as_deref();
    let given = start.and_then(|s| check.check(s).ok());
    let bounds = root_box(model, deadline);
    let mut points = Points {
        check,
        count: usize::from(given.is_some()),
        best: given,
        tidy: None,
        sign: match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        },
        offset: 0.0,
        judge: opts.judge.clone().map(Judged::new),
        first: opts.first_point.clone(),
        gap: (opts.rel_gap, opts.abs_gap),
    };
    points.note();
    let mut counts = (0, 0, 0);
    if let Some(bounds) = bounds {
        let mut search = LocalSearch::new(model, local, bounds, deadline);
        search.limit = crate::clock::limit();
        search.open(start, None, &mut points);
        if points.best.is_none() {
            search.hunt(&mut points);
        }
        counts = (
            search.calls,
            search.improvements,
            search.solver.iterations(),
        );
    }
    let best = points.best;
    Ok(Solution {
        method: SolveMethod::Local,
        status: match best {
            Some(_) => SolveStatus::Feasible,
            None => SolveStatus::Unresolved,
        },
        objective: best.as_ref().map(|p| p.objective),
        x: best.map(|p| p.x),
        bound: None,
        nodes: 0,
        rejected_points: 0,
        local_calls: counts.0,
        local_improvements: counts.1,
        local_iterations: counts.2,
        root_bound: None,
        root_at: None,
        infeasible_how: None,
        refuted: None,
        bound_contradicted: false,
        warning: None,
        solutions: points.count,
    })
}

/// [`solve_spatial`], with `local` looking for feasible points during the search.
pub fn solve_spatial_with(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: Option<&mut dyn LocalSolver>,
) -> Result<Solution, BuildRefusal> {
    let told = debug::search("spatial", model, true);
    let answer = search_spatial(model, opts, local, &told);
    told.answers(&answer);
    answer
}

fn search_spatial(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: Option<&mut dyn LocalSolver>,
    told: &debug::Scope,
) -> Result<Solution, BuildRefusal> {
    let _scope = opts.scope();
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    check_nesting(model)?;
    let refusal = |kind, detail| BuildRefusal { kind, detail };
    let check = PointCheck::new(model).map_err(|detail| refusal(RefusalKind::Function, detail))?;
    let mut check = (check.switched(opts.switched))
        .on_the_way(opts.on_the_way)
        .completed(opts.completion.clone());
    let start = opts.start.as_deref();
    if start.is_some_and(|s| s.len() != model.n_vars) {
        let detail = "the start has not one value per variable".into();
        return Err(refusal(RefusalKind::BadBox, detail));
    }
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    // A complete start the model accepts. NaN never passes the check.
    let mut given = (start.and_then(|s| check.check(s).ok())).filter(|p| {
        opts.judge
            .as_ref()
            .is_none_or(|j| j.keeps(&p.x, Some(p.objective)))
    });
    let zeros = opts.completion.as_ref().map_or(&[][..], |c| c.zeros());
    let shape = (opts.memory.as_ref()).and_then(|m| Some((m, Shape::of(model)?.with_zeros(zeros))));
    let before = shape.as_ref().and_then(|(m, shape)| m.tree(shape));
    let goes_on = before.is_some();
    // Its best point is not on its rows where the start is there in its place.
    let last = (before.as_ref().zip(shape.as_ref()))
        .filter(|_| !opts.on_the_way)
        .and_then(|((tree, column), (_, shape))| tree.point(shape, column, model))
        .and_then(|x| check.check(&x).ok());
    let goes_on = last.is_some() || (goes_on && opts.on_the_way && given.is_some());
    if let Some(p) = last {
        let better = |g: &CheckedPoint| sign * p.objective < sign * g.objective;
        if given.as_ref().is_none_or(better) {
            given = Some(p);
        }
    }
    let part = within("root box");
    let whole = root_box(model, deadline);
    drop(part);
    let Some((lo, hi)) = whole else {
        // A point that passes inside its tolerances leaves "infeasible" unproved.
        let status = match given {
            Some(_) => SolveStatus::Unresolved,
            None => SolveStatus::Infeasible,
        };
        return Ok(without_nodes(status, given));
    };
    let mut build = build_spatial_spec(model, &lo, &hi, deadline)?;
    build.spec.zeros = zeros.to_vec();
    if let Some(j) = build.past.filter(|_| opts.others_follow) {
        return Err(BuildRefusal {
            kind: RefusalKind::PastSentinel,
            detail: format!("column {j} lies wholly past the LP infinity"),
        });
    }
    let offset = build.offset;
    told.values(sign, offset);
    attach_form_row_ranges(&mut build.spec);
    let lp = lp_options();

    // The search adopts a point only at the value the model gives it, and only if
    // the model accepts it. The best such point is kept here, integers rounded.
    let mut incumbent = given.as_ref().map(|p| sign * p.objective - offset);
    let accepted = given.is_some();
    let points = RefCell::new(Points {
        check,
        count: usize::from(accepted),
        best: given,
        tidy: None,
        sign,
        offset,
        judge: opts.judge.clone().map(Judged::new),
        first: opts.first_point.clone(),
        gap: (opts.rel_gap, opts.abs_gap),
    });
    points.borrow().note();
    let mut rejected_points = 0;
    let mut price = |x: &[f64], _lp: f64| match points.borrow_mut().offer(x) {
        Some(value) => IncumbentPrice::Value(value),
        None => {
            rejected_points += 1;
            IncumbentPrice::Reject
        }
    };
    let started = Instant::now();
    let mut search =
        local.map(|solver| LocalSearch::new(model, solver, (lo.clone(), hi.clone()), deadline));
    if let Some(s) = search.as_mut() {
        s.limit = crate::clock::limit();
        s.finder = opts.finder.clone();
        s.near_points = opts.extra.near_points;
    }
    // Before the local solves, which go further and further out on such a model.
    if let Some(ask) = &opts.no_end {
        let unbounded = |spec: &SpatialKernelSpec| {
            let root = solve_spatial_node(spec, &spec.global_lo, &spec.global_hi, false, &lp);
            root.status != LpStatus::Infeasible && root.bound <= -1e20
        };
        let tightened = || {
            let limit = Instant::now() + tightening_time(deadline);
            let work = is_deterministic().then(tightening_work);
            let (lo, hi, _) = tighten_root_within(&build.spec, None, &lp, Some(limit), work)?;
            let mut build = build_spatial_spec(model, &lo, &hi, deadline).ok()?;
            attach_form_row_ranges(&mut build.spec);
            Some(build.spec)
        };
        let no_bound = unbounded(&build.spec) && tightened().is_none_or(|spec| unbounded(&spec));
        if no_bound && ask.ask(When::Root) {
            return Ok(without_nodes(
                SolveStatus::Unresolved,
                points.into_inner().best,
            ));
        }
    }
    // The search before has looked where this would.
    if let Some(s) = search.as_mut().filter(|_| !goes_on) {
        let _part = within("first points");
        let start = start.filter(|_| !accepted);
        let found = s.open(start, Some(&build.spec), &mut points.borrow_mut());
        incumbent = found.map_or(incumbent, |v| Some(incumbent.map_or(v, |h| h.min(v))));
    }
    let part = within("root tightening");
    let meet = |spec: &mut SpatialKernelSpec| {
        let best = points.borrow().best.as_ref().map(|p| p.x.clone());
        poly_cuts::add(spec, &best.unwrap_or_else(|| box_centre(&lo, &hi)));
        flows::add(spec);
    };
    meet(&mut build.spec);
    let limit = Instant::now() + tightening_time(deadline);
    let work = is_deterministic().then(tightening_work);
    // No point of the box is worth more: the tree says so before its first LP.
    let best_of_box = incumbent.is_some_and(|v| {
        v <= box_floor(&build.spec.c, &build.spec.global_lo, &build.spec.global_hi)
    });
    let tight = (root_tighten_enabled() && !best_of_box)
        .then(|| tighten_root_within(&build.spec, incumbent, &lp, Some(limit), work))
        .flatten();
    if let Some((lo, hi, _)) = tight {
        // The rows that depend on the box are built again on the smaller one.
        if let Ok(mut tight) = build_spatial_spec(model, &lo, &hi, deadline) {
            if (tight.sense_sign, tight.offset) == (sign, offset) {
                attach_form_row_ranges(&mut tight.spec);
                tight.spec.zeros = zeros.to_vec();
                meet(&mut tight.spec);
                build = tight;
            }
        }
    }
    drop(part);
    if opts.extra.root_cuts {
        let _part = within("root cuts");
        let limit = Instant::now() + tightening_time(deadline);
        let made = root_cuts::add(model, &mut build.spec, &lp, Some(limit));
        if let Some(log) = &opts.log {
            log.line(&format!("{made} cuts of the relaxation"));
        }
    }
    if let Some(s) = search.as_mut() {
        if incumbent.is_none() && opts.extra.lp_dive && s.integer.contains(&true) {
            s.relaxation = Some((LpDive::new(build.spec.clone(), &lp), opts.log.clone()));
        }
    }
    told.columns(model, |names| build.spec.lifted(names));
    let config = SpatialTreeConfig {
        deadline,
        max_nodes: opts.max_nodes,
        initial_incumbent: incumbent,
        gap_tol: f64::INFINITY, // the two tolerances below decide
        rel_gap_tol: opts.rel_gap,
        abs_gap_tol: opts.abs_gap,
        obj_offset: offset,
        // The hook then also runs on fractional points before any bound is known. With
        // the infinite `gap_tol` above, only `gap_closed`'s refusal of a `-inf` bound
        // keeps a point found that early from passing for a proof.
        hook_fractional_points: true,
        hook_near_tol: if opts.extra.near_points {
            NEAR_TOL
        } else {
            0.0
        },
        plunge: if opts.extra.plunge {
            PlungeRule::Narrower
        } else {
            PlungeRule::Off
        },
        plunge_min_gap: PLUNGE_GAP,
        plunge_max_quot: PLUNGE_QUOT,
        lns_hook_every: NEAR_EVERY,
        deterministic: opts.trial || is_deterministic(),
        ..default_tree_config(&build.spec)
    };
    let nodes = Cell::new(0);
    // Without an objective there is no bound to raise.
    let priced = build.spec.c.iter().any(|&c| c != 0.0);
    // Under `determine` it is left out: when it is called, how long it runs and whether it is
    // called again are shares of the tree's time (`MILP_SHARE`, `MILP_GONE`, `MILP_REST`)
    // with no count to stand in for them. Measured on the in-repo corpus with it in: tspn10
    // ended `optimal` with two objectives in 4 deterministic solves beside 2 busy loops.
    let milp = opts.extra.relaxation_milp
        && !is_deterministic()
        && priced
        && build.spec.integrality.contains(&true);
    if let Some(s) = search.as_mut() {
        s.after_milp = milp;
    }
    let search = search.map(RefCell::new);
    // Where someone listens, also for the points that a debugger offers (#2933).
    let mut hook =
        (search.is_some() || debug::is_heard()).then_some(|x: &[f64], incumbent: Option<f64>| {
            let points = &mut *points.borrow_mut();
            if let Some(x) = debug::offered() {
                return points.offer(&x).map(|v| (v, x));
            }
            let s = &mut *search.as_ref()?.borrow_mut();
            s.nodes = nodes.get();
            s.during(x, incumbent, points)
        });
    let mut near = search.as_ref().map(|s| {
        |c: &LnsHookCall| {
            if c.node_count == 1 {
                return None; // `during` was asked there
            }
            let s = &mut *s.borrow_mut();
            s.nodes = c.node_count;
            s.near_node(c.x, c.incumbent?, &mut points.borrow_mut())
        }
    });
    let mut monitor = Monitor::new(opts);
    let (stopped, endless) = (Cell::new(false), Cell::new(false));
    let watched = !monitor.is_idle();
    let mut no_end = opts.no_end.as_ref();
    let mut watch = |p: &TreeProgress| {
        nodes.set(p.node_count);
        let late = p.node_count >= NO_BOUND_NODES && p.bound <= -1e20;
        if is_endless(p) || (late && no_end.take().is_some_and(|a| a.ask(When::Late))) {
            endless.set(true);
            return true;
        }
        if !watched {
            return false;
        }
        let own = |v: f64| sign * (v + offset);
        stopped.set(monitor.step(
            p.node_count,
            p.open_nodes,
            own(p.bound),
            p.incumbent.map(own),
        ));
        stopped.get()
    };
    let mut record = shape.as_ref().map(|(memory, _)| {
        let old = before.and_then(|(tree, column)| tree.record(&build.spec, &column, offset));
        if old.is_some() {
            memory.tree_used();
        }
        old.unwrap_or_else(Record::new)
    });
    let mut region = |lo: &[f64], hi: &[f64], bound: f64| {
        let points = &mut *points.borrow_mut();
        match points.check.region(lo, hi) {
            Region::Empty => Some(Known::Value(f64::INFINITY)),
            // A refused point leaves the box with none.
            Region::Point(p) => {
                let nothing = points.judge.is_some().then_some(f64::INFINITY);
                points.offer(&p.x).or(nothing).map(Known::Value)
            }
            Region::Open => {
                let judge = points.judge.as_mut()?;
                let ends = points.check.ends(lo, hi);
                judge.known(&ends, &build.spec.integrality, bound, &config)
            }
        }
    };
    let asking = Asking::of(model).map(|a| a.valued(sign, offset));
    let mut solve_milp = |incumbent: Option<f64>, _: f64| -> FloorHookReply {
        let points = &mut *points.borrow_mut();
        let mut search = search.as_ref().map(|s| s.borrow_mut());
        let cutoff = points.value().into_iter().chain(incumbent).reduce(f64::min);
        let begun = Instant::now();
        let left = deadline.map_or(Duration::MAX, |d| d.saturating_duration_since(begun));
        let most = left.as_secs_f64() * MILP_SHARE;
        let time = Duration::from_secs_f64(most.min(started.elapsed().as_secs_f64() * MILP_GONE));
        let found = relaxation_milp::solve(&build.spec, opts, cutoff, begun + time);
        let near = Instant::now() + time.mul_f64(MILP_NEAR).max(MILP_NEAR_MIN);
        let near = deadline.map_or(near, |d| near.min(d));
        for x in &found.points {
            if let Some(x) = slp::solve(&build.spec, x, &lp, near) {
                points.offer(&x[..lo.len()]);
            }
        }
        if let Some(log) = &opts.log {
            let bound = found.bound.map_or("no bound".into(), |b| {
                format!("bound {}", sign * (b + offset))
            });
            log.line(&format!(
                "MILP of the relaxation: {bound}, {} nodes, {} points",
                found.nodes,
                found.points.len()
            ));
        }
        if let Some(s) = search.as_mut() {
            s.after_milp = false;
            if points.best.is_none() && !s.hunted {
                s.hunt(points);
            }
        }
        let best = points.best.as_ref().map(|p| p.x.clone());
        FloorHookReply {
            // It holds for what is better than the cutoff, which the reply's point can be.
            floor: (found.bound).map(|b| cutoff.map_or(b, |c| b.min(c))),
            point: points.value().zip(best),
            next_after_s: (!found.ended).then_some(time.as_secs_f64() * MILP_REST),
        }
    };
    let milp = milp.then_some(&mut solve_milp as &mut FloorHook);
    let milp_after = hunt_after(started, deadline).saturating_sub(started.elapsed());
    let tree = debug::tree();
    debug::takes_steering();
    let began = Instant::now();
    let r = solve_spatial_tree_recorded(
        &build.spec,
        &config,
        &lp,
        hook.as_mut().map(|h| h as &mut PrimalHook),
        near.as_mut().map(|h| h as &mut LnsHook),
        Some(&mut price),
        milp,
        milp_after.as_secs_f64(),
        Some(&mut watch as &mut WatchFn),
        record.as_mut(),
        Some(&mut region as &mut RegionFn),
        asking.as_ref(),
    );
    drop(tree);
    if let Some(log) = opts.log.as_ref().filter(|_| endless.get()) {
        log.line("the search ends: a point is worth more than any bound it could prove");
    }
    let (local_calls, local_improvements, local_iterations) = search.map_or((0, 0, 0), |s| {
        let s = s.into_inner();
        (s.calls, s.improvements, s.solver.iterations())
    });
    if r.status == TreeStatus::Optimal && r.bound.is_finite() {
        let mut points = points.borrow_mut();
        points.settle(|v| {
            let most = opts.abs_gap.max(opts.rel_gap * (v + offset).abs());
            v - r.bound <= most
        });
    }
    let Points {
        best,
        count: solutions,
        ..
    } = points.into_inner();

    // #1296: the tree's own tests (`beats`), and the best checked point against the bound of
    // the root, which holds for every point of the model.
    let contradicted = r.bound_contradicted
        || best.as_ref().is_some_and(|p| {
            crate::bnb::spatial_tree::beats(sign * p.objective - offset, r.root_bound)
        });
    if contradicted {
        if let Some(log) = opts.log.as_ref() {
            log.line(
                "WARNING: a point of the model lies below a bound the search proved for it; \
                 the search proves nothing (#1296)",
            );
        }
    }
    // The leaves of a contradicted tree hold no proof for the next search.
    if let (Some((memory, shape)), Some(record), false) = (shape, &record, contradicted) {
        // The least value that anything was cut off with.
        let value = best.as_ref().map(|p| sign * p.objective - offset);
        let value = [value, incumbent, r.incumbent].into_iter().flatten();
        let x = best.as_ref().map(|p| p.x.clone());
        let value = value.reduce(f64::min);
        let tree = KeptTree::of(shape, &build.spec, record, value, offset, x);
        memory.keep(tree);
    }

    let status = match r.status {
        TreeStatus::Optimal if contradicted => SolveStatus::Unresolved,
        TreeStatus::Optimal => SolveStatus::Optimal,
        // The tree does not say this while it holds a point. If it ever did, a point
        // that passes inside its tolerances would leave "infeasible" unproved.
        TreeStatus::Infeasible if best.is_some() => SolveStatus::Unresolved,
        TreeStatus::Infeasible => SolveStatus::Infeasible,
        TreeStatus::TimeLimit if endless.get() => SolveStatus::Unresolved,
        TreeStatus::TimeLimit if stopped.get() => SolveStatus::Interrupted,
        TreeStatus::TimeLimit => SolveStatus::TimeLimit,
        TreeStatus::NodeLimit => SolveStatus::NodeLimit,
        TreeStatus::Exhausted | TreeStatus::Declined => SolveStatus::Unresolved,
    };
    let objective = best.as_ref().map(|p| p.objective);
    // The tree's bound is on its own side of its incumbent; the point's objective
    // can sit inside the gap below it, never the other way round for a reader.
    let own = |b: f64| sign * objective.map_or(b + offset, |o| (b + offset).min(sign * o));
    // Past the infinity of the LP layer a bound says nothing.
    let bound = (r.bound.abs() < 1e20 && !contradicted).then(|| own(r.bound));
    // Infinite where the root region had nothing better than the incumbent.
    let root =
        bound.and((r.root_bound > f64::NEG_INFINITY).then(|| own(r.root_bound.min(r.bound))));
    Ok(Solution {
        method: SolveMethod::Spatial,
        status,
        x: best.map(|p| p.x),
        objective,
        bound,
        nodes: r.node_count,
        rejected_points,
        local_calls,
        local_improvements,
        local_iterations,
        root_bound: root,
        root_at: Some(began + Duration::from_secs_f64(r.root_time_s)),
        infeasible_how: None,
        refuted: None,
        bound_contradicted: contradicted,
        warning: None,
        solutions,
    })
}

/// The answer of a spatial search that ends before its first node.
fn without_nodes(status: SolveStatus, point: Option<CheckedPoint>) -> Solution {
    Solution {
        method: SolveMethod::Spatial,
        status,
        objective: point.as_ref().map(|p| p.objective),
        solutions: usize::from(point.is_some()),
        x: point.map(|p| p.x),
        bound: None,
        nodes: 0,
        rejected_points: 0,
        local_calls: 0,
        local_improvements: 0,
        local_iterations: 0,
        root_bound: None,
        root_at: None,
        infeasible_how: None,
        refuted: None,
        bound_contradicted: false,
        warning: None,
    }
}

/// How long a search that began at `started` goes on before it looks for what it lacks.
fn hunt_after(started: Instant, deadline: Option<Instant>) -> Duration {
    deadline.map_or(HUNT_AT, |d| {
        let whole = d.saturating_duration_since(started);
        HUNT_AT.min(whole.mul_f64(HUNT_AFTER))
    })
}

/// The nodes after which a search without a bound asks [`SolveOptions::no_end`]. Sides that the
/// user wrote far out have a bound after the first splits.
const NO_BOUND_NODES: usize = 20;

/// Whether the best point is worth more than any bound the search could still prove: from 1e20
/// on a number is no bound to the LP layer. The objective of such a model has no end, or none
/// that a relaxation can show, and every further node only finds a point further out.
///
/// Not in the first nodes: a side the user wrote can be as far out as 9.9e19, and then a bound
/// comes with the first splits.
fn is_endless(p: &TreeProgress) -> bool {
    p.node_count >= 100 && p.bound <= -1e20 && p.incumbent.is_some_and(|v| v <= -1e19)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nl_parser::{parse_nl, parse_nl_file};

    fn load(name: &str) -> ModelRepr {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        parse_nl_file(&format!("{dir}/{name}.nl")).unwrap()
    }

    fn solve(m: &ModelRepr) -> Solution {
        let opts = SolveOptions {
            max_nodes: 200_000,
            ..SolveOptions::default()
        };
        solve_spatial(m, &opts).unwrap()
    }

    /// The box alone bounds the objective, so a point of that value needs no node, no LP, and
    /// no bound a little below it: any point under a constant objective, and one without
    /// residual under a square. MINLPLib camcns had its point at 2 s and searched until 10 s.
    #[test]
    fn a_point_at_the_least_value_of_the_box_ends_the_search() {
        let head = "g3 1 1 0\n 2 1 1 0 1\n 1 1\n 0 0\n 2 2 2\n 0 0 0 1\n 0 0 0 0 0\n 2 2\n 0 0\n \
                    0 0 0 0 0\nC0\no2\nv0\nv1\n";
        let tail = "r\n4 2\nb\n0 0 5\n0 0 5\nk1\n1\nJ0 2\n0 0\n1 0\nG0 2\n0 0\n1 0\n";
        let square = "o5\no0\no2\nv0\nv1\nn-2\nn2\n";
        for (sense, objective, value) in [
            (0, "n3\n".to_string(), 3.0),
            (1, "n3\n".to_string(), 3.0),
            (0, square.to_string(), 0.0),
            (1, format!("o16\n{square}"), 0.0),
        ] {
            let m = parse_nl(&format!("{head}O0 {sense}\n{objective}{tail}")).unwrap();
            let opts = SolveOptions {
                start: Some(vec![1.0, 2.0]),
                ..SolveOptions::default()
            };
            let s = solve_spatial(&m, &opts).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal, "{sense} {objective}");
            assert_eq!(
                (s.nodes, s.objective, s.bound),
                (0, Some(value), Some(value))
            );
            // Without the point the search has to find one, and ends with the same value.
            let s = solve(&m);
            assert_eq!(s.status, SolveStatus::Optimal, "{sense} {objective}");
            assert!((s.objective.unwrap() - value).abs() <= 1e-6);
        }
    }

    /// #2925: a point 5e-7 outside the row of `min c (x - 2), x >= 2` counts as 0. Where a gap of
    /// 1e-9 is asked for it counts as it is, for the tree has that tolerance too, and
    /// [`Points::offer_moved`] refuses it; one that would cost more than 1e-6 still moves.
    #[test]
    fn a_point_counts_with_its_value_on_the_rows_2925() {
        let text = "g3 1 1 0\n 1 1 1 0 0\n 0 0\n 0 0\n 0 0 0\n 0 0 0 1\n 0 0 0 0 0\n 1 1\n 0 0\n \
                    0 0 0 0 0\nC0\nn0\nO0 0\nnC\nr\n2 2\nb\n0 0 5\nk0\nJ0 1\n0 1\nG0 1\n0 K\n";
        for (scale, gap, moved) in [
            (1.0, (1e-4, 1e-6), true),
            (1.0, (1e-9, 1e-9), false),
            (1e3, (1e-9, 1e-9), true),
        ] {
            let text = text.replace('K', &format!("{scale}"));
            let m = parse_nl(&text.replace("nC", &format!("n{}", -2.0 * scale))).unwrap();
            let offer = |strict: bool| {
                let mut points = Points {
                    check: PointCheck::new(&m).unwrap(),
                    best: None,
                    count: 0,
                    sign: 1.0,
                    offset: 0.0,
                    judge: None,
                    first: None,
                    gap,
                    tidy: None,
                };
                let x = [2.0 - 5e-7];
                match strict {
                    true => points.offer_moved(&x),
                    false => points.offer(&x),
                }
            };
            let on_the_row = |v: f64| v.abs() <= 1e-12 * scale;
            assert_eq!(on_the_row(offer(false).unwrap()), moved);
            assert_eq!(offer(true).is_some_and(on_the_row), moved);
        }
    }

    /// #1296: a root bound raised above the optimum certifies nothing once a point below it is
    /// found. Before the tree compared its points with its bounds, both came back `Optimal` at
    /// their optimum, with the bound clamped to it at the end, which hid that it was wrong.
    ///
    /// `nvs13` again with the bounds of the nodes below its root raised instead, to the same
    /// value: the root is honest, and its descendants are wrong.
    #[test]
    fn a_contradicted_tree_certifies_nothing_1296() {
        use crate::bnb::spatial_tree::wrong_bound;
        use std::cell::Cell;
        use std::rc::Rc;
        let mut asserted = 0usize;
        for (name, root_only) in [("nvs13", true), ("st_e13", true), ("nvs13", false)] {
            let m = load(name);
            let honest = solve(&m);
            assert_eq!(honest.status, SolveStatus::Optimal, "{name}");
            assert!(!honest.bound_contradicted, "{name}");
            let (opt, root) = (honest.objective.unwrap(), honest.root_bound.unwrap());
            // In the tree's units, which differ by a constant: 1e-3 over the optimum.
            let delta = opt - root + 1e-3;
            let at_root = Rc::new(Cell::new(f64::NAN));
            let seen = at_root.clone();
            wrong_bound::arm(move |node, bound, _| {
                if node == 1 {
                    seen.set(bound);
                }
                match (node == 1, root_only) {
                    (true, true) => bound + delta,
                    (false, false) => bound.max(seen.get() + delta),
                    _ => bound,
                }
            });
            let s = solve(&m);
            let raised = wrong_bound::disarm();
            assert!(
                at_root.get().is_finite(),
                "{name}: the root was not bounded"
            );
            match root_only {
                true => assert_eq!(raised, 1, "{name}: the root's bound was not raised"),
                false => assert!(raised > 0, "{name}: no bound below the root was raised"),
            }
            assert!(s.bound_contradicted, "{name} {s:?}");
            assert_ne!(s.status, SolveStatus::Optimal, "{name} {s:?}");
            assert_eq!((s.bound, s.root_bound), (None, None), "{name} {s:?}");
            // The point is kept, and it is a point of the model.
            let x = s.x.unwrap();
            assert_eq!(PointCheck::new(&m).unwrap().check(&x).unwrap().x, x);
            asserted += 1;
        }
        assert_eq!(asserted, 3);
    }

    /// #1296, what the test cannot see: a wrong bound that no point found lies below. On
    /// `dispatch` the root's bound raised to 1e-3 over the optimum (3155.5582) leaves the
    /// search with a point at 3155.628, above it, and it certifies that point within its gap.
    /// The point that would show the bound wrong is never found, so nothing contradicts it.
    #[test]
    fn a_wrong_bound_that_no_point_lies_below_is_not_seen_1296() {
        use crate::bnb::spatial_tree::wrong_bound;
        let m = load("dispatch");
        let honest = solve(&m);
        let (opt, root) = (honest.objective.unwrap(), honest.root_bound.unwrap());
        let delta = opt - root + 1e-3;
        wrong_bound::arm(move |node, bound, _| if node == 1 { bound + delta } else { bound });
        let s = solve(&m);
        assert_eq!(wrong_bound::disarm(), 1);
        assert!(s.objective.unwrap() > opt + 1e-3, "{s:?}");
        assert!(!s.bound_contradicted, "{s:?}");
    }

    /// `minlplib.solu` optima.
    #[test]
    fn known_optima_are_certified() {
        for (name, optimum) in [("nvs13", -585.2), ("st_e13", 2.0), ("dispatch", 3155.28793)] {
            let m = load(name);
            let s = solve(&m);
            let tol = 2e-4 * f64::max(1.0, f64::abs(optimum));
            assert_eq!(s.status, SolveStatus::Optimal, "{name}");
            assert!(
                (s.objective.unwrap() - optimum).abs() <= tol,
                "{name} {s:?}"
            );
            assert!(s.bound.unwrap() <= s.objective.unwrap());
            let x = s.x.unwrap();
            assert_eq!(PointCheck::new(&m).unwrap().check(&x).unwrap().x, x);
        }
    }

    #[test]
    fn a_maximisation_reports_its_own_sign() {
        let mut m = load("nvs13");
        // max -f has the optimum of min f, negated, and an upper bound.
        m.objective = m.arena.add(crate::expr::ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: m.objective,
        });
        m.objective_sense = crate::expr::ObjectiveSense::Maximize;
        let s = solve(&m);
        assert_eq!(s.status, SolveStatus::Optimal);
        assert!((s.objective.unwrap() - 585.2).abs() <= 0.12);
        assert!(s.bound.unwrap() >= s.objective.unwrap());
    }

    #[test]
    fn an_empty_model_is_infeasible_and_a_node_limit_is_not_a_proof() {
        let m = load("nvs13");
        let opts = SolveOptions {
            max_nodes: 1,
            ..SolveOptions::default()
        };
        let s = solve_spatial(&m, &opts).unwrap();
        assert_eq!(s.status, SolveStatus::NodeLimit);
        assert!(s.bound.unwrap() <= -585.2);
        // The optimum is -585.2, so asking for -600 leaves nothing.
        let mut m = m;
        m.constraints.push(crate::expr::ConstraintRepr {
            body: m.objective,
            sense: crate::expr::ConstraintSense::Le,
            rhs: -600.0,
            name: None,
        });
        let s = solve(&m);
        assert_eq!(s.status, SolveStatus::Infeasible);
        assert!(s.x.is_none());
    }

    #[test]
    fn an_empty_box_from_propagation_is_infeasible() {
        // x^2 >= 0 for the first variable, so x^2 <= -1 empties its interval, which
        // propagation writes as [inf, -inf].
        let mut m = load("nvs13");
        let x = m.arena.add(crate::expr::ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let body = m.arena.add(crate::expr::ExprNode::BinaryOp {
            op: crate::expr::BinOp::Mul,
            left: x,
            right: x,
        });
        m.constraints.push(crate::expr::ConstraintRepr {
            body,
            sense: crate::expr::ConstraintSense::Le,
            rhs: -1.0,
            name: None,
        });
        assert_eq!(solve(&m).status, SolveStatus::Infeasible);
    }

    #[test]
    fn a_start_is_judged_like_any_point() {
        let m = load("nvs13");
        let best = solve(&m).x.unwrap();
        let run = |start: Vec<f64>, max_nodes: usize| {
            let opts = SolveOptions {
                start: Some(start),
                max_nodes,
                ..SolveOptions::default()
            };
            solve_spatial(&m, &opts)
        };
        assert_eq!(run(best.clone(), 0).unwrap().x, Some(best.clone()));
        let mut part = best.clone();
        part[0] = f64::NAN;
        for start in [best, part, vec![1e3; m.n_vars]] {
            let s = run(start, usize::MAX).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal);
            assert!((s.objective.unwrap() + 585.2).abs() <= 0.06);
        }
        assert!(run(vec![0.0], 0).is_err());
    }

    #[test]
    fn a_watched_search_reports_and_stops() {
        use std::sync::Mutex;
        let m = load("nvs13");
        let plain = solve(&m);
        let lines = Arc::new(Mutex::new(Vec::new()));
        let flag = Arc::new(AtomicBool::new(false));
        let (sink, stop) = (Arc::clone(&lines), Arc::clone(&flag));
        let mut opts = SolveOptions {
            interrupt: Some(Arc::clone(&flag)),
            log: Some(Log::new(move |l| {
                let mut lines = sink.lock().unwrap();
                lines.push(l.to_string());
                if lines.len() == 4 {
                    stop.store(true, Ordering::Relaxed);
                }
            })),
            ..SolveOptions::default()
        };
        let s = solve_spatial(&m, &opts).unwrap();
        assert_eq!(s.status, SolveStatus::Interrupted);
        assert!(s.nodes < plain.nodes && s.bound.unwrap() <= -585.2);
        assert_eq!(lines.lock().unwrap().len(), 4);
        // Watching alone changes nothing.
        flag.store(false, Ordering::Relaxed);
        opts.log = Some(Log::new(|_| {}));
        let s = solve_spatial(&m, &opts).unwrap();
        assert_eq!((s.nodes, s.objective), (plain.nodes, plain.objective));
    }

    /// A local solver with a fixed answer that checks what it is asked.
    struct Fixed(Vec<f64>, Vec<bool>, usize);

    impl LocalSolver for Fixed {
        fn solve(&mut self, x0: &[f64], lo: &[f64], hi: &[f64], e: Effort) -> Option<Vec<f64>> {
            assert!(e.time <= LOCAL_CALL_MAX && e.iterations >= Some(LOCAL_ITERATIONS));
            self.2 += 1;
            for j in 0..x0.len() {
                assert!(lo[j] <= x0[j] && x0[j] <= hi[j]);
                assert!(self.2 == 1 || !self.1[j] || (lo[j] == hi[j] && lo[j].fract() == 0.0));
            }
            Some(self.0.clone())
        }
    }

    #[test]
    fn a_local_point_counts_only_if_the_model_accepts_it() {
        let m = load("nvs13");
        let integer = vec![true; m.n_vars];
        let one_node = SolveOptions {
            max_nodes: 1,
            ..SolveOptions::default()
        };
        let run = |x: Vec<f64>, opts: &SolveOptions| {
            solve_spatial_with(&m, opts, Some(&mut Fixed(x, integer.clone(), 0))).unwrap()
        };
        let best = solve(&m).x.unwrap();
        assert!(solve_spatial(&m, &one_node).unwrap().x.is_none());
        let s = run(best.clone(), &one_node);
        assert!(s.local_calls > 1 && s.local_improvements == 1, "{s:?}");
        assert_eq!(s.x.as_ref(), Some(&best));

        // The optimum moved outside the box (its objective would be better), and one
        // that is not a number: neither may prune, so the answer is unchanged.
        for bad in [vec![1e3; m.n_vars], vec![f64::NAN; m.n_vars]] {
            let s = run(bad, &SolveOptions::default());
            assert!(s.local_calls > 0 && s.local_improvements == 0, "{s:?}");
            assert_eq!(s.status, SolveStatus::Optimal);
            assert!((s.objective.unwrap() + 585.2).abs() <= 0.06);
        }
    }

    /// From a poor point the searches near it reach a better one, and any point they
    /// return is one the model accepts at the value they name.
    #[test]
    fn searches_near_a_poor_point_improve_it() {
        let m = load("nvs13");
        let best = solve(&m);
        let (x, value) = (best.x.unwrap(), best.objective.unwrap());
        let mut check = PointCheck::new(&m).unwrap();
        let poor = (0..x.len())
            .flat_map(|j| [(j, -2.0), (j, 2.0), (j, -3.0), (j, 3.0)])
            .find_map(|(j, by)| {
                let mut y = x.clone();
                y[j] += by;
                check.check(&y).ok().filter(|p| p.objective > value + 1.0)
            })
            .expect("nvs13 has a feasible point 2 or 3 from its best in one variable");
        let mut points = Points {
            check,
            count: 1,
            sign: 1.0,
            offset: 0.0,
            best: Some(poor.clone()),
            tidy: None,
            judge: None,
            first: None,
            gap: (1e-4, 1e-6),
        };
        let (lo, hi) = root_box(&m, None).unwrap();
        points.offset = build_spatial_spec(&m, &lo, &hi, None).unwrap().offset;
        let mut never = Fixed(vec![f64::NAN; m.n_vars], vec![true; m.n_vars], 0);
        let mut search = LocalSearch::new(&m, &mut never, (lo, hi), None);
        search.started = Instant::now() - Duration::from_secs(3600);
        let mut at = points.value().unwrap();
        for _ in 0..6 {
            search.near_failed = search.near_failed.min(1);
            if let Some((v, y)) = search.near_best(&x, at, &mut points) {
                assert!(v < at);
                assert_eq!(points.offer(&y), Some(v));
                at = v;
            }
        }
        assert!(search.near > Duration::ZERO);
        let reached = points.best.unwrap().objective;
        assert!(
            reached < poor.objective - 0.5,
            "{reached} {}",
            poor.objective
        );
    }

    /// Of two points that close the gap, the one that owes nothing to a tolerance.
    #[test]
    fn a_lead_within_the_tolerances_is_given_up() {
        let m = load("st_e13");
        let best = solve(&m).x.unwrap();
        let mut check = PointCheck::new(&m).unwrap();
        let tidy = check.check(&best).unwrap();
        for closed in [true, false] {
            let mut lead = tidy.clone();
            (lead.objective, lead.excess) = (tidy.objective - 1e-6, 1e-6);
            let mut points = Points {
                check: PointCheck::new(&m).unwrap(),
                count: 2,
                sign: 1.0,
                offset: 0.0,
                best: Some(lead.clone()),
                tidy: Some(tidy.clone()),
                judge: None,
                first: None,
                gap: (1e-4, 1e-6),
            };
            points.settle(|v| closed && v == tidy.objective);
            let kept = points.best.unwrap().objective;
            assert_eq!(kept, if closed { &tidy } else { &lead }.objective);
        }
    }

    /// The caller's finder is asked where the search has no point, once, and the model
    /// judges its answer.
    #[test]
    fn a_finder_is_asked_last_and_not_believed() {
        let m = load("dispatch");
        let best = solve(&m).x.unwrap();
        let far = vec![1e6; m.n_vars];
        let cases = [
            (Some(best.clone()), true),
            (Some(far), false),
            (Some(vec![0.0]), false),
            (None, false),
        ];
        for (answer, good) in cases {
            let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let count = Arc::clone(&asked);
            let mut points = Points {
                check: PointCheck::new(&m).unwrap(),
                count: 0,
                sign: 1.0,
                offset: 0.0,
                best: None,
                tidy: None,
                judge: None,
                first: None,
                gap: (1e-4, 1e-6),
            };
            let (lo, hi) = root_box(&m, None).unwrap();
            let mut never = Fixed(vec![f64::NAN; m.n_vars], vec![false; m.n_vars], 0);
            let mut search = LocalSearch::new(&m, &mut never, (lo, hi), None);
            search.finder = Some(PointFinder::new(move || {
                count.fetch_add(1, Ordering::Relaxed);
                answer.clone()
            }));
            search.started = Instant::now() - Duration::from_secs(3600);
            for _ in 0..2 {
                let found = search.during(&best, points.value(), &mut points);
                assert!(!found.is_some_and(|_| !good));
            }
            assert_eq!(asked.load(Ordering::Relaxed), 1);
            assert_eq!(points.best.is_some(), good);
        }
    }

    /// Three integers in 0..=2, products of them, and one continuous variable that is linear.
    fn small(seed: u64) -> ModelRepr {
        let mut random = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut int =
            |lo: i32, hi: i32| (f64::from(lo) + draw(&mut random) * f64::from(hi - lo + 1)).floor();
        let mut arena = crate::expr::ExprArena::new();
        let mut variables = Vec::new();
        for index in 0..4 {
            let (var_type, hi) = [(VarType::Integer, 2.0), (VarType::Continuous, 4.0)][index / 3];
            let (name, size, shape) = (format!("x{index}"), 1, Vec::new());
            variables.push(crate::expr::VarInfo {
                name: name.clone(),
                var_type,
                offset: index,
                size,
                shape: shape.clone(),
                lb: vec![0.0],
                ub: vec![hi],
            });
            arena.add(crate::expr::ExprNode::Variable {
                name,
                index,
                size,
                shape,
            });
        }
        let mut body = |a: &mut crate::expr::ExprArena| {
            let mut sum = Vec::new();
            for (i, k) in [(0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (1, 2), (0, 2)] {
                let (i, k) = (ExprId(i), ExprId(k));
                let op = crate::expr::BinOp::Mul;
                let mut term = a.add(crate::expr::ExprNode::Constant(int(-5, 5)));
                for right in if i == k { vec![i] } else { vec![i, k] } {
                    let left = term;
                    term = a.add(crate::expr::ExprNode::BinaryOp { op, left, right });
                }
                sum.push(term);
            }
            a.add(crate::expr::ExprNode::SumOver { terms: sum })
        };
        let mut constraints = Vec::new();
        for sense in [
            ConstraintSense::Eq,
            ConstraintSense::Le,
            ConstraintSense::Ge,
        ] {
            let body = body(&mut arena);
            constraints.push(crate::expr::ConstraintRepr {
                body,
                sense,
                rhs: (seed % 7) as f64
                    * if sense == ConstraintSense::Ge {
                        2.0
                    } else {
                        1.0
                    },
                name: None,
            });
        }
        ModelRepr {
            objective: body(&mut arena),
            arena,
            objective_sense: ObjectiveSense::Minimize,
            constraints,
            variables,
            n_vars: 4,
        }
    }

    /// The best of the last variable of [`small`], for the integers given.
    struct Line<'a>(&'a ModelRepr);

    impl LocalSolver for Line<'_> {
        fn solve(&mut self, x0: &[f64], lo: &[f64], hi: &[f64], _: Effort) -> Option<Vec<f64>> {
            assert!((0..3).all(|j| lo[j] == hi[j] && x0[j] == lo[j]));
            let at = |body: ExprId, y: f64| {
                let x = [x0[0], x0[1], x0[2], y];
                self.0.arena.evaluate(body, &x)
            };
            let (mut l, mut u) = (0.0f64, 4.0f64);
            for c in &self.0.constraints {
                let (v, slope) = (at(c.body, 0.0) - c.rhs, at(c.body, 1.0) - at(c.body, 0.0));
                for sign in [1.0, -1.0] {
                    let skip = if sign > 0.0 {
                        ConstraintSense::Ge
                    } else {
                        ConstraintSense::Le
                    };
                    match sign * slope {
                        _ if c.sense == skip => {}
                        0.0 if sign * v > 0.0 => return None,
                        s if s > 0.0 => u = u.min(-v / slope),
                        s if s < 0.0 => l = l.max(-v / slope),
                        _ => {}
                    }
                }
            }
            let down = at(self.0.objective, 1.0) >= at(self.0.objective, 0.0);
            (l <= u + 1e-9).then(|| vec![x0[0], x0[1], x0[2], if down { l } else { u }])
        }
    }

    /// All assignments give what the tree proves, and nothing where there is nothing. The
    /// pump finds a point of more than half of the models, and the cover held near a point for
    /// some, and both only of those that have one.
    #[test]
    fn assignments_and_the_pump_against_the_tree() {
        let (mut empty, mut found) = (0, [0; 2]);
        for seed in 1..=60 {
            let m = small(seed);
            let whole = solve(&m);
            let Some((lo, hi)) = root_box(&m, None) else {
                assert_eq!(whole.status, SolveStatus::Infeasible);
                empty += 1;
                continue;
            };
            let end = Instant::now() + Duration::from_secs(600);
            let run = |kind: usize| {
                let mut line = Line(&m);
                let mut points = Points {
                    check: PointCheck::new(&m).unwrap(),
                    best: None,
                    tidy: None,
                    count: 0,
                    sign: 1.0,
                    offset: 0.0,
                    judge: None,
                    first: None,
                    gap: (1e-4, 1e-6),
                };
                let mut search = LocalSearch::new(&m, &mut line, (lo.clone(), hi.clone()), None);
                search.relaxed = Some(vec![0.6, 1.0, 1.4, 1.0]);
                let found = match kind {
                    0 => search.pump(end, end, &mut points),
                    1 => search.undercover(end, &mut points),
                    _ => search.enumerate(&[1.0; 4], end, u64::MAX, &mut points),
                };
                assert_eq!(found, points.value());
                found
            };
            let (all, others) = (run(2), [run(0), run(1)]);
            match whole.status {
                SolveStatus::Optimal => {
                    let best = whole.objective.unwrap();
                    assert!(
                        (all.unwrap() - best).abs() <= 1e-3,
                        "{seed}: {all:?} {best}"
                    );
                    for (count, one) in found.iter_mut().zip(others) {
                        assert!(
                            one.is_none_or(|v| v >= best - 1e-3),
                            "{seed}: {one:?} {best}"
                        );
                        *count += usize::from(one.is_some());
                    }
                }
                other => {
                    assert_eq!((other, all), (SolveStatus::Infeasible, None));
                    assert_eq!(others, [None; 2]);
                    empty += 1;
                }
            }
        }
        assert!(empty > 5 && 2 * found[0] > 60 - empty, "{empty} {found:?}");
        assert!(found[1] > 5, "{found:?}");
    }

    /// #2925: a point the model accepts as it is does not end the search beside it: that of
    /// the local solve is returned where it is better, and the point itself where it is not.
    /// Without the solve the double well of `test_1313` ended at -5.00491, optimum -5.005.
    #[test]
    fn a_point_taken_as_it_is_is_still_improved_2925() {
        let mut tried = 0;
        for seed in 1..=60 {
            let mut m = small(seed);
            m.constraints.remove(0); // the equality, which leaves the last variable no room
            let Some(best) = solve(&m).x else { continue };
            let mut check = PointCheck::new(&m).unwrap();
            let value = check.check(&best).unwrap().objective;
            let poor = (1..=20).find_map(|k| {
                let mut y = best.clone();
                y[3] = f64::from(k) / 5.0;
                (check.check(&y).ok()).filter(|p| p.objective > value + 0.1)
            });
            let Some(poor) = poor else { continue };
            tried += 1;
            for (answer, near) in [(&best, true), (&vec![f64::NAN; 4], true), (&best, false)] {
                let mut points = Points {
                    check: PointCheck::new(&m).unwrap(),
                    best: None,
                    count: 0,
                    sign: 1.0,
                    offset: 0.0,
                    judge: None,
                    first: None,
                    gap: (1e-4, 1e-6),
                    tidy: None,
                };
                let mut fixed = Fixed(answer.clone(), vec![false; 4], 0);
                let unit = (vec![0.0; 4], vec![2.0, 2.0, 2.0, 4.0]);
                let mut search = LocalSearch::new(&m, &mut fixed, unit, None);
                let (v, y) = search
                    .improve_near(&poor.x, near, None, &mut points)
                    .unwrap();
                assert_eq!(search.calls, 1);
                let expected = if answer[0].is_nan() { &poor.x } else { &best };
                assert!(y.iter().zip(expected).all(|(a, b)| (a - b).abs() <= 1e-6));
                assert_eq!(points.value(), Some(v));
            }
        }
        assert!(tried > 5, "{tried}");
    }

    /// The values a variable of a cover is held at, and what is done where the first ones
    /// break a row: `x0 + x1 = 1` does not have both at their value in the point.
    #[test]
    fn a_cover_is_held_at_other_values_where_the_first_are_refuted_2925() {
        assert_eq!(cover_values(1.4, (0.0, 3.0), true), [1.0, 2.0, 0.0, 3.0]);
        assert_eq!(cover_values(2.6, (0.0, 3.0), true), [3.0, 2.0, 0.0]);
        assert_eq!(cover_values(5.0, (0.0, 1.0), true), [1.0, 0.0]);
        assert_eq!(cover_values(0.4, (0.0, f64::INFINITY), false), [0.4, 0.0]);

        let mut m = small(1);
        let row = m.arena.add(crate::expr::ExprNode::BinaryOp {
            op: crate::expr::BinOp::Add,
            left: ExprId(0),
            right: ExprId(1),
        });
        m.constraints = vec![crate::expr::ConstraintRepr {
            body: row,
            sense: ConstraintSense::Eq,
            rhs: 1.0,
            name: None,
        }];
        let mut line = Line(&m);
        let search = LocalSearch::new(&m, &mut line, (vec![0.0; 4], vec![2.0; 4]), None);
        let end = Instant::now() + Duration::from_secs(600);
        let x = [1.0, 1.0, 1.4, 0.5];
        let (lo, hi) = search.fix_near(vec![0, 1, 2, 3], &x, end).unwrap();
        assert_eq!(
            (&lo[..3], &hi[..3]),
            (&[1.0, 0.0, 1.0][..], &[1.0, 0.0, 1.0][..])
        );
        assert!(lo[3] < 0.5 && 0.5 < hi[3] && hi[3] - lo[3] < 1e-6);
        // No value of the last is left.
        m.constraints[0].rhs = 5.0;
        let mut line = Line(&m);
        let search = LocalSearch::new(&m, &mut line, (vec![0.0; 4], vec![2.0; 4]), None);
        assert!(search.fix_near(vec![0, 1], &x, end).is_none());
    }

    #[test]
    fn a_first_point_is_not_a_proof() {
        // Feasible but not optimal, found before the search has any bound.
        let m = load("nvs13");
        let mut check = PointCheck::new(&m).unwrap();
        let poor = (0..=200)
            .map(|k| vec![k as f64; m.n_vars])
            .find(|x| check.check(x).is_ok_and(|p| p.objective > -500.0))
            .expect("a feasible point on the diagonal");
        let mut local = Fixed(poor, vec![true; m.n_vars], 0);
        let s = solve_spatial_with(&m, &SolveOptions::default(), Some(&mut local)).unwrap();
        assert_eq!(s.status, SolveStatus::Optimal);
        assert!(
            s.nodes > 0 && (s.objective.unwrap() + 585.2).abs() <= 0.06,
            "{s:?}"
        );
        assert!(s.bound.is_some());
    }

    #[test]
    fn fruitless_local_calls_are_rationed() {
        struct Slow(usize);
        impl LocalSolver for Slow {
            fn solve(&mut self, _: &[f64], _: &[f64], _: &[f64], _: Effort) -> Option<Vec<f64>> {
                self.0 += 1;
                None
            }
        }
        let m = load("nvs13");
        let mut slow = Slow(0);
        let mut points = Points {
            check: PointCheck::new(&m).unwrap(),
            best: None,
            tidy: None,
            count: 0,
            sign: 1.0,
            offset: 0.0,
            judge: None,
            first: None,
            gap: (1e-4, 1e-6),
        };
        let unit = (vec![0.0; m.n_vars], vec![1.0; m.n_vars]);
        let mut search = LocalSearch::new(&m, &mut slow, unit, None);
        search.fruitless = LOCAL_FREE / 2;
        let x = vec![0.5; m.n_vars];
        assert!(search.improve_near(&x, false, None, &mut points).is_none());
        assert_eq!(search.calls, 1);
        search.fruitless = LOCAL_FREE * 100;
        assert!(search.improve_near(&x, false, None, &mut points).is_none());
        assert_eq!((search.calls, slow.0), (1, 1));
    }

    /// A solver that needs `need` iterations and `pause` for a call, and answers its start.
    struct Worker {
        need: usize,
        pause: Duration,
        asked: Vec<usize>,
        done: usize,
    }

    impl Worker {
        fn new(need: usize, pause: Duration) -> Self {
            let (asked, done) = (Vec::new(), 0);
            Worker {
                need,
                pause,
                asked,
                done,
            }
        }
    }

    impl LocalSolver for Worker {
        fn solve(&mut self, x0: &[f64], _: &[f64], _: &[f64], e: Effort) -> Option<Vec<f64>> {
            let most = e.iterations.unwrap();
            std::thread::sleep(self.pause);
            self.asked.push(most);
            self.done += most.min(self.need);
            (self.need < most).then(|| x0.to_vec())
        }

        fn iterations(&self) -> usize {
            self.done
        }
    }

    /// A solver that takes `need` iterations from a start to `answer`, however often it is
    /// stopped if it can go on; the starts, and the calls that went on.
    struct Stoppable {
        need: usize,
        answer: Vec<f64>,
        goes_on: bool,
        had: usize,
        starts: usize,
        resumed: usize,
        done: usize,
    }

    impl Stoppable {
        fn new(need: usize, answer: Vec<f64>, goes_on: bool) -> Self {
            Stoppable {
                need,
                answer,
                goes_on,
                had: 0,
                starts: 0,
                resumed: 0,
                done: 0,
            }
        }

        fn call(&mut self, x: &[f64], e: Effort) -> Option<Vec<f64>> {
            let most = e.iterations.unwrap().min(self.need - self.had);
            (self.had, self.done) = (self.had + most, self.done + most);
            match self.had == self.need {
                true => Some(self.answer.clone()),
                false => Some(x.to_vec()),
            }
        }
    }

    impl LocalSolver for Stoppable {
        fn solve(&mut self, x: &[f64], _: &[f64], _: &[f64], e: Effort) -> Option<Vec<f64>> {
            (self.had, self.starts) = (0, self.starts + 1);
            self.call(x, e)
        }

        fn paused(&mut self) -> Option<Paused> {
            (self.goes_on && self.had < self.need).then(|| Paused {
                x: vec![f64::NAN; self.answer.len()],
                rows: vec![self.had as f64],
                lower: vec![],
                upper: vec![],
                barrier: 0.1,
            })
        }

        fn resume(&mut self, at: &Paused, _: &[f64], _: &[f64], e: Effort) -> Option<Vec<f64>> {
            (self.had, self.resumed) = (at.rows[0] as usize, self.resumed + 1);
            self.call(&at.x, e)
        }

        fn iterations(&self) -> usize {
            self.done
        }
    }

    fn no_points(m: &ModelRepr) -> Points<'_> {
        Points {
            check: PointCheck::new(m).unwrap(),
            count: 0,
            sign: 1.0,
            offset: 0.0,
            best: None,
            tidy: None,
            judge: None,
            first: None,
            gap: (1e-4, 1e-6),
        }
    }

    /// #2981: a model so large that a call has fewer iterations than a solve takes. The solve
    /// that was stopped is gone on with, where every new start would be stopped as well.
    #[test]
    fn a_solve_that_was_stopped_is_gone_on_with() {
        let m = load("dispatch");
        let best = solve(&m).x.unwrap();
        // The size of the model, the need of one solve, whether it can go on, whether it ends at
        // a point, and what is expected: whether there is one, and how many starts.
        for (size, need, goes_on, good, found, starts) in [
            (30_000, 200, true, true, true, 2..=2),
            (30_000, 200, false, true, false, 3..=1 + MAX_STARTS),
            (30_000, 100, true, false, false, 3..=1 + MAX_STARTS),
            // One that does not end is given up, and there is time for others.
            (2_000, usize::MAX, true, true, false, 2..=1 + MAX_STARTS),
        ] {
            // By work, so that no pause of the machine ends a look.
            let _determined = crate::clock::determine(true, Some(Duration::from_secs(600)));
            let mut points = no_points(&m);
            let answer = match good {
                true => best.clone(),
                false => vec![1e6; m.n_vars],
            };
            let mut solver = Stoppable::new(need, answer, goes_on);
            let bounds = root_box(&m, None).unwrap();
            let mut search = LocalSearch::new(&m, &mut solver, bounds, None);
            search.limit = crate::clock::limit();
            search.size = size;
            assert!(search.most_iterations() < need);
            let x = vec![0.0; m.n_vars];
            let opened = search.improve_near(&x, false, None, &mut points);
            assert!(opened.is_none());
            search.hunt(&mut points);
            let case = format!("{size} {need} {goes_on} {good}: {} starts", solver.starts);
            assert_eq!(points.best.is_some(), found, "{case}");
            assert_eq!(solver.resumed > 0, goes_on, "{case}");
            assert!(starts.contains(&solver.starts), "{case}");
        }
    }

    /// Before the search the first solve goes on for a tenth of the time: 6 s here, for one that
    /// takes 5 and for one that takes 9.
    #[test]
    fn a_stopped_solve_goes_on_before_the_search() {
        let m = load("dispatch");
        let best = solve(&m).x.unwrap();
        for (need, found) in [(160, true), (300, false)] {
            let _determined = crate::clock::determine(true, Some(Duration::from_secs(60)));
            let mut points = no_points(&m);
            let mut solver = Stoppable::new(need, best.clone(), true);
            let bounds = root_box(&m, None).unwrap();
            let mut search = LocalSearch::new(&m, &mut solver, bounds, None);
            search.limit = crate::clock::limit();
            search.size = 30_000;
            search.open(None, None, &mut points);
            assert_eq!(points.best.is_some(), found, "{need}");
            assert!(search.solver.resumed > 0, "{need}");
            // One that has not ended is kept for the search.
            assert_eq!(search.unfinished.is_none(), found, "{need}");
        }
    }

    /// Before the search linear programs find a point of a model whose products have two sides:
    /// where no local solve has one, and where the one that a local solve has is poor. One that
    /// is better by a hair does not take the place of a local solve's.
    #[test]
    fn a_pooling_model_has_a_first_point_without_a_local_solve() {
        let m = load("haverly");
        // A share of all flows of the best point, at the quality of the pool there.
        let best = solve(&m);
        let (x, top) = (best.x.unwrap(), best.objective.unwrap().abs());
        let part = |share: f64| -> Vec<f64> {
            let flow = |(j, &x): (usize, &f64)| if j == 2 { x } else { share * x };
            x.iter().enumerate().map(flow).collect()
        };
        let bounds = root_box(&m, None).unwrap();
        let build = build_spatial_spec(&m, &bounds.0, &bounds.1, None).unwrap();
        for (answer, spec, found) in [
            (vec![1e6; m.n_vars], Some(&build.spec), Some(400.0)),
            (vec![1e6; m.n_vars], None, None),
            (vec![0.0; m.n_vars], None, Some(0.0)),
            (vec![0.0; m.n_vars], Some(&build.spec), Some(400.0)),
            (part(0.99), None, Some(0.99 * top)),
            (part(0.99), Some(&build.spec), Some(400.0)),
            (
                part(1.0 - 1e-5),
                Some(&build.spec),
                Some((1.0 - 1e-5) * top),
            ),
        ] {
            let _determined = crate::clock::determine(true, Some(Duration::from_secs(600)));
            let mut points = no_points(&m);
            (points.sign, points.offset) = (build.sense_sign, build.offset);
            let mut solver = Stoppable::new(1, answer, false);
            let mut search = LocalSearch::new(&m, &mut solver, bounds.clone(), None);
            search.limit = crate::clock::limit();
            let value = search.open(None, spec, &mut points);
            assert_eq!(value.is_some(), found.is_some());
            let best = points.best.map(|p| p.objective.abs());
            let near = |v: f64| (v - best.unwrap_or(f64::NAN)).abs() < 1e-3;
            assert!(found.map_or(best.is_none(), near), "{best:?} {found:?}");
        }
    }

    /// The same in the whole search, at its first node. The local solver never has a point, so
    /// this does not depend on what one finds on the machine at hand.
    #[test]
    fn a_pooling_model_is_solved_from_that_point() {
        struct Never(usize);
        impl LocalSolver for Never {
            fn solve(&mut self, _: &[f64], _: &[f64], _: &[f64], _: Effort) -> Option<Vec<f64>> {
                self.0 += 1;
                None
            }
        }
        let m = load("haverly");
        let opts = SolveOptions {
            max_nodes: 1,
            ..SolveOptions::default()
        };
        let mut local = Never(0);
        let s = solve_spatial_with(&m, &opts, Some(&mut local)).unwrap();
        assert!(local.0 > 0);
        let best = s.objective.unwrap();
        assert!((best.abs() - 400.0).abs() < 1e-3, "{best}");
        assert!(PointCheck::new(&m).unwrap().check(&s.x.unwrap()).is_ok());
        // Without a local solver there is no such look, and the first node has no point.
        let s = solve_spatial(&m, &opts).unwrap();
        assert!(s.x.is_none(), "{:?}", s.objective);
    }

    /// The first look is half as long as what went before it: 10 s after 20 of 40 here, for a
    /// solve that takes 8 more. A share of the time that is left would end it after 3.
    #[test]
    fn the_first_look_is_longer_where_a_solve_was_stopped() {
        let m = load("dispatch");
        let best = solve(&m).x.unwrap();
        for (need, found) in [(300, true), (500, false)] {
            let _determined = crate::clock::determine(true, Some(Duration::from_secs(40)));
            let mut points = no_points(&m);
            let mut solver = Stoppable::new(need, best.clone(), true);
            let bounds = root_box(&m, None).unwrap();
            let mut search = LocalSearch::new(&m, &mut solver, bounds, None);
            search.limit = crate::clock::limit();
            search.size = 30_000;
            let x = vec![0.0; m.n_vars];
            assert!(search.improve_near(&x, false, None, &mut points).is_none());
            search.nodes = (20 * SECOND / node_work(search.size)) as usize;
            search.hunt(&mut points);
            assert_eq!(points.best.is_some(), found, "{need}");
            assert_eq!(solver.starts, 2, "{need}");
        }
    }

    /// What the first look had no time for goes on in turns with the tree.
    #[test]
    fn a_solve_goes_on_in_turns_with_the_tree() {
        let m = load("dispatch");
        let best = solve(&m).x.unwrap();
        let _determined = crate::clock::determine(true, Some(Duration::from_secs(40)));
        let mut points = no_points(&m);
        let mut solver = Stoppable::new(1000, best.clone(), true);
        let bounds = root_box(&m, None).unwrap();
        let mut search = LocalSearch::new(&m, &mut solver, bounds, None);
        search.limit = crate::clock::limit();
        search.size = 30_000;
        let x = vec![0.0; m.n_vars];
        assert!(search.improve_near(&x, false, None, &mut points).is_none());
        assert!(search.hunt(&mut points).is_none());
        // The tree did nothing yet, so there is no turn. Then a second of work at a time.
        let had = search.solver.resumed;
        assert!(search.next_turn(&mut points).is_none());
        assert_eq!(search.solver.resumed, had);
        let mut turns = 0;
        while points.best.is_none() && turns < 100 {
            search.nodes += (SECOND / node_work(search.size)) as usize;
            search.during(&x, None, &mut points);
            turns += 1;
        }
        assert!((2..100).contains(&turns), "{turns}");
        assert_eq!(points.best.unwrap().x, best);
    }

    #[test]
    fn calls_that_end_at_their_iterations_give_the_next_ones_more() {
        let m = load("nvs13");
        let unit = (vec![0.0; m.n_vars], vec![1.0; m.n_vars]);
        for (need, expected) in [
            (299, [300; 5]),
            (1000, [300, 600, 1200, 1200, 1200]),
            (usize::MAX, [300, 600, 1200, 2400, 2400]),
        ] {
            let mut worker = Worker::new(need, Duration::ZERO);
            let mut search = LocalSearch::new(&m, &mut worker, unit.clone(), None);
            for _ in 0..5 {
                let effort = search.effort(Instant::now()).unwrap();
                search.local((&unit.0, &unit.0, &unit.1), effort, false);
            }
            assert_eq!(worker.asked, expected);
        }
    }

    /// How many solves there are before the search is not a matter of how fast they are. By the
    /// clock, a machine that stood still for half a second had another first point.
    #[test]
    fn the_few_starts_end_by_work_not_by_time() {
        let m = load("ex7_3_1");
        let run = |pause: u64, size: u64| {
            let mut points = Points {
                check: PointCheck::new(&m).unwrap(),
                best: None,
                tidy: None,
                count: 0,
                sign: 1.0,
                offset: 0.0,
                judge: None,
                first: None,
                gap: (1e-4, 1e-6),
            };
            let mut worker = Worker::new(20, Duration::from_millis(pause));
            let mut search = LocalSearch::new(&m, &mut worker, root_box(&m, None).unwrap(), None);
            search.size = size;
            assert!(search.first_point(None, &mut points).is_none());
            worker.asked.len()
        };
        assert_eq!(run(0, 100), 1 + FEW_STARTS_ITERATIONS / 20);
        assert_eq!(run(50, 100), run(0, 100));
        // A large model has fewer.
        assert_eq!(run(0, 10_000), 1 + 3);
    }

    #[test]
    fn fixing_the_integers_ends_by_its_work() {
        let m = load("tspn08");
        let (lo, hi) = root_box(&m, None).unwrap();
        let x: Vec<f64> = lo.iter().zip(&hi).map(|(l, h)| 0.5 * (l + h)).collect();
        let mut worker = Worker::new(20, Duration::ZERO);
        let mut search = LocalSearch::new(&m, &mut worker, (lo, hi), None);
        let far = Instant::now() + Duration::from_secs(3600);
        assert!(search.fix_integers(&x, far).is_some());
        assert!(search.fix_integers(&x, Instant::now()).is_none());
        search.size = FIX_WORK / FIX_NODE + 1; // one batch
        assert!(search.fix_integers(&x, far).is_none());
    }

    /// A call has less than its iterations where each of them is much work, but enough to find
    /// a point, and the first, which leaves the integers free, has all there is work for.
    #[test]
    fn a_call_is_bounded_by_its_work() {
        let m = load("nvs13");
        let (lo, hi) = root_box(&m, None).unwrap();
        for (size, call, first) in [(100, 300, 5000), (1_000_000, 50, 50), (4_800, 300, 300)] {
            let mut worker = Worker::new(usize::MAX, Duration::ZERO);
            let bounds = (lo.clone(), hi.clone());
            let mut search = LocalSearch::new(&m, &mut worker, bounds, None);
            search.size = size;
            let effort = search.effort(Instant::now()).unwrap();
            assert_eq!(effort.iterations, Some(call));
            let mut points = Points {
                tidy: None,
                check: PointCheck::new(&m).unwrap(),
                best: None,
                count: 0,
                sign: 1.0,
                offset: 0.0,
                judge: None,
                first: None,
                gap: (1e-4, 1e-6),
            };
            search.first_point(None, &mut points);
            assert_eq!(worker.asked[0], first);
        }
    }

    /// The rooms and sides that a local solve of a model with a complementarity row goes
    /// through, from where: a solver that converges on the sides once the room was `enough`.
    struct Rooms {
        enough: f64,
        room: f64,
        converged: bool,
        /// The room, the upper bounds and the start.
        asked: Vec<(f64, Vec<f64>, Vec<f64>)>,
    }

    impl LocalSolver for Rooms {
        fn solve(&mut self, x0: &[f64], _: &[f64], hi: &[f64], _: Effort) -> Option<Vec<f64>> {
            self.converged = hi.contains(&0.0) && self.room <= self.enough;
            self.asked.push((0.0, hi.to_vec(), x0.to_vec()));
            Some(x0.to_vec())
        }

        fn solve_with_room(
            &mut self,
            x0: &[f64],
            (_, hi): (&[f64], &[f64]),
            room: f64,
            _: Effort,
        ) -> Option<Vec<f64>> {
            (self.room, self.converged) = (room, true);
            self.asked.push((room, hi.to_vec(), x0.to_vec()));
            Some(vec![room.sqrt(), 1.0]) // the first column is nearer to 0
        }

        fn reduced_costs(&mut self) -> Option<Vec<f64>> {
            std::mem::take(&mut self.converged).then(Vec::new)
        }

        fn multipliers(&mut self) -> Option<Vec<f64>> {
            self.converged.then(Vec::new)
        }
    }

    /// `min x + y` with `min(x, y) = 0` over `[0, 1e20]^2`.
    fn one_pair() -> ModelRepr {
        let nl = "g3 1 1 0\n 2 1 1 0 1\n 1 0\n 0 0\n 2 0 0\n 0 0 0 1\n 0 0 0 0 0\n 2 2\n 0 0\n \
                  0 0 0 0 0\nC0\no11\n2\nv0\nv1\nO0 0\nn0\nr\n4 0\nb\n2 0\n2 0\nk1\n1\n\
                  J0 2\n0 0\n1 0\nG0 2\n0 1\n1 1\n";
        parse_nl(nl).unwrap()
    }

    #[test]
    fn a_pair_has_less_room_until_its_side_is_solved() {
        let m = one_pair();
        let start = vec![3.0, 5.0];
        let ends = (vec![0.0; 2], vec![9.0; 2]);
        let (open, fixed) = (vec![9.0; 2], vec![0.0, 9.0]);
        let rooms = [1e-2f64, 1e-4, 1e-6, 1e-8];
        for (enough, tried) in [(1e-2, 2), (1e-4, 2), (1e-6, 3), (1e-8, 4), (0.0, 4)] {
            let mut solver = Rooms {
                enough,
                room: f64::INFINITY,
                converged: false,
                asked: vec![],
            };
            let mut search = LocalSearch::new(&m, &mut solver, ends.clone(), None);
            search.room = true;
            let effort = search.effort(Instant::now()).unwrap();
            assert!(effort.iterations >= Some(PAIR_ITERATIONS_LEAST));
            search.local((&start, &ends.0, &ends.1), effort, false);
            let mut expected = Vec::new();
            for (k, &room) in rooms[..tried].iter().enumerate() {
                let from = match k {
                    0 => start.clone(),
                    _ => vec![rooms[k - 1].sqrt(), 1.0],
                };
                // At last the side is clear before the solve.
                let ends = if k < 3 { &open } else { &fixed };
                expected.push((room, ends.clone(), from));
                if k > 0 {
                    expected.push((0.0, fixed.clone(), vec![0.0, 1.0]));
                }
            }
            if enough == 0.0 {
                // The model as it is, from the start.
                expected.push((0.0, open.clone(), start.clone()));
                expected.push((0.0, fixed.clone(), vec![0.0, 5.0]));
            }
            assert_eq!(solver.asked, expected, "{enough}");
        }
    }

    /// Every solve ends at `at`, which converged or was stopped.
    struct Ends {
        at: [f64; 2],
        converged: bool,
        /// The room and the start of each solve.
        asked: Vec<(f64, Vec<f64>)>,
    }

    impl LocalSolver for Ends {
        fn solve(&mut self, x0: &[f64], lo: &[f64], hi: &[f64], e: Effort) -> Option<Vec<f64>> {
            self.solve_with_room(x0, (lo, hi), 0.0, e)
        }

        fn solve_with_room(
            &mut self,
            x0: &[f64],
            _: (&[f64], &[f64]),
            room: f64,
            _: Effort,
        ) -> Option<Vec<f64>> {
            self.asked.push((room, x0.to_vec()));
            Some(self.at.to_vec())
        }

        fn multipliers(&mut self) -> Option<Vec<f64>> {
            self.converged.then(Vec::new)
        }
    }

    /// One that was stopped can have a 0 in each pair and miss the other rows.
    #[test]
    fn a_solve_with_room_that_was_stopped_is_not_the_last() {
        let m = one_pair();
        let (lo, hi) = (vec![0.0; 2], vec![9.0; 2]);
        for (converged, room, rooms) in [
            (true, true, vec![1e-2, 1e-4]),
            (false, true, PAIR_ROOM.to_vec()),
            (false, false, vec![0.0]),
        ] {
            let (at, asked) = ([0.0, 1.0], vec![]);
            let mut solver = Ends {
                at,
                converged,
                asked,
            };
            let mut search = LocalSearch::new(&m, &mut solver, (lo.clone(), hi.clone()), None);
            search.room = room;
            let effort = search.effort(Instant::now()).unwrap();
            let found = search.local((&[1.0; 2], &lo, &hi), effort, false);
            assert_eq!(found, Some(at.to_vec()));
            let asked: Vec<f64> = solver.asked.iter().map(|a| a.0).collect();
            assert_eq!(asked, rooms);
        }
    }

    /// No call before the search takes more than what is left, or half of it where that is much.
    #[test]
    fn a_call_of_a_model_with_a_pair_keeps_the_deadline() {
        let m = one_pair();
        let ends = (vec![0.0; 2], vec![8.0; 2]);
        let now = Instant::now();
        for (left, most) in [(1, 1), (4, 3), (20, 10), (900, 60)] {
            let mut worker = Worker::new(1, Duration::ZERO);
            let deadline = Some(now + Duration::from_secs(left));
            let mut search = LocalSearch::new(&m, &mut worker, ends.clone(), deadline);
            let most = Duration::from_secs(most);
            assert_eq!(search.pair_call_max(now), most);
            search.room = true;
            assert_eq!(search.effort(now).unwrap().time, most);
        }
    }

    /// Short solves of the model as it is come first, from the caller's start and from the
    /// middle. What they take without a point leaves the others their share.
    #[test]
    fn a_model_with_a_pair_is_first_solved_as_it_is() {
        let m = one_pair();
        let ends = (vec![0.0; 2], vec![8.0; 2]);
        for (at, starts) in [([0.0, 1.0], 1), ([1.0, 1.0], 2)] {
            let mut points = Points {
                tidy: None,
                check: PointCheck::new(&m).unwrap(),
                best: None,
                count: 0,
                sign: 1.0,
                offset: 0.0,
                judge: None,
                first: None,
                gap: (1e-4, 1e-6),
            };
            let mut solver = Ends {
                at,
                converged: false,
                asked: vec![],
            };
            let mut search = LocalSearch::new(&m, &mut solver, ends.clone(), None);
            let found = search.quick_point(Some(&[3.0, f64::NAN]), &mut points);
            assert_eq!(found, (starts == 1).then_some(1.0));
            assert_eq!(
                (search.fruitless, search.fruitless_work),
                (Duration::ZERO, 0)
            );
            assert_eq!(search.calls, starts);
            search.open(None, None, &mut points);
            // In the search a solve starts where it is told to.
            let last = search.solver.asked.len();
            search.improve_near(&[0.25, 0.5], false, None, &mut points);
            assert_eq!(solver.asked[last..][0], (0.0, vec![0.25, 0.5]));
            let asked = &solver.asked[..last];
            assert_eq!(asked[0], (0.0, vec![3.0, 4.0]));
            let middle = asked
                .iter()
                .position(|a| *a == (0.0, vec![4.0; 2]))
                .unwrap();
            let room = asked.iter().position(|a| a.0 > 0.0).unwrap();
            assert!(middle < room, "{asked:?}");
        }
    }

    /// Ends of 1e19 have no middle to start from; a model without such a row keeps its own.
    #[test]
    fn a_model_with_a_pair_starts_near_0() {
        let far = (vec![0.0; 2], vec![1e19; 2]);
        let mut worker = Worker::new(1, Duration::ZERO);
        let (pair, other) = (one_pair(), load("nvs13"));
        let search = LocalSearch::new(&pair, &mut worker, far, None);
        assert_eq!(search.middle(0.0), [0.0; 2]);
        assert_eq!(search.middle(PAIR_REACH), [5.0; 2]);
        let ends = (vec![-4.0; other.n_vars], vec![2e3; other.n_vars]);
        let search = LocalSearch::new(&other, &mut worker, ends, None);
        assert_eq!(search.middle(0.0), vec![998.0; other.n_vars]);
    }

    /// However much work a call is, the ones before the search leave room for one in it.
    #[test]
    fn two_calls_that_find_nothing_leave_room_for_a_third() {
        let m = load("nvs13");
        for size in [4_800, 1_000_000] {
            let mut worker = Worker::new(usize::MAX, Duration::ZERO);
            let unit = (vec![0.0; m.n_vars], vec![1.0; m.n_vars]);
            let mut search = LocalSearch::new(&m, &mut worker, unit, None);
            search.size = size;
            let mut points = Points {
                tidy: None,
                check: PointCheck::new(&m).unwrap(),
                best: None,
                count: 0,
                sign: 1.0,
                offset: 0.0,
                judge: None,
                first: None,
                gap: (1e-4, 1e-6),
            };
            for calls in [1, 2, 3, 3] {
                search.improve_near(&vec![0.5; m.n_vars], false, None, &mut points);
                assert_eq!(search.calls, calls, "{size}");
            }
        }
    }

    /// The dive goes on where it stopped, its point is one of the model, and it is not asked
    /// again once it has given one (#2953).
    #[test]
    fn the_dive_through_the_relaxation_finds_a_point() {
        for name in ["../minlplib/ex1263", "../minlplib/ex1264"] {
            let m = load(name);
            let (lo, hi) = root_box(&m, None).unwrap();
            let spec = build_spatial_spec(&m, &lo, &hi, None).unwrap().spec;
            let mut points = Points {
                tidy: None,
                check: PointCheck::new(&m).unwrap(),
                best: None,
                count: 0,
                sign: 1.0,
                offset: 0.0,
                judge: None,
                first: None,
                gap: (1e-4, 1e-6),
            };
            let mut worker = Worker::new(20, Duration::ZERO);
            let mut search = LocalSearch::new(&m, &mut worker, (lo, hi), None);
            search.relaxation = Some((LpDive::new(spec, &lp_options()), None));
            // No time: nothing is lost, and nothing is found.
            assert_eq!(search.dive_relaxation(Instant::now(), &mut points), None);
            assert_eq!(
                search.relaxation.as_ref().map(|(d, _)| d.did.nodes),
                Some(0)
            );
            let end = Instant::now() + Duration::from_secs(60);
            let found = search.dive_relaxation(end, &mut points);
            assert!(found.is_some() && Instant::now() < end, "{name}");
            assert_eq!(found, points.value(), "{name}");
            assert!(search.relaxation.is_none(), "{name}");
        }
    }

    /// Without a local solver the tree has no point of these after a few seconds. The MILP of
    /// the relaxation is solved once the first look is due, and near its points are some of
    /// the model (#2953). Its bound is on the right side of the optimum.
    #[test]
    fn the_milp_of_the_relaxation_finds_points() {
        use std::sync::Mutex;
        for (name, optimum) in [("tanksize", 1.26864377), ("tspn08", 290.56685300)] {
            let lines = Arc::new(Mutex::new(Vec::new()));
            let seen = lines.clone();
            let mut opts = SolveOptions {
                time_limit: Some(Duration::from_secs(8)),
                log: Some(Log::new(move |line: &str| {
                    seen.lock().unwrap().push(line.to_owned());
                })),
                ..SolveOptions::default()
            };
            let s = solve_spatial(&load(name), &opts).unwrap();
            let room = 1e-3 * optimum;
            let found = s.objective.expect(name);
            assert!(found >= optimum - room, "{name} {found}");
            assert!(s.bound.expect(name) <= optimum + room, "{name} {s:?}");
            let milp = |line: &String| line.starts_with("MILP of the relaxation: ");
            assert!(lines.lock().unwrap().iter().any(milp), "{name}");

            lines.lock().unwrap().clear();
            opts.extra.relaxation_milp = false;
            opts.time_limit = Some(Duration::from_secs(1));
            solve_spatial(&load(name), &opts).unwrap();
            assert!(!lines.lock().unwrap().iter().any(milp), "{name}");
        }
    }

    /// A caller who refuses points is asked about those near the MILP's too, and one that is
    /// refused is no value to stop at: without it there are others as good (#2610, #2953).
    #[test]
    fn points_near_the_milp_are_for_the_judge() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Mutex;
        let optimum = 290.56685300;
        let asked = Arc::new(AtomicUsize::new(0));
        let lines = Arc::new(Mutex::new(Vec::new()));
        let (count, seen) = (asked.clone(), lines.clone());
        let opts = SolveOptions {
            time_limit: Some(Duration::from_secs(6)),
            judge: Some(PointJudge::new(false, move |_, _| {
                count.fetch_add(1, Ordering::Relaxed);
                PointVerdict::Refuse
            })),
            log: Some(Log::new(move |line: &str| {
                seen.lock().unwrap().push(line.to_owned());
            })),
            ..SolveOptions::default()
        };
        let s = solve_spatial(&load("tspn08"), &opts).unwrap();
        let milp = |line: &String| line.starts_with("MILP of the relaxation: ");
        assert!(lines.lock().unwrap().iter().any(milp));
        // Without the step there is no point to ask about.
        assert!(asked.load(Ordering::Relaxed) > 0);
        assert!(s.x.is_none() && s.objective.is_none(), "{s:?}");
        assert_eq!(s.status, SolveStatus::TimeLimit);
        assert!(s.bound.is_some_and(|b| b <= optimum * 1.001), "{s:?}");
    }

    /// The tree asks for both at its 1st, 2nd, 4th node and so on (#2928).
    #[test]
    fn a_local_solve_that_finds_nothing_leads_to_a_search_near_the_best_point() {
        let m = load("../minlplib/ex8_1_1");
        for (start, searched) in [(vec![0.0, 0.0], true), (vec![1.0, 0.0], false)] {
            let mut check = PointCheck::new(&m).unwrap();
            let best = check.check(&[0.0, 0.0]).unwrap();
            let mut points = Points {
                tidy: None,
                check,
                count: 1,
                sign: 1.0,
                offset: 0.0,
                best: Some(best),
                judge: None,
                first: None,
                gap: (1e-4, 1e-6),
            };
            let mut worker = Worker::new(20, Duration::ZERO);
            let mut search = LocalSearch::new(&m, &mut worker, root_box(&m, None).unwrap(), None);
            search.started = Instant::now() - Duration::from_secs(3600);
            search.nodes = 3000;
            let at = points.value();
            let found = search.during(&start, at, &mut points);
            assert_eq!(search.near_work > 0, searched, "{start:?} {found:?}");
        }
    }

    /// The work says when there is a search near the best point: one that takes longer changes
    /// none of the others (#2928), up to `NEAR_TIME` of the clock.
    #[test]
    fn searches_near_the_best_point_come_by_work_not_by_time() {
        let m = load("../minlplib/ex8_1_1");
        let run = |pause: u64| {
            let mut check = PointCheck::new(&m).unwrap();
            let start = check.check(&vec![0.0; m.n_vars]).unwrap();
            let mut points = Points {
                tidy: None,
                check,
                count: 1,
                sign: 1.0,
                offset: 0.0,
                best: Some(start),
                judge: None,
                first: None,
                gap: (1e-4, 1e-6),
            };
            let mut worker = Worker::new(20, Duration::from_millis(pause));
            let mut search = LocalSearch::new(&m, &mut worker, root_box(&m, None).unwrap(), None);
            search.started = Instant::now() - Duration::from_secs(3600);
            let mut made = Vec::new();
            for nodes in (1000..3000).step_by(10) {
                search.nodes = nodes;
                let at = points.value().unwrap();
                search.near_node(&[0.0; 2], at, &mut points);
                made.push((search.calls, search.near_work, points.value()));
            }
            made
        };
        let fast = run(0);
        let (first, last) = (fast[0], fast[199]);
        assert!(first.0 == 0 && last.0 > 3 && last.0 < 100, "{last:?}");
        assert!(last.2 < first.2);
        assert_eq!(run(20), fast);
    }

    #[test]
    fn searches_near_the_best_point_end_at_their_share_of_the_time() {
        let m = load("../minlplib/ex8_1_1");
        for (share, searched) in [(0.9 * NEAR_TIME, true), (1.1 * NEAR_TIME, false)] {
            let mut check = PointCheck::new(&m).unwrap();
            let start = check.check(&vec![0.0; m.n_vars]).unwrap();
            let mut points = Points {
                tidy: None,
                check,
                count: 1,
                sign: 1.0,
                offset: 0.0,
                best: Some(start),
                judge: None,
                first: None,
                gap: (1e-4, 1e-6),
            };
            let mut worker = Worker::new(20, Duration::ZERO);
            let mut search = LocalSearch::new(&m, &mut worker, root_box(&m, None).unwrap(), None);
            search.started = Instant::now() - Duration::from_secs(3600);
            search.nodes = 3000;
            search.near = Duration::from_secs(3600).mul_f64(share);
            let at = points.value().unwrap();
            search.near_node(&[0.0; 2], at, &mut points);
            assert_eq!(search.near_work > 0, searched, "{share}");
        }
    }
}
