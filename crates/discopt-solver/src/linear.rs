//! Linear models go to the MILP engine (#2610), the chain `nl_milp` runs.
//!
//! The engine presolves, cuts and searches. What it returns is judged here before
//! anything is claimed: a point must pass [`PointCheck`] on the model itself, `Optimal`
//! needs such a point within the gap of the engine's bound, and `Unbounded` needs such
//! a point and a ray verified in exact arithmetic.

use crate::separate::Hooks;
use discopt_core::bnb::branching::BranchRule;
use discopt_core::bnb::in_tree_presolve::one_per_scalar;
use discopt_core::bnb::milp_driver::{
    lp_has_no_point, lp_proven_infeasible, lp_safe_bound, solve_milp_node_hooked,
    stop_without_exact_point, takes_seed, with_root_basis, without_bound, HookedNode, MilpLazyHook,
    MilpLazyVerdict, MilpNodeHook, MilpNodeVerdict, MilpOptions, MilpResult, MilpStatus, MilpStop,
    WithoutBound,
};
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::pool::SelectionStrategy;
use discopt_core::bnb::search_memory::RootBasis;
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{
    check_nesting, Monitor, PointJudge, PointVerdict, Solution, SolveMethod, SolveOptions,
    SolveStatus,
};
use discopt_core::caller_cuts::Asking;
use discopt_core::clock;
use discopt_core::clock::Instant;
use discopt_core::debug;
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use discopt_core::lp::basis::{Basis, AT_LOWER, AT_UPPER, BASIC};
use discopt_core::lp::gomory::GomoryCut;
use discopt_core::lp::simplex::dual::solve_lp_warm_csc;
use discopt_core::lp::simplex::one_lp::{lp_options, solve_cold};
use discopt_core::lp::simplex::recession::{End, Program};
use discopt_core::lp::simplex::{
    start_from_statuses, LpSolve, LpStatus, SimplexOptions, SparseCols,
};
use discopt_core::presolve::extract_linear_rows;
use discopt_core::presolve::obbt::extract_linear_coeffs;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// The tolerance and the most pivots of an LP solved to a vertex.
const VERTEX_TOL: f64 = 1e-9;
const VERTEX_PIVOTS: usize = 100_000;
/// Most nodes for a linear model without integers.
pub(crate) const LP_NODES: usize = 100;
/// The bound of a variable that was given none (`DEFAULT_VARIABLE_BOUND` in Python). One below
/// it was written, and the LP that ignores it can be unbounded where the model is not.
pub(crate) const OPEN_SIDE: f64 = 9.999e19;
/// Seconds the root cuts may take: half of the time limit and at most this, and half of
/// that while there is no feasible point. An hour's limit is for the search.
const ROOT_CUT_TIME_MAX: f64 = 10.0;
/// Memory for the open nodes; when it is full the search ends with
/// [`SolveStatus::NodeLimit`].
const FRONTIER_BYTES: usize = 2048 << 20;
/// The LP layer's infinity.
pub(crate) const INF: f64 = 1e20;
/// Integrality tolerance, [`PointCheck`]'s.
pub(crate) const INT_TOL: f64 = 1e-5;
/// The warning with an optimum where that was [not decided](Far::Unknown).
const UNCHECKED_END: &str = "optimal up to rounding: some costs match the constraints to the last \
     digits, and checking exactly that the objective does not improve without end was too much \
     work. Bounds on both sides of the variables rule it out";
/// Nodes, and share of the time limit, for completing a start.
const START_NODES: usize = 1000;
const START_SHARE: f64 = 0.1;
/// Nodes for the values of the other variables where the integers are fixed. That is one linear
/// program, but the engine stops before it takes the root's point if it may not have a second node.
const OTHERS_NODES: usize = 10;
/// Nodes for the feasible point an unbounded answer needs.
const POINT_NODES: usize = 2000;
/// Nodes of a search without any bound before it is asked whether the objective has an end.
const BOUNDLESS_NODES: usize = 1000;
/// A component of a ray below this is noise of the LP that found it.
const RAY_NOISE: f64 = 1e-9;
/// A row that a ray moves by less than this share of its terms is taken to stay where it is.
const RAY_ON_ROW: f64 = 1e-7;
/// Most work, in squared words of the numbers, to put a ray on its rows: about a second.
const RAY_WORK: u64 = 5_000_000;

/// Solve `model` if it is linear; `None` when it is not.
pub(crate) fn solve_linear(
    model: &ModelRepr,
    opts: &SolveOptions,
) -> Option<Result<Solution, BuildRefusal>> {
    solve_hooked(model, opts, None)
}

/// [`solve_linear`] with constraints that `hooks` writes. No model is called unbounded.
pub(crate) fn solve_separated(
    model: &ModelRepr,
    opts: &SolveOptions,
    hooks: &Hooks,
) -> Option<Result<Solution, BuildRefusal>> {
    let asked = Asked {
        points: Some(hooks),
        cuts: Some(hooks),
    };
    solve_hooked(model, opts, Some(asked))
}

fn solve_hooked(
    model: &ModelRepr,
    opts: &SolveOptions,
    hooks: Option<Asked>,
) -> Option<Result<Solution, BuildRefusal>> {
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    let milp = match Milp::new(model)? {
        Ok(milp) => milp,
        Err(refusal) => return Some(Err(refusal)),
    };
    let check = PointCheck::new(model).map_err(|detail| BuildRefusal {
        kind: RefusalKind::Function,
        detail,
    });
    let told = debug::search("linear", model, false);
    told.values(milp.sign, 0.0);
    let answer = check.and_then(|check| {
        let check = check.switched(opts.switched).together(opts.together);
        // Nothing is cut off from a linear program but by its own rows.
        let caller = (Asking::of(model).filter(|_| !milp.integer.is_empty()))
            .map(|asking| ForCaller(asking.valued(milp.sign, 0.0)));
        let cuts = caller.as_ref().map(|c| c as &dyn MilpNodeHook);
        let hooks = hooks.unwrap_or(Asked { points: None, cuts });
        let judge = opts.judge.as_ref().filter(|_| hooks.points.is_none());
        let Some(judge) = judge else {
            return milp.solve(model, check, opts, deadline, hooks);
        };
        let judged = Judged::new(model, judge, &milp, opts)?;
        let asked = Asked {
            points: Some(&judged),
            ..hooks
        };
        let mut found = milp.solve(model, check, opts, deadline, asked)?;
        judged.has_the_last_word(&mut found, opts);
        Ok(found)
    });
    told.answers(&answer);
    Some(answer)
}

/// What the engine asks of a caller while it searches.
#[derive(Clone, Copy, Default)]
struct Asked<'a> {
    points: Option<&'a dyn MilpLazyHook>,
    cuts: Option<&'a dyn MilpNodeHook>,
}

/// Asks who writes rows for the nodes of the solve ([`crate::cut_by`]).
struct ForCaller(Asking);

impl MilpNodeHook for ForCaller {
    fn separate_node(&self, _: &[f64]) -> MilpNodeVerdict {
        MilpNodeVerdict::None
    }

    fn more_rows(&self, x: &[f64], at: &HookedNode<'_>) -> Vec<GomoryCut> {
        self.0.at_milp_node(x, at)
    }
}

/// [`SolveOptions::judge`] as the engine asks it.
struct Judged<'a> {
    judge: &'a PointJudge,
    integer: &'a [usize],
    sign: f64,
    kept: Mutex<Kept<'a>>,
}

/// The model's own check, and the best point that both it and the judge keep.
struct Kept<'a> {
    check: PointCheck<'a>,
    best: Option<CheckedPoint>,
}

impl<'a> Judged<'a> {
    fn new(
        model: &'a ModelRepr,
        judge: &'a PointJudge,
        milp: &'a Milp,
        opts: &SolveOptions,
    ) -> Result<Self, BuildRefusal> {
        let kind = RefusalKind::Function;
        let check = PointCheck::new(model).map_err(|detail| BuildRefusal { kind, detail })?;
        Ok(Judged {
            judge,
            integer: &milp.integer,
            sign: milp.sign,
            kept: Mutex::new(Kept {
                check: check.switched(opts.switched).together(opts.together),
                best: None,
            }),
        })
    }

    /// Give `found` the best point that was kept: the one the engine ends with may be another
    /// solution of the same LP, which nobody was asked about.
    fn has_the_last_word(self, found: &mut Solution, opts: &SolveOptions) {
        let kept = self
            .kept
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        if (found.x.as_ref()).is_some_and(|x| !self.judge.keeps(x, found.objective)) {
            (found.x, found.objective) = (None, None);
        }
        let ahead = |p: &CheckedPoint| {
            (found.objective).is_none_or(|v| self.sign * p.objective < self.sign * v)
        };
        if let Some(p) = kept.best.filter(ahead) {
            (found.x, found.objective) = (Some(p.x), Some(p.objective));
            found.solutions = found.solutions.max(1);
        }
        let closed = (found.objective.zip(found.bound)).is_some_and(|(v, b)| {
            let v = self.sign * v;
            gap_closed(v.max(self.sign * b), self.sign * b, opts)
        });
        found.status = match found.status {
            _ if closed => SolveStatus::Optimal,
            SolveStatus::Optimal => SolveStatus::Unresolved,
            SolveStatus::Infeasible if found.x.is_some() => SolveStatus::Unresolved,
            other => other,
        };
    }
}

impl MilpLazyHook for Judged<'_> {
    fn separate(&self, x: &[f64]) -> MilpLazyVerdict {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        let (n, mut x) = (x.len(), x.to_vec());
        for &j in self.integer {
            x[j] = x[j].round();
        }
        let point = kept.check.check(&x).ok();
        let (x, value) = match &point {
            Some(p) => (&p.x, Some(p.objective)),
            None => (&x, None),
        };
        match self.judge.ask(x, value) {
            PointVerdict::Keep => {
                if let Some(p) = point {
                    let ahead =
                        |b: &CheckedPoint| self.sign * p.objective < self.sign * b.objective;
                    if kept.best.as_ref().is_none_or(ahead) {
                        kept.best = Some(p);
                    }
                }
                MilpLazyVerdict::Accept
            }
            PointVerdict::Refuse => MilpLazyVerdict::Refuse {
                whole: self.judge.is_whole(),
            },
            PointVerdict::Breaks(rows) => MilpLazyVerdict::Reject(
                (rows.into_iter())
                    .map(|(terms, rhs)| {
                        let mut coeffs = vec![0.0; n];
                        terms.into_iter().for_each(|(j, a)| coeffs[j] += a);
                        GomoryCut { coeffs, rhs }
                    })
                    .collect(),
            ),
        }
    }
}

/// The answer of [`solve_lp`]: an optimal vertex, or a proof that there is none.
#[derive(Debug, Clone)]
pub struct Vertex {
    /// The point and the bound that its duals prove, or an ending without a point.
    pub solution: Solution,
    /// The dual of each constraint, and the reduced cost of each variable, for the objective
    /// as it is minimised. Empty without an optimal point.
    pub rows: Vec<f64>,
    /// See `rows`.
    pub reduced: Vec<f64>,
    /// Simplex pivots.
    pub pivots: usize,
}

/// What becomes of the objective where the variables are open, in exact arithmetic.
enum Far {
    /// It has an end.
    Ends,
    /// It goes down for ever along this direction.
    Falls(Vec<BigRational>),
    /// Costs and rows tie in more places than could be decided.
    Unknown,
}

/// What the simplex method ended on beside its [`Vertex`], by variable and by constraint of the
/// model.
#[derive(Debug, Default)]
pub(crate) struct Ending {
    /// Where each variable stands in the optimal basis, a code of
    /// [`Basis`](discopt_core::lp::basis::Basis). Empty without an optimum.
    pub(crate) columns: Vec<i8>,
    /// Where the slack of each constraint stands.
    pub(crate) rows: Vec<i8>,
    /// The direction that was proved to improve the objective without end.
    pub(crate) ray: Option<Vec<f64>>,
    /// Multipliers of the constraints that prove that there is no solution, up to their
    /// common sign.
    pub(crate) farkas: Option<Vec<f64>>,
    /// The basis by name, for the next solve.
    pub(crate) by_name: Option<RootBasis>,
}

/// Solve a linear program by the simplex method, to a vertex and its duals.
///
/// `Ok(None)` for a model that is not one, and where a check fails: of the point against the
/// model, of the bound of the duals against the gaps of `opts`, or of the ray of an unbounded
/// one. [`crate::solve`] has other ways to go on. A start in `opts` is not used.
pub fn solve_lp(model: &ModelRepr, opts: &SolveOptions) -> Result<Option<Vertex>, BuildRefusal> {
    Ok(solve_lp_from(model, opts, None)?.map(|(vertex, _)| vertex))
}

/// [`solve_lp`] from the basis `start`, with what else it ended on.
pub(crate) fn solve_lp_from(
    model: &ModelRepr,
    opts: &SolveOptions,
    start: Option<&RootBasis>,
) -> Result<Option<(Vertex, Ending)>, BuildRefusal> {
    let _scope = opts.scope();
    let refusal = |kind| move |detail| BuildRefusal { kind, detail };
    let expanded = (one_per_scalar(model).transpose()).map_err(refusal(RefusalKind::Array))?;
    let model = expanded.as_ref().unwrap_or(model);
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    if (model.variables.iter()).any(|v| v.var_type != VarType::Continuous) {
        return Ok(None);
    }
    let folded = (check_nesting(model).is_err()).then(|| crate::rewrite::chains_as_sums(model));
    let model = folded.as_ref().unwrap_or(model);
    check_nesting(model)?;
    let Some(lp) = Milp::new(model).transpose()? else {
        return Ok(None);
    };
    let _watching = clock::watch(opts.interrupt.clone());
    let mut check = PointCheck::new(model).map_err(refusal(RefusalKind::Function))?;
    let start = start.map(|b| lp.started(model, b));
    let mut found = lp.vertex(&mut check, opts, deadline, start.as_deref());
    if let Some((vertex, ending)) = &mut found {
        debug::at_once("linear", model, &vertex.solution);
        if let (Some(x), false) = (&vertex.solution.x, ending.columns.is_empty()) {
            let statuses: Vec<i8> = (ending.columns.iter())
                .chain(
                    ending
                        .rows
                        .iter()
                        .zip(&lp.kept)
                        .filter(|r| *r.1)
                        .map(|r| r.0),
                )
                .copied()
                .collect();
            ending.by_name = Some(lp.named(model, &statuses, x));
        }
    }
    Ok(found)
}

/// Whether the MILP engine takes `model`.
pub(crate) fn is_linear(model: &ModelRepr) -> bool {
    matches!(Milp::new(model), Some(Ok(_)))
}

/// The duals of the rows and the reduced costs of a linear program, in the model's own
/// sense; `None` when it is not linear and `Some(None)` when it has no optimum.
#[allow(clippy::type_complexity)]
pub(crate) fn multipliers(
    model: &ModelRepr,
    time: Duration,
) -> Option<Option<(Vec<f64>, Vec<f64>)>> {
    let lp = Milp::new(model)?.ok()?;
    let options = SimplexOptions {
        deadline: Instant::now().checked_add(time),
        ..SimplexOptions::default()
    };
    let r = solve_lp_warm_csc(
        lp.a.clone(),
        lp.m,
        lp.n,
        &lp.c,
        &lp.l,
        &lp.u,
        &lp.b,
        None,
        &options,
    );
    if r.status != LpStatus::Optimal || r.dual.len() != lp.m {
        return Some(None);
    }
    let (rows, reduced) = lp.of_the_model(&r.dual);
    let own = |v: f64| if v == 0.0 { 0.0 } else { lp.sign * v };
    let own = |v: Vec<f64>| v.into_iter().map(own).collect();
    Some(Some((own(rows), own(reduced))))
}

/// Which ends of a range hold with equality.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Held {
    pub(crate) lower: bool,
    pub(crate) upper: bool,
}

/// How far a step of [`balance`] goes, and what a multiplier costs there, per unit of its
/// row's largest slope: a millionth of what a force left over does.
const REACH: f64 = 1e3;
const MULTIPLIER_PRICE: f64 = 1e-3;

/// Multipliers `y` of `rows` and forces `r = c - A'y` on the columns that balance the
/// gradient `c` at a point: `y_i >= 0` where the lower side of the row holds, `<= 0` where the
/// upper one does, 0 where none does. The least sum of forces is left on the columns that no
/// bound holds, and of the multipliers that leave it the smallest are taken, a basic
/// solution. `None` where the LP does not end in time.
///
/// It is the dual of the best step `d` from the point, `min c'd` over the directions that
/// the held sides and bounds leave.
pub(crate) fn balance(
    c: &[f64],
    columns: &[Held],
    rows: &[Held],
    slopes: &[(usize, usize, f64)],
    time: Duration,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let (n, m) = (c.len(), rows.len());
    let scale = c.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1.0);
    let mut largest = vec![0.0f64; m];
    let mut entries = vec![BTreeMap::new(); n];
    for &(i, j, v) in slopes {
        if !v.is_finite() {
            return None;
        }
        *entries[j].entry(i).or_insert(0.0) += v;
        largest[i] = largest[i].max(v.abs());
    }
    let end = |held: bool, side: f64| if held { 0.0 } else { side * REACH };
    let mut l: Vec<f64> = columns.iter().map(|h| end(h.lower, -1.0)).collect();
    let mut u: Vec<f64> = columns.iter().map(|h| end(h.upper, 1.0)).collect();
    let mut cost: Vec<f64> = c.iter().map(|v| v / scale).collect();
    let (mut col_ptr, mut row_idx, mut vals) = (vec![0], Vec::new(), Vec::new());
    for column in entries {
        for (i, v) in column {
            row_idx.push(i);
            vals.push(v);
        }
        col_ptr.push(row_idx.len());
    }
    // `A d + s = 0`.
    for (i, held) in rows.iter().enumerate() {
        let price = MULTIPLIER_PRICE * largest[i];
        row_idx.push(i);
        vals.push(1.0);
        col_ptr.push(row_idx.len());
        l.push(if held.upper { -price } else { -INF });
        u.push(if held.lower { price } else { INF });
        cost.push(0.0);
    }
    let options = SimplexOptions {
        deadline: Instant::now().checked_add(time),
        ..SimplexOptions::default()
    };
    let a = SparseCols::from_csc(col_ptr, row_idx, vals);
    let r = solve_lp_warm_csc(
        a.clone(),
        m,
        n + m,
        &cost,
        &l,
        &u,
        &vec![0.0; m],
        None,
        &options,
    );
    if r.status != LpStatus::Optimal || r.dual.len() != m {
        return None;
    }
    let sided = |(&y, held): (&f64, &Held)| match (held.lower, held.upper) {
        (true, true) => y,
        (true, false) => y.max(0.0),
        (false, true) => y.min(0.0),
        (false, false) => 0.0,
    };
    let y: Vec<f64> = r.dual.iter().zip(rows).map(sided).collect();
    let force = |j: usize| {
        let (rows, vals) = a.col(j);
        let priced: f64 = rows.iter().zip(vals).map(|(&i, a)| y[i] * a).sum();
        scale * (cost[j] - priced)
    };
    let forces = (0..n).map(force).collect();
    Some((y.iter().map(|v| scale * v).collect(), forces))
}

/// A finite number as a fraction.
fn exact(v: f64) -> BigRational {
    BigRational::from_float(v).expect("a finite number")
}

/// The floating-point numbers nearest to `v`, if it has such.
fn rounded(v: &[BigRational]) -> Option<Vec<f64>> {
    (v.iter())
        .map(|v| v.to_f64().filter(|v| v.is_finite()))
        .collect()
}

/// Whether `objective` is within the gap `opts` asks for of `bound`.
///
/// It is the test that stops the MILP engine, and the one `Model.solve()` judges the answer by
/// (`_gap_values_converged`), which takes an "optimal" back that fails it. So there is no
/// allowance for rounding: 1e-9 of the objective is all of a gap of 1e-9 once more (#3016).
pub(crate) fn gap_closed(objective: f64, bound: f64, opts: &SolveOptions) -> bool {
    let gap = (objective - bound).abs();
    let scale = objective.abs().max(bound.abs()).max(1e-10);
    gap <= opts.abs_gap || gap / scale <= opts.rel_gap
}

/// The lowest bound that closes the gap on `value`, to a rounding. The difference of the two may
/// round to more than the gap, and [`gap_closed`] does not forgive that.
fn one_gap_below(value: f64, opts: &SolveOptions) -> f64 {
    let mut below = value - opts.abs_gap.max(opts.rel_gap * value.abs());
    while below < value && !gap_closed(value, below, opts) {
        below = below.next_up();
    }
    below
}

/// `min c'x + constant, A x = b, l <= x <= u`: the model's variables, then a slack per
/// row in the order of the rows, as the engine's root cuts expect. The slack of an
/// equality is fixed at 0.
struct Milp {
    n_struct: usize,
    m: usize,
    n: usize,
    a: SparseCols,
    c: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    b: Vec<f64>,
    integer: Vec<usize>,
    constant: f64,
    /// `+1` to minimise, `-1` to maximise.
    sign: f64,
    /// The box or a row without variables cannot be met.
    empty: bool,
    /// Whether each of the model's constraints is a row here.
    kept: Vec<bool>,
}

/// What one engine run is given besides the problem.
#[derive(Clone)]
struct Run<'a> {
    c: &'a [f64],
    l: &'a [f64],
    u: &'a [f64],
    b: &'a [f64],
    integer: &'a [usize],
    constant: f64,
    max_nodes: usize,
    time: Option<Duration>,
    seed: Option<Vec<f64>>,
    /// Only points of a lower cost are looked for.
    cutoff: Option<f64>,
    hooks: Asked<'a>,
}

/// The search for a point that is better than one the engine does not hold.
#[derive(Clone, Copy)]
struct Aim {
    /// Its objective, as the model has it.
    held: f64,
    /// The cost that a point of use is below.
    below: f64,
}

/// Rounds of the caller's cuts at one node, and rows they may add.
const HOOK_ROUNDS: usize = 2;
const HOOK_ROWS: usize = 500;

/// `deadline`, or a twentieth of the time from now, for what has to be known of an answer.
fn a_little_more(opts: &SolveOptions, deadline: Option<Instant>) -> Option<Instant> {
    let more = opts.time_limit? / 20;
    let more = Instant::now().checked_add(more.min(Duration::from_millis(500)));
    deadline.max(more)
}

/// Whether the objective of `model`, a linear one, falls without end if the model has a point.
/// This is decided in exact arithmetic, and `false` too where it is not.
pub(crate) fn falls_without_end(model: &ModelRepr, opts: &SolveOptions) -> bool {
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    let milp = Milp::new(model).and_then(Result::ok);
    milp.is_some_and(|milp| matches!(milp.far(None, deadline), Far::Falls(_)))
}

fn left(deadline: Option<Instant>) -> Option<Duration> {
    deadline.map(|d| d.saturating_duration_since(Instant::now()))
}

impl Milp {
    fn new(model: &ModelRepr) -> Option<Result<Self, BuildRefusal>> {
        // The extraction names a variable by its place in the list, which is its
        // column only when every variable is a scalar.
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let (objective, constant) = extract_linear_coeffs(&model.arena, model.objective)?;
        let rows = extract_linear_rows(model);
        if rows.len() != model.constraints.len() {
            return None;
        }
        Some(Self::from_rows(model, objective, constant, rows))
    }

    fn from_rows(
        model: &ModelRepr,
        objective: Vec<(usize, f64)>,
        constant: f64,
        rows: Vec<discopt_core::presolve::obbt::LinearRow>,
    ) -> Result<Self, BuildRefusal> {
        let refuse = |kind, detail: String| Err(BuildRefusal { kind, detail });
        let n_struct = model.n_vars;
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let (mut l, mut u) = (vec![0.0; n_struct], vec![0.0; n_struct]);
        let mut integer = Vec::new();
        let mut empty = false;
        for (j, v) in model.variables.iter().enumerate() {
            let (mut lo, mut hi) = (v.lb[0], v.ub[0]);
            if v.var_type == VarType::Binary {
                (lo, hi) = (lo.max(0.0), hi.min(1.0));
            }
            if v.var_type != VarType::Continuous {
                integer.push(j);
                (lo, hi) = ((lo - INT_TOL).ceil(), (hi + INT_TOL).floor());
            }
            if lo.is_nan() || hi.is_nan() {
                return refuse(RefusalKind::NonFinite, format!("a bound of {}", v.name));
            }
            if lo >= INF || hi <= -INF {
                return refuse(RefusalKind::PastSentinel, format!("the box of {}", v.name));
            }
            if lo > hi {
                empty |= lo > hi + 1e-6 * lo.abs().max(hi.abs()).max(1.0);
                (lo, hi) = (hi, lo);
            }
            (l[j], u[j]) = (lo.max(-INF), hi.min(INF));
        }
        let mut c = vec![0.0; n_struct];
        for (j, v) in objective {
            c[j] += sign * v;
        }
        if !constant.is_finite() || c.iter().any(|v| !v.is_finite()) {
            return refuse(RefusalKind::NonFinite, "the objective".into());
        }

        let mut entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_struct];
        let mut b = Vec::new();
        let mut kept = Vec::new();
        let mut judge = None;
        for (k, row) in rows.into_iter().enumerate() {
            if !row.rhs.is_finite() || row.coeffs.iter().any(|v| !v.is_finite()) {
                return refuse(RefusalKind::NonFinite, format!("constraint {k}"));
            }
            if row.rhs.abs() >= INF {
                return refuse(RefusalKind::PastSentinel, format!("constraint {k}"));
            }
            kept.push(row.coeffs.iter().any(|&v| v != 0.0));
            if !kept[k] {
                let broken = match row.sense {
                    ConstraintSense::Le => row.rhs < 0.0,
                    ConstraintSense::Ge => row.rhs > 0.0,
                    ConstraintSense::Eq => row.rhs != 0.0,
                };
                // The points are judged by the row as it is written, with its rounding.
                if broken && !empty {
                    let judge = match &mut judge {
                        Some(judge) => judge,
                        none => none.insert(PointCheck::new(model).map_err(|detail| {
                            let kind = RefusalKind::Function;
                            BuildRefusal { kind, detail }
                        })?),
                    };
                    empty = judge.row(k, &vec![0.0; n_struct]).is_err();
                }
                continue;
            }
            let i = b.len();
            b.push(row.rhs);
            for (&j, &v) in row.var_indices.iter().zip(&row.coeffs) {
                if v != 0.0 {
                    entries[j].push((i, v));
                }
            }
            let (slack, most) = match row.sense {
                ConstraintSense::Le => (1.0, INF),
                ConstraintSense::Ge => (-1.0, INF),
                ConstraintSense::Eq => (1.0, 0.0),
            };
            entries.push(vec![(i, slack)]);
            c.push(0.0);
            l.push(0.0);
            u.push(most);
        }
        let mut col_ptr = vec![0];
        let (mut row_idx, mut vals) = (Vec::new(), Vec::new());
        for col in &entries {
            for &(i, v) in col {
                row_idx.push(i);
                vals.push(v);
            }
            col_ptr.push(row_idx.len());
        }
        Ok(Milp {
            n_struct,
            m: b.len(),
            n: entries.len(),
            a: SparseCols::from_csc(col_ptr, row_idx, vals),
            c,
            l,
            u,
            b,
            integer,
            constant: sign * constant,
            sign,
            empty,
            kept,
        })
    }

    /// The names of the rows here, as [`RootBasis::rows`] has them.
    fn row_names<'a>(&'a self, model: &'a ModelRepr) -> impl Iterator<Item = (String, u8)> + 'a {
        let rows = model.constraints.iter().zip(&self.kept);
        let rows = rows.filter(|(_, &kept)| kept);
        rows.map(|(c, _)| (c.name.clone().unwrap_or_default(), c.sense as u8))
    }

    /// The kept `basis` for this problem: what is new starts at a bound if it is a
    /// variable, and in the basis if it is a row.
    fn started(&self, model: &ModelRepr, basis: &RootBasis) -> Vec<i8> {
        let columns = model.variables.iter().map(|v| {
            let known = basis.columns.get(&v.name);
            known.copied().unwrap_or(AT_LOWER)
        });
        let rows = self.row_names(model);
        let rows = rows.map(|name| basis.rows.get(&name).copied().unwrap_or(BASIC));
        columns.chain(rows).collect()
    }

    /// `found` by name. A column that presolve removed stands where the point `x` has it.
    fn named(&self, model: &ModelRepr, found: &[i8], x: &[f64]) -> RootBasis {
        let mut slack = self.b.clone();
        for (j, &v) in x.iter().enumerate().take(self.n_struct) {
            let (rows, vals) = self.a.col(j);
            for (&i, &a) in rows.iter().zip(vals) {
                slack[i] -= a * v;
            }
        }
        let status = |j: usize, v: Option<f64>| match (found.get(j), v) {
            (Some(&s), _) if s >= 0 => s,
            (_, Some(v)) if (v - self.l[j]).abs() <= 1e-9 * v.abs().max(1.0) => AT_LOWER,
            (_, Some(v)) if (v - self.u[j]).abs() <= 1e-9 * v.abs().max(1.0) => AT_UPPER,
            _ => BASIC,
        };
        let columns = model.variables.iter().enumerate();
        let rows = self.row_names(model).enumerate();
        RootBasis {
            columns: columns
                .map(|(j, v)| (v.name.clone(), status(j, x.get(j).copied())))
                .collect(),
            rows: rows
                .map(|(i, name)| {
                    // A slack is not negative, whichever sign it has in its row.
                    let v = (x.len() >= self.n_struct).then_some(slack[i].abs());
                    (name, status(self.n_struct + i, v))
                })
                .collect(),
        }
    }

    /// The dual of each constraint of the model and the reduced cost of each variable from the
    /// duals `y` of the rows here. A row that reads no variable is not among those.
    fn of_the_model(&self, y: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let reduced = (0..self.n_struct).map(|j| {
            let (rows, vals) = self.a.col(j);
            let priced: f64 = rows.iter().zip(vals).map(|(&i, a)| y[i] * a).sum();
            self.c[j] - priced
        });
        (self.by_constraint(y, 0.0), reduced.collect())
    }

    /// `rows`, one per row here, by the constraints of the model; `other` for one that reads no
    /// variable.
    fn by_constraint<T: Copy>(&self, rows: &[T], other: T) -> Vec<T> {
        let mut rows = rows.iter();
        let mut next = || *rows.next().expect("one per row");
        (self.kept.iter())
            .map(|&kept| if kept { next() } else { other })
            .collect()
    }

    /// The LP that this is without integers, solved to a vertex from the statuses `start`;
    /// `None` where a check fails.
    fn vertex(
        &self,
        check: &mut PointCheck,
        opts: &SolveOptions,
        deadline: Option<Instant>,
        start: Option<&[i8]>,
    ) -> Option<(Vertex, Ending)> {
        if self.empty {
            return None;
        }
        // Rounding a cost times a bound of 1e20 proves nothing.
        let far = |v: &f64, side: f64| if v.abs() >= OPEN_SIDE { side } else { *v };
        let l: Vec<f64> = self.l.iter().map(|v| far(v, -INF)).collect();
        let u: Vec<f64> = self.u.iter().map(|v| far(v, INF)).collect();
        let options = lp_options(VERTEX_TOL, VERTEX_PIVOTS, deadline, false);
        let (a, m, n, c, b) = (&self.a, self.m, self.n, &self.c, &self.b);
        let mut pivots = 0;
        let start = start.and_then(|s| start_from_statuses(a, m, n, &l, &u, s));
        if let Some(start) = start {
            let r = solve_lp_warm_csc(a.clone(), m, n, c, &l, &u, b, Some(&start), &options);
            pivots = r.iters;
            let found = self.judged(r, check, opts, deadline, (&l, &u));
            if found.is_some() {
                return found;
            }
        }
        let r = solve_cold(a.clone(), m, n, c, &l, &u, b, &options);
        let mut found = self.judged(r, check, opts, deadline, (&l, &u))?;
        found.0.pivots += pivots;
        Some(found)
    }

    /// `r`, an answer of the simplex method in the box `l`, `u`, if it stands.
    fn judged(
        &self,
        r: LpSolve,
        check: &mut PointCheck,
        opts: &SolveOptions,
        deadline: Option<Instant>,
        (l, u): (&[f64], &[f64]),
    ) -> Option<(Vertex, Ending)> {
        let mut ending = Ending::default();
        let mut found = Vertex {
            solution: self.nothing_yet(),
            rows: Vec::new(),
            reduced: Vec::new(),
            pivots: r.iters,
        };
        let answer = &mut found.solution;
        match r.status {
            LpStatus::Optimal if r.dual.len() == self.m => {
                let (a, m, n) = (&self.a, self.m, self.n);
                // The vertex may stand a rounding outside its box, which the declared model does
                // not forgive where a row holds only for that (#2927).
                let sides = l.iter().zip(u);
                let x: Vec<f64> = (r.x.iter().zip(sides))
                    .map(|(x, (l, u))| x.max(*l).min(*u))
                    .collect();
                let point = check.check(&x).ok()?;
                let value = self.sign * point.objective;
                answer.objective = Some(point.objective);
                answer.x = Some(point.x);
                answer.solutions = 1;
                // The simplex method takes a cost of rounding for 0, and the last digit decides.
                if let Far::Falls(ray) = self.far(Some((&r.basis, &r.dual)), deadline) {
                    answer.status = SolveStatus::Unbounded;
                    ending.ray = rounded(&ray);
                    return Some((found, ending));
                }
                let closes = |bound: f64| {
                    let bound = bound + self.constant;
                    (bound.is_finite() && gap_closed(value.max(bound), bound, opts))
                        .then_some(bound)
                };
                // Where costs tie with the rows on an open column, multipliers in floating point
                // may prove nothing: a reduced cost of 1e-16 times infinity.
                let bound = lp_safe_bound(&r, a, m, n, &self.c, l, u, &self.b)
                    .and_then(closes)
                    .or_else(|| {
                        let program = Program {
                            l,
                            u,
                            ..self.program()
                        };
                        let bound = program.exact_bound(&r.basis, deadline).ok()?;
                        closes(bound)
                    })?;
                if !(answer.x.as_ref()).is_some_and(|x| check.stands(x, value - bound.min(value))) {
                    return None; // the value hangs on rounding: `solve` has other points
                }
                answer.status = SolveStatus::Optimal;
                answer.bound = Some(self.sign * bound.min(value));
                answer.root_bound = answer.bound;
                answer.root_at = Some(Instant::now());
                (found.rows, found.reduced) = self.of_the_model(&r.dual);
                // A basis with a column missing is none.
                if r.basis.basic_vars.len() == m && r.basis.col_status.len() == n {
                    let (columns, rows) = r.basis.col_status.split_at(self.n_struct);
                    ending.columns = columns.to_vec();
                    ending.rows = self.by_constraint(rows, BASIC);
                }
            }
            LpStatus::Infeasible => {
                // What the simplex gives is a candidate.
                if !lp_proven_infeasible(&r.dual, &self.a, self.m, self.n, l, u, &self.b) {
                    return None;
                }
                answer.status = SolveStatus::Infeasible;
                answer.infeasible_how = Some("farkas-simplex");
                ending.farkas = Some(self.by_constraint(&r.dual, 0.0));
            }
            LpStatus::Unbounded if r.ray.len() >= self.n_struct => {
                let side = |v: &f64| if v.abs() >= INF { v.signum() } else { 0.0 };
                let l: Vec<f64> = l.iter().map(side).collect();
                let u: Vec<f64> = u.iter().map(side).collect();
                let ray = self.ray_near(&r.ray, &l, &u, deadline)?;
                let point = self.any_point(check, opts, deadline)?;
                answer.status = SolveStatus::Unbounded;
                answer.objective = Some(point.objective);
                answer.x = Some(point.x);
                answer.solutions = 1;
                ending.ray = rounded(&ray);
            }
            _ => return None,
        }
        Some((found, ending))
    }

    fn nothing_yet(&self) -> Solution {
        Solution {
            method: SolveMethod::Linear,
            status: SolveStatus::Unresolved,
            x: None,
            objective: None,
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
            solutions: 0,
        }
    }

    fn solve(
        &self,
        model: &ModelRepr,
        mut check: PointCheck,
        opts: &SolveOptions,
        deadline: Option<Instant>,
        hooks: Asked,
    ) -> Result<Solution, BuildRefusal> {
        let mut answer = self.nothing_yet();
        if opts
            .start
            .as_ref()
            .is_some_and(|s| s.len() != self.n_struct)
        {
            return Err(BuildRefusal {
                kind: RefusalKind::BadBox,
                detail: "the start has not one value per variable".into(),
            });
        }
        // A kept basis starts the engine's root, and rows written on demand need its search.
        let memory = opts.memory.as_ref().filter(|m| m.keeps_bases());
        if self.integer.is_empty() && hooks.points.is_none() && memory.is_none() {
            if let Some((found, _)) = self.vertex(&mut check, opts, deadline, None) {
                if let (Some(_), Some(first)) = (&found.solution.x, &opts.first_point) {
                    first.note();
                }
                return Ok(found.solution);
            }
        }
        let mut best = opts
            .start
            .as_ref()
            .and_then(|s| self.complete(s, &mut check, opts));
        answer.solutions = usize::from(best.is_some());
        if let (Some(_), Some(first)) = (&best, &opts.first_point) {
            first.note();
        }
        let mut seed = best.as_ref().map(|p| p.x.clone());
        let aim: Rc<Cell<Option<Aim>>> = Rc::default();
        if hooks.points.is_some() {
            best = None; // the engine asks about it first
        } else if let Some(p) = best.as_ref().filter(|p| !self.takes(&p.x)) {
            // The check allows a row more than the engine does, by the size of its terms, and
            // the engine would search as if there were no start (#3021).
            aim.set(Some(self.aim(p, opts)));
            seed = None;
        }
        // The flag is read with the deadline ([`discopt_core::clock`]).
        let monitor = Rc::new(RefCell::new(Monitor::new(&SolveOptions {
            interrupt: None,
            ..opts.clone()
        })));
        let sign = self.sign;
        let first = opts.first_point.clone();
        let aimed = aim.clone();
        let told = move |nodes, open, bound, best: Option<f64>| {
            if let (Some(_), Some(first)) = (best, &first) {
                first.note();
            }
            let aim = aimed.get();
            let best = best.map(|v| sign * v).or(aim.map(|a| a.held));
            let bound = aim.map_or(bound, |a| a.below.min(bound));
            monitor.borrow_mut().step(nodes, open, sign * bound, best);
        };
        let mut stop = MilpStop::None;
        let mut no_end = false;
        let mut bound = f64::NEG_INFINITY;
        let mut infeasible = self.empty;
        // The engine with the integers of a point fixed, for the values of the other variables.
        let others_at = |x: &[f64]| {
            let (l, u) = self.fixed(x);
            let whole = self.whole(OTHERS_NODES, left(deadline));
            self.run(
                Run {
                    l: &l,
                    u: &u,
                    hooks,
                    ..whole
                },
                opts,
            )
        };
        if !infeasible {
            let listens = opts.log.is_some() || opts.first_point.is_some();
            let listener = listens.then(|| Box::new(told.clone()) as _);
            let listening = clock::tell(listener);
            let tree = debug::tree();
            let run = Run {
                seed,
                cutoff: aim.get().map(|a| a.below),
                hooks,
                ..self.whole(self.most_nodes(opts, hooks), left(deadline))
            };
            let search = || match memory {
                None => self.searched(run, opts, deadline),
                Some(memory) => {
                    let start = memory.basis().map(|b| self.started(model, &b));
                    let (r, root) = with_root_basis(start, || self.searched(run, opts, deadline));
                    if root.used {
                        memory.basis_used();
                    }
                    if let Some(found) = root.found {
                        memory.keep_basis(self.named(model, &found, &r.0.x));
                    }
                    r
                }
            };
            let (mut r, mut endless) = if hooks.points.is_none() && hooks.cuts.is_none() {
                stop_without_exact_point(search)
            } else {
                search()
            };
            if r.stop == MilpStop::NoExactPoint && r.status != MilpStatus::Optimal {
                let point = r.obj.is_finite().then(|| check.check(&r.x).ok()).flatten();
                answer.solutions += usize::from(best.is_none() && point.is_some());
                best = self.better(best, point);
                aim.set(best.as_ref().map(|p| self.aim(p, opts)));
                (r, endless) =
                    self.within_tolerance(&mut check, r.nodes, aim.get(), opts, deadline);
            }
            // Above it nothing is searched, so nothing is proved.
            let most = aim.get().map_or(f64::INFINITY, |a| a.below);
            drop((listening, tree));
            // The engine may finish before its tree.
            told(r.nodes, 0, r.bound, r.obj.is_finite().then_some(r.obj));
            answer.nodes = r.nodes;
            stop = r.stop;
            no_end = endless;
            infeasible = r.status == MilpStatus::Infeasible;
            if infeasible && aim.get().is_some() {
                // Nothing is better than the point there is.
                (infeasible, bound) = (false, most);
            } else if infeasible {
                answer.infeasible_how = r.infeasible_provenance();
            } else {
                bound = r.bound.min(most);
                let root = r.proved_root_bound().map(|v| self.sign * v.min(most));
                answer.root_bound = root;
                answer.root_at = r.root_at;
                let held = r.obj.is_finite() && r.x.len() >= self.n_struct;
                if held && r.status != MilpStatus::Unbounded {
                    let point = check.check(&r.x).ok().or_else(|| {
                        answer.rejected_points += 1;
                        // Rounding an integer can break a row the engine accepted;
                        // the other variables may be able to repair it.
                        check.check(&others_at(&r.x).x).ok()
                    });
                    let held = best.as_ref().map(|p| p.objective);
                    best = self.better(best, point);
                    let now = best.as_ref().map(|p| p.objective);
                    answer.solutions += usize::from(now != held);
                }
                if let Some(p) = best.as_ref().filter(|p| p.excess > 0.0) {
                    let closed = |v: f64| {
                        bound.is_finite() && gap_closed((self.sign * v).max(bound), bound, opts)
                    };
                    let kept = self.kept_to_its_rows(model, p, opts, closed, others_at);
                    best = kept.or(best);
                }
            }
        }

        let value = best.as_ref().map(|p| self.sign * p.objective);
        answer.status = if infeasible {
            // A point that passes inside its tolerances leaves this unproved.
            match best {
                Some(_) => SolveStatus::Unresolved,
                None => SolveStatus::Infeasible,
            }
        } else if value.is_some_and(|v| bound.is_finite() && gap_closed(v.max(bound), bound, opts))
        {
            SolveStatus::Optimal
        } else {
            match stop {
                MilpStop::Time => SolveStatus::TimeLimit,
                // The engine stops up to a round before its limit: its nodes do not tell whose
                // limit it was.
                MilpStop::Nodes if self.most_nodes(opts, hooks) < opts.max_nodes => {
                    SolveStatus::Unresolved
                }
                MilpStop::Nodes | MilpStop::OpenNodes => SolveStatus::NodeLimit,
                MilpStop::Interrupted => SolveStatus::Interrupted,
                _ => SolveStatus::Unresolved,
            }
        };
        if answer.status == SolveStatus::Unresolved
            && !infeasible
            && bound == f64::NEG_INFINITY
            && hooks.points.is_none()
            && (no_end || self.endless(opts, deadline))
        {
            if best.is_none() {
                best = self.any_point(&mut check, opts, deadline);
                answer.solutions += usize::from(best.is_some());
            }
            answer.status = match best {
                Some(_) => SolveStatus::Unbounded,
                None => SolveStatus::InfeasibleOrUnbounded,
            };
        }
        // As for a vertex: a cost of rounding is one.
        if answer.status == SolveStatus::Optimal && hooks.points.is_none() {
            match self.far(None, deadline) {
                Far::Falls(_) => {
                    answer.status = SolveStatus::Unbounded;
                    bound = f64::NEG_INFINITY;
                    answer.root_bound = None;
                }
                Far::Unknown => answer.warning = Some(UNCHECKED_END),
                Far::Ends => {}
            }
        } else if bound.is_finite() && !infeasible && hooks.points.is_none() {
            // And so is one that a limit left on the way.
            if let Far::Falls(_) = self.far(None, a_little_more(opts, deadline)) {
                answer.status = match best {
                    Some(_) => SolveStatus::Unbounded,
                    None => SolveStatus::InfeasibleOrUnbounded,
                };
                bound = f64::NEG_INFINITY;
                answer.root_bound = None;
            }
        }
        answer.objective = best.as_ref().map(|p| p.objective);
        answer.x = best.map(|p| p.x);
        if bound.is_finite() && !infeasible {
            // Within the check's tolerances a point can beat the bound; a reader
            // expects the bound on its own side.
            answer.bound = Some(self.sign * value.map_or(bound, |v| v.min(bound)));
        }
        Ok(answer)
    }

    /// The nodes that the engine may take. Without an integer there is nothing to split, and it
    /// would solve the root for ever where the LP has no bound that rounding leaves standing: a
    /// cost that nearly cancels along a direction without an end.
    fn most_nodes(&self, opts: &SolveOptions, hooks: Asked) -> usize {
        match self.integer.is_empty() && hooks.points.is_none() {
            true => opts.max_nodes.min(LP_NODES),
            false => opts.max_nodes,
        }
    }

    /// A point with the integers of `p` that keeps the rows and is worth as much, where `p` moved
    /// onto its rows is not: where the gap is `closed` at the value of `p` and open at that of the
    /// point moved.
    ///
    /// A binary that is 1 - 1e-9 in the engine's linear program is 1 to the engine, and the
    /// continuous variables stay where `y <= 50 (1 - b)` left them, 5e-8 off their row at `b = 1`.
    /// That passes the check, and 1200 units of `y` earn 1.2e-5 by it. `Model.solve()` moves the
    /// point onto its rows, and there the gap was open and the proof lost (#3016). The linear
    /// program with the integers at whole numbers has no such room.
    fn kept_to_its_rows(
        &self,
        model: &ModelRepr,
        p: &CheckedPoint,
        opts: &SolveOptions,
        closed: impl Fn(f64) -> bool,
        others_at: impl Fn(&[f64]) -> MilpResult,
    ) -> Option<CheckedPoint> {
        if self.integer.is_empty() || !closed(p.objective) {
            return None;
        }
        let mut check = (PointCheck::new(model).ok()?.switched(opts.switched)).on_the_way(true);
        if closed(check.cleaned(p)?.objective) {
            return None;
        }
        let other = others_at(&p.x);
        if other.x.len() < self.n_struct {
            return None;
        }
        let other = check.check(&other.x).ok()?;
        let other = check.cleaned(&other).unwrap_or(other);
        closed(other.objective).then_some(other)
    }

    fn better(&self, a: Option<CheckedPoint>, b: Option<CheckedPoint>) -> Option<CheckedPoint> {
        match (a, b) {
            (Some(a), Some(b)) => Some(if self.sign * b.objective < self.sign * a.objective {
                b
            } else {
                a
            }),
            (a, b) => a.or(b),
        }
    }

    /// What is left to look for with `p` at hand: what is not better by more than the gap is of
    /// no use.
    fn aim(&self, p: &CheckedPoint, opts: &SolveOptions) -> Aim {
        Aim {
            held: p.objective,
            below: one_gap_below(self.sign * p.objective, opts),
        }
    }

    /// The search of a problem without a point that may have one within the tolerances of its
    /// rows (#3021), after `nodes` of it: over rows as wide as the check lets a point miss
    /// them. Every point of the problem is in it, so its bound and its verdict hold for the
    /// problem. Where the check has more to say against its point, or nothing is proved, the
    /// search as it was.
    fn within_tolerance(
        &self,
        check: &mut PointCheck,
        mut nodes: usize,
        aim: Option<Aim>,
        opts: &SolveOptions,
        deadline: Option<Instant>,
    ) -> (MilpResult, bool) {
        // The wider rows are open on the same sides, so an objective without an end has none
        // over them either, and the other way round.
        let run = |l, u, nodes| {
            let most = self.most_nodes(opts, Asked::default());
            let most = most.saturating_sub(nodes);
            let whole = self.whole(most, left(deadline));
            let run = Run {
                l,
                u,
                cutoff: aim.map(|a| a.below),
                ..whole
            };
            self.searched(run, opts, deadline)
        };
        let (l, u) = self.widened();
        let (mut r, mut endless) = stop_without_exact_point(|| run(&l, &u, nodes));
        let held = |r: &MilpResult| r.obj.is_finite() && r.status != MilpStatus::Unbounded;
        let mut refused = held(&r) && check.check(&r.x).is_err();
        if r.stop == MilpStop::NoExactPoint && r.status != MilpStatus::Optimal {
            if held(&r) && !refused {
                // A point past them that the check takes: no claim then.
                nodes += r.nodes;
                (r, endless) = run(&l, &u, nodes);
                refused = held(&r) && check.check(&r.x).is_err();
            } else if self.has_no_point(&l, &u, deadline) {
                // Not even there, by a proof of its own and not by the engine's word: what the
                // engine leaves out for being no better than a point that the check refuses
                // is no reason to call the problem infeasible (#3023).
                (r.status, r.stop) = (MilpStatus::Infeasible, MilpStop::None);
                refused = false;
            } else {
                refused = true;
            }
        }
        if refused {
            nodes += r.nodes;
            (r, endless) = run(&self.l, &self.u, nodes);
        }
        r.nodes += nodes;
        (r, endless)
    }

    /// Whether the rows have no point in the box `l`, `u`, with the integers relaxed. The duals
    /// of the least that the rows are missed by, all together, are the ray, and it is checked on
    /// the rows and the box: an LP that is empty by no more than the tolerances ends without one.
    fn has_no_point(&self, l: &[f64], u: &[f64], deadline: Option<Instant>) -> bool {
        let (a, m, n, b) = (&self.a, self.m, self.n, &self.b);
        let (mut starts, mut rows, mut vals) = (vec![0], Vec::new(), Vec::new());
        for j in 0..n {
            let (r, v) = a.col(j);
            rows.extend_from_slice(r);
            vals.extend_from_slice(v);
            starts.push(rows.len());
        }
        for i in 0..2 * m {
            rows.push(i % m);
            vals.push(if i < m { 1.0 } else { -1.0 });
            starts.push(rows.len());
        }
        let with = |side: &[f64], miss: f64| [side, &vec![miss; 2 * m]].concat();
        let (c, low, high) = (with(&vec![0.0; n], 1.0), with(l, 0.0), with(u, INF));
        let elastic = SparseCols::from_csc(starts, rows, vals);
        let options = lp_options(VERTEX_TOL, VERTEX_PIVOTS, deadline, false);
        let r = solve_cold(elastic, m, n + 2 * m, &c, &low, &high, b, &options);
        r.status == LpStatus::Optimal && lp_has_no_point(&r.dual, a, m, n, l, u, b)
    }

    /// The box with the slack of every row wider by what [`PointCheck`] lets a point miss the
    /// row by, less a tenth for the engine's own rounding: `1e-6` of the right side, and no
    /// more than a move of `1e-4` in a continuous variable makes up for.
    fn widened(&self) -> (Vec<f64>, Vec<f64>) {
        let mut largest = vec![0.0f64; self.m];
        let mut integer = vec![false; self.n];
        self.integer.iter().for_each(|&j| integer[j] = true);
        for j in (0..self.n_struct).filter(|&j| !integer[j]) {
            let (rows, vals) = self.a.col(j);
            for (&i, v) in rows.iter().zip(vals) {
                largest[i] = largest[i].max(v.abs());
            }
        }
        let (mut l, mut u) = (self.l.clone(), self.u.clone());
        for (i, (b, largest)) in self.b.iter().zip(largest).enumerate() {
            let j = self.n_struct + i;
            let room = 0.9 * (1e-6 * b.abs().max(1.0)).min(1e-4 * largest);
            l[j] -= room;
            if u[j] < INF {
                u[j] += room;
            }
        }
        (l, u)
    }

    /// Whether the engine takes `x` for its first incumbent.
    fn takes(&self, x: &[f64]) -> bool {
        let (c, l, u, b) = (&self.c, &self.l, &self.u, &self.b);
        takes_seed(x, &self.integer, &self.a, self.m, self.n, c, l, u, b)
    }

    /// The box with every integer fixed at its rounded value in `x`.
    fn fixed(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (mut l, mut u) = (self.l.clone(), self.u.clone());
        for &j in &self.integer {
            l[j] = x[j].round().clamp(self.l[j], self.u[j]);
            u[j] = l[j];
        }
        (l, u)
    }

    /// The caller's start: itself if the model accepts it, else the best point found
    /// with the integers it gives fixed.
    fn complete(
        &self,
        start: &[f64],
        check: &mut PointCheck,
        opts: &SolveOptions,
    ) -> Option<CheckedPoint> {
        if let Ok(p) = check.check(start) {
            return Some(p);
        }
        let given = |j: &usize| start[*j].is_finite();
        if self.empty || !self.integer.iter().any(given) {
            return None;
        }
        let (mut l, mut u) = (self.l.clone(), self.u.clone());
        for &j in self.integer.iter().filter(|j| given(j)) {
            l[j] = start[j].round().clamp(self.l[j], self.u[j]);
            u[j] = l[j];
        }
        let time = opts
            .time_limit
            .map(|t| clock::budget(t.mul_f64(START_SHARE)));
        let r = self.run(
            Run {
                l: &l,
                u: &u,
                ..self.whole(START_NODES.min(opts.max_nodes), time)
            },
            opts,
        );
        check.check(&r.x).ok()
    }

    /// Whether a direction improves the objective and leaves no row or bound, checked in
    /// exact arithmetic. With a feasible point it proves that the objective has no end.
    /// For rational data (every `f64` is) the direction has an integer multiple, so it
    /// proves a model with integers unbounded too.
    fn endless(&self, opts: &SolveOptions, deadline: Option<Instant>) -> bool {
        matches!(self.end(opts, deadline), Some(End::Ray(_)))
    }

    /// Whether the objective of the relaxation has an end, as [`Program::end_of_ties`] has it. A
    /// ray is one in exact arithmetic.
    fn end(&self, opts: &SolveOptions, deadline: Option<Instant>) -> Option<End> {
        // A bounded direction has nowhere to go; the rest is cut to unit length.
        let (l, u) = self.open_sides();
        let zero = vec![0.0; self.m];
        let r = self.run(
            Run {
                l: &l,
                u: &u,
                b: &zero,
                integer: &[],
                constant: 0.0,
                ..self.whole(POINT_NODES, left(deadline))
            },
            opts,
        );
        let found = r.obj < 0.0 && r.x.len() >= self.n_struct;
        let near = found.then(|| self.ray_near(&r.x, &l, &u, deadline));
        if let Some(ray) = near.flatten() {
            return Some(End::Ray(ray.into_iter().enumerate().collect()));
        }
        // An LP in floating point may not see by how little a direction improves the objective.
        let program = self.program();
        let end = match program.end_of_ties(None, deadline)? {
            End::Open => program.solved_end(deadline),
            end => end,
        };
        Some(match end {
            End::Ray(ray) if self.of_the_columns(&ray, &l, &u).is_none() => End::Open,
            end => end,
        })
    }

    /// What becomes of the objective of a problem that has an optimum in floating point. `known`
    /// is as in [`Program::end_of_ties`].
    fn far(&self, known: Option<(&Basis, &[f64])>, deadline: Option<Instant>) -> Far {
        match self.program().end_of_ties(known, deadline) {
            None | Some(End::Bounded) => Far::Ends,
            Some(End::Open) => Far::Unknown,
            Some(End::Ray(ray)) => {
                let (l, u) = self.open_sides();
                let ray = self.of_the_columns(&ray, &l, &u);
                ray.map_or(Far::Unknown, Far::Falls)
            }
        }
    }

    /// -1 and 1 for the sides that are open, and 0 for the others.
    fn open_sides(&self) -> (Vec<f64>, Vec<f64>) {
        let lower = self.l.iter().map(|&v| if v <= -INF { -1.0 } else { 0.0 });
        let upper = self.u.iter().map(|&v| if v >= INF { 1.0 } else { 0.0 });
        (lower.collect(), upper.collect())
    }

    /// `ray` without the slacks, if it [keeps everything](Self::keeps_everything).
    fn of_the_columns(
        &self,
        ray: &[(usize, BigRational)],
        l: &[f64],
        u: &[f64],
    ) -> Option<Vec<BigRational>> {
        let mut d = vec![BigRational::zero(); self.n_struct];
        for (j, v) in ray.iter().filter(|(j, _)| *j < self.n_struct) {
            d[*j] = v.clone();
        }
        self.keeps_everything(&d, l, u).then_some(d)
    }

    /// Any point the model accepts.
    fn any_point(
        &self,
        check: &mut PointCheck,
        opts: &SolveOptions,
        deadline: Option<Instant>,
    ) -> Option<CheckedPoint> {
        let zero = vec![0.0; self.n];
        let whole = self.whole(POINT_NODES, left(deadline));
        let r = self.run(Run { c: &zero, ..whole }, opts);
        check.check(&r.x).ok()
    }

    /// A direction near `d` that has negative cost and keeps every row and bound, exactly.
    /// The LP's rounding is removed by trying small denominators, and then by
    /// [`Self::on_its_rows`].
    fn ray_near(
        &self,
        d: &[f64],
        l: &[f64],
        u: &[f64],
        deadline: Option<Instant>,
    ) -> Option<Vec<BigRational>> {
        let d = &d[..self.n_struct];
        if d.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let kept = |v: &&f64| **v > RAY_NOISE;
        let sizes: Vec<f64> = d.iter().map(|v| v.abs()).collect();
        let least = sizes.iter().filter(kept).copied().reduce(f64::min)?;
        let most = sizes.iter().copied().fold(0.0, f64::max);
        let whole = [least, most].iter().find_map(|&unit| {
            (1..=12).find_map(|q| {
                let q = f64::from(q);
                let near: Vec<f64> = d.iter().map(|v| (v / unit * q).round()).collect();
                if near.iter().any(|v| !v.is_finite()) {
                    return None;
                }
                let near: Vec<_> = near.into_iter().map(exact).collect();
                self.keeps_everything(&near, l, u).then_some(near)
            })
        });
        whole.or_else(|| {
            let near = self.on_its_rows(d, deadline)?;
            self.keeps_everything(&near, l, u).then_some(near)
        })
    }

    /// The direction near `d` that keeps exactly, as equations, the rows that `d` keeps so but
    /// for rounding: some components as they are, and one for each such row solved for.
    ///
    /// Rows of decimal numbers may hold for no small multiple of whole numbers: `9 z >= 0.04 x`
    /// has `(225, 1)` on it, and with `0.04` as the machine has it that breaks the row by 2e-16.
    fn on_its_rows(&self, d: &[f64], deadline: Option<Instant>) -> Option<Vec<BigRational>> {
        let most = d.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let of_use = |j: &usize| d[*j].abs() > RAY_NOISE * most;
        let mut rows = vec![Vec::new(); self.m];
        let mut sums = vec![(0.0f64, 0.0f64); self.m];
        for j in (0..d.len()).filter(of_use) {
            let (at, vals) = self.a.col(j);
            for (&i, &a) in at.iter().zip(vals).filter(|(_, a)| **a != 0.0) {
                rows[i].push((j, a));
                sums[i] = (sums[i].0 + a * d[j], sums[i].1 + (a * d[j]).abs());
            }
        }
        let is_equation = |i: usize| self.u[self.n_struct + i] == 0.0;
        let mut tight: Vec<Vec<(usize, f64)>> = (rows.into_iter().enumerate())
            .filter(|(i, row)| {
                let (sum, size) = sums[*i];
                !row.is_empty() && (is_equation(*i) || sum.abs() <= RAY_ON_ROW * size)
            })
            .map(|(_, row)| row)
            .collect();
        tight.sort_by_key(Vec::len);

        // A component at the end of the box is the scale of the direction, so the last choice.
        let inside = |j: usize| d[j].abs() < most * (1.0 - RAY_NOISE);
        let mut solved: Vec<(usize, BTreeMap<usize, BigRational>)> = Vec::new();
        let mut work = 0u64;
        for row in tight {
            let mut row: BTreeMap<usize, BigRational> =
                row.into_iter().map(|(j, a)| (j, exact(a))).collect();
            for (j, by) in &solved {
                let Some(a) = row.remove(j) else { continue };
                for (k, v) in by {
                    let term = &a * v;
                    let words = (term.numer().bits() + term.denom().bits()) / 64 + 1;
                    work += words * words;
                    if work > RAY_WORK || deadline.is_some_and(clock::past) {
                        return None;
                    }
                    let entry = row.entry(*k).or_insert_with(BigRational::zero);
                    *entry += term;
                    if entry.is_zero() {
                        row.remove(k);
                    }
                }
            }
            let size = |(j, a): (&usize, &BigRational)| {
                (a.to_f64().map_or(0.0, |a| (a * d[*j]).abs()), inside(*j))
            };
            let best = row.iter().map(|t| (size(t), *t.0));
            let best = best.max_by(|(a, _), (b, _)| a.1.cmp(&b.1).then(a.0.total_cmp(&b.0)));
            let Some((_, j)) = best else { continue };
            let a = -row.remove(&j).expect("chosen from the row");
            row.values_mut().for_each(|v| *v /= &a);
            solved.push((j, row));
        }
        let mut near: Vec<BigRational> = (0..d.len())
            .map(|j| {
                if of_use(&j) {
                    exact(d[j])
                } else {
                    BigRational::zero()
                }
            })
            .collect();
        // A component is written by those that no row before its own is solved for.
        for (j, by) in solved.iter().rev() {
            near[*j] = by.iter().map(|(k, v)| v * &near[*k]).sum();
        }
        Some(near)
    }

    fn keeps_everything(&self, d: &[BigRational], l: &[f64], u: &[f64]) -> bool {
        let in_cone =
            |j: usize| (!d[j].is_negative() || l[j] < 0.0) && (!d[j].is_positive() || u[j] > 0.0);
        if !(0..d.len()).all(in_cone) {
            return false;
        }
        let mut cost = BigRational::zero();
        let mut activity = vec![BigRational::zero(); self.m];
        for (j, v) in d.iter().enumerate().filter(|(_, v)| !v.is_zero()) {
            cost += exact(self.c[j]) * v;
            let (rows, vals) = self.a.col(j);
            for (&i, &a) in rows.iter().zip(vals) {
                activity[i] += exact(a) * v;
            }
        }
        // A slack takes up `-activity / its sign`, which must not be negative; that of
        // an equality takes up nothing.
        let mut slack = vec![0.0; self.m];
        for j in (self.n_struct..self.n).filter(|&j| self.u[j] > 0.0) {
            let (rows, vals) = self.a.col(j);
            slack[rows[0]] = vals[0];
        }
        cost.is_negative()
            && activity.iter().zip(&slack).all(|(a, &s)| {
                a.is_zero() || (s > 0.0 && a.is_negative()) || (s < 0.0 && a.is_positive())
            })
    }

    /// The relaxation.
    fn program(&self) -> Program<'_> {
        Program {
            a: &self.a,
            m: self.m,
            n: self.n,
            c: &self.c,
            l: &self.l,
            u: &self.u,
            b: &self.b,
        }
    }

    /// This problem as it is, under a node and a time limit.
    fn whole(&self, max_nodes: usize, time: Option<Duration>) -> Run<'_> {
        Run {
            c: &self.c,
            l: &self.l,
            u: &self.u,
            b: &self.b,
            integer: &self.integer,
            constant: self.constant,
            max_nodes,
            time,
            seed: None,
            cutoff: None,
            hooks: Asked::default(),
        }
    }

    /// [`Self::run`] of the whole model, and whether it ended because the objective has no end
    /// ([`Self::endless`]). A search with an integer that has no bound can split it for ever on
    /// the way there, each point better than the last by a rounding.
    fn searched(
        &self,
        run: Run,
        opts: &SolveOptions,
        deadline: Option<Instant>,
    ) -> (MilpResult, bool) {
        let sides = self.l.iter().zip(&self.u).take(self.n_struct);
        let open = sides.into_iter().any(|(l, u)| *l <= -INF || *u >= INF);
        // Without an integer the next node is the same LP again.
        let nodes = match run.integer.is_empty() {
            true => 1,
            false => BOUNDLESS_NODES,
        };
        if !open || run.hooks.points.is_some() || run.max_nodes <= nodes {
            return (self.run(run, opts), false);
        }
        let mut first = {
            let _stop = without_bound(WithoutBound::StopAfter(nodes));
            self.run(run.clone(), opts)
        };
        let undecided = match first.stop {
            MilpStop::NoBound => true,
            // It ended by itself, and may have left out nodes without a bound.
            MilpStop::None => match first.status {
                MilpStatus::Infeasible | MilpStatus::Unbounded => false,
                MilpStatus::Optimal => !first.bound.is_finite(),
                MilpStatus::Feasible | MilpStatus::NodeLimit => true,
            },
            // A node limit is not that stop, though the engine may reach it a node early.
            _ => false,
        };
        if !undecided {
            return (first, false);
        }
        let _prove = without_bound(match self.end(opts, deadline) {
            Some(End::Ray(_)) => return (first, true),
            Some(End::Bounded) => WithoutBound::Prove,
            Some(End::Open) | None => WithoutBound::GoOn,
        });
        let held = first.obj.is_finite() && first.x.len() >= self.n_struct;
        first.x.truncate(self.n_struct);
        let mut second = self.run(
            Run {
                max_nodes: run.max_nodes.saturating_sub(first.nodes),
                time: left(deadline),
                seed: held.then_some(first.x).or(run.seed),
                ..run
            },
            opts,
        );
        second.nodes += first.nodes;
        second.lp_iters += first.lp_iters;
        second.bound = second.bound.max(first.bound);
        (second, false)
    }

    fn run(&self, run: Run, opts: &SolveOptions) -> MilpResult {
        // The engine adds its limit to the clock: one past the clock's end is none.
        let fits = |t: &Duration| Instant::now().checked_add(t.saturating_mul(2)).is_some();
        let time_limit_s = run.time.filter(fits).map(|t| t.as_secs_f64());
        // The root cut budget is the one `Model.solve()` ships, and so is what an open
        // node is taken to hold: three vectors, a basis and its own fields.
        let cut_time = time_limit_s.map_or(f64::INFINITY, |t| (0.5 * t).max(0.5));
        let cut_time = cut_time.min(ROOT_CUT_TIME_MAX);
        let node_bytes = 25 * self.n + 8 * self.m + 256;
        let options = MilpOptions {
            n_struct: self.n_struct,
            integer_cols: run.integer.to_vec(),
            implied_int_cols: Vec::new(),
            max_stall_nodes: 0,
            max_leaves: 0,
            max_improving_sols: 0,
            incumbent_pool: 0,
            max_work: None,
            max_nodes: run.max_nodes,
            max_open_nodes: Some((FRONTIER_BYTES / node_bytes).max(1000)),
            time_limit_s,
            stall_time_s: None,
            selection: SelectionStrategy::BestFirst,
            branch_rule: BranchRule::Reliability,
            rel_gap_max_abs: true,
            gap_obj_offset: 0.0,
            bound_hook: None,
            bound_hook_every: 1,
            orbitopes: None,
            symmetry: None,
            extend_no_incumbent_s: None,
            gap_tol: opts.rel_gap,
            abs_gap_tol: Some(opts.abs_gap),
            root_cuts: 1500,
            cut_rounds: 150,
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
            initial_incumbent: run.seed,
            objective_cutoff: run.cutoff,
            // As many as `Model.solve()` gives its callback.
            node_hook_rounds: match run.hooks.cuts {
                Some(_) => HOOK_ROUNDS,
                None => 0,
            },
            node_hook_cut_cap: HOOK_ROWS,
            // Shares of the time (role 2): a deterministic root ends on its round counts.
            root_cut_time_s: (!clock::is_deterministic()).then_some(cut_time),
            root_cut_noinc_time_s: (!clock::is_deterministic())
                .then_some((0.5 * cut_time).max(0.5)),
            relaxable_rows: None,
            caller_rechecks_points: false,
            presolve_infeasible_claim: false,
            batched_search: false,
            tree_threads: opts.tree_threads(),
            root_cut_prune: true,
            simplex: SimplexOptions::default(),
            convex_terms: None,
        };
        solve_milp_node_hooked(
            self.a.clone(),
            self.m,
            self.n,
            run.c,
            run.l,
            run.u,
            run.b,
            run.constant,
            &options,
            None,
            run.hooks.points,
            run.hooks.cuts,
        )
        .tallied(&options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model};
    use discopt_core::bnb::spatial_solve::solve_spatial;

    /// `x + y <= 1` and `x + y >= 1 + off`: rows that miss each other by less than their
    /// tolerances are no proof that nothing passes them.
    #[test]
    fn infeasible_needs_a_ray_that_holds_within_the_tolerances() {
        for (off, claims) in [(1.0, true), (1e-3, true), (1e-7, false)] {
            let mut m = Model::new();
            let x = m.add_var(VarType::Continuous, 0.0, 5.0).unwrap();
            let y = m.add_var(VarType::Continuous, 0.0, 5.0).unwrap();
            m.add_constraint(f64::NEG_INFINITY, x + y, 1.0).unwrap();
            m.add_constraint(1.0 + off, x + y, f64::INFINITY).unwrap();
            m.set_objective(ObjectiveSense::Minimize, x + 2.0 * y)
                .unwrap();
            let (model, _) = crate::kept::Kept::of(&m, None).split();
            let found = solve_lp(&model, &SolveOptions::default()).unwrap();
            let status = found.map(|v| v.solution.status);
            assert_eq!(
                status == Some(SolveStatus::Infeasible),
                claims,
                "{off}: {status:?}"
            );
        }
    }

    /// #3030: the bound of an LP is that of its duals, not that less 1e-12 of its terms, which
    /// here is 2e-4. So the proof stands at a gap of 0 too, with rows and without.
    #[test]
    fn the_bound_of_a_large_optimum_is_the_optimum() {
        let closed = [(0.0, 0.0), (0.0, 1e-6), (1e-9, 1e-6), (1e-4, 1e-6)];
        for (rows, (rel_gap, abs_gap)) in [0, 1, 2].into_iter().flat_map(|r| closed.map(|g| (r, g)))
        {
            let mut m = Model::new();
            let v = m.add_var(VarType::Continuous, 0.0, 1e15).unwrap();
            let s = m.add_var(VarType::Continuous, 0.0, 2e11).unwrap();
            if rows > 0 {
                // It holds with room.
                m.add_constraint(f64::NEG_INFINITY, v + s, 1e16).unwrap();
            }
            if rows > 1 {
                // It holds with equality, in place of the bound of `s`.
                m.add_constraint(f64::NEG_INFINITY, 2.0 * s, 4e11).unwrap();
            }
            m.set_objective(ObjectiveSense::Maximize, 1.4e9 + 1e-3 * s + 1e-12 * v)
                .unwrap();
            let (model, _) = crate::kept::Kept::of(&m, None).split();
            let opts = SolveOptions {
                rel_gap,
                abs_gap,
                ..SolveOptions::default()
            };
            let found = solve_lp(&model, &opts).unwrap().expect("a proof").solution;
            let at = format!("{rows} rows, gap {rel_gap} {abs_gap}");
            assert_eq!(found.status, SolveStatus::Optimal, "{at}");
            assert_eq!(found.objective, Some(1_600_001_000.0), "{at}");
            assert_eq!(found.bound, Some(1_600_001_000.0), "{at}");
        }
    }

    /// #3016: the test of the engine and of `Model.solve()`, with nothing added for rounding.
    #[test]
    fn a_gap_is_closed_by_what_was_asked_for() {
        let opts = SolveOptions {
            rel_gap: 1e-9,
            abs_gap: 1e-6,
            ..SolveOptions::default()
        };
        for (v, b, closed) in [
            (9_899.999_998_25, 9_900.0, true),
            (9_899.999_988, 9_900.000_000_08, false),
            (1e9, 1e9 + 1.0, true),
            (1e9, 1e9 + 1.5, false),
            (0.0, 1e-6, true),
            (0.0, 1.5e-6, false),
            (0.0, f64::INFINITY, false),
        ] {
            assert_eq!(gap_closed(v, b, &opts), closed, "{v} {b}");
        }
    }

    /// #3021: a bound one gap below a value closes the gap, whatever the two round to.
    #[test]
    fn one_gap_below_closes_the_gap() {
        let mut rounded = 0;
        for (rel_gap, abs_gap) in [(1e-4, 1e-6), (1e-9, 1e-6), (1e-9, 0.0), (0.0, 0.0)] {
            let opts = SolveOptions {
                rel_gap,
                abs_gap,
                ..SolveOptions::default()
            };
            for k in 0..2000 {
                let value = 9261.139363522447 * (0.0173 * k as f64 - 5.0);
                let (gap, below) = (
                    abs_gap.max(rel_gap * value.abs()),
                    one_gap_below(value, &opts),
                );
                assert!(gap_closed(value, below, &opts), "{value} {below}");
                assert!(value - below >= gap - 1e-15 * value.abs().max(1.0) * 4.0);
                rounded += usize::from(!gap_closed(value, value - gap, &opts));
            }
        }
        assert!(
            rounded > 1000,
            "{rounded}: the rounding is what this is about"
        );
    }

    /// #3021: a start that only the check takes, and nothing better by the gap. That is a proof,
    /// at the root and with every cost. By a rounding it was none for more than a third of them,
    /// and another search had to do it again.
    #[test]
    fn a_start_with_nothing_one_gap_below_is_proved() {
        let mut ran = 0;
        for k in 0..60 {
            let unit = 1.0 + 0.0173 * k as f64;
            let mut m = Model::new();
            let x = m.add_var(VarType::Continuous, 0.0, 5000.0).unwrap();
            let y = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
            m.add_constraint(1000.0, x + y, f64::INFINITY).unwrap();
            m.set_objective(ObjectiveSense::Minimize, unit * x + 3.0 * unit * y)
                .unwrap();
            let (model, _) = crate::kept::Kept::of(&m, None).split();
            let start = vec![1000.0 - 5e-5, 0.0];
            let opts = SolveOptions {
                start: Some(start.clone()),
                ..SolveOptions::default()
            };
            let s = solve_linear(&model, &opts).unwrap().unwrap();
            assert_eq!(s.status, SolveStatus::Optimal, "{unit}: {s:?}");
            assert_eq!(s.x.as_ref(), Some(&start), "{unit}");
            assert!(s.nodes <= 1 && s.bound < s.objective, "{unit}: {s:?}");
            ran += 1;
        }
        assert_eq!(ran, 60);
    }

    /// Linear programs solved, edited and solved again: the kept basis leads to the same
    /// optimum in clearly fewer iterations, through presolve and with rows and columns
    /// that come and go.
    #[test]
    fn a_kept_basis_saves_iterations() {
        let mut state = 0x7a31u64;
        let mut below = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let (mut anew, mut again, mut used) = (0, 0, 0);
        for case in 0..12 {
            let mut m = Model::new();
            let vars: Vec<_> = (0..40)
                .map(|_| {
                    let most = 3.0 + below(9) as f64;
                    m.add_var(VarType::Continuous, 0.0, most).unwrap()
                })
                .collect();
            let mut sum = |least: u64| {
                let terms = vars.iter().map(|&v| (least + below(9)) as f64 * v);
                terms.sum::<Expr>()
            };
            let mut rows = Vec::new();
            for k in 0..25 {
                let least = 150.0 + 7.0 * k as f64;
                rows.push(m.add_constraint(least, sum(0), f64::INFINITY).unwrap());
            }
            m.set_objective(ObjectiveSense::Minimize, sum(1)).unwrap();
            let mut solve = |m: &Model, basis: Option<&RootBasis>| {
                let (model, _) = crate::kept::Kept::of(m, None).split();
                let milp = Milp::new(&model).unwrap().unwrap();
                let start = basis.map(|b| milp.started(&model, b));
                let opts = SolveOptions::default();
                let run = || milp.run(milp.whole(usize::MAX, None), &opts);
                let (r, root) = with_root_basis(start, run);
                assert_eq!(r.status, MilpStatus::Optimal, "case {case}");
                used += usize::from(root.used);
                let basis = milp.named(&model, &root.found.expect("a root LP"), &r.x);
                (r.obj, r.lp_iters, basis)
            };
            let (_, _, basis) = solve(&m, None);
            m.set_sides(rows[3], 190.0, f64::INFINITY).unwrap();
            m.set_bounds(vars[5], 0.0, 2.0).unwrap();
            m.delete_constraint(rows[7]).unwrap();
            m.add_constraint(20.0, vars[0] + 9.0 * vars[1] + 9.0 * vars[2], 300.0)
                .unwrap();
            let new = m.add_var(VarType::Continuous, 0.0, 1.0).unwrap();
            m.set_coefficient(rows[1], new, 5.0).unwrap();
            m.set_objective_coefficient(new, 1.0).unwrap();
            let (v, i, _) = solve(&m, None);
            let (w, j, _) = solve(&m, Some(&basis));
            assert!((v - w).abs() <= 1e-6 * v.abs(), "case {case}: {v} {w}");
            anew += i;
            again += j;
        }
        eprintln!("{anew} iterations, {again} from a kept basis");
        assert_eq!(used, 12);
        assert!(2 * again < anew, "{again} against {anew}");
    }

    /// Random mixed-integer linear models: this route against the spatial search, an
    /// engine of its own.
    #[test]
    fn agrees_with_the_spatial_search() {
        let mut state = 0x9e37u64;
        let mut below = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let (mut optimal, mut infeasible) = (0, 0);
        for case in 0..160 {
            let mut m = Model::new();
            let mut vars = Vec::new();
            for j in 0..7 {
                let lo = below(6) as f64 - 3.5;
                let kind = [VarType::Continuous, VarType::Integer][j % 2];
                vars.push(m.add_var(kind, lo, lo + 1.0 + below(5) as f64).unwrap());
            }
            let mut sum = |scale: f64| {
                let terms = vars.iter().map(|&v| scale * (below(19) as f64 - 9.0) * v);
                terms.sum::<Expr>()
            };
            let rows: Vec<Expr> = (0..3).map(|_| sum(0.5)).collect();
            let cost = sum(1.0) + 4.5;
            for row in rows {
                let lo = below(20) as f64 - 14.0;
                let width = [0.0, 3.0, f64::INFINITY][below(3) as usize];
                m.add_constraint(lo, row, lo + width).unwrap();
            }
            let sense = [ObjectiveSense::Minimize, ObjectiveSense::Maximize][case % 2];
            m.set_objective(sense, cost).unwrap();
            let (model, _) = crate::kept::Kept::of(&m, None).split();
            let opts = SolveOptions {
                threads: 1 + case % 3,
                ..SolveOptions::default()
            };
            let a = solve_linear(&model, &opts).expect("linear").unwrap();
            let b = solve_spatial(&model, &opts).unwrap();
            assert_eq!(a.status, b.status, "case {case}: {a:?} {b:?}");
            match a.status {
                SolveStatus::Optimal => {
                    let (v, w) = (a.objective.unwrap(), b.objective.unwrap());
                    assert!(
                        (v - w).abs() <= 2e-4 * v.abs().max(1.0),
                        "case {case}: {v} {w}"
                    );
                    optimal += 1;
                }
                SolveStatus::Infeasible => infeasible += 1,
                other => panic!("case {case}: {other:?}"),
            }
        }
        assert!(optimal >= 60 && infeasible >= 20, "{optimal} {infeasible}");
    }

    /// A log only listens: same nodes, same answer, and what it is told is true.
    #[test]
    fn a_log_does_not_change_the_search() {
        use discopt_core::bnb::spatial_solve::Log;
        use std::sync::{Arc, Mutex};
        let mut m = Model::new();
        let x: Vec<_> = (0..30)
            .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
            .collect();
        let weight = |i: usize, k: usize| ((i * 37 + k * 53) % 41 + 10) as f64;
        for k in 0..5 {
            let row: Expr = x.iter().enumerate().map(|(i, &v)| weight(i, k) * v).sum();
            m.add_constraint(f64::NEG_INFINITY, row, 300.0).unwrap();
        }
        let gain: Expr = (0..30).map(|i| (weight(i, 9) + 3.0) * x[i]).sum();
        m.set_objective(ObjectiveSense::Maximize, gain + 7.0)
            .unwrap();
        let (model, _) = crate::kept::Kept::of(&m, None).split();
        for threads in [1, 3] {
            let plain = SolveOptions {
                threads,
                rel_gap: 0.0,
                ..SolveOptions::default()
            };
            let lines = Arc::new(Mutex::new(Vec::new()));
            let kept = Arc::clone(&lines);
            let told = SolveOptions {
                log: Some(Log::new(move |l: &str| {
                    kept.lock().unwrap().push(l.to_string())
                })),
                ..plain.clone()
            };
            let a = solve_linear(&model, &plain).unwrap().unwrap();
            let b = solve_linear(&model, &told).unwrap().unwrap();
            assert_eq!(a.status, SolveStatus::Optimal);
            assert_eq!((a.nodes, &a.x, a.bound), (b.nodes, &b.x, b.bound));
            assert!(a.nodes > 1, "{a:?}");
            let lines = lines.lock().unwrap();
            assert!(!lines.is_empty());
            let best = a.objective.unwrap();
            for line in lines.iter() {
                let words: Vec<&str> = line.split_whitespace().collect();
                let bound: f64 = words[5].parse().unwrap();
                assert!(bound >= best - 1e-6, "{line} against {best}");
                assert!(words[7] == "-" || words[7].parse::<f64>().unwrap() <= best + 1e-6);
            }
        }
    }

    /// A ray has to be one exactly. The doubles nearest to 0.1 and 0.3 are not in the ratio
    /// 1 to 3: `0.1 x = 0.3 y` has a ray, for `x` is continuous, but none with `x = 3 y`.
    #[test]
    fn a_ray_is_checked_exactly() {
        for (a, b, thrice, proved) in [
            (1.0, 3.0, false, true),
            (1.0, 3.0, true, true),
            (0.5, 1.75, false, true),
            (0.1, 0.3, false, true),
            (0.1, 0.3, true, false),
        ] {
            let mut m = Model::new();
            let x = m.add_var(VarType::Continuous, 0.0, f64::INFINITY).unwrap();
            let y = m.add_var(VarType::Integer, 0.0, f64::INFINITY).unwrap();
            m.add_constraint(0.0, a * x - b * y, 0.0).unwrap();
            if thrice {
                m.add_constraint(0.0, x - 3.0 * y, 0.0).unwrap();
            }
            m.set_objective(ObjectiveSense::Maximize, x + y).unwrap();
            let (model, _) = crate::kept::Kept::of(&m, None).split();
            let s = solve_linear(&model, &SolveOptions::default())
                .unwrap()
                .unwrap();
            let want = if proved {
                SolveStatus::Unbounded
            } else {
                SolveStatus::Unresolved
            };
            assert_eq!(s.status, want, "{a} {b} {thrice} {s:?}");
            assert!(s.bound.is_none());
        }
    }
}
