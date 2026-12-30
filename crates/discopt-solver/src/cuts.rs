//! Rows that a caller writes at the nodes of a solve (#2610): the `cut_callback` of Python.
//!
//! The caller is asked at each node whose relaxation has a point, and again after a round of
//! rows moved that point. What he writes is his word: it has to hold at every solution of the
//! model, and the bound of the solve is one only if it does. So it goes into the relaxation of
//! that node, stays with those below it, and is kept to be written wherever else the search,
//! or another search of the same solve, stands at a point that breaks it.
//!
//! His word is checked against the points that are known to be solutions, in both directions:
//! each row against the points so far, and each new point against the rows so far. A row that
//! leaves one out ends the solve ([`CutReport::excluded`]). No number of points proves a row,
//! which is why the report says how many there were.
//!
//! See [`discopt_core::caller_cuts`] for the searches.

use crate::cut_proofs;
use crate::nodes::{watch, Now, Watching};
use crate::separate::CUT_TOL;
use crate::{BuildRefusal, Row, Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::in_tree_presolve::one_per_scalar;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck, Settled};
use discopt_core::bnb::spatial_kernel::FixedRow;
use discopt_core::bnb::spatial_solve::{node_work, work_time};
use discopt_core::caller_cuts::{self, Cutter, Cutting, Place};
use discopt_core::clock::{self, Instant, Stoppable};
use discopt_core::debug;
use discopt_core::expr::ModelRepr;
use discopt_core::work::lu_tally;
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// The rows that are kept, those that were broken last, and the points they are checked
/// against, the last ones.
const KEPT_ROWS: usize = 5000;
const KEPT_POINTS: usize = 64;
/// Most rows that a node gets in a round, the ones that are broken most.
const ROWS_PER_ROUND: usize = 200;
/// A point passes the check with a small excess, and a row that every solution keeps can miss
/// it by much more than that: with `x^2 <= 0` within 1e-6, `x <= 0` is 1e-3 away. So a row
/// leaves a point out only if it misses it by more than this many times its excess.
const MAGNIFIED: f64 = 1e4;
/// The time for the look at the rows after a solve, as a part of what the solve took, and the
/// least there is. With `deterministic` both are counted in work ([`Spent`]).
const LOOK_SHARE: f64 = 0.25;
const LEAST_LOOK: Duration = Duration::from_millis(500);
/// Nodes that a solve of the look may take however little work is left.
const LEAST_NODES: usize = 100;

/// Where a solve asks for rows, in the variables and the units of the model as given.
#[derive(Clone, Debug, PartialEq)]
pub struct CutNode {
    /// The number of the node. It is asked at again while rows move its point.
    pub node: usize,
    /// The optimal point of the node's relaxation, one value per scalar variable.
    pub x: Vec<f64>,
    /// Lower bounds of the node's box, `-inf` for none.
    pub lower: Vec<f64>,
    /// Upper bounds, `inf` for none.
    pub upper: Vec<f64>,
    /// What the relaxation says of the best value on that box, if anything.
    pub node_bound: Option<f64>,
    /// Nodes that are done with so far, of all the searches of the solve.
    pub nodes: usize,
    /// The best bound proved so far.
    pub bound: Option<f64>,
    /// The value of the best point so far.
    pub best: Option<f64>,
}

/// A row that a caller wrote and a solution of the model that it leaves out.
#[derive(Clone, Debug, PartialEq)]
pub struct Excluded {
    /// The row.
    pub row: Row,
    /// The solution, one value per scalar variable.
    pub x: Vec<f64>,
    /// By how much it breaks the row, relative to the size of the row's terms there.
    pub by: f64,
}

/// What became of the rows that a caller wrote.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CutReport {
    /// How often he was asked.
    pub asked: usize,
    /// Rows that he wrote, each counted once.
    pub rows: usize,
    /// Comparisons of a row with a solution of the model.
    pub checks: usize,
    /// Rows that were never compared with one.
    pub unchecked: usize,
    /// Rows that a search was given and that the answer does not rest on: it was proved without
    /// them that no better solution breaks one ([`CutsAtNodes::solve`]).
    pub proved: usize,
    /// The others that a search was given. The bound, or that there is no solution, is worth as
    /// much as they are.
    pub unproved: usize,
    /// The row that ended the solve. The answer is worth nothing then.
    pub excluded: Option<Excluded>,
}

/// Writes rows for a node; none if he has none.
pub type OnCut = Box<dyn FnMut(&CutNode) -> Vec<Row> + Send>;

/// Ends what [`cut_at_nodes`] began.
#[must_use = "the caller is asked only while this lives"]
pub struct CutsAtNodes<'m> {
    shared: Arc<Shared>,
    /// [`LEAST_LOOK`]. A test of what is proved gives more, for a slow machine.
    pub(crate) least: Duration,
    /// Of the model's expressions, for [`Spent`].
    size: usize,
    _cutting: Cutting,
    _current: Current,
    _watching: Watching<'m>,
    _stoppable: Stoppable,
}

/// The time since this began: with `deterministic`, the time that the work done on this thread
/// mostly takes, so that what is decided by it does not depend on the machine.
pub(crate) struct Spent {
    began: Instant,
    tally: u64,
    /// Nodes since then, and the work of one apart from its factorizations.
    nodes: Cell<u64>,
    node: u64,
}

impl Spent {
    /// `size` is that of the model's expressions.
    fn on(size: usize) -> Self {
        Spent {
            began: Instant::now(),
            tally: lu_tally(),
            nodes: Cell::new(0),
            node: node_work(size as u64),
        }
    }

    /// A solve took so many nodes; one that needed none counts as one.
    pub(crate) fn count(&self, nodes: usize) {
        self.nodes.set(self.nodes.get() + nodes.max(1) as u64);
    }

    pub(crate) fn time(&self) -> Duration {
        match clock::is_deterministic() {
            true => work_time(lu_tally().wrapping_sub(self.tally) + self.nodes.get() * self.node),
            false => self.began.elapsed(),
        }
    }
}

/// The time and the nodes for a solve that may take `time`, where a node mostly takes `node`:
/// with `deterministic` the nodes end it, and otherwise the time.
fn share(time: Duration, node: Duration) -> (Duration, usize) {
    let nodes = match clock::is_deterministic() {
        true => (time.as_secs_f64() / node.as_secs_f64().max(1e-9)) as usize,
        false => usize::MAX,
    };
    (clock::budget(time), nodes.max(LEAST_NODES))
}

/// How long the look at the rows may take.
pub(crate) struct Look {
    /// The end by the clock.
    deadline: Instant,
    most: Duration,
    /// What a node of the solve before took.
    node: Duration,
    pub(crate) spent: Spent,
}

impl Look {
    pub(crate) fn is_over(&self) -> bool {
        clock::past(self.deadline) || self.left().is_zero()
    }

    pub(crate) fn deadline(&self) -> Instant {
        self.deadline
    }

    fn left(&self) -> Duration {
        self.most.saturating_sub(self.spent.time())
    }

    /// The time and the nodes for a solve that may take `part` of what is left.
    pub(crate) fn share(&self, part: f64) -> (Duration, usize) {
        let (time, nodes) = share(self.left().mul_f64(part), self.node);
        let left = self.deadline.saturating_duration_since(Instant::now());
        (time.min(left).max(Duration::from_millis(5)), nodes)
    }
}

impl CutsAtNodes<'_> {
    /// `by`, a solve of the model with these options, and a look at what its answer owes to the
    /// rows. For each row that a search was given it is asked whether a better solution than the
    /// answer breaks it, by `other`, which solves another model for its solutions. A solution ends
    /// the solve like one that a search finds, and none proves that the answer holds without the row
    /// ([`CutReport::proved`]). This takes at most a quarter of the time of `by`, or half a second
    /// if that is more, and nothing past the time limit. With `deterministic` it is a quarter of the
    /// work that `by` did, or what is mostly done in half a second: the same rows are proved on
    /// every machine.
    ///
    /// If `by` says that there is no solution, it is asked once more without the rows before: a
    /// row with the wrong sign leaves nothing over. If it proves the same then or finds a point,
    /// that answer counts.
    ///
    /// The point of an answer is compared with the rows like one that a search tells of. It can
    /// come from beside the search, which with a wrong row may have found the model empty.
    pub fn solve<T>(
        &self,
        opts: &SolveOptions,
        solution: impl Fn(&T) -> &Solution,
        by: impl Fn(&SolveOptions) -> Result<Option<T>, BuildRefusal>,
        other: impl Fn(&ModelRepr, &SolveOptions) -> Option<Solution>,
    ) -> Result<Option<T>, BuildRefusal> {
        let _determined = clock::determine(opts.deterministic, opts.time_limit);
        let (began, spent) = (Instant::now(), Spent::on(self.size));
        let Some(first) = by(opts)? else {
            return Ok(None);
        };
        let compare = |t: &T| solution(t).x.iter().for_each(|x| self.shared.accept(x));
        compare(&first);
        spent.count(solution(&first).nodes);
        let took = spent.time();
        let node = took / u32::try_from(solution(&first).nodes.max(1)).unwrap_or(u32::MAX);
        let left =
            || (opts.time_limit).map_or(Duration::MAX, |t| t.saturating_sub(began.elapsed()));
        let report = self.report();
        if report.unproved == 0 || report.excluded.is_some() {
            return Ok(Some(first));
        }
        let _nobody = caller_cuts::cut_by(None);
        let empty = |t: &T| solution(t).status == SolveStatus::Infeasible;
        if empty(&first) {
            let (time_limit, max_nodes) = share(2 * took.max(self.least), node);
            let again = SolveOptions {
                time_limit: Some(left().min(time_limit)),
                max_nodes: max_nodes.min(opts.max_nodes),
                ..opts.clone()
            };
            if let Some(second) = by(&again)? {
                compare(&second);
                if empty(&second) || solution(&second).x.is_some() {
                    self.shared.all_proved();
                    return Ok(Some(second));
                }
            }
        }
        let _current = Current(CURRENT.replace(None));
        let _unheard = debug::listen_to_none();
        let most = took.mul_f64(LOOK_SHARE).max(self.least);
        let look = Look {
            deadline: Instant::now() + left().min(clock::budget(most)),
            most,
            node,
            spent: Spent::on(self.size),
        };
        cut_proofs::prove(&self.shared, solution(&first), opts, &look, other);
        if let Some(log) = &opts.log {
            let CutReport {
                proved, unproved, ..
            } = self.report();
            let all = proved + unproved;
            log.line(&format!(
                "rows of the caller: the answer holds without {proved} of {all}"
            ));
        }
        Ok(Some(first))
    }

    /// What became of the rows so far.
    pub fn report(&self) -> CutReport {
        let state = self.shared.lock();
        let count = |of: fn(&Kept) -> bool| state.rows.iter().filter(|r| of(r)).count();
        CutReport {
            unchecked: state.gone_unchecked + count(|r| r.checks == 0),
            proved: count(|r| r.given && r.proved),
            unproved: state.gone_given + count(|r| r.given && !r.proved),
            ..state.report.clone()
        }
    }
}

/// Ask `f` for rows at the nodes of the solves of `model` with `opts` that start on this thread
/// from now on, while the answer lives.
///
/// Every solution of the model has to keep a row: then nothing is lost, and what is proved
/// holds. The coefficients are of the scalar variables of `model`, in their order. Solve with
/// [`CutsAtNodes::solve`], and look at [`CutsAtNodes::report`] before the answer. A search that
/// asks is the one that can: of a linear model or a convex one it is not the fastest there is
/// without a caller. The solve of a linear program or of a convex model without integers has no
/// nodes, and one that runs in logarithms ([`crate::Extra::log_space`]) does not ask.
pub fn cut_at_nodes<'m>(
    model: &'m ModelRepr,
    opts: &SolveOptions,
    f: impl FnMut(&CutNode) -> Vec<Row> + Send + 'static,
) -> CutsAtNodes<'m> {
    let own = one_per_scalar(model).and_then(Result::ok);
    let own = own.unwrap_or_else(|| model.clone());
    let ends = own.variables.iter().map(|v| (v.lb[0], v.ub[0]));
    let state = State {
        ends: ends.collect(),
        model: own,
        switched: opts.switched,
        rows: Vec::new(),
        known: HashSet::new(),
        points: Vec::new(),
        judged: false,
        begun: 0,
        most: 0,
        nodes: 0,
        bound: None,
        best: None,
        report: CutReport::default(),
        gone_unchecked: 0,
        gone_given: 0,
    };
    let shared = Arc::new(Shared {
        caller: Mutex::new(Box::new(f)),
        state: Mutex::new(state),
    });
    let hears = Arc::clone(&shared);
    let watching = watch(model, opts, move |now| {
        let state = &mut *hears.lock();
        match now {
            Now::Node(done) => {
                (state.nodes, state.bound) = (done.nodes, done.bound);
                if !state.judged {
                    state.best = done.best;
                }
            }
            Now::Point(p, nodes, bound) => {
                (state.nodes, state.bound) = (*nodes, *bound);
                if !state.judged {
                    state.solution(p);
                }
            }
        }
        true
    });
    CutsAtNodes {
        least: LEAST_LOOK,
        size: model.arena.len(),
        _cutting: caller_cuts::cut_by(Some(Arc::clone(&shared) as _)),
        _current: Current(CURRENT.replace(Some(Arc::clone(&shared)))),
        _watching: watching,
        _stoppable: clock::stoppable(),
        shared,
    }
}

thread_local! {
    static CURRENT: RefCell<Option<Arc<Shared>>> = const { RefCell::new(None) };
}

/// Brings back who was asked before.
struct Current(Option<Arc<Shared>>);

impl Drop for Current {
    fn drop(&mut self) {
        CURRENT.set(self.0.take());
    }
}

/// Who is asked for rows on this thread, by a solve whose points someone else judges: from now
/// on a point of the model is a solution only if [`Shared::accept`] says so.
pub(crate) fn judged() -> Option<Arc<Shared>> {
    let shared = CURRENT.with_borrow(Clone::clone)?;
    {
        let state = &mut *shared.lock();
        (state.judged, state.best) = (true, None);
        state.points.clear();
    }
    Some(shared)
}

/// Whether a search on this thread was given rows of a caller that nobody has proved. What it
/// says of the model is then worth as much as they are.
pub(crate) fn rest_on_rows() -> bool {
    let shared = CURRENT.with_borrow(Clone::clone);
    shared.is_some_and(|s| s.has_forgotten() || !s.to_prove().is_empty())
}

pub(crate) struct Shared {
    /// Never asked while `state` is locked: he may solve a model of his own on this thread.
    caller: Mutex<OnCut>,
    state: Mutex<State>,
}

struct State {
    /// The model as given, with a variable for each scalar, and its box.
    model: ModelRepr,
    ends: Vec<(f64, f64)>,
    switched: bool,
    rows: Vec<Kept>,
    known: HashSet<Vec<u64>>,
    /// Solutions of the model.
    points: Vec<Seen>,
    judged: bool,
    /// The number of the first node of the search in hand, and the greatest of any so far.
    begun: usize,
    most: usize,
    nodes: usize,
    bound: Option<f64>,
    best: Option<f64>,
    report: CutReport,
    /// Rows that are not kept any more and were never checked.
    gone_unchecked: usize,
    /// Rows that are not kept any more and that a search was given.
    gone_given: usize,
}

/// A solution of the model.
struct Seen {
    point: CheckedPoint,
    /// What it stands for, once somebody asked.
    settled: OnceCell<Option<Settled>>,
}

impl Seen {
    fn new(p: &CheckedPoint) -> Self {
        let (point, settled) = (p.clone(), OnceCell::new());
        Seen { point, settled }
    }

    /// By how much `row` leaves it out, and a point that shows it. It may miss the rows of
    /// `model` by a tolerance, and with that miss a row that every solution keeps by much more
    /// where the solutions have no width: `(x - y)^2 <= 0` passes at `x - y = 1e-4`, and `x <= y`
    /// holds. So what counts is the solution that is next to it.
    fn is_left_out(&self, row: &Kept, m: &ModelRepr, switched: bool) -> Option<(f64, Vec<f64>)> {
        let by = row.leaves_out(&self.point, 0.0)?;
        if self.point.excess <= 0.0 {
            return Some((by, self.point.x.clone()));
        }
        let settled = self.settled.get_or_init(|| {
            let check = PointCheck::new(m).ok()?;
            check.switched(switched).settled(&self.point)
        });
        match settled {
            Some(s) => Some((row.leaves_out(&s.point, s.off)?, s.point.x.clone())),
            None => Some((by, self.point.x.clone())),
        }
    }
}

/// `terms x <= rhs`, one side of a row.
#[derive(Clone)]
pub(crate) struct Kept {
    pub(crate) terms: Vec<(usize, f64)>,
    pub(crate) rhs: f64,
    /// The row as it was written.
    row: Row,
    checks: usize,
    /// The round in which a point broke it last.
    used: usize,
    /// Whether a search was given it, and whether its answer holds without it.
    given: bool,
    proved: bool,
}

impl Kept {
    /// By how much `x` breaks it, relative to the size of its terms there, and that size.
    fn over(&self, x: &[f64]) -> (f64, f64) {
        let (mut sum, mut size) = (0.0, self.rhs.abs());
        let mut terms = 0.0;
        for &(j, a) in &self.terms {
            sum += a * x[j];
            terms += (a * x[j]).abs();
            size = size.max(a.abs());
        }
        let size = Some(size.max(terms)).filter(|v| *v != 0.0).unwrap_or(1.0);
        ((sum - self.rhs) / size, size)
    }

    /// By how much it leaves out `p`, a solution of the model but for `off` in each column.
    fn leaves_out(&self, p: &CheckedPoint, off: f64) -> Option<f64> {
        let (by, size) = self.over(&p.x);
        let largest = self.terms.iter().fold(0.0f64, |m, t| m.max(t.1.abs()));
        let sum: f64 = self.terms.iter().map(|t| t.1.abs()).sum();
        let blurred = (MAGNIFIED * p.excess * largest).max(off * sum) / size;
        // Not a number is no row that holds.
        (by.is_nan() || by > CUT_TOL.max(blurred)).then_some(by)
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What the caller writes for `at`. A solve that he starts on this thread is his own: it asks
    /// nobody here and is not told of.
    fn ask(&self, at: &CutNode) -> Vec<Row> {
        let _nobody = caller_cuts::cut_by(None);
        let _current = Current(CURRENT.replace(None));
        let _unheard = debug::listen_to_none();
        let mut caller = self.caller.lock().unwrap_or_else(PoisonError::into_inner);
        (*caller)(at)
    }

    /// Whether a row left out a solution: nothing that is found from now on counts.
    pub(crate) fn is_over(&self) -> bool {
        self.lock().report.excluded.is_some()
    }

    /// The model as given, with a variable for each scalar.
    pub(crate) fn model(&self) -> ModelRepr {
        self.lock().model.clone()
    }

    /// The rows that a search was given and nobody has proved, by their numbers.
    pub(crate) fn to_prove(&self) -> Vec<(usize, Kept)> {
        let state = self.lock();
        let rows = state.rows.iter().cloned().enumerate();
        rows.filter(|(_, r)| r.given && !r.proved).collect()
    }

    /// Whether a search was given rows that are not kept any more.
    pub(crate) fn has_forgotten(&self) -> bool {
        self.lock().gone_given > 0
    }

    /// The answer holds without any row, also those that are not kept any more.
    pub(crate) fn all_proved(&self) {
        let state = &mut *self.lock();
        state.rows.iter_mut().for_each(|r| r.proved = true);
        state.gone_given = 0;
    }

    /// The answer holds without row `k`.
    pub(crate) fn is_proved(&self, k: usize) {
        self.lock().rows[k].proved = true;
    }

    /// Whether row `k` leaves out `p`, a solution. That ends the solve.
    pub(crate) fn is_wrong(&self, k: usize, p: &CheckedPoint) -> bool {
        let state = &mut *self.lock();
        state.compare(k, &Seen::new(p));
        state.report.excluded.is_some()
    }

    /// `x`, a point of the model, is a solution of the problem.
    pub(crate) fn accept(&self, x: &[f64]) {
        let state = &mut *self.lock();
        let check = PointCheck::new(&state.model).ok();
        let point = check.and_then(|c| c.switched(state.switched).check(x).ok());
        if let Some(p) = point {
            state.solution(&p);
        }
    }
}

impl State {
    /// Take in a solution, which every row so far has to keep.
    fn solution(&mut self, p: &CheckedPoint) {
        self.best = Some(p.objective);
        let p = Seen::new(p);
        for k in 0..self.rows.len() {
            self.compare(k, &p);
        }
        if self.points.len() == KEPT_POINTS {
            self.points.remove(0);
        }
        self.points.push(p);
    }

    /// Row `k` with the solution `p`. One that is left out ends the solve.
    fn compare(&mut self, k: usize, p: &Seen) {
        self.report.checks += 1;
        self.rows[k].checks += 1;
        let out = p.is_left_out(&self.rows[k], &self.model, self.switched);
        if let (Some((by, x)), None) = (out, &self.report.excluded) {
            let row = self.rows[k].row.clone();
            self.report.excluded = Some(Excluded { row, x, by });
            clock::stop();
        }
    }

    /// Keep the sides of `row` that are new and check them.
    fn write(&mut self, row: Row) {
        let mut terms = row.terms.clone();
        terms.sort_unstable_by_key(|t| t.0);
        terms.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                a.1 += b.1;
            }
            same
        });
        terms.retain(|t| t.1 != 0.0);
        let mut is_new = false;
        for (sign, side) in [(-1.0, row.lower), (1.0, row.upper)] {
            if side.is_infinite() {
                continue;
            }
            let terms: Vec<(usize, f64)> = terms.iter().map(|&(j, a)| (j, sign * a)).collect();
            let rhs = sign * side + 0.0;
            let bits = terms.iter().flat_map(|&(j, a)| [j as u64, a.to_bits()]);
            if !self.known.insert(bits.chain([rhs.to_bits()]).collect()) {
                continue;
            }
            is_new = true;
            self.rows.push(Kept {
                terms,
                rhs,
                row: row.clone(),
                checks: 0,
                used: self.report.asked,
                given: false,
                proved: false,
            });
            let k = self.rows.len() - 1;
            let points = std::mem::take(&mut self.points);
            points.iter().for_each(|p| self.compare(k, p));
            self.points = points;
        }
        self.report.rows += usize::from(is_new);
    }

    /// Leave out the rows that no point broke for the longest time.
    fn forget(&mut self) {
        if self.rows.len() <= 2 * KEPT_ROWS {
            return;
        }
        self.rows.sort_by_key(|r| std::cmp::Reverse(r.used));
        for r in self.rows.drain(KEPT_ROWS..) {
            self.gone_unchecked += usize::from(r.checks == 0);
            self.gone_given += usize::from(r.given);
        }
        // One of them may be written again.
        self.known.clear();
        for r in &self.rows {
            let bits = r.terms.iter().flat_map(|&(j, a)| [j as u64, a.to_bits()]);
            self.known.insert(bits.chain([r.rhs.to_bits()]).collect());
        }
    }
}

impl Cutter for Shared {
    fn begins(&self) {
        let state = &mut *self.lock();
        state.begun = state.most;
    }

    fn rows(&self, place: &Place) -> Vec<FixedRow> {
        let mut guard = self.lock();
        let state = &mut *guard;
        if state.report.excluded.is_some() || clock::raised() {
            return Vec::new();
        }
        let node = state.begun + place.node;
        state.most = state.most.max(node + 1);
        // A form may leave a bound open that the model has, and a point a rounding past it.
        let ends = || state.ends.iter();
        let lower = place.lower.iter().zip(ends()).map(|(v, e)| v.max(e.0));
        let upper = place.upper.iter().zip(ends()).map(|(v, e)| v.min(e.1));
        let open = |v: f64| {
            if v.abs() >= 1e20 {
                v.signum() * f64::INFINITY
            } else {
                v
            }
        };
        let lower: Vec<f64> = lower.map(open).collect();
        let upper: Vec<f64> = upper.map(open).collect();
        let x = place.x.iter().zip(lower.iter().zip(&upper));
        let x: Vec<f64> = x.map(|(v, (l, u))| v.min(*u).max(*l)).collect();
        let at = CutNode {
            node,
            x,
            lower,
            upper,
            node_bound: place.bound,
            nodes: state.nodes,
            bound: state.bound,
            best: state.best,
        };
        state.report.asked += 1;
        drop(guard);
        let written = self.ask(&at);
        let mut guard = self.lock();
        let state = &mut *guard;
        for row in written {
            state.write(row);
        }
        if state.report.excluded.is_some() {
            return Vec::new();
        }
        let now = state.report.asked;
        let mut broken: Vec<(f64, usize, FixedRow)> = Vec::new();
        for (k, row) in state.rows.iter_mut().enumerate() {
            let (by, _) = row.over(&at.x);
            if by > CUT_TOL {
                row.used = now;
                let (cols, coeffs) = row.terms.iter().copied().unzip();
                let rhs = row.rhs;
                broken.push((by, k, FixedRow { cols, coeffs, rhs }));
            }
        }
        broken.sort_by(|a, b| b.0.total_cmp(&a.0));
        broken.truncate(ROWS_PER_ROUND);
        broken.iter().for_each(|b| state.rows[b.1].given = true);
        state.forget();
        broken.into_iter().map(|(_, _, row)| row).collect()
    }
}
