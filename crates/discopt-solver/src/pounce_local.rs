//! POUNCE as the search's local solver.
//!
//! The model's expressions are translated once into `pounce-nl`'s, which gives exact
//! gradients and Hessians; each solve is then the same problem with another box and
//! another start. Nothing here is trusted: the search checks every returned point on
//! the model itself.
//!
//! An `abs`, `max` or `min` whose own side a solution rests on is a column with linear rows
//! here ([`crate::kinks`]): Newton's method does not converge at a kink.

use crate::forms::by_range;
use crate::kinks::{is_abs, lifted, pulls, Kink};
use crate::lifted::{complete, Extra, Foreign, Lifted, Use};
use crate::linear::{balance, Held};
use discopt_core::bnb::complement::{self, Pair};
use discopt_core::bnb::elementary::Elementary;
use discopt_core::bnb::point_check::takes_several;
use discopt_core::bnb::spatial_build::Func;
use discopt_core::bnb::spatial_solve::{Effort, LocalSolver, Paused};
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{
    BinOp, ConstraintSense, ExprId, ExprNode, MathFunc, ModelRepr, ObjectiveSense, UnOp, VarInfo,
    VarType,
};
use discopt_core::parallel;
use pounce_nl::nl_reader::{
    BinOp as PBin, CmpOp, Expr, NlProblem, NlProblemParts, NlTnlp, NlVariation, UnaryOp as PUn,
};
use pounce_rs::pounce_algorithm::application::{
    default_backend_factory, feral_config_from_options, Ma57Config,
};
use pounce_rs::pounce_nlp::tnlp::{IndexStyle, SparsityRequest};
use pounce_rs::pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_rs::pounce_restoration::resto_inner_solver::{
    make_default_restoration_factory_provider, InnerBackendFactoryFactory,
};
use pounce_rs::{ApplicationReturnStatus, IpoptApplication, SolveStatistics, TNLP};
use pounce_solve_report::{
    status_to_solve_result_num, InputDescriptor, ReportBuilder, ReportDetail,
};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

/// POUNCE reads a bound of this size as absent.
const OPEN: f64 = 1e20;
/// Half the width an equality gets when POUNCE will not take it as one; half the
/// smallest violation the point check allows.
const EQUALITY_WIDTH: f64 = 5e-7;

/// The barrier parameter for a start that is nearly feasible (`_NATIVE_HOOK_NEAR_MU`,
/// #2894). From the default, 0.1, the method first walks to the centre of the feasible set:
/// on `kall_diffcircles_6` none of 46 such starts reached the optimum beside them, and 45 do
/// from here.
const NEAR_MU: f64 = 1e-4;

/// The complementarity, before scaling, that a solve ends at where each complementarity row of
/// the model has a column at 0: its point is an answer, others are starts for the next. POUNCE scales its error by the multipliers. Those of a row without an interior grow without
/// end, as of `f >= 0` beside `f = 0`, the side of a row: there it reported success with 1e-4,
/// its default, and an objective of 17.0003 for 17 (`bard1`).
const PAIR_COMPL_TOL: f64 = 1e-6;

/// A model prepared for POUNCE.
pub struct PounceLocal {
    nlp: NlTnlp,
    /// Uses of the caller's own operators. Their columns and rows follow the model's, as do
    /// those of the kinks.
    uses: Vec<Use>,
    /// All that has columns of its own, in the order their arguments need.
    extra: Vec<Extra>,
    /// The columns and rows of the model.
    n_vars: usize,
    n_rows: usize,
    options: Vec<(String, String)>,
    /// Whether the start of the run is nearly feasible.
    near_start: Cell<bool>,
    /// What the next run adds to the upper sides of the rows `products`.
    room: f64,
    /// The complementarity rows, which are products here.
    products: Vec<Pair>,
    /// The bounds of the added columns, where they have any.
    added: Option<(Vec<f64>, Vec<f64>)>,
    iterations: Cell<usize>,
    /// The multipliers of the last run that converged: rows, lower and upper bounds.
    last: RefCell<Option<Last>>,
    /// Where the last run stood if its effort ended it, with the added columns and rows.
    paused: RefCell<Option<Paused>>,
    /// The problem of the last [`LocalSolver::nearest`], and its variables.
    near: Option<(Vec<usize>, Box<PounceLocal>)>,
    /// Multipliers to start the runs from, and whether to keep [`Self::record`].
    warm: Option<Duals>,
    keep: bool,
    record: RefCell<Option<LocalRun>>,
}

/// Multipliers of a local solve, for the objective as it is minimised: `rows` for
/// `f + rows * body`, positive where the upper side of a constraint holds, and those of the
/// bounds of the variables, not negative.
#[derive(Debug, Clone, Default)]
pub struct Duals {
    /// One per constraint.
    pub rows: Vec<f64>,
    /// One per variable, for its lower bound.
    pub lower: Vec<f64>,
    /// The same for its upper bound.
    pub upper: Vec<f64>,
    /// POUNCE's barrier parameter at the end.
    pub barrier: Option<f64>,
}

/// One run of POUNCE that converged.
#[derive(Debug, Clone)]
pub struct LocalRun {
    /// Its multipliers and barrier parameter.
    pub duals: Duals,
    /// Its statistics: the residuals at the end, the counts, the times.
    pub stats: SolveStatistics,
    /// POUNCE's own `pounce.solve-report/v1` document of it, as JSON, with every iteration.
    /// Its objective is the one minimised.
    pub report: String,
}

/// The options with which POUNCE begins at a point with multipliers and stays near it, as its
/// own front ends set them: the barrier parameter is a floor that the residuals there raise.
fn warm_options(barrier: Option<f64>) -> Vec<(&'static str, String)> {
    let push = "1e-9".to_string();
    let mu = (barrier.filter(|m| *m > 0.0)).map_or(1e-6, |m| m.clamp(1e-9, 1e-1));
    vec![
        ("warm_start_init_point", "yes".into()),
        ("mu_init", format!("{mu:e}")),
        ("warm_start_bound_push", push.clone()),
        ("warm_start_bound_frac", push.clone()),
        ("warm_start_slack_bound_push", push.clone()),
        ("warm_start_slack_bound_frac", push.clone()),
        ("warm_start_mult_bound_push", push),
        ("warm_start_recentering", "residual".into()),
    ]
}

/// Why POUNCE does not take an option.
#[derive(Debug, PartialEq)]
pub(crate) enum OptionFault {
    Unknown,
    Value(String),
}

/// Whether POUNCE takes `options` together, tried on a problem of one variable: some it
/// refuses only when it starts.
pub(crate) fn check_options(options: &[(String, String)]) -> Result<(), OptionFault> {
    let app = IpoptApplication::new();
    for (name, _) in options {
        if name.contains('.') || app.registered_options().get_option(name).is_none() {
            return Err(OptionFault::Unknown);
        }
        let name = name.to_ascii_lowercase();
        // The first two groups would write to the terminal or to a file.
        let writes = ["print", "output", "file", "timing", "dump", "debug"];
        let writes = writes.iter().any(|w| name.contains(w)) || name.starts_with("derivative_test");
        if writes || name == "max_wall_time" {
            return Err(OptionFault::Value("the solver sets this itself".into()));
        }
    }
    let x = || Box::new(Expr::Var(0));
    let problem = NlProblem::from_expressions(NlProblemParts {
        minimize: true,
        objective: Expr::Binary(PBin::Mul, x(), x()),
        obj_constant: 0.0,
        constraints: vec![],
        x_l: vec![-OPEN],
        x_u: vec![OPEN],
        x0: vec![1.0],
        g_l: vec![],
        g_u: vec![],
        var_names: Vec::new(),
        con_names: Vec::new(),
    })
    .and_then(NlTnlp::try_new)
    .expect("a square is a problem");
    let trial = PounceLocal {
        nlp: problem,
        uses: vec![],
        extra: vec![],
        n_vars: 1,
        n_rows: 0,
        options: options.to_vec(),
        near_start: Cell::new(false),
        room: 0.0,
        products: vec![],
        added: None,
        iterations: Cell::new(0),
        last: RefCell::new(None),
        paused: RefCell::new(None),
        near: None,
        warm: None,
        keep: false,
        record: RefCell::new(None),
    };
    let case = NlVariation::default();
    match trial.run(&case, Duration::from_secs(1).into()) {
        Err(why) => Err(OptionFault::Value(why)),
        Ok((status, _)) if refused(status) && !clock::raised() => {
            Err(OptionFault::Value(format!("{status:?}")))
        }
        Ok(_) => Ok(()),
    }
}

/// The barrier parameter that a point and the multipliers of its bounds stand for: the mean of
/// the products of slack and multiplier, all of which a solve brings to that parameter. A run
/// that goes on with another one begins anew: a pooling model of 792 variables, stopped every 61
/// iterations, took 402 with this and had no answer after 793 with 1e-6 (#2981).
fn barrier_at(p: &NlProblem, x: &[f64], (lower, upper): (&[f64], &[f64])) -> f64 {
    let (mut sum, mut count) = (0.0, 0u32);
    for (j, x) in x.iter().enumerate() {
        let (l, u) = (p.x_l[j], p.x_u[j]);
        if l == u {
            continue; // no variable to POUNCE
        }
        for (open, slack, by) in [(l <= -OPEN, x - l, lower[j]), (u >= OPEN, u - x, upper[j])] {
            if !open {
                sum += (slack * by).max(0.0);
                count += 1;
            }
        }
    }
    sum / f64::from(count.max(1))
}

/// Whether POUNCE did not start.
fn refused(status: ApplicationReturnStatus) -> bool {
    matches!(
        status,
        ApplicationReturnStatus::InvalidOption
            | ApplicationReturnStatus::InvalidProblemDefinition
            | ApplicationReturnStatus::InternalError
    )
}

impl PounceLocal {
    /// Translate `model`. `Err` names an expression that has no translation here. A
    /// complementarity row goes in as a product ([`complement::as_products`]).
    pub fn new(model: &ModelRepr) -> Result<Self, String> {
        let pairs = complement::pairs(model);
        let products = complement::as_products(model);
        let model = products.as_ref().unwrap_or(model);
        // For multipliers and local solutions, which are of the model as it was given.
        let fitted = by_range(model).map_err(|why| why.to_string())?;
        let model = fitted.as_ref().unwrap_or(model);
        let roots: Vec<ExprId> = std::iter::once(model.objective)
            .chain(model.constraints.iter().map(|c| c.body))
            .collect();
        let mut bodies = Vec::new();
        let mut added = Added::default();
        translate(model, &roots, &mut bodies, &mut added)?;
        let constraints = bodies.split_off(1);
        let n = model.n_vars + added.columns;
        let objective = bodies.pop().expect("one body per root");
        let side = |open: f64, when: fn(ConstraintSense) -> bool| -> Vec<f64> {
            let value = |s, rhs| if when(s) { rhs } else { open };
            (model.constraints.iter())
                .map(|c| value(c.sense, c.rhs))
                .chain(added.senses.iter().map(|&s| value(s, 0.0)))
                .collect()
        };
        let problem = NlProblem::from_expressions(NlProblemParts {
            minimize: model.objective_sense == ObjectiveSense::Minimize,
            objective,
            obj_constant: 0.0,
            constraints,
            // Every solve brings its own box and start.
            x_l: vec![-OPEN; n],
            x_u: vec![OPEN; n],
            x0: vec![0.0; n],
            g_l: side(-OPEN, |s| s != ConstraintSense::Le),
            g_u: side(OPEN, |s| s != ConstraintSense::Ge),
            var_names: Vec::new(),
            con_names: Vec::new(),
        })?;
        Ok(PounceLocal {
            nlp: NlTnlp::try_new(problem)?,
            uses: (added.extra.iter())
                .filter_map(|e| match e {
                    Extra::Use(u) => Some(u.clone()),
                    Extra::Kink(_) => None,
                })
                .collect(),
            extra: added.extra,
            n_vars: model.n_vars,
            n_rows: model.constraints.len(),
            options: Vec::new(),
            near_start: Cell::new(false),
            room: 0.0,
            products: pairs,
            added: None,
            iterations: Cell::new(0),
            last: RefCell::new(None),
            paused: RefCell::new(None),
            near: None,
            warm: None,
            keep: false,
            record: RefCell::new(None),
        })
    }

    /// Give POUNCE these options, by its own names, in every solve. `Err` when it does
    /// not take them, or when one would make it write to the terminal or a file.
    pub fn with_options(mut self, options: &[(String, String)]) -> Result<Self, String> {
        if !options.is_empty() {
            check_options(options).map_err(|why| match why {
                OptionFault::Unknown => format!("POUNCE lacks one of {options:?}"),
                OptionFault::Value(why) => why,
            })?;
        }
        self.options = options.to_vec();
        Ok(self)
    }
}

impl LocalSolver for PounceLocal {
    fn solve_near(
        &mut self,
        x0: &[f64],
        lo: &[f64],
        hi: &[f64],
        effort: Effort,
    ) -> Option<Vec<f64>> {
        let begun = Instant::now();
        *self.last.borrow_mut() = None;
        self.near_start.set(true);
        let x = self.solve(x0, lo, hi, effort);
        self.near_start.set(false);
        if lo == hi || self.last.borrow().is_some() {
            return x;
        }
        // It did not converge, and then its point is about as far from the optimum as
        // [`NEAR_MU`] says, which may be inside the gap.
        let rest = Effort {
            time: effort.time.saturating_sub(begun.elapsed()),
            ..effort
        };
        self.solve(x0, lo, hi, rest).or(x)
    }

    fn solve(&mut self, x0: &[f64], lo: &[f64], hi: &[f64], effort: Effort) -> Option<Vec<f64>> {
        // POUNCE takes neither an empty box nor one without a free variable. The second
        // holds one point, which the caller judges like any other.
        *self.paused.borrow_mut() = None;
        if lo.iter().zip(hi).any(|(l, h)| l > h) {
            return None;
        }
        if lo == hi {
            *self.last.borrow_mut() = None;
            return Some(lo.to_vec());
        }
        let mut case = NlVariation {
            x0: Some(self.completed(x0)),
            x_l: Some(self.widened(lo, -OPEN)),
            x_u: Some(self.widened(hi, OPEN)),
            ..NlVariation::default()
        };
        if let (Some((below, above)), Some(l), Some(u)) =
            (&self.added, &mut case.x_l, &mut case.x_u)
        {
            l[self.n_vars..].copy_from_slice(below);
            u[self.n_vars..].copy_from_slice(above);
        }
        if self.room > 0.0 {
            let mut above = self.nlp.problem().g_u.clone();
            for p in &self.products {
                above[p.row] += self.room;
            }
            case.g_u = Some(above);
        }
        let run = |case: &NlVariation| {
            self.run(case, effort)
                .unwrap_or_else(|why| panic!("POUNCE rejected an option: {why}"))
        };
        let (mut status, mut x) = run(&case);
        if status == ApplicationReturnStatus::NotEnoughDegreesOfFreedom {
            // POUNCE does not start when equalities outnumber the free variables, as
            // redundant rows and fixed integers make them. A narrow range is not
            // counted, and any point in it is one the model accepts.
            let (mut below, mut above) = {
                let p = self.nlp.problem();
                let above = case.g_u.as_ref().unwrap_or(&p.g_u);
                (p.g_l.clone(), above.clone())
            };
            for (l, u) in below.iter_mut().zip(&mut above).filter(|(l, u)| l == u) {
                *l -= EQUALITY_WIDTH;
                *u += EQUALITY_WIDTH;
            }
            (case.g_l, case.g_u) = (Some(below), Some(above));
            (status, x) = run(&case);
        }
        assert!(
            // An `InternalError` can come from the numbers of one case, and a flag that is
            // up already keeps POUNCE from starting.
            !refused(status) || status == ApplicationReturnStatus::InternalError || clock::raised(),
            "POUNCE refused the problem it was given: {status:?}"
        );
        // Any other status is fine: the caller checks the last point itself.
        x.map(|mut x| {
            x.truncate(self.n_vars);
            x
        })
    }

    fn solve_with_room(
        &mut self,
        x0: &[f64],
        (lo, hi): (&[f64], &[f64]),
        room: f64,
        effort: Effort,
    ) -> Option<Vec<f64>> {
        self.room = room;
        let x = self.solve(x0, lo, hi, effort);
        self.room = 0.0;
        x
    }

    fn nearest(
        &mut self,
        model: &ModelRepr,
        x0: &[f64],
        (at, to): (&[usize], &[f64]),
        (lo, hi): (&[f64], &[f64]),
        effort: Effort,
    ) -> Option<Vec<f64>> {
        // `to` is fixed columns of one problem, so that it is translated once.
        if self.near.as_ref().is_none_or(|(of, _)| of != at) {
            let mut own = PounceLocal::new(&distance(model, at)).ok()?;
            own.options.clone_from(&self.options);
            self.near = Some((at.to_vec(), Box::new(own)));
        }
        let (_, near) = self.near.as_mut()?;
        let with = |v: &[f64]| [v, to].concat();
        let mut x = near.solve(&with(x0), &with(lo), &with(hi), effort)?;
        x.truncate(self.n_vars);
        self.iterations
            .set(self.iterations.get() + near.iterations.take());
        Some(x)
    }

    fn paused(&mut self) -> Option<Paused> {
        self.paused.take()
    }

    fn resume(
        &mut self,
        from: &Paused,
        lo: &[f64],
        hi: &[f64],
        effort: Effort,
    ) -> Option<Vec<f64>> {
        self.warm = Some(Duals {
            rows: from.rows.clone(),
            lower: from.lower.clone(),
            upper: from.upper.clone(),
            barrier: Some(from.barrier),
        });
        let x = self.solve(&from.x[..self.n_vars], lo, hi, effort);
        self.warm = None;
        x
    }

    fn iterations(&self) -> usize {
        self.iterations.get()
    }

    fn reduced_costs(&mut self) -> Option<Vec<f64>> {
        let last = self.last.take()?;
        let both = last.lower[..self.n_vars].iter().zip(&last.upper);
        Some(both.map(|(l, u)| l - u).collect())
    }

    fn multipliers(&mut self) -> Option<Vec<f64>> {
        self.row_multipliers()
    }

    fn curvature(&mut self) -> Option<Vec<(usize, usize, f64)>> {
        // The operators' part is not in `nlp`.
        if !self.uses.is_empty() {
            return None;
        }
        let last = self.last.borrow();
        let last = last.as_ref()?;
        let mut nlp = self.nlp.clone();
        let info = nlp.get_nlp_info()?;
        let mut all = entries(info.nnz_h_lag, info.index_style, &mut |mode| {
            nlp.eval_h(Some(&last.x), true, 1.0, Some(&last.rows), true, mode)
        })?;
        // A kink's column stands for no variable, so its curvature is that of none.
        let own = |e: &(usize, usize, f64)| e.0.max(e.1) < self.n_vars;
        all.retain(|e| own(e) || e.2 != 0.0);
        all.iter().all(own).then_some(all)
    }
}

impl PounceLocal {
    /// Whether the box of `case` has a column of each complementarity row at 0.
    fn on_sides(&self, case: &NlVariation) -> bool {
        let zero = |j: usize| case.x_u.as_ref().is_some_and(|u| u[j] <= 0.0);
        !self.products.is_empty() && self.products.iter().all(|p| zero(p.i) || zero(p.j))
    }

    /// `v` of the model's variables with `value` for each added column.
    fn widened(&self, v: &[f64], value: f64) -> Vec<f64> {
        let mut v: Vec<f64> = v.iter().map(|b| b.clamp(-OPEN, OPEN)).collect();
        v.resize(self.nlp.problem().n, value);
        v
    }

    /// `x` with the added columns at the values it gives them.
    pub(crate) fn completed(&mut self, x: &[f64]) -> Vec<f64> {
        let mut x = self.widened(x, 0.0);
        let rows = self.nlp.problem().g_l.len();
        complete(&mut self.nlp, &self.extra, &mut x, rows);
        x
    }
}

/// The constraints of `model` with the squares of the distances of its variables `at` to as
/// many new ones, which come last, as the objective.
fn distance(model: &ModelRepr, at: &[usize]) -> ModelRepr {
    let scalar = |name, index| ExprNode::Variable {
        name,
        index,
        size: 1,
        shape: Vec::new(),
    };
    let mut m = model.clone();
    let mut terms = Vec::new();
    for &j in at {
        let left = m.arena.add(scalar(m.variables[j].name.clone(), j));
        let name = format!("target_{j}");
        let right = m.arena.add(scalar(name.clone(), m.variables.len()));
        m.variables.push(VarInfo {
            name,
            var_type: VarType::Continuous,
            offset: m.n_vars,
            size: 1,
            shape: Vec::new(),
            lb: vec![f64::NEG_INFINITY],
            ub: vec![f64::INFINITY],
        });
        m.n_vars += 1;
        let op = BinOp::Sub;
        let off = m.arena.add(ExprNode::BinaryOp { op, left, right });
        let (op, two) = (BinOp::Pow, m.arena.add(ExprNode::Constant(2.0)));
        terms.push(m.arena.add(ExprNode::BinaryOp {
            op,
            left: off,
            right: two,
        }));
    }
    m.objective = m.arena.add(ExprNode::SumOver { terms });
    m.objective_sense = ObjectiveSense::Minimize;
    m
}

/// The entries of a sparse matrix that `fill` writes, by row and column from 0.
fn entries(
    nnz: i32,
    style: IndexStyle,
    fill: &mut dyn FnMut(SparsityRequest<'_>) -> bool,
) -> Option<Vec<(usize, usize, f64)>> {
    let nnz = nnz as usize;
    let (mut rows, mut cols) = (vec![0; nnz], vec![0; nnz]);
    let mut values = vec![0.0; nnz];
    let (irow, jcol) = (&mut rows[..], &mut cols[..]);
    let fine = fill(SparsityRequest::Structure { irow, jcol })
        && fill(SparsityRequest::Values {
            values: &mut values,
        });
    let first = i32::from(style == IndexStyle::Fortran);
    let at = |k: i32| (k - first) as usize;
    let all = rows.iter().zip(&cols).zip(values);
    fine.then(|| all.map(|((&r, &c), v)| (at(r), at(c), v)).collect())
}

/// The options with which POUNCE's linear solver does not hold the blocks that the columns of
/// dense rows leave for one another. They change the order of its work and no bit of its
/// factors: `python/discopt/solvers/_dense_rows.py` has the reason for each and the same
/// limits. A variable of the environment stands.
fn schedule(nlp: &mut NlTnlp) -> Vec<(&'static str, &'static str)> {
    let mut out = vec![];
    if std::env::var_os("POUNCE_FERAL_EARLY_ASSEMBLY").is_none() {
        out.push(("feral_early_assembly", "wide_parents"));
    }
    let free = std::env::var_os("POUNCE_FERAL_MIN_PAR_FLOPS").is_none();
    if free && held_blocks(nlp) > HELD_BLOCKS_MAX {
        out.push(("feral_min_par_flops", "1e19"));
    }
    if factors_alone(nlp) {
        out.push(ONE_FACTOR_THREAD);
    }
    out
}

/// The option for a pool of one thread. POUNCE has none for no pool at all: only a factory of
/// the backend can ask for that.
const ONE_FACTOR_THREAD: (&str, &str) = ("feral_num_threads", "1");

/// Whether the factorizations of `nlp` are to run on this thread
/// ([`parallel::factors_alone`]). A variable of the environment stands.
fn factors_alone(nlp: &mut NlTnlp) -> bool {
    if std::env::var_os("POUNCE_FERAL_NUM_THREADS").is_some()
        || std::env::var_os("FERAL_PARALLEL").is_some()
    {
        return false;
    }
    // The variables, then a slack and a multiplier for each constraint.
    let order = |n: i32, m: i32| n as usize + 2 * m as usize;
    let order = (nlp.get_nlp_info()).map_or(usize::MAX, |info| order(info.n, info.m));
    parallel::factors_alone(order)
}

/// Bytes of the blocks that the columns in a tenth of the rows or more leave, or 0 where they
/// cannot pass [`HELD_BLOCKS_MAX`].
fn held_blocks(nlp: &mut NlTnlp) -> f64 {
    let Some(info) = nlp.get_nlp_info() else {
        return 0.0;
    };
    let (n, m) = (info.n as f64, info.m as f64);
    if 4.0 * n * m * m <= HELD_BLOCKS_MAX {
        return 0.0;
    }
    let nnz = info.nnz_jac_g as usize;
    let (mut irow, mut jcol) = (vec![0; nnz], vec![0; nnz]);
    let ask = SparsityRequest::Structure {
        irow: &mut irow,
        jcol: &mut jcol,
    };
    if !nlp.eval_jac_g(None, false, ask) {
        return 0.0;
    }
    let mut rows = vec![0.0f64; info.n as usize + 1];
    jcol.iter().for_each(|&c| rows[c as usize] += 1.0);
    let dense = rows.iter().filter(|&&r| r >= DENSE_SHARE * m);
    dense.map(|&r| 4.0 * r * r).sum()
}

/// See [`schedule`].
const HELD_BLOCKS_MAX: f64 = (1u64 << 28) as f64;
const DENSE_SHARE: f64 = 0.1;

/// The solution of the last run that converged, and its multipliers.
struct Last {
    x: Vec<f64>,
    rows: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

/// How far a second solve may end from the point it began at, relative.
const SAME_POINT: f64 = 1e-3;
/// By how much the forces on a column may miss their balance, relative to the largest.
const FORCE_BALANCE: f64 = 1e-2;
/// Forces this many times the largest slope of the objective cancel each other, and others
/// are looked for.
const HUGE_FORCE: f64 = 1e3;
/// What a solve leaves of a force that is none.
const NO_FORCE: f64 = 1e-6;
/// How near a side or a bound a solution is that has a force from it, relative.
const HOLDS: f64 = 1e-6;
/// What those others may miss their balance by, relative to the slope of the objective.
const LEFT_OVER: f64 = 1e-3;
/// How many times larger one of slack and multiplier must be for the other to count as 0.
const FAR: f64 = 100.0;
/// A pivot this small beside the largest entry of its row at the start counts as 0.
const PIVOT: f64 = 1e-9;

/// The solution of the square system `matrix`, by rows, or `None` if it is singular.
pub(crate) fn solve_dense(matrix: &mut [f64], rhs: &mut [f64]) -> Option<Vec<f64>> {
    let n = rhs.len();
    for (row, b) in matrix.chunks_mut(n.max(1)).zip(rhs.iter_mut()) {
        let most = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if most == 0.0 || !most.is_finite() {
            return None;
        }
        row.iter_mut().for_each(|v| *v /= most);
        *b /= most;
    }
    for k in 0..n {
        let best = (k..n).max_by(|&a, &b| {
            let size = |i: usize| matrix[i * n + k].abs();
            size(a).total_cmp(&size(b))
        })?;
        if matrix[best * n + k].abs() < PIVOT {
            return None;
        }
        if best != k {
            let (above, below) = matrix.split_at_mut(best * n);
            above[k * n..(k + 1) * n].swap_with_slice(&mut below[..n]);
            rhs.swap(k, best);
        }
        let (above, below) = matrix.split_at_mut((k + 1) * n);
        let pivot = &above[k * n..];
        for (i, row) in below.chunks_mut(n).enumerate() {
            let f = row[k] / pivot[k];
            if f != 0.0 {
                for (v, p) in row[k..].iter_mut().zip(&pivot[k..n]) {
                    *v -= f * p;
                }
                rhs[k + 1 + i] -= f * rhs[k];
            }
        }
    }
    for k in (0..n).rev() {
        let row = &matrix[k * n..(k + 1) * n];
        let known: f64 = (k + 1..n).map(|j| row[j] * rhs[j]).sum();
        rhs[k] = (rhs[k] - known) / row[k];
    }
    Some(rhs.to_vec())
}

impl PounceLocal {
    /// The multiplier of each row at the solution of the last call, above 0 where the upper
    /// side holds the objective up; none if that did not converge.
    pub(crate) fn row_multipliers(&self) -> Option<Vec<f64>> {
        let last = self.last.borrow();
        last.as_ref().map(|last| last.rows[..self.n_rows].to_vec())
    }

    /// [`LocalSolver::solve`] with the multipliers of the model's rows where it converged:
    /// those of the objective as it is minimised, positive for an upper side that holds.
    pub(crate) fn solve_dual(
        &mut self,
        x0: &[f64],
        lo: &[f64],
        hi: &[f64],
        time: Duration,
    ) -> Option<(Vec<f64>, Option<Vec<f64>>)> {
        self.last = RefCell::new(None);
        let x = self.solve(x0, lo, hi, time.into())?;
        let rows = self.row_multipliers();
        Some((x, rows.filter(|r| r.iter().all(|v| v.is_finite()))))
    }

    /// [`LocalSolver::solve`] with the record of its run, from the multipliers `from` if it
    /// has them. `None` where POUNCE did not converge.
    pub(crate) fn recorded(
        &mut self,
        x0: &[f64],
        (lo, hi): (&[f64], &[f64]),
        time: Duration,
        from: Option<&Duals>,
    ) -> Option<(Vec<f64>, LocalRun)> {
        let rows = self.nlp.problem().g_l.len();
        let fits = |d: &&Duals| {
            let all = [&d.rows, &d.lower, &d.upper];
            (d.rows.len(), d.lower.len(), d.upper.len()) == (rows, self.n_vars, self.n_vars)
                && all.into_iter().flatten().all(|v| v.is_finite())
        };
        // A kink or a caller's operator has rows of its own, for which there are no multipliers.
        self.warm = (from.filter(|_| self.extra.is_empty()))
            .filter(fits)
            .cloned();
        (self.keep, self.record) = (true, RefCell::new(None));
        let x = self.solve(x0, lo, hi, time.into());
        (self.keep, self.warm) = (false, None);
        let mut run = self.record.take()?;
        run.duals.rows.truncate(self.n_rows);
        run.duals.lower.truncate(self.n_vars);
        run.duals.upper.truncate(self.n_vars);
        Some((x?, run))
    }

    /// The slopes of the constraints at `x`, by variable; `None` where one has none, and with
    /// operators of the caller's own or kinks, whose columns are not variables of the model.
    pub(crate) fn row_slopes(&mut self, x: &[f64]) -> Option<Vec<HashMap<usize, f64>>> {
        if !self.extra.is_empty() {
            return None;
        }
        let info = self.nlp.get_nlp_info()?;
        let mut out = vec![HashMap::new(); info.m as usize];
        let nlp = &mut self.nlp;
        for (r, c, v) in entries(info.nnz_jac_g, info.index_style, &mut |mode| {
            nlp.eval_jac_g(Some(x), true, mode)
        })? {
            *out[r].entry(c).or_insert(0.0) += v;
        }
        Some(out)
    }

    /// Keep the record of a run that converged.
    fn keep_record(&self, status: ApplicationReturnStatus, app: &IpoptApplication) {
        let last = self.last.borrow();
        let (true, Some(last)) = (self.keep, last.as_ref()) else {
            return;
        };
        let stats = &app.statistics();
        let count = |n: usize| i32::try_from(n).unwrap_or(i32::MAX);
        let mut to = ReportBuilder::new(ReportDetail::Full, InputDescriptor::TnlpDirect);
        to.problem.n_variables = count(last.x.len());
        to.problem.n_constraints = count(last.rows.len());
        to.problem.n_objectives = 1;
        to.solution.engine = "nlp".into();
        to.solution.status = status;
        to.solution.solve_result_num = status_to_solve_result_num(status);
        to.solution.objective = stats.final_objective;
        to.solution.x.clone_from(&last.x);
        to.solution.lambda.clone_from(&last.rows);
        to.ingest_stats(stats);
        if let Some(factors) = app.linear_solver_summary() {
            to.set_linear_solver_summary(factors);
        }
        let mut report = to.finish();
        report.fair_metadata.elapsed_seconds = stats.run_wallclock_time_secs;
        let barrier = stats.iterations.last().map(|i| i.mu);
        *self.record.borrow_mut() = Some(LocalRun {
            duals: Duals {
                rows: last.rows.clone(),
                lower: last.lower.clone(),
                upper: last.upper.clone(),
                barrier,
            },
            stats: stats.clone(),
            report: serde_json::to_string(&report).expect("a report is plain data"),
        });
    }

    /// The solution in a box from `x`, with its multipliers. POUNCE takes no box without a
    /// free variable, as the integers of a model leave it, so such a one gets a narrow range.
    fn converged(&mut self, x: &[f64], lo: &[f64], hi: &[f64], time: Duration) -> Option<Last> {
        self.last = RefCell::new(None);
        if lo == hi {
            let by = |sign: f64| {
                let width = |v: &f64| v + sign * EQUALITY_WIDTH * v.abs().max(1.0);
                lo.iter().map(width).collect::<Vec<_>>()
            };
            self.solve(x, &by(-1.0), &by(1.0), time.into())?;
        } else {
            self.solve(x, lo, hi, time.into())?;
        }
        self.last.take()
    }

    /// The multipliers of the rows of `model`, the one this was made from, and the
    /// reduced costs of its variables, in its own sense: rates of the objective per unit
    /// of a side or a bound. `None` when a solve from `x` does not converge.
    pub(crate) fn multipliers(
        &mut self,
        x: &[f64],
        model: &ModelRepr,
        time: Duration,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let lo: Vec<f64> = model.variables.iter().map(|v| v.lb[0]).collect();
        let hi: Vec<f64> = model.variables.iter().map(|v| v.ub[0]).collect();
        if lo.is_empty() {
            return Some((vec![0.0; model.constraints.len()], Vec::new()));
        }
        let last = self.converged(x, &lo, &hi, time)?;
        Some(self.of_the_model(&last, model))
    }

    /// The multipliers of the rows at `x`, by the least squares of what the forces miss by, each
    /// variable and inequality weighed by its distance from its nearest end, as in affine
    /// scaling (Dikin 1967). What holds with equality so has any force, and what does not has
    /// none, where an interior point leaves it the barrier parameter over that distance. No
    /// solve. `None` where the rows depend on each other there, or the function was given added
    /// columns.
    pub(crate) fn multipliers_by_distance(
        &mut self,
        x: &[f64],
        model: &ModelRepr,
    ) -> Option<Vec<f64>> {
        let mut nlp = Lifted {
            inner: self.nlp.clone(),
            uses: self.uses.clone(),
        };
        let info = nlp.get_nlp_info()?;
        let (n, m) = (self.n_vars, model.constraints.len());
        if info.n as usize != n || info.m as usize != m || x.len() != n {
            return None;
        }
        let mut gradient = vec![0.0; n];
        nlp.eval_grad_f(x, true, &mut gradient).then_some(())?;
        let slopes = entries(info.nnz_jac_g, info.index_style, &mut |mode| {
            nlp.eval_jac_g(Some(x), true, mode)
        })?;
        let mut g = vec![0.0; m];
        nlp.eval_g(x, true, &mut g).then_some(())?;
        let distance = |v: f64, lo: f64, hi: f64| (v - lo).min(hi - v).clamp(0.0, 1.0);
        let weights: Vec<f64> = (x.iter().zip(&model.variables))
            .map(|(&v, d)| match d.var_type {
                VarType::Continuous => distance(v, d.lb[0], d.ub[0]),
                VarType::Binary | VarType::Integer => 0.0,
            })
            .collect();
        let mut columns = vec![vec![0.0; n + m]; m];
        for &(r, c, v) in &slopes {
            columns[r][c] += weights[c] * v;
        }
        for (r, c) in model.constraints.iter().enumerate() {
            columns[r][n + r] = match c.sense {
                ConstraintSense::Eq => 0.0,
                ConstraintSense::Le => distance(g[r], f64::NEG_INFINITY, c.rhs),
                ConstraintSense::Ge => distance(g[r], c.rhs, f64::INFINITY),
            };
        }
        let mut goal: Vec<f64> = gradient.iter().zip(&weights).map(|(g, w)| -g * w).collect();
        goal.resize(n + m, 0.0);
        let every: Vec<usize> = (0..m).collect();
        let rows = crate::cones::least_squares(&columns, &every, &goal)?;
        let sound = rows.iter().all(|v| v.is_finite());
        sound.then_some(rows)
    }

    /// [`multipliers`](Self::multipliers) at `x`, a solution, and not at another one. `-x y`
    /// over `[-1, 0] x [0, 1]` is best wherever one of the two is 0, and from `(-1, 0)` the
    /// solver goes on to the middle of that edge, where the reduced cost of `y` is 0.49 for 1.
    /// Where it does not stay at `x` it is held there.
    pub(crate) fn multipliers_at(
        &mut self,
        x: &[f64],
        model: &ModelRepr,
        time: Duration,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let lo: Vec<f64> = model.variables.iter().map(|v| v.lb[0]).collect();
        let hi: Vec<f64> = model.variables.iter().map(|v| v.ub[0]).collect();
        if lo.is_empty() {
            return Some((vec![0.0; model.constraints.len()], Vec::new()));
        }
        let x: Vec<f64> = (x.iter().zip(lo.iter().zip(&hi)))
            .map(|(v, (&l, &u))| v.max(l).min(u))
            .collect();
        let begun = Instant::now();
        let free = self.converged(&x, &lo, &hi, time);
        let off = |(a, b): (&f64, &f64)| (a - b).abs() > SAME_POINT * b.abs().max(1.0);
        let stayed = |l: &Last| !l.x.iter().zip(&x).any(off);
        let last = match free {
            Some(l) if stayed(&l) && self.is_stationary(&l) => Some(l),
            other => {
                let left = time.saturating_sub(begun.elapsed());
                self.held(&x, (&lo, &hi), left).or(other)
            }
        };
        let last = last.filter(|l| self.is_stationary(l))?;
        let left = time.saturating_sub(begun.elapsed());
        let last = self.settled(last, &x, (&lo, &hi), left)?;
        (!self.pulls_at_a_pole(&last, &x)).then(|| self.of_the_model(&last, model))
    }

    /// `last`, or smaller multipliers at `x` where its forces are huge and cancel. Where the
    /// constraints that hold at `x` depend on each other the multipliers are not unique, and
    /// may be without limit; the solver ends far out among them (`3e8` and `-1.7e8` on two
    /// rows with the same slope), and what the forces miss by there is as large as the
    /// other multipliers. `None` where there are no others and these do not balance at `x`.
    fn settled(
        &mut self,
        last: Last,
        x: &[f64],
        (lo, hi): (&[f64], &[f64]),
        time: Duration,
    ) -> Option<Last> {
        let mut nlp = Lifted {
            inner: self.nlp.clone(),
            uses: self.uses.clone(),
        };
        let x = self.completed(x);
        let info = nlp.get_nlp_info()?;
        let mut gradient = vec![0.0; x.len()];
        nlp.eval_grad_f(&x, true, &mut gradient).then_some(())?;
        let slopes = entries(info.nnz_jac_g, info.index_style, &mut |mode| {
            nlp.eval_jac_g(Some(&x), true, mode)
        })?;
        let most = |of: &[f64]| of.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let scale = most(&gradient).max(1.0);
        let by_rows = slopes.iter().map(|&(r, _, v)| (v * last.rows[r]).abs());
        let largest = by_rows.fold(most(&last.lower).max(most(&last.upper)), f64::max);
        if largest <= HUGE_FORCE * scale {
            return Some(last);
        }
        let holds =
            |v: f64, end: f64| end.abs() < OPEN && (v - end).abs() <= HOLDS * end.abs().max(1.0);
        let held = |v: &f64, (&l, &u): (&f64, &f64)| Held {
            lower: holds(*v, l),
            upper: holds(*v, u),
        };
        let mut g = vec![0.0; info.m as usize];
        nlp.eval_g(&x, true, &mut g).then_some(())?;
        let (lo, hi) = (self.widened(lo, -OPEN), self.widened(hi, OPEN));
        let columns: Vec<Held> = (x.iter().zip(lo.iter().zip(&hi)))
            .map(|(v, ends)| held(v, ends))
            .collect();
        let rows: Vec<Held> = {
            let p = self.nlp.problem();
            let ends = p.g_l.iter().zip(&p.g_u);
            g.iter().zip(ends).map(|(v, ends)| held(v, ends)).collect()
        };
        if let Some((y, forces)) = balance(&gradient, &columns, &rows, &slopes, time) {
            let borne = |(r, h): (&f64, &Held)| {
                (*r > 0.0 && h.lower) || (*r < 0.0 && h.upper) || r.abs() <= LEFT_OVER * scale
            };
            if forces.iter().zip(&columns).all(borne) {
                return Some(Last {
                    x,
                    rows: y.iter().map(|v| -v).collect(),
                    lower: forces.iter().map(|r| r.max(0.0)).collect(),
                    upper: forces.iter().map(|r| (-r).max(0.0)).collect(),
                });
            }
        }
        let mut sum = gradient;
        for &(r, c, v) in &slopes {
            sum[c] += v * last.rows[r];
        }
        let pushes = last.upper.iter().zip(&last.lower).map(|(u, l)| u - l);
        (sum.iter().zip(pushes))
            .all(|(s, p)| (s + p).abs() <= FORCE_BALANCE * scale)
            .then_some(last)
    }

    /// Whether the forces of `last` balance with the added columns at the values they stand
    /// for. `x |x|` is `x t` with `t >= |x|`, and at 0 any `t` will do: the bound of `x` then
    /// gets the force `t`, for one of 0.
    fn is_stationary(&mut self, last: &Last) -> bool {
        if last.x.len() == self.n_vars {
            return true;
        }
        let x = self.completed(&last.x[..self.n_vars]);
        let mut nlp = Lifted {
            inner: self.nlp.clone(),
            uses: self.uses.clone(),
        };
        let mut sum = vec![0.0; x.len()];
        if !nlp.eval_grad_f(&x, true, &mut sum) {
            return false;
        }
        let mut most: Vec<f64> = sum.iter().map(|v| v.abs()).collect();
        let mut add = |j: usize, v: f64| {
            sum[j] += v;
            most[j] = most[j].max(v.abs());
        };
        let Some(info) = nlp.get_nlp_info() else {
            return false;
        };
        let slopes = entries(info.nnz_jac_g, info.index_style, &mut |mode| {
            nlp.eval_jac_g(Some(&x), true, mode)
        });
        for (r, c, v) in slopes.into_iter().flatten() {
            add(c, v * last.rows[r]);
        }
        for (j, (l, u)) in last.lower.iter().zip(&last.upper).enumerate() {
            add(j, u - l);
        }
        // Not so for a NaN.
        (sum.iter().zip(&most)).all(|(s, m)| s.abs() <= FORCE_BALANCE * m.max(1.0))
    }

    /// Whether a force of `last` goes through a function where its slope is infinite, as that of
    /// a cube root at 0: the finite slope that the solver was given there is none.
    fn pulls_at_a_pole(&mut self, last: &Last, x: &[f64]) -> bool {
        let x = self.completed(x);
        let pulls = |u: &Use| u.op.is_steep(x[u.t]) && last.rows[u.row + 1].abs() > NO_FORCE;
        self.uses.iter().any(pulls)
    }

    /// The solution next to `x`, with the added columns next to their values there, and
    /// without the forces that hold it there. `None` where those count: then `x` is a solution by a tolerance only, and a solve that is free to leave it
    /// knows more.
    fn held(&mut self, x: &[f64], (lo, hi): (&[f64], &[f64]), time: Duration) -> Option<Last> {
        let reach = |v: f64| SAME_POINT * v.abs().max(1.0);
        // The bounds of all columns, and those of a box around `x`.
        let (lo, hi) = (self.widened(lo, -OPEN), self.widened(hi, OPEN));
        let at = self.completed(x);
        let low = at.iter().zip(&lo).map(|(&v, &l)| l.max(v - reach(v)));
        let high = at.iter().zip(&hi).map(|(&v, &u)| u.min(v + reach(v)));
        let (low, high): (Vec<f64>, Vec<f64>) = (low.collect(), high.collect());
        let n = self.n_vars;
        self.added = Some((low[n..].to_vec(), high[n..].to_vec()));
        let last = self.converged(x, &low[..n], &high[..n], time);
        self.added = None;
        let mut last = last?;
        let mut most = (last.rows.iter()).fold(1.0f64, |m, v| m.max(v.abs()));
        let mut holding = 0.0f64;
        for (forces, ends, own) in [(&mut last.lower, &low, &lo), (&mut last.upper, &high, &hi)] {
            for (force, (end, own)) in forces.iter_mut().zip(ends.iter().zip(own)) {
                if end == own {
                    most = most.max(force.abs());
                } else {
                    holding = holding.max(force.abs());
                    *force = 0.0;
                }
            }
        }
        (holding <= SAME_POINT * most).then_some(last)
    }

    /// The multipliers of `last` in the sense of `model`.
    fn of_the_model(&self, last: &Last, model: &ModelRepr) -> (Vec<f64>, Vec<f64>) {
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        // POUNCE minimises `f + lambda g`, so a side that moves out by one gains `-lambda`.
        let rows = last.rows[..model.constraints.len()].iter();
        let rows = rows.map(|v| -sign * v).collect();
        let reduced = last.lower[..self.n_vars].iter().zip(&last.upper);
        (rows, reduced.map(|(l, u)| sign * (l - u)).collect())
    }

    /// How the solution of `model`, the one this was made from, moves where it is `x`: the
    /// rate of every variable per unit by which the sides of `rows` and the bounds of the
    /// column `moved` move together. `None` when the solution there has no such rate, or
    /// when a solve from `x` ends elsewhere.
    ///
    /// It solves the first-order conditions with the bounds and rows that hold with
    /// equality (Fiacco 1983), a dense system.
    pub(crate) fn rates(
        &mut self,
        x: &[f64],
        model: &ModelRepr,
        time: Duration,
        rows: std::ops::Range<usize>,
        moved: Option<usize>,
    ) -> Option<Vec<f64>> {
        let mut lo: Vec<f64> = model.variables.iter().map(|v| v.lb[0]).collect();
        let mut hi: Vec<f64> = model.variables.iter().map(|v| v.ub[0]).collect();
        let last = self.converged(x, &lo, &hi, time)?;
        let off = |(a, b): (&f64, &f64)| (a - b).abs() > SAME_POINT * b.abs().max(1.0);
        if last.x.iter().zip(x).any(off) {
            return None;
        }
        let n = last.x.len();
        lo.resize(n, f64::NEG_INFINITY);
        hi.resize(n, f64::INFINITY);
        // What holds with equality, by which of slack and multiplier is far the larger.
        let holds = |slack: f64, force: f64| match (slack.abs(), force.abs()) {
            (s, f) if s > FAR * f => Some(false),
            (s, f) if f > FAR * s => Some(true),
            _ => None,
        };
        let mut free = Vec::new();
        for j in 0..n {
            let at = last.x[j];
            let fixed = lo[j] == hi[j]
                || (lo[j].is_finite() && holds(at - lo[j], last.lower[j])?)
                || (hi[j].is_finite() && holds(hi[j] - at, last.upper[j])?);
            if !fixed {
                free.push(j);
            }
        }
        let mut nlp = Lifted {
            inner: self.nlp.clone(),
            uses: self.uses.clone(),
        };
        let info = nlp.get_nlp_info()?;
        let m = info.m as usize;
        let mut g = vec![0.0; m];
        let (below, above) = {
            let p = self.nlp.problem();
            (p.g_l.clone(), p.g_u.clone())
        };
        nlp.eval_g(&last.x, true, &mut g).then_some(())?;
        let mut active = Vec::new();
        for i in 0..m {
            let slack = (g[i] - below[i]).min(above[i] - g[i]);
            if below[i] == above[i] || holds(slack, last.rows[i])? {
                active.push(i);
            }
        }
        // [ H  A' ] [ dx      ]   [ -H_moved          ]
        // [ A  0  ] [ dlambda ] = [ sides - A_moved   ]
        let size = free.len() + active.len();
        let mut place = vec![usize::MAX; n + m];
        for (k, &j) in free.iter().enumerate() {
            place[j] = k;
        }
        for (k, &i) in active.iter().enumerate() {
            place[n + i] = free.len() + k;
        }
        // A bound moves its variable only where it holds.
        let moved = moved.filter(|&j| place[j] == usize::MAX);
        let mut matrix = vec![0.0; size * size];
        let mut rhs = vec![0.0; size];
        let mut put = |r: usize, c: usize, v: f64| {
            if place[r] != usize::MAX {
                if place[c] != usize::MAX {
                    matrix[place[r] * size + place[c]] += v;
                } else if Some(c) == moved {
                    rhs[place[r]] -= v;
                }
            }
        };
        let style = info.index_style;
        let (at, forces) = (&last.x[..], &last.rows[..]);
        for (r, c, v) in entries(info.nnz_h_lag, style, &mut |mode| {
            nlp.eval_h(Some(at), true, 1.0, Some(forces), true, mode)
        })? {
            put(r, c, v);
            if r != c {
                put(c, r, v);
            }
        }
        for (r, c, v) in entries(info.nnz_jac_g, style, &mut |mode| {
            nlp.eval_jac_g(Some(at), true, mode)
        })? {
            put(n + r, c, v);
            put(c, n + r, v);
        }
        for i in rows {
            if place[n + i] != usize::MAX {
                rhs[place[n + i]] += 1.0;
            }
        }
        let moves = solve_dense(&mut matrix, &mut rhs)?;
        let mut out = vec![0.0; self.n_vars];
        for (&j, v) in free.iter().zip(moves) {
            if j < self.n_vars {
                out[j] = v;
            }
        }
        if let Some(j) = moved {
            out[j] = 1.0;
        }
        Some(out)
    }

    /// Keep the multipliers of a converged run.
    fn note(&self, status: ApplicationReturnStatus, nlp: &NlTnlp) {
        let done = matches!(
            status,
            ApplicationReturnStatus::SolveSucceeded
                | ApplicationReturnStatus::SolvedToAcceptableLevel
        );
        let stopped = matches!(
            status,
            ApplicationReturnStatus::MaximumIterationsExceeded
                | ApplicationReturnStatus::MaximumWallTimeExceeded
        );
        let (lambda, bounds) = (nlp.final_lambda(), nlp.final_bound_multipliers());
        let (Some(x), Some(rows), Some((lower, upper))) = (nlp.final_x(), lambda, bounds) else {
            return;
        };
        if done {
            *self.last.borrow_mut() = Some(Last {
                x: x.to_vec(),
                rows: rows.to_vec(),
                lower: lower.to_vec(),
                upper: upper.to_vec(),
            });
        }
        let known = [x, rows, lower, upper]
            .into_iter()
            .flatten()
            .all(|v| v.is_finite());
        if stopped && known {
            *self.paused.borrow_mut() = Some(Paused {
                x: x.to_vec(),
                rows: rows.to_vec(),
                lower: lower.to_vec(),
                upper: upper.to_vec(),
                barrier: barrier_at(nlp.problem(), x, (lower, upper)),
            });
        }
    }

    fn run(
        &self,
        case: &NlVariation,
        effort: Effort,
    ) -> Result<(ApplicationReturnStatus, Option<Vec<f64>>), String> {
        let mut nlp = self
            .nlp
            .variant(case)
            .expect("a case has one entry per variable and row");
        // Asked at every iteration, on this thread. While it says no the solve is the same.
        nlp.set_stop_check(clock::raised);
        // A large model's derivatives are otherwise taken by rayon's global pool, to the same bits.
        nlp.set_serial_eval(parallel::is_one_thread());
        if let Some(from) = &self.warm {
            let p = nlp.problem_mut();
            p.lambda0.clone_from(&from.rows);
            // The suffixes of an AMPL file, which have the signs of the model as given.
            let sign = if p.minimize { 1.0 } else { -1.0 };
            let of = |v: &[f64], s: f64| v.iter().map(|v| s * v).collect::<Vec<_>>();
            let suffixes = &mut p.suffixes.var_real;
            suffixes.insert("ipopt_zL_in".into(), of(&from.lower, sign));
            suffixes.insert("ipopt_zU_in".into(), of(&from.upper, -sign));
        }
        let mut app = IpoptApplication::new();
        let options = app.options_mut();
        let seconds = effort.time.as_secs_f64().max(1e-3);
        let defaults = [
            options.set_integer_value("print_level", 0, true, true),
            // The point is the product: keep it inside the declared bounds and rows.
            options.set_numeric_value("bound_relax_factor", 0.0, true, true),
            options.set_numeric_value("constr_viol_tol", 1e-8, true, true),
            options.set_numeric_value("max_wall_time", seconds, true, true),
        ];
        for r in defaults {
            r.map_err(|e| e.message)?;
        }
        if self.on_sides(case) {
            let set = options.set_numeric_value("compl_inf_tol", PAIR_COMPL_TOL, true, true);
            set.map_err(|e| e.message)?;
        }
        if self.near_start.get() {
            let set = options.set_numeric_value("mu_init", NEAR_MU, true, true);
            set.map_err(|e| e.message)?;
        }
        let ours = schedule(&mut nlp);
        for (name, value) in &ours {
            let set = options.set_from_text(name, value, true);
            set.map_err(|e| e.message)?;
        }
        for (name, value) in self.warm.iter().flat_map(|d| warm_options(d.barrier)) {
            let set = options.set_from_text(name, &value, true);
            set.map_err(|e| e.message)?;
        }
        if let Some(most) = effort.iterations {
            let most = i32::try_from(most).unwrap_or(i32::MAX);
            let set = options.set_integer_value("max_iter", most, true, true);
            set.map_err(|e| e.message)?;
        }
        for (name, value) in &self.options {
            let set = options.set_from_text(name, value, true);
            set.map_err(|e| e.message)?;
        }
        app.initialize().map_err(|e| e.message)?;
        // A bare application has no feasibility restoration: it gives up at the first
        // step the line search rejects. POUNCE's own frontends install it like this.
        let mut feral = feral_config_from_options(app.options());
        if ours.contains(&ONE_FACTOR_THREAD) && feral.num_threads == Some(1) {
            // Not even a pool of one (#3029). POUNCE's own factory, which a second attempt of
            // it uses, and which has the counts for the record, starts that one.
            feral.parallel = Some(false);
            if !self.keep && self.options.is_empty() {
                let factory = default_backend_factory(feral.clone(), Ma57Config::default());
                app.set_linear_backend_factory(factory);
            }
        }
        let backend = move || -> InnerBackendFactoryFactory {
            let feral = feral.clone();
            Box::new(move || default_backend_factory(feral.clone(), Ma57Config::default()))
        };
        app.set_restoration_factory_provider(make_default_restoration_factory_provider(
            RestoAlgorithmBuilder::new(),
            app.algorithm_builder_from_options(),
            backend,
        ));
        let began = Instant::now();
        // POUNCE's statistics have the iterations only with both.
        let _iterations = self.keep.then(|| {
            app.enable_iter_history();
            pounce_rs::collector_scope()
        });
        let (status, x) = if self.uses.is_empty() {
            let nlp = Rc::new(RefCell::new(nlp));
            let status = app.optimize_tnlp(Rc::clone(&nlp) as Rc<RefCell<dyn TNLP>>);
            self.note(status, &nlp.borrow());
            let x = nlp.borrow().final_x().map(<[f64]>::to_vec);
            (status, x)
        } else {
            let nlp = Rc::new(RefCell::new(Lifted {
                inner: nlp,
                uses: self.uses.clone(),
            }));
            let status = app.optimize_tnlp(Rc::clone(&nlp) as Rc<RefCell<dyn TNLP>>);
            self.note(status, &nlp.borrow().inner);
            let x = nlp.borrow().inner.final_x().map(<[f64]>::to_vec);
            (status, x)
        };
        self.keep_record(status, &app);
        let steps = usize::try_from(app.statistics().iteration_count).unwrap_or(0);
        self.iterations.set(self.iterations.get() + steps);
        discopt_core::tally::nlp(steps, began.elapsed());
        Ok((status, x))
    }
}

/// What a translation adds to the model's columns and rows.
#[derive(Default)]
struct Added {
    extra: Vec<Extra>,
    columns: usize,
    /// One per row, whose other side is 0.
    senses: Vec<ConstraintSense>,
}

/// Append to `out` the expressions of `roots`, then the rows of what is `added`: uses of a
/// function POUNCE does not have and kinks. A node several parents read becomes one shared
/// subexpression, so a shared DAG stays the size it is.
fn translate(
    model: &ModelRepr,
    roots: &[ExprId],
    out: &mut Vec<Expr>,
    added: &mut Added,
) -> Result<(), String> {
    let arena = &model.arena;
    let mut uses = vec![0u32; arena.len()];
    let mut stack: Vec<ExprId> = roots.to_vec();
    while let Some(id) = stack.pop() {
        uses[id.0] += 1;
        if uses[id.0] == 1 {
            stack.extend(operands(arena.get(id))?);
        }
    }
    // The arena stores operands before their operators, so one ascending pass has
    // every operand ready, with no recursion on a long sum.
    let mut done: Vec<Option<Expr>> = vec![None; arena.len()];
    let pull = pulls(model, false);
    // How many added columns stand one inside the other in each node.
    let mut depth = vec![0usize; arena.len()];
    let mut rows = Vec::new();
    for k in 0..arena.len() {
        if uses[k] == 0 {
            continue;
        }
        let node = arena.get(ExprId(k));
        let own = match node {
            ExprNode::FunctionCall { func, args } => Foreign::of(*func).map(|f| (f, args[0])),
            _ => None,
        };
        depth[k] = (operands(node)?.iter().map(|a| depth[a.0]).max()).unwrap_or(0);
        let t = model.n_vars + added.columns;
        let row = model.constraints.len() + added.senses.len();
        let less = |e| Expr::Unary(PUn::Neg, Box::new(e));
        let e = if let Some((op, argument)) = own {
            let argument = take(&mut done, &uses, argument)?;
            rows.push(Expr::Sum(vec![argument, less(Expr::Var(t))]));
            rows.push(Expr::Var(t + 1));
            depth[k] += 1;
            added.extra.push(Extra::Use(Use {
                op,
                t,
                row,
                depth: depth[k],
            }));
            added.columns += 2;
            added.senses.extend([ConstraintSense::Eq; 2]);
            Expr::Var(t + 1)
        } else if let Some(sense) = lifted(node, pull[k]) {
            let of = operands(node)?;
            let mut pieces =
                (of.iter().map(|&a| take(&mut done, &uses, a))).collect::<Result<Vec<_>, _>>()?;
            if is_abs(node) {
                // A linear argument stays one that POUNCE sees as linear.
                let own = pieces.pop().expect("it takes one");
                let own = match arena.is_linear(of[0]) {
                    true => own,
                    false => Expr::Cse(Arc::new(own)),
                };
                pieces.extend([own.clone(), less(own)]);
            }
            added.senses.extend(vec![sense; pieces.len()]);
            rows.extend((pieces.into_iter()).map(|e| Expr::Sum(vec![e, less(Expr::Var(t))])));
            depth[k] += 1;
            added.extra.push(Extra::Kink(Kink {
                t,
                rows: row..model.constraints.len() + added.senses.len(),
                most: sense == ConstraintSense::Le,
                depth: depth[k],
            }));
            added.columns += 1;
            Expr::Var(t)
        } else {
            build(node, model, &mut |id| take(&mut done, &uses, id))?
        };
        let leaf = matches!(e, Expr::Const(_) | Expr::Var(_));
        done[k] = Some(if uses[k] > 1 && !leaf {
            Expr::Cse(Arc::new(e))
        } else {
            e
        });
    }
    for &r in roots {
        out.push(take(&mut done, &uses, r)?);
    }
    out.extend(rows);
    Ok(())
}

/// A finished operand: moved out at its only use, else another reference to it.
fn take(done: &mut [Option<Expr>], uses: &[u32], id: ExprId) -> Result<Expr, String> {
    let slot = &mut done[id.0];
    let e = if uses[id.0] == 1 {
        slot.take()
    } else {
        slot.clone()
    };
    e.ok_or_else(|| "an expression that precedes its operands".into())
}

pub(crate) fn operands(node: &ExprNode) -> Result<Vec<ExprId>, String> {
    Ok(match node {
        ExprNode::Constant(_) | ExprNode::Variable { size: 1, .. } => vec![],
        ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } if v.len() == 1 => {
            vec![]
        }
        ExprNode::BinaryOp { left, right, .. } => vec![*left, *right],
        ExprNode::UnaryOp { operand, .. } => vec![*operand],
        ExprNode::SumOver { terms } => terms.clone(),
        ExprNode::FunctionCall { func, args } if Func::of(*func).is_some() && args.len() == 1 => {
            args.clone()
        }
        ExprNode::FunctionCall { func, args } if takes_several(*func, args.len()) => args.clone(),
        ExprNode::FunctionCall { func, .. } => return Err(format!("the function {func:?}")),
        _ => return Err("an array-valued expression".into()),
    })
}

/// `f(t)`, written so that neither the value nor a slope overflows on the way.
fn elementary(f: Elementary, t: Expr) -> Expr {
    let un = |op, e| Expr::Unary(op, Box::new(e));
    let bin = |op, a, b| Expr::Binary(op, Box::new(a), Box::new(b));
    let half = |e| bin(PBin::Mul, Expr::Const(0.5), e);
    match f {
        Elementary::Tan => un(PUn::Tan, t),
        Elementary::Atan => un(PUn::Atan, t),
        Elementary::Sinh => un(PUn::Sinh, t),
        Elementary::Cosh => un(PUn::Cosh, t),
        Elementary::Asin => un(PUn::Asin, t),
        Elementary::Acos => un(PUn::Acos, t),
        Elementary::Asinh => un(PUn::Asinh, t),
        Elementary::Acosh => un(PUn::Acosh, t),
        Elementary::Atanh => un(PUn::Atanh, t),
        Elementary::Log1p => un(PUn::Log, Expr::Sum(vec![Expr::Const(1.0), t])),
        // (1 + tanh(t / 2)) / 2
        Elementary::Sigmoid => half(Expr::Sum(vec![Expr::Const(1.0), un(PUn::Tanh, half(t))])),
        // (t + |t|) / 2 + ln(1 + e^-|t|)
        Elementary::Softplus => {
            let t = Expr::Cse(Arc::new(t));
            let size = Expr::Cse(Arc::new(un(PUn::Abs, t.clone())));
            let tail = un(PUn::Exp, un(PUn::Neg, size.clone()));
            let tail = un(PUn::Log, Expr::Sum(vec![Expr::Const(1.0), tail]));
            Expr::Sum(vec![half(Expr::Sum(vec![t, size])), tail])
        }
        // (1 + erf(t / sqrt(2))) / 2, to 1e-16. Points are judged with all the digits.
        Elementary::NormCdf => {
            let t = bin(PBin::Mul, Expr::Const(std::f64::consts::FRAC_1_SQRT_2), t);
            half(Expr::Sum(vec![Expr::Const(1.0), un(PUn::Erf, t)]))
        }
        Elementary::LogNormCdf => unreachable!("`translate` makes it a column"),
        Elementary::Sign => {
            let t = Expr::Cse(Arc::new(t));
            let is = |op| Expr::Compare(op, Box::new(t.clone()), Box::new(Expr::Const(0.0)));
            bin(PBin::Sub, is(CmpOp::Gt), is(CmpOp::Lt))
        }
    }
}

fn build(
    node: &ExprNode,
    model: &ModelRepr,
    take: &mut dyn FnMut(ExprId) -> Result<Expr, String>,
) -> Result<Expr, String> {
    Ok(match node {
        ExprNode::Constant(v) => Expr::Const(*v),
        ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } => Expr::Const(v[0]),
        ExprNode::Variable { index, .. } => Expr::Var(model.variables[*index].offset),
        ExprNode::BinaryOp { op, left, right } => {
            let (l, r) = (take(*left)?, take(*right)?);
            // A left-leaning chain becomes one flat sum, however long.
            let sum = |l: Expr, r: Expr| match l {
                Expr::Sum(mut terms) => {
                    terms.push(r);
                    Expr::Sum(terms)
                }
                l => Expr::Sum(vec![l, r]),
            };
            let bin = |op, l, r| Expr::Binary(op, Box::new(l), Box::new(r));
            match op {
                BinOp::Add => sum(l, r),
                BinOp::Sub => sum(l, Expr::Unary(PUn::Neg, Box::new(r))),
                BinOp::Mul => bin(PBin::Mul, l, r),
                BinOp::Div => bin(PBin::Div, l, r),
                BinOp::Pow => bin(PBin::Pow, l, r),
            }
        }
        ExprNode::UnaryOp { op, operand } => {
            let op = match op {
                UnOp::Neg => PUn::Neg,
                UnOp::Abs => PUn::Abs,
            };
            Expr::Unary(op, Box::new(take(*operand)?))
        }
        ExprNode::FunctionCall { func, args } if takes_several(*func, args.len()) => {
            let mut all = (args.iter().map(|&a| take(a))).collect::<Result<Vec<_>, _>>()?;
            match func {
                MathFunc::Min => Expr::MinList(all),
                MathFunc::Max => Expr::MaxList(all),
                MathFunc::Atan2 => return Err("atan2 where it can jump".into()),
                _ => {
                    let b = all.pop().expect("it takes two");
                    let a = all.pop().expect("it takes two");
                    Expr::Binary(PBin::CEntropy, Box::new(a), Box::new(b))
                }
            }
        }
        ExprNode::FunctionCall { func, args } => {
            let un = |op, e| Expr::Unary(op, Box::new(e));
            let t = take(args[0])?;
            match Func::of(*func).expect("checked by `operands`") {
                Func::Exp => un(PUn::Exp, t),
                Func::Expm1 => Expr::Sum(vec![un(PUn::Exp, t), Expr::Const(-1.0)]),
                Func::Log => un(PUn::Log, t),
                Func::Log2 => Expr::Binary(
                    PBin::Mul,
                    Box::new(Expr::Const(std::f64::consts::LOG2_E)),
                    Box::new(un(PUn::Log, t)),
                ),
                Func::Log10 => un(PUn::Log10, t),
                Func::Sqrt => un(PUn::Sqrt, t),
                Func::Sin => un(PUn::Sin, t),
                Func::Cos => un(PUn::Cos, t),
                Func::Tanh => un(PUn::Tanh, t),
                Func::Erf => un(PUn::Erf, t),
                Func::Custom(_) | Func::SignedPower(_) => {
                    unreachable!("`translate` makes it a column")
                }
                Func::Abs => un(PUn::Abs, t),
                Func::Entropy => un(PUn::XLogX, t),
                Func::Elementary(e) => elementary(e, t),
            }
        }
        ExprNode::SumOver { terms } => {
            Expr::Sum(terms.iter().map(|&t| take(t)).collect::<Result<_, _>>()?)
        }
        _ => unreachable!("`operands` refused it"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use discopt_core::bnb::point_check::PointCheck;
    use discopt_core::bnb::spatial_solve::{box_centre, root_box};
    use discopt_core::nl_parser::{parse_nl, parse_nl_file};
    use discopt_core::signed_power::SignedPower;

    fn corpus() -> Vec<(String, ModelRepr)> {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "nl"))
            .collect();
        files.sort();
        files
            .iter()
            .map(|p| {
                let name = p.file_stem().unwrap().to_string_lossy().into_owned();
                (name, parse_nl_file(p.to_str().unwrap()).unwrap())
            })
            .collect()
    }

    /// Every expression means the same to POUNCE as to the model's own evaluator.
    #[test]
    fn the_translation_keeps_every_value() {
        let (mut models, mut compared) = (0, 0);
        for (name, m) in corpus() {
            let Ok(mut local) = PounceLocal::new(&m) else {
                continue;
            };
            models += 1;
            for t in [0.3, 1.0, 1.7] {
                let x: Vec<f64> = (0..m.n_vars).map(|j| t + 0.01 * (j % 7) as f64).collect();
                let same = |a: f64, b: f64| {
                    let scale = a.abs().max(b.abs()).max(1.0);
                    (a.is_nan() && b.is_nan()) || a == b || (a - b).abs() <= 1e-9 * scale
                };
                let sign = match m.objective_sense {
                    ObjectiveSense::Minimize => 1.0,
                    ObjectiveSense::Maximize => -1.0,
                };
                let f = sign * local.nlp.eval_f(&x, true).unwrap();
                assert!(same(f, m.evaluate_objective(&x)), "{name} objective");
                let mut g = vec![0.0; m.constraints.len()];
                assert!(local.nlp.eval_g(&x, true, &mut g));
                for (i, &v) in g.iter().enumerate() {
                    assert!(
                        same(v, m.evaluate_expr(m.constraints[i].body, &x)),
                        "{name} row {i}"
                    );
                }
                compared += 1 + g.len();
            }
        }
        assert!(models >= 20 && compared >= 1000, "{models} {compared}");
    }

    /// The corpus does not use every function, so each is compared here on its own.
    #[test]
    fn every_function_keeps_its_value() {
        let nl = "g3 1 1 0\n 1 0 1 0 0\n 0 1\n 0 0\n 0 1 0\n 0 0 0 1\n 0 0 0 0 0\n 0 1\n 0 0\n \
                  0 0 0 0 0\nO0 0\no2\nn3\nv0\nb\n0 0 10\nk0\nG0 1\n0 0\n";
        for func in [
            MathFunc::Exp,
            MathFunc::Expm1,
            MathFunc::Log,
            MathFunc::Log2,
            MathFunc::Log10,
            MathFunc::Sqrt,
            MathFunc::Sin,
            MathFunc::Cos,
            MathFunc::Tanh,
            MathFunc::Erf,
            MathFunc::Abs,
            MathFunc::Entropy,
            MathFunc::NormCdf,
            MathFunc::LogNormCdf,
            MathFunc::SignedPower(SignedPower::new(1.852).unwrap()),
        ] {
            let mut m = parse_nl(nl).unwrap();
            let args = vec![m.objective];
            m.objective = m.arena.add(ExprNode::FunctionCall { func, args });
            let mut local = PounceLocal::new(&m).unwrap();
            for x in [0.1, 0.9, 2.3] {
                let at = local.completed(&[x]);
                let (f, want) = (
                    local.nlp.eval_f(&at, true).unwrap(),
                    m.evaluate_objective(&[x]),
                );
                assert!(
                    want.is_finite() && (f - want).abs() <= 1e-14 * want.abs().max(1.0),
                    "{func:?} {f} {want}"
                );
            }
        }
    }

    /// Every option a caller may set either works or is refused by `check_options`, at
    /// POUNCE's own default. Words that write anything are refused by name.
    #[test]
    fn options_are_refused_before_a_solve() {
        let ask = |name: &str, value: &str| check_options(&[(name.into(), value.into())]);
        for (name, value) in [
            ("tol", "1e-7"),
            ("max_iter", "50"),
            ("mu_strategy", "adaptive"),
        ] {
            assert_eq!(ask(name, value), Ok(()), "{name}");
        }
        for name in ["tolerance", "resto.tol", ""] {
            assert_eq!(ask(name, "1"), Err(OptionFault::Unknown), "{name}");
        }
        for (name, value) in [
            ("tol", "-1"),
            ("tol", "small"),
            ("max_iter", "1.5"),
            ("mu_strategy", "fast"),
            ("print_level", "5"),
            ("output_file", "x"),
            ("option_file_name", "x"),
            ("max_wall_time", "1"),
        ] {
            let r = ask(name, value);
            assert!(
                matches!(r, Err(OptionFault::Value(_))),
                "{name} {value} {r:?}"
            );
        }
    }

    /// Propagation can fix every variable, and a crossed pair of bounds holds no point.
    /// POUNCE refuses both as `InvalidProblemDefinition`, which used to end the solve in a
    /// panic.
    #[test]
    fn a_box_without_a_free_variable_is_its_own_point() {
        let nl = "g3 1 1 0\n 1 0 1 0 0\n 0 1\n 0 0\n 0 1 0\n 0 0 0 1\n 0 0 0 0 0\n 0 1\n 0 0\n \
                  0 0 0 0 0\nO0 0\no2\nv0\nv0\nb\n0 0 10\nk0\nG0 1\n0 0\n";
        let m = parse_nl(nl).unwrap();
        let mut local = PounceLocal::new(&m).unwrap();
        let second = Duration::from_secs(5);
        assert_eq!(
            local.solve(&[1.0], &[3.0], &[3.0], second.into()),
            Some(vec![3.0])
        );
        assert!(local.reduced_costs().is_none(), "POUNCE did not run");
        assert_eq!(local.solve(&[1.0], &[3.0], &[2.0], second.into()), None);
        let free = local.solve(&[1.0], &[0.0], &[10.0], second.into()).unwrap();
        assert!(free[0].abs() < 1e-3, "{free:?}");
    }

    #[test]
    fn a_local_solve_ends_at_a_point_the_model_accepts() {
        // min (x-3)^2 + y with x*y >= 4 on [0, 10]^2: a curved row POUNCE has to
        // follow, and a second solve with x fixed must respect that.
        let nl = "g3 1 1 0\n 2 1 1 0 0\n 1 1\n 0 0\n 2 1 1\n 0 0 0 1\n 0 0 0 0 0\n 2 2\n 0 0\n \
                  0 0 0 0 0\nC0\no2\nv0\nv1\nO0 0\no5\no0\nn-3\nv0\nn2\nr\n2 4\nb\n0 0 10\n\
                  0 0 10\nk1\n1\nJ0 2\n0 0\n1 0\nG0 2\n0 0\n1 1\n";
        let m = parse_nl(nl).unwrap();
        let mut local = PounceLocal::new(&m).unwrap();
        let mut check = PointCheck::new(&m).unwrap();
        let second = Duration::from_secs(5);
        let p = local
            .solve(&[1.0, 1.0], &[0.0; 2], &[10.0; 2], second.into())
            .unwrap();
        let at = check.check(&p).unwrap();
        // Stationary: 2(x-3) = 4/x^2, at x = 3.2017...
        assert!(
            (2.0 * (p[0] - 3.0) - 4.0 / (p[0] * p[0])).abs() < 1e-5,
            "{p:?}"
        );
        assert!((p[0] * p[1] - 4.0).abs() < 1e-6);
        let q = local
            .solve(&[2.0, 1.0], &[2.0, 0.0], &[2.0, 10.0], second.into())
            .unwrap();
        assert_eq!(q[0], 2.0);
        assert!((q[1] - 2.0).abs() < 1e-6 && check.check(&q).unwrap().objective > at.objective);
    }

    /// #2981: stopped again and again and gone on with, a solve ends where it ends at once and
    /// after about as many iterations. A new start from each point would be another solve.
    #[test]
    fn a_solve_that_is_stopped_goes_on() {
        let (mut compared, mut stopped) = (0, 0);
        for (name, m) in corpus() {
            let Ok(mut local) = PounceLocal::new(&m) else {
                continue;
            };
            let Some((lo, hi)) = root_box(&m, None) else {
                continue;
            };
            let x0 = box_centre(&lo, &hi);
            let whole = Effort {
                time: Duration::from_secs(20),
                iterations: Some(300),
            };
            let mut check = PointCheck::new(&m).unwrap();
            let at_once = local.solve(&x0, &lo, &hi, whole);
            let needed = local.iterations();
            let converged = local.row_multipliers().is_some();
            assert!(!converged || local.paused().is_none(), "{name}");
            let Some(p) = at_once.and_then(|x| check.check(&x).ok()) else {
                continue;
            };
            if !converged || needed < 20 {
                continue;
            }
            let few = Effort {
                iterations: Some(needed / 3),
                ..whole
            };
            let mut x = local.solve(&x0, &lo, &hi, few);
            while let Some(at) = local.paused() {
                assert!(local.iterations() < 6 * needed, "{name} does not end");
                stopped += 1;
                x = local.resume(&at, &lo, &hi, few);
            }
            assert!(local.row_multipliers().is_some(), "{name} did not converge");
            let q = check
                .check(&x.unwrap())
                .unwrap_or_else(|_| panic!("{name}"));
            // Another local optimum is as good an answer; this only says that it is one.
            let near = (p.objective - q.objective).abs() <= 1e-4 * p.objective.abs().max(1.0);
            compared += usize::from(near);
        }
        assert!(stopped >= 10 && compared >= 5, "{stopped} {compared}");
    }

    /// The point of `x0^2 + x1^2 <= 4` nearest to some values, twice with one translation,
    /// then with one of them only; a solve in between is of the model itself.
    #[test]
    fn the_nearest_point_of_the_rows() {
        let nl = "g3 1 1 0\n 2 1 1 0 0\n 1 0\n 0 0\n 2 0 0\n 0 0 0 1\n 0 0 0 0 0\n 2 1\n 0 0\n \
                  0 0 0 0 0\nC0\no0\no5\nv0\nn2\no5\nv1\nn2\nO0 0\nn0\nr\n1 4\nb\n0 -9 9\n\
                  0 -9 9\nk1\n1\nJ0 2\n0 0\n1 0\nG0 1\n0 1\n";
        let m = parse_nl(nl).unwrap();
        let mut local = PounceLocal::new(&m).unwrap();
        let time = Duration::from_secs(10);
        let hi = [9.0; 2];
        let mut near = |to: &[f64], at: &[usize], low: f64, want: [f64; 2]| {
            let found = local.nearest(&m, &[0.6, 0.1], (at, to), (&[low, -9.0], &hi), time.into());
            let found = found.unwrap();
            assert_eq!(found.len(), 2);
            for (f, w) in found.iter().zip(want) {
                assert!((f - w).abs() < 1e-4, "{found:?} {want:?}");
            }
            let own = local
                .solve(&[0.1, 0.1], &[-9.0; 2], &hi, time.into())
                .unwrap();
            assert!((own[0] + 2.0).abs() < 1e-4, "{own:?}");
        };
        near(&[3.0, 4.0], &[0, 1], -9.0, [1.2, 1.6]);
        near(&[-3.0, 4.0], &[0, 1], -9.0, [-1.2, 1.6]);
        near(&[5.0], &[1], 0.5, [0.5, 3.75f64.sqrt()]);
    }

    /// `x_i x_j <= room` and `min(x_i, x_j) = 0`: the point of each nearest to (1, 1). The room
    /// is only that of the call it is given to.
    #[test]
    fn a_complementarity_row_has_the_room_it_is_given() {
        // min (x-1)^2 + (y-1)^2 with min(x, y) = 0 on [0, 4]^2.
        let head = "g3 1 1 0\n 2 1 1 0 1\n 1 1\n 0 0\n 2 2 2\n 0 0 0 1\n 0 0 0 0 0\n 2 0\n 0 0\n \
                    0 0 0 0 0\nC0\no11\n2\nv0\nv1\nO0 0\no0\no5\no0\nn-1\nv0\nn2\no5\no0\nn-1\nv1\n\
                    n2\nr\n4 0\nb\n0 0 4\n0 0 4\nk1\n1\nJ0 2\n0 0\n1 0\n";
        let mut local = PounceLocal::new(&parse_nl(head).unwrap()).unwrap();
        let (lo, hi, time) = ([0.0; 2], [4.0; 2], Duration::from_secs(10));
        let mut last = f64::INFINITY;
        for room in [1e-2, 1e-4] {
            let x = local.solve_with_room(&[1.0, 0.5], (&lo, &hi), room, time.into());
            let x = x.unwrap();
            assert!((x[0] * x[1] - room).abs() < 1e-7, "{x:?} {room}");
            assert!(x[0] > 0.9 && x[1] < last, "{x:?}");
            last = x[1];
        }
        let x = local.solve(&[1.0, 0.5], &lo, &hi, time.into()).unwrap();
        assert!(x[0] * x[1] < 1e-7, "{x:?}");
    }

    /// POUNCE does not start with more equalities than columns, and the run that gives them a
    /// width keeps the room.
    #[test]
    fn the_room_stays_where_equalities_get_a_width() {
        // x = 0.2 and y = 0.1 by three rows, with min(x, y) = 0: the product is 0.02.
        let nl = "g3 1 1 0\n 2 4 1 0 4\n 1 0\n 0 0\n 2 0 0\n 0 0 0 1\n 0 0 0 0 0\n 8 1\n 0 0\n \
                  0 0 0 0 0\nC0\no11\n2\nv0\nv1\nC1\nn0\nC2\nn0\nC3\nn0\nO0 0\nn0\n\
                  r\n4 0\n4 0.3\n4 0.1\n4 0.5\nb\n0 0 4\n0 0 4\nk1\n4\nJ0 2\n0 0\n1 0\n\
                  J1 2\n0 1\n1 1\nJ2 2\n0 1\n1 -1\nJ3 2\n0 2\n1 1\nG0 1\n0 1\n";
        let mut local = PounceLocal::new(&parse_nl(nl).unwrap()).unwrap();
        for (room, there) in [(0.05, true), (0.005, false)] {
            let time = Duration::from_secs(10);
            local.solve_with_room(&[1.0; 2], (&[0.0; 2], &[4.0; 2]), room, time.into());
            assert_eq!(local.reduced_costs().is_some(), there, "{room}");
        }
    }

    /// A column in `m` rows leaves `4 m^2` bytes, which are counted where they could matter.
    #[test]
    fn the_blocks_of_dense_columns_are_counted() {
        let bytes = |m: usize| {
            let rows: String = (0..m).map(|_| "4 1\n").collect();
            let entries: String = (0..m).map(|i| format!("J{i} 2\n0 1\n1 1\n")).collect();
            let zeros: String = (0..m).map(|i| format!("C{i}\nn0\n")).collect();
            let nl = format!(
                "g3 1 1 0\n 2 {m} 1 0 {m}\n 0 1\n 0 0\n 0 2 0\n 0 0 0 1\n 0 0 0 0 0\n {} 2\n \
                 0 0\n 0 0 0 0 0\n{zeros}O0 0\no0\no5\nv0\nn2\no5\nv1\nn2\nr\n{rows}b\n\
                 0 -9 9\n0 -9 9\nk1\n{m}\n{entries}G0 2\n0 0\n1 0\n",
                2 * m
            );
            let mut local = PounceLocal::new(&parse_nl(&nl).unwrap()).unwrap();
            held_blocks(&mut local.nlp)
        };
        assert_eq!(bytes(1000), 0.0);
        assert_eq!(bytes(6000), 2.0 * 4.0 * 3.6e7);
    }
}
