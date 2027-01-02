//! Bounds and proofs of optimality from the multipliers of a relaxation (#2610).
//!
//! A nonconvex model can have multipliers that prove a local solution to be the best one: the
//! Lagrangian at them is convex although no row is. For a model that is quadratic
//! throughout the best multipliers are those of its Shor relaxation. For any other they are the
//! local solver's, and each row counts with a tangent, where the sign of its multiplier
//! asks for a side that is convex. An infeasible relaxation has multipliers that prove the
//! model to be so.
//!
//! The relaxation can be a linear program instead, and either can be given rows that are true
//! of every point, products of the model's own rows among them ([`crate::valid`]).
//!
//! **Every bound is proved from the multipliers alone** ([`crate::certificate`]), whatever the
//! conic or the local solver made of its problem. A poor answer of theirs costs the
//! bound its quality.
//!
//! After `discopt/_lagrangian_certificate.py` (performance-plan sections 239 and 240),
//! `_relax/rlt.py`, `shor_sdp.py` and `cycle_cuts.py`. What is new here: `L` is summed in
//! fractions; one proof serves all these relaxations; variables may be integers; a relaxation
//! without a bound is tried again with the squares of the variables bounded.

use crate::certificate::{finite, near, Convexified};
use crate::linear::{gap_closed, is_linear};
use crate::logic::{Lowered, Writer};
use crate::moments::{pair, suggested, Row, Suggestion, ONE};
use crate::poly::{exact, Poly};
use crate::valid::{self, At};
use crate::{combine, remaining, Model, ModelError, Outcome, PounceLocal};
use discopt_core::bnb::convex_solve::{is_convex, ConvexBody};
use discopt_core::bnb::in_tree_presolve::one_per_scalar;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{
    check_nesting, first_point, root_box, LocalSolver, Solution, SolveMethod, SolveOptions,
    SolveStatus,
};
use discopt_core::clock;
use discopt_core::clock::Instant;
use discopt_core::expr::{BinOp, ConstraintSense, ExprNode, ModelRepr, ObjectiveSense, VarType};
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::{BTreeSet, HashMap};
use std::time::Duration;

type Q = BigRational;

/// Most variables, and most rows, of a model whose relaxation is tried.
const MAX_SIZE: usize = 5000;
/// Most products, and terms of all rows together, that rows may be written over.
const MAX_PAIRS: usize = 60_000;
const MAX_TERMS: usize = 1_000_000;
/// Past this many products only the first of their four envelopes is written at once.
const MANY: usize = 4000;
/// Rows added in one round (a tenth of those there if that is more), and rounds without a gain before the last.
const PER_ROUND: usize = 200;
const IDLE: usize = 2;
const GAIN: f64 = 1e-4;
/// Violation, relative to a row's terms, that a proof that there is no point has to survive
/// on every row at once: what a point is accepted with.
const MARGIN: f64 = 1e-6;
/// Part of a bound that those violations may be worth on all rows together.
const SLIGHT: f64 = 1e-4;
/// Most time of one local solve, and share of a limit for a relaxation before a search.
const LOCAL_MAX: Duration = Duration::from_secs(10);
const SHARE: u32 = 4;
/// Parts of the time limit for a search before the relaxation in [`amid`], and for that one.
const BEFORE: u32 = 40;
const AMID: u32 = 20;
/// The limit that stands for none there.
const NO_LIMIT: Duration = Duration::from_secs(120);
/// A caller who allows no more nodes than this wants no second search.
const FEW_NODES: usize = 1000;
/// A multiplier below this part of the largest one does not keep a row.
const KEPT: f64 = 1e-6;

/// What [`Model::solve_relaxation`] relaxes the products of the variables to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelaxationOptions {
    /// The matrix of all products is positive semidefinite (Shor's relaxation). Otherwise
    /// the relaxation is linear and has the products of the variables' bounds.
    ///
    /// A semidefinite one takes parts of about 40 variables that are all multiplied with
    /// each other.
    pub semidefinite: bool,
    /// Rows of the model multiplied with variables and bounds (reformulation and
    /// linearization, level 1). They do much where linear equalities hold 0/1 variables that
    /// the objective multiplies, as in assignment problems.
    pub products: bool,
    /// Rows for the cycles of products of variables in `[0, 1]`.
    pub cycles: bool,
    /// Squares of sums of variables, a linear stand-in for `semidefinite`.
    pub squares: bool,
    /// Most rounds in which rows are added that the relaxation breaks.
    pub rounds: usize,
}

impl Default for RelaxationOptions {
    /// Shor's relaxation of the model as it is.
    fn default() -> Self {
        RelaxationOptions {
            semidefinite: true,
            products: false,
            cycles: false,
            squares: false,
            rounds: 20,
        }
    }
}

impl RelaxationOptions {
    /// The linear relaxation with every kind of row.
    pub fn linear() -> Self {
        RelaxationOptions {
            semidefinite: false,
            products: true,
            cycles: true,
            squares: true,
            rounds: 20,
        }
    }
}

/// The option `relaxation` of [`Model::set_option`]: what [`Model::solve`] tries first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum First {
    #[default]
    Off,
    Shor,
    Linear,
    /// The linear one with cycle rows only, whose tight rows the search keeps.
    Cycles,
}

impl First {
    pub(crate) fn named(name: &str) -> Option<Self> {
        Some(match name {
            "off" => First::Off,
            "shor" => First::Shor,
            "linear" => First::Linear,
            "cycles" => First::Cycles,
            _ => return None,
        })
    }
}

impl Model {
    /// A bound from one relaxation of the products of variables, and a point from one local
    /// solve that starts at its solution. Where the two meet the outcome is `Optimal`: that
    /// happens for models that a search finds hard, power flow among them, but for most
    /// it does not, and the outcome is `Unresolved`. It is `Infeasible` where the relaxation
    /// proves that.
    ///
    /// The model should be at most quadratic. For another one the multipliers are those of the
    /// local solution, and there is a bound only if the rows are convex on the side that
    /// these use, integers fixed or not.
    ///
    /// To have [`solve`](Self::solve) try this first, set the option `relaxation`.
    ///
    /// ```
    /// use discopt_solver::{Model, ObjectiveSense, RelaxationOptions, SolveStatus, VarType};
    ///
    /// // The point of a hyperbola next to the origin.
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, -4.0, 4.0)?;
    /// let y = m.add_var(VarType::Continuous, -4.0, 4.0)?;
    /// m.add_constraint(1.0, x * y, 1.0)?;
    /// m.set_objective(ObjectiveSense::Minimize, x * x + y * y)?;
    /// let s = m.solve_relaxation(&RelaxationOptions::default())?;
    /// assert_eq!(s.status, SolveStatus::Optimal);
    /// assert!((s.objective.unwrap() - 2.0).abs() < 1e-5);
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn solve_relaxation(&self, how: &RelaxationOptions) -> Result<Outcome, ModelError> {
        self.solve_by(|model, opts| solve_relaxation(model, opts, how))
    }
}

/// [`Model::solve_relaxation`] for a model given by its parts.
pub fn solve_relaxation(
    model: &ModelRepr,
    opts: &SolveOptions,
    how: &RelaxationOptions,
) -> Result<Solution, BuildRefusal> {
    let _scope = opts.scope();
    let expanded = one_per_scalar(model).transpose().map_err(|detail| {
        let kind = RefusalKind::Array;
        BuildRefusal { kind, detail }
    })?;
    let model = expanded.as_ref().unwrap_or(model);
    let folded = (check_nesting(model).is_err()).then(|| crate::rewrite::chains_as_sums(model));
    let model = folded.as_ref().unwrap_or(model);
    check_nesting(model)?;
    let _watching = clock::watch(opts.interrupt.clone());
    let found = settled(model, opts, how, false)?.0;
    match discopt_core::operator::fault(model) {
        Some(detail) => Err(BuildRefusal {
            kind: RefusalKind::Operator,
            detail,
        }),
        None => Ok(found),
    }
}

/// [`crate::solve`] after `first`, which gets a share of the time.
pub(crate) fn solve_after(
    model: &ModelRepr,
    opts: &SolveOptions,
    first: First,
) -> Result<Solution, BuildRefusal> {
    // Before the shares below, which are role 2 under it.
    let _scope = opts.scope();
    let how = match first {
        First::Off => return crate::solve(model, opts),
        First::Shor => RelaxationOptions::default(),
        First::Linear => RelaxationOptions::linear(),
        First::Cycles => RelaxationOptions {
            products: false,
            squares: false,
            ..RelaxationOptions::linear()
        },
    };
    let started = Instant::now();
    let share = |t: Duration| clock::budget(t / SHARE);
    let mut own = opts.clone();
    own.time_limit = opts.time_limit.map(share);
    // A model that cannot be read is refused, by its reason, in the search.
    let fits = check_nesting(model).is_ok() && model.variables.iter().all(|v| v.size == 1);
    let deadline = own.time_limit.and_then(|t| started.checked_add(t));
    if !fits || is_linear(model) || is_convex(model, deadline) {
        return crate::solve(model, &remaining(opts, started));
    }
    own.time_limit = own.time_limit.map(|t| t.saturating_sub(started.elapsed()));
    let watching = clock::watch(opts.interrupt.clone());
    let answer = settled(model, &own, &how, true);
    drop(watching);
    // What this cannot read is for the search to refuse, by its own reason.
    let Ok((first, rows)) = answer else {
        return crate::solve(model, &remaining(opts, started));
    };
    if matches!(first.status, SolveStatus::Optimal | SolveStatus::Infeasible) {
        return Ok(first);
    }
    let mut rest = remaining(opts, started);
    rest.start = first.x.clone().or(rest.start);
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    let more = with_rows(model, &rows, deadline);
    let second = match &more {
        Some(more) => {
            let start = rest.start.take();
            rest.start = start.map(|s| more.extend(s));
            more.judge(crate::solve(more.model(), &rest)?, &rest, deadline)
        }
        None => crate::solve(model, &rest)?,
    };
    let mut both = combine(first, second, model.objective_sense);
    let open = !matches!(both.status, SolveStatus::Infeasible | SolveStatus::Optimal);
    if let (true, Some(v), Some(b)) = (open, both.objective, both.bound) {
        if gap_closed(v, b, opts) {
            both.status = SolveStatus::Optimal;
        }
    }
    Ok(both)
}

/// `search` of a continuous quadratic model that is not convex, with one Shor relaxation on the way:
/// where the search is not done in a short time the relaxation gets a little more, and where that
/// does not settle the model either the search starts again with the better point and bound.
///
/// The relaxation is tight for most power networks and for few other models, and one look at it says so.
pub(crate) fn amid(
    model: &ModelRepr,
    opts: &SolveOptions,
    search: impl Fn(&SolveOptions) -> Result<Solution, BuildRefusal>,
) -> Result<Solution, BuildRefusal> {
    let started = Instant::now();
    let limit = opts.time_limit.unwrap_or(NO_LIMIT);
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    let plain = |v: &discopt_core::expr::VarInfo| v.size == 1 && v.var_type == VarType::Continuous;
    let fits = opts.extra.semidefinite
        && !hooked
        // A part of the time says nothing there.
        && !clock::is_deterministic()
        && opts.max_nodes > FEW_NODES
        && model.n_vars.max(model.constraints.len()) <= MAX_SIZE
        && model.variables.iter().all(plain)
        && (model.constraints.iter().map(|c| c.body))
            .chain([model.objective])
            .all(|body| model.arena.is_quadratic(body));
    if !fits || is_linear(model) || is_convex(model, started.checked_add(limit / AMID)) {
        return search(opts);
    }
    let mut short = opts.clone();
    short.time_limit = Some(limit / BEFORE);
    let mut first = match search(&short) {
        // It was not even begun in that time.
        Err(why) if why.kind == RefusalKind::Deadline => crate::unstarted(model, opts),
        answer => answer?,
    };
    if !matches!(
        first.status,
        SolveStatus::TimeLimit | SolveStatus::Unresolved
    ) {
        return Ok(first);
    }
    first.status = SolveStatus::Unresolved;
    let sense = model.objective_sense;
    let both = crate::then_search(first, opts, started, sense, |rest| {
        let mut own = rest.clone();
        own.time_limit = Some(limit / AMID);
        let mut found = settled(model, &own, &RelaxationOptions::default(), true)?.0;
        if found.status == SolveStatus::TimeLimit {
            found.status = SolveStatus::Unresolved;
        }
        if let (Some(log), SolveStatus::Unresolved) = (&opts.log, found.status) {
            log.line("the semidefinite relaxation does not close it");
        }
        Ok(found)
    });
    if both.status != SolveStatus::Unresolved {
        return Ok(both);
    }
    Ok(crate::then_search(both, opts, started, sense, search))
}

/// `model` with `rows` too, which its points keep.
fn with_rows(model: &ModelRepr, rows: &[Row], deadline: Option<Instant>) -> Option<Lowered> {
    if rows.is_empty() {
        return None;
    }
    let bounds = crate::logic::implied_bounds(model, deadline);
    let largest = |j: usize| exact(bounds[j].0.abs().max(bounds[j].1.abs()));
    let mut w = Writer::new(model.clone());
    for row in rows {
        let mut body: Vec<_> = row.body.0.iter().collect();
        body.sort();
        let (mut terms, mut parts) = (Vec::new(), Vec::new());
        let mut lower = row.lower.clone()?;
        for (m, c) in body {
            if m.is_empty() {
                lower -= c;
                continue;
            }
            let v = near(c);
            // What the rounding of a coefficient can be worth.
            let mut off = exact(v)? - c;
            for &(j, power) in m {
                for _ in 0..power {
                    off *= largest(j)?;
                }
            }
            lower -= if off < Q::zero() { -off } else { off };
            if let [(j, 1)] = m[..] {
                terms.push((j, v));
                continue;
            }
            let arena = &mut w.model.arena;
            let mut factors = m
                .iter()
                .flat_map(|&(j, p)| std::iter::repeat_n(j, p as usize));
            let mut leaf = || {
                let index = factors.next().expect("two factors");
                arena.add(ExprNode::Variable {
                    name: model.variables[index].name.clone(),
                    index,
                    size: 1,
                    shape: vec![],
                })
            };
            let (left, right) = (leaf(), leaf());
            let op = BinOp::Mul;
            let product = arena.add(ExprNode::BinaryOp { op, left, right });
            parts.push(crate::model::scaled(arena, v, product));
        }
        let rest = (!parts.is_empty()).then(|| crate::model::sum_of(&mut w.model.arena, parts));
        let lower = near(&lower);
        let lower = lower - 4.0 * f64::EPSILON * lower.abs();
        w.whole_row(&terms, rest, lower, f64::INFINITY, "valid");
    }
    Some(Lowered::rewritten(model.clone(), w.model))
}

/// A model read for its Lagrangian, minimised.
struct Read<'a> {
    model: &'a ModelRepr,
    sign: f64,
    /// Bodies that are at most quadratic.
    objective: Option<Poly>,
    rows: Vec<Option<Row>>,
    /// Every point of the model is in this box.
    lo: Vec<f64>,
    hi: Vec<f64>,
    binary: Vec<bool>,
}

fn quadratic(p: &Poly) -> bool {
    let degree = |m: &[(usize, u32)]| m.iter().map(|t| t.1).sum::<u32>();
    p.0.keys().all(|m| degree(m) <= 2)
}

fn affine(p: &Poly) -> bool {
    p.0.keys()
        .all(|m| m.is_empty() || matches!(m[..], [(_, 1)]))
}

impl<'a> Read<'a> {
    fn new(model: &'a ModelRepr, lo: Vec<f64>, hi: Vec<f64>) -> Option<Self> {
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let plain = |j: usize| Poly::line(j, Q::one(), Q::zero());
        let read = |id| Poly::of(model, id, &plain).filter(quadratic);
        let objective =
            read(model.objective).map(|p| Poly::default().plus(p, &exact(sign).expect("a sign")));
        let mut rows = Vec::with_capacity(model.constraints.len());
        for c in &model.constraints {
            let side = exact(c.rhs)?;
            rows.push(read(c.body).map(|body| Row {
                body,
                lower: (c.sense != ConstraintSense::Le).then(|| side.clone()),
                upper: (c.sense != ConstraintSense::Ge).then_some(side),
            }));
        }
        let binary = (model.variables.iter().enumerate())
            .map(|(j, v)| v.var_type != VarType::Continuous && lo[j] >= 0.0 && hi[j] <= 1.0)
            .collect();
        Some(Read {
            model,
            sign,
            objective,
            rows,
            lo,
            hi,
            binary,
        })
    }

    /// `lambda (body - side)`, not above 0 at a point of the model. `None` without that side.
    fn part(row: &Row, lambda: f64) -> Option<Poly> {
        let side = if lambda > 0.0 { &row.upper } else { &row.lower };
        let lambda = exact(lambda)?;
        let away = Poly::constant(-side.clone()?);
        Some(Poly::default().plus(row.body.clone().plus(away, &Q::one()), &lambda))
    }

    /// The Lagrangian over quadratic `rows`; with `cost` false without the objective.
    fn lagrangian(&self, rows: &[Row], multipliers: &[f64], cost: bool) -> Option<Poly> {
        let mut sum = match cost {
            true => self.objective.clone()?,
            false => Poly::default(),
        };
        for (row, &k) in rows.iter().zip(multipliers).filter(|r| *r.1 != 0.0) {
            if let Some(part) = Self::part(row, k) {
                sum = sum.plus(part, &Q::one());
            }
        }
        Some(sum)
    }

    fn least(&self, sum: Option<Poly>, at: &[f64]) -> f64 {
        sum.and_then(|sum| Convexified::new(sum, &self.lo, &self.hi))
            .map_or(f64::NEG_INFINITY, |l| l.least(at))
    }

    /// [`least`](Self::least) after each product left in `sum` has been taken out with an
    /// envelope of it, each square of a 0/1 variable with `x^2 = x`, and those that are `zero` at
    /// every point of the model. A linear relaxation
    /// solved roughly leaves some, and as curvature they would cost much more.
    fn least_linear(&self, sum: Option<Poly>, zero: &BTreeSet<(usize, usize)>, at: &[f64]) -> f64 {
        let Some(mut sum) = sum else {
            return f64::NEG_INFINITY;
        };
        let left: Vec<_> = (sum.0.iter())
            .filter_map(|(m, c)| Some((pair(m)?, c.clone())))
            .filter(|(p, _)| p.1 != ONE)
            .collect();
        for ((i, j), c) in left {
            let mut add = |m, by: Q| sum.add(m, by);
            if i == j {
                if self.binary[i] {
                    add(vec![(i, 2)], -&c);
                    add(vec![(i, 1)], c);
                }
                continue;
            }
            if zero.contains(&(i, j)) {
                add(vec![(i, 1), (j, 1)], -c);
                continue;
            }
            // `c (x_i - a)(x_j - b)`, with ends that make it not negative.
            let up = c > Q::zero();
            let away = |k: usize, end: f64| (at[k] - end).abs();
            let low = (self.lo[i], if up { self.lo[j] } else { self.hi[j] });
            let high = (self.hi[i], if up { self.hi[j] } else { self.lo[j] });
            let worth = |e: (f64, f64)| away(i, e.0) * away(j, e.1);
            let ends = if worth(low) <= worth(high) { low } else { high };
            let (Some(a), Some(b)) = (finite(ends.0), finite(ends.1)) else {
                continue;
            };
            add(vec![(i, 1), (j, 1)], -&c);
            add(vec![(i, 1)], &c * &b);
            add(vec![(j, 1)], &c * &a);
            add(vec![], -(&c * a * b));
        }
        self.least(Some(sum), at)
    }

    /// The largest that the terms of `body` can be on the box, together.
    fn size(&self, body: &Poly) -> f64 {
        let largest = |j: usize| self.lo[j].abs().max(self.hi[j].abs());
        let size = |(m, c): (&crate::poly::Monomial, &Q)| -> f64 {
            let x: f64 = m.iter().map(|t| largest(t.0).powi(t.1 as i32)).product();
            near(c).abs() * x
        };
        body.0.iter().map(size).sum()
    }

    /// `bound`, less what the violations are worth that a point is accepted with, where
    /// that is much. A model whose equalities only just fit together, as numbers in a file
    /// are rounded, can have multipliers of 1e10: they prove a bound for its exact points, of which
    /// there are none, that every point a solver accepts contradicts. `rows` has the
    /// multiplier, the side and the size of the terms of each.
    fn held(bound: f64, rows: impl Iterator<Item = (f64, f64, f64)>) -> f64 {
        let worth = |(k, side, size): (f64, f64, f64)| k.abs() * (1.0 + side.abs()).min(size);
        let room = MARGIN * rows.map(worth).sum::<f64>();
        let much = room - SLIGHT * (1.0 + bound.abs());
        if much > 0.0 {
            (bound - much * (1.0 + 1e-9)).next_down()
        } else {
            bound
        }
    }

    /// Whether the multipliers of `ray` prove that no point keeps `rows`, each relaxed by
    /// [`MARGIN`] times the largest its terms can be.
    fn refuted(&self, rows: &[Row], ray: &Suggestion) -> bool {
        let mut room = 0.0;
        for (row, &k) in rows.iter().zip(&ray.multipliers).filter(|r| *r.1 != 0.0) {
            let side = if k > 0.0 { &row.upper } else { &row.lower };
            let Some(side) = side else { continue };
            room += k.abs() * (1.0 + near(side).abs() + self.size(&row.body));
        }
        let least = self.least(self.lagrangian(rows, &ray.multipliers, false), &ray.means);
        // Infinite room refutes nothing.
        least > MARGIN * room
    }

    /// The bound at the multipliers `k` of a local solution `x`: with the quadratics
    /// together, or if that gives none with each row for itself.
    fn at_solution(&self, x: &[f64], k: &[f64], deadline: Option<Instant>) -> f64 {
        let mut alone = ModelRepr {
            constraints: vec![],
            ..self.model.clone()
        };
        let mut tangents: HashMap<(usize, bool), Option<Poly>> = HashMap::new();
        for together in [true, false] {
            // Row 0 is the objective.
            let mut tangent = |r: usize, upper: bool| -> Option<Poly> {
                let known = tangents.entry((r, upper));
                (known.or_insert_with(|| self.tangent(&mut alone, r, upper, x, deadline))).clone()
            };
            let quad = |p: &Poly| together || affine(p);
            let mut sum = match &self.objective {
                Some(p) if quad(p) => Some(p.clone()),
                _ => tangent(0, self.sign > 0.0),
            };
            for (r, &k) in k.iter().enumerate().filter(|k| *k.1 != 0.0) {
                if clock::over(deadline) {
                    return f64::NEG_INFINITY;
                }
                let c = &self.model.constraints[r];
                if (c.sense == ConstraintSense::Le && k < 0.0)
                    || (c.sense == ConstraintSense::Ge && k > 0.0)
                {
                    continue;
                }
                let part = match &self.rows[r] {
                    Some(row) if quad(&row.body) => Self::part(row, k),
                    _ => tangent(r + 1, k > 0.0).and_then(|t| {
                        let side = exact(if k > 0.0 { -c.rhs } else { c.rhs })?;
                        let t = t.plus(Poly::constant(side), &Q::one());
                        Some(Poly::default().plus(t, &exact(k.abs())?))
                    }),
                };
                if let (Some(sum), Some(part)) = (&mut sum, part) {
                    *sum = std::mem::take(sum).plus(part, &Q::one());
                }
            }
            let sides = k.iter().zip(&self.model.constraints);
            let bound = self.least(sum, x);
            let bound = Self::held(bound, sides.map(|(k, c)| (*k, c.rhs, f64::INFINITY)));
            if bound > f64::NEG_INFINITY {
                return bound;
            }
        }
        f64::NEG_INFINITY
    }

    /// An affine function that is nowhere on the box above the body of row `r - 1`, the
    /// objective if `r` is 0, or above its negative if not `upper`. `None` if that is not
    /// proven convex.
    ///
    /// `alone` is the model without its rows, for reuse.
    fn tangent(
        &self,
        alone: &mut ModelRepr,
        r: usize,
        upper: bool,
        x: &[f64],
        deadline: Option<Instant>,
    ) -> Option<Poly> {
        alone.objective = match r {
            0 => self.model.objective,
            _ => self.model.constraints[r - 1].body,
        };
        alone.objective_sense = match upper {
            true => ObjectiveSense::Minimize,
            false => ObjectiveSense::Maximize,
        };
        let body = ConvexBody::prove(alone, &self.lo, &self.hi, deadline);
        // A body that cannot be read or was not proven in time has no tangent.
        let parts = body.ok()??.below(x)?;
        let mut sum = Poly::default();
        for (weight, slopes, constant) in parts {
            let mut p = Poly::constant(exact(constant)?);
            for (j, c) in slopes {
                p.add(vec![(j, 1)], exact(c)?);
            }
            sum = sum.plus(p, &exact(weight)?);
        }
        Some(sum)
    }
}

/// What is known so far.
struct Known {
    bound: f64,
    /// The multipliers and rows behind it.
    multipliers: Vec<f64>,
}

/// The outcome of the relaxation `how` for `model`, whose variables are scalars, and with
/// `keep`, for a search that follows, the added rows that its last solution holds tight.
fn settled(
    model: &ModelRepr,
    opts: &SolveOptions,
    how: &RelaxationOptions,
    keep: bool,
) -> Result<(Solution, Vec<Row>), BuildRefusal> {
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    let left = || deadline.map(|d| d.saturating_duration_since(Instant::now()));
    let mut out = crate::unstarted(model, opts);
    out.method = SolveMethod::Relaxation;
    let ended = |mut out: Solution| {
        if out.status == SolveStatus::TimeLimit && !clock::over(deadline) {
            out.status = SolveStatus::Unresolved;
        }
        out
    };
    let Some((lo, hi)) = root_box(model, deadline) else {
        if out.x.is_none() {
            out.status = SolveStatus::Infeasible;
        }
        return Ok((ended(out), vec![]));
    };
    let small = model.n_vars.max(model.constraints.len()) <= MAX_SIZE;
    let Some(read) = Read::new(model, lo, hi) else {
        return Ok((ended(out), vec![]));
    };
    let whole = (model.variables.iter()).any(|v| v.var_type != VarType::Continuous);
    let mut known = Known {
        bound: f64::NEG_INFINITY,
        multipliers: vec![],
    };
    let mut rows = Vec::new();
    let mut start = opts
        .start
        .clone()
        .filter(|s| s.iter().all(|v| v.is_finite()));
    let all: Option<Vec<Row>> = read.rows.iter().cloned().collect();
    if let (Some(own), true, true) = (all, small, read.objective.is_some()) {
        // The rest is for the local solve.
        let share = deadline.map(|d| match clock::is_deterministic() {
            true => d,
            false => d - left().unwrap_or_default() / SHARE,
        });
        let left = || share.map(|d| d.saturating_duration_since(Instant::now()));
        let mut found = relaxed(&read, own, how, &mut known, &left);
        if found.infeasible && out.x.is_none() {
            out.status = SolveStatus::Infeasible;
            return Ok((out, vec![]));
        }
        start = found.start.take().or(start);
        rows = found.kept;
    }

    // One local solve, from the point the relaxation suggests.
    let refuse = |detail| BuildRefusal {
        kind: RefusalKind::Function,
        detail,
    };
    let mut local = PounceLocal::new(model)
        .and_then(|l| l.with_options(&opts.local_options))
        .map_err(refuse)?;
    let mut check = PointCheck::new(model).map_err(refuse)?;
    let mut best: Option<CheckedPoint> = out.x.as_ref().and_then(|x| check.check(x).ok());
    let mut offer = |x: &[f64], best: &mut Option<CheckedPoint>| -> bool {
        let Ok(p) = check.check(x) else { return false };
        if best
            .as_ref()
            .is_none_or(|b| read.sign * p.objective < read.sign * b.objective)
        {
            *best = Some(p);
            out.solutions += 1;
        }
        true
    };
    if whole && keep {
        // The search that follows has this and better ways to a first point, and a poor one
        // from here sent it a longer way.
    } else if whole {
        let mut own = opts.clone();
        own.start = start.map(|mut s| {
            for (v, x) in model.variables.iter().zip(&mut s) {
                if v.var_type != VarType::Continuous {
                    *x = x.round();
                }
            }
            s
        });
        own.time_limit = Some(clock::budget(
            left().map_or(LOCAL_MAX, |t| LOCAL_MAX.min(t)),
        ));
        let found = first_point(model, &own, &mut local)?;
        out.local_calls = found.local_calls;
        if let Some(x) = found.x {
            offer(&x, &mut best);
        }
    } else if !clock::over(deadline) {
        let given = |end: fn(&discopt_core::expr::VarInfo) -> f64| -> Vec<f64> {
            model.variables.iter().map(end).collect()
        };
        // The bounds as they were given: a tighter one that a row implies takes multiplier
        // from the row, and with it curvature from the Lagrangian.
        let (lo, hi) = (given(|v| v.lb[0]), given(|v| v.ub[0]));
        let mut from = start.unwrap_or_else(|| {
            let middle = |(&l, &u): (&f64, &f64)| match (l > -1e20, u < 1e20) {
                (true, true) => 0.5 * l + 0.5 * u,
                (true, false) => l.max(0.0),
                (false, true) => u.min(0.0),
                (false, false) => 0.0,
            };
            read.lo.iter().zip(&read.hi).map(middle).collect()
        });
        // The tighter ones are for a solve that failed, the last from where it ended.
        for (lo, hi) in [(&lo, &hi), (&read.lo, &read.hi), (&read.lo, &read.hi)] {
            if clock::over(deadline) {
                break;
            }
            let time = clock::budget(left().map_or(LOCAL_MAX, |t| LOCAL_MAX.min(t)));
            out.local_calls += 1;
            let Some((x, k)) = local.solve_dual(&from, lo, hi, time) else {
                continue;
            };
            let accepted = offer(&x, &mut best);
            let open = best.as_ref().is_none_or(|p| {
                known.bound == f64::NEG_INFINITY
                    || !gap_closed(read.sign * p.objective, known.bound, opts)
            });
            if let (true, Some(k), true) = (accepted, k, open) {
                // There was no relaxation, or it was not solved closely enough: where it has
                // no gap, these multipliers are its own and more accurate.
                let x: Vec<f64> = (x.iter().zip(read.lo.iter().zip(&read.hi)))
                    .map(|(x, (l, u))| x.max(*l).min(*u))
                    .collect();
                let bound = read.at_solution(&x, &k, deadline);
                if bound > known.bound {
                    known.bound = bound;
                    known.multipliers = k;
                }
            }
            if accepted {
                break;
            }
            if out.local_calls > 1 && x.iter().all(|v| v.is_finite()) {
                from = x;
            }
        }
    }
    out.local_iterations = local.iterations();
    if known.bound > f64::NEG_INFINITY {
        let mut bound = known.bound;
        if let Some(p) = &best {
            let value = read.sign * p.objective;
            // A point may be better than any that keeps the rows exactly, by what its
            // violations are worth. By more than that it contradicts the proof.
            let size = 1.0 + value.abs() + known.multipliers.iter().map(|k| k.abs()).sum::<f64>();
            if bound > value + 10.0 * SLIGHT * size {
                out.status = SolveStatus::Unresolved;
                (out.x, out.objective) = (Some(p.x.clone()), Some(p.objective));
                return Ok((out, vec![]));
            }
            bound = bound.min(value);
        }
        out.bound = Some(read.sign * bound);
    }
    if let Some(p) = best {
        out.objective = Some(p.objective);
        out.x = Some(p.x);
    }
    if let (Some(v), Some(b)) = (out.objective, out.bound) {
        if gap_closed(v, b, opts) {
            out.status = SolveStatus::Optimal;
        }
    }
    Ok((ended(out), if keep { rows } else { vec![] }))
}

/// Set each variable that an equality gives from others that are set to that value, starting
/// with those of `products`. The recovered products do not agree with the means of the rest.
fn followed(rows: &[Row], products: &BTreeSet<usize>, x: &mut [f64], lo: &[f64], hi: &[f64]) {
    let mut open = Vec::new();
    let mut uses: HashMap<usize, Vec<usize>> = HashMap::new();
    for (k, row) in rows.iter().enumerate() {
        let mut missing = BTreeSet::new();
        if row.lower.is_some() && row.lower == row.upper {
            let vars = row.body.0.keys().flatten().map(|t| t.0);
            missing.extend(vars.filter(|j| !products.contains(j)));
        }
        for &j in &missing {
            uses.entry(j).or_default().push(k);
        }
        open.push(missing);
    }
    let mut ready: Vec<usize> = (0..rows.len()).filter(|&k| open[k].len() == 1).collect();
    while let Some(k) = ready.pop() {
        let Some(j) = open[k].pop_first() else {
            continue;
        };
        let (mut sum, mut slope) = (0.0, 0.0);
        for (m, c) in &rows[k].body.0 {
            if m[..] == [(j, 1)] {
                slope = near(c);
            } else {
                sum += near(c) * m.iter().map(|t| x[t.0].powi(t.1 as i32)).product::<f64>();
            }
        }
        let v = (rows[k].lower.as_ref().map_or(0.0, near) - sum) / slope;
        if v.is_finite() {
            x[j] = v.max(lo[j]).min(hi[j]);
        }
        for &l in &uses[&j] {
            if open[l].remove(&j) && open[l].len() == 1 {
                ready.push(l);
            }
        }
    }
}

/// What the relaxation of a quadratic model gave.
#[derive(Default)]
struct Relaxed {
    infeasible: bool,
    start: Option<Vec<f64>>,
    /// Rows added to it that its solution holds tight.
    kept: Vec<Row>,
}

/// What one semidefinite relaxation proves of a model by polynomials.
pub(crate) struct Bounded {
    /// `-inf` without one.
    pub(crate) bound: f64,
    pub(crate) infeasible: bool,
    /// A point recovered from the products.
    pub(crate) start: Option<Vec<f64>>,
}

/// The Shor relaxation of `min objective` over `rows` and a box, all at most quadratic.
/// `model` has no part in it but its name.
pub(crate) fn bounded(
    model: &ModelRepr,
    objective: Poly,
    rows: Vec<Row>,
    (lo, hi): (Vec<f64>, Vec<f64>),
    binary: Vec<bool>,
    deadline: Option<Instant>,
) -> Bounded {
    let read = Read {
        model,
        sign: 1.0,
        objective: Some(objective),
        rows: vec![],
        lo,
        hi,
        binary,
    };
    let mut known = Known {
        bound: f64::NEG_INFINITY,
        multipliers: vec![],
    };
    let left = || deadline.map(|d| d.saturating_duration_since(Instant::now()));
    let how = RelaxationOptions::default();
    let found = relaxed(&read, rows, &how, &mut known, &left);
    Bounded {
        bound: known.bound,
        infeasible: found.infeasible,
        start: found.start,
    }
}

fn relaxed(
    read: &Read,
    own: Vec<Row>,
    how: &RelaxationOptions,
    known: &mut Known,
    left: &dyn Fn() -> Option<Duration>,
) -> Relaxed {
    let mut out = Relaxed::default();
    let Some(objective) = &read.objective else {
        return out;
    };
    let (lo, hi) = (&read.lo[..], &read.hi[..]);
    let count = own.len();
    let mut rows = own;
    let mut pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    let bodies = |rows: &[Row], pairs: &mut BTreeSet<(usize, usize)>| {
        let all = rows.iter().map(|r| &r.body).chain([objective]);
        pairs.extend(all.flat_map(|b| b.0.keys().filter_map(|m| pair(m))));
        pairs.retain(|p| p.1 != ONE);
    };
    bodies(&rows, &mut pairs);
    if pairs.is_empty() {
        return out;
    }
    let (equal, other) = valid::linear_sides(&rows);
    let mut zero = BTreeSet::new();
    if how.products {
        // Every equality times every variable that is multiplied, which may ask for more
        // products.
        let factors: BTreeSet<usize> = pairs.iter().flat_map(|p| [p.0, p.1]).collect();
        let mut terms: usize = rows.iter().map(|r| r.body.0.len()).sum();
        for l in &equal {
            for &p in &factors {
                terms += 2 * l.0.len();
                let more = l.0.iter().map(|t| (t.0.min(p), t.0.max(p)));
                pairs.extend(more);
                if terms > MAX_TERMS || pairs.len() > MAX_PAIRS {
                    return out;
                }
                rows.push(valid::multiplied(l, p));
            }
        }
        for p in valid::exclusive(&equal, &other, &read.binary) {
            if pairs.remove(&p) {
                zero.insert(p);
                let mut body = Poly::default();
                body.add(vec![(p.0, 1), (p.1, 1)], Q::one());
                rows.push(Row {
                    body,
                    lower: Some(Q::zero()),
                    upper: Some(Q::zero()),
                });
            }
        }
    }
    let squares: BTreeSet<usize> = pairs.iter().flat_map(|p| [p.0, p.1]).collect();
    for &j in squares.iter().filter(|&&j| read.binary[j]) {
        if how.semidefinite || how.squares || pairs.contains(&(j, j)) {
            rows.push(valid::whole(j));
        }
    }
    let many = pairs.len() > MANY;
    let boxed = |rows: &mut Vec<Row>| {
        for &j in squares.iter().filter(|&&j| !read.binary[j]) {
            rows.extend(valid::envelopes((j, j), lo, hi, !how.semidefinite));
        }
    };
    if !how.semidefinite {
        if pairs.len() > MAX_PAIRS {
            return out;
        }
        for &(i, j) in pairs.iter().filter(|p| p.0 != p.1) {
            let all = valid::envelopes((i, j), lo, hi, true);
            rows.extend(all.into_iter().take(if many { 1 } else { 4 }));
        }
        boxed(&mut rows);
    } else if how.products {
        for &(i, j) in pairs.iter().filter(|p| p.0 != p.1) {
            rows.extend(valid::envelopes((i, j), lo, hi, false));
        }
    }
    let ask = |rows: &[Row], known: Option<&Suggestion>| {
        suggested(objective, rows, lo, hi, how.semidefinite, left(), known)
    };
    let mut found = ask(&rows, None);
    if found.is_none() && how.semidefinite && left() != Some(Duration::ZERO) {
        // Products that nothing holds down. The bounds of the variables do; where they are
        // not needed they cost time and accuracy (performance-plan section 240).
        let before = rows.len();
        boxed(&mut rows);
        if rows.len() > before {
            found = ask(&rows, None);
        }
    }
    let given = rows.len();
    let (mut idle, mut round) = (0, 0);
    while let Some(now) = found {
        if now.infeasible {
            out.infeasible = read.refuted(&rows, &now);
            return out;
        }
        let sum = read.lagrangian(&rows, &now.multipliers, true);
        let bound = match how.semidefinite {
            true => read.least(sum, &now.means),
            false => read.least_linear(sum, &zero, &now.means),
        };
        let sides = rows.iter().zip(&now.multipliers).map(|(r, &k)| {
            let side = if k > 0.0 { &r.upper } else { &r.lower };
            (k, side.as_ref().map_or(0.0, near), read.size(&r.body))
        });
        let bound = Read::held(bound, sides);
        let gain = bound - known.bound;
        idle = if gain > GAIN * bound.abs().max(1e-3) {
            0
        } else {
            idle + 1
        };
        let most = now.multipliers.iter().fold(0.0f64, |m, k| m.max(k.abs()));
        if gain > 0.0 {
            known.bound = bound;
            known.multipliers = now.multipliers.clone();
            out.start = Some(now.start.clone());
            // Only the kinds of rows that were looked for: the search has the others.
            out.kept = (rows[given..].iter())
                .zip(&now.multipliers[given..])
                .filter(|(_, k)| k.abs() > KEPT * most)
                .map(|(r, _)| r.clone())
                .collect();
        } else if out.start.is_none() {
            out.start = Some(now.start.clone());
        }
        if idle > IDLE || round >= how.rounds || left() == Some(Duration::ZERO) || clock::raised() {
            break;
        }
        round += 1;
        let at = At {
            products: &now.products,
            lo,
            hi,
        };
        let mut broken = Vec::new();
        if many && !how.semidefinite {
            at.envelopes(&pairs, &mut broken);
        }
        if how.products {
            at.products_of(&other, &mut broken);
        }
        if how.cycles {
            at.cycles(&mut broken);
        }
        if how.squares && !how.semidefinite {
            at.squares(&mut broken);
        }
        if broken.is_empty() {
            break;
        }
        broken.sort_by(|a, b| b.0.total_cmp(&a.0));
        rows.extend(
            broken
                .into_iter()
                .take(PER_ROUND.max(rows.len() / 10))
                .map(|b| b.1),
        );
        found = ask(&rows, Some(&now));
    }
    if let Some(start) = &mut out.start {
        followed(&rows[..count], &squares, start, lo, hi);
    }
    out
}

#[cfg(test)]
mod amid_tests {
    use super::*;
    use crate::nodes_tests::whole;
    use crate::{Model, ObjectiveSense as Sense};
    use discopt_core::expr::VarType::{Continuous, Integer};
    use std::cell::Cell;

    /// The point of `x y = 1` next to the origin, which the relaxation finds.
    fn hyperbola() -> ModelRepr {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -4.0, 4.0).unwrap();
        let y = m.add_var(Continuous, -4.0, 4.0).unwrap();
        m.add_constraint(1.0, x * y, 1.0).unwrap();
        m.set_objective(Sense::Minimize, x * x + y * y).unwrap();
        whole(&m)
    }

    /// Three signs, two of which are the same: -1, and -3/2 in the relaxation.
    fn triangle(kind: VarType) -> ModelRepr {
        let mut m = Model::new();
        let [x, y, z] = [(); 3].map(|_| m.add_var(kind, -1.0, 1.0).unwrap());
        m.set_objective(Sense::Minimize, x * y + y * z + z * x)
            .unwrap();
        whole(&m)
    }

    #[test]
    fn the_relaxation_closes_what_the_search_has_not() {
        for begun in [true, false] {
            let m = hyperbola();
            let calls = Cell::new(0);
            let found = amid(&m, &SolveOptions::default(), |opts| {
                calls.set(calls.get() + 1);
                let kind = RefusalKind::Deadline;
                let detail = String::new();
                match begun {
                    true => Ok(crate::unstarted(&m, opts)),
                    false => Err(BuildRefusal { kind, detail }),
                }
            });
            let found = found.unwrap();
            assert_eq!((found.status, calls.get()), (SolveStatus::Optimal, 1));
            assert!((found.objective.unwrap() - 2.0).abs() < 1e-5);
        }
    }

    #[test]
    fn the_search_goes_on_where_the_relaxation_is_open() {
        let m = triangle(Continuous);
        let limit = Duration::from_secs(40);
        let opts = SolveOptions {
            time_limit: Some(limit),
            ..Default::default()
        };
        let times = std::cell::RefCell::new(Vec::new());
        let found = amid(&m, &opts, |opts| {
            times.borrow_mut().push(opts.time_limit.unwrap());
            Ok(crate::unstarted(&m, opts))
        });
        assert_ne!(found.unwrap().status, SolveStatus::Optimal);
        let times = times.into_inner();
        assert_eq!((times.len(), times[0]), (2, limit / BEFORE));
        // The second has the rest, and all three together what the caller allows.
        assert!(times[1] < limit && times[1] > limit / 2);
    }

    #[test]
    fn other_models_are_searched_once() {
        let once = |m: &ModelRepr, opts: &SolveOptions| {
            let calls = Cell::new(0);
            amid(m, opts, |opts| {
                calls.set(calls.get() + 1);
                Ok(crate::unstarted(m, opts))
            })
            .unwrap();
            calls.get()
        };
        let open = triangle(Continuous);
        let given = SolveOptions::default();
        assert_eq!(once(&open, &given), 2);
        assert_eq!(once(&triangle(Integer), &given), 1);
        let few = SolveOptions {
            max_nodes: 100,
            ..given.clone()
        };
        assert_eq!(once(&open, &few), 1);
        let mut off = given.clone();
        off.extra.semidefinite = false;
        assert_eq!(once(&open, &off), 1);
        // Convex.
        let mut m = Model::new();
        let x = m.add_var(Continuous, -4.0, 4.0).unwrap();
        m.set_objective(Sense::Minimize, x * x - x).unwrap();
        assert_eq!(once(&whole(&m), &given), 1);
    }
}
